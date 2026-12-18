using LinearSolve, LinearAlgebra, StableRNGs, Test

# Warm dense-LU refactorizations (`cache.A = X; solve!(cache)`) with
# `alias_A = true` must reuse the cacheval's pivot buffer instead of allocating
# a fresh `ipiv`/`LU` wrapper through `lu!` on every call. The LAPACK
# (`getrf!`) reuse path needs Julia >= 1.11; the generic-kernel path (NoPivot /
# non-BLAS eltypes) is allocation-free on every supported version.
const BLAS_IPIV_REUSE = VERSION >= v"1.11"

# On Julia 1.11 exactly, `@allocated refactor_solve!(...)` at testset scope
# still counts one boxed `LinearSolution` return (<= 48 bytes): 1.11 has the
# `getrf!(A, ipiv)` reuse API but its escape analysis does not elide the
# returned solution wrapper here; 1.12+ elides it fully. A leaked pivot vector
# would add >= n * sizeof(Int) bytes on top, so the reuse assertion stays
# meaningful under this ceiling. (CI runs lts/1/pre = 1.10/1.12+/pre, so this
# only shows up on local 1.11 runs; the ceilings were introduced in #1082
# assuming the 1.12 elision behavior.)
const WRAPPER_CEILING = VERSION >= v"1.12" ? 0 : 48

rng = StableRNG(42)

function refactor_solve!(cache, Awork, A)
    copyto!(Awork, A)
    cache.A = Awork
    return solve!(cache)
end

@testset "dense LU refactorization reuses pivot buffers" begin
    n = 51
    A1 = rand(rng, n, n) + n * I
    A2 = rand(rng, n, n) + n * I
    b = rand(rng, n)

    # `maxalloc` is the per-refactorization allocation ceiling: 0 wherever the
    # reuse path is active. On Julia 1.10 the BLAS (`getrf!`-with-`ipiv`)
    # method does not exist, so those paths keep the allocating `lu!` (no
    # assertion); the generic NoPivot kernel still reuses the pivot there, but
    # 1.10's compiler does not always elide the small `LU`/solution wrapper
    # constructions that 1.11+ removes, hence the small nonzero ceiling.
    @testset "$(name)" for (name, alg, maxalloc) in (
            (
                "LUFactorization RowMaximum", LUFactorization(),
                BLAS_IPIV_REUSE ? WRAPPER_CEILING : nothing,
            ),
            (
                "LUFactorization NoPivot", LUFactorization(pivot = NoPivot()),
                VERSION >= v"1.11" ? WRAPPER_CEILING : 64,
            ),
            (
                "default algorithm", nothing,
                BLAS_IPIV_REUSE ? WRAPPER_CEILING : nothing,
            ),
        )
        cache = init(
            LinearProblem(copy(A1), copy(b)), alg;
            alias = LinearAliasSpecifier(alias_A = true)
        )
        Awork = cache.A
        @test solve!(cache).u ≈ A1 \ b

        # correctness across repeated refactorize+solve cycles
        for Ak in (A2, A1, A2)
            sol = refactor_solve!(cache, Awork, Ak)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ Ak \ b
        end

        # post-warmup refactorization must not allocate beyond the ceiling,
        # and the cached pivot vector must be reused, not replaced
        refactor_solve!(cache, Awork, A1)
        ipiv_before = alg isa LUFactorization ? cache.cacheval.ipiv : nothing
        alloc = @allocated refactor_solve!(cache, Awork, A2)
        if maxalloc !== nothing
            @test alloc <= maxalloc
            if alg isa LUFactorization
                @test cache.cacheval.ipiv === ipiv_before
            end
        end
        @test cache.u ≈ A2 \ b
    end
end

@testset "singular refactorization reports an unsuccessful status" begin
    n = 8
    Agood = rand(rng, n, n) + n * I
    Asing = copy(Agood)
    Asing[:, 1] .= 0 # exactly rank-deficient, singular under any pivoting
    b = rand(rng, n)

    @testset "$(name)" for (name, alg, retcode) in (
            ("RowMaximum", LUFactorization(), ReturnCode.Singular),
            ("NoPivot", LUFactorization(pivot = NoPivot()), ReturnCode.Failure),
        )
        cache = init(
            LinearProblem(copy(Agood), copy(b)), alg;
            alias = LinearAliasSpecifier(alias_A = true)
        )
        Awork = cache.A
        @test solve!(cache).retcode == ReturnCode.Success

        # warm cycle so the singular refactorization exercises the reuse path
        refactor_solve!(cache, Awork, Agood)
        @test refactor_solve!(cache, Awork, Asing).retcode == retcode

        # the cache recovers on the next nonsingular refactorization
        sol = refactor_solve!(cache, Awork, Agood)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ Agood \ b
    end
end

@testset "Apple factorization views use the stdlib pivot type" begin
    A = [4.0 1.0; 2.0 3.0]
    b = [1.0, 2.0]
    fact = lu(A)
    cacheval = LinearSolve.AppleAccelerateLUCache(
        fact.factors, Cint.(fact.ipiv), Ref{Cint}(Cint(fact.info))
    )
    alg = AppleAccelerateLUFactorization()
    view = LinearSolve._cache_factorization(alg, cacheval)
    @test eltype(view.ipiv) === LinearAlgebra.BlasInt
    @test view \ b ≈ A \ b
    @test LinearSolve._can_reuse_cache_factorization(alg, cacheval)
end

if LinearSolve.appleaccelerate_isavailable()
    @testset "Apple Accelerate reuses its refactorization workspace" begin
        n = 51
        A1 = rand(rng, n, n) + n * I
        A2 = rand(rng, n, n) + n * I
        Asing = copy(A1)
        Asing[:, 1] .= 0
        b = rand(rng, n)
        cache = init(LinearProblem(copy(A1), copy(b)), AppleAccelerateLUFactorization())
        Awork = cache.A

        @test solve!(cache).u ≈ A1 \ b
        refactor_solve!(cache, Awork, A1)
        refactor_solve!(cache, Awork, A2)
        @test cache.u ≈ A2 \ b
        @test LinearSolve._cache_factorization(cache.alg, cache.cacheval) \ b ≈ A2 \ b

        @test refactor_solve!(cache, Awork, Asing).retcode == ReturnCode.Singular
        sol = refactor_solve!(cache, Awork, A1)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ A1 \ b
    end
end

if LinearSolve.appleaccelerate_isavailable()
    @testset "Apple Accelerate vector solve matches getrs across the naive cutoff ($T)" for T in
        (Float32, Float64, ComplexF32, ComplexF64)
        tol = 1000 * eps(real(T)) * 128
        for n in (
                LinearSolve._AA_NAIVE_SOLVE_MIN - 1, LinearSolve._AA_NAIVE_SOLVE_MIN,
                LinearSolve._AA_NAIVE_SOLVE_MIN + 28,
            )
            A = rand(rng, T, n, n) + n * I
            b = rand(rng, T, n)
            cache = init(LinearProblem(copy(A), copy(b)), AppleAccelerateLUFactorization())
            u = copy(solve!(cache).u)

            cv = cache.cacheval
            ref = copy(b)
            LinearSolve.aa_getrs!('N', cv.factors, cv.ipiv, ref, cv.info)
            @test norm(u - ref) <= tol * norm(ref)
            @test norm(u - A \ b) <= tol * norm(ref)

            B = rand(rng, T, n, 3)
            @test solve(LinearProblem(copy(A), B), AppleAccelerateLUFactorization()).u ≈ A \ B

            Awork = cache.A
            refactor_solve!(cache, Awork, A)
            VERSION >= v"1.12" && @test @allocated(refactor_solve!(cache, Awork, A)) == 0
            @test norm(cache.u - ref) <= tol * norm(ref)
        end
    end
end

@testset "default algorithm QR safety fallback survives warm singular refactorization" begin
    n = 8
    Agood = rand(rng, n, n) + n * I
    Asing = copy(Agood)
    Asing[:, 1] .= 0
    b = rand(rng, n)

    cache = init(
        LinearProblem(copy(Agood), copy(b)), nothing;
        alias = LinearAliasSpecifier(alias_A = true)
    )
    Awork = cache.A
    @test solve!(cache).retcode == ReturnCode.Success
    refactor_solve!(cache, Awork, Agood)

    # LU fails on the singular A, so the default algorithm's safetyfallback
    # rescues through column-pivoted QR (least-squares) instead of erroring
    sol = refactor_solve!(cache, Awork, Asing)
    @test sol.retcode == ReturnCode.Success
    @test Asing * sol.u ≈ Asing * (qr(Asing, ColumnNorm()) \ b)

    sol = refactor_solve!(cache, Awork, Agood)
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ Agood \ b
end

@testset "generic (non-BLAS) eltype reuses the cached pivot" begin
    n = 6
    A1 = big.(rand(rng, n, n)) + n * I
    A2 = big.(rand(rng, n, n)) + n * I
    b = big.(rand(rng, n))

    cache = init(
        LinearProblem(copy(A1), copy(b)), LUFactorization();
        alias = LinearAliasSpecifier(alias_A = true)
    )
    Awork = cache.A
    @test solve!(cache).u ≈ A1 \ b
    for Ak in (A2, A1, A2)
        sol = refactor_solve!(cache, Awork, Ak)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ Ak \ b
    end
end

@testset "size change between refactorizations reallocates the pivot" begin
    n1, n2 = 5, 9
    A1 = rand(rng, n1, n1) + n1 * I
    b1 = rand(rng, n1)

    cache = init(
        LinearProblem(copy(A1), copy(b1)), LUFactorization();
        alias = LinearAliasSpecifier(alias_A = true)
    )
    @test solve!(cache).u ≈ A1 \ b1

    resize!(cache, n2)
    A2 = rand(rng, n2, n2) + n2 * I
    b2 = rand(rng, n2)
    cache.A = copy(A2)
    cache.b = copy(b2)
    cache.u = zeros(n2)
    @test solve!(cache).u ≈ A2 \ b2

    # warm cycles at the new size are allocation-free again
    Awork = cache.A
    refactor_solve!(cache, Awork, A2)
    refactor_solve!(cache, Awork, A2)
    alloc = @allocated refactor_solve!(cache, Awork, A2)
    if BLAS_IPIV_REUSE
        @test alloc <= WRAPPER_CEILING
    end
    @test cache.u ≈ A2 \ b2
end

# The warm default-algorithm ceiling must hold without RecursiveFactorization
# loaded: the AppleAccelerate CI group includes only this file, so the default
# resolves to the platform BLAS path (MKL/Accelerate), which regressed to 64
# bytes when `setproperty!` grew past the inlining budget and `name` stopped
# constant-propagating. The ceilings above already catch this in that group; this
# comment records why `setproperty!(::LinearCache, ...)` carries `@inline`.

@testset "LUFactorization with alias_A = true on structured and wrapped matrices" begin
    # Issue #1501 MWE
    A_mwe = Diagonal([1.0, 2.0])
    b_mwe = [1.0, 1.0]
    cache_mwe = init(
        LinearProblem(A_mwe, copy(b_mwe)), LUFactorization();
        alias = LinearAliasSpecifier(alias_A = true)
    )
    sol_mwe = solve!(cache_mwe)
    @test sol_mwe.retcode == ReturnCode.Success
    @test sol_mwe.u ≈ [1.0, 0.5]

    # Refactorizing, singular recovery, NoPivot, and one-shot solve on Diagonal
    cache_mwe.A = Diagonal([2.0, 4.0])
    sol_refact = solve!(cache_mwe)
    @test sol_refact.retcode == ReturnCode.Success
    @test sol_refact.u ≈ [0.5, 0.25]

    cache_mwe.A = Diagonal([0.0, 2.0])
    @test solve!(cache_mwe).retcode == ReturnCode.Failure

    cache_mwe.A = Diagonal([2.0, 4.0])
    sol_recover = solve!(cache_mwe)
    @test sol_recover.retcode == ReturnCode.Success
    @test sol_recover.u ≈ [0.5, 0.25]

    cache_np = init(
        LinearProblem(Diagonal([1.0, 2.0]), copy(b_mwe)),
        LUFactorization(pivot = NoPivot());
        alias = LinearAliasSpecifier(alias_A = true)
    )
    sol_np = solve!(cache_np)
    @test sol_np.retcode == ReturnCode.Success
    @test sol_np.u ≈ [1.0, 0.5]

    sol_oneshot = solve(
        LinearProblem(Diagonal([1.0, 2.0]), copy(b_mwe)),
        LUFactorization();
        alias = LinearAliasSpecifier(alias_A = true)
    )
    @test sol_oneshot.retcode == ReturnCode.Success
    @test sol_oneshot.u ≈ [1.0, 0.5]

    # Structured and wrapped matrices whose `lu` factor type differs from `typeof(A)`
    base_view = [4.0 1.0 0.0; 2.0 3.0 0.0; 0.0 0.0 1.0]
    structured_cases = (
        ("Diagonal", Diagonal([1.0, 2.0, 3.0])),
        ("Bidiagonal :U", Bidiagonal([2.0, 3.0, 4.0], [0.5, 0.5], :U)),
        ("Bidiagonal :L", Bidiagonal([2.0, 3.0, 4.0], [0.5, 0.5], :L)),
        ("SymTridiagonal", SymTridiagonal([2.0, 3.0, 4.0], [0.5, 0.5])),
        ("UpperTriangular", UpperTriangular([2.0 1.0; 0.0 3.0])),
        ("LowerTriangular", LowerTriangular([2.0 0.0; 1.0 3.0])),
        ("UnitUpperTriangular", UnitUpperTriangular([1.0 1.0; 0.0 1.0])),
        ("UnitLowerTriangular", UnitLowerTriangular([1.0 0.0; 1.0 1.0])),
        ("UpperHessenberg", UpperHessenberg([2.0 1.0 0.5; 0.5 3.0 1.0; 0.0 0.5 4.0])),
        ("Symmetric", Symmetric([2.0 1.0; 1.0 3.0])),
        ("Hermitian", Hermitian([2.0 1.0; 1.0 3.0])),
        ("Adjoint", adjoint([4.0 1.0; 2.0 3.0])),
        ("Transpose", transpose([4.0 1.0; 2.0 3.0])),
        ("SubArray", view(base_view, 1:2, 1:2)),
    )

    @testset "$(name)" for (name, A_case) in structured_cases
        b_case = collect(1.0:size(A_case, 1))
        cache_case = init(
            LinearProblem(deepcopy(A_case), copy(b_case)), LUFactorization();
            alias = LinearAliasSpecifier(alias_A = true)
        )
        sol_case = solve!(cache_case)
        @test sol_case.retcode == ReturnCode.Success
        @test sol_case.u ≈ A_case \ b_case
    end

    @testset "Tridiagonal pivot $(piv)" for piv in (RowMaximum(), NoPivot(), RowNonZero())
        T_case = Tridiagonal([0.5, 0.5], [2.0, 3.0, 4.0], [0.5, 0.5])
        b_case = [1.0, 2.0, 3.0]
        cache_tri = init(
            LinearProblem(copy(T_case), copy(b_case)), LUFactorization(pivot = piv);
            alias = LinearAliasSpecifier(alias_A = true)
        )
        sol_tri = solve!(cache_tri)
        @test sol_tri.retcode == ReturnCode.Success
        @test sol_tri.u ≈ T_case \ b_case
    end
end

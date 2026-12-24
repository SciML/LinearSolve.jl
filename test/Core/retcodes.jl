using LinearSolve, LinearAlgebra, RecursiveFactorization, SparseArrays, StaticArrays, Test

@testset "Generic factorization failure recovery" begin
    for alias_A in (false, true)
        cache = init(
            LinearProblem([2.0 1.0; 1.0 3.0], [1.0, 2.0]),
            GenericFactorization(lu!); alias = LinearAliasSpecifier(; alias_A)
        )
        @test solve!(cache).retcode == ReturnCode.Success
        cache.A = ones(2, 2)
        @test solve!(cache).retcode == ReturnCode.Failure
        if !alias_A
            @test cache.A == ones(2, 2)
        end
        @test solve!(cache).retcode == ReturnCode.Failure
        cache.A = [4.0 2.0; 1.0 3.0]
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [-0.1, 0.7]
    end
    @testset "Callback with alias_A = $alias_A" for alias_A in (false, true)
        invalid = Ref(false)
        settings_error = ArgumentError("scaling settings contain Infs or NaNs")
        factor = function (A)
            invalid[] && throw(settings_error)
            return lu(A)
        end
        A = [2.0 1.0; 1.0 3.0]
        cache = init(
            LinearProblem(A, [1.0, 2.0]), GenericFactorization(factor);
            alias = LinearAliasSpecifier(; alias_A)
        )
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [0.2, 0.6]
        @test A == [2.0 1.0; 1.0 3.0]

        invalid[] = true
        cache.A = [4.0 2.0; 1.0 3.0]
        @test_throws settings_error solve!(cache)
        @test_throws settings_error solve!(cache)
        @test cache.A == [4.0 2.0; 1.0 3.0]
        invalid[] = false
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [-0.1, 0.7]
        cache.A = [NaN 1.0; 1.0 3.0]
        @test solve!(cache).retcode == ReturnCode.Failure
    end
end

@testset "Generic factorization preserves matrix wrappers" begin
    factor = (W::Union{Transpose, Adjoint}) -> factorize(W)
    @testset "$wrapper" for (wrapper, data, b) in (
            (transpose, [4.0 2.0; 1.0 3.0], [6.0, 8.0]),
            (adjoint, ComplexF64[4 + im 2 - im; 1 + im 3], ComplexF64[6 - 3im, 8 + im]),
        )
        A = wrapper(copy(data))
        @testset "$(typeof(alg.fact_alg))" for alg in (GenericFactorization(), GenericFactorization(factor))
            cache = init(LinearProblem(A, b), alg)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ [1, 2]
            @test parent(A) == parent(cache.A) == data

            A2 = wrapper(2 .* data)
            cache.A = A2
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ [0.5, 1]
            @test parent(A2) == parent(cache.A) == 2 .* data
        end
    end
end

@testset "Non-finite wrapped dense factorization and recovery" begin
    @testset "$wrapper with $(alg.fact_alg)" for wrapper in (transpose, adjoint),
            alg in (GenericFactorization(), GenericFactorization(lu))
        b = [1.0, 2.0]
        cache = init(LinearProblem(wrapper([2.0 0.0; 0.0 3.0]), b), alg)
        @test solve!(cache).retcode == ReturnCode.Success

        cache.A = wrapper([Inf 0.0; 0.0 3.0])
        @test solve!(cache).retcode == ReturnCode.Failure

        cache.A = wrapper([1.0 0.0; 0.0 4.0])
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [1.0, 0.5]
    end
end

@testset "Generic factorization dispatches on an aliased view" begin
    M = [4.0 2.0 9.0; 1.0 3.0 9.0; 8.0 8.0 9.0]
    A = view(M, 1:2, 1:2)
    f(A::SubArray) = lu(A)
    cache = init(
        LinearProblem(A, [1.0, 2.0]), GenericFactorization(f);
        alias = LinearAliasSpecifier(alias_A = true)
    )
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ [-0.1, 0.7]

    M[1, 1] = 2
    cache.A = A
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ [-0.25, 0.75]
end

@testset "Configured in-place factorization receives the aliased matrix" begin
    operand = Ref{Matrix{Float64}}()
    function f(A)
        operand[] = A
        return lu!(A; check = false)
    end
    W = [2.0 1.0; 1.0 3.0]
    cache = init(
        LinearProblem(W, [1.0, 2.0]), GenericFactorization(f);
        alias = LinearAliasSpecifier(alias_A = true)
    )
    @test operand[] === W
    for (A, expected) in (([4.0 2.0; 1.0 3.0], [-0.1, 0.7]), ([2.0 2.0; 1.0 3.0], [-0.25, 0.75]))
        copyto!(W, A)
        cache.A = W
        sol = solve!(cache)
        @test operand[] === W
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ expected
    end
end

@testset "Generic LDLt zero pivot and recovery" begin
    A = SymTridiagonal([2.0, 3.0], [1.0])
    cache = init(LinearProblem(A, [1.0, 2.0]), GenericFactorization(ldlt))
    @test solve!(cache).retcode == ReturnCode.Success
    cache.A = SymTridiagonal([0.0, 1.0], [1.0])
    @test solve!(cache).retcode == ReturnCode.Failure
    cache.A = A
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ [0.2, 0.6]
end

@testset "Triangular and CSC finiteness" begin
    b = [1.0, 2.0]
    @testset "$wrapper" for (wrapper, good, bad, expected) in (
            (UpperTriangular, [4.0 1.0; NaN 2.0], [Inf 1.0; NaN 2.0], [0.0, 1.0]),
            (LowerTriangular, [2.0 NaN; 1.0 3.0], [Inf NaN; 1.0 3.0], [0.5, 0.5]),
            (UnitUpperTriangular, [NaN 1.0; NaN Inf], [NaN Inf; NaN Inf], [-1.0, 2.0]),
            (UnitLowerTriangular, [NaN NaN; 1.0 Inf], [NaN NaN; Inf Inf], [1.0, 1.0]),
            (sparse, [4.0 1.0; 0.0 2.0], [Inf 1.0; 0.0 2.0], [0.0, 1.0]),
        )
        cache = init(LinearProblem(wrapper(good), b), GenericFactorization())
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ expected
        cache.A = wrapper(bad)
        @test solve!(cache).retcode == ReturnCode.Failure
        cache.A = wrapper(good)
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ expected
    end
    @test solve(LinearProblem(sparse([Inf 1.0; 0.0 2.0]), b), GenericFactorization()).retcode ==
        ReturnCode.Failure
end

alglist = (
    LUFactorization,
    QRFactorization,
    KrylovJL_GMRES,
    GenericLUFactorization,
    RFLUFactorization,
    SVDFactorization,
    NormalCholeskyFactorization,
    KrylovJL_CRAIGMR,
    KrylovJL_LSMR,
)

@testset "Success" begin
    for alg in alglist
        A = [2.0 1.0; -1.0 1.0]
        b = [-1.0, 1.0]
        prob = LinearProblem(A, b)
        linsolve = init(prob, alg())
        sol = solve!(linsolve)
        @test SciMLBase.successful_retcode(sol.retcode)
    end
end

lualgs = (
    LUFactorization(),
    QRFactorization(),
    GenericLUFactorization(),
    LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.LUFactorization; safetyfallback = false
    ),
    RFLUFactorization(),
    NormalCholeskyFactorization(),
    SimpleLUFactorization(),
)
@testset "Singular" begin
    for alg in lualgs
        @show alg
        A = [1.0 1.0; 1.0 1.0]
        b = [-1.0, 1.0]
        prob = LinearProblem(A, b)
        linsolve = init(prob, alg)
        sol = solve!(linsolve)
        if alg isa NormalCholeskyFactorization
            # This is a known and documented incorrectness in NormalCholeskyFactorization
            # due to numerical instability in its method that is fundamental.
            @test SciMLBase.successful_retcode(sol.retcode)
        else
            @test !SciMLBase.successful_retcode(sol.retcode)
            @test sol.retcode === ReturnCode.Singular
        end
    end
end

@testset "SimpleLUFactorization recovers after a singular A" begin
    cache = init(LinearProblem([1.0 2.0; 2.0 4.0], [1.0, 1.0]), SimpleLUFactorization())
    @test solve!(cache).retcode == ReturnCode.Singular
    @test solve!(cache; adjoint = true).retcode == ReturnCode.Singular
    A = [2.0 1.0; -1.0 1.0]
    cache.A = copy(A)
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ A \ [1.0, 1.0]
end

@testset "Unpivoted direct solver failures" begin
    A = [0.0 1.0; 1.0 0.0]
    b = [1.0, 2.0]
    alias = LinearAliasSpecifier(alias_A = true)
    for alg in (
            LUFactorization(; pivot = NoPivot()), GenericLUFactorization(NoPivot()),
            RFLUFactorization(; pivot = Val(false)),
            GenericFactorization(A -> lu(A, NoPivot(); check = false)),
            SimpleLUFactorization(false),
        )
        @test solve(LinearProblem(copy(A), b), alg; alias).retcode == ReturnCode.Failure
    end
    sol = solve(LinearProblem(copy(A), b), LUFactorization())
    @test sol.retcode == ReturnCode.Success
    @test sol.u == [2.0, 1.0]

    prob32 = LinearProblem(Float32.(A), Float32.(b))
    @test solve(prob32, RF32MixedLUFactorization(; pivot = Val(false))).retcode === ReturnCode.Failure
    sol32 = solve(prob32, RF32MixedLUFactorization(; pivot = Val(true)))
    @test sol32.retcode === ReturnCode.Success
    @test sol32.u == Float32[2.0, 1.0]

    A = [1.0 0.0; 1.0 0.0; 0.0 0.0]
    b = [2.0, 2.0, 0.0]
    sol = solve(LinearProblem(copy(A), b), QRFactorization())
    @test sol.retcode == ReturnCode.Singular
    if !SciMLBase.successful_retcode(sol)
        sol = solve(LinearProblem(copy(A), b), QRFactorization(ColumnNorm()))
    end
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ [2.0, 0.0]
end

@testset "Normal equations can lose rank on full-rank input" begin
    A = [1.0 1.0; 0.0 2.0^-30; 0.0 0.0]
    b = [2.0, 2.0^-30, 0.0]
    @test solve(LinearProblem(copy(A), b), NormalCholeskyFactorization()).retcode == ReturnCode.Failure
    sol = solve(LinearProblem(copy(A), b), QRFactorization(ColumnNorm()))
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ [1.0, 1.0]
end

rankdeficientalgs = (
    QRFactorization(LinearAlgebra.ColumnNorm()),
    KrylovJL_GMRES(),
    SVDFactorization(),
    KrylovJL_CRAIGMR(),
    KrylovJL_LSMR(),
    LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization),
)

@testset "Rank Deficient Success" begin
    for alg in rankdeficientalgs
        @show alg
        A = [1.0 1.0; 1.0 1.0]
        b = [-1.0, 1.0]
        prob = LinearProblem(A, b)
        linsolve = init(prob, alg)
        sol = solve!(linsolve)
        @test SciMLBase.successful_retcode(sol.retcode)
    end
end

@testset "Default dense QR fallback rejects non-finite updates" begin
    @testset "$alg" for alg in (
            nothing,
            LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization),
            LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.GenericLUFactorization),
        )
        A = [3.0 1.0; 0.0 3.0]
        b = [4.0, 3.0]
        @testset "$bad_entry" for bad_entry in (Inf, NaN)
            cache = init(LinearProblem(copy(A), copy(b)), alg)
            @test solve!(cache).retcode == ReturnCode.Success

            cache.A = [bad_entry 1.0; 0.0 3.0]
            @test solve!(cache).retcode == ReturnCode.Failure
            reinit!(cache; b = 2 .* b)
            @test solve!(cache).retcode == ReturnCode.Failure

            reinit!(cache; A = 2 .* A)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ [1.0, 1.0]
        end

        sol = solve(LinearProblem(ones(2, 2), [2.0, 2.0]), alg)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [1.0, 1.0]
    end
end

staticarrayalgs = (
    DirectLdiv!(),
    LUFactorization(),
    CholeskyFactorization(),
    NormalCholeskyFactorization(),
    SVDFactorization(),
)
@testset "StaticArray Success" begin
    A = Float64[1 2 3; 4 3.5 1.7; 5.2 1.8 9.7]
    A = A * A'
    b = Float64[2, 5, 8]
    prob1 = LinearProblem(SMatrix{3, 3}(A), SVector{3}(b))
    sol = solve(prob1)
    @test SciMLBase.successful_retcode(sol.retcode)

    for alg in staticarrayalgs
        sol = solve(prob1, alg)
        @test SciMLBase.successful_retcode(sol.retcode)
    end

    @test_broken sol = solve(prob1, QRFactorization()) # Needs StaticArrays `qr` fix
end

@testset "Failure and singular return codes for invalid factorizations" begin
    b = [1.0, 2.0]
    singular = ones(2, 2)
    algs = (
        LUFactorization(), GenericLUFactorization(), GESVFactorization(),
        GenericFactorization(lu!), GenericFactorization(lu),
        GenericFactorization(qr), GenericFactorization(),
    )
    for A in ([1.0 NaN; 2.0 3.0], [1.0 Inf; 2.0 3.0], singular)
        for alg in algs
            # `GenericFactorization()` (`factorize`) factorizes eagerly in
            # `init_cacheval`, so a singular matrix still throws at `init`;
            # its `solve!`-time behaviour is covered by the refactorization
            # cases below.
            if A === singular && alg isa GenericFactorization{typeof(factorize)}
                continue
            end
            sol = solve(LinearProblem(copy(A), copy(b)), alg)
            reports_singular = alg isa Union{
                LUFactorization, GenericLUFactorization, GESVFactorization,
                GenericFactorization{typeof(qr)},
            }
            expected = A === singular && reports_singular ?
                ReturnCode.Singular : ReturnCode.Failure
            @test sol.retcode == expected
        end
    end

    # A non-finite right-hand side cannot produce a successful solve.
    for alg in algs
        sol = solve(LinearProblem([2.0 1.0; 1.0 3.0], [NaN, 2.0]), alg)
        @test sol.retcode == ReturnCode.Failure
    end

    # Refactorization must report an unsuccessful retcode so the caller can
    # reject the step (for example, on an invalid ODE W-matrix).
    for alg in (
            LUFactorization(), GenericLUFactorization(),
            GenericFactorization(lu!), GenericFactorization(lu),
            GenericFactorization(),
        )
        cache = init(LinearProblem([2.0 1.0; 1.0 3.0], copy(b)), alg)
        @test solve!(cache).retcode == ReturnCode.Success
        cache.A = [1.0 NaN; 2.0 3.0]
        @test solve!(cache).retcode == ReturnCode.Failure
        cache.A = copy(singular)
        expected = alg isa GenericFactorization ? ReturnCode.Failure : ReturnCode.Singular
        @test solve!(cache).retcode == expected
    end

    # A wrapped factorization that throws on failure (`PosDefException` from
    # `cholesky` here) is likewise reported through the retcode.
    cache = init(
        LinearProblem([2.0 1.0; 1.0 2.0], copy(b)), GenericFactorization(cholesky)
    )
    @test solve!(cache).retcode == ReturnCode.Success
    cache.A = [1.0 2.0; 2.0 1.0]
    @test solve!(cache).retcode == ReturnCode.Failure

    # Well-posed solves are unchanged.
    for alg in algs
        sol = solve(LinearProblem([2.0 1.0; 1.0 3.0], copy(b)), alg)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [0.2, 0.6]
    end
end

@testset "StaticArray Singular" begin
    A2 = SA[0.0 0.0; 1.0 -1.0]
    A4 = SMatrix{4, 4}(
        [
            1.0 2.0 3.0 4.0
            2.0 4.0 6.0 8.0
            0.0 1.0 0.0 1.0
            1.0 0.0 1.0 0.0
        ]
    )
    for (A, b, B) in (
            (A2, SA[1.0, 2.0], SMatrix{2, 2}(1.0I)),
            (A4, SA[1.0, 2.0, 3.0, 4.0], SMatrix{4, 4}(1.0I)),
        )
        for rhs in (b, B)
            # Default alg rescues singular LU with an SVD least-squares solve,
            # returning the finite min-norm pseudo-solution (like the dense
            # default's pivoted-QR rescue).
            sol = solve(LinearProblem(A, rhs))
            @test SciMLBase.successful_retcode(sol.retcode)
            @test all(isfinite, sol.u)
            @test sol.u isa (rhs isa SVector ? SVector : SMatrix)
            @test sol.u ≈ pinv(Matrix(A)) * (rhs isa SVector ? Vector(rhs) : Matrix(rhs))

            # Explicit LUFactorization reports Singular without throwing,
            # matching the dense LUFactorization behavior on singular input.
            sole = solve(LinearProblem(A, rhs), LUFactorization())
            @test sole.retcode == ReturnCode.Singular
            @test all(isfinite, sole.u)
        end
    end

    # Nonsingular static solves match `\` (up to FMA contraction differences
    # in StaticArrays' inlined small-size formulas, per review the check is
    # allowed to inline rather than preserving bit-identity)
    A2n = SA[2.0 1.0; 1.0 3.0]
    A4n = SMatrix{4, 4}(
        [
            4.0 1.0 0.0 2.0
            1.0 5.0 1.0 0.0
            0.0 1.0 6.0 1.0
            2.0 0.0 1.0 7.0
        ]
    )
    for (A, b, B) in (
            (A2n, SA[1.0, 2.0], SA[1.0 0.5; 2.0 1.5]),
            (
                A4n, SA[1.0, 2.0, 3.0, 4.0],
                SMatrix{4, 2}([1.0 0.5; 2.0 1.5; 3.0 2.5; 4.0 3.5]),
            ),
        )
        for rhs in (b, B)
            @test solve(LinearProblem(A, rhs)).u ≈ A \ rhs rtol = 4 * eps()
            @test solve(LinearProblem(A, rhs), LUFactorization()).u === lu(A) \ rhs
        end
    end

    # GESVFactorization on static problems: the static analog of the dense
    # gesv driver — one-shot solve, Singular through the retcode on singular,
    # no SVD rescue.
    for (A, b) in ((A2n, SA[1.0, 2.0]), (A4n, SVector{4}(1.0:4.0)))
        sol = solve(LinearProblem(A, b), GESVFactorization())
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ A \ b rtol = 4 * eps()
    end
    B2 = SMatrix{2, 2}(1.0I)
    @test solve(LinearProblem(A2n, B2), GESVFactorization()).u ≈ A2n \ B2
    As2 = SA[0.0 0.0; 1.0 -1.0]
    As4 = SMatrix{4, 4}([1.0 2.0 3.0 4.0; 2.0 4.0 6.0 8.0; 0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0])
    for (As, b) in ((As2, SA[1.0, 2.0]), (As4, SVector{4}(1.0:4.0)))
        sol = solve(LinearProblem(As, b), GESVFactorization())
        @test sol.retcode == ReturnCode.Singular
        @test all(iszero, sol.u)
    end
    @test_throws ArgumentError solve(
        LinearProblem(SMatrix{3, 2}(ones(3, 2)), SA[1.0, 2.0, 3.0]), GESVFactorization()
    )

    # Non-square static problems are unchanged by the singular handling
    Ans = SMatrix{3, 2}([1.0 2.0; 3.0 4.0; 5.0 6.0])
    bns = SA[1.0, 2.0, 3.0]
    solns = solve(LinearProblem(Ans, bns))
    @test SciMLBase.successful_retcode(solns.retcode)
    @test solns.u ≈ Matrix(Ans) \ Vector(bns)
end


struct FinitenessCountFloat <: AbstractFloat
    value::Float64
end
const finiteness_checks = Ref(0)
Base.zero(::Type{FinitenessCountFloat}) = FinitenessCountFloat(0.0)
Base.conj(x::FinitenessCountFloat) = x
Base.real(x::FinitenessCountFloat) = x
function Base.isfinite(x::FinitenessCountFloat)
    finiteness_checks[] += 1
    return isfinite(x.value)
end

@testset "Structured factorization finiteness" begin
    @testset "Active SymTridiagonal storage" begin
        for padding in (NaN, Inf, -Inf), n in (1, 2, 4)
            A = SymTridiagonal(fill(2.0, n), [fill(-0.5, n - 1); padding])
            b = ones(n)
            for alg in (GenericFactorization(), GenericFactorization(ldlt))
                sol = solve(LinearProblem(A, b), alg)
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ Matrix(A) \ b
            end
        end
    end

    @testset "Sparse symmetric finiteness traversal" begin
        for n in (32, 64), wrapper in (Symmetric, Hermitian), uplo in (:U, :L)
            P = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(4.0, n), 1 => fill(-1.0, n - 1))
            counted = SparseMatrixCSC(
                n, n, copy(P.colptr), copy(rowvals(P)), FinitenessCountFloat.(nonzeros(P))
            )
            finiteness_checks[] = 0
            @test LinearSolve._matrix_allfinite(wrapper(counted, uplo))
            @test finiteness_checks[] <= nnz(P)

            i, j = uplo == :U ? (2, 1) : (1, 2)
            P[i, j] = NaN
            A = wrapper(P, uplo)
            @test LinearSolve._matrix_allfinite(A)
            sol = solve(LinearProblem(A, ones(n)), GenericFactorization())
            @test sol.retcode == ReturnCode.Success
            @test A * sol.u ≈ ones(n)
            cache = init(LinearProblem(A, ones(n)), GenericFactorization())
            P[j, i] = Inf
            cache.A = A
            @test !LinearSolve._matrix_allfinite(A)
            @test solve!(cache).retcode == ReturnCode.Failure
        end
    end
end

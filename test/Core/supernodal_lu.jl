# Internal tests for the vendored SupernodalLU solver (src/SupernodalLU):
# the pure-Julia supernodal left-right-looking LU of Schenk & Gärtner.
# The LinearSolve-level algorithm surface is covered in basictests.jl and
# resolve.jl; these exercise the solver's own invariants.

using LinearSolve, SparseArrays, LinearAlgebra, Random, Test
using RecursiveFactorization        # activates the RF/TriangularSolve kernels
const SNLU = LinearSolve.SupernodalLU

Random.seed!(42)

function poisson2d(k)
    n = k * k
    Is = Int[]; Js = Int[]; V = Float64[]
    idx(i, j) = (j - 1) * k + i
    for j in 1:k, i in 1:k
        c = idx(i, j)
        push!(Is, c); push!(Js, c); push!(V, 4.0)
        i > 1 && (push!(Is, c); push!(Js, idx(i - 1, j)); push!(V, -1.0))
        i < k && (push!(Is, c); push!(Js, idx(i + 1, j)); push!(V, -1.0))
        j > 1 && (push!(Is, c); push!(Js, idx(i, j - 1)); push!(V, -1.0))
        j < k && (push!(Is, c); push!(Js, idx(i, j + 1)); push!(V, -1.0))
    end
    return sparse(Is, Js, V, n, n)
end

function poisson3d(k)
    n = k^3
    Is = Int[]; Js = Int[]; V = Float64[]
    idx(i, j, l) = ((l - 1) * k + (j - 1)) * k + i
    for l in 1:k, j in 1:k, i in 1:k
        c = idx(i, j, l)
        push!(Is, c); push!(Js, c); push!(V, 6.0)
        for (di, dj, dl) in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
            ii, jj, ll = i + di, j + dj, l + dl
            if 1 <= ii <= k && 1 <= jj <= k && 1 <= ll <= k
                push!(Is, c); push!(Js, idx(ii, jj, ll)); push!(V, -1.0)
            end
        end
    end
    return sparse(Is, Js, V, n, n)
end

@testset "factor identity A[p,q] = L*U" begin
    for A in (
            sprand(60, 60, 0.15) + 10I,
            poisson2d(15),
            spdiagm(-1 => fill(-1.0, 39), 0 => fill(2.5, 40), 1 => fill(-1.3, 39)),
        )
        F = SNLU.snlu(A; matching = false)
        @test norm(Matrix(A[F.p, F.q]) - Matrix(F.L) * Matrix(F.U)) <=
            1.0e-12 * norm(Matrix(A))
        @test SNLU.nperturbed(F) == 0
        b = randn(size(A, 1))
        x = similar(b)
        SNLU.solve!(x, F, b)
        @test norm(A * x - b) <= 1.0e-11 * norm(b)
    end
end

@testset "allocation-free solve; bounded refactorization allocation" begin
    A = poisson2d(40)
    n = size(A, 1)
    b = randn(n)
    x = similar(b)
    F = SNLU.snlu(A)
    SNLU.snlu!(F, A)
    SNLU.solve!(x, F, b)
    # Solves allocate nothing.  Refactorization allocates only the small
    # `LinearSolution` object each dense block cache's `solve!` returns —
    # a fixed ~64 B per cached supernode, independent of problem size.
    @test (@allocated SNLU.solve!(x, F, b)) == 0
    ncache = length(F.bcaches)
    @test (@allocated SNLU.snlu!(F, A)) <= 128 * max(ncache, 1)
    # with the dense caches disabled the built-in kernel is fully allocation-free
    Fb = SNLU.snlu(A; dense_threshold = typemax(Int))
    SNLU.snlu!(Fb, A)
    @test (@allocated SNLU.snlu!(Fb, A)) == 0
end

@testset "auto refinement only for perturbed pivots" begin
    # MC64 matching improves conditioning, so a matched factor with no
    # perturbed pivot needs no refinement (refining there cost ~2.1x/solve).
    n = 400
    P = sparse(collect(n:-1:1), collect(1:n), 2.0 .+ rand(n), n, n)
    Fm = SNLU.snlu(P)
    @test Fm.matched
    @test SNLU.nperturbed(Fm) == 0
    @test SNLU._auto_refine(Fm) == 0
    b = randn(n)
    x = similar(b)
    SNLU.solve!(x, Fm, b)
    @test norm(P * x - b) <= 1.0e-12 * norm(b)
    # a perturbed factor still refines
    D = 10.0 .^ range(-9, 9; length = 200)
    Ap = spdiagm(0 => D, 1 => fill(1.0e-9, 199), -1 => fill(1.0e-9, 199))
    Fp = SNLU.snlu(Ap; matching = false, check = false)
    @test SNLU.nperturbed(Fp) > 0
    @test SNLU._auto_refine(Fp) == 3
    # `refine` resolves by dispatch, so an unknown symbol says what is accepted
    # instead of reaching `Int(::Symbol)`
    @test SNLU._refine_steps(Fp, 2) == 2
    @test SNLU._refine_steps(Fp, :auto) == 3
    bp = randn(size(Ap, 1))
    @test_throws ArgumentError SNLU.solve!(similar(bp), Fp, bp; refine = :bogus)
end

@testset "unrefined poor solve is measured and refined" begin
    # Zero perturbed pivots, unrefined ber ~1e-9; solve path refines to working precision.
    rng = MersenneTwister(1001)
    n = 600
    A = sprand(rng, n, n, 0.02)
    nz = nonzeros(A)
    nz .= sign.(nz) .* (10.0 .^ (16 .* rand(rng, length(nz)) .- 8))
    A = A + spdiagm(0 => (10.0 .^ (12 .* rand(rng, n) .- 6)))
    b = Vector(A * ones(n))
    cache = init(LinearProblem(A, b), SupernodalLUFactorization())
    sol = solve!(cache)
    @test SNLU.nperturbed(cache.cacheval) == 0
    @test sol.retcode == ReturnCode.Success
    function backward_error(y)
        r = A * y - b
        return max(
            norm(r) / (opnorm(A, 1) * norm(y) + norm(b)),
            norm(r, Inf) / (opnorm(A, Inf) * norm(y, Inf) + norm(b, Inf)),
        )
    end
    @test backward_error(SNLU.solve(cache.cacheval, b; refine = 0)) > n * eps(Float64)
    ber = backward_error(sol.u)
    @test ber <= 100 * n * eps(Float64)
    @test ber <= n * eps(Float64)
end

@testset "multi-RHS solve measures every column" begin
    # matching=false perturbs pivots that refinement cannot recover (UMFPACK/KLU succeed).
    D = 10.0 .^ range(-9, 9; length = 200)
    A = spdiagm(0 => D, 1 => fill(1.0e-9, 199), -1 => fill(1.0e-9, 199))
    B = Matrix(Float64.(reshape(1:(200 * 3), 200, 3)))
    cache = init(LinearProblem(A, B), SupernodalLUFactorization(matching = false))
    sol = solve!(cache)
    @test SNLU.nperturbed(cache.cacheval) > 0
    @test sol.retcode == ReturnCode.APosterioriSafetyFailure

    # A bad column beyond column 1 must still trip the gate.
    n = 80
    Ag = sprand(MersenneTwister(7), n, n, 0.05) + 10.0 * I
    Bg = randn(MersenneTwister(8), n, 3)
    cacheg = init(LinearProblem(Ag, Bg), SupernodalLUFactorization())
    solg = solve!(cacheg)
    @test solg.retcode == ReturnCode.Success
    Fg = cacheg.cacheval
    tolg = n * eps(Float64)
    Y = copy(solg.u)
    @test LinearSolve._snlu_backward_error_max(Fg, view(Y, :, 1), view(Bg, :, 1)) <= tolg
    Y[:, 3] .+= 1.0
    @test LinearSolve._snlu_backward_error_max(Fg, Y, Bg) > tolg
    @test LinearSolve._snlu_backward_error_max(Fg, view(Y, :, 1:2), view(Bg, :, 1:2)) <= tolg
end

@testset "backward error with overflowing matrix norms" begin
    A = sparse(fill(1.0e308, 2, 2))
    b = [1.0, 2.0]
    alg = SupernodalLUFactorization(matching = false)
    cache = init(LinearProblem(A, b), alg)
    sol = solve!(cache)
    Abig, xbig, bbig = BigFloat.(Matrix(A)), BigFloat.(sol.u), BigFloat.(b)
    rbig = Abig * xbig - bbig
    ber2 = norm(rbig) / (opnorm(Abig, 1) * norm(xbig) + norm(bbig))
    beri = norm(rbig, Inf) / (opnorm(Abig, Inf) * norm(xbig, Inf) + norm(bbig, Inf))
    @test beri > 2 * eps(Float64)
    @test LinearSolve._snlu_backward_error_max(cache.cacheval, sol.u, b) ≈ Float64(max(ber2, beri))
    @test sol.retcode == ReturnCode.APosterioriSafetyFailure

    A = sparse([1.0e308 1.0e308; 0.0 1.0e308])
    b = [2.0, 1.0]
    sol = solve(LinearProblem(A, b), alg)
    @test sol.retcode == ReturnCode.Success
    @test A * sol.u ≈ b

    a = ldexp(1.0, 1023)
    A = sparse([a a; 0.0 a])
    F = SNLU.snlu(A; matching = false)
    x = [ldexp(1.0 + 2.0^-20, -1023), ldexp(1.0, -1023)]
    @test norm(A * x - b, Inf) == 2.0^-20
    ber = setprecision(BigFloat, 16) do
        LinearSolve._snlu_backward_error_max(F, x, b)
    end
    @test ber > 2 * eps(Float64)
    @test setprecision(BigFloat, 16) do
        accurate = solve(LinearProblem(A, b), alg)
        accurate.retcode == ReturnCode.Success && iszero(A * accurate.u - b)
    end
end

@testset "same-pattern refactorization refreshes both backward-error norms" begin
    A = sparse([4.0 2.0; 1.0 5.0])
    b = A * ones(2)
    cache = init(LinearProblem(A, b), SupernodalLUFactorization(matching = false))
    @test solve!(cache).retcode == ReturnCode.Success
    F = cache.cacheval
    @test F.anorm1 == opnorm(Matrix(A), 1) == 7
    @test F.anorminf == opnorm(Matrix(A), Inf) == 6

    A2 = sparse([4.0 1.0; 8.0 6.0])
    cache.A = A2
    @test solve!(cache).retcode == ReturnCode.Success
    @test cache.cacheval === F
    @test F.anorm1 == opnorm(Matrix(A2), 1) == 12
    @test F.anorminf == opnorm(Matrix(A2), Inf) == 14
    @test A2 * cache.u ≈ b
end

@testset "zero rows must be consistent with every RHS" begin
    A = spdiagm(0 => [1.0, 0.0])
    alg = SupernodalLUFactorization(matching = false, eps_pivot = 1.0e-18)
    compatible = [1.0, 0.0]
    incompatible = [0.0, 1.0]
    sol = solve(LinearProblem(A, compatible), alg)
    @test sol.retcode == ReturnCode.Success
    @test A * sol.u ≈ compatible
    @test solve(LinearProblem(A, incompatible), alg).retcode == ReturnCode.Infeasible
    A_with_stored_zero = SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], [1.0, 0.0])
    cache = init(
        LinearProblem(A_with_stored_zero, incompatible), alg;
        assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.None)
    )
    @test solve!(cache).retcode == ReturnCode.Infeasible
    F = cache.cacheval
    cache.A = spdiagm(0 => [1.0, 2.0])
    @test solve!(cache).retcode == ReturnCode.Success
    @test cache.cacheval === F
    cache.A = A_with_stored_zero
    @test solve!(cache).retcode == ReturnCode.Infeasible
    @test cache.cacheval === F
    @test solve(LinearProblem(A, hcat(compatible, incompatible)), alg).retcode ==
        ReturnCode.Infeasible
end

@testset "refinement can reuse only an initialized iterate" begin
    A = spdiagm(0 => [2.0, 4.0])
    F = SNLU.snlu(A; matching = false)
    for b in ([2.0, 4.0], [2.0 4.0; 4.0 8.0])
        @test_throws MethodError SNLU.solve(F, b; resolve = false, refine = 0)
        @test A * SNLU.solve(F, b; refine = 0) ≈ b
        x = fill(0.25, size(b))
        @test SNLU.solve!(x, F, b; resolve = false, refine = 0) === x
        @test all(==(0.25), x)
        SNLU.solve!(x, F, b; resolve = false, refine = 1)
        @test A * x ≈ b
    end
end

@testset "perturbed solves must satisfy each right-hand side" begin
    A = sparse(ones(2, 2))
    alg = SupernodalLUFactorization(matching = false, eps_pivot = 1.0e-18)
    compatible = [2.0, 2.0]
    incompatible = [1.0, 2.0]
    sol = solve(LinearProblem(A, compatible), alg)
    @test sol.retcode == ReturnCode.Success
    @test A * sol.u ≈ compatible
    @test solve(LinearProblem(A, incompatible), alg).retcode == ReturnCode.Infeasible
    @test solve(LinearProblem(A, hcat(compatible, incompatible)), alg).retcode ==
        ReturnCode.Infeasible

    tiny = nextfloat(0.0)
    @test solve(LinearProblem(A, [tiny, 2 * tiny]), alg).retcode == ReturnCode.Infeasible
end

@testset "perturbed solves with an overflowing RHS norm" begin
    A = spdiagm(0 => [3.0, 3.0, 0.0])
    t = prevfloat(1.5e308)
    b = [t, t, 0.0]
    alg = SupernodalLUFactorization(matching = false)
    @test isinf(norm(b))
    cache = init(LinearProblem(A, b), alg)
    sol = solve!(cache)
    @test SNLU.nperturbed(cache.cacheval) > 0
    expected = abs(BigFloat(3) * BigFloat(sol.u[1]) - BigFloat(t)) / BigFloat(t)
    @test 0 < expected < eps(Float64)
    @test sol.retcode == ReturnCode.Success
    @test solve(LinearProblem(A, [t, t, 1.0]), alg).retcode == ReturnCode.Infeasible
end

@testset "backward error with subnormal denominators" begin
    tiny = nextfloat(0.0)
    A = spdiagm(0 => [1.5])
    b = [2 * tiny]
    alg = SupernodalLUFactorization(matching = false)
    cache = init(LinearProblem(A, b), alg)
    sol = solve!(cache)
    abig, xbig, bbig = BigFloat(A[1, 1]), BigFloat(sol.u[1]), BigFloat(b[1])
    ber = abs(abig * xbig - bbig) / (abs(abig) * abs(xbig) + abs(bbig))
    @test ber == BigFloat(1) / 7
    @test LinearSolve._snlu_backward_error_max(cache.cacheval, sol.u, b) ≈ Float64(ber)
    @test sol.retcode == ReturnCode.APosterioriSafetyFailure

    sol = solve(LinearProblem(spdiagm(0 => [2.0]), b), alg)
    @test sol.retcode == ReturnCode.Success
    @test sol.u == [tiny]
end

@testset "residual check does not allocate a work vector" begin
    # The post-solve residual check on a perturbed factor used to allocate a
    # fresh n-vector (8n+104 = 2504 B at n=300); it now writes into the
    # factor-owned buffer.  The bound (not == 0) tolerates the small
    # `LinearSolution` each `solve!` returns, which the compiler elides only
    # on some versions/platforms — it is still an order of magnitude below
    # the old per-solve cost.
    n = 300
    Z = sprand(n, n, 0.02) + 1.0e-14I
    cache = init(LinearProblem(Z, randn(n)), SupernodalLUFactorization())
    solve!(cache)
    resolve(c) = solve!(c)
    resolve(cache)
    resolve(cache)
    @test (@allocated resolve(cache)) < 256
end

@testset "block caches are concretely typed and inference-clean" begin
    A = poisson2d(70)
    F = SNLU.snlu(A)
    @test length(F.bcaches) > 0
    # the caches stay out of the factorization type, so it is fully concrete
    # and inferable - which the sparse default solver depends on, since it
    # holds a SupernodalLUFactor in one of its cacheval slots
    @test typeof(F) === SNLU.SupernodalLUFactor{Float64, Int}
    @test isconcretetype(typeof(F))
    @test count(!iszero, F.bcacheidx) == length(F.bcaches)
    @test isconcretetype(typeof(F))
    b = randn(size(A, 1))
    x = similar(b)
    @inferred SNLU.solve!(x, F, b)
    @test norm(A * x - b) <= 1.0e-11 * norm(b)
    # element types that never cache a block collapse to Vector{Nothing}
    T = spdiagm(0 => fill(big"4.0", 30), 1 => fill(big"-1.0", 29), -1 => fill(big"-1.0", 29))
    Fb = SNLU.snlu(T)
    @test isempty(Fb.bcaches)
    @test all(iszero, Fb.bcacheidx)
    @test isconcretetype(typeof(Fb))
    # the LinearSolve cacheval prototype must have the same type as a real
    # factorization, for every dense_alg setting
    As = sparse(1.0I, 2000, 2000) + spdiagm(1 => fill(0.1, 1999))
    bs = randn(2000)
    algs = [
        SupernodalLUFactorization(),
        SupernodalLUFactorization(dense_alg = LUFactorization()),
        SupernodalLUFactorization(dense_alg = GenericLUFactorization()),
    ]
    if Base.get_extension(LinearSolve, :LinearSolveBLISExt) !== nothing
        push!(algs, SupernodalLUFactorization(dense_alg = BLISLUFactorization()))
    end
    LinearSolve.usemkl && push!(algs, SupernodalLUFactorization(dense_alg = MKLLUFactorization()))
    LinearSolve.appleaccelerate_isavailable() &&
        push!(algs, SupernodalLUFactorization(dense_alg = AppleAccelerateLUFactorization()))
    LinearSolve.useopenblas &&
        push!(algs, SupernodalLUFactorization(dense_alg = OpenBLASLUFactorization()))
    for alg in algs
        cache = init(LinearProblem(As, bs), alg)
        sol = solve!(cache)
        @test norm(As * sol.u - bs) <= 1.0e-10 * norm(bs)
        cache.A = As
        sol2 = solve!(cache)               # exercises cacheval reassignment
        @test norm(As * sol2.u - bs) <= 1.0e-10 * norm(bs)
    end
end

# The direct-BLAS backends do not keep an `LU` in their cacheval — they keep a
# mutable cache holding the factored matrix and the pivots — so the block
# factorization has to read the factors out of that instead.  The rest of this
# file loads RecursiveFactorization, which makes the *default* dense solver
# resolve to RFLU everywhere, so the backends are named explicitly here: on a
# Mac the default resolves to Apple Accelerate, and without this every `snlu`
# with a supernode at or above `dense_threshold` was a `MethodError`.
@testset "block caches over the direct-BLAS backends" begin
    A = poisson2d(30)
    b = randn(size(A, 1))
    xref = Matrix(A) \ b
    algs = Any[]
    LinearSolve.appleaccelerate_isavailable() &&
        push!(algs, AppleAccelerateLUFactorization())
    LinearSolve.useopenblas && push!(algs, OpenBLASLUFactorization())
    Base.get_extension(LinearSolve, :LinearSolveBLISExt) !== nothing &&
        push!(algs, LinearSolve.BLISLUFactorization())
    @test !isempty(algs)        # every platform has at least one of these
    for alg in algs, threshold in (4, 64)
        F = SNLU.snlu(A; dense_alg = alg, dense_threshold = threshold)
        @test length(F.bcaches) > 0
        x = similar(b)
        SNLU.solve!(x, F, b)
        @test norm(x - xref) <= 1.0e-9 * norm(xref)
        SNLU.snlu!(F, A)                   # refactorize through the same caches
        SNLU.solve!(x, F, b)
        @test norm(x - xref) <= 1.0e-9 * norm(xref)
    end
end

@testset "matching engages on zero/weak diagonals" begin
    n = 40
    P = sparse(collect(n:-1:1), collect(1:n), 2.0 .+ rand(n), n, n)
    F = SNLU.snlu(P)
    @test F.matched
    b = randn(n)
    x = similar(b)
    SNLU.solve!(x, F, P * ones(n))
    @test x ≈ ones(n) rtol = 1.0e-9
    # saddle point
    m, k = 120, 40
    H = sprand(m, m, 0.05) + 10I
    H = (H + H') / 2
    B = sprand(m, k, 0.2) + 0.5 * sparse(1:k, 1:k, 1.0, m, k)
    K = [H B; B' spzeros(k, k)]
    bk = randn(m + k)
    FK = SNLU.snlu(K)
    xk = similar(bk)
    SNLU.solve!(xk, FK, bk)
    @test norm(K * xk - bk) <= 1.0e-10 * norm(bk)
end

@testset "mass-perturbation retry engages matching" begin
    n = 200
    D = 10.0 .^ range(-9, 9; length = n)
    A = spdiagm(0 => D, 1 => fill(1.0e-9, n - 1), -1 => fill(1.0e-9, n - 1))
    F = SNLU.snlu(A; check = false)
    @test F.matched
    @test SNLU.nperturbed(F) == 0
    b = randn(n)
    x = similar(b)
    SNLU.solve!(x, F, b)
    @test norm(A * x - b) <= 1.0e-9 * norm(b)
end

@testset "banded fast path keeps natural ordering" begin
    n = 4000
    bw = 6
    Is = Int[]; Js = Int[]; Vs = Float64[]
    for j in 1:n
        push!(Is, j); push!(Js, j); push!(Vs, 4.0 * bw)
        for d in 1:bw
            j + d <= n || continue
            v = randn()
            push!(Is, j + d); push!(Js, j); push!(Vs, v)
            push!(Is, j); push!(Js, j + d); push!(Vs, v)
        end
    end
    A = sparse(Is, Js, Vs, n, n)
    sym = SNLU.snlu_symbolic(A)
    @test sym.qf == 1:n
end

@testset "threaded matches serial (same pivot sequence)" begin
    A = sprand(6000, 6000, 8 / 6000) + 10I
    Fs = SNLU.snlu(A)
    Ft = SNLU.snlu(A; threaded = true)
    @test Fs.p == Ft.p
    @test Fs.nperturbed == Ft.nperturbed
    ok = true
    for s in eachindex(Fs.W)
        ok &= norm(Fs.W[s] - Ft.W[s]) <= 1.0e-10 * max(norm(Fs.W[s]), 1.0)
    end
    @test ok
end

@testset "generic eltypes" begin
    T = spdiagm(0 => fill(big"4.0", 40), -1 => fill(big"-1.0", 39), 1 => fill(big"-1.0", 39))
    b = BigFloat.(1:40)
    F = SNLU.snlu(T)
    x = similar(b)
    SNLU.solve!(x, F, b)
    @test norm(T * x - b) <= big"1e-60" * norm(b)

    C = sprand(ComplexF64, 60, 60, 0.08) + (3.0 + 1.0im) * I
    bc = randn(ComplexF64, 60)
    Fc = SNLU.snlu(C)
    xc = similar(bc)
    SNLU.solve!(xc, Fc, bc)
    @test norm(C * xc - bc) <= 1.0e-11 * norm(bc)
end

@testset "hand-rolled panel kernels agree with the BLAS path" begin
    # Below PANEL_BLAS_CUTOFF the sweeps use the in-package kernels; the two
    # paths must agree to round-off.  Compare against a factor whose panels
    # are all forced onto the BLAS path via a cutoff of 0.
    for A in (poisson2d(25), sprand(800, 800, 0.01) + 12I)
        n = size(A, 1)
        F = SNLU.snlu(A)
        b = randn(n)
        x = similar(b)
        SNLU.solve!(x, F, b; refine = 0)
        @test norm(A * x - b) <= 1.0e-11 * norm(b)
        @test norm(x - (A \ b)) <= 1.0e-9 * norm(x)
        # multi-RHS goes through the gemm path and must match column-wise
        B = randn(n, 3)
        X = similar(B)
        SNLU.solve!(X, F, B; refine = 0)
        for r in 1:3
            xr = similar(b)
            SNLU.solve!(xr, F, view(B, :, r); refine = 0)
            @test X[:, r] ≈ xr rtol = 1.0e-12
        end
    end
    # a factorization with panels wider than the cutoff exercises both sides
    A3 = poisson3d(16)
    F3 = SNLU.snlu(A3; ordering = :nd)
    widest = maximum(
        F3.sym.sstart[s + 1] - F3.sym.sstart[s] for s in 1:(length(F3.sym.sstart) - 1)
    )
    @test widest >= SNLU.PANEL_BLAS_CUTOFF     # both branches are reached
    b3 = randn(size(A3, 1))
    x3 = similar(b3)
    SNLU.solve!(x3, F3, b3; refine = 0)
    @test norm(A3 * x3 - b3) <= 1.0e-11 * norm(b3)
end

@testset "multi-RHS" begin
    A = sprand(200, 200, 0.03) + 8I
    F = SNLU.snlu(A)
    B = randn(200, 5)
    X = similar(B)
    SNLU.solve!(X, F, B)
    @test norm(A * X - B) <= 1.0e-11 * norm(B)
end

@testset "multi-RHS panel solve tiers" begin
    for np in (8, SNLU.PANEL_BLAS_MIN_NP, SNLU.PANEL_BLAS_MIN_NP + 256), nrhs in (1, 4)
        W = Matrix{Float64}(I, np, np)
        for j in 1:np, i in 1:np
            i == j && continue
            W[i, j] = randn() / sqrt(np)
        end
        Y0 = randn(np, nrhs)
        Y = copy(Y0)
        SNLU._panel_solve_unit_lower!(W, Y, np)
        @test Y ≈ UnitLowerTriangular(W) \ Y0 rtol = 1.0e-12
        copyto!(Y, Y0)
        SNLU._panel_solve_upper!(W, Y, np)
        @test Y ≈ UpperTriangular(W) \ Y0 rtol = 1.0e-12
    end
end

@testset "public SupernodalLU panel benchmark hook" begin
    W = Matrix{Float64}(I, 8, 8)
    for j in 1:8, i in 1:8
        i == j && continue
        W[i, j] = randn() / sqrt(8)
    end
    Y0 = randn(8, 2)
    for algorithm in (:kernel, :blas)
        Y = copy(Y0)
        supernodal_panel_solve!(W, Y, 8; algorithm, operation = :lower)
        @test Y ≈ UnitLowerTriangular(W) \ Y0 rtol = 1.0e-12
        copyto!(Y, Y0)
        supernodal_panel_solve!(W, Y, 8; algorithm, operation = :upper)
        @test Y ≈ UpperTriangular(W) \ Y0 rtol = 1.0e-12
    end
end

# https://github.com/SciML/LinearSolve.jl/issues/1314
@testset "refactorization refreshes a stale MC64 scaling" begin
    berr(A, x, b) = norm(A * x - b) / (opnorm(Matrix(A), 1) * norm(x) + norm(b))
    # weak diagonal with strong permutation entries, so `needs_matching` is true and the
    # matching (and its scaling) is built from the first matrix's values
    function build(n, rng)
        p = randperm(rng, n)
        rows = collect(1:n)
        cols = collect(1:n)
        vals = fill(1.0e-6, n)
        append!(rows, p)
        append!(cols, 1:n)
        append!(vals, ones(n))
        S = sprand(rng, n, n, 0.02)
        Is, Js, Vs = findnz(S)
        append!(rows, Is)
        append!(cols, Js)
        append!(vals, 0.01 .* Vs)
        return sparse(rows, cols, vals, n, n, (x, y) -> x)
    end

    rng = MersenneTwister(20260914)
    n = 300
    A1 = build(n, rng)
    A2 = SparseMatrixCSC(
        n, n, copy(A1.colptr), copy(A1.rowval),
        nonzeros(A1) .* 10.0 .^ (12.0 .* (rand(rng, nnz(A1)) .- 0.5))
    )
    b = randn(rng, n)
    alg = SupernodalLUFactorization()

    cache = init(LinearProblem(copy(A1), copy(b)), alg)
    solve!(cache)
    @test cache.cacheval.matched          # the scaling this test is about exists
    cache.A = copy(A2)
    reused = solve!(cache)
    @test reused.retcode == ReturnCode.Success

    fresh = solve(LinearProblem(copy(A2), copy(b)), alg)
    # reusing the analysis must not cost accuracy against factorizing A2 outright
    @test berr(A2, reused.u, b) <= 10 * berr(A2, fresh.u, b) + 1.0e-18
    @test berr(A2, reused.u, b) < n * eps(Float64)
end

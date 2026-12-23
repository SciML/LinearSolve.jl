# Internal tests for the vendored SupernodalLU solver (src/SupernodalLU):
# the pure-Julia supernodal left-right-looking LU of Schenk & Gärtner.
# The LinearSolve-level algorithm surface is covered in basictests.jl and
# resolve.jl; these exercise the solver's own invariants.

using LinearSolve, SparseArrays, LinearAlgebra, Random, Test, OffsetArrays
using StableRNGs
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

@testset "refinement never returns a worse answer" begin
    # The pivot d^2 is replaced by d, so the first correction is about 1/d and raises the
    # residual. It must be rejected and the unrefined answer returned bit for bit: undoing
    # it by subtraction loses x[1] to cancellation, and with a large b gives NaN.
    res(A, b, x) = norm(mul!(copy(b), A, x, -1, 1))
    for (T, p, huge) in ((Float32, 14, 1.0f32), (Float64, 28, 1.0e300)), s in (1, huge)
        d, c = T(2)^(-2p), T(2)^(-p)
        A = sparse(T[d * d 0 c; 0 1 d; c d 1])
        b = T(s) * T[d, 0, c]
        F = SNLU.snlu(
            A; ordering = :natural, matching = false, relax = false, maxsuper = 1,
            eps_pivot = Float64(d)
        )
        x0 = SNLU.solve(F, b; refine = 0)
        dx = SNLU.solve(F, mul!(copy(b), A, x0, -1, 1); refine = 0)
        @test SNLU.nperturbed(F) > 0 && !(res(A, b, x0 + dx) <= res(A, b, x0))  # step is worse
        for refine in (1, 3, :auto)
            @test SNLU.solve(F, b; refine = refine) == x0
        end
    end

    # x0 is finite but the norm of b - A*x0 overflows, so no step can be judged.
    A = sparse([2.0^-44 -2.0^36; 0 2.0^-48])
    b = [2.0^972, -2.0^1004]
    F = SNLU.snlu(
        A; ordering = :natural, matching = false, relax = false, maxsuper = 1,
        eps_pivot = 2.0^-20, check = false
    )
    x0 = SNLU.solve(F, b; refine = 0)
    @test all(isfinite, x0) && !isfinite(res(A, b, x0))
    for refine in (1, 3, :auto)
        @test SNLU.solve(F, b; refine = refine) == x0
    end

    # The first step is accepted and the second is worse: the first must be kept.
    A = sparse([2.0^24 -2.0^8; 1 -16])
    b = [-2.0^-4, 0]
    F = SNLU.snlu(
        A; ordering = :natural, matching = false, relax = false, maxsuper = 1,
        eps_pivot = 2.0^-20, check = false
    )
    x0 = SNLU.solve(F, b; refine = 0)
    x1 = SNLU.solve(F, b; refine = 1)
    x2 = x1 + SNLU.solve(F, mul!(copy(b), A, x1, -1, 1); refine = 0)
    @test SNLU.nperturbed(F) > 0 && res(A, b, x1) < res(A, b, x0) / 2
    @test !(res(A, b, x2) < res(A, b, x1))
    @test SNLU.solve(F, b; refine = 3) == x1

    A = spdiagm(0 => [2.0^-100, 1.0])
    b = [1.0, 0.0]
    F = SNLU.snlu(A; matching = false, eps_pivot = 2.0^-20)
    x0 = SNLU.solve(F, b; refine = 0)
    candidate = x0 + SNLU.solve(F, mul!(copy(b), A, x0, -1, 1); refine = 0)
    @test candidate != x0
    @test res(A, b, candidate) == res(A, b, x0)
    @test SNLU.solve(F, b; refine = 3) == x0

    # Weak random diagonal -> perturbed pivots; refinement still converges.
    function weakdiag(seed; N = 30)
        rng = StableRNG(seed)
        L1 = spdiagm(-1 => -ones(N - 1), 0 => 2 * ones(N), 1 => -ones(N - 1))
        A0 = kron(sparse(I, N, N), L1) + kron(L1, sparse(I, N, N))
        n = size(A0, 1)
        A = A0 - Diagonal(diag(A0)) + Diagonal(10.0 .^ (-6 .* rand(rng, n))) +
            0.5 * sprandn(rng, n, n, 3 / n)
        return A, A * randn(rng, n)
    end
    relres(A, b, x) = norm(b - A * x) / norm(b)

    A, b = weakdiag(1)
    F = SNLU.snlu(A; eps_pivot = 1.0e-4, matching = false)
    @test relres(A, b, SNLU.solve(F, b; refine = 10)) <= 1.0e-14

    function refined_solve_allocations(x, F, b)
        SNLU.solve!(x, F, b; refine = 3)
        return @allocated SNLU.solve!(x, F, b; refine = 3)
    end
    @test refined_solve_allocations(similar(b), F, b) == 0
end

@testset "a stalled refinement cannot hide inaccurate rows" begin
    # Two perturbed pivots leave rows 1 and 2 wrong and refinement makes them worse. The
    # large b[3], in a row they don't touch, keeps the norm of the residual under the limit.
    n, d = 1001, 1.0e-8
    A = spdiagm(0 => [d / 8; d / 8; ones(n - 2)])
    A[2, 1] = 7d / 8
    for B in (2.0e6, 3.0e6)
        b = [1.0; -1.0; B; zeros(n - 3)]
        x_exact = [8 / d; -64 / d; B; zeros(n - 3)]
        prob = LinearProblem(A, b)
        sol = solve(prob, SupernodalLUFactorization())
        @test sol.retcode == ReturnCode.Infeasible
        sol = solve(prob)
        @test sol.retcode == ReturnCode.Success
        @test norm(sol.u - x_exact) / norm(x_exact) <= 1.0e-12
    end
end

@testset "coupled rows with a rejected refinement" begin
    n, d, B = 1001, 1.0e-8, 1.85e6
    A = spdiagm(0 => [d / 8; d / 8; ones(n - 2)])
    A[2, 1], A[1, 3], A[2, 3] = 7d / 8, 0.25, 0.5
    b = [B / 4 + 1; B / 2 - 1; B; zeros(n - 3)]
    x_exact = [8 / d; -64 / d; B; zeros(n - 3)]
    prob = LinearProblem(A, b)
    @test solve(prob, SupernodalLUFactorization()).retcode == ReturnCode.Infeasible
    cache = init(prob)
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test cache.cacheval.fell_back_to_qr
    # The infinity-norm condition number of A is 74 / d.
    @test norm(sol.u - x_exact, Inf) / norm(x_exact, Inf) <= 8 * eps(Float64) * (74 / d)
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

@testset "refinement with the output aliasing the right-hand side" begin
    A = spdiagm(0 => [1.0, 0.001])
    F = SNLU.snlu(A; matching = false, eps_pivot = 0.01)
    @test SNLU.nperturbed(F) > 0
    b = [0.0, 0.001]
    x = SNLU.solve(F, b)
    for inplace! in (c -> SNLU.solve!(c, F, c), c -> ldiv!(c, F, c), c -> ldiv!(F, c))
        @test inplace!(copy(b)) == x
        @test inplace!([b 2b]) == [x SNLU.solve(F, 2b)]
    end
    # Overlapping views: an output column is a different right-hand side column.
    for (out, rhs) in ((2:3, 1:2), (1:2, 2:3)), refine in (0, :auto)
        C = [b 2b 3b]
        expected = SNLU.solve(F, C[:, rhs]; refine)
        @test SNLU.solve!(view(C, :, out), F, view(C, :, rhs); refine) == expected
    end
end

@testset "alternating RHS widths reuse the solve workspace" begin
    A = poisson2d(12)
    F = SNLU.snlu(A)
    B3, B5 = randn(size(A, 1), 3), randn(size(A, 1), 5)
    X3, X5 = similar(B3), similar(B5)
    function alternating_allocations(X3, X5, F, B3, B5)
        SNLU.solve!(X5, F, B5)
        SNLU.solve!(X3, F, B3)
        return @allocated begin
            SNLU.solve!(X5, F, B5)
            SNLU.solve!(X3, F, B3)
        end
    end
    @test alternating_allocations(X3, X5, F, B3, B5) == 0
    @test A * X3 ≈ B3
    @test A * X5 ≈ B5
end

@testset "refined solve between disjoint column views of one matrix" begin
    n, k = 2000, 16
    F = SNLU.snlu(spdiagm(0 => fill(2.0, n)))
    function refined_allocations(X, F, B)
        SNLU.solve!(X, F, B; refine = 1)
        return @allocated SNLU.solve!(X, F, B; refine = 1)
    end
    for (ib, ix) in ((collect(1:2:(2k - 1)), collect(2:2:2k)), (1:2:(2k - 1), 2:2:2k))
        C = zeros(n, 2k)
        C[:, ib] .= 1
        # Well under one column: Julia 1.10 allocates the column views, never a copy.
        @test refined_allocations(view(C, :, ix), F, view(C, :, ib)) < sizeof(Float64) * n
        @test all(==(0.5), C[:, ix])
        @test all(==(1), C[:, ib])
    end
end

@testset "refined solve between disjoint blocks of one matrix does not copy it" begin
    n, k = 2000, 16
    A = spdiagm(0 => fill(2.0, n))
    function refined_allocations(X, F, B)
        SNLU.solve!(X, F, B; refine = 1)
        return @allocated SNLU.solve!(X, F, B; refine = 1)
    end
    top, bottom = 1:n, (n + 1):2n
    cart = CartesianIndex.(1:k)
    ints = 1:k
    # (rows of B, columns of B, rows of X, columns of X)
    for (ib, jb, ix, jx) in (
            (top, cart, bottom, :),
            (top, ints, bottom, cart),
            (CartesianIndex.(top), :, CartesianIndex.(bottom), :),
            (CartesianIndex.(top), ints, bottom, ints),
            (collect(top), :, collect(bottom), :),
            (1:2:(2n), cart, 2:2:(2n), cart),
            (collect(1:2:(2n)), :, collect(reverse(2:2:(2n))), :),
            (top, :, shuffle(bottom), shuffle(ints)),
        )
        F = SNLU.snlu(A)
        C = zeros(2n, k)
        B, X = view(C, ib, jb), view(C, ix, jx)
        B .= 4
        # A right-hand side in its own array needs no copy. Vector row selectors allocate in the
        # residual product either way, so allow well under one column more than that.
        separate = view(copy(C), ib, jb)
        @test refined_allocations(X, F, B) <
            refined_allocations(X, F, separate) + sizeof(Float64) * n
        @test isempty(F.solve_scratch)                  # nothing was copied
        @test all(==(2), X)
        @test all(==(4), B)
    end
    # Blocks that only a copy can separate reuse the workspace.
    F = SNLU.snlu(A)
    C = zeros(2n, k)
    ib, ix = shuffle(1:2:(2n)), shuffle(2:2:(2n))
    B, X = view(C, ib, :), view(C, ix, :)
    B .= 4
    @test refined_allocations(X, F, B) <
        refined_allocations(X, F, view(copy(C), ib, :)) + sizeof(Float64) * n
    @test size(F.solve_scratch, 2) == k
    @test all(==(2), X)
    @test all(==(4), B)
    C = zeros(2n * k)
    B = reshape(view(C, 1:(n * k)), n, k)
    X = reshape(view(C, (n * k + 1):(2n * k)), n, k)
    B .= 4
    @test refined_allocations(X, F, B) < sizeof(Float64) * n
    @test all(==(2), X)
    @test all(==(4), B)
end

@testset "refined solve with CartesianIndex selectors spanning several dimensions" begin
    F = SNLU.snlu(spdiagm(0 => [2.0]))
    C = reshape(collect(1.0:6.0), 1, 1, 2, 3)
    X = view(C, [CartesianIndex(1, 1)], 2, 2:3)
    B = view(C, 1:1, 1, [CartesianIndex(2, 1), CartesianIndex(2, 2)])
    expected = B ./ 2
    SNLU.solve!(X, F, B; refine = 1)
    @test X == expected
end

@testset "refined solve between overlapping row selections of one matrix" begin
    F = SNLU.snlu(spdiagm(0 => fill(2.0, 2)))
    for (out, rhs) in (
            ([2, 3], [1, 2]),
            (CartesianIndex.([2, 3]), 1:2),
            (2:3, CartesianIndex.([1, 2])),
            ([3, 2], CartesianIndex.([2, 1])),
        )
        C = [2.0 4.0; 6.0 8.0; 10.0 12.0]
        expected = C[rhs, :] ./ 2
        SNLU.solve!(view(C, out, :), F, view(C, rhs, :); refine = 1)
        @test C[out, :] == expected
    end
end

@testset "refined solve with column selectors of different index types" begin
    F = SNLU.snlu(spdiagm(0 => fill(2.0, 2)))
    C = reshape(collect(1.0:6.0), 2, 3)
    B = view(C, :, [CartesianIndex(1), CartesianIndex(2)])
    SNLU.solve!(view(C, :, 2:3), F, B; refine = 1)
    @test C[:, 2:3] == [0.5 1.5; 1.0 2.0]
end

@testset "refined solve on CartesianIndex views that `mightalias` misses" begin
    F = SNLU.snlu(spdiagm(0 => [2.0]))
    C = [2.0 4.0 6.0]
    SNLU.solve!(view(C, :, 2:3), F, view(C, [CartesianIndex(1)], 1:2); refine = 1)
    @test C == [2.0 1.0 2.0]

    G = SNLU.snlu(spdiagm(0 => [2.0, 2.0]))
    C = [2.0 4.0; 6.0 8.0]
    b = view(C, [CartesianIndex(1, 1), CartesianIndex(1, 2)])
    SNLU.solve!(view(C, 1, :), G, b; refine = 1)
    @test C == [1.0 2.0; 6.0 8.0]
end

@testset "refined solve with a Diagonal right-hand side sharing the destination" begin
    F = SNLU.snlu(spdiagm(0 => [2.0, 2.0]))
    X = [2.0 4.0; 6.0 8.0]
    SNLU.solve!(X, F, Diagonal(view(X, :, 1)); refine = 1)
    @test X == [1.0 0.0; 0.0 3.0]
end

@testset "refined solve with a wider-eltype right-hand side sharing the destination" begin
    F = SNLU.snlu(sparse(Float32[1 1; 1.0f20 2.0f20]); matching = true)
    b = [0.0, 1.0e40]                       # `b[2]` overflows the factor's eltype
    x = view(reinterpret(Float32, b), 1:2)  # the first entry of `b`
    SNLU.solve!(x, F, b; refine = 1)
    @test x == [-1.0f20, 1.0f20]

    B = [0.0 0.0; 1.0e40 1.0e40]
    X = view(reinterpret(Float32, B), 1:2, :)
    SNLU.solve!(X, F, B; refine = 1)
    @test X == [-1.0f20 -1.0f20; 1.0f20 1.0f20]
end

@testset "aliased refinement reaches the analytic accuracy" begin
    # Pivot 2 is perturbed to 0.01, so each correction contracts its error by 1 - 0.999.
    A = sparse(Diagonal([1.0, 0.00999]))
    F = SNLU.snlu(A; matching = false, eps_pivot = 0.01)
    @test SNLU.nperturbed(F) > 0
    Xexact = [1.0 -2.0; 3.0 0.5]
    X = A * Xexact
    SNLU.solve!(X, F, X)
    @test norm(X - Xexact) <= (abs(1 - 0.00999 / 0.01)^4 + 32eps()) * norm(Xexact)
end

@testset "disjointness of wide monotonic column selectors does not allocate" begin
    F = SNLU.snlu(spdiagm(0 => [2.0]))
    function refined_allocations(F, odd, even)
        C = ones(1, 256)
        X, B = view(C, :, even), view(C, :, odd)
        SNLU.solve!(X, F, B; refine = 1)
        bytes = @allocated SNLU.solve!(X, F, B; refine = 1)
        @test all(==(0.5), C[:, even])
        @test all(==(1), C[:, odd])
        return bytes
    end
    odd, even = 1:2:255, 2:2:256
    baseline = refined_allocations(F, odd, even) + 64
    for o in (collect(odd), collect(reverse(odd))), e in (collect(even), collect(reverse(even)))
        @test refined_allocations(F, o, e) <= baseline
    end
    # Monotonic selectors that share a column still copy the right-hand side.
    for (out, rhs, expected) in (
            ([2, 3], [1, 2], [2.0 1.0 2.0]),
            ([3, 2], [1, 2], [2.0 2.0 1.0]),
            ([2, 3], [2, 1], [2.0 2.0 1.0]),
        )
        C = [2.0 4.0 6.0]
        SNLU.solve!(view(C, :, out), F, view(C, :, rhs); refine = 1)
        @test C == expected
    end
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

@testset "SupernodalLU rejects OffsetArray b and wrong-length cache.b" begin
    A = poisson2d(10)
    n = size(A, 1)
    b = randn(n)
    alg = SupernodalLUFactorization()
    @test_throws ArgumentError solve(
        LinearProblem(A, OffsetArray(copy(b), 0:(n - 1))), alg
    )
    cache = init(LinearProblem(copy(A), copy(b)), alg)
    solve!(cache)
    cache.b = rand(n - 20)
    @test_throws DimensionMismatch solve!(cache)
    cache = init(LinearProblem(copy(A), copy(b)), alg)
    solve!(cache)
    cache.b = rand(n + 20)
    @test_throws DimensionMismatch solve!(cache)
end

@testset "SupernodalLU validates matrix RHS and in-place ldiv! arguments" begin
    n = 10
    F = SNLU.snlu(spdiagm(0 => fill(10.0, n), 1 => ones(n - 1), -1 => ones(n - 1)))
    Fp = SNLU.snlu(
        spdiagm(0 => vcat([0.0], fill(10.0, n - 1)), 1 => ones(n - 1), -1 => ones(n - 1));
        matching = false, relax = false, ordering = :natural
    )
    @test F.nperturbed == 0
    @test Fp.nperturbed > 0

    @testset "nperturbed = $(G.nperturbed)" for G in (F, Fp)
        for ax in ((1:n, 0:1), (0:(n - 1), 1:2))
            X = zeros(n, 2)
            @test_throws ArgumentError SNLU.solve!(X, G, OffsetArray(ones(n, 2), ax...))
            @test all(iszero, X)
            B = OffsetArray(ones(n, 2), ax...)
            @test_throws ArgumentError ldiv!(G, B)
            @test all(isone, B)
        end
        @test_throws ArgumentError SNLU.solve!(
            OffsetArray(zeros(n, 0), 0:(n - 1), 1:0), G, zeros(n, 0)
        )
        @test_throws DimensionMismatch SNLU.solve!(zeros(n - 3, 0), G, zeros(n - 3, 0))
        @test_throws DimensionMismatch SNLU.solve!(zeros(n, 2), G, zeros(n, 3))

        b = OffsetArray(ones(n), 0:(n - 1))
        @test_throws ArgumentError ldiv!(G, b)
        @test all(isone, b)
        for rhs in (ones(n - 5), ones(n + 5), ones(n - 5, 2), ones(n + 5, 2))
            fill!(G.btmp, 7.0)
            @test_throws DimensionMismatch ldiv!(G, rhs)
            @test all(isone, rhs)
            @test all(==(7.0), G.btmp)
        end
        @test_throws DimensionMismatch ldiv!(G, zeros(n - 5, 0))
    end

    # Refinement copies an aliased right-hand side; the copy must not skip the checks.
    @testset "aliased right-hand side, nperturbed = $(G.nperturbed)" for G in (F, Fp)
        v = ones(n)
        @test_throws DimensionMismatch SNLU.solve!(v, G, view(v, 1:(n - 3)); refine = 1)
        @test_throws ArgumentError SNLU.solve!(v, G, OffsetArray(v, 0:(n - 1)); refine = 1)
        @test all(isone, v)
    end

    A = poisson2d(10)
    cache = init(LinearProblem(A, randn(size(A, 1), 2)), SupernodalLUFactorization())
    solve!(cache)
    cache.b = randn(size(A, 1) - 20, 2)
    @test_throws "size(B) = (80, 2), size(X) = (100, 2)" solve!(cache)
    @test_throws DimensionMismatch solve!(cache)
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

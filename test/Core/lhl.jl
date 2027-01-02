using LinearSolve, LinearAlgebra, Random, SparseArrays, SciMLOperators, Test
using SciMLOperators: WOperator, jacobian_stale, FunctionOperator

# `LHLFactorization` takes its system matrix unassembled, as the split `J - M/γ` a
# `WOperator` holds, so that a new γ never touches the reduction of J.
wop(J, γ; u = zeros(size(J, 1))) = WOperator{true}(I, γ, J, u)
dense(J, γ) = Matrix(J - I / γ)

@testset "LHL cache constructors" begin
    J = view(Float32[-4 1 0; 1 -5 1; 0 1 -4], 1:2, 1:2)
    b = ones(Float32, 2)
    alg = LHLFactorization()
    W = WOperator{true}(I, 0.5f0, J, zero(b))
    c = init(LinearProblem(W, b), alg).cacheval
    @test c.jac === nothing
    @test typeof(@inferred LinearSolve.LHLCache(c.ws, typeof(J))) === typeof(c)
    @test (@inferred LinearSolve.LHLCache(c.ws, J, c.action)).jac === J
    @test_throws ArgumentError LinearSolve.LHLCache(c.ws, nothing, c.action)

    W = WOperator{true}(Diagonal(Float32[1, 2]), 0.5f0, J, zero(b))
    c = init(LinearProblem(W, b), alg).cacheval
    args = (
        c.mass, c.gamma, c.effective, c.schur, c.scale, c.μ,
        c.assembled, c.residual, c.solution, c.product,
    )
    @test typeof(@inferred LinearSolve.LHLDiagonalCache(c.ws, J, args...)) === typeof(c)
    @test (@inferred typeof(c)(c.ws, nothing, args...)).jac === nothing
    @test_throws ArgumentError LinearSolve.LHLDiagonalCache(c.ws, nothing, args...)
end

@testset "solves J - M/γ" begin
    for n in (1, 2, 3, 5, 40, 129), balance in (true, false), refine in (0, 1)
        J = randn(MersenneTwister(n), n, n)
        b = randn(MersenneTwister(n + 7), n)
        alg = LHLFactorization(; balance, refine)
        for γ in (1.0e-8, 0.05, 1.7, -2.3)
            W = wop(J, γ)
            @test solve(LinearProblem(W, b), alg).u ≈ dense(J, γ) \ b rtol = 1.0e-9
        end
    end
end

@testset "update_gamma! matches a fresh factorization" begin
    n = 80
    J = randn(MersenneTwister(3), n, n)
    b = randn(MersenneTwister(4), n)
    cache = init(LinearProblem(wop(J, 0.01), b), LHLFactorization())
    solve!(cache)
    for γ in (0.02, 1.0e-6, 5.0, 0.02)
        update_gamma!(cache, γ)
        u = copy(solve!(cache).u)
        @test u ≈ dense(J, γ) \ b rtol = 1.0e-9
        @test u ≈ solve(LinearProblem(wop(J, γ), b), LHLFactorization()).u rtol = 1.0e-9
    end
end

@testset "update_gamma! skips the reshift when γ is unchanged" begin
    # Regression for the hot path: `update_gamma!` used to re-form `σI + τH` on every call,
    # even when γ (and so σ, τ) had not moved. Repeating a γ must still solve correctly, and
    # a later γ change must still be picked up.
    n = 50
    J = randn(MersenneTwister(50), n, n)
    b = randn(MersenneTwister(51), n)
    cache = init(LinearProblem(wop(J, 0.3), b), LHLFactorization())
    solve!(cache)
    for γ in (0.3, 0.3, 0.9, 0.9, 0.9, 0.05, 0.05)
        update_gamma!(cache, γ)
        u = copy(solve!(cache).u)
        @test u ≈ dense(J, γ) \ b rtol = 1.0e-9
        @test u ≈ solve(LinearProblem(wop(J, γ), b), LHLFactorization()).u rtol = 1.0e-9
    end

    Js = sparse([1, 2, 2, 3, 1], [1, 2, 3, 3, 3], [1.5, 2.0, 0.7, 1.1, 0.3], 3, 3)
    bs = randn(MersenneTwister(52), 3)
    scache = init(LinearProblem(wop(Js, 0.4; u = zeros(3)), bs), LHLFactorization())
    solve!(scache)
    for γ in (0.4, 0.4, 1.2, 1.2, 0.02)
        update_gamma!(scache, γ)
        u = copy(solve!(scache).u)
        @test u ≈ dense(Js, γ) \ bs rtol = 1.0e-9
    end
end

@testset "mark_jacobian_updated! forces a new reduction" begin
    n = 50
    J = randn(MersenneTwister(7), n, n)
    b = randn(MersenneTwister(8), n)
    W = wop(J, 0.1)
    cache = init(LinearProblem(W, b), LHLFactorization(; refine = 0))
    solve!(cache)
    ws = cache.cacheval.ws
    @test ws.reduced
    # The solve claimed the operator by clearing the flag it was constructed with.
    @test !jacobian_stale(W)

    # Without the announcement an in-place write to J is invisible and the stale
    # reduction is reused; with it, the next solve reduces again and re-clears.
    J .= randn(MersenneTwister(9), n, n)
    stale = copy(solve!(cache).u)
    @test !isapprox(stale, dense(J, 0.1) \ b, rtol = 1.0e-6)
    mark_jacobian_updated!(W)
    @test jacobian_stale(W)
    @test copy(solve!(cache).u) ≈ dense(J, 0.1) \ b rtol = 1.0e-9
    @test !jacobian_stale(W)
end

@testset "thread option" begin
    # Threading the reduction is deterministic: bit-identical for any thread count, so the
    # option can never change an answer.
    n = 200
    J = randn(MersenneTwister(41), n, n)
    b = randn(MersenneTwister(42), n)
    ref = dense(J, 0.1) \ b
    us = [
        solve(LinearProblem(wop(J, 0.1), b), LHLFactorization(; thread)).u
            for thread in (Val(true), Val(false), true, false)
    ]
    for u in us
        @test u ≈ ref rtol = 1.0e-9
        @test u == us[1]
    end
    @test typeof(LHLFactorization()) === LHLFactorization{true}
    @test typeof(LHLFactorization(thread = false)) === LHLFactorization{false}
end

struct LHLCountProduct{T}
    J::T
    calls::Base.RefValue{Int}
end
function LinearAlgebra.mul!(r, op::LHLCountProduct, x)
    op.calls[] += 1
    return mul!(r, op.J, x)
end

@testset "Newton refinement follows the current shift" begin
    # Each node has three positions and three velocities. Coupling all
    # neighbouring velocity equations gives a single irreducible chain.
    rng = MersenneTwister(32)
    m = 80
    J = spzeros(6m, 6m)
    for i in 0:(m - 1), r in 1:3
        J[6i + r, 6i + r + 3] = 1.0
        for j in max(0, i - 1):min(m - 1, i + 1), c in 1:6
            J[6i + r + 3, 6j + c] = 0.02 * randn(rng) - (i == j && c == r)
        end
    end
    b = randn(rng, 6m)
    newton = LinearSolve.lhl_for_newton
    auto = LHLFactorization(balance = false, thread = false)
    @test newton(auto).balance == false
    @test typeof(newton(auto)) === typeof(auto)
    @test newton(newton(auto)) === newton(auto)
    @test newton(LHLFactorization{false}(false, 1)) === LHLFactorization(refine = 1, thread = false, balance = false)
    for k in 0:2
        fixed = LHLFactorization(refine = k)
        @test newton(fixed) === fixed
    end
    for M in (I, Diagonal(ones(6m)))
        for (alg, accepted, fallback) in (
                (auto, 1, 1), (newton(auto), 0, 1),
                (newton(LHLFactorization(refine = 0)), 0, 0),
                (newton(LHLFactorization(refine = 1)), 1, 1),
                (newton(LHLFactorization(refine = 2)), 2, 2),
            )
            op = LHLCountProduct(J, Ref(0))
            # Start with pivoted LU, then exercise block elimination, fallback
            # and recovery on the same cache.
            W = WOperator{true}(M, 1.0e14, J, zero(b), op)
            cache = init(LinearProblem(W, b), alg)
            for (γ, steps) in ((1.0e14, fallback), (0.1, accepted), (1.0e14, fallback), (0.2, accepted))
                update_gamma!(cache, γ)
                op.calls[] = 0
                x = solve!(cache).u
                @test (J - M / γ) * x ≈ b
                @test op.calls[] == steps
            end
        end
    end
    # A dense factorization still needs the correction in Newton.
    D = Matrix(J[1:12, 1:12])
    op = LHLCountProduct(D, Ref(0))
    W = WOperator{true}(I, 0.1, D, zeros(12), op)
    solve(LinearProblem(W, b[1:12]), newton(auto))
    @test op.calls[] == 1
end

@testset "plain matrix" begin
    n = 70
    A = randn(MersenneTwister(11), n, n)
    b = randn(MersenneTwister(12), n)
    @test solve(LinearProblem(A, b), LHLFactorization()).u ≈ A \ b rtol = 1.0e-9
end

@testset "complex" begin
    n = 30
    J = randn(MersenneTwister(13), ComplexF64, n, n)
    b = randn(MersenneTwister(14), ComplexF64, n)
    γ = 0.2 + 0.3im
    @test solve(LinearProblem(wop(J, γ; u = zeros(ComplexF64, n)), b), LHLFactorization()).u ≈
        dense(J, γ) \ b rtol = 1.0e-9
end

@testset "complex shift on a real Jacobian" begin
    # RadauIIA's shape: `J` stays real and only the shift goes complex, so the expensive
    # reduction is real and one of them can serve a complex γ.
    n = 40
    J = randn(MersenneTwister(31), n, n)
    b = randn(MersenneTwister(32), ComplexF64, n)
    γc = 0.03 + 0.02im
    W = WOperator{true}(I, γc, J, zeros(ComplexF64, n))
    for refine in (0, 1)
        u = solve(LinearProblem(W, b), LHLFactorization(; refine)).u
        @test u ≈ dense(J, γc) \ b rtol = 1.0e-9
    end

    cache = init(LinearProblem(W, b), LHLFactorization())
    solve!(cache)
    ws = cache.cacheval.ws
    @test eltype(ws.factors) === Float64        # the reduction stays real
    @test typeof(ws.σ) === ComplexF64           # only the shift is complex
    for γ in (0.05 - 0.01im, 0.2 + 0.4im)
        update_gamma!(cache, γ)
        @test copy(solve!(cache).u) ≈ dense(J, γ) \ b rtol = 1.0e-9
    end
end

@testset "singular shift reports failure" begin
    J = [1.0 0.0; 0.0 2.0]
    b = [1.0, 1.0]
    sol = solve(LinearProblem(wop(J, 1.0), b), LHLFactorization())
    @test !SciMLBase.successful_retcode(sol.retcode)
end

@testset "unsupported inputs are rejected" begin
    n = 20
    J = randn(MersenneTwister(15), n, n)
    b = randn(MersenneTwister(16), n)
    # A general mass matrix would need a Hessenberg–triangular reduction of the pencil.
    Wm = WOperator{true}(Tridiagonal(ones(n - 1), ones(n), ones(n - 1)), 0.1, J, zeros(n))
    @test_throws "scalar multiple of I or a Diagonal" solve(LinearProblem(Wm, b), LHLFactorization())
    @test @inferred LinearSolve.supports_diagonal_mass_matrix(LHLFactorization())
    @test !(@inferred LinearSolve.supports_diagonal_mass_matrix(LUFactorization()))
    @test !(@inferred LinearSolve.supports_diagonal_mass_matrix(KrylovJL_GMRES()))
    @test_throws ArgumentError update_gamma!(
        init(LinearProblem(rand(3, 3), rand(3)), LHLFactorization()), 0.1
    )
end

@testset "defaultalg picks it from the split form" begin
    b200 = randn(MersenneTwister(2), 200)
    J200 = randn(MersenneTwister(1), 200, 200)
    # Selected through the default polyalgorithm, so `defaultalg`'s return type does not
    # depend on the runtime size/mass-matrix checks.
    @test LinearSolve.defaultalg(wop(J200, 0.1), b200, LinearSolve.OperatorAssumptions(true)) ==
        LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LHLFactorization)
    s = solve(LinearProblem(wop(J200, 0.1), b200))
    @test s.u ≈ dense(J200, 0.1) \ b200 rtol = 1.0e-9

    # Too small to pay for the reduction, or a general mass matrix: both keep whatever
    # the pre-existing operator path chose, rather than being intercepted.
    nsmall = LinearSolve.LHL_DEFAULT_MIN_SIZE - 1
    b20 = randn(MersenneTwister(4), nsmall)
    J20 = randn(MersenneTwister(3), nsmall, nsmall)
    small = LinearSolve.defaultalg(wop(J20, 0.1), b20, LinearSolve.OperatorAssumptions(true))
    @test small != LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LHLFactorization)
    @test small == @invoke LinearSolve.defaultalg(
        wop(J20, 0.1)::SciMLOperators.AbstractSciMLOperator, b20,
        LinearSolve.OperatorAssumptions(true)
    )
    # and one element above the cutoff it is selected
    nbig = LinearSolve.LHL_DEFAULT_MIN_SIZE
    @test LinearSolve.defaultalg(
        wop(randn(MersenneTwister(7), nbig, nbig), 0.1), randn(MersenneTwister(8), nbig),
        LinearSolve.OperatorAssumptions(true)
    ) == LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LHLFactorization)
    Wmm = WOperator{true}(Diagonal(collect(1.0:200)), 0.1, J200, zeros(200))
    @test LinearSolve.defaultalg(Wmm, b200, LinearSolve.OperatorAssumptions(true)) !=
        LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LHLFactorization)

    # A plain matrix must not pay for the LHL workspace it will never use.
    cm = init(LinearProblem(randn(MersenneTwister(9), 200, 200), b200))
    @test cm.cacheval.LHLFactorization === nothing
end

@testset "a different Jacobian is never served a stale reduction" begin
    # Regression: keyed on the staleness flag alone, swapping in a *different* WOperator
    # whose flag some other consumer had already cleared reused the old reduction and
    # returned a confidently wrong answer (rel. error 0.89).
    n = 60
    J1 = randn(MersenneTwister(1), n, n)
    J2 = randn(MersenneTwister(2), n, n)
    b = randn(MersenneTwister(3), n)
    W1, W2 = wop(J1, 0.1), wop(J2, 0.1)
    cache = init(LinearProblem(W1, b), LHLFactorization(; refine = 0))
    @test copy(solve!(cache).u) ≈ dense(J1, 0.1) \ b rtol = 1.0e-9

    SciMLOperators.mark_jacobian_current!(W2)      # someone else already claimed it
    @test !jacobian_stale(W2)
    LinearSolve.reinit!(cache; A = W2)
    @test copy(solve!(cache).u) ≈ dense(J2, 0.1) \ b rtol = 1.0e-9

    # Same object, contents rewritten, flag raised: still reduces.
    J2 .= randn(MersenneTwister(4), n, n)
    mark_jacobian_updated!(W2)
    @test copy(solve!(cache).u) ≈ dense(J2, 0.1) \ b rtol = 1.0e-9

    # A bare matrix has no flag, so `isfresh` is the only signal and must be honoured.
    A1 = randn(MersenneTwister(5), n, n)
    A2 = randn(MersenneTwister(6), n, n)
    c2 = init(LinearProblem(A1, b), LHLFactorization(; refine = 0))
    @test copy(solve!(c2).u) ≈ A1 \ b rtol = 1.0e-9
    LinearSolve.reinit!(c2; A = A2)
    @test copy(solve!(c2).u) ≈ A2 \ b rtol = 1.0e-9
end

@testset "concrete factorizations refuse an externally-maintained WOperator" begin
    # `convert(AbstractMatrix, ·)` hands back the owner-maintained `_concrete_form` for an
    # in-place WOperator over a plain matrix, so it is stale after any gamma change. Better
    # a loud error than a factorization of the wrong matrix.
    n = 40
    J = randn(MersenneTwister(15), n, n)
    b = randn(MersenneTwister(16), n)
    @test_throws ArgumentError solve(LinearProblem(wop(J, 0.1), b), LUFactorization())
    # The guard sits on the factorization, not on cache construction: the default
    # algorithm builds a cacheval for every slot, so throwing at init would break
    # problems that never reach an LU.
    @test init(LinearProblem(wop(J, 0.1), b), LUFactorization()) isa LinearSolve.LinearCache
    # An operator-backed Jacobian does rebuild on conversion, so it is fine.
    Wop = WOperator{true}(I, 0.1, SciMLOperators.MatrixOperator(J), zeros(n))
    @test solve(LinearProblem(Wop, b), LUFactorization()).u ≈ dense(J, 0.1) \ b rtol = 1.0e-9
end

@testset "update_gamma! works for algorithms that are not LHL" begin
    # Below the size cutoff the default is the operator (Krylov) path, so this exercises
    # the generic branch: set gamma, invalidate, let the next solve do whatever it does.
    n = 20
    J = randn(MersenneTwister(15), n, n)
    b = randn(MersenneTwister(16), n)
    cache = init(LinearProblem(wop(J, 0.1), b), reltol = 1.0e-12, abstol = 1.0e-12)
    @test !(cache.alg isa LHLFactorization)
    solve!(cache)
    update_gamma!(cache, 0.4)
    @test copy(solve!(cache).u) ≈ dense(J, 0.4) \ b rtol = 1.0e-6
end

@testset "refinement recovers backward error on a hostile Jacobian" begin
    # Strictly upper triangular with a tiny corner: every pivot of the reduction is
    # near zero, so κ(Z) is enormous and the unrefined solve loses ~8 digits.
    n = 60
    J = triu(randn(MersenneTwister(17), n, n), 1)
    J[n, 1] = 1.0e-8
    b = randn(MersenneTwister(18), n)
    γ = 2.0
    W = dense(J, γ)
    raw = solve(LinearProblem(wop(J, γ), b), LHLFactorization(; refine = 0)).u
    ref1 = solve(LinearProblem(wop(J, γ), b), LHLFactorization(; refine = 1)).u
    bwd(x) = norm(b - W * x, Inf) / (opnorm(W, Inf) * norm(x, Inf) + norm(b, Inf))
    @test bwd(ref1) <= bwd(raw)
    @test bwd(ref1) < 1.0e-13
end

@testset "adjoint solve reuses the reduction" begin
    @test LinearSolve._adjoint_factorization_reuse(LHLFactorization) isa
        LinearSolve._CustomAdjointFactorizationReuse

    n = 30
    J = randn(MersenneTwister(19), n, n)
    b = randn(MersenneTwister(20), n)

    for γ in (0.4, 1.0e-3, 5.0)
        cache = init(LinearProblem(wop(J, γ), b), LHLFactorization())
        solve!(cache)
        @test LinearSolve._custom_can_reuse_adjoint_factorization(cache.alg, cache.cacheval)
        reused = LinearSolve._adjoint_factorization_solve(cache.alg, cache.cacheval, cache.A, b)
        @test reused !== nothing
        @test reused ≈ adjoint(dense(J, γ)) \ b rtol = 1.0e-9
        @test LinearSolve._adjoint_solve(cache, b) ≈ adjoint(dense(J, γ)) \ b rtol = 1.0e-9
    end

    cache = init(LinearProblem(wop(J, 0.4), b), LHLFactorization())
    solve!(cache)
    update_gamma!(cache, 0.05)
    @test LinearSolve._adjoint_solve(cache, b) ≈ adjoint(dense(J, 0.05)) \ b rtol = 1.0e-9

    let γ = 0.2 + 0.3im, bc = randn(MersenneTwister(21), ComplexF64, n)
        cache = init(
            LinearProblem(WOperator{true}(I, γ, J, zeros(ComplexF64, n)), bc),
            LHLFactorization()
        )
        solve!(cache)
        @test LinearSolve._adjoint_solve(cache, bc) ≈ adjoint(J - I / γ) \ bc rtol = 1.0e-8
    end

    let A = randn(MersenneTwister(22), n, n)
        cache = init(LinearProblem(A, b), LHLFactorization())
        solve!(cache)
        @test LinearSolve._adjoint_solve(cache, b) ≈ adjoint(A) \ b rtol = 1.0e-8
    end

    let Jc = randn(MersenneTwister(24), ComplexF64, n, n),
            bc = randn(MersenneTwister(25), ComplexF64, n), γ = 0.3 + 0.1im

        cache = init(
            LinearProblem(wop(Jc, γ; u = zeros(ComplexF64, n)), bc),
            LHLFactorization()
        )
        solve!(cache)
        @test LinearSolve._adjoint_solve(cache, bc) ≈ adjoint(Jc - I / γ) \ bc rtol = 1.0e-8
    end

    let B = randn(MersenneTwister(26), n, 4), γ = 0.15
        cache = init(LinearProblem(wop(J, γ), B[:, 1]), LHLFactorization())
        solve!(cache)
        X = LinearSolve._custom_adjoint_factorization_solve(cache.alg, cache.cacheval, cache.A, B)
        @test X ≈ adjoint(dense(J, γ)) \ B rtol = 1.0e-8
    end

    let Jsp = sparse([1, 2, 2, 3, 1], [1, 2, 3, 3, 3], [1.5, 2.0, 0.7, 1.1, 0.3], 3, 3),
            bsp = randn(MersenneTwister(23), 3)

        cache = init(LinearProblem(wop(Jsp, 0.1; u = zeros(3)), bsp), LHLFactorization())
        solve!(cache)
        @test !LinearSolve._custom_can_reuse_adjoint_factorization(cache.alg, cache.cacheval)
        ref = adjoint(Matrix(Jsp) - I / 0.1) \ bsp
        @test LinearSolve._adjoint_factorization_solve(cache.alg, cache.cacheval, cache.A, bsp) ≈
            ref rtol = 1.0e-9
        @test LinearSolve._adjoint_solve(cache, bsp) ≈ ref rtol = 1.0e-9
    end

    @test solve(LinearProblem(adjoint(dense(J, 0.4)), b), LHLFactorization()).u ≈
        adjoint(dense(J, 0.4)) \ b rtol = 1.0e-9
end

# Counts applications so a test can tell "the preconditioner was honoured" from
# "the solve happened to converge without it".
mutable struct CountingPrec{P}
    inner::P
    applied::Int
end
CountingPrec(inner) = CountingPrec(inner, 0)
LinearAlgebra.ldiv!(y, P::CountingPrec, x) = (P.applied += 1; ldiv!(y, P.inner, x))
LinearAlgebra.ldiv!(P::CountingPrec, x) = (P.applied += 1; ldiv!(P.inner, x))
Base.:\(P::CountingPrec, x) = (P.applied += 1; P.inner \ x)

@testset "branches that decline LHL still solve" begin
    γ = 0.1
    nbig = 40
    J = randn(MersenneTwister(11), nbig, nbig)
    bbig = randn(MersenneTwister(12), nbig)
    fj(v, u, p, t) = J * v
    fj(w, v, u, p, t) = mul!(w, J, v)
    matfree = FunctionOperator(fj, zeros(nbig), zeros(nbig); islinear = true)
    mass = Diagonal(collect(1.0:nbig))

    nsmall = LinearSolve.LHL_DEFAULT_MIN_SIZE - 1
    Jsmall = randn(MersenneTwister(13), nsmall, nsmall)
    bsmall = randn(MersenneTwister(14), nsmall)
    # Each is a reason `defaultalg` hands the WOperator back to the operator path. The
    # selection assertions elsewhere only check which algorithm comes out; these check
    # that the algorithm which comes out actually produces the right answer, and that the
    # LHL slot is left unbuilt so the n² buffers are not allocated for a solve that will
    # never touch them.
    Wfree = WOperator{true}(I, γ, matfree, zeros(nbig))
    cases = (
        ("matrix-free J", Wfree, Matrix(J - I / γ), bbig, KrylovJL_GMRES()),
        (
            "general mass matrix", WOperator{true}(mass, γ, J, zeros(nbig)),
            J - Matrix(mass) / γ, bbig, nothing,
        ),
        ("below the size cutoff", wop(Jsmall, γ), dense(Jsmall, γ), bsmall, nothing),
    )
    for (label, W, dW, rhs, alg) in cases
        assump = LinearSolve.OperatorAssumptions(true)
        @test !LinearSolve._lhl_defaultable(W, assump)
        @test LinearSolve.defaultalg(W, rhs, assump) !=
            LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LHLFactorization)
        # `alg === nothing` means "go through the default", which is the interesting
        # path. The matrix-free case names Krylov instead: the default cannot build its
        # cachevals for a matrix-free `WOperator` at all, which predates this PR
        # (SciML/LinearSolve.jl#1236) and is not what this testset is about.
        if alg === nothing
            @test init(LinearProblem(W, rhs)).cacheval.LHLFactorization === nothing
            @test solve(LinearProblem(W, rhs)).u ≈ dW \ rhs rtol = 1.0e-6
        else
            @test solve(LinearProblem(W, rhs), alg).u ≈ dW \ rhs rtol = 1.0e-6
        end
    end
end

@testset "a split W keeps its preconditioners on an iterative solve" begin
    γ = 0.1
    n = 40
    J = randn(MersenneTwister(15), n, n)
    b = randn(MersenneTwister(16), n)
    W = wop(J, γ)
    dW = dense(J, γ)
    # Diagonal of the assembled W: a real preconditioner, so a dropped one shows up as a
    # changed iteration count rather than only as a changed answer.
    D = Diagonal(diag(dW))

    for (label, kw) in (("Pl", :Pl), ("Pr", :Pr))
        P = CountingPrec(D)
        sol = solve(LinearProblem(W, b), KrylovJL_GMRES(); (kw => P,)...)
        @test P.applied > 0
        @test sol.u ≈ dW \ b rtol = 1.0e-5
    end
end

@testset "a dense operator Jacobian uses LHL by default" begin
    n = 40
    γ = 0.1
    A = randn(MersenneTwister(21), n, n)
    b = randn(MersenneTwister(22), n)
    Aop = MatrixOperator(copy(A))
    W = WOperator{true}(I, γ, Aop, zeros(n))
    assump = LinearSolve.OperatorAssumptions(true)

    @test LinearSolve._lhl_defaultable(W, assump)
    @test LinearSolve.defaultalg(W, b, assump) ==
        LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LHLFactorization)

    cache = init(LinearProblem(W, b))
    @test cache.A === W
    @test cache.cacheval.LHLFactorization !== nothing
    @test solve!(cache).u ≈ (A - I / γ) \ b rtol = 1.0e-6

    Anew = randn(MersenneTwister(23), n, n)
    copyto!(Aop.A, Anew)
    mark_jacobian_updated!(W)
    @test solve!(cache).u ≈ (Anew - I / γ) \ b rtol = 1.0e-6
end

@testset "sparse Jacobian: solve, update_gamma!, default" begin
    assump = LinearSolve.OperatorAssumptions(true)

    function btf(sizes; rng = MersenneTwister(3))
        m = sum(sizes)
        I_ = Int[]; J_ = Int[]; V = Float64[]; off = 0
        for bb in sizes
            if bb == 1
                push!(I_, off + 1); push!(J_, off + 1); push!(V, randn(rng))
            else
                for j in 1:bb, i in 1:bb
                    (i == j || rand(rng) < 0.5) || continue
                    push!(I_, off + i); push!(J_, off + j); push!(V, randn(rng))
                end
                for i in 1:(bb - 1)
                    push!(I_, off + i + 1); push!(J_, off + i); push!(V, randn(rng))
                end
                push!(I_, off + 1); push!(J_, off + bb); push!(V, randn(rng))
            end
            off > 0 && (push!(I_, rand(rng, 1:off)); push!(J_, off + rand(rng, 1:bb)); push!(V, randn(rng)))
            off += bb
        end
        Jm = sparse(I_, J_, V, m, m)
        p = randperm(rng, m)
        return Jm[p, p]
    end

    Js = btf([1, 3, 5, 8, 4, 20, 10])
    ns = size(Js, 1)
    bs = randn(MersenneTwister(5), ns)
    Ws = wop(Js, 0.01; u = zeros(ns))
    @test LinearSolve._lhl_defaultable(Ws, assump)
    @test solve(LinearProblem(Ws, bs), LHLFactorization()).u ≈ dense(Js, 0.01) \ bs rtol = 1.0e-9

    cache = init(LinearProblem(wop(Js, 0.01; u = zeros(ns)), bs), LHLFactorization())
    solve!(cache)
    for γ in (0.02, 1.0e-6, 5.0)
        update_gamma!(cache, γ)
        @test copy(solve!(cache).u) ≈ dense(Js, γ) \ bs rtol = 1.0e-9
    end

    # An irreducible sparse Jacobian uses LHL too; its internal cost model chooses the
    # appropriate block kernel.
    Jbig = btf([120])
    @test LinearSolve._lhl_defaultable(wop(Jbig, 0.01; u = zeros(120)), assump)
    bb = randn(MersenneTwister(6), 120)
    @test solve(LinearProblem(wop(Jbig, 0.01; u = zeros(120)), bb), LHLFactorization()).u ≈
        dense(Jbig, 0.01) \ bb rtol = 1.0e-9

    Jsmall = sparse([1, 2, 3, 2, 3, 1], [1, 2, 3, 1, 2, 3], [4.0, 5.0, 6.0, 1.0, 1.0, 1.0], 3, 3)
    Wsmall = wop(Jsmall, 0.1; u = zeros(3))
    @test LinearSolve._lhl_defaultable(Wsmall, assump)
    @test LinearSolve.defaultalg(Wsmall, ones(3), assump).alg ===
        LinearSolve.DefaultAlgorithmChoice.LHLFactorization

    γc = 0.01 + 0.005im
    Wc = WOperator{true}(I, γc, Js, zeros(ComplexF64, ns))
    bc = randn(MersenneTwister(7), ComplexF64, ns)
    @test solve(LinearProblem(Wc, bc), LHLFactorization()).u ≈ (Js - I / γc) \ bc rtol = 1.0e-8
end

@testset "sparse WOperator update step is allocation-free" begin
    m = 20
    Tm = spdiagm(-1 => -ones(m - 1), 0 => 4ones(m), 1 => -ones(m - 1))
    Sm = spdiagm(-1 => -ones(m - 1), 1 => -ones(m - 1))
    Js = kron(sparse(I, m, m), Tm) + kron(Sm, sparse(I, m, m))
    n = size(Js, 1)
    b = randn(MersenneTwister(5), n)
    W = wop(Js, 0.1; u = zeros(n))
    cache = init(LinearProblem(W, b), LHLFactorization(; refine = 0))
    solve!(cache)
    ref = copy(cache.u)
    for _ in 1:3
        mark_jacobian_updated!(W)
        solve!(cache)
    end
    @test copy(cache.u) == ref
    # The update must add no allocations over a warmed plain re-solve: the
    # `Union{Nothing,JT}` identity field boxes the immutable sparse matrix on
    # an unconditional store. Relative bound because Julia 1.10's plain
    # re-solve allocates 48 B of its own.
    plain = @allocated solve!(cache)
    mark_jacobian_updated!(W)
    @test (@allocated solve!(cache)) == plain
    @test copy(cache.u) == ref
end

@testset "diagonal mass and index-1 elimination" begin
    rng = MersenneTwister(118)
    n = 9
    b = randn(rng, n)
    J0 = randn(rng, n, n) - 7I
    for J in (J0, sparse(J0)), refine in (0, 1)
        M = Diagonal(collect(1.0:n))
        W = WOperator{true}(M, 0.1, J, zeros(n))
        cache = init(LinearProblem(W, b), LHLFactorization(; refine))
        for idx in (Int[], [2, 5], [1, 3, 5], Int[])
            M.diag .= 1:n
            M.diag[idx] .= 0
            @test solve!(cache).u ≈ (J - M / W.gamma) \ b
            c = cache.cacheval
            old = c.ws
            schur = c.schur
            @test (schur === nothing) == isempty(idx)
            @test !jacobian_stale(W)
            for γ in (0.03, -0.5, 0.4)
                update_gamma!(cache, γ)
                x = solve!(cache).u
                @test x ≈ (J - M / γ) \ b rtol = 1.0e-10
                @test old === c.ws && schur === c.schur
                @test solve!(cache; adjoint = true).u ≈ (J - M / γ)' \ b rtol = 1.0e-10
            end
            J[1, 1] -= 0.2
            mark_jacobian_updated!(W)
            @test solve!(cache).u ≈ (J - M / W.gamma) \ b
        end
    end
end

@testset "algebraic elimination does not depend on units" begin
    rng = MersenneTwister(7)
    n = 12
    J0 = randn(rng, n, n) - 9I
    mass = [ones(8); zeros(4)]
    # Independent units for algebraic rows and columns, a similarity for the rest.
    col = exp2.(rand(rng, -30:30, n))
    row = [inv.(col[1:8]); exp2.(rand(rng, -30:30, 4))]
    x0 = randn(rng, n)
    for J in (row .* J0 .* col', sparse(row .* J0 .* col'))
        W = WOperator{true}(Diagonal(mass), 0.1, J, zeros(n))
        b = row .* ((J0 - Diagonal(mass) / 0.1) * x0)
        cache = init(LinearProblem(W, b), LHLFactorization())
        for γ in (0.1, 0.03, 2.0)
            update_gamma!(cache, γ)
            cache.b = row .* ((J0 - Diagonal(mass) / γ) * x0)
            x = solve!(cache).u
            @test !cache.cacheval.assembled
            @test x .* col ≈ x0 rtol = 1.0e-10
        end
    end
end

@testset "a rejected elimination is retried only for a new Jacobian" begin
    J = [-1.0 1.0; 1.0 0.0]
    b = [1.0, 2.0]
    W = WOperator{true}(Diagonal([1.0, 0.0]), 1.0, J, zeros(2))
    cache = init(LinearProblem(W, b), LHLFactorization())
    @test cache.cacheval.rejected
    update_gamma!(cache, 0.5)
    @test solve!(cache).u ≈ (J - W.mass_matrix / 0.5) \ b
    @test cache.cacheval.rejected
    J[2, 2] = -3.0
    mark_jacobian_updated!(W)
    @test solve!(cache).u ≈ (J - W.mass_matrix / 0.5) \ b
    @test !cache.cacheval.rejected && !cache.cacheval.assembled
end

@testset "rectangular sparse Schur coupling stays sparse" begin
    nd, na = 2048, 128
    aa = spdiagm(fill(-4.0, na))
    da = sparse(1:na, 1:na, ones(na), nd, na)
    ad = sparse(1:na, 1:na, [0.0; fill(2.0, na - 1)], na, nd)
    J = [spdiagm(fill(-3.0, nd)) da; ad aa]
    mass = [ones(nd); zeros(na)]
    dense_bytes = sizeof(Float64) * nd * na

    LinearSolve._lhl_algebraic_scales(aa, da, ad)
    @test (@allocated LinearSolve._lhl_algebraic_scales(aa, da, ad)) < dense_bytes
    _, plan = LinearSolve._lhl_schur(J, mass)
    @test (@allocated LinearSolve._lhl_schur(J, mass)) < dense_bytes
    i, j, v = findnz(ad)
    @test findnz(plan.ad) == (i, j, v ./ -4)

    x = ones(nd + na)
    W = WOperator{true}(Diagonal(mass), 0.5, J, zero(x))
    b = J * x - 2mass .* x
    s = solve(LinearProblem(W, b), LHLFactorization())
    @test SciMLBase.successful_retcode(s)
    @test s.u ≈ x
end

@testset "warm Schur solves avoid residual vector allocations" begin
    n = 4096
    J = spdiagm(fill(-3.0, n))
    mass = [ones(n - 1); 0.0]
    for value in (1.0, 1.0 + 2.0im)
        x = fill(value, n)
        W = WOperator{true}(Diagonal(mass), 0.5, J, zero(x))
        b = J * x - 2mass .* x
        alg = LHLFactorization()
        cache = init(LinearProblem(W, b), alg)
        @test cache.cacheval.schur !== nothing
        s = solve!(cache)
        @test SciMLBase.successful_retcode(s)
        @test s.u ≈ x
        @test (@allocated solve!(cache)) < sizeof(mass)

        fill!(cache.u, zero(value))
        @test LinearSolve._lhl_retry!(cache.u, cache.cacheval, b, alg) == ReturnCode.Success
        @test cache.u ≈ x
    end
end

@testset "singular algebraic block and recovery" begin
    b = [1.0, -2.0]
    for J in ([0.0 1.0; 1.0 0.0], sparse([0.0 1.0; 1.0 0.0]))
        M = Diagonal([1.0, 0.0])
        W = WOperator{true}(M, 1.0, J, zeros(2))
        cache = init(LinearProblem(W, b), LHLFactorization(; refine = 0))
        for pivot in (0.0, 1.0e-25, -2.0)
            J[2, 2] = pivot
            mark_jacobian_updated!(W)
            for γ in (1.0, 0.3)
                update_gamma!(cache, γ)
                @test solve!(cache).u ≈ (J - M / γ) \ b
                @test cache.cacheval.assembled == (pivot != -2.0)
            end
        end
        fill!(M.diag, 2.0)
        @test solve!(cache).u ≈ (J - M / W.gamma) \ b
        fill!(M.diag, 0.0)
        @test solve!(cache).u ≈ J \ b
    end
end

@testset "complex diagonal shifts and interleaved algebraic rows" begin
    J = [-4.0 1 1 2; 1 -3 2 1; 0 1 -4 1; 1 0 1 -5]
    M = Diagonal([0.0, 1.0, 0.0, 2.0])
    b = ComplexF64[1, 2im, 3, 4]
    for A in (J, sparse(J))
        W = WOperator{true}(M, 0.5 + 0.1im, A, zero(b))
        cache = init(LinearProblem(W, b), LHLFactorization())
        @test solve!(cache).u ≈ (A - M / W.gamma) \ b
        update_gamma!(cache, -0.5im)
        @test solve!(cache).u ≈ (A - M / W.gamma) \ b
    end
end

@testset "singular differential shift" begin
    J = [2.0 0.0; 0.0 -3.0]
    W = WOperator{true}(Diagonal([2.0, 0.0]), 1.0, J, zeros(2))
    cache = init(LinearProblem(W, ones(2)), LHLFactorization())
    @test !LinearSolve.SciMLBase.successful_retcode(solve!(cache))
    update_gamma!(cache, 0.1)
    @test solve!(cache).u ≈ (J - W.mass_matrix / W.gamma) \ ones(2)
end

@testset "assembled fallback preserves complex shifts" begin
    for A in ([0.0 1.0; 1.0 0.0], sparse([0.0 1.0; 1.0 0.0]))
        M = Diagonal([1.0, 0.0])
        b = ComplexF64[1, 2im]
        W = WOperator{true}(M, 0.25im, A, zero(b))
        cache = init(LinearProblem(W, b), LHLFactorization())
        @test solve!(cache).u ≈ (A - M / W.gamma) \ b
        update_gamma!(cache, 1.0im)
        @test solve!(cache).u ≈ (A - M / W.gamma) \ b
    end
end

struct LHLWrappedCSC{T, I} <: SparseArrays.AbstractSparseMatrixCSC{T, I}
    data::SparseMatrixCSC{T, I}
end

Base.size(A::LHLWrappedCSC) = size(A.data)
SparseArrays.getcolptr(A::LHLWrappedCSC) = SparseArrays.getcolptr(A.data)
SparseArrays.rowvals(A::LHLWrappedCSC) = rowvals(A.data)
SparseArrays.nonzeros(A::LHLWrappedCSC) = nonzeros(A.data)

@testset "diagonal mass stability and multiple right-hand sides" begin
    @testset "algebraic inverse growth with unit pivots" begin
        n = 70
        D = Matrix{Float64}(I, n, n)
        U = diagm(0 => ones(n), 1 => fill(3.0, n - 1))
        M = Diagonal([ones(n); zeros(n)])
        b = randn(MersenneTwister(100), 2n)
        J = [D D; D U]
        for A in (J, sparse(J))
            W = WOperator{true}(M, 1.0, A, zero(b))
            c = init(LinearProblem(W, b), LHLFactorization())
            for γ in (1.0, 0.9)
                update_gamma!(c, γ)
                x = solve!(c).u
                @test c.cacheval.assembled
                @test (J - M / γ) * x ≈ b
                @test x ≈ (J - M / γ) \ b
            end
        end
    end

    J = [-4.0 1 0; 1 -3 1; 0 1 -5]
    B = [1.0 4; 2 5; 3 6]
    for A in (J, sparse(J), LHLWrappedCSC(sparse(J))), refine in (0, 1)
        @testset "matrix right-hand sides, $(typeof(A)), refinement $refine" begin
            for m in (0.0, 1.0)
                M = Diagonal([2.0, m, 3])
                W = WOperator{true}(M, 1.0, A, zeros(3))
                c = init(LinearProblem(W, B), LHLFactorization(; refine))
                for γ in (1.0, 0.25)
                    update_gamma!(c, γ)
                    @test solve!(c).u ≈ (J - M / γ) \ B
                end
            end
        end
    end
end

@testset "LHL resizes batches and preserves unread right-hand sides" begin
    J = [-4.0 1 0; 1 -3 1; 0 2 -5]
    M = Diagonal([2.0, 0, 3])
    B = [1.0 4 7; 2 5 8; 3 6 9]
    for A in (J, sparse(J)), refine in (0, 1)
        W = WOperator{true}(M, 0.5, A, zeros(3))
        alg = LHLFactorization(; refine)
        c = init(LinearProblem(W, B[:, 1:2]), alg)
        solve!(c)
        for rhs in (B, B[:, 1:1])
            c.b = rhs
            @test solve!(c).u ≈ (J - 2M) \ rhs
        end
        for rhs in (B, B[:, 1:1])
            c.b = rhs
            y = solve!(c; adjoint = true).u
            @test axes(y) == axes(rhs)
            @test (J - 2M)' * y ≈ rhs
        end
        buf = reshape(collect(1.0:12.0), 3, 4)
        rhs = view(buf, :, 1:2)
        saved = copy(rhs)
        prob = LinearProblem(W, rhs; u0 = view(buf, :, 2:3))
        alias = SciMLBase.LinearAliasSpecifier(; alias_b = true)
        @test (J - 2M) * solve!(init(prob, alg; alias)).u ≈ saved
        for mass in (I, M)
            op = WOperator{true}(mass, 0.5, A, zeros(3))
            b = B[:, 1]
            c = init(LinearProblem(op, b; u0 = b), alg; alias)
            @test (J - 2mass) * solve!(c).u ≈ B[:, 1]
        end
    end
end

@testset "LHL mixed precision, promotion and reuse" begin
    for A in (identity, sparse)
        J = A(Float32[-4 1 0; 1 -3 1; 0 2 -5])
        b = Float32[1, 2, 3]
        M = Diagonal([0.1, 0.0, 0.3])
        W = WOperator{true}(M, 0.25, J, zero(b))
        c = init(LinearProblem(W, b), LHLFactorization())
        ws = c.cacheval.ws
        solve!(c)
        plan = c.cacheval.schur
        @test plan !== nothing
        @test c.cacheval.ws === ws
        for γ in (0.25, 0.125, 0.25)
            update_gamma!(c, γ)
            @test (J - M / γ) * solve!(c).u ≈ b rtol = 4eps(Float32)
            @test c.cacheval.schur === plan
        end
        M.diag[1] = 0.2
        @test (J - M / W.gamma) * solve!(c).u ≈ b rtol = 4eps(Float32)
        @test c.cacheval.schur !== plan
        for v in ([2.0^(-25), 2.0^(-24)], Float32[2, 3] .* eps(Float32))
            δ = first(v)
            D = Diagonal(one(δ) .+ v)
            op = WOperator{true}(D, one(δ), A(Matrix{Float32}(I, 2, 2)), zeros(Float32, 2))
            @test solve(LinearProblem(op, Float32.(v)), LHLFactorization()).u ≈ -ones(Float32, 2)
        end
    end
end

@testset "LHL promoted forward and adjoint shifts" begin
    m = Float32[1, 2]
    b = ones(2)
    for form in (identity, sparse), refine in (0, 1), δ in (5.0e-9, 1.0e-8, 0.5), callback in (false, true)
        J = form(diagm(Float64.(m) / 3 .+ δ))
        W = WOperator{true}(Diagonal(m), 3.0f0, J, zero(b), callback ? J : nothing)
        c = init(LinearProblem(W, b), LHLFactorization(; refine))
        K = BigFloat.(Matrix(J)) - Diagonal(BigFloat.(m)) / 3
        @test K * solve!(c).u ≈ b rtol = sqrt(eps(Float64))
        @test K' * solve!(c; adjoint = true).u ≈ b rtol = sqrt(eps(Float64))
    end
end

@testset "LHL preserves the state precision in scalar refinement" begin
    b = fill(128.0, 32)
    J = diagm(fill(Float16(512), 32))
    W = WOperator{true}(I, 1 / 511, J, zero(b))
    p = LinearProblem(W, b)
    @test mul!(similar(b), W, b) == b
    @test solve(p).u == b
    @test solve(p, LHLFactorization()).u == b
end

mutable struct LHLOutput32
    calls::Int
end

function LinearAlgebra.mul!(r::Vector{Float32}, op::LHLOutput32, x::AbstractVector)
    op.calls += 1
    @. r = -2 * x
    return r
end

@testset "LHL callbacks use the operator's destination type" begin
    J = diagm(fill(-2.0f0, 32))
    for M in (I, UInt8(0) * I, UInt8(1) * I, Diagonal(repeat([1.0, 2.0], 16)))
        b = M isa Diagonal ? ones(Float32, 32) : ones(32)
        K = Float64.(J) - 2.0 * M
        for alg in (nothing, LHLFactorization(), LHLFactorization(; refine = 0))
            M isa Diagonal && alg === nothing && continue
            op = LHLOutput32(0)
            W = WOperator{true}(M, 0.5, J, zeros(Float32, 32), op)
            p = LinearProblem(W, b)
            c = alg === nothing ? init(p) : init(p, alg)
            s = solve!(c)
            @test SciMLBase.successful_retcode(s)
            @test K * s.u ≈ b rtol = 4eps(Float32)
            @test op.calls == (M isa Diagonal) + (alg === nothing || alg.refine > 0)
            @test W.mass_matrix == M && W.gamma == 0.5
        end
    end
end

mutable struct LHLStateProduct
    calls::Int
end

function LinearAlgebra.mul!(r::Vector{T}, op::LHLStateProduct, x::Vector{T}) where {T}
    op.calls += 1
    @. r = -2 * x
    return r
end

@testset "LHL keeps the WOperator state prototype for jacvec" begin
    b = ones(32)
    # Sparse LHL requires the factorization to hold the RHS precision.
    for J in (diagm(fill(-2.0f0, 32)), spdiagm(fill(-2.0, 32))), default in (true, false), mass in (I, UInt8(1) * I, UInt8(0) * I)
        op = LHLStateProduct(0)
        W = WOperator{true}(mass, 0.5, J, zero(b), op)
        p = LinearProblem(W, b)
        s = default ? solve(p) : solve(p, LHLFactorization())
        @test s.u == -b / (2 + 2 * Int(mass.λ))
        @test op.calls == 1
    end
end

mutable struct LHLProductOnly
    J::Matrix{Float64}
    calls::Int
end

function LinearAlgebra.mul!(r::AbstractVector, op::LHLProductOnly, x::AbstractVector)
    op.calls += 1
    return mul!(r, op.J, x)
end

function lhl_warm_bytes(W, b, refine)
    c = init(LinearProblem(W, b), LHLFactorization(; refine))
    sum(solve!(c).u)
    return @allocated sum(solve!(c).u)
end

@testset "LHL reuses callback storage and follows product changes" begin
    b = ones(32)
    J = diagm(fill(-2.0f0, 32))
    for M in (UInt8(1) * I, Diagonal(repeat([1.0, 2.0], 16)))
        W = WOperator{true}(M, 0.5, J, zero(b), LHLStateProduct(0))
        c = init(LinearProblem(W, b), LHLFactorization())
        solve!(c)
        op = W.jacvec = LHLStateProduct(0)
        @test (Float64.(J) - 2.0 * M) * solve!(c).u ≈ b
        @test op.calls > 0
        replacement = LHLStateProduct(0)
        c.A = WOperator{true}(M, 0.25, J, zero(b), replacement)
        # Keep the residual in the promoted precision through subtraction.
        @test (Float64.(J) - 4.0 * M) * solve!(c).u ≈ b
        if M isa UniformScaling
            c.b = fill(3.0, 32)
            @test (Float64.(J) - 4.0 * M) * solve!(c).u ≈ c.b
            update_gamma!(c, 1 / 6)
            @test solve!(c).u == fill(-3 / 8, 32)
        end
        @test replacement.calls > 0
        @test lhl_warm_bytes(W, b, 1) == lhl_warm_bytes(W, b, 0)
    end
end

@testset "LHL scalar refinement with a product-only Jacobian" begin
    J = [-4.0 1 0; 1 -3 1; 0 2 -5]
    b = ones(3)
    for λ in UInt8[0, 1]
        op = LHLProductOnly(J, 0)
        W = WOperator{true}(λ * I, 0.5, J, zero(b), op)
        c = init(LinearProblem(W, b), LHLFactorization())
        @test (J - (2.0 * λ) * I) * solve!(c).u ≈ b
        @test op.calls == 1
    end
    # The unsigned correction must not add allocations over an ordinary
    # identity shift with refinement disabled or enabled.
    for A in (J, sparse(J))
        W = WOperator{true}(I, 0.5, A, zero(b))
        U = WOperator{true}(UInt8(1) * I, 0.5, A, zero(b))
        @test lhl_warm_bytes(W, b, 0) == lhl_warm_bytes(U, b, 1) == lhl_warm_bytes(W, b, 1)
    end
end

@testset "LHL checks diagonal callback corrections at working precision" begin
    b = ones(Float32, 2)
    for form in (identity, sparse), refine in (0, 1)
        for (j, m) in (
                ([3.0f0, 5.0f0], [3.0, 5.0] .- 3.0e-9),
                (fill(1.0 + 2.0^-28, 2), ones(2)),
            )
            J = form(diagm(j))
            M = Diagonal(m)
            W = WOperator{true}(M, 1.0, J, zero(b), J)
            K = Float64.(Matrix(J)) - M
            s = solve(LinearProblem(W, b), LHLFactorization(; refine))
            @test SciMLBase.successful_retcode(s)
            @test K * s.u ≈ b rtol = 4eps(Float32)
        end
    end
end

@testset "LHL checks cancellation before splitting a constant diagonal" begin
    for form in (identity, sparse), callback in (true, false), (a, m, rhs) in (
                (5.0000000000179785, 5.0, 2.0^-36),
                (2.9375112f0, 2.9375f0, 2.0f0^-16),
            )
        J = form(diagm(fill(a, 2)))
        M = Diagonal(fill(m, 2))
        b = fill(rhs, 2)
        W = WOperator{true}(M, one(a), J, zeros(Float32, 2), callback ? J : nothing)
        c = init(LinearProblem(W, b), LHLFactorization())
        for γ in (one(a), oftype(a, 2), one(a))
            update_gamma!(c, γ)
            s = solve!(c)
            @test SciMLBase.successful_retcode(s)
            @test norm((J - M / γ) * s.u - b, Inf) <= sqrt(eps(typeof(a))) * norm(b, Inf)
            @test c.cacheval.assembled == isone(γ)
        end
    end
end

@testset "LHL leaves view and range masses intact" begin
    b = ones(2)
    J = diagm([-3.0, -2.0])
    for m in (view([1.0, 2.0, 3.0], 1:2), 1:2), refine in (0, 1)
        @testset "diagonal storage" begin
            op = LHLProductOnly(J, 0)
            W = WOperator{true}(Diagonal(m), 1.0, J, zero(b), op)
            s = solve(LinearProblem(W, b), LHLFactorization(; refine))
            @test s.u == fill(-0.25, 2)
            @test op.calls > 0
            @test W.mass_matrix.diag === m && m == [1, 2]
        end
    end
end

@testset "LHL checks mixed precision before rounding the output" begin
    for form in (identity, sparse), refine in (0, 1)
        J = form([-4.0 1 0; 1 -3 1; 0 2 -5])
        M = Diagonal(Float32[2, 0, 3])
        b = Float32[1, 2, 3]
        W = WOperator{true}(M, 0.3f0, J, zero(b))
        alg = LHLFactorization(; refine, balance = false, thread = false)
        c = init(LinearProblem(W, b), alg)
        sol = solve!(c)
        K = Matrix(J) - Diagonal(Float64.(M.diag)) / Float64(W.gamma)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ K \ Float64.(b) rtol = 4eps(Float32)
    end
end

@testset "LHL mixed precision does not rebuild on a warm shift" begin
    n = 64
    J = randn(MersenneTwister(78), Float32, n, n) - n * I
    b = ones(Float32, n)
    for m in (repeat([0.1, 0.2], n ÷ 2), [fill(0.1, n - 1); 0.0])
        W = WOperator{true}(Diagonal(m), 0.25, J, zero(b))
        c = init(LinearProblem(W, b), LHLFactorization())
        solve!(c)
        update_gamma!(c, 0.125)
        solve!(c)
        @test (@allocated solve!(c)) < sizeof(J)
    end
end

@testset "LHL reuses diagonal factors with a narrower callback shift" begin
    n = 64
    J = randn(MersenneTwister(73), n, n) * (0.01 / sqrt(n)) - 0.01I
    M = Diagonal(repeat(Float32[1, 2], n ÷ 2))
    b = ones(n)
    for refine in (0, 1)
        W = WOperator{true}(M, 3.0f0, J, zero(b), J)
        c = init(LinearProblem(W, b), LHLFactorization(; refine))
        solve!(c)
        for γ in (3.0f0, 6.0f0, 3.0f0)
            update_gamma!(c, γ)
            K = J - M / Float64(γ)
            for _ in 1:2
                @test (@allocated solve!(c)) < sizeof(J)
                s = solve!(c)
                @test SciMLBase.successful_retcode(s)
                @test norm(K * s.u - b, Inf) < sqrt(eps(Float64))
            end
        end
    end
end

function lhl_shift_sum(c, γ)
    update_gamma!(c, γ)
    return sum(solve!(c).u)
end

@testset "LHL constant CSC shift and solve avoid per-row allocations" begin
    n = 4096
    J = spdiagm(-1 => ones(n - 1), 0 => fill(-5.0, n), 1 => ones(n - 1))
    M = Diagonal(ones(n))
    b = ones(n)
    W = WOperator{true}(M, 2.0, J, zero(b))
    c = init(LinearProblem(W, b), LHLFactorization())
    lhl_shift_sum(c, 3.0)
    lhl_shift_sum(c, 4.0)
    @test (@allocated lhl_shift_sum(c, 5.0)) < sizeof(b)
    @test (J - M / 5.0) * c.u ≈ b
    @test !c.cacheval.assembled
end

@testset "LHL owns and reuses the scalar CSC pattern" begin
    J = sparse([-3.0 1; 2 -4])
    W = WOperator{true}(Diagonal(ones(2)), 0.5, J, zeros(2))
    b = ones(2)
    c = init(LinearProblem(W, b), LHLFactorization())
    solve!(c)
    owned = c.cacheval.effective
    @test owned !== J
    nonzeros(J) .*= 2
    mark_jacobian_updated!(W)
    @test (J - 2I) * solve!(c).u ≈ b
    @test c.cacheval.effective === owned
    @test owned == J

    A = sparse([-3.0 0 0; 1 -4 0; 0 0 -5])
    op = WOperator{true}(Diagonal(ones(3)), 0.5, A, zeros(3))
    cache = init(LinearProblem(op, ones(3)), LHLFactorization())
    old = cache.cacheval.ws
    A[2, 1] = 0
    dropzeros!(A)
    A[3, 1] = 2
    mark_jacobian_updated!(op)
    @test (A - 2I) * solve!(cache).u ≈ ones(3)
    @test cache.cacheval.ws !== old
end

@testset "LHL sparse refresh and recovery" begin
    J = sparse(Float32[0 1 1; 1 -1 0; 1 0 0])
    M = Diagonal(ones(Float32, 3))
    b = Float32[1, 1, 3]
    W = WOperator{true}(M, 0.5, J, zero(b))
    c = init(LinearProblem(W, b), LHLFactorization())
    solve!(c)
    M.diag[3] = 0
    K = Matrix(J) - M / W.gamma
    @test K * solve!(c).u ≈ b rtol = 4eps(Float32)
    LinearSolve.reinit!(c; A = W, b = copy(b))
    @test K * solve!(c).u ≈ b rtol = 4eps(Float32)

    # A rejected refresh must leave both the cache and the operator stale.
    push!(M.diag, 0)
    J[1, 2] = 2
    mark_jacobian_updated!(W)
    @test_throws DimensionMismatch solve!(c)
    @test jacobian_stale(W)
    @test c.cacheval.jac === nothing
    pop!(M.diag)
    @test (J - M / W.gamma) * solve!(c).u ≈ b rtol = 4eps(Float32)

    for drop in (false, true)
        J = sparse([-3.0 1; 2 -4])
        M = Diagonal(ones(2))
        W = WOperator{true}(M, 0.5, J, zeros(2))
        c = init(LinearProblem(W, ones(2)), LHLFactorization())
        solve!(c)
        J[1, 1] = 0
        drop && dropzeros!(J)
        mark_jacobian_updated!(W)
        M.diag[2] = 1.0e-12
        update_gamma!(c, 0.25)
        @test (J - M / W.gamma) * solve!(c).u ≈ ones(2)
    end
end

@testset "LHL coupled singular shift and recovery" begin
    for J in ([0.0 -7; 29 7], sparse([0.0 -7; 29 7])), refine in (0, 1)
        M = Diagonal([29.0, 0])
        b = ones(2)
        W = WOperator{true}(M, 0.5, J, zero(b))
        alg = LHLFactorization(; refine, balance = false, thread = false)
        c = init(LinearProblem(W, b), alg)
        @test (J - M / W.gamma) * solve!(c).u ≈ b
        update_gamma!(c, 1.0)
        @test !SciMLBase.successful_retcode(solve!(c))
        update_gamma!(c, 0.75)
        @test (J - M / W.gamma) * solve!(c).u ≈ b
    end
end

@testset "LHL bounds row multipliers on the matrix and RHS" begin
    for T in (Float16, Float32, Float64), form in (identity, sparse), algebraic in (false, true)
        γ = T === Float16 ? T(2)^(-10) : T(16) / floatmax(T)
        m = algebraic ? T[γ, 2γ, 0] : T[γ, 2γ]
        for a in T[1, 64]
            J = form(diagm(fill(-a, length(m))))
            b = ones(T, length(m))
            W = WOperator{true}(Diagonal(m), γ, J, zero(b))
            c = init(LinearProblem(W, b), LHLFactorization())
            for value in T[1, 64]
                c.b = fill(value, length(m))
                s = solve!(c)
                @test SciMLBase.successful_retcode(s)
                @test all(isfinite, s.u)
                K = Matrix{Float64}(J) - Diagonal(Float64.(m)) / Float64(γ)
                @test s.u ≈ K \ Float64.(c.b) rtol = 4eps(T)
            end
        end
    end
end

@testset "LHL unsigned scalar mass" begin
    J = diagm([-2.0, -3.0])
    b = [3.0, 4.0]
    M = Diagonal(UInt8[1, 0])
    for m in (M, UInt8(1) * I)
        W = WOperator{true}(m, 1.0, J, zero(b))
        c = init(LinearProblem(W, b), LHLFactorization())
        K = m === M ? J - Diagonal(Float64.(M.diag)) : J - I
        @test K * solve!(c).u ≈ b
        M.diag[2] = 1
        @test solve!(c).u ≈ -ones(2)
    end
end

@testset "LHL refinement streams repeated sparse diagonals" begin
    rng = MersenneTwister(33)
    n = 96
    for T in (Float32, Float64), Ti in (Int32, Int64)
        J = spdiagm(-2 => randn(rng, T, n - 2), 0 => fill(T(4), n), 1 => randn(rng, T, n - 1))
        J = convert(SparseMatrixCSC{T, Ti}, J)
        m = Diagonal(fill(T(-1), n))
        b, x = randn(rng, T, n), randn(rng, T, n)
        W = WOperator{true}(m, T(0.1), J, zeros(T, n))
        cache = init(LinearProblem(W, b), LHLFactorization())
        function check_product()
            @test (J - m / W.gamma) * solve!(cache).u ≈ b
            c = cache.cacheval
            @test c.product !== nothing
            expected = mul!(similar(x), W, x)
            LinearSolve._lhl_residual!(c.residual, c, W, x, b)
            @test c.residual ≈ b - expected
        end
        check_product()
        packed = cache.cacheval.product
        # The vector residual must consume the packed values. Views use the CSC.
        saved = packed.values[1]
        try
            packed.values[1] = T(NaN)
            c = cache.cacheval
            LinearSolve._lhl_residual!(c.residual, c, W, x, b)
            @test any(isnan, c.residual)
            LinearSolve._lhl_residual!(c.residual, c, W, view(x, :), b)
            @test all(isfinite, c.residual)
        finally
            packed.values[1] = saved
        end
        update_gamma!(cache, T(0.2))
        check_product()
        @test cache.cacheval.product === packed
        nonzeros(J) .*= T(0.75)
        mark_jacobian_updated!(W)
        check_product()
        @test cache.cacheval.product === packed
        # Same nnz, different positions and run boundaries.
        J[3, 1] = 0
        dropzeros!(J)
        J[5, 1] = T(0.25)
        mark_jacobian_updated!(W)
        check_product()
        @test cache.cacheval.product !== packed
        # Losing and regaining the original dimension requires repacking.
        m.diag[2] = zero(T)
        @test (J - m / W.gamma) * solve!(cache).u ≈ b
        @test cache.cacheval.product === nothing
        m.diag[2] = -one(T)
        check_product()
        plain = init(LinearProblem(W, b), LHLFactorization(refine = 0))
        solve!(plain)
        @test plain.cacheval.product === nothing
    end
    J = sprand(rng, n, n, 0.1) + 10I
    W = WOperator{true}(Diagonal(ones(n)), 0.01, J, zeros(n))
    b = randn(rng, n)
    cache = init(LinearProblem(W, b), LHLFactorization())
    @test (J - 100I) * solve!(cache).u ≈ b
    @test cache.cacheval.product === nothing
end

@testset "Packed spans follow numerical zeros at fixed sparsity" begin
    rng = MersenneTwister(44)
    for T in (Float32, Float64), Ti in (Int32, Int64)
        n = 144
        J = spdiagm(-1 => zeros(T, n - 1), 0 => ones(T, n), 1 => zeros(T, n - 1))
        J = convert(SparseMatrixCSC{T, Ti}, J)
        p = LinearSolve._lhl_product(J)
        x = randn(rng, T, n)
        k = n ÷ 2
        for mode in (:diagonal, :lower, :single, :empty, :full)
            if mode === :lower
                for i in 1:(n - 1)
                    J[i + 1, i] = T(2)
                end
            elseif mode === :single
                for i in 1:(n - 1)
                    J[i + 1, i] = zero(T)
                end
                J[k, k + 1] = T(3)
            elseif mode === :empty
                fill!(nonzeros(J), zero(T))
            elseif mode === :full
                randn!(rng, nonzeros(J))
            end
            LinearSolve._lhl_pack!(p, J)
            if mode === :empty
                @test isempty(p.spans)
            elseif mode === :full
                @test length(p.spans) == p.ndiags
            else
                @test 0 < length(p.spans) < p.ndiags
            end
            for val in (zero(T), one(T), T(NaN), T(Inf))
                x[k] = val
                actual = LinearSolve._lhl_product_mul!(similar(x), p, rowvals(J), x)
                expected = J * x
                @test all(i -> isapprox(actual[i], expected[i]; nans = true, atol = 10eps(T)), eachindex(x))
            end
        end
    end
end

@testset "LHL mass snapshots preserve vector equality" begin
    for T in (Float32, Float64)
        v = ones(T, 144)
        for i in (1, 35, length(v)), val in (T(-0.0), zero(T), T(NaN), T(Inf), one(T), T(1.1))
            a = copy(v)
            b = copy(v)
            a[i] = val
            @test LinearSolve._lhl_same_mass(a, b) == (a == b)
            b[i] = val
            @test LinearSolve._lhl_same_mass(a, b) == (a == b)
            @test LinearSolve._lhl_same_mass(a, view(b, :)) == (a == b)
        end
        @test !LinearSolve._lhl_same_mass(v, v[1:(end - 1)])
        @test LinearSolve._lhl_same_mass(T[-0.0], T[0.0])
    end
end

@testset "supports_diagonal_mass_matrix public API" begin
    @test LinearSolve.supports_diagonal_mass_matrix(LHLFactorization()) === true
    @test LinearSolve.supports_diagonal_mass_matrix(LUFactorization()) === false
    @static if VERSION >= v"1.11.0-DEV.469"
        @test Base.ispublic(LinearSolve, :supports_diagonal_mass_matrix)
        @test !Base.isexported(LinearSolve, :supports_diagonal_mass_matrix)
    end
end

@testset "LHL diagonal sparse assembly and Schur preserve stored zeros" begin
    @testset "helper operations" begin
        A = SparseMatrixCSC(3, 3, [1, 3, 5, 7], [1, 2, 1, 2, 2, 3], [1.0, 0.0, 2.0, 3.0, 0.0, 4.0])
        B = SparseMatrixCSC(3, 3, [1, 3, 5, 7], [1, 2, 1, 2, 2, 3], [1.0, 0.0, 0.0, 3.0, 0.0, 1.0])
        C = LinearSolve._lhl_sparse_sub(A, B)
        @test C.colptr == A.colptr && C.rowval == A.rowval
        @test nnz(C) == nnz(A)
        @test Matrix(C) == Matrix(A) - Matrix(B)

        D = SparseMatrixCSC(3, 3, [1, 2, 3, 4], [3, 2, 1], [5.0, 0.0, -2.0])
        E = LinearSolve._lhl_sparse_sub(A, D)
        @test Matrix(E) == Matrix(A) - Matrix(D)
        @test nnz(E) == 8 # union keeps stored and cancelled zeros

        Z = spzeros(Float64, 0, 0)
        @test nnz(LinearSolve._lhl_sparse_sub(Z, Z)) == 0

        # _lhl_assembled with all shifted diagonals already stored
        m = [1.0, 0.0, 4.0]
        S1 = LinearSolve._lhl_assembled(A, m, 1.0)
        @test S1.colptr == A.colptr && S1.rowval == A.rowval
        @test nnz(S1) == nnz(A)
        @test Matrix(S1) == Matrix(A) - Diagonal(m)

        # _lhl_assembled inserts missing shifted diagonal while preserving stored zeros
        A_nodiag = SparseMatrixCSC(2, 2, [1, 2, 3], [2, 1], [0.0, 2.0])
        m2 = [3.0, 0.0]
        S2 = LinearSolve._lhl_assembled(A_nodiag, m2, 1.5)
        @test nnz(S2) == 3
        @test Matrix(S2) == Matrix(A_nodiag) - Diagonal(m2 ./ 1.5)
        @test iszero(S2[2, 1])
    end

    @testset "assembled sparse diagonal reuses symbolic plan across zero toggles" begin
        # Trigger assembled mode via huge mass ratio (lo <= sqrt(eps) * hi)
        pattern = SparseMatrixCSC(
            3, 3, [1, 3, 6, 8], [1, 2, 1, 2, 3, 2, 3],
            [4.0, 0.0, 0.5, 2.0, 0.0, 0.3, 5.0]
        )
        m = [1.0, 1.0e12, 2.0]
        γ = 1.0
        J = copy(pattern)
        W = WOperator{true}(Diagonal(m), γ, J, zeros(3))
        b = [1.0, 2.0, 3.0]
        cache = init(LinearProblem(W, b), LHLFactorization())
        sol = solve!(cache)
        c = cache.cacheval
        @test SciMLBase.successful_retcode(sol)
        @test c.assembled
        @test sol.u ≈ (Matrix(J) - Diagonal(m) ./ γ) \ b
        colptr0, rowval0, ws0 = copy(c.effective.colptr), copy(c.effective.rowval), c.ws
        @test colptr0 == pattern.colptr && rowval0 == pattern.rowval

        # Toggle stored zeros -> nonzeros -> zeros and exact diagonal cancellation
        for vals in (
                [4.0, 0.4, 0.5, 2.0, -0.2, 0.3, 5.0],
                [4.0, 0.4, 0.5, 1.0e12, -0.2, 0.3, 5.0],
                [4.0, 0.0, 0.5, 2.0, 0.0, 0.3, 5.0],
            )
            nonzeros(J) .= vals
            mark_jacobian_updated!(W)
            sol = solve!(cache)
            @test SciMLBase.successful_retcode(sol)
            @test c.assembled
            @test c.effective.colptr == colptr0 && c.effective.rowval == rowval0
            @test c.ws === ws0
            @test sol.u ≈ (Matrix(J) - Diagonal(m) ./ γ) \ b
        end
    end

    @testset "sparse index-1 Schur reuses symbolic plan across zero toggles" begin
        # d = [1, 2], a = [3]; uncoupled diagonal aa = [-2.0].
        # (da * ad)[1, 1] = (1.0 * 1.0) / (-2.0) = -0.5; setting J[1, 1] = -0.5
        # makes S[1, 1] = J[1, 1] - (da * ad)[1, 1] = 0.0 exactly.
        pattern = SparseMatrixCSC(
            3, 3, [1, 4, 6, 9], [1, 2, 3, 1, 2, 1, 2, 3],
            [-0.5, 0.0, 1.0, 0.2, -3.0, 1.0, 0.4, -2.0]
        )
        m = [1.0, 2.0, 0.0]
        γ = 0.5
        J = copy(pattern)
        W = WOperator{true}(Diagonal(m), γ, J, zeros(3))
        b = [1.0, -1.0, 0.5]
        cache = init(LinearProblem(W, b), LHLFactorization())
        sol = solve!(cache)
        c = cache.cacheval
        @test SciMLBase.successful_retcode(sol)
        @test !c.assembled && c.schur !== nothing
        @test sol.u ≈ (Matrix(J) - Diagonal(m) ./ γ) \ b
        colptr0, rowval0, ws0 = copy(c.effective.colptr), copy(c.effective.rowval), c.ws
        @test nnz(c.effective) == 4 # all 2x2 slots kept including stored/cancelled zeros

        for (jvals, γi) in (
                ([-1.5, 0.3, 1.0, 0.2, -3.0, 1.0, 0.4, -2.0], 0.25),
                ([-0.5, 0.0, 1.0, 0.2, -3.0, 1.0, 0.4, -2.0], 0.5),
            )
            nonzeros(J) .= jvals
            mark_jacobian_updated!(W)
            update_coefficients!(W; gamma = γi)
            sol = solve!(cache)
            @test SciMLBase.successful_retcode(sol)
            @test !c.assembled && c.schur !== nothing
            @test c.effective.colptr == colptr0 && c.effective.rowval == rowval0
            @test c.ws === ws0
            @test sol.u ≈ (Matrix(J) - Diagonal(m) ./ γi) \ b
        end
    end

    @testset "narrow Int16 CSC widens before preserving zeros" begin
        J = spdiagm(0 => fill(-2.0, 183))
        J[1:181, 183] .= -0.5
        J[183, 1:181] .= 0.5
        J[182, 1:10] .= 0.125
        J[1, 2:11] .= 0.125
        A = SparseMatrixCSC{Float64, Int16}(J)
        M = Diagonal([ones(182); 0.0])
        b = ones(183)
        W = WOperator{true}(M, 1.0, A, zero(b))
        cache = init(LinearProblem(W, b), LHLFactorization())
        sol = solve!(cache)
        c = cache.cacheval
        @test SciMLBase.successful_retcode(sol)
        @test !c.assembled && c.schur !== nothing
        @test eltype(c.effective.rowval) === Int
        @test sol.u ≈ (Matrix(A) - M) \ b
        colptr0, rowval0, ws0 = copy(c.effective.colptr), copy(c.effective.rowval), c.ws
        mark_jacobian_updated!(W)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test c.effective.colptr == colptr0 && c.effective.rowval == rowval0
        @test c.ws === ws0
        @test sol.u ≈ (Matrix(A) - M) \ b

        n = 3650
        J2 = spdiagm(
            -4 => fill(0.01, n - 4), -3 => fill(0.01, n - 3), -2 => fill(0.01, n - 2),
            -1 => fill(0.01, n - 1), 1 => fill(0.01, n - 1), 2 => fill(0.01, n - 2),
            3 => fill(0.01, n - 3), 4 => fill(0.0, n - 4)
        )
        J2[1, 1] = -2.0
        A2 = SparseMatrixCSC{Float64, Int16}(J2)
        m2 = ones(n)
        m2[1] = 1.0e-10
        M2 = Diagonal(m2)
        b2 = ones(n)
        W2 = WOperator{true}(M2, 1.0, A2, zero(b2))
        cache2 = init(LinearProblem(W2, b2), LHLFactorization())
        sol2 = solve!(cache2)
        c2 = cache2.cacheval
        @test SciMLBase.successful_retcode(sol2)
        @test c2.assembled
        @test eltype(c2.effective.rowval) === Int
        @test nnz(c2.effective) == 32830
        @test norm(A2 * sol2.u - M2 * sol2.u - b2, Inf) <= 1.0e-10 * norm(b2, Inf)
        colptr2, rowval2, ws2 = copy(c2.effective.colptr), copy(c2.effective.rowval), c2.ws
        A2[1, 1] = -3.0
        mark_jacobian_updated!(W2)
        sol2 = solve!(cache2)
        @test SciMLBase.successful_retcode(sol2)
        @test c2.effective.colptr == colptr2 && c2.effective.rowval == rowval2
        @test c2.ws === ws2
        @test norm(A2 * sol2.u - M2 * sol2.u - b2, Inf) <= 1.0e-10 * norm(b2, Inf)
    end

    @testset "BigInt CSC indices stay supported" begin
        J = sparse(BigInt[1, 2], BigInt[1, 2], [-2.0, -3.0])
        W = WOperator{true}(Diagonal([1.0, 2.0]), 1.0, J, zeros(2))
        cache = init(LinearProblem(W, ones(2)), LHLFactorization())
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [-1 / 3, -1 / 5]
        J[1, 1] = -4.0
        mark_jacobian_updated!(W)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [-1 / 5, -1 / 5]
    end

    @testset "large Int32 scalar CSC refresh avoids full matrix reallocation" begin
        n = 46341
        J = SparseMatrixCSC{Float64, Int32}(
            spdiagm((k => fill(k == 0 ? -3.0 : 0.01, n - k) for k in 0:7)...)
        )
        M = Diagonal(ones(n))
        b = ones(n)
        W = WOperator{true}(M, 0.5, J, zeros(n))
        cache = init(LinearProblem(W, b), LHLFactorization())
        sol = solve!(cache)
        c = cache.cacheval
        @test SciMLBase.successful_retcode(sol)
        ws0 = c.ws
        # Warm once before measuring a marked numeric refresh
        J[1, 1] = -4.0
        mark_jacobian_updated!(W)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        J[1, 1] = -3.0
        mark_jacobian_updated!(W)
        alloc = @allocated solve!(cache)
        @test alloc < sizeof(nonzeros(J))
        @test c.ws === ws0
        @test norm(J * cache.u - 2.0 * cache.u - b, Inf) <= 1.0e-12 * norm(b, Inf)
        # Moving a stored position must still trigger reanalysis
        J2 = copy(J)
        J2[3, 1] = 0.02
        W2 = WOperator{true}(M, 0.5, J2, zeros(n))
        cache.A = W2
        sol2 = solve!(cache)
        @test SciMLBase.successful_retcode(sol2)
        @test c.ws !== ws0
        @test norm(J2 * cache.u - 2.0 * cache.u - b, Inf) <= 1.0e-12 * norm(b, Inf)
    end
end

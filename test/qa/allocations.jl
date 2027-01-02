using AllocCheck, ForwardDiff, LinearAlgebra, LinearSolve, SparseArrays, Test

if Sys.islinux()
    import LAPACK_jll, blis_jll
end

function one_shot_lu_allocations(A, b)
    solve(LinearProblem(A, b), LUFactorization())
    GC.gc()
    return @allocated solve(LinearProblem(A, b), LUFactorization())
end

@testset "One-shot LU reuses its private matrix copy" begin
    n = 128
    A = rand(n, n) + n * I
    A_original = copy(A)
    b = rand(n)

    alloc = one_shot_lu_allocations(A, b)
    sol = solve(LinearProblem(A, b), LUFactorization())
    @test sol.u ≈ A_original \ b
    @test A == A_original
    @test alloc <= sizeof(A) + 8192
end

@check_allocs function allocation_checked_direct_lu_refactor_solve!(
        cache, Awork, A, alg
    )
    copyto!(Awork, A)
    cache.A = Awork
    info = LinearSolve._direct_lu_factorize!(cache.cacheval, Awork, alg)
    iszero(info) || return info
    LinearSolve._direct_lu_solve!(cache.cacheval, cache.u, cache.b, alg)
    cache.isfresh = false
    return info
end

@check_allocs function allocation_checked_generic_lu_solve!(cache)
    success = LinearSolve._generic_lu_solve!(
        cache.cacheval, cache.A, cache.u, cache.b, cache.alg.pivot, cache.isfresh
    )
    cache.isfresh = !success
    return success
end

function generic_lu_solve_allocations(cache, Awork, A)
    copyto!(Awork, A)
    cache.A = Awork
    solve!(cache)
    copyto!(Awork, A)
    cache.A = Awork
    return @allocated solve!(cache)
end

@testset "Wrapped LU refactorization reuses matrix storage" begin
    n = 128
    A = rand(n, n) + n * I
    A2 = rand(n, n) + n * I
    b = rand(n)
    @testset "$factor" for (factor, budget) in ((lu, sizeof(A) + 8192), (lu!, 8192))
        cache = init(LinearProblem(A, b), GenericFactorization(factor))
        @test generic_lu_solve_allocations(cache, cache.A, A2) <= budget
        @test cache.u ≈ A2 \ b
        @test cache.A == A2
    end
end

@testset "Configured in-place LU on an aliased matrix" begin
    n = 512
    A = rand(n, n) + n * I
    W = copy(A)
    x = rand(n)
    b = A * x
    f(A) = lu!(A; check = false)
    cache = init(
        LinearProblem(W, b), GenericFactorization(f);
        alias = LinearAliasSpecifier(alias_A = true)
    )
    @test generic_lu_solve_allocations(cache, W, A) < 16 * 1024
    @test isapprox(cache.u, x; rtol = 1.0e-12)
end

@testset "GenericLUFactorization solve! is allocation-free" begin
    n = 100
    A = rand(n, n) + n * I
    b = rand(n)
    cache = init(LinearProblem(copy(A), b), GenericLUFactorization())

    A2 = rand(n, n) + n * I
    if VERSION >= v"1.12"
        @test generic_lu_solve_allocations(cache, cache.A, A2) == 0
    else
        generic_lu_solve_allocations(cache, cache.A, A2)
    end
    @test cache.u ≈ A2 \ b

    copyto!(cache.A, A2)
    cache.A = cache.A
    @test allocation_checked_generic_lu_solve!(cache)
    @test cache.u ≈ A2 \ b
end

function test_allocation_free_refactorization(alg, ::Type{T}) where {T}
    A1 = T[4 1; 2 3]
    A2 = T[3 -1; 1 2]
    b = T[1, 2]
    cache = init(LinearProblem(copy(A1), copy(b)), alg)
    Awork = cache.A

    @test solve!(cache).u ≈ A1 \ b
    info = allocation_checked_direct_lu_refactor_solve!(cache, Awork, A2, alg)
    @test iszero(info)
    @test cache.u ≈ A2 \ b

    copyto!(Awork, A1)
    cache.A = Awork
    @test solve!(cache).u ≈ A1 \ b
    copyto!(Awork, A2)
    cache.A = Awork
    if VERSION >= v"1.12"
        @test @allocated(solve!(cache)) == 0
    else
        solve!(cache)
    end
    return @test cache.u ≈ A2 \ b
end

@testset "Direct BLAS refactorization solve! is allocation-free" begin
    if LinearSolve.useopenblas
        for T in (Float32, Float64, ComplexF32, ComplexF64)
            test_allocation_free_refactorization(OpenBLASLUFactorization(), T)
        end
    end

    if Base.get_extension(LinearSolve, :LinearSolveBLISExt) !== nothing
        for T in (Float32, Float64, ComplexF32, ComplexF64)
            test_allocation_free_refactorization(LinearSolve.BLISLUFactorization(), T)
        end
    end
end

if LinearSolve.appleaccelerate_isavailable()
    @testset "Apple Accelerate refactorization solve! is allocation-free" begin
        for T in (Float32, Float64, ComplexF32, ComplexF64)
            test_allocation_free_refactorization(AppleAccelerateLUFactorization(), T)
        end
    end
end

# The ForwardDiff split path rebuilds the `p` partial right-hand sides through
# `xp_linsolve_rhs!` on every solve!, and everything it touches is cache-owned
# scratch. So the budget is a hard zero rather than "no worse than the primal
# solve": a per-call allocation here is per-Newton-step garbage in an AD-driven
# ODE solve, which is where this path is actually used.
const DUAL_XP_LINSOLVE_RHS! = getproperty(
    Base.get_extension(LinearSolve, :LinearSolveForwardDiffExt), :xp_linsolve_rhs!
)

function dual_linear_problem(n, p)
    A = [
        ForwardDiff.Dual{Nothing}(
            float(i == j ? 10 + i : 0.3 * (i + j)), ntuple(k -> 0.1k + 0.01 * (i + j), p)
        ) for i in 1:n, j in 1:n
    ]
    b = [ForwardDiff.Dual{Nothing}(float(i), ntuple(k -> 0.05k + 0.1i, p)) for i in 1:n]
    return A, b
end

function dual_rhs_kernel(cache)
    return DUAL_XP_LINSOLVE_RHS!(
        cache.linear_cache.u, getfield(cache, :partials_A),
        getfield(cache, :partials_b), cache
    )
end

# Both measurements go through a function barrier deliberately. At global scope
# the returned LinearSolution cannot be proven dead and `@allocated` reports a
# spurious 32 bytes on every version, which is more than the regressions this is
# guarding against and would mask them entirely.
function dual_solve_allocations(cache)
    solve!(cache)
    solve!(cache)
    return @allocated solve!(cache)
end

function dual_rhs_allocations(cache)
    solve!(cache)
    dual_rhs_kernel(cache)
    dual_rhs_kernel(cache)
    return @allocated dual_rhs_kernel(cache)
end

@testset "ForwardDiff Dual solve! is allocation-free" begin
    # Shapes chosen to straddle DUAL_RHS_GEMV_CUTOFF so both branches of the
    # fused kernel are covered: m*n*p is 108 and 8192 (hand loop) against 49152
    # (gemv). The two small ones also guard against a per-element or per-partial
    # allocation hiding in a case small enough for the optimizer to unroll.
    @testset "n = $n, p = $p" for (n, p) in ((6, 3), (32, 8), (64, 12))
        A, b = dual_linear_problem(n, p)
        A_primal = ForwardDiff.value.(A)
        b_primal = ForwardDiff.value.(b)

        # The fused dense-∂A rhs construction on its own.
        @test dual_rhs_allocations(init(LinearProblem(A, b), LUFactorization())) == 0

        # Whole solve!, for each way partials can enter the problem: Dual b only
        # and Dual A only take different `xp_linsolve_rhs!` methods than both.
        @test dual_solve_allocations(init(LinearProblem(A, b), LUFactorization())) == 0
        @test dual_solve_allocations(
            init(LinearProblem(A_primal, b), LUFactorization())
        ) == 0
        @test dual_solve_allocations(
            init(LinearProblem(A, b_primal), LUFactorization())
        ) == 0
    end
end

# SupernodalLU's sweep proof lives in `qa/supernodal_allocations.jl`, which only
# the QA group includes: this file also runs under `[AppleAccelerate]`, which
# covers `pre`, and that proof only holds on 1.12 (it bottoms out in stdlib
# `ldiv!`/`mul!` wrappers).  The direct-BLAS proofs above hold on every release.

@check_allocs allocation_checked_ilu0_ldiv!(y, P, x) = ldiv!(y, P, x)
@check_allocs allocation_checked_ilu0_ldiv_ip!(P, x) = ldiv!(P, x)
# `ilu0!` contains a deliberately allocating cold path that constructs a new
# matching after breakdown. These static proofs cover the allocation-free warm
# numeric kernel it calls; the runtime `precs` checks below cover the public
# wrapper on healthy warm updates.
@check_allocs allocation_checked_ilu0_refactor_sparse!(P, A) =
    LinearSolve._ilu0_factor_hot!(P, A, Val(:none), nothing, false)
@check_allocs allocation_checked_ilu0_refactor_wuniform!(P, W) =
    LinearSolve._ilu0_factor_hot!(
    P, W.J, Val(:uniform), -W.mass_matrix.λ / W.gamma, false
)
@check_allocs allocation_checked_ilu0_refactor_wdiagonal!(P, W) =
    LinearSolve._ilu0_factor_hot!(
    P, W.J, Val(:diagonal), (-inv(W.gamma), W.mass_matrix.diag), false
)

function ilu0_precs_warm_allocations(precs, A)
    precs(A, nothing)
    return @allocated precs(A, nothing)
end

@testset "ILU0Preconditioner hot paths are allocation-free" begin
    n = 64
    A = spdiagm(0 => fill(4.0, n), 1 => fill(-1.0, n - 1), -1 => fill(-1.0, n - 1))
    P = ilu0(A)
    x = ones(n)
    y = similar(x)
    W_u = LinearSolve.SciMLOperators.WOperator{true}(I, 0.5, A, zeros(n))
    W_d = LinearSolve.SciMLOperators.WOperator{true}(Diagonal(fill(2.0, n)), 0.5, A, zeros(n))

    @test allocation_checked_ilu0_ldiv!(y, P, x) === y
    @test allocation_checked_ilu0_ldiv_ip!(P, y) === y
    @test allocation_checked_ilu0_refactor_sparse!(P, A) === P
    @test allocation_checked_ilu0_refactor_wuniform!(P, W_u) === P
    @test allocation_checked_ilu0_refactor_wdiagonal!(P, W_d) === P

    precs_t = ILU0Precs{Float64, Int}()
    @test ilu0_precs_warm_allocations(precs_t, A) == 0
    @test ilu0_precs_warm_allocations(precs_t, W_u) == 0
    @test ilu0_precs_warm_allocations(precs_t, W_d) == 0

    # Optional pivot perturbation and an active MC64 fallback reuse their cached
    # symbolic state in warm loops as well.
    P_pivot = ilu0(A; pivot_eps = 1.0e-8)
    @test allocation_checked_ilu0_refactor_sparse!(P_pivot, A) === P_pivot
    precs_pivot = ILU0Precs{Float64, Int}(pivot_eps = 1.0e-8)
    @test ilu0_precs_warm_allocations(precs_pivot, A) == 0

    A_match = sparse([1, 2, 1], [1, 1, 2], [2.0, 1.0, 1.0], 2, 2)
    P_match = ilu0(A_match; matching_fallback = true)
    @test P_match.match.active
    @test allocation_checked_ilu0_refactor_sparse!(P_match, A_match) === P_match
    x_match = ones(2)
    y_match = similar(x_match)
    @test allocation_checked_ilu0_ldiv!(y_match, P_match, x_match) === y_match
    @test allocation_checked_ilu0_ldiv_ip!(P_match, y_match) === y_match
    precs_match = ILU0Precs{Float64, Int}(matching_fallback = true)
    @test ilu0_precs_warm_allocations(precs_match, A_match) == 0

    alg_def = LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES_ILU0
    )
    cache_def = init(LinearProblem(copy(A), ones(n)), alg_def)
    solve!(cache_def)
    copyto!(nonzeros(cache_def.A), nonzeros(A))
    cache_def.A = cache_def.A
    solve!(cache_def)
    function _default_ilu0_warm_alloc(cache, A)
        copyto!(nonzeros(cache.A), nonzeros(A))
        cache.A = cache.A
        return @allocated solve!(cache)
    end
    @test _default_ilu0_warm_alloc(cache_def, A) <= 256
end

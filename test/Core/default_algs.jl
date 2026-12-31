using LinearSolve, RecursiveFactorization, LinearAlgebra, SparseArrays, Test
using SciMLOperators: FunctionOperator, MatrixOperator, WOperator, has_concretization
using Unitful
using Zygote

struct CountingIdentityPreconditioner
    calls::Base.RefValue{Int}
end

function LinearAlgebra.ldiv!(y, P::CountingIdentityPreconditioner, x)
    P.calls[] += 1
    return copyto!(y, x)
end

@test LinearSolve.defaultalg(nothing, zeros(3)).alg === LinearSolve.DefaultAlgorithmChoice.GenericLUFactorization
prob = LinearProblem(rand(3, 3), rand(3))
solve(prob)

@testset "BigFloat default LU reverse mode (Zygote)" begin
    A = BigFloat[2 0; 0 3]
    b = BigFloat[1, 1]
    alg = LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization)
    g = Zygote.gradient(b -> sum(solve(LinearProblem(A, b), alg).u), b)[1]
    @test g !== nothing
    @test isapprox(g, BigFloat[0.5, 1 // 3]; rtol = 1.0e-12)
end

@testset "Unitful LU" begin
    Ad = Matrix([2.0 0.5; 0.1 3.0] * Unitful.NoUnits)
    bd = Vector([1.0, 2.0] * Unitful.NoUnits)
    sol = solve(LinearProblem(Ad, bd), LUFactorization())
    @test sol.u ≈ [0.33613445378151263, 0.6554621848739496]

    function percent_solve(A, b, alg, alias_A)
        prob = LinearProblem(copy(A), b)
        alias_A === nothing && return solve(prob, alg)
        return solve!(init(prob, alg; alias = LinearAliasSpecifier(; alias_A)))
    end

    M = [2.0 1.0; 1.0 3.0]
    A = (100 .* M) * u"percent"
    b = [1.0, 2.0]
    algorithms = (nothing, LUFactorization(), LUFactorization(; pivot = NoPivot()))
    @testset "$alg, alias_A = $alias_A" for alg in algorithms, alias_A in (nothing, false, true)
        sol = percent_solve(A, b, alg, alias_A)
        @test sol.retcode === ReturnCode.Success
        @test sol.u ≈ [0.2, 0.6] rtol = 4eps(Float64)
        @test norm(M * sol.u - b, Inf) ≤ 4eps(Float64)
    end

    @testset "Pivot selection" begin
        A = [0.0 100.0; 100.0 300.0] * u"percent"
        for alias_A in (nothing, false, true)
            @test percent_solve(A, b, LUFactorization(), alias_A).retcode === ReturnCode.Success
            @test percent_solve(
                A, b, LUFactorization(; pivot = NoPivot()), alias_A
            ).retcode === ReturnCode.Failure
        end
    end
end

if LinearSolve.appleaccelerate_isavailable()
    @test LinearSolve.defaultalg(nothing, zeros(50)).alg ===
        LinearSolve.DefaultAlgorithmChoice.AppleAccelerateLUFactorization
else
    @test LinearSolve.defaultalg(nothing, zeros(50)).alg ===
        LinearSolve.DefaultAlgorithmChoice.RFLUFactorization
end
prob = LinearProblem(rand(50, 50), rand(50))
solve(prob)

# RF loaded: unconditional GenericLU ends at 10, RFLU (Accelerate on Apple) from 11
@test LinearSolve.defaultalg(nothing, zeros(10)).alg ===
    LinearSolve.DefaultAlgorithmChoice.GenericLUFactorization
if LinearSolve.appleaccelerate_isavailable()
    @test LinearSolve.defaultalg(nothing, zeros(11)).alg ===
        LinearSolve.DefaultAlgorithmChoice.AppleAccelerateLUFactorization
else
    @test LinearSolve.defaultalg(nothing, zeros(11)).alg ===
        LinearSolve.DefaultAlgorithmChoice.RFLUFactorization
end

# the raised GenericLU band is Float32/Float64-only; complex stays on BLAS
let complex_alg = if LinearSolve.appleaccelerate_isavailable()
        LinearSolve.DefaultAlgorithmChoice.AppleAccelerateLUFactorization
    elseif LinearSolve.usemkl
        LinearSolve.DefaultAlgorithmChoice.MKLLUFactorization
    else
        LinearSolve.DefaultAlgorithmChoice.LUFactorization
    end
    for n in (32, 256)
        @test LinearSolve.defaultalg(nothing, zeros(ComplexF64, n)).alg === complex_alg
    end
end

# RF loaded: the GenericLU band stays shadowed by the RFLU band on every vendor
let expected = LinearSolve.appleaccelerate_isavailable() ?
        LinearSolve.DefaultAlgorithmChoice.AppleAccelerateLUFactorization :
        LinearSolve.DefaultAlgorithmChoice.RFLUFactorization
    for n in (16, 32, 100)
        @test LinearSolve.defaultalg(nothing, zeros(n)).alg === expected
    end
    if LinearSolve.isopenblas()
        for n in (128, 256, 500)
            @test LinearSolve.defaultalg(nothing, zeros(n)).alg === expected
        end
    end
end

if LinearSolve.usemkl
    @test LinearSolve.defaultalg(nothing, zeros(600)).alg ===
        LinearSolve.DefaultAlgorithmChoice.MKLLUFactorization
elseif LinearSolve.appleaccelerate_isavailable()
    @test LinearSolve.defaultalg(nothing, zeros(600)).alg ===
        LinearSolve.DefaultAlgorithmChoice.AppleAccelerateLUFactorization
else
    @test LinearSolve.defaultalg(nothing, zeros(600)).alg ===
        LinearSolve.DefaultAlgorithmChoice.LUFactorization
end

prob = LinearProblem(rand(600, 600), rand(600))
solve(prob)

@test LinearSolve.defaultalg(LinearAlgebra.Diagonal(zeros(5)), zeros(5)).alg ===
    LinearSolve.DefaultAlgorithmChoice.DiagonalFactorization

@test LinearSolve.defaultalg(
    nothing, zeros(5),
    LinearSolve.OperatorAssumptions(false)
).alg ===
    LinearSolve.DefaultAlgorithmChoice.QRFactorization

A = spzeros(2, 2)
# test that solving a singular problem doesn't error
prob = LinearProblem(A, ones(2))
@test solve(prob, UMFPACKFactorization()).retcode == ReturnCode.Singular
@test solve(prob, KLUFactorization()).retcode == ReturnCode.Singular
@test solve(prob, PureKLUFactorization()).retcode == ReturnCode.Singular
# Column-pivoted sparse QR is rank-revealing: it returns a least-squares
# solution (Success) rather than Singular on a singular system.
@test SciMLBase.successful_retcode(solve(prob, SparseColumnPivotedQRFactorization()).retcode)

# Non-square sparse QR mirrors the KLU/UMFPACK structure split: less-structured
# (small) systems use the pure-Julia column-pivoted QR; more-structured
# (large + dense) systems use SuiteSparse SPQR via `QRFactorization`.
@test LinearSolve.defaultalg(
    sprand(20, 10, 0.3), zeros(20), LinearSolve.OperatorAssumptions(false)
).alg === LinearSolve.DefaultAlgorithmChoice.SparseColumnPivotedQRFactorization
if Base.USE_GPL_LIBS
    @test LinearSolve.defaultalg(
        sprand(2000, 1500, 0.5) + sparse(1:1500, 1:1500, 1.0, 2000, 1500),
        zeros(2000), LinearSolve.OperatorAssumptions(false)
    ).alg === LinearSolve.DefaultAlgorithmChoice.QRFactorization
end
let Anq = sprand(40, 25, 0.2) + sparse(1:25, 1:25, 1.0, 40, 25), bnq = rand(40)
    solnq = solve(LinearProblem(Anq, bnq))
    @test SciMLBase.successful_retcode(solnq.retcode)
    # least-squares solution satisfies the normal equations
    @test norm(Anq' * (Anq * solnq.u) - Anq' * bnq) < 1.0e-8
end

# Square sparse singular: the default sparse LU (PureKLU) falls back to the
# column-pivoted sparse QR and succeeds.
let As = sparse([1.0 0.0; 0.0 0.0]), bs = [1.0, 0.0]
    sols = solve(LinearProblem(As, bs))
    @test SciMLBase.successful_retcode(sols.retcode)
    @test all(isfinite, sols.u)
end

# Both KLU backends detect singular factors even with an explicit stored zero.
let A_ez = sparse([1, 2], [1, 2], [1.0, 0.0], 2, 2), b_ez = ones(2)
    klu_sol = solve(LinearProblem(A_ez, b_ez), KLUFactorization())
    @test klu_sol.retcode == ReturnCode.Singular
    @test !any(isnan, klu_sol.u)  # not a silent NaN Success
    @test solve(LinearProblem(A_ez, b_ez), PureKLUFactorization()).retcode ==
        ReturnCode.Singular
end

let A = sparse([1.0 0.0; 0.0 2.0]), b = [NaN, 1.0]
    for alg in (KLUFactorization(), PureKLUFactorization())
        @test solve(LinearProblem(A, b), alg).retcode == ReturnCode.Failure
    end
end

# Generic (non-BLAS) element types such as BigFloat use the pure-Julia PureKLU as
# the default sparse LU — no `using Sparspak` required. This is the path BVP
# solvers hit for BigFloat problems.
let n = 20
    A_bf = sprand(BigFloat, n, n, 0.3) + (n * one(BigFloat)) * I
    b_bf = rand(BigFloat, n)
    @test LinearSolve.defaultalg(A_bf, b_bf, LinearSolve.OperatorAssumptions(true)).alg ===
        LinearSolve.DefaultAlgorithmChoice.KLUFactorization
    sol_bf = solve(LinearProblem(A_bf, b_bf))
    @test SciMLBase.successful_retcode(sol_bf.retcode)
    @test eltype(sol_bf.u) === BigFloat
    @test norm(A_bf * sol_bf.u - b_bf) / norm(b_bf) < 1.0e-30
    # Re-solve with a same-pattern numeric update (mimics Newton iterations):
    # PureKLU must refactor rather than reuse a stale factorization.
    cache_bf = init(LinearProblem(A_bf, b_bf))
    solve!(cache_bf)
    A_bf2 = copy(A_bf)
    A_bf2.nzval .*= 3
    cache_bf.A = A_bf2
    sol_bf2 = solve!(cache_bf)
    @test norm(A_bf2 * sol_bf2.u - b_bf) / norm(b_bf) < 1.0e-30
end
# Square sparse BigFloat singular system falls back to the generic column-pivoted
# sparse QR and succeeds.
let As_bf = sparse(BigFloat.([1 2 3; 2 4 6; 1 1 1])), bs_bf = BigFloat.([1, 2, 3])
    sol = solve(LinearProblem(As_bf, bs_bf))
    @test SciMLBase.successful_retcode(sol.retcode)
    @test all(isfinite, sol.u)
end

# Single-precision sparse has no UMFPACK/KLU (SuiteSparse) support, so the
# default polyalgorithm — which eagerly builds a cacheval for *every* slot, not
# just the selected one — must not try to allocate an UMFPACK cacheval for it.
# CHOLMOD on 32-bit Julia only accepts Ti<:Int32 index types.
const _SPARSE_INDEX_TYPES = Sys.WORD_SIZE == 64 ? (Int64, Int32) : (Int32,)
@testset "Sparse $T with $Ti indices" for T in (Float32, ComplexF32),
        Ti in _SPARSE_INDEX_TYPES

    n = 20
    A32 = sparse(Ti.(1:n), Ti.(1:n), fill(T(n), n), n, n) +
        sparse(Ti.(1:(n - 1)), Ti.(2:n), fill(T(1), n - 1), n, n)
    b32 = ones(T, n)
    @test A32 isa SparseMatrixCSC{T, Ti}
    @test LinearSolve.defaultalg(A32, b32, LinearSolve.OperatorAssumptions(true)).alg ===
        LinearSolve.DefaultAlgorithmChoice.KLUFactorization
    sol32 = solve(LinearProblem(A32, b32))
    @test SciMLBase.successful_retcode(sol32.retcode)
    @test eltype(sol32.u) === T
    @test norm(A32 * sol32.u - b32) / norm(b32) < 1.0f-5
end

@test LinearSolve.defaultalg(sprand(10^4, 10^4, 1.0e-5) + I, zeros(1000)).alg ===
    LinearSolve.DefaultAlgorithmChoice.KLUFactorization
prob = LinearProblem(sprand(1000, 1000, 0.5), zeros(1000))
solve(prob)

# 11k×11k dense-sparse solve OOMs the 32-bit CI runner during SupernodalLU
# symbolic analysis (`sym_pattern`); keep the algorithm-selection check on all
# platforms but only `solve` the huge problem on 64-bit.
@test LinearSolve.defaultalg(sprand(11000, 11000, 0.001), zeros(11000)).alg ===
    LinearSolve.DefaultAlgorithmChoice.SupernodalLUFactorization
if Sys.WORD_SIZE == 64
    prob = LinearProblem(sprand(11000, 11000, 0.5), zeros(11000))
    solve(prob)
end

@testset "One-shot default solve inference" begin
    A = [3.0 1.0; 2.0 4.0]
    b = [1.0, 2.0]
    @test (@inferred solve(LinearProblem(A, b))).u ≈ A \ b
    prob = LinearProblem(sparse(A), b)
    @test (@inferred solve(prob)).u ≈ A \ b
    @inferred init(prob, nothing)
end

prob = LinearProblem(big.(rand(10, 10)), big.(zeros(10)))
solve(prob)

## Operator defaults
## https://github.com/SciML/LinearSolve.jl/issues/414

m, n = 2, 2
A = rand(m, n)
b = rand(m)
x = rand(n)
f = (w, v, u, p, t) -> mul!(w, A, v)
fadj = (w, v, u, p, t) -> mul!(w, A', v)
funcop = FunctionOperator(f, x, b; op_adjoint = fadj)
prob = LinearProblem(funcop, b)
sol1 = solve(prob)
sol2 = solve(prob, LinearSolve.KrylovJL_GMRES())
@test sol1.u == sol2.u

m, n = 3, 2
A = rand(m, n)
b = rand(m)
x = rand(n)
f = (w, v, u, p, t) -> mul!(w, A, v)
fadj = (w, v, u, p, t) -> mul!(w, A', v)
funcop = FunctionOperator(f, x, b; op_adjoint = fadj)
prob = LinearProblem(funcop, b)
sol1 = solve(prob)
sol2 = solve(prob, LinearSolve.KrylovJL_LSMR())
@test sol1.u == sol2.u

m, n = 2, 3
A = rand(m, n)
b = rand(m)
x = rand(n)
f = (w, v, u, p, t) -> mul!(w, A, v)
fadj = (w, v, u, p, t) -> mul!(w, A', v)
funcop = FunctionOperator(f, x, b; op_adjoint = fadj)
prob = LinearProblem(funcop, b)
sol1 = solve(prob)
sol2 = solve(prob, LinearSolve.KrylovJL_CRAIGMR())
@test sol1.u == sol2.u

# One builder, so both operators share a closure type and `reinit!` can retype the cache.
function nonsquare_funcop(A, b)
    return FunctionOperator(
        (w, v, u, p, t) -> mul!(w, A, v), zeros(size(A, 2)), b;
        op_adjoint = (w, v, u, p, t) -> mul!(w, A', v)
    )
end

# The non-square operator defaults ran on the LSMR / CRAIGMR workspace but read stats and
# `x` back from the `:KrylovJL_GMRES` slot: `Failure` with `iters = 0`, and a stale `u`
# once it stopped aliasing. https://github.com/SciML/LinearSolve.jl/issues/1294
@testset "non-square operator defaults report their own stats" begin
    for (m, n, alg) in (
            (30, 12, LinearSolve.KrylovJL_LSMR()),
            (12, 30, LinearSolve.KrylovJL_CRAIGMR()),
        )
        A = rand(m, n)
        b = rand(m)
        prob = LinearProblem(nonsquare_funcop(A, b), b)
        sol1 = solve(prob; maxiters = 500)
        sol2 = solve(prob, alg; maxiters = 500)
        @test sol1.retcode === sol2.retcode
        @test SciMLBase.successful_retcode(sol1)
        @test sol1.iters == sol2.iters
        @test sol1.u == sol2.u

        # A `u` the workspaces do not alias must still get the current solve's answer.
        cache = init(prob; maxiters = 500)
        first_u = copy(solve!(cache).u)
        A2 = rand(m, n)
        b2 = rand(m)
        SciMLBase.reinit!(cache; A = nonsquare_funcop(A2, b2), b = b2, u = zeros(n))
        second_u = copy(solve!(cache).u)
        @test second_u != first_u
        @test second_u ≈ solve(
            LinearProblem(nonsquare_funcop(A2, b2), b2), alg; maxiters = 500
        ).u
    end
end

# Default for Underdetermined problem but the size is a long rectangle.
# `A` is rank-deficient, so the unpivoted-QR default falls back to column-pivoted
# QR and returns the same least-squares solution as `A \ b` (it used to report
# `ReturnCode.Failure` with an all-zero `u`).
# https://github.com/SciML/LinearSolve.jl/issues/531
A = [
    2.0 1.0
    0.0 0.0
    0.0 0.0
]
b = [1.0, 0.0, 0.0]
res = A \ b
prob = LinearProblem(copy(A), copy(b))
sol = solve(prob)

@test SciMLBase.successful_retcode(sol.retcode)
@test sol.u ≈ res

## Show that we cannot select a default alg once by checking the rank, since it might change
## later in the cache
## Common occurrence for iterative nonlinear solvers using linear solve
A = [
    2.0 1.0
    1.0 1.0
    0.0 0.0
]
b = [1.0, 1.0, 0.0]
prob = LinearProblem(A, b)

cache = init(prob)
sol = solve!(cache)

@test sol.u ≈ [0.0, 1.0]

A_deficient = [
    2.0 1.0
    0.0 0.0
    0.0 0.0
]
# Reference computed up front: `cache.A = X` stores `X` itself and the in-place
# QR overwrites it.
res_deficient = A_deficient \ b
cache.A = copy(A_deficient)

sol = solve!(cache)

# The rank dropped between solves; the pivoted-QR fallback handles it in the
# cache just as it does on a fresh solve.
@test SciMLBase.successful_retcode(sol.retcode)
@test sol.u ≈ res_deficient

## Non-square Sparse Defaults
# https://github.com/SciML/NonlinearSolve.jl/issues/599
# Int64 CSC indices are only valid for SuiteSparse/CHOLMOD on 64-bit.
if Sys.WORD_SIZE == 64
    A = SparseMatrixCSC{Float64, Int64}(
        [
            1.0 0.0
            1.0 1.0
        ]
    )
    b = ones(2)
    A2 = hcat(A, A)
    prob = LinearProblem(A, b)
    @test SciMLBase.successful_retcode(solve(prob))

    prob2 = LinearProblem(A2, b)
    @test SciMLBase.successful_retcode(solve(prob2))
end

A = SparseMatrixCSC{Float64, Int32}(
    [
        1.0 0.0
        1.0 1.0
    ]
)
b = ones(2)
A2 = hcat(A, A)
prob = LinearProblem(A, b)
# Previously broken on the Sparspak path (its init_cacheval requires the index
# integer type to match); the PureKLU default handles Int32-indexed sparse.
@test SciMLBase.successful_retcode(solve(prob))

prob2 = LinearProblem(A2, b)
@test SciMLBase.successful_retcode(solve(prob2))

# Column-Pivoted QR fallback on failed LU
A = [
    1.0 0 0 0
    0 1 0 0
    0 0 1 0
    0 0 0 0
]
b = rand(4)
prob = LinearProblem(A, b)
sol = solve(
    prob,
    LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.LUFactorization; safetyfallback = false
    )
)
@test sol.retcode === ReturnCode.Singular
@test sol.u == zeros(4)

sol = solve(prob)
@test sol.u ≈ svd(A) \ b

# Test that QR fallback restores cache.A from prob.A after in-place LU corruption
# (Regression test for https://github.com/SciML/LinearSolve.jl/issues/887)
# In-place LU (MKL, AppleAccelerate, Generic, RF) corrupts cache.A via getrf!.
# The fallback must restore cache.A from the backup before running QR.
# Use a non-trivial singular matrix (not already in LU-factored form) so that
# in-place LU actually changes cache.A.
A_singular = Float64[
    0.48 0.77 0.35 0.12
    0.91 0.24 0.68 0.55
    0.63 0.42 0.19 0.87
    0.0 0.0 0.0 0.0
]
b_singular = Float64[0.31, 0.72, 0.56, 0.14]

sol_qr = solve(
    LinearProblem(copy(A_singular), copy(b_singular)), QRFactorization(ColumnNorm())
)

# Test through GenericLUFactorization explicitly (in-place via generic_lufact!)
sol_generic = solve(
    LinearProblem(copy(A_singular), copy(b_singular)),
    LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.GenericLUFactorization
    )
)
@test sol_generic.retcode === ReturnCode.Success
@test sol_generic.u ≈ sol_qr.u

# Test through default solver (selects GenericLUFactorization for size ≤ 10)
prob_singular = LinearProblem(copy(A_singular), copy(b_singular))
sol_default = solve(prob_singular)
@test sol_default.retcode === ReturnCode.Success
@test sol_default.u ≈ sol_qr.u

# Verify prob.A is not modified (serves as zero-cost backup)
prob_backup = LinearProblem(copy(A_singular), copy(b_singular))
cache_backup = init(prob_backup)
@test !(cache_backup.A === cache_backup.cacheval.A_backup) # not aliased
@test cache_backup.cacheval.A_backup === prob_backup.A      # references prob.A
solve!(cache_backup)
@test prob_backup.A ≈ A_singular  # prob.A unchanged

# Regression test: A_backup must be updated from cache.A before each LU solve.
# When a caller (e.g. NonlinearSolve) reuses the cache with a different matrix via
# copyto!(cache.A, new_J), the QR fallback must use the current matrix, not the
# stale initial one.
prob_reuse = LinearProblem(copy(A_singular), copy(b_singular))
cache_reuse = init(prob_reuse)
sol1 = solve!(cache_reuse)
@test sol1.retcode === ReturnCode.Success

# Now update cache.A with a different singular matrix (same size) and re-solve.
# This simulates NonlinearSolve updating the Jacobian between Newton steps.
A_singular2 = Float64[
    0.0 0.0 0.0 0.0
    0.0 2.0 0.0 0.0
    0.0 0.0 3.0 0.0
    0.0 0.0 0.0 0.0
]
b_singular2 = Float64[0.0, 4.0, 9.0, 0.0]
copyto!(cache_reuse.A, A_singular2)
cache_reuse.A = cache_reuse.A  # trigger setproperty! to sync A_backup
copyto!(cache_reuse.b, b_singular2)
sol2 = solve!(cache_reuse)
@test sol2.retcode === ReturnCode.Success
sol_qr2 = solve(
    LinearProblem(copy(A_singular2), copy(b_singular2)), QRFactorization(ColumnNorm())
)
@test sol2.u ≈ sol_qr2.u

# https://github.com/SciML/LinearSolve.jl/issues/1306
@testset "extension LU defaults back up A before falling back" begin
    n = 20
    alg = LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.RFLUFactorization
    )
    A_first = rand(n, n) + n * I
    b = rand(n)
    cache = init(LinearProblem(copy(A_first), copy(b)), alg)
    @test solve!(cache).u ≈ A_first \ b

    A_second = rand(n, n) + n * I
    A_second[:, 2] .= 0.0
    for reassign in (
            c -> (c.A = copy(A_second)),
            c -> (copyto!(c.A, A_second); c.A = c.A),
        )
        cache = init(LinearProblem(copy(A_first), copy(b)), alg)
        solve!(cache)
        reassign(cache)
        sol = solve!(cache)
        @test sol.retcode === ReturnCode.Success
        @test sol.u ≈ qr(A_second, ColumnNorm()) \ b
        @test !(sol.u ≈ qr(A_first, ColumnNorm()) \ b)
    end
end

# Regression test for https://github.com/SciML/LinearSolve.jl/issues/890
# WOperator with init_cacheval overload that unwraps A.J (as OrdinaryDiffEqDifferentiation does)
function LinearSolve.init_cacheval(
        alg::LinearSolve.DefaultLinearSolver, A::WOperator, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{Bool, LinearSolve.LinearVerbosity},
        assumptions::LinearSolve.OperatorAssumptions
    )
    return LinearSolve.init_cacheval(
        alg, A.J, b, u, Pl, Pr,
        maxiters, abstol, reltol, verbose, assumptions
    )
end

A_w = sparse([-1.0 0.5; 0.3 -1.0])
J_w = MatrixOperator(A_w)
M_w = MatrixOperator(sparse([1.0 0.0; 0.0 1.0]))
W = WOperator{true}(M_w, 1.0, J_w, [1.0, 0.5])
prob_w = LinearProblem(W, [1.0, 2.0])
sol_w = solve(prob_w)
@test sol_w.retcode === ReturnCode.Success

# Post-solve residual check: near-singular matrix where LU "succeeds" but gives garbage
# LU doesn't flag near-zero pivots, only exact zeros. The residual check catches this.
using Random
Random.seed!(42)
n = 20
U = qr(randn(n, n)).Q * Diagonal(vcat(1.0e-15, ones(n - 1)))  # one near-zero singular value
A_nearsing = Matrix(U * Diagonal(ones(n)) * U')
# Make it clearly near-singular but with no exact zero pivot
A_nearsing .+= 1.0e-16 * randn(n, n)
b_nearsing = randn(n)

# Without safetyfallback, LU result is returned as-is (may be garbage)
sol_nosafe = solve(
    LinearProblem(copy(A_nearsing), copy(b_nearsing)),
    LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.GenericLUFactorization; safetyfallback = false
    )
)
# With residualsafety=true, residual check should trigger QR fallback
sol_safe = solve(
    LinearProblem(copy(A_nearsing), copy(b_nearsing)),
    LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.GenericLUFactorization;
        residualsafety = true
    )
)
sol_qr_ref = solve(
    LinearProblem(copy(A_nearsing), copy(b_nearsing)),
    QRFactorization(ColumnNorm())
)
# The safe fallback should give a much better solution than raw LU
resid_nosafe = norm(A_nearsing * sol_nosafe.u - b_nearsing)
resid_safe = norm(A_nearsing * sol_safe.u - b_nearsing)
resid_qr = norm(A_nearsing * sol_qr_ref.u - b_nearsing)
@test resid_safe <= 10 * resid_qr || resid_safe < 1.0e-10  # safe is close to QR quality
@test sol_safe.retcode === ReturnCode.Success

# Well-conditioned matrix: residual check should NOT trigger fallback
A_wellcond = Float64[4 1; 1 3]
b_wellcond = Float64[1.0, 2.0]
sol_well = solve(LinearProblem(copy(A_wellcond), copy(b_wellcond)))
@test sol_well.retcode === ReturnCode.Success
@test sol_well.u ≈ A_wellcond \ b_wellcond

# safetyfallback=false skips residual check entirely
sol_no_fallback = solve(
    LinearProblem(copy(A_nearsing), copy(b_nearsing)),
    LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.LUFactorization; safetyfallback = false
    )
)
# Should return without fallback (no error, but possibly bad solution)
@test sol_no_fallback.retcode === ReturnCode.Success

# Individual LU algorithm residualsafety tests
# LUFactorization(residualsafety=true) on near-singular matrix → APosterioriSafetyFailure
sol_lu_rs = solve(
    LinearProblem(copy(A_nearsing), copy(b_nearsing)),
    LUFactorization(residualsafety = true)
)
@test sol_lu_rs.retcode === ReturnCode.APosterioriSafetyFailure

# GenericLUFactorization(residualsafety=true) on near-singular matrix → APosterioriSafetyFailure
sol_glu_rs = solve(
    LinearProblem(copy(A_nearsing), copy(b_nearsing)),
    GenericLUFactorization(residualsafety = true)
)
@test sol_glu_rs.retcode === ReturnCode.APosterioriSafetyFailure

# Callers with backend convergence metadata pass it through the failing check (#1166)
cache_meta = init(LinearProblem(copy(A_nearsing), copy(b_nearsing)), LUFactorization())
sol_meta = LinearSolve._check_residual_safety(
    cache_meta, cache_meta.alg, A_nearsing, ones(n); iters = 7, resid = 1.25
)
@test sol_meta.retcode === ReturnCode.APosterioriSafetyFailure
@test sol_meta.iters == 7
@test sol_meta.resid == 1.25
# Defaults keep the failure solution type-identical to the success path
sol_default_meta = LinearSolve._check_residual_safety(
    cache_meta, cache_meta.alg, A_nearsing, ones(n)
)
@test sol_default_meta.retcode === ReturnCode.APosterioriSafetyFailure
@test sol_default_meta.iters == 0
@test sol_default_meta.resid === nothing

# A nonfinite residual must not pass the comparison with the tolerance.
@test LinearSolve._check_residual_safety(
    cache_meta, cache_meta.alg, A_nearsing, fill(NaN, n)
).retcode === ReturnCode.APosterioriSafetyFailure

# Default LUFactorization() on near-singular matrix → ReturnCode.Success (no check)
sol_lu_default = solve(
    LinearProblem(copy(A_nearsing), copy(b_nearsing)),
    LUFactorization()
)
@test sol_lu_default.retcode === ReturnCode.Success

# Well-conditioned matrix: residualsafety=true should still succeed
sol_lu_well_rs = solve(
    LinearProblem(copy(A_wellcond), copy(b_wellcond)),
    LUFactorization(residualsafety = true)
)
@test sol_lu_well_rs.retcode === ReturnCode.Success
@test sol_lu_well_rs.u ≈ A_wellcond \ b_wellcond

# QR fallback reuse: after QR fallback, subsequent solves with the same matrix
# should use QR (not the corrupted in-place LU cache).
# Regression test for https://github.com/SciML/LinearSolve.jl/issues/911
# Simulates the ODE solver pattern: first solve triggers QR fallback,
# then subsequent stages reuse the factorization without updating A.
A_illcond = copy(A_nearsing)
b1 = randn(n)
b2 = randn(n)
prob_reuse_qr = LinearProblem(A_illcond, b1)
alg_reuse = LinearSolve.DefaultLinearSolver(
    LinearSolve.DefaultAlgorithmChoice.GenericLUFactorization;
    residualsafety = true
)
cache_qr_reuse = init(prob_reuse_qr, alg_reuse)
sol_stage1 = solve!(cache_qr_reuse)
@test sol_stage1.retcode === ReturnCode.Success
@test cache_qr_reuse.cacheval.fell_back_to_qr
# Stage 2: only change b, not A (simulates Rosenbrock stage reuse)
cache_qr_reuse.b = b2
sol_stage2 = solve!(cache_qr_reuse)
@test sol_stage2.retcode === ReturnCode.Success
# Verify the solution matches a fresh QR solve (not corrupted by LU)
sol_qr_stage2_ref = solve(LinearProblem(copy(A_nearsing), copy(b2)), QRFactorization(ColumnNorm()))
@test sol_stage2.u ≈ sol_qr_stage2_ref.u
# After setting a new A, fell_back_to_qr should be reset
cache_qr_reuse.A = copy(A_nearsing)  # triggers setproperty! for :A
@test !cache_qr_reuse.cacheval.fell_back_to_qr

# === Sparse KLU fast-path heuristic ===
# Tunes the sparse default-alg dispatch so that "small enough" sparse problems
# always pick KLU regardless of density. The previous heuristic only used
# density × size, which routed e.g. a 199×199 sparse matrix at 2.5% density to
# UMFPACK even though KLU is algorithmically the right tool for that size.
let
    # Small sparse, high density → fast path (length(b) ≤ 1_000) picks KLU
    A_small_dense = sprand(100, 100, 0.5) + I
    @test LinearSolve.defaultalg(A_small_dense, rand(100), LinearSolve.OperatorAssumptions(true)).alg ===
        LinearSolve.DefaultAlgorithmChoice.KLUFactorization

    # Right at the fast-path boundary, length(b) = 1_000, still picks KLU
    A_boundary = sprand(1_000, 1_000, 0.5) + I
    @test LinearSolve.defaultalg(A_boundary, rand(1_000), LinearSolve.OperatorAssumptions(true)).alg ===
        LinearSolve.DefaultAlgorithmChoice.KLUFactorization

    # Just past the fast-path boundary on a dense matrix → UMFPACK
    A_past = sprand(1_001, 1_001, 0.5) + I
    @test LinearSolve.defaultalg(A_past, rand(1_001), LinearSolve.OperatorAssumptions(true)).alg ===
        LinearSolve.DefaultAlgorithmChoice.SupernodalLUFactorization

    # Medium-size, very sparse (density < 2e-4) → density branch picks KLU
    n = 9_000
    A_diag = spdiagm(0 => ones(n))
    @test nnz(A_diag) / length(A_diag) < 2.0e-4
    @test LinearSolve.defaultalg(A_diag, rand(n), LinearSolve.OperatorAssumptions(true)).alg ===
        LinearSolve.DefaultAlgorithmChoice.KLUFactorization

    # Medium-size, dense sparse → UMFPACK. Skip materializing the 5k×5k
    # density-0.5 matrix on 32-bit (OOM on the x86 CI lane).
    if Sys.WORD_SIZE == 64
        A_med_dense = sprand(5_000, 5_000, 0.5) + I
        @test LinearSolve.defaultalg(A_med_dense, rand(5_000), LinearSolve.OperatorAssumptions(true)).alg ===
            LinearSolve.DefaultAlgorithmChoice.SupernodalLUFactorization
    end
end

# === Sparse LU → SPQR fallback ===
# Mirrors the dense LU → QR fallback: if the sparse LU (KLU, UMFPACK,
# Sparspak) reports failure or produces non-finite values, the default
# solver retries with sparse column-pivoted QR (SPQR).
let
    # 1) Structurally singular small sparse matrix: direct KLU returns
    # Singular; default solver falls back and returns Success.
    A_singular = spzeros(3, 3)
    b_singular = ones(3)
    @test solve(LinearProblem(A_singular, b_singular), KLUFactorization()).retcode ===
        ReturnCode.Singular
    sol = solve(LinearProblem(A_singular, b_singular))
    @test sol.retcode === ReturnCode.Success
    @test all(iszero, sol.u)  # least-squares solution of A = 0

    # 2) Rank-deficient (zero row) — least-squares solution exists.
    A_rd = sparse([1.0 2.0; 0.0 0.0])
    b_rd = [3.0, 0.0]
    sol_rd = solve(LinearProblem(A_rd, b_rd))
    @test sol_rd.retcode === ReturnCode.Success

    # 3) ComplexF64 singular sparse → fallback also fires.
    A_c = sparse(ComplexF64[0 0; 0 0])
    b_c = ComplexF64[1.0, 1.0]
    @test solve(LinearProblem(A_c, b_c)).retcode === ReturnCode.Success

    # 4) safetyfallback = false ⇒ no fallback; LU's Singular propagates.
    alg_nofallback = LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.KLUFactorization; safetyfallback = false
    )
    @test solve(LinearProblem(spzeros(3, 3), ones(3)), alg_nofallback).retcode ===
        ReturnCode.Singular

    # 5) Reuse path: after fallback, changing only b should reuse the cached QR.
    cache_sp = init(LinearProblem(spzeros(4, 4), ones(4)))
    sol1 = solve!(cache_sp)
    @test sol1.retcode === ReturnCode.Success
    @test cache_sp.cacheval.fell_back_to_qr
    cache_sp.b = -ones(4)
    sol2 = solve!(cache_sp)
    @test sol2.retcode === ReturnCode.Success
    # Setting a new A clears the QR-fallback flag
    cache_sp.A = spzeros(4, 4)
    @test !cache_sp.cacheval.fell_back_to_qr

    # 6) UMFPACK path (length(b) > fast-path boundary, dense enough).
    # Zero row makes A rank-deficient; b[1] ≠ 0 ⇒ least-squares residual is ≥ 1.
    n_u = 1_200
    A_u = sprand(n_u, n_u, 0.001) + 1.0 * I
    A_u = SparseMatrixCSC(A_u)
    A_u[1, :] .= 0
    A_u = sparse(A_u)
    @test LinearSolve.defaultalg(A_u, ones(n_u), LinearSolve.OperatorAssumptions(true)).alg ===
        LinearSolve.DefaultAlgorithmChoice.SupernodalLUFactorization
    sol_u = solve(LinearProblem(A_u, ones(n_u)))
    @test sol_u.retcode === ReturnCode.Success
    # Sanity: a non-singular matrix should NOT fall back.
    A_nons = spdiagm(0 => ones(50), 1 => fill(-0.5, 49), -1 => fill(-0.5, 49))
    sol_nons = solve(LinearProblem(A_nons, rand(50)))
    @test sol_nons.retcode === ReturnCode.Success
    @test !init(LinearProblem(A_nons, rand(50))).cacheval.fell_back_to_qr
end

# Regression test for https://github.com/SciML/LinearSolve.jl/issues/991:
# `KLUFactorization(; reuse_symbolic = false)` on a singular matrix used to
# throw `LinearAlgebra.SingularException` because the `reuse_symbolic = false`
# branch in `solve!(::LinearCache, ::KLUFactorization)` called `KLU.klu(A)`
# without `check = false`. It now returns `ReturnCode.Singular` like the
# `reuse_symbolic = true` branch.
let
    Is = [1, 2, 4, 1, 5, 7, 9]
    Js = [4, 4, 4, 7, 8, 9, 10]
    Vs = [
        0.35209876935890616, 0.11497167473826142, 0.24468931805408345,
        0.056730539026381366, 0.9152256278300128, 0.46648361943562067,
        0.6891333467010995,
    ]
    A_991 = sparse(Is, Js, Vs, 10, 10)
    pr_991 = LinearProblem(A_991, rand(10))
    @test solve(pr_991, KLUFactorization()).retcode === ReturnCode.Singular
    @test solve(pr_991, KLUFactorization(; reuse_symbolic = false)).retcode ===
        ReturnCode.Singular
    # Default solver path: should fall back to SPQR and succeed.
    @test solve(pr_991).retcode === ReturnCode.Success
end

# `has_concretization` used to answer `true` for any `WOperator` without looking at its
# Jacobian, so a matrix-free `J` claimed it could be concretized and then threw a
# `MethodError` out of `convert`. Fixed in SciMLOperators (SciML/SciMLOperators.jl#427). The default solver builds a cacheval for every
# slot it holds, several of which concretize, so this happened during `init` before any
# algorithm ran, while an explicit Krylov solve on the same operator worked fine.
# See SciML/LinearSolve.jl#1236.
@testset "matrix-free WOperator reaches the default solver (#1236)" begin
    n = 40
    Jm = rand(n, n) + n * I
    bw = rand(n)
    γ = 0.1
    fj(v, u, p, t) = Jm * v
    fj(w, v, u, p, t) = mul!(w, Jm, v)
    Jfree = FunctionOperator(fj, zeros(n), zeros(n); islinear = true)

    Wfree = WOperator{true}(I, γ, Jfree, zeros(n))
    Wdense = WOperator{true}(I, γ, Jm, zeros(n))
    ref = (Jm - I / γ) \ bw

    @test !has_concretization(Wfree)
    @test has_concretization(Wdense)

    # This is what threw: `init` builds every slot.
    sol = solve(LinearProblem(Wfree, bw))
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ ref rtol = 1.0e-6

    # A concretizable Jacobian is untouched and still reaches the shifted-system path.
    @test LinearSolve.defaultalg(Wdense, bw, OperatorAssumptions(true)).alg ===
        LinearSolve.DefaultAlgorithmChoice.LHLFactorization
    @test solve(LinearProblem(Wdense, bw)).u ≈ ref rtol = 1.0e-8
end

@testset "default matrix-free solver uses supplied preconditioners" begin
    n = 4
    Jm = rand(n, n) + n * I
    b = rand(n)
    fj(v, u, p, t) = Jm * v
    fj(w, v, u, p, t) = mul!(w, Jm, v)
    Jfree = FunctionOperator(fj, zeros(n), zeros(n); islinear = true)
    Wfree = WOperator{true}(I, 0.1, Jfree, zeros(n))
    Pl = CountingIdentityPreconditioner(Ref(0))
    Pr = CountingIdentityPreconditioner(Ref(0))

    solve(LinearProblem(Wfree, b), nothing; Pl, Pr)

    @test Pl.calls[] > 0
    @test Pr.calls[] > 0
end

@testset "Hermitian routes like Symmetric (#1326)" begin
    rng = Random.MersenneTwister(0)
    n = 6
    M = randn(rng, n, n)
    S = (M + M') / 2
    b = randn(rng, n)
    @test !isposdef(S)

    sym = solve(LinearProblem(Symmetric(S), b))
    herm = solve(LinearProblem(Hermitian(S), b))
    @test herm.retcode == ReturnCode.Success
    @test herm.u ≈ sym.u
    @test norm(Symmetric(S) * herm.u - b) / norm(b) < 1.0e-12

    Mc = randn(rng, ComplexF64, n, n)
    Hc = (Mc + Mc') / 2
    bc = randn(rng, ComplexF64, n)
    solc = solve(LinearProblem(Hermitian(Hc), bc))
    @test solc.retcode == ReturnCode.Success
    @test norm(Hermitian(Hc) * solc.u - bc) / norm(bc) < 1.0e-12

    # CHOLMOD wants a positive definite matrix, and an indefinite sparse one throws for
    # `Symmetric` too, so the indefinite case below checks parity rather than success.
    Q = sprandn(rng, 8, 8, 0.4)
    b8 = randn(rng, 8)
    Apd = Q * Q' + 8I
    hs = solve(LinearProblem(Hermitian(Apd), b8))
    ss = solve(LinearProblem(Symmetric(Apd), b8))
    @test hs.retcode == ReturnCode.Success
    @test hs.u ≈ ss.u

    outcome(A) = try
        solve(LinearProblem(A, b8)).retcode
    catch e
        typeof(e)
    end
    Aind = sparse((Q + Q') / 2)
    @test outcome(Hermitian(Aind)) == outcome(Symmetric(Aind))

    for A in (Hermitian(S), Hermitian(Hc))
        rhs = eltype(A) <: Complex ? bc : b
        sol = solve(LinearProblem(A, rhs), BunchKaufmanFactorization())
        @test norm(A * sol.u - rhs) / norm(rhs) < 1.0e-12
    end
end

@testset "QRFactorization on banded LinearAlgebra matrices (#1443)" begin
    b = [1.0, 2.0, 3.0]
    mats = (
        Tridiagonal([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0]),
        SymTridiagonal([4.0, 4.0, 4.0], [1.0, 1.0]),
        Bidiagonal([4.0, 4.0, 4.0], [1.0, 1.0], :U),
    )
    for A in mats, pivot in (NoPivot(), ColumnNorm())
        sol = solve(LinearProblem(copy(A), copy(b)), QRFactorization(pivot))
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ Matrix(A) \ b

        # `qr!` has nowhere to put the factors, so even an aliased `A` is left as is.
        A_alias = copy(A)
        sol = solve(
            LinearProblem(A_alias, copy(b)), QRFactorization(pivot);
            alias = LinearAliasSpecifier(alias_A = true)
        )
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ Matrix(A) \ b
        @test A_alias == A
    end

    # Bands stored as sparse vectors: `similar` of these is a `SparseMatrixCSC`,
    # which takes no pivoting strategy.
    sparse_mats = (
        Tridiagonal(sparsevec([1.0, 1.0]), sparsevec([4.0, 5.0, 6.0]), sparsevec([2.0, 1.0])),
        SymTridiagonal(sparsevec([4.0, 5.0, 6.0]), sparsevec([2.0, 1.0])),
        Bidiagonal(sparsevec([4.0, 5.0, 6.0]), sparsevec([2.0, 1.0]), :U),
    )
    x = [1.0, -2.0, 3.0]
    for A in sparse_mats
        b = Matrix(A) * x
        sol = solve(LinearProblem(A, b))
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x
        for pivot in (NoPivot(), ColumnNorm()), inplace in (true, false)
            sol = solve(LinearProblem(A, b), QRFactorization(pivot, inplace))
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ x
        end
    end

    # Singular `Tridiagonal` (rows 1 and 2 are equal) with a consistent `b`.
    A = Tridiagonal([1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 0.0])
    b = [1.0, 1.0, 1.0]
    @test solve(LinearProblem(copy(A), copy(b)), LUFactorization()).retcode ==
        ReturnCode.Singular
    sol = solve(LinearProblem(copy(A), copy(b)), QRFactorization(ColumnNorm()))
    @test sol.retcode == ReturnCode.Success
    @test Matrix(A) * sol.u ≈ b
    @static if VERSION < v"1.11"
        # On Julia 1.10, LU failure on this singular tridiagonal system with a
        # consistent RHS triggers column-pivoted QR.
        for sol in (
                solve(LinearProblem(copy(A), copy(b))),
                solve!(init(LinearProblem(copy(A), copy(b)))),
            )
            @test sol.retcode == ReturnCode.Success
            @test Matrix(A) * sol.u ≈ b
        end
        # The cached QR fallback is reused for a new right-hand side.
        cache = init(LinearProblem(copy(A), copy(b)))
        @test solve!(cache).retcode == ReturnCode.Success
        @test cache.cacheval.fell_back_to_qr
        cache.b = fill(2.0, 3)
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [2.0, 4.0, 2.0] / 3
    end
end

@testset "triangular matrices reach a direct solve (#1335)" begin
    rng = Random.MersenneTwister(5)
    n = 10
    M = randn(rng, n, n) + n * I
    Ms = sparse(sprandn(rng, n, n, 0.5) + n * I)
    Mc = randn(rng, ComplexF64, n, n) + n * I
    b = randn(rng, n)
    bc = randn(rng, ComplexF64, n)

    for (A, rhs) in (
            (UpperTriangular(M), b), (LowerTriangular(M), b),
            (UnitUpperTriangular(M), b), (UnitLowerTriangular(M), b),
            (UpperTriangular(Mc), bc), (UpperTriangular(Ms), b),
            (adjoint(UpperTriangular(M)), b), (transpose(LowerTriangular(M)), b),
        )
        sol = solve(LinearProblem(A, rhs))
        @test SciMLBase.successful_retcode(sol)
        # a direct triangular solve, not the Krylov fallback the unit variants used to take
        @test norm(Matrix(A) * sol.u - rhs) / norm(rhs) < 1.0e-13
    end
end

@testset "QR fallback survives a cache update that leaves A alone" begin
    reinit! = LinearSolve.SciMLBase.reinit!
    # rank deficient; the in-place LU "succeeds" and the residual check triggers the fallback
    S = [1.0 2 3 4; 1 2 3 4; 2 1 5 3; 7 1 1 2]
    S2 = [2.0 1 0 1; 2 1 0 1; 1 3 1 0; 0 1 4 1]
    N = S + 3I
    b = S * [1.0, 2, 3, 4]
    b2 = S * [4.0, 3, 2, 1]
    solves(cache, A, rhs) = solve!(cache).u ≈ pinv(A) * rhs
    function fallen_back()
        cache = init(LinearProblem(copy(S), copy(b), 1.0))
        @test solves(cache, S, b)
        @test cache.cacheval.fell_back_to_qr
        return cache
    end

    for (update!, rhs) in (
            (c -> (c.b = copy(b2)), b2),
            (c -> reinit!(c; b = copy(b2)), b2),
            (c -> reinit!(c; p = 2.0), b),
            (c -> reinit!(c; u = zeros(4)), b),
            (c -> reinit!(c), b),
        )
        cache = fallen_back()
        update!(cache)
        @test solves(cache, S, rhs)
        @test cache.cacheval.fell_back_to_qr
        @test solve!(cache; adjoint = true).u ≈ pinv(S') * rhs
    end

    set_A!(c, A) = (c.A = copy(A))
    reinit_A!(c, A) = reinit!(c; A = copy(A))
    set_b!(c, rhs) = (c.b = copy(rhs))
    reinit_b!(c, rhs) = reinit!(c; b = copy(rhs))
    function edit_A!(c, A)
        c.A .= A
        return c.isfresh = true # documented alternative to `cache.A = cache.A`
    end
    for (new_A!, new_b!) in ((set_A!, set_b!), (reinit_A!, reinit_b!), (edit_A!, set_b!))
        for (A, singular) in ((N, false), (S2, true))
            cache = fallen_back()
            new_A!(cache, A)
            @test solves(cache, A, b)
            @test cache.cacheval.fell_back_to_qr == singular
            new_b!(cache, b2)
            @test solves(cache, A, b2)
        end
    end

    # sparse LU leaves A alone, so only the refactorization was wasted here
    As = sparse([1.0 0 0; 0 1 0; 0 0 0])
    cache = init(LinearProblem(As, [1.0, 2, 0]))
    solve!(cache)
    @test cache.cacheval.fell_back_to_qr
    reinit!(cache; b = [3.0, 4, 0])
    @test cache.cacheval.fell_back_to_qr
    @test solve!(cache).u ≈ [3.0, 4, 0]
end

@testset "sparse QR fallback is reused from the slot it filled" begin
    # Dropping the stored zeros changes which sparse QR the structure heuristic picks.
    n = 1024
    A = spdiagm(0 => [1.0; zeros(n - 1)])
    x = [1.0; zeros(n - 1)]
    b = [1.0; 1.0; zeros(n - 2)]
    assumptions = OperatorAssumptions(
        true; nonstructural_zeros = LinearSolve.NonstructuralZeros.Present
    )
    for new_b! in (
            (c, rhs) -> (c.b = rhs), (c, rhs) -> LinearSolve.SciMLBase.reinit!(c; b = rhs),
        )
        cache = init(LinearProblem(A, copy(b)); assumptions)
        @test solve!(cache).u ≈ x
        @test cache.cacheval.fell_back_to_qr
        new_b!(cache, 2b)
        @test solve!(cache).u ≈ 2x
        @test solve!(cache; adjoint = true).u ≈ 2x
    end
end

@testset "reinit! with p rebuilds preconditioners from precs" begin
    reinit! = LinearSolve.SciMLBase.reinit!
    built = Float64[]
    precs = (A, p) -> (push!(built, p); (Diagonal(fill(p, size(A, 1))), I))
    A = [4.0 1; 1 3]
    cache = init(LinearProblem(A, [1.0, 2], 1.0), KrylovJL_GMRES(; precs))
    solve!(cache)
    reinit!(cache; b = [2.0, 1])
    solve!(cache)
    @test built == [1.0]
    reinit!(cache; p = 2.0)
    @test solve!(cache).u ≈ A \ [2.0, 1]
    @test built == [1.0, 2.0]
    reinit!(cache; p = 3.0, reuse_precs = true)
    solve!(cache)
    @test built == [1.0, 2.0]
end

@testset "__setfield! only writes fields that can hold the value" begin
    alg = LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization)
    cacheval = init(LinearProblem([4.0 1.0; 1.0 3.0], [6.0, 7.0]), alg).cacheval
    args = (cacheval, alg, cacheval.LUFactorization)
    code = only(code_lowered(LinearSolve.__setfield!, typeof.(args))).code
    written = Symbol[]
    for node in code
        Meta.isexpr(node, :call, 4) || continue
        f = node.args[1] isa Core.SSAValue ? code[node.args[1].id] : node.args[1]
        f isa GlobalRef && f.name === :setfield! && push!(written, node.args[3].value)
    end
    @test :LUFactorization in written
    @test all(written) do name
        hasfield(typeof(cacheval), name) &&
            typeof(cacheval.LUFactorization) <: fieldtype(typeof(cacheval), name)
    end
end

@testset "default sparse LU survives in-place pattern changes of a saddle-point matrix" begin
    # Large enough that the default picks the supernodal LU (n > 1000).
    k = 30
    T = spdiagm(-1 => -ones(k - 1), 0 => 2 * ones(k), 1 => -ones(k - 1))
    K = kron(sparse(I, k, k), T) + kron(T, sparse(I, k, k)) + 0.1 * I
    n = k * k
    p = n ÷ 4
    B = sparse(repeat(1:p, inner = 2), [mod1(4i + d, n) for i in 1:p for d in 0:1], 1.0, p, n)
    A = [K B'; B spzeros(p, p)]
    b = randn(size(A, 1))
    cache = init(LinearProblem(A, b))
    solve!(cache)
    @test cache.alg.alg === LinearSolve.DefaultAlgorithmChoice.SupernodalLUFactorization
    @test size(cache.cacheval.SupernodalLUFactorization) == size(A)
    nonzeros(A)[7] = 0.0
    dropzeros!(A)
    cache.A = A
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test norm(A * sol.u - b) < 1.0e-10 * norm(b)
end

@testset "init does not factorize structured dense wrappers" begin
    rng = Random.MersenneTwister(0)
    n = 6
    # `bunchkaufman` has no `BigFloat` method before Julia 1.11
    eltypes = (Float32, Float64, ComplexF64)
    VERSION >= v"1.11" && (eltypes = (eltypes..., BigFloat))
    for T in eltypes
        M = T.(randn(rng, real(T) === BigFloat ? Float64 : T, n, n))
        S = M'M + 10I
        b = S * ones(T, n)
        for A in (
                Symmetric(S), Hermitian(S), Hermitian(S, :L),
                UpperTriangular(S), LowerTriangular(S),
                UnitUpperTriangular(M ./ 10), UnitLowerTriangular(M ./ 10),
            )
            cacheval = init(LinearProblem(A, b)).cacheval
            @test isempty(cacheval.LUFactorization.factors)
            @test isempty(cacheval.GenericLUFactorization.fact.factors)
            @test isempty(cacheval.QRFactorization.factors)
            @test isempty(cacheval.QRFactorizationPivoted.factors)
            @test isempty(cacheval.RFLUFactorization[1].factors)
            T === BigFloat || @test isempty(cacheval.CholeskyFactorization.factors)
            A isa Hermitian && @test isempty(cacheval.BunchKaufmanFactorization.LD)

            sol = solve(LinearProblem(A, b))
            @test sol.retcode == ReturnCode.Success
            @test A * sol.u ≈ b

            # The pivoted slot takes the pivoted factorization that `solve!` stores.
            sol = solve(LinearProblem(A, b), QRFactorization(ColumnNorm(), false))
            @test sol.retcode == ReturnCode.Success
            @test A * sol.u ≈ b
        end
    end
end

@testset "structured wrappers with abstract scalar storage" begin
    A = Real[4.0f0 1.0f0; 1.0f0 3.0f0]
    b = Float32[7, -1]
    for (M, alg) in (
            (Symmetric(A), QRFactorization(ColumnNorm(), false)),
            (Hermitian(A), LUFactorization()),
        )
        @test LinearSolve._wrapper_standin(M) === M
        if VERSION >= v"1.14.0-"
            sol = solve(LinearProblem(M, b), alg)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ Float32[2, -1]
        end
    end
end

@testset "complex Hermitian default and BunchKaufman solves" begin
    rng = Random.MersenneTwister(1)
    n = 6
    for T in (ComplexF32, ComplexF64, Complex{Int}), uplo in (:U, :L)
        M = T <: Complex{Int} ? rand(rng, -3:3, n, n) + im * rand(rng, -3:3, n, n) :
            randn(rng, T, n, n)
        H = Matrix(Hermitian(M + M'))
        @test !iszero(imag(H))
        x = ones(float(T), n)
        b = H * x
        for alg in (nothing, BunchKaufmanFactorization())
            sol = solve(LinearProblem(Hermitian(copy(H), uplo), b), alg)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ x rtol = sqrt(eps(real(float(T))))
        end
    end
end

@testset "structured wrappers read only the active triangle" begin
    rng = Random.MersenneTwister(2)
    n = 6
    data = randn(rng, ComplexF64, n, n) + 10I
    x = randn(rng, ComplexF64, n)
    for A in (
            Symmetric(data, :L), Hermitian(data, :L),
            LowerTriangular(data), UnitLowerTriangular(data),
        )
        original = copy(data)
        sol = solve(LinearProblem(A, Matrix(A) * x))
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x
        @test data == original
    end
end

@testset "structured wrappers reuse the cache" begin
    rng = Random.MersenneTwister(3)
    n = 6
    data = randn(rng, ComplexF64, n, n) + 10I
    data2 = randn(rng, ComplexF64, n, n) + 12I
    x = randn(rng, ComplexF64, n)
    y = randn(rng, ComplexF64, n)
    for (wrap, wrap2) in (
            (A -> Symmetric(A, :U), A -> Symmetric(A, :L)),
            (A -> Hermitian(A, :L), A -> Hermitian(A, :U)),
            (UpperTriangular, UpperTriangular), (LowerTriangular, LowerTriangular),
        )
        backing, backing2 = copy(data), copy(data2)
        A, A2 = wrap(backing), wrap2(backing2)
        cache = init(LinearProblem(A, Matrix(A) * x))
        @test solve!(cache).u ≈ x
        cache.b = Matrix(A) * y
        @test solve!(cache).u ≈ y
        # the assigned matrix may be factorized in place
        cache.A = wrap2(copy(backing2))
        cache.b = Matrix(A2) * x
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x
        @test backing == data
        @test backing2 == data2
    end
end

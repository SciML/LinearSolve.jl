using LinearSolve
using ForwardDiff
using Test
using LinearAlgebra
using Random
using SciMLBase: SciMLBase
using SparseArrays
using BandedMatrices
using ComponentArrays
using Sparspak
using SpecializingFactorizations
using RecursiveFactorization

function h(p)
    return (
        A = [
            p[1] p[2] + 1 p[2]^3;
            3 * p[1] p[1] + 5 p[2] * p[1] - 4;
            p[2]^2 9 * p[1] p[2]
        ],
        b = [p[1] + 1, p[2] * 2, p[1]^2],
    )
end

# Opt-out dense methods: SpecializedLU/QR, GenericLU and RFLU solve the Dual
# problem directly (no primal/partials splitting). The partials can differ from
# `\` by an ulp, and isapprox over Dual vectors NaNs when the primal diff is
# exactly zero (sqrt has infinite slope at 0), so compare values and partials
# separately.
function dual_isapprox(x, y; rtol)
    isapprox(ForwardDiff.value.(x), ForwardDiff.value.(y); rtol) || return false
    return isapprox(
        reduce(hcat, collect.(ForwardDiff.partials.(x))),
        reduce(hcat, collect.(ForwardDiff.partials.(y))); rtol
    )
end

@testset "Update tolerances on a split ForwardDiff cache" begin
    function endpoint(p)
        prob = LinearProblem(reshape([p], 1, 1), [one(p)])
        cache = init(prob; abstol = oftype(p, 1.0e-8), reltol = oftype(p, 1.0e-6))
        @test cache.reltol === 1.0e-6
        LinearSolve.update_tolerances!(cache; reltol = oftype(p, 1.0e-9))
        @test cache.reltol === 1.0e-9
        @test cache.abstol === 1.0e-8
        LinearSolve.update_tolerances!(cache; abstol = oftype(p, 1.0e-10))
        @test cache.abstol === 1.0e-10
        @test cache.reltol === 1.0e-9
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        return only(sol.u)
    end
    @test endpoint(2.0) ≈ 0.5
    @test ForwardDiff.derivative(endpoint, 2.0) ≈ -0.25
end

@testset "ForwardDiff square-system initialization" begin
    A_dual = [
        ForwardDiff.Dual(2.0, 1.0) ForwardDiff.Dual(1.0, 0.0)
        ForwardDiff.Dual(1.0, 0.0) ForwardDiff.Dual(3.0, 1.0)
    ]
    b_dual = [ForwardDiff.Dual(1.0, 1.0), ForwardDiff.Dual(2.0, 0.0)]
    sol = solve(LinearProblem(A_dual, b_dual), LUFactorization())
    @test dual_isapprox(sol.u, A_dual \ b_dual; rtol = 1.0e-9)
end

A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
prob = LinearProblem(A, b)
backslash_x_p = A \ b
@test dual_isapprox(
    solve(prob, SpecializedLUFactorization()).u, backslash_x_p, rtol = 1.0e-9
)
@test dual_isapprox(
    solve(prob, SpecializedQRFactorization()).u, backslash_x_p, rtol = 1.0e-9
)
@test dual_isapprox(
    solve(prob, GenericLUFactorization()).u, backslash_x_p, rtol = 1.0e-9
)
@test dual_isapprox(
    solve(prob, RFLUFactorization()).u, backslash_x_p, rtol = 1.0e-9
)

# Rectangular least-squares with Duals through the direct dual path
p_ls = [ForwardDiff.Dual(2.0, 1.0, 0.0), ForwardDiff.Dual(3.0, 0.0, 1.0)]
A_ls = [p_ls[1] 1.0; 1.0 p_ls[2]; p_ls[1] p_ls[2]]
b_ls = [p_ls[1] + 1, p_ls[2] * 2, p_ls[1] * p_ls[2]]
qr_ls_x_p = solve(LinearProblem(A_ls, b_ls), SpecializedQRFactorization())
@test dual_isapprox(qr_ls_x_p.u, qr(A_ls) \ b_ls, rtol = 1.0e-9)

# Opt-out path with duals only in A (plain b) and only in b (plain A)

plain_b = ForwardDiff.value.(b)
prob = LinearProblem(A, plain_b)
@test ≈(solve(prob, GenericLUFactorization()), A \ plain_b, rtol = 1.0e-9)
@test ≈(solve(prob, RFLUFactorization()), A \ plain_b, rtol = 1.0e-9)

plain_A = ForwardDiff.value.(A)
prob = LinearProblem(plain_A, b)
@test ≈(solve(prob, GenericLUFactorization()), plain_A \ b, rtol = 1.0e-9)
@test ≈(solve(prob, RFLUFactorization()), plain_A \ b, rtol = 1.0e-9)

# Regression test for #1052: RFLUFactorization must stay on the split
# primal/partials path and NOT take the direct dual solve. Its fast Float64
# factorization is BLAS/SIMD-grade; routing the Dual problem through it falls
# back to generic scalar dual arithmetic (~40x slower). Guard the routing
# decision directly so RFLU is never re-added to the direct path.
@testset "RFLU stays off the direct dual path (#1052)" begin
    ext = Base.get_extension(LinearSolve, :LinearSolveForwardDiffExt)
    @test !ext._use_direct_dual_solve(RFLUFactorization())
    # Sanity: the genuinely-cheap-in-dual algorithms are still on the direct path.
    @test ext._use_direct_dual_solve(GenericLUFactorization())
    @test ext._use_direct_dual_solve(SpecializedLUFactorization())
    @test ext._use_direct_dual_solve(PureKLUFactorization())
end

# Overload Dense

A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])

prob = LinearProblem(A, b)
overload_x_p = solve(prob, LUFactorization())
backslash_x_p = A \ b
krylov_overload_x_p = solve(prob, KrylovJL_GMRES())
@test ≈(overload_x_p, backslash_x_p, rtol = 1.0e-9)
@test ≈(krylov_overload_x_p, backslash_x_p, rtol = 1.0e-9)

krylov_prob = LinearProblem(A, b, u0 = rand(3))
krylov_u0_sol = solve(krylov_prob, KrylovJL_GMRES())

@test ≈(krylov_u0_sol, backslash_x_p, rtol = 1.0e-9)

A, _ = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
backslash_x_p = A \ [6.0, 10.0, 25.0]
prob = LinearProblem(A, [6.0, 10.0, 25.0])

@test ≈(solve(prob).u, backslash_x_p, rtol = 1.0e-9)
@test ≈(solve(prob, KrylovJL_GMRES()).u, backslash_x_p, rtol = 1.0e-9)

_, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
A = [5.0 6.0 125.0; 15.0 10.0 21.0; 25.0 45.0 5.0]
backslash_x_p = A \ b
prob = LinearProblem(A, b)

@test ≈(solve(prob).u, backslash_x_p, rtol = 1.0e-9)
@test ≈(solve(prob, KrylovJL_GMRES()).u, backslash_x_p, rtol = 1.0e-9)

A, b = h([ForwardDiff.Dual(10.0, 1.0, 0.0), ForwardDiff.Dual(10.0, 0.0, 1.0)])

prob = LinearProblem(A, b)
cache = init(prob, LUFactorization())

new_A, new_b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
cache.A = new_A
cache.b = new_b

@test cache.A == new_A
@test cache.b == new_b

x_p = solve!(cache)
backslash_x_p = new_A \ new_b

@test ≈(x_p, backslash_x_p, rtol = 1.0e-9)

# Just update A
A, b = h([ForwardDiff.Dual(10.0, 1.0, 0.0), ForwardDiff.Dual(10.0, 0.0, 1.0)])

prob = LinearProblem(A, b)
cache = init(prob, LUFactorization())

new_A, _ = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
cache.A = new_A
@test cache.A == new_A

x_p = solve!(cache)
backslash_x_p = new_A \ b

@test ≈(x_p, backslash_x_p, rtol = 1.0e-9)

# Just update b
A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])

prob = LinearProblem(A, b)
cache = init(prob, LUFactorization())

_, new_b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
cache.b = new_b
@test cache.b == new_b

x_p = solve!(cache)
backslash_x_p = A \ new_b

@test ≈(x_p, backslash_x_p, rtol = 1.0e-9)

# Nested Duals
A,
    b = h(
    [
        ForwardDiff.Dual(ForwardDiff.Dual(5.0, 1.0, 0.0), 1.0, 0.0),
        ForwardDiff.Dual(ForwardDiff.Dual(5.0, 1.0, 0.0), 0.0, 1.0),
    ]
)

prob = LinearProblem(A, b)
overload_x_p = solve(prob)

original_x_p = A \ b

@test ≈(overload_x_p, original_x_p, rtol = 1.0e-9)

prob = LinearProblem(A, b)
cache = init(prob, LUFactorization())

new_A,
    new_b = h(
    [
        ForwardDiff.Dual(ForwardDiff.Dual(10.0, 1.0, 0.0), 1.0, 0.0),
        ForwardDiff.Dual(ForwardDiff.Dual(10.0, 1.0, 0.0), 0.0, 1.0),
    ]
)

cache.A = new_A
cache.b = new_b

@test cache.A == new_A
@test cache.b == new_b

function linprob_f(p)
    A, b = h(p)
    prob = LinearProblem(A, b)
    return solve(prob)
end

function slash_f(p)
    A, b = h(p)
    return A \ b
end

@test ≈(
    ForwardDiff.jacobian(slash_f, [5.0, 5.0]), ForwardDiff.jacobian(linprob_f, [5.0, 5.0])
)

@test ≈(
    ForwardDiff.jacobian(p -> ForwardDiff.jacobian(slash_f, [5.0, p[1]]), [5.0]),
    ForwardDiff.jacobian(p -> ForwardDiff.jacobian(linprob_f, [5.0, p[1]]), [5.0])
)

function g(p)
    return (
        A = [
            p[1] p[1] + 1 p[1]^3;
            3 * p[1] p[1] + 5 p[1] * p[1] - 4;
            p[1]^2 9 * p[1] p[1]
        ],
        b = [p[1] + 1, p[1] * 2, p[1]^2],
    )
end

function slash_f_hes(p)
    A, b = g(p)
    x = A \ b
    return sum(x)
end

function linprob_f_hes(p)
    A, b = g(p)
    prob = LinearProblem(A, b)
    x = solve(prob)
    return sum(x)
end

@test ≈(
    ForwardDiff.hessian(slash_f_hes, [5.0]),
    ForwardDiff.hessian(linprob_f_hes, [5.0])
)

@testset "nested Dual caches stay correct across repeated solves" begin
    # `≈` on Duals compares only the primal values, so check every component
    flat(x::ForwardDiff.Dual) = [flat(ForwardDiff.value(x)); reduce(vcat, flat.(collect(ForwardDiff.partials(x))))]
    flat(x::Real) = [x]
    same(x, y) = reduce(vcat, flat.(x)) ≈ reduce(vcat, flat.(y))

    An(p) = [4.0 + p[1]^2 1.0; 1.0 3.0 + p[1]]
    bn(p) = [1.0, 2.0] .* p[1]
    q = ForwardDiff.Dual(ForwardDiff.Dual(0.3, 1.0), 1.0)
    A, b = An([q]), bn([q])
    A2 = An([q * 1.01])

    for alg in (LUFactorization(), QRFactorization())
        cache = init(LinearProblem(copy(A), copy(b)), alg)
        for _ in 1:3
            @test same(solve!(cache).u, A \ b)
        end
        reinit!(cache; A = copy(A2))
        @test same(solve!(cache).u, A2 \ b)
    end

    # the least-squares branch fills the inner cache's `b` the same way
    Al, bl = [A; [q 1.0]], [b; q]
    for alg in (QRFactorization(), nothing)
        cache = init(LinearProblem(copy(Al), copy(bl)), alg)
        for _ in 1:3
            @test same(solve!(cache).u, (Al' * Al) \ (Al' * bl))
        end
    end
end

# Test aliasing
A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])

prob = LinearProblem(A, b)
cache = init(prob, LUFactorization())

new_A, new_b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
cache.A = new_A
cache.b = new_b

linu = [
    ForwardDiff.Dual(0.0, 0.0, 0.0), ForwardDiff.Dual(0.0, 0.0, 0.0),
    ForwardDiff.Dual(0.0, 0.0, 0.0),
]
cache.u = linu
x_p = solve!(cache)
backslash_x_p = new_A \ new_b

@test linu == cache.u

@testset "reinit! with alias_A = $alias_A" for alias_A in (true, false)
    A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
    A_orig, b2 = copy(A), 2 .* b
    cache = init(
        LinearProblem(A, b), GenericLUFactorization();
        alias = SciMLBase.LinearAliasSpecifier(; alias_A)
    )
    @test dual_isapprox(solve!(cache).u, A_orig \ b; rtol = 1.0e-9)
    SciMLBase.reinit!(cache; b = b2)
    @test dual_isapprox(solve!(cache).u, A_orig \ b2; rtol = 1.0e-9)
end

# Test Pure Julia Sparse Linear Algebra

A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])

prob = LinearProblem(sparse(A), sparse(b))
overload_x_p = solve(prob, PureKLUFactorization())
backslash_x_p = A \ b

@test ≈(overload_x_p, backslash_x_p, rtol = 1.0e-9)

# Duals only in A, and only in b

plain_b = ForwardDiff.value.(b)
prob = LinearProblem(sparse(A), plain_b)
@test ≈(solve(prob, PureKLUFactorization()), A \ plain_b, rtol = 1.0e-9)

plain_A = ForwardDiff.value.(A)
prob = LinearProblem(sparse(plain_A), b)
@test ≈(solve(prob, PureKLUFactorization()), plain_A \ b, rtol = 1.0e-9)

# Mixed-type ldiv!: a primal (Float64) KLU factorization backsolving a Dual RHS
# without promoting A. The factor stays Float64; duals ride through the
# back-substitution (value + each partial column solved in one multi-RHS solve).
@testset "PureKLU primal factor \\ Dual RHS (mixed ldiv!)" begin
    Asp = sparse(2.0I, 5, 5) + sparse(plain_A[1, 1] * 0.0I, 5, 5)
    for i in 1:4
        Asp[i, i + 1] = 0.3
        Asp[i + 1, i] = 0.2
    end
    for nchunk in (1, 2, 3)
        bd = [
            ForwardDiff.Dual{Nothing, Float64, nchunk}(
                Float64(i), ForwardDiff.Partials(ntuple(k -> sin(i + k), nchunk))
            ) for i in 1:5
        ]
        cache = LinearSolve.__init(LinearProblem(Asp, bd), PureKLUFactorization())
        @test eltype(cache.A) == Float64                 # A not promoted
        u = solve!(cache).u
        uref = Matrix{eltype(bd)}(Asp) \ bd
        @test isapprox(ForwardDiff.value.(u), ForwardDiff.value.(uref); rtol = 1.0e-10)
        @test all(
            isapprox(
                ForwardDiff.partials(u[i], j), ForwardDiff.partials(uref[i], j);
                rtol = 1.0e-8, atol = 1.0e-12
            ) for i in 1:5, j in 1:nchunk
        )
    end

    # Duals-only-in-b is routed to a plain LinearCache (native solve), not the split
    # DualLinearCache, and that routing is type-stable.
    Adual, bdual = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
    plain_Asp = sparse(ForwardDiff.value.(Adual))
    bprob = LinearProblem(plain_Asp, bdual)
    @test init(bprob, PureKLUFactorization()) isa LinearSolve.LinearCache
    @test (@inferred init(bprob, PureKLUFactorization())) isa LinearSolve.LinearCache
    @test ≈(solve(bprob, PureKLUFactorization()), Adual \ bdual, rtol = 1.0e-9)
end

A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])

prob = LinearProblem(sparse(A), sparse(b))
overload_x_p = solve(prob, SparseColumnPivotedQRFactorization())
backslash_x_p = A \ b

@test ≈(overload_x_p, backslash_x_p, rtol = 1.0e-9)

# Test Float Only solvers

A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])

prob = LinearProblem(sparse(A), sparse(b))
overload_x_p = solve(prob, KLUFactorization())
backslash_x_p = A \ b

@test ≈(overload_x_p, backslash_x_p, rtol = 1.0e-9)

A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])

prob = LinearProblem(sparse(A), sparse(b))
cache = init(prob, UMFPACKFactorization())
overload_x_p = solve!(cache)
backslash_x_p = A \ b

@test ≈(overload_x_p, backslash_x_p, rtol = 1.0e-9)

A[1, 1] += 2
reinit!(cache; A = sparse(A))
overload_x_p = solve!(cache, UMFPACKFactorization())
backslash_x_p = A \ b
@test ≈(overload_x_p, backslash_x_p, rtol = 1.0e-9)

# Test type inference for init with ForwardDiff Dual numbers
# This ensures init returns a concrete type (not a Union) for type stability
A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])

prob = LinearProblem(A, b)

# Helper to check if type is DualLinearCache (extension type not directly accessible)
is_dual_cache(x) = nameof(typeof(x)) == :DualLinearCache

# GenericLUFactorization now returns DualLinearCache for type stability
# (the optimization for GenericLU happens at solve-time instead of init-time)
@test is_dual_cache(init(prob, GenericLUFactorization()))

# Test inference with explicit algorithm
@test is_dual_cache(@inferred init(prob, LUFactorization()))
@test is_dual_cache(@inferred init(prob, GenericLUFactorization()))

# Test inference with default algorithm (nothing) - this was the main bug
# Previously returned Union{LinearCache, DualLinearCache} due to runtime conditional
@test is_dual_cache(@inferred init(prob, nothing))

# Test that SparspakFactorization still opts out (sparse solvers can't handle Duals the same way)
A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])

prob = LinearProblem(sparse(A), b)
@test init(prob, SparspakFactorization()) isa LinearSolve.LinearCache

# Test that solve still works correctly with GenericLUFactorization
A, b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
prob = LinearProblem(A, b)
sol_generic = solve(prob, GenericLUFactorization())
backslash_result = A \ b
@test ≈(sol_generic.u, backslash_result, rtol = 1.0e-9)

# Test ComponentArray with ForwardDiff (Issue SciML/DifferentialEquations.jl#1110)
# This tests that ArrayInterface.restructure preserves ComponentArray structure

# Direct test: ComponentVector with Dual elements should preserve structure
ca_dual = ComponentArray(
    a = ForwardDiff.Dual(1.0, 1.0, 0.0),
    b = ForwardDiff.Dual(2.0, 0.0, 1.0)
)
A_dual = [ca_dual.a 1.0; 1.0 ca_dual.b]
b_dual = ComponentArray(x = ca_dual.a + 1, y = ca_dual.b * 2)

prob_dual = LinearProblem(A_dual, b_dual)
sol_dual = solve(prob_dual)

# The solution should preserve ComponentArray type
@test sol_dual.u isa ComponentVector
@test hasproperty(sol_dual.u, :x)
@test hasproperty(sol_dual.u, :y)

# Test gradient computation with ComponentArray inside ForwardDiff
function component_linsolve(p)
    # Create a matrix that depends on p
    A = [p[1] p[2]; p[2] p[1] + 5]
    # Create a ComponentArray RHS that depends on p
    b_vec = ComponentArray(x = p[1] + 1, y = p[2] * 2)
    prob = LinearProblem(A, b_vec)
    sol = solve(prob)
    # Return sum of solution
    return sum(sol.u)
end

p_test = [2.0, 3.0]
# This will internally create Dual numbers and ComponentArrays with Dual elements
grad = ForwardDiff.gradient(component_linsolve, p_test)
@test grad isa Vector
@test length(grad) == 2
@test !any(isnan, grad)
@test !any(isinf, grad)

# Test overdetermined (non-square) system: 2×1 matrix with dual numbers
# This tests that cache sizes are correctly allocated when solution size != RHS size
A_overdet = reshape([ForwardDiff.Dual(2.0, 1.0), ForwardDiff.Dual(3.0, 1.0)], 2, 1)  # 2×1 matrix
b_overdet = [ForwardDiff.Dual(5.0, 1.0), ForwardDiff.Dual(8.0, 9.0)]

prob_overdet = LinearProblem(A_overdet, b_overdet)
sol_overdet = solve(prob_overdet)
backslash_overdet = A_overdet \ b_overdet

# Test that solution has correct dimensions (length 1, not length 2)
@test length(sol_overdet.u) == 1

# Primal values should match
@test ForwardDiff.value.(sol_overdet.u) ≈ ForwardDiff.value.(backslash_overdet)

# Dual values should match
@test ForwardDiff.partials.(sol_overdet.u) ≈ ForwardDiff.partials.(backslash_overdet)

# Test with cache - should give identical results
cache_overdet = init(prob_overdet)
sol_cache_overdet = solve!(cache_overdet)
@test sol_cache_overdet.u ≈ sol_overdet.u

# Dual values should match
@test ForwardDiff.partials.(sol_overdet.u) ≈ ForwardDiff.partials.(backslash_overdet)

# Test larger overdetermined system with dual numbers
m, n = 10, 3
A_large = rand(m, n)
p = [2.0, 3.0]
A_large_dual = [
    ForwardDiff.Dual(A_large[i, j], i == 1 ? 1.0 : 0.0, j == 1 ? 1.0 : 0.0)
        for i in 1:m, j in 1:n
]
b_large_dual = [
    ForwardDiff.Dual(rand(), i == 1 ? 1.0 : 0.0, i == 2 ? 1.0 : 0.0)
        for i in 1:m
]

prob_large = LinearProblem(A_large_dual, b_large_dual)
sol_large = solve(prob_large)
backslash_large = A_large_dual \ b_large_dual

# Test primal values match
@test ForwardDiff.value.(sol_large.u) ≈ ForwardDiff.value.(backslash_large)

@test A_large_dual' * A_large_dual * sol_large.u ≈ A_large_dual' * b_large_dual
@test A_large_dual' * A_large_dual * backslash_large ≈ A_large_dual' * b_large_dual

# Test partials match
@test ForwardDiff.partials.(sol_large.u) ≈ ForwardDiff.partials.(backslash_large)

# https://github.com/SciML/LinearSolve.jl/issues/1361
@testset "non-square systems with dual numbers" begin
    A = rand(4, 9)
    b = rand(4)
    ref = ForwardDiff.gradient(X -> sum(X \ b), A)
    for alg in (nothing, SVDFactorization(), KrylovJL_LSMR())
        g(X) = sum(solve(LinearProblem(X, b), alg).u)
        @test ForwardDiff.gradient(g, A) ≈ ref rtol = 1.0e-6
    end

    # a tall `A` without full column rank, whose null space moves with `t`
    C = rand(9, 3)
    At(t) = hcat(C, (0.5 + t) * C[:, 1] - 0.3 * C[:, 2])
    bt = rand(9)
    h = 1.0e-6
    ref = (pinv(At(h)) * bt - pinv(At(-h)) * bt) / 2h
    for alg in (nothing, SVDFactorization(), KrylovJL_LSMR())
        @test ForwardDiff.derivative(t -> solve(LinearProblem(At(t), bt), alg).u, 0.0) ≈ ref rtol = 1.0e-6
    end

    # an `A` with no columns has full column rank
    for alg in (nothing, SVDFactorization(), KrylovJL_LSMR())
        @test ForwardDiff.derivative(t -> solve(LinearProblem(fill(t, 3, 0), zeros(3)), alg).u, 0.5) == Float64[]
    end

    # rank one, with the minimum-norm solution [1, t] / (1 + t^2)
    Ab(t) = BandedMatrix([1, 2, 3] * [1, t]', (2, 1))
    @test ForwardDiff.derivative(t -> solve(LinearProblem(Ab(t), [1.0, 2, 3]), KrylovJL_LSMR()).u, 0.5) ≈ [-0.64, 0.48]
    Bb(t) = BandedMatrix([1 t; 2 1; 3 0; 0 1], (3, 1))
    bb = [1.0, 2, 3, 4]
    @test ForwardDiff.derivative(t -> solve(LinearProblem(Bb(t), bb)).u, 0.3) ≈
        ForwardDiff.derivative(t -> Matrix(Bb(t)) \ bb, 0.3)

    # ill-conditioned, with the least-squares solution [-t / δ, 1]
    for (T, k) in ((Float32, 13), (Float64, 27))
        δ = T(2)^(-k)
        Aδ(t) = BandedMatrix([δ t; zero(t) one(t); zero(t) zero(t)], (0, 1))
        @test ForwardDiff.derivative(t -> solve(LinearProblem(Aδ(t), T[0, 1, 0])).u, one(T)) ≈ [-1 / δ, 0]
    end

    # rank two and ill-conditioned, with a null space that moves with `t` and the
    # minimum-norm solution [-2^20 t, 1 / (1 + t^2), t / (1 + t^2)]
    Ar(t) = [2.0^-20 t t^2; 0 1 t; 0 0 0; 0 0 0]
    for alg in (nothing, SVDFactorization())
        @test ForwardDiff.derivative(t -> solve(LinearProblem(Ar(t), [0.0, 1, 0, 0]), alg).u, 0.5) ≈ [-2.0^20, -0.64, 0.48]
    end
end

# Test that DualLinearCache preserves p through init and reinit!
# This is needed by OrdinaryDiffEq which passes ODE state as p to LinearProblem
# for preconditioner access.
@testset "DualLinearCache preserves p parameter" begin
    function solve_with_p(params)
        A = [params[1] 1.0; 0.0 params[2]]
        b = [params[1] + 1.0, params[2] * 2.0]
        p = (nothing, params, 0.0)
        prob = LinearProblem(A, b, p)
        cache = init(prob, nothing)
        sol = solve!(cache)
        # p on DualLinearCache returns de-dualed values from inner cache
        @test cache.p == (nothing, ForwardDiff.value.(params), 0.0)
        return sum(sol.u)
    end

    # Test that ForwardDiff can differentiate through solve with p
    grad = ForwardDiff.gradient(solve_with_p, [2.0, 3.0])
    @test length(grad) == 2

    # Test reinit! with new p value on DualLinearCache
    A_dual, b_dual = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
    p_init = (nothing, [1.0, 2.0], 0.0)
    prob_p = LinearProblem(A_dual, b_dual, p_init)
    cache_p = init(prob_p, nothing)
    sol1 = solve!(cache_p)

    # reinit! with a new p should not error
    new_p = (nothing, [3.0, 4.0], 1.0)
    @test_nowarn LinearSolve.reinit!(cache_p; A = A_dual, p = new_p)
    @test cache_p.p == new_p

    # setproperty! for p should also work
    another_p = (nothing, [5.0, 6.0], 2.0)
    @test_nowarn (cache_p.p = another_p)
    @test cache_p.p == another_p
end

# Regression test for SciML/LinearSolve.jl#972
# When DualLinearCache is built from a Dual A and a Float64 b (so partials_b
# is `nothing`), reusing the cache by mutating b to another Float64 vector
# previously hit `MethodError: no method matching map!(::partial_vals,
# ::Nothing, ::Vector{Float64})` from `setb!`. The same applied symmetrically
# to setA!/setu! when their partials slots were unallocated.
@testset "DualLinearCache reuse with nothing partials (#972)" begin
    function f972(p)
        A = sparse(Diagonal(p))           # A is Dual under ForwardDiff
        b1 = [1.0, 2.0]                   # Float64, no partials
        prob = LinearProblem(A, b1)
        cache = init(prob)
        u1 = copy(solve!(cache).u)        # first solve seeded the cache
        cache.b = [3.0, 4.0]              # mutating b to another Float64 vector used to MethodError
        u2 = copy(solve!(cache).u)
        return u1 .+ u2
    end

    # Primal call must still work and produce a sensible result.
    @test f972([1.0, 2.0]) ≈ [4.0, 3.0]

    # The original failure mode: pushing Duals through the same cache path.
    J = ForwardDiff.jacobian(f972, [1.0, 2.0])
    @test size(J) == (2, 2)
    @test all(isfinite, J)

    # Sanity-check the partials by comparing against a non-cached implementation.
    function f972_nocache(p)
        A = sparse(Diagonal(p))
        u1 = A \ [1.0, 2.0]
        u2 = A \ [3.0, 4.0]
        return u1 .+ u2
    end
    @test J ≈ ForwardDiff.jacobian(f972_nocache, [1.0, 2.0])

    # Symmetric coverage: Float64 A + Dual b cache reuse via setA!.
    function f972_setA(p)
        A1 = Matrix{Float64}(I, 2, 2)
        b = p                              # b is Dual
        prob = LinearProblem(A1, b)
        cache = init(prob)
        u1 = copy(solve!(cache).u)
        cache.A = [2.0 0.0; 0.0 2.0]       # mutate A to another Float64 matrix
        u2 = copy(solve!(cache).u)
        return u1 .+ u2
    end
    @test ForwardDiff.jacobian(f972_setA, [1.0, 2.0]) ≈
        [1.5 0.0; 0.0 1.5]
end

# Regression test for SciML/LinearSolve.jl#974
# When a DualLinearCache is constructed with a Dual A and Float64 b, the
# `dual_u` field is statically typed Vector{<:Dual}. NonlinearSolveBase's
# `set_lincache_u!` (which does `cache.u = primal_u_vector`) then routes
# through `setproperty!(dc, :u, ::Vector{Float64})` → `setu!` →
# `setfield!(dc, :dual_u, ::Vector{Float64})`, which TypeError'd on the
# typed field. Hit in practice by NonlinearSolve.NewtonRaphson under
# ForwardDiff.hessian (outer Dual tag specializes dual_u against an
# outer-Dual type while the inner solve's iterate is Float64). The fix
# promotes the primal-only `u` to the cache's Dual type with zero partials
# so the field invariant is preserved.
@testset "DualLinearCache setu! with non-Dual u (#974)" begin
    p = [ForwardDiff.Dual(1.0, 1.0, 0.0), ForwardDiff.Dual(2.0, 0.0, 1.0)]
    A = sparse(Diagonal(p))                # sparse Dual A
    b = [1.0, 2.0]                         # Float64 b (no partials)
    prob = LinearProblem(A, b)
    cache = init(prob)
    solve!(cache)
    DT = eltype(getfield(cache, :dual_u))
    @test DT <: ForwardDiff.Dual

    # On master this errors with `TypeError: in setfield!, expected
    # Vector{ForwardDiff.Dual{...}}, got a value of type Vector{Float64}`.
    new_u = [0.5, 1.5]
    @test_nowarn (cache.u = new_u)
    @test cache.linear_cache.u == new_u

    # The dual_u field invariant must be preserved: still Vector{DT}, with
    # primal values matching `new_u` and zero partials. Derivatives must not
    # be dropped — the next solve! will rewrite the partials from `A`.
    promoted = getfield(cache, :dual_u)
    @test eltype(promoted) === DT
    @test ForwardDiff.value.(promoted) == new_u
    @test all(iszero, ForwardDiff.partials.(promoted))

    # A subsequent solve must still produce the correct dual solution —
    # values AND partials. `≈` on Dual only compares values, so check the
    # extracted partials matrix against `Diagonal(p) \ b` separately.
    sol = solve!(cache)
    ref = Diagonal(p) \ b
    @test eltype(sol.u) === DT
    @test ForwardDiff.value.(sol.u) ≈ ForwardDiff.value.(ref) rtol = 1.0e-9
    extract_partials(v) = [collect(ForwardDiff.partials(x)) for x in v]
    @test all(((a, b),) -> a ≈ b, zip(extract_partials(sol.u), extract_partials(ref)))
end

struct NestedInnerTestTag end
struct NestedOuterTestTag end

@testset "Nested Duals through DualLinearCache (#1355)" begin
    nA(p) = [4.0 + p[1]^2 1.0; 1.0 3.0 + p[1]]
    nb(p) = [1.0, 2.0] .* p[1]
    TI = typeof(ForwardDiff.Tag(NestedInnerTestTag(), Float64))
    DI = ForwardDiff.Dual{TI, Float64, 1}
    TO = typeof(ForwardDiff.Tag(NestedOuterTestTag(), DI))
    p = ForwardDiff.Dual{TO}(ForwardDiff.Dual{TI}(0.3, 1.0), one(DI))

    @testset "property access on the inner cache infers" begin
        cache = init(LinearProblem(nA([p]), nb([p])), LUFactorization())
        inner = cache.linear_cache
        @inferred (c -> c.A)(inner)
        @inferred (c -> c.b)(inner)
        @inferred (c -> c.u)(inner)
        @inferred (c -> c.isfresh)(inner)
        @inferred (c -> c.linear_cache.u)(cache)
    end

    ref = ForwardDiff.hessian(q -> sum(nA(q) \ nb(q)), [0.3])
    @testset "hessian with $(nameof(typeof(alg)))" for alg in (
            GenericLUFactorization(), LUFactorization(), nothing,
        )
        @test ForwardDiff.hessian(q -> sum(solve(LinearProblem(nA(q), nb(q)), alg).u), [0.3]) ≈ ref
    end

    @testset "direct dual path resets isfresh through the forwarding" begin
        cache = init(LinearProblem(nA([p]), nb([p])), GenericLUFactorization())
        @test solve!(cache).u ≈ nA([p]) \ nb([p])
        @test !cache.linear_cache.isfresh
        p2 = ForwardDiff.Dual{TO}(ForwardDiff.Dual{TI}(0.7, 1.0), one(DI))
        reinit!(cache; A = nA([p2]))
        @test cache.linear_cache.isfresh
        @test solve!(cache).u ≈ nA([p2]) \ nb([p])
        @test !cache.linear_cache.isfresh
    end
end

# The DualLinearCache tracks partials-list validity for A and b independently,
# so mutating only one side does not force the other's partials to be recomputed
# (relevant e.g. in an ODE where A is fixed while b changes, and vice versa).
#
# A flag means "this list is in sync with the partials it was built from". The
# property that has to hold everywhere is the one-way implication: a flag is
# never true while its list is stale, because every consumer of a list trusts
# the flag. The converse does not hold. The fused dense-∂A rhs path reads
# neither list, so it leaves both flags alone and they stay false after a
# mutation -- that is the honest state rather than a missed refresh, since
# nothing on that path consumes the lists. The paths that do consume them
# (sparse ∂A, and the non-square normal-equations branch) still refresh on
# solve!.
function partials_lists_in_sync(cache)
    function in_sync(∂, list)
        (isnothing(∂) || isnothing(list)) && return true
        return all(
            k -> all(i -> list[k][i] == ∂[i][k], eachindex(∂)), eachindex(list)
        )
    end
    return (
        in_sync(getfield(cache, :partials_A), getfield(cache, :partials_A_list)),
        in_sync(getfield(cache, :partials_b), getfield(cache, :partials_b_list)),
    )
end

# A valid flag pointing at a stale list would make a consumer silently use wrong
# derivative data, which is the failure this whole mechanism exists to prevent.
function test_flags_never_overstate(cache)
    A_in_sync, b_in_sync = partials_lists_in_sync(cache)
    @test !getfield(cache, :A_partials_valid) || A_in_sync
    return @test !getfield(cache, :b_partials_valid) || b_in_sync
end

@testset "DualLinearCache separate A/b partials validity" begin
    A, b = h([ForwardDiff.Dual(10.0, 1.0, 0.0), ForwardDiff.Dual(10.0, 0.0, 1.0)])
    _, new_b = h([ForwardDiff.Dual(5.0, 1.0, 0.0), ForwardDiff.Dual(5.0, 0.0, 1.0)])
    new_A, _ = h([ForwardDiff.Dual(2.0, 1.0, 0.0), ForwardDiff.Dual(2.0, 0.0, 1.0)])

    @testset "invalidation is tracked per side" begin
        cache = init(LinearProblem(A, b), LUFactorization())

        # Both lists start valid (populated eagerly at init).
        @test getfield(cache, :A_partials_valid)
        @test getfield(cache, :b_partials_valid)
        test_flags_never_overstate(cache)

        # Mutating only b invalidates b's list and leaves A's untouched.
        cache.b = new_b
        @test getfield(cache, :A_partials_valid)
        @test !getfield(cache, :b_partials_valid)
        test_flags_never_overstate(cache)

        # Symmetrically for A.
        cache.A = new_A
        @test !getfield(cache, :A_partials_valid)
        test_flags_never_overstate(cache)
    end

    @testset "dense ∂A: the fused rhs path consumes neither list" begin
        cache = init(LinearProblem(A, b), LUFactorization())

        cache.b = new_b
        x_p = solve!(cache)
        @test ≈(x_p, A \ new_b, rtol = 1.0e-9)
        @test !getfield(cache, :b_partials_valid)
        test_flags_never_overstate(cache)

        cache.A = new_A
        x_p = solve!(cache)
        @test ≈(x_p, new_A \ new_b, rtol = 1.0e-9)
        @test !getfield(cache, :A_partials_valid)
        test_flags_never_overstate(cache)
    end

    @testset "sparse ∂A: solve! revalidates the lists it consumes" begin
        cache = init(LinearProblem(sparse(A), b), KLUFactorization())

        cache.b = new_b
        @test !getfield(cache, :b_partials_valid)
        x_p = solve!(cache)
        @test getfield(cache, :b_partials_valid)
        test_flags_never_overstate(cache)
        @test ≈(x_p, Matrix(A) \ new_b, rtol = 1.0e-9)
    end

    @testset "non-square: solve! revalidates the lists it consumes" begin
        # Full rank: `i + 0.3j` would span only {(1:5), ones} and leave A'A
        # singular, making the normal-equations reference meaningless.
        A_ns = [
            ForwardDiff.Dual(sin(1.7i + 2.3j) + (i == j), 0.1i, 0.2j)
                for i in 1:5, j in 1:3
        ]
        b_ns = [ForwardDiff.Dual(1.0 * i, 0.3i, 0.1i) for i in 1:5]
        cache = init(LinearProblem(A_ns, b_ns), QRFactorization())

        cache.b = b_ns
        @test !getfield(cache, :b_partials_valid)
        x_p = solve!(cache)
        @test getfield(cache, :b_partials_valid)
        test_flags_never_overstate(cache)
        @test ≈(x_p, (A_ns' * A_ns) \ (A_ns' * b_ns), rtol = 1.0e-7)
    end
end

# https://github.com/SciML/LinearSolve.jl/issues/1368
@testset "Symmetric and Hermitian matrices of duals" begin
    P = rand(6, 6) + 6I  # not symmetric, so the two triangles give different matrices
    E = rand(6, 6)
    b = rand(6)
    for S in (identity, sparse), W in (Symmetric, Hermitian), (u1, u2) in ((:U, :L), (:L, :U)),
            alg in (nothing, LUFactorization())
        function f(t)
            cache = init(LinearProblem(W(S(P + t * E), u1), b), alg)
            cache.A = W(S(P + 2t * E), u2)
            return sum(solve!(cache).u)
        end
        @test ForwardDiff.derivative(f, 0.0) ≈ ForwardDiff.derivative(t -> sum(W(P + 2t * E, u2) \ b), 0.0)
    end

    @static if Base.USE_GPL_LIBS && VERSION >= v"1.14.0-DEV.0"
        for W in (Symmetric, Hermitian), (u1, u2) in ((:U, :L), (:L, :U))
            A = W(sparse(ForwardDiff.Dual.(P, E)), u1)
            cache = init(LinearProblem(A, b), LUFactorization())
            primal = getfield(cache, :linear_cache)
            @test parent(primal.A) isa SparseMatrixCSC
            initial_type = typeof(primal.cacheval)
            @test initial_type === typeof(LinearSolve.PREALLOCATED_UMFPACK)
            solve!(cache)
            @test typeof(primal.cacheval) === initial_type
            cache.A = W(sparse(ForwardDiff.Dual.(P + 2E, 2E)), u2)
            result = solve!(cache).u
            @test typeof(primal.cacheval) === initial_type
            @test ForwardDiff.value.(result) ≈ W(P + 2E, u2) \ b
        end
    end

    # the other triangle is never assigned
    for W in (Symmetric, Hermitian), uplo in (:U, :L)
        function g(t)
            A = Matrix{typeof(t)}(undef, 2, 2)
            A[1, 1], A[2, 2] = 4 + t, 8 + 2t
            uplo === :U ? (A[1, 2] = one(t)) : (A[2, 1] = one(t))
            return sum(solve(LinearProblem(W(A, uplo), BigFloat[1, 2]), LUFactorization()).u)
        end
        @test ForwardDiff.derivative(g, big"0.0") ≈ -84 / big(961)
    end

    # the parent only takes writes in its own triangle
    for W in (Symmetric, Hermitian), (T, uplo) in ((UpperTriangular, :U), (LowerTriangular, :L))
        A(t) = W(T([4 + t one(t); one(t) 8 + 2t]), uplo)
        function h(t)
            cache = init(LinearProblem(A(t), [1.0, 2.0]), CholeskyFactorization())
            cache.A = A(2t)
            return sum(solve!(cache).u)
        end
        @test ForwardDiff.derivative(t -> sum(solve(LinearProblem(A(t), [1.0, 2.0]), CholeskyFactorization()).u), 0.0) ≈ -84 / 961
        @test ForwardDiff.derivative(h, 0.0) ≈ -168 / 961
    end
end

@testset "Sparse matrices" begin
    # Case 1: same number of nonzeros, same sparsity pattern, updated values
    A1 = sparse([1, 2], [1, 2], [ForwardDiff.Dual(1.0, 10.0, 11.0), ForwardDiff.Dual(2.0, 20.0, 21.0)], 2, 2)
    b = [1.0, 1.0]
    prob = LinearProblem(A1, b)
    cache = init(prob, KLUFactorization())
    solve!(cache)
    cache.A = A1
    @test ≈(solve!(cache), Matrix(A1) \ b, rtol = 1.0e-9)

    # Case 2: same number of nonzeros, but different positions
    A2 = sparse([2, 1], [1, 2], [ForwardDiff.Dual(3.0, 30.0, 31.0), ForwardDiff.Dual(4.0, 40.0, 41.0)], 2, 2)
    cache.A = A2
    @test ≈(solve!(cache), Matrix(A2) \ b, rtol = 1.0e-9)

    # Case 3: number of nonzeros increases
    A3 = sparse([1, 2, 1], [1, 2, 2], [ForwardDiff.Dual(3.0, 30.0, 31.0), ForwardDiff.Dual(4.0, 40.0, 41.0), ForwardDiff.Dual(5.0, 50.0, 51.0)], 2, 2)
    cache.A = A3
    @test ≈(solve!(cache), Matrix(A3) \ b, rtol = 1.0e-9)

    # Case 4: dual b (both A and b carry partials)
    b_dual = [ForwardDiff.Dual(3.0, 1.0, 0.0), ForwardDiff.Dual(4.0, 0.0, 1.0)]
    prob = LinearProblem(A1, b_dual)
    cache = init(prob, KLUFactorization())
    @test ≈(solve!(cache), Matrix(A1) \ b_dual, rtol = 1.0e-9)
    b_dual2 = [ForwardDiff.Dual(5.0, 2.0, 0.0), ForwardDiff.Dual(6.0, 0.0, 2.0)]
    cache.b = b_dual2
    @test ≈(solve!(cache), Matrix(A1) \ b_dual2, rtol = 1.0e-9)

    # Case 5: in-place mutation of A's nonzeros via setindex! (ODE solver pattern)
    A = sparse([1, 2], [1, 2], [ForwardDiff.Dual(1.0, 10.0, 11.0), ForwardDiff.Dual(2.0, 20.0, 21.0)], 2, 2)
    prob = LinearProblem(A, b)
    cache = init(prob, KLUFactorization())
    solve!(cache)
    A[1, 1] = ForwardDiff.Dual(5.0, 50.0, 51.0)
    A[2, 2] = ForwardDiff.Dual(6.0, 60.0, 61.0)
    cache.A = A
    @test ≈(solve!(cache), Matrix(A) \ b, rtol = 1.0e-9)
end

@testset "PureKLU direct dual path reuses inner LinearCache" begin
    # The direct dual path (PureKLUFactorization can handle Dual arithmetic
    # natively) pre-creates an inner LinearCache in DualLinearCache.dual_linear_cache
    # at init time and reuses it on every solve!, only re-factorising when
    # linear_cache.isfresh is set. Verify that the inner cache object identity
    # is preserved across successive solves with different A and b.
    A1 = sparse([1, 2], [1, 2], [ForwardDiff.Dual(1.0, 10.0, 0.0), ForwardDiff.Dual(2.0, 0.0, 20.0)], 2, 2)
    b1 = [ForwardDiff.Dual(3.0, 1.0, 0.0), ForwardDiff.Dual(4.0, 0.0, 1.0)]
    prob = LinearProblem(A1, b1)
    cache = init(prob, PureKLUFactorization())

    # The inner dual cache must be pre-created at init time (not nothing).
    inner = getfield(cache, :dual_linear_cache)
    @test inner !== nothing

    sol1 = solve!(cache)
    @test ≈(sol1, Matrix(A1) \ b1, rtol = 1.0e-9)

    # After mutating A the inner cache object must be the same — only its
    # contents change, no new allocation.
    A2 = sparse([1, 2], [1, 2], [ForwardDiff.Dual(3.0, 30.0, 0.0), ForwardDiff.Dual(4.0, 0.0, 40.0)], 2, 2)
    cache.A = A2
    sol2 = solve!(cache)
    @test getfield(cache, :dual_linear_cache) === inner
    @test ≈(sol2, Matrix(A2) \ b1, rtol = 1.0e-9)

    # Same after mutating only b.
    b2 = [ForwardDiff.Dual(5.0, 2.0, 0.0), ForwardDiff.Dual(6.0, 0.0, 2.0)]
    cache.b = b2
    sol3 = solve!(cache)
    @test getfield(cache, :dual_linear_cache) === inner
    @test ≈(sol3, Matrix(A2) \ b2, rtol = 1.0e-9)
end

struct ReinterpretTestTag end

@testset "Default algorithm selection uses primal values (issue with reinterpret-wrapped duals)" begin
    # `solve(prob)` with no algorithm must select the default from the *primal*
    # A/b (what the inner LinearCache actually solves with), not the dual types.
    # A reinterpret/reshape-wrapped Dual A (as produced by PreallocationTools'
    # get_tmp) is not a DenseMatrix, so dual-type-based selection picks
    # KrylovJL_GMRES — but the primal cache is a dense Matrix whose default-solver
    # Krylov cacheval slots are initialized as Nothing, giving a TypeError in
    # __setfield! at solve time.
    DualT = ForwardDiff.Dual{ForwardDiff.Tag{ReinterpretTestTag, Float64}, Float64, 1}

    A_buf = zeros(2)
    b_buf = zeros(2)
    A = reshape(reinterpret(DualT, A_buf), 1, 1)
    b = reinterpret(DualT, b_buf)
    A[1, 1] = DualT(2.0, ForwardDiff.Partials((1.0,)))
    b[1] = DualT(3.0, ForwardDiff.Partials((0.5,)))

    @test !(A isa DenseMatrix)  # the wrapper that triggered dual-based GMRES selection

    sol = solve(LinearProblem(A, b))
    # u = b/A = 1.5, du = (db - u * dA)/A = (0.5 - 1.5)/2 = -0.5
    @test ForwardDiff.value(sol.u[1]) ≈ 1.5
    @test ForwardDiff.partials(sol.u[1])[1] ≈ -0.5

    # The init entry point selects from primal values too and must agree.
    cache = init(LinearProblem(A, b), nothing)
    @test solve!(cache).u ≈ sol.u
end

@testset "SupernodalLU matching accepts Dual entries" begin
    # MC64 matching decides its assignment in Float64, so it needs a real
    # magnitude per entry.  An anti-diagonal matrix has no structural diagonal
    # at all, so `matching = :auto` engages and the factorization goes through
    # `_costabs` — which threw on Duals until the ForwardDiff extension
    # supplied the primal-extracting overload its docstring promised.
    SNLU = LinearSolve.SupernodalLU
    n = 40
    vals = [ForwardDiff.Dual{Nothing}(2.0 + i / n, 1.0) for i in 1:n]
    P = sparse(collect(n:-1:1), collect(1:n), vals, n, n)
    @test SNLU.needs_matching(P)
    F = SNLU.snlu(P)
    @test F.matched

    # Solving must be right in both the value and the derivative.  With
    # A(t) = diag-reversed(2 + i/n + t) and b fixed, each x_i = b_j / a_i, so
    # dx_i/dt = -b_j / a_i^2.
    b = randn(n)
    x = similar(b, eltype(vals))
    SNLU.solve!(x, F, ForwardDiff.Dual{Nothing}.(b, 0.0))
    @test ForwardDiff.value.(x) ≈ [b[n + 1 - i] / (2.0 + i / n) for i in 1:n] rtol = 1.0e-10
    @test ForwardDiff.partials.(x, 1) ≈
        [-b[n + 1 - i] / (2.0 + i / n)^2 for i in 1:n] rtol = 1.0e-10
end

@testset "Iterative algorithms get the partials right through the split path" begin
    # The split path re-solves the primal cache once per partial, updating `b`
    # in place — which `SimpleGMRES` missed, giving partials off by ~3e-2.
    n = 6
    p = 3
    A = [
        ForwardDiff.Dual{Nothing}(
            float(i == j ? 10 + i : 0.3 * (i + j)),
            ntuple(k -> 0.1k + 0.01 * (i + j), p)
        ) for i in 1:n, j in 1:n
    ]
    b = [ForwardDiff.Dual{Nothing}(float(i), ntuple(k -> 0.05k + 0.1i, p)) for i in 1:n]
    reference = solve(LinearProblem(A, b), LUFactorization()).u

    @testset "$(nameof(typeof(alg)))" for alg in (KrylovJL_GMRES(), SimpleGMRES())
        u = solve(LinearProblem(A, b), alg; abstol = 1.0e-14, reltol = 1.0e-14).u
        @test dual_isapprox(u, reference; rtol = 1.0e-10)
    end
end

@testset "A sparse Dual operand keeps its pattern through the primal extraction" begin
    # `map!` into a SparseMatrixCSC prunes stored zeros, so the primal the
    # factorization saw was the numerically-nonzero subset of the operand's
    # pattern rather than the pattern -- and it grew again as soon as one of
    # those entries became nonzero, which a cached symbolic analysis rejects.
    D = ForwardDiff.Dual{Nothing, Float64, 1}
    dual(v) = D(v, ForwardDiff.Partials((1.0,)))

    n = 6
    pattern = sparse([1:n; 2:n], [1:n; 1:(n - 1)], ones(2n - 1), n, n)
    function operand(subdiagonal)
        M = similar(pattern, D)
        nz, rv = nonzeros(M), rowvals(M)
        for j in 1:n, k in nzrange(M, j)
            nz[k] = dual(rv[k] == j ? 3.0 : subdiagonal)
        end
        return M
    end
    b = dual.(ones(n))

    FDExt = Base.get_extension(LinearSolve, :LinearSolveForwardDiffExt)
    primal = FDExt.nodual_value(operand(0.0))
    @test nnz(primal) == nnz(pattern)
    @test primal.colptr == pattern.colptr
    @test primal.rowval == pattern.rowval

    # The partials extraction prunes on the same rule, for an entry whose
    # derivative rather than whose value is zero.
    constant_entry = sparse(
        [1, 2], [1, 1], [dual(1.0), D(2.0, ForwardDiff.Partials((0.0,)))], 2, 2
    )
    partials = similar(constant_entry, ForwardDiff.Partials{1, Float64})
    @test nnz(FDExt.partial_vals!(partials, constant_entry)) == 2

    # Two solves through one cache: same stored pattern, sub-diagonal values
    # zero on the first and nonzero on the second.
    cache = init(
        LinearProblem(operand(0.0), b),
        SupernodalLUFactorization(reuse_symbolic = true)
    )
    solve!(cache)
    cache.A = operand(-1.0)
    sol = solve!(cache)
    @test sol.retcode == LinearSolve.ReturnCode.Success
    @test ForwardDiff.value.(sol.u) ≈
        Matrix(ForwardDiff.value.(operand(-1.0))) \ ForwardDiff.value.(b)
end

@testset "Sparse Dual partials scatter straight into the per-partial matrices" begin
    # The per-partial matrices are filled from the Dual operand directly rather
    # than through a `SparseMatrixCSC{<:Partials}` intermediate, and they share
    # their index arrays, so a pattern change has to reach every one of them.
    n = 40
    rows = [1:n; 2:n; 1:(n - 1)]
    cols = [1:n; 1:(n - 1); 2:n]
    value(i, q) = sum(q[j] * sin(i + j) for j in eachindex(q)) +
        (rows[i] == cols[i] ? 12.0 : 0.4)

    build(q, m) = sparse(rows[1:m], cols[1:m], [value(i, q) for i in 1:m], n, n)
    rhs(q) = [sum(q) * i / n + 1.0 for i in 1:n]

    @testset "npartials = $(length(q0))" for q0 in ([0.7], [0.7, -1.3], [0.4, 0.55, 0.7])
        full = length(rows)

        sparse_u(q) = solve(LinearProblem(build(q, full), rhs(q)), PureKLUFactorization()).u
        dense_u(q) = Matrix(build(q, full)) \ rhs(q)
        @test ForwardDiff.jacobian(sparse_u, q0) ≈ ForwardDiff.jacobian(dense_u, q0) rtol = 1.0e-8

        # Same cache, second solve on a strictly larger pattern.
        function grown(q)
            cache = init(LinearProblem(build(q, n), rhs(q)), PureKLUFactorization())
            solve!(cache)
            cache.A = build(q, full)
            return solve!(cache).u
        end
        @test ForwardDiff.jacobian(grown, q0) ≈ ForwardDiff.jacobian(dense_u, q0) rtol = 1.0e-8
    end
end

@testset "Fused rhs for Duals only in A" begin
    function dual_system(n, N; seed = 1)
        rng = Random.MersenneTwister(seed)
        A = randn(rng, n, n) + n * I
        dA = [
            ForwardDiff.Dual(A[i, j], ntuple(_ -> randn(rng), N)...)
                for i in 1:n, j in 1:n
        ]
        return dA, randn(rng, n)
    end

    # (6, 3) takes the scalar loop, (100, 3) the gemv
    @testset "n = $n, N = 3" for n in (6, 100)
        dA, b = dual_system(n, 3)
        cache = init(LinearProblem(dA, b), LUFactorization())
        u = solve!(cache).u
        uu = ForwardDiff.value.(u)
        ∂A = getfield(cache, :partials_A)
        ref = [-(getindex.(∂A, k) * uu) for k in 1:3]
        FDExt = Base.get_extension(LinearSolve, :LinearSolveForwardDiffExt)
        rhs = FDExt.xp_linsolve_rhs!(uu, ∂A, nothing, cache)
        @test rhs ≈ ref
        @test all(isempty, getfield(cache, :partials_A_list))
        @test u ≈ ForwardDiff.value.(dA) \ b
        for k in 1:3
            @test ForwardDiff.partials.(u, k) ≈ ForwardDiff.value.(dA) \ ref[k]
        end

        # A new A is picked up, with no allocation in the repeated pattern
        dA2, _ = dual_system(n, 3; seed = 2)
        reinit!(cache; A = dA2)
        u2 = solve!(cache).u
        @test dual_isapprox(u2, dA2 \ b; rtol = 1.0e-8)
        # no more than the b-also-Dual repeated path, which takes the same fused sweep
        cache_ab = init(LinearProblem(dA, ForwardDiff.Dual.(b, 1.0, 0.0, 0.0)), LUFactorization())
        step!(cache, A) = (reinit!(cache; A); solve!(cache); nothing)
        for c in (cache, cache_ab)
            step!(c, dA2)
        end
        @test (@allocated step!(cache, dA2)) <= (@allocated step!(cache_ab, dA2))
    end

    @testset "matrix b, n = $n" for n in (6, 100)
        dA, _ = dual_system(n, 3)
        B = randn(Random.MersenneTwister(4), n, 2)
        cache = init(LinearProblem(dA, B), LUFactorization())
        @test dual_isapprox(solve!(cache).u, dA \ B; rtol = 1.0e-8)
        dA2, _ = dual_system(n, 3; seed = 2)
        reinit!(cache; A = dA2)
        @test dual_isapprox(solve!(cache).u, dA2 \ B; rtol = 1.0e-8)
    end
end

@testset "One-shot Dual solve skips the partials lists" begin
    n, N = 30, 4
    rng = Random.MersenneTwister(3)
    A = randn(rng, n, n) + n * I
    b = randn(rng, n)
    dA = [ForwardDiff.Dual(A[i, j], ntuple(_ -> randn(rng), N)...) for i in 1:n, j in 1:n]
    db = [ForwardDiff.Dual(b[i], ntuple(_ -> randn(rng), N)...) for i in 1:n]

    for (A_, b_) in ((dA, db), (dA, b), (A, db))
        u = solve(LinearProblem(A_, b_), LUFactorization()).u
        @test dual_isapprox(u, A_ \ b_; rtol = 1.0e-8)
    end

    cache = init(LinearProblem(dA, db), LUFactorization())
    @test all(isempty, getfield(cache, :partials_A_list))
    @test all(isempty, getfield(cache, :partials_b_list))
end

@testset "LHL diagonal mass RHS derivative" begin
    M = Diagonal([2.0, 0, 3])
    b = [1.0, 2, 3]
    for J in ([-4.0 1 0; 1 -3 1; 0 1 -5], sparse([-4.0 1 0; 1 -3 1; 0 1 -5]))
        derivative = ForwardDiff.jacobian(b) do rhs
            W = LinearSolve.SciMLOperators.WOperator{true}(M, 0.5, J, zero(rhs))
            solve(LinearProblem(W, rhs), LHLFactorization()).u
        end
        @test (J - 2M) * derivative ≈ I
    end
end

@testset "rectangular DualLinearCache solution buffer updates" begin
    A = [2.0 0.0; 0.0 3.0; 0.0 0.0]
    b = ForwardDiff.Dual{Nothing}.([4.0, 9.0, 0.0], 1.0)
    @testset "$(typeof(alg)), reinit=$use_reinit" for alg in (nothing, QRFactorization(), KrylovJL_LSMR()), use_reinit in (false, true)
        cache = init(LinearProblem(A, b), alg)
        solve!(cache)
        if use_reinit
            reinit!(cache; u = zeros(2))
        else
            cache.u = zeros(2)
        end
        @test ForwardDiff.value.(cache.u) == zeros(2)
        sol = solve!(cache)
        @test ForwardDiff.value.(sol.u) ≈ [2.0, 3.0]
        @test first.(ForwardDiff.partials.(sol.u)) ≈ [1 / 2, 1 / 3]

        old_u, old_b = cache.u, cache.b
        old_u_values, old_b_values = copy(old_u), copy(old_b)
        lc = getfield(cache, :linear_cache)
        old_primal_u, old_partials_u = copy(lc.u), copy(getfield(cache, :partials_u))
        old_isfresh = lc.isfresh
        if use_reinit
            @test_throws DimensionMismatch reinit!(cache; b = 2 .* b, u = zeros(3))
        else
            @test_throws DimensionMismatch (cache.u = zeros(3))
        end
        @test cache.u === old_u && cache.u == old_u_values
        @test cache.b === old_b && cache.b == old_b_values
        @test lc.u == old_primal_u
        @test getfield(cache, :partials_u) == old_partials_u
        @test lc.isfresh == old_isfresh
    end
end

@testset "DualLinearCache rejects mismatched assignments and reinit! before mutating buffers" begin
    d2(v, p1, p2) = ForwardDiff.Dual{Nothing}(v, p1, p2)
    D = typeof(d2(0.0, 0.0, 0.0))
    A = [
        d2(2.0, 1.0, 0.0) d2(0.0, 0.0, 0.0) d2(0.0, 0.0, 0.0)
        d2(0.0, 0.0, 0.0) d2(2.0, 0.0, 1.0) d2(0.0, 0.0, 0.0)
        d2(0.0, 0.0, 0.0) d2(0.0, 0.0, 0.0) d2(2.0, 1.0, 1.0)
    ]
    b = [d2(4.0, 1.0, 0.0), d2(4.0, 0.0, 1.0), d2(4.0, 1.0, 1.0)]
    expected = A \ b

    for alg in (LUFactorization(), GenericLUFactorization())
        @testset "$(nameof(typeof(alg)))" begin
            cache = init(LinearProblem(copy(A), copy(b)), alg)
            @test dual_isapprox(solve!(cache).u, expected; rtol = 1.0e-10)

            lc = getfield(cache, :linear_cache)
            dlc = getfield(cache, :dual_linear_cache)
            old_dual_A, old_dual_b, old_dual_u = cache.A, cache.b, cache.u
            old_A_vals, old_b_vals, old_u_vals = copy(old_dual_A), copy(old_dual_b), copy(old_dual_u)
            old_primal_A, old_primal_b, old_primal_u = copy(lc.A), copy(lc.b), copy(lc.u)
            old_pA = copy(getfield(cache, :partials_A))
            old_pb = copy(getfield(cache, :partials_b))
            old_pu = copy(getfield(cache, :partials_u))
            old_isfresh = lc.isfresh
            old_dlc_state = dlc === nothing ? nothing : (copy(dlc.A), copy(dlc.b), copy(dlc.u))

            bad_short_b = [d2(100.0, 5.0, 6.0), d2(100.0, 7.0, 8.0)]
            bad_long_b = vcat(b, d2(9.0, 1.0, 1.0))
            bad_short_A = A[1:2, 1:2]
            bad_long_A = zeros(D, 4, 4)
            bad_rect_A = A[1:2, :]
            bad_short_u = old_u_vals[1:2]
            bad_long_u = vcat(old_u_vals, d2(0.0, 0.0, 0.0))
            bad_col_u = zeros(D, 2, 1)
            bad_row_u = zeros(D, 1, 3)
            bad_mat_u = zeros(D, 3, 2)

            size_error = try
                cache.u = bad_short_u
            catch err
                err
            end
            @test size_error isa DimensionMismatch
            @test sprint(showerror, size_error) ==
                "DimensionMismatch: `cache.u` must have size (3,), got (2,)."

            invalid_ops = (
                () -> (cache.b = bad_short_b),
                () -> (cache.b = bad_long_b),
                () -> (cache.A = bad_short_A),
                () -> (cache.A = bad_long_A),
                () -> (cache.A = bad_rect_A),
                () -> (cache.u = bad_short_u),
                () -> (cache.u = bad_long_u),
                () -> (cache.u = bad_col_u),
                () -> (cache.u = bad_row_u),
                () -> (cache.u = bad_mat_u),
                () -> reinit!(cache; A = copy(A) .* 1.5, b = bad_short_b),
                () -> reinit!(cache; A = copy(A) .* 1.5, b = bad_long_b),
                () -> reinit!(cache; A = bad_short_A, b = copy(b) .* 2.0),
                () -> reinit!(cache; A = copy(A) .* 1.5, b = copy(b) .* 2.0, u = bad_short_u),
                () -> reinit!(cache; A = copy(A) .* 1.5, b = copy(b) .* 2.0, u = bad_col_u),
                () -> reinit!(cache; A = copy(A) .* 1.5, b = copy(b) .* 2.0, u = bad_row_u),
                () -> reinit!(cache; A = copy(A) .* 1.5, b = copy(b) .* 2.0, u = bad_mat_u),
            )
            for op in invalid_ops
                @test_throws DimensionMismatch op()
                @test cache.A === old_dual_A && cache.A == old_A_vals
                @test cache.b === old_dual_b && cache.b == old_b_vals
                @test cache.u === old_dual_u && cache.u == old_u_vals
                @test lc.A == old_primal_A
                @test lc.b == old_primal_b
                @test lc.u == old_primal_u
                @test getfield(cache, :partials_A) == old_pA
                @test getfield(cache, :partials_b) == old_pb
                @test getfield(cache, :partials_u) == old_pu
                @test lc.isfresh == old_isfresh
                if dlc !== nothing
                    @test dlc.A == old_dlc_state[1]
                    @test dlc.b == old_dlc_state[2]
                    @test dlc.u == old_dlc_state[3]
                end
            end

            @test dual_isapprox(solve!(cache).u, expected; rtol = 1.0e-10)
        end
    end
end

@testset "DualLinearCache accepts shape-compatible vector and one-column matrix u updates" begin
    d2(v, p1, p2) = ForwardDiff.Dual{Nothing}(v, p1, p2)
    A = [
        d2(2.0, 1.0, 0.2) d2(0.5, 0.1, -0.3)
        d2(-0.25, 0.0, 0.4) d2(3.0, -0.2, 1.0)
    ]
    b = [d2(4.0, 2.0, 0.5), d2(9.0, 0.3, 3.0)]
    ref = A \ b

    function assert_matches_ref(sol_u, expected)
        u_vec = vec(sol_u)
        @test ForwardDiff.value.(u_vec) ≈ ForwardDiff.value.(expected) rtol = 1.0e-10
        for k in 1:ForwardDiff.npartials(eltype(expected))
            @test ForwardDiff.partials.(u_vec, k) ≈ ForwardDiff.partials.(expected, k) rtol = 1.0e-10
        end
    end

    function assert_installed_guess(cache, u)
        lc = getfield(cache, :linear_cache)
        input_values = eltype(u) <: ForwardDiff.Dual ? ForwardDiff.value.(u) : u
        @test lc.u == reshape(input_values, size(lc.u))
        dual_values = ForwardDiff.value.(cache.u)
        @test dual_values == reshape(input_values, size(dual_values))
        partials_u = getfield(cache, :partials_u)
        input_partials = eltype(u) <: ForwardDiff.Dual ? ForwardDiff.npartials(eltype(u)) : 0
        for k in 1:ForwardDiff.npartials(eltype(cache.u))
            expected = k <= input_partials ? ForwardDiff.partials.(u, k) : zero(input_values)
            @test ForwardDiff.partials.(cache.u, k) == reshape(expected, size(cache.u))
            if partials_u !== nothing
                @test getindex.(partials_u, k) == reshape(expected, size(partials_u))
            end
        end
        return nothing
    end

    plain_vec_u = [1.25, -2.5]
    plain_col_u = reshape([3.5, 4.75], 2, 1)
    dual_vec_u = [d2(5.5, 0.25, -1.0), d2(-6.25, 1.5, 2.0)]
    dual_col_u = reshape([d2(7.5, -0.5, 0.75), d2(8.25, 2.5, -3.0)], 2, 1)

    function assert_rejects_bad_u(cache, b_valid)
        lc = getfield(cache, :linear_cache)
        dlc = getfield(cache, :dual_linear_cache)
        old_dual_A, old_dual_b, old_dual_u = cache.A, cache.b, cache.u
        old_A_vals, old_b_vals, old_u_vals = copy(old_dual_A), copy(old_dual_b), copy(old_dual_u)
        old_primal_u = copy(lc.u)
        old_pu = copy(getfield(cache, :partials_u))
        old_isfresh = lc.isfresh
        old_dlc_state = dlc === nothing ? nothing : (copy(dlc.A), copy(dlc.b), copy(dlc.u))
        for bad_u in (zeros(3), zeros(3, 1), zeros(1, 2), zeros(2, 2))
            @test_throws DimensionMismatch (cache.u = bad_u)
            @test_throws DimensionMismatch reinit!(cache; b = 2 .* b_valid, u = bad_u)
            @test cache.A === old_dual_A && cache.A == old_A_vals
            @test cache.b === old_dual_b && cache.b == old_b_vals
            @test cache.u === old_dual_u && cache.u == old_u_vals
            @test lc.u == old_primal_u
            @test getfield(cache, :partials_u) == old_pu
            @test lc.isfresh == old_isfresh
            if dlc !== nothing
                @test dlc.A == old_dlc_state[1]
                @test dlc.b == old_dlc_state[2]
                @test dlc.u == old_dlc_state[3]
            end
        end
    end

    for alg in (LUFactorization(), GenericLUFactorization()),
            alias in (LinearAliasSpecifier(), LinearAliasSpecifier(alias_A = false, alias_b = false))
        @testset "$(nameof(typeof(alg))), alias_A=$(alias.alias_A)" begin
            b_mat = reshape(copy(b), 2, 1)
            cache_mat = init(LinearProblem(copy(A), copy(b_mat); u0 = zeros(2, 1)), alg; alias)
            assert_matches_ref(solve!(cache_mat).u, ref)
            for u_new in (plain_vec_u, plain_col_u, dual_vec_u, dual_col_u)
                cache_mat.u = copy(u_new)
                assert_installed_guess(cache_mat, u_new)
                assert_matches_ref(solve!(cache_mat).u, ref)
                reinit!(cache_mat; u = copy(u_new))
                assert_installed_guess(cache_mat, u_new)
                assert_matches_ref(solve!(cache_mat).u, ref)
            end
            assert_rejects_bad_u(cache_mat, b_mat)

            cache_vec = init(LinearProblem(copy(A), copy(b); u0 = zeros(2)), alg; alias)
            assert_matches_ref(solve!(cache_vec).u, ref)
            for u_new in (plain_col_u, dual_col_u, plain_vec_u, dual_vec_u)
                cache_vec.u = copy(u_new)
                assert_installed_guess(cache_vec, u_new)
                assert_matches_ref(solve!(cache_vec).u, ref)
                reinit!(cache_vec; u = copy(u_new))
                assert_installed_guess(cache_vec, u_new)
                assert_matches_ref(solve!(cache_vec).u, ref)
            end
        end
    end

    for alias in (LinearAliasSpecifier(), LinearAliasSpecifier(alias_A = false, alias_b = false))
        @testset "GenericLUFactorization mismatched shapes, alias_A=$(alias.alias_A)" begin
            b_vec = copy(b)
            cache_m = init(LinearProblem(copy(A), copy(b_vec); u0 = zeros(2, 1)), GenericLUFactorization(); alias)
            assert_matches_ref(solve!(cache_m).u, ref)
            for u_new in (plain_vec_u, plain_col_u, dual_vec_u, dual_col_u)
                cache_m.u = copy(u_new)
                assert_installed_guess(cache_m, u_new)
                assert_matches_ref(solve!(cache_m).u, ref)
                reinit!(cache_m; u = copy(u_new))
                assert_installed_guess(cache_m, u_new)
                assert_matches_ref(solve!(cache_m).u, ref)
            end
            assert_rejects_bad_u(cache_m, b_vec)

            b_mat = reshape(copy(b), 2, 1)
            cache_v = init(LinearProblem(copy(A), copy(b_mat); u0 = zeros(2)), GenericLUFactorization(); alias)
            assert_matches_ref(solve!(cache_v).u, ref)
            for u_new in (plain_col_u, plain_vec_u, dual_col_u, dual_vec_u)
                cache_v.u = copy(u_new)
                assert_installed_guess(cache_v, u_new)
                assert_matches_ref(solve!(cache_v).u, ref)
                reinit!(cache_v; u = copy(u_new))
                assert_installed_guess(cache_v, u_new)
                assert_matches_ref(solve!(cache_v).u, ref)
            end
        end
    end

    @testset "batched 2-column RHS still rejects flat vector u" begin
        B = hcat(copy(b), 2 .* copy(b))
        for alg in (LUFactorization(), GenericLUFactorization())
            cache_batch = init(LinearProblem(copy(A), B), alg)
            solve!(cache_batch)
            lc = getfield(cache_batch, :linear_cache)
            old_u = cache_batch.u
            old_u_vals = copy(old_u)
            old_primal_u = copy(lc.u)
            old_isfresh = lc.isfresh
            @test_throws DimensionMismatch (cache_batch.u = zeros(4))
            @test_throws DimensionMismatch reinit!(cache_batch; u = zeros(4))
            @test cache_batch.u === old_u && cache_batch.u == old_u_vals
            @test lc.u == old_primal_u
            @test lc.isfresh == old_isfresh
        end
    end

    @testset "batched warm guesses with trailing singleton axes" begin
        d1(v, p) = ForwardDiff.Dual{Nothing}(v, p)
        A1 = [
            d1(2.0, 0.5) d1(0.0, 0.0)
            d1(0.0, 0.0) d1(3.0, 1.0)
        ]
        B1 = [
            d1(4.0, 1.0) d1(8.0, 0.0)
            d1(9.0, 1.0) d1(6.0, 0.0)
        ]
        plain_guesses = reshape(collect(11.0:18.0), 2, 2, 2)
        dual_guesses = reshape([d1(20.0 + i, 0.1 * i) for i in 1:8], 2, 2, 2)
        B_new = 2 .* B1
        A_values = ForwardDiff.value.(A1)
        A_partials = ForwardDiff.partials.(A1, 1)
        B_values = ForwardDiff.value.(B_new)
        B_partials = ForwardDiff.partials.(B_new, 1)
        expected_values = A_values \ B_values
        expected_partials = A_values \ (B_partials - A_partials * expected_values)

        for alg in (LUFactorization(), GenericLUFactorization()),
                use_reinit in (false, true),
                u_new in (
                    view(plain_guesses, :, :, 2:2),
                    view(dual_guesses, :, :, 2:2),
                )
            cache_batch = init(LinearProblem(copy(A1), copy(B1)), alg)
            solve!(cache_batch)
            if use_reinit
                reinit!(cache_batch; b = copy(B_new), u = u_new)
            else
                cache_batch.b = copy(B_new)
                cache_batch.u = u_new
            end
            assert_installed_guess(cache_batch, u_new)
            sol_u = solve!(cache_batch).u
            @test ForwardDiff.value.(sol_u) ≈ expected_values rtol = 1.0e-10
            @test ForwardDiff.partials.(sol_u, 1) ≈ expected_partials rtol = 1.0e-10
        end
    end

    if VERSION >= v"1.12"
        @testset "warmed same-shape cache updates do not allocate" begin
            setu!(c, u) = (c.u = u; nothing)
            setb!(c, bv) = (c.b = bv; nothing)
            setA!(c, Av) = (c.A = Av; nothing)
            reinit_u!(c, u) = (reinit!(c; u); nothing)
            reinit_all!(c, Av, bv, u) = (reinit!(c; A = Av, b = bv, u); nothing)
            for alg in (LUFactorization(), GenericLUFactorization())
                cache = init(LinearProblem(copy(A), copy(b)), alg)
                solve!(cache)
                u_same, b_same, A_same = copy(cache.u), copy(cache.b), copy(cache.A)
                setu!(cache, u_same); setb!(cache, b_same); setA!(cache, A_same)
                reinit_u!(cache, u_same); reinit_all!(cache, A_same, b_same, u_same)
                @test (@allocated setu!(cache, u_same)) == 0
                @test (@allocated setb!(cache, b_same)) == 0
                @test (@allocated setA!(cache, A_same)) == 0
                @test (@allocated reinit_u!(cache, u_same)) == 0
                @test (@allocated reinit_all!(cache, A_same, b_same, u_same)) == 0
            end
        end
    end
end

using ForwardDiff
using LinearSolve, LinearAlgebra, Test
using FiniteDiff, RecursiveFactorization
using Mooncake
using StableRNGs
using SciMLLogging: None
import ChainRulesCore as CRC

struct OpaqueDenseFactorization <: LinearSolve.AbstractDenseFactorization end
struct OpaqueDenseFactorizationCache end

function LinearSolve.init_cacheval(
        ::OpaqueDenseFactorization, A, b, u, Pl, Pr, maxiters::Int,
        abstol, reltol, verbose::Union{LinearSolve.LinearVerbosity, Bool},
        assumptions::LinearSolve.OperatorAssumptions
    )
    return OpaqueDenseFactorizationCache()
end

function LinearSolve.solve!(
        cache::LinearSolve.LinearCache, alg::OpaqueDenseFactorization; kwargs...
    )
    cache.u .= cache.A \ cache.b
    return LinearSolve.SciMLBase.build_linear_solution(
        alg, cache.u, nothing, nothing; retcode = ReturnCode.Success
    )
end

# first test
n = 4
A = rand(n, n);
b1 = rand(n);

function f(A, b1; alg = LUFactorization())
    prob = LinearProblem(A, b1)
    sol1 = solve(prob, alg)
    s1 = sol1.u
    return norm(s1)
end

f_primal = f(A, b1) # Uses BLAS

cache = prepare_gradient_cache(f, (copy(A), copy(b1))...)
value, gradient = Mooncake.value_and_gradient!!(cache, f, (copy(A), copy(b1))...)

dA2 = ForwardDiff.gradient(x -> f(x, eltype(x).(b1)), copy(A))
db12 = ForwardDiff.gradient(x -> f(eltype(x).(A), x), copy(b1))

# Mooncake
@test value ≈ f_primal
@test gradient[2] ≈ dA2
@test gradient[3] ≈ db12

@testset "OpenBLAS solve! reverse rule" begin
    A = [3.0 1.0; 1.0 2.0]
    b = [1.0, 2.0]

    function openblas_solve!(A, b)
        cache = init(LinearProblem(A, b), OpenBLASLUFactorization())
        return sum(solve!(cache).u)
    end

    rule = Mooncake.build_rrule(openblas_solve!, copy(A), copy(b))
    value, gradient = Mooncake.value_and_pullback!!(
        rule, 1.0, openblas_solve!, copy(A), copy(b)
    )
    dA = FiniteDiff.finite_difference_gradient(A -> openblas_solve!(A, b), A)
    db = FiniteDiff.finite_difference_gradient(b -> openblas_solve!(A, b), b)

    @test value ≈ openblas_solve!(A, b)
    @test gradient[2] ≈ dA
    @test gradient[3] ≈ db
end

@testset "Opaque factorization cache solve! reverse rule" begin
    A = rand(4, 4) + 4I
    b = rand(4)

    function opaque_factorization_solve!(b)
        cache = init(LinearProblem(A, b), OpaqueDenseFactorization())
        return sum(solve!(cache).u)
    end

    rule = Mooncake.build_rrule(opaque_factorization_solve!, copy(b))
    value, gradient = Mooncake.value_and_pullback!!(
        rule, 1.0, opaque_factorization_solve!, copy(b)
    )

    @test value ≈ opaque_factorization_solve!(b)
    @test gradient[2] ≈ transpose(A) \ ones(4)
end

# Second test
A = rand(n, n);
b1 = rand(n);

_ff = (
    x,
    y,
) -> f(
    x,
    y;
    alg = LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization)
)
f_primal = _ff(copy(A), copy(b1))

cache = prepare_gradient_cache(_ff, (copy(A), copy(b1))...)
value, gradient = Mooncake.value_and_gradient!!(cache, _ff, (copy(A), copy(b1))...)

dA2 = ForwardDiff.gradient(x -> f(x, eltype(x).(b1)), copy(A))
db12 = ForwardDiff.gradient(x -> f(eltype(x).(A), x), copy(b1))

# Mooncake
@test value ≈ f_primal
@test gradient[2] ≈ dA2
@test gradient[3] ≈ db12

# third test
# Test complex numbers
A = rand(n, n) + 1im * rand(n, n);
b1 = rand(n) + 1im * rand(n);

function f3(A, b1, b2; alg = KrylovJL_GMRES())
    prob = LinearProblem(A, b1)
    sol1 = solve(prob, alg)
    prob = LinearProblem(A, b2)
    sol2 = solve(prob, alg)
    return norm(sol1.u .+ sol2.u)
end

# Mooncake needs atomic Complex Number tangents instead of NamedTuples.
# cache = Mooncake.prepare_gradient_cache(f3, (copy(A), copy(b1), copy(b1))...)
# results = Mooncake.value_and_gradient!!(cache, f3, (copy(A), copy(b1), copy(b1))...)

# dA2 = FiniteDiff.finite_difference_gradient(
#     x -> f3(x, eltype(x).(b1), eltype(x).(b1)), copy(A))
# db12 = FiniteDiff.finite_difference_gradient(
#     x -> f3(eltype(x).(A), x, eltype(x).(b1)), copy(b1))
# db22 = FiniteDiff.finite_difference_gradient(
#     x -> f3(eltype(x).(A), eltype(x).(b1), x), copy(b1))

# @test f3(A, b1, b1) ≈ results[1]
# @test dA2 ≈ results[2][2]
# @test db12 ≈ results[2][3]
# @test db22 ≈ results[2][4]

# fourth test
A = rand(n, n);
b1 = rand(n);

function f4(A, b1, b2; alg = LUFactorization())
    prob = LinearProblem(A, b1)
    sol1 = solve(prob, alg; sensealg = LinearSolveAdjoint(; linsolve = KrylovJL_LSMR()))
    prob = LinearProblem(A, b2)
    sol2 = solve(prob, alg; sensealg = LinearSolveAdjoint(; linsolve = KrylovJL_GMRES()))
    return norm(sol1.u .+ sol2.u)
end

cache = Mooncake.prepare_gradient_cache(f4, (copy(A), copy(b1), copy(b1))...)
results = Mooncake.value_and_gradient!!(cache, f4, (copy(A), copy(b1), copy(b1))...)

dA2 = ForwardDiff.gradient(x -> f4(x, eltype(x).(b1), eltype(x).(b1)), copy(A))
db12 = ForwardDiff.gradient(x -> f4(eltype(x).(A), x, eltype(x).(b1)), copy(b1))
db22 = ForwardDiff.gradient(x -> f4(eltype(x).(A), eltype(x).(b1), x), copy(b1))

@test f4(A, b1, b1) ≈ results[1]
@test dA2 ≈ results[2][2]
@test db12 ≈ results[2][3]
@test db22 ≈ results[2][4]

# fifth test
A = rand(n, n);
b1 = rand(n);
for alg in (
        LUFactorization(),
        RFLUFactorization(),
        KrylovJL_GMRES(),
    )
    @show alg
    function fb(b)
        prob = LinearProblem(A, b)

        sol1 = solve(prob, alg)

        return sum(sol1.u)
    end
    fb(b1)

    fd_jac = FiniteDiff.finite_difference_jacobian(fb, b1) |> vec
    @show fd_jac

    cache = Mooncake.prepare_gradient_cache(fb, copy(b1))
    results = Mooncake.value_and_gradient!!(cache, fb, copy(b1))
    @show results

    @test results[1] ≈ fb(b1)
    @test results[2][2] ≈ fd_jac rtol = 5.0e-5

    function fA(A)
        prob = LinearProblem(A, b1)

        sol1 = solve(prob, alg)

        return sum(sol1.u)
    end
    fA(A)

    fd_jac = FiniteDiff.finite_difference_jacobian(fA, A) |> vec
    @show fd_jac

    cache = Mooncake.prepare_gradient_cache(fA, copy(A))
    results = Mooncake.value_and_gradient!!(cache, fA, copy(A))
    @show results
    mooncake_gradient = results[2][2] |> vec

    @test results[1] ≈ fA(A)
    @test mooncake_gradient ≈ fd_jac rtol = 5.0e-5
end

# Tests for solve! and init rrules.
n = 4
A = rand(n, n);
b1 = rand(n);
b2 = rand(n);

function f_(A, b1, b2; alg = LUFactorization())
    prob = LinearProblem(A, b1)
    cache = init(prob, alg)
    s1 = copy(solve!(cache).u)
    cache.b = b2
    s2 = solve!(cache).u
    return norm(s1 + s2)
end

f_primal = f_(copy(A), copy(b1), copy(b2))
rule = Mooncake.build_rrule(f_, copy(A), copy(b1), copy(b2))
value, gradient = Mooncake.value_and_pullback!!(
    rule, 1.0,
    f_, copy(A), copy(b1), copy(b2)
)

dA2 = ForwardDiff.gradient(x -> f_(x, eltype(x).(b1), eltype(x).(b2)), copy(A))
db12 = ForwardDiff.gradient(x -> f_(eltype(x).(A), x, eltype(x).(b2)), copy(b1))
db22 = ForwardDiff.gradient(x -> f_(eltype(x).(A), eltype(x).(b1), x), copy(b2))

@test value == f_primal
@test gradient[2] ≈ dA2
@test gradient[3] ≈ db12
@test gradient[4] ≈ db22

function f_2(A, b1, b2; alg = RFLUFactorization())
    prob = LinearProblem(A, b1)
    cache = init(prob, alg)
    s1 = copy(solve!(cache).u)
    cache.b = b2
    s2 = solve!(cache).u
    return norm(s1 + s2)
end

f_primal = f_2(copy(A), copy(b1), copy(b2))
rule = Mooncake.build_rrule(f_2, copy(A), copy(b1), copy(b2))
value, gradient = Mooncake.value_and_pullback!!(
    rule, 1.0,
    f_2, copy(A), copy(b1), copy(b2)
)

dA2 = ForwardDiff.gradient(x -> f_2(x, eltype(x).(b1), eltype(x).(b2)), copy(A))
db12 = ForwardDiff.gradient(x -> f_2(eltype(x).(A), x, eltype(x).(b2)), copy(b1))
db22 = ForwardDiff.gradient(x -> f_2(eltype(x).(A), eltype(x).(b1), x), copy(b2))

@test value == f_primal
@test gradient[2] ≈ dA2
@test gradient[3] ≈ db12
@test gradient[4] ≈ db22

function f_3(A, b1, b2; alg = KrylovJL_GMRES())
    prob = LinearProblem(A, b1)
    cache = init(prob, alg)
    s1 = copy(solve!(cache).u)
    cache.b = b2
    s2 = solve!(cache).u
    return norm(s1 + s2)
end

f_primal = f_3(copy(A), copy(b1), copy(b2))
rule = Mooncake.build_rrule(f_3, copy(A), copy(b1), copy(b2))
value, gradient = Mooncake.value_and_pullback!!(
    rule, 1.0,
    f_3, copy(A), copy(b1), copy(b2)
)

dA2 = ForwardDiff.gradient(x -> f_3(x, eltype(x).(b1), eltype(x).(b2)), copy(A))
db12 = ForwardDiff.gradient(x -> f_3(eltype(x).(A), x, eltype(x).(b2)), copy(b1))
db22 = ForwardDiff.gradient(x -> f_3(eltype(x).(A), eltype(x).(b1), x), copy(b2))

@test value == f_primal
@test gradient[2] ≈ dA2
@test gradient[3] ≈ db12
@test gradient[4] ≈ db22

function f_4(A, b1, b2; alg = LUFactorization())
    prob = LinearProblem(A, b1)
    cache = init(prob, alg)
    solve!(cache)
    s1 = copy(cache.u)
    cache.b = b2
    solve!(cache)
    s2 = copy(cache.u)
    return norm(s1 + s2)
end

A = rand(n, n);
b1 = rand(n);
b2 = rand(n);
f_primal = f_4(copy(A), copy(b1), copy(b2))

rule = Mooncake.build_rrule(f_4, copy(A), copy(b1), copy(b2))
@test_throws "Adjoint case currently not handled" Mooncake.value_and_pullback!!(
    rule, 1.0,
    f_4, copy(A), copy(b1), copy(b2)
)

# dA2 = ForwardDiff.gradient(x -> f_4(x, eltype(x).(b1), eltype(x).(b2)), copy(A))
# db12 = ForwardDiff.gradient(x -> f_4(eltype(x).(A), x, eltype(x).(b2)), copy(b1))
# db22 = ForwardDiff.gradient(x -> f_4(eltype(x).(A), eltype(x).(b1), x), copy(b2))

# @test value == f_primal
# @test grad[2] ≈ dA2
# @test grad[3] ≈ db12
# @test grad[4] ≈ db22

@testset "solve! with a zero cotangent" begin
    f_5(A, b) = copy(solve!(init(LinearProblem(A, b), LUFactorization())).u)
    rule = Mooncake.build_rrule(f_5, copy(A), copy(b1))
    _, (_, dA, db) = Mooncake.value_and_pullback!!(rule, zeros(n), f_5, copy(A), copy(b1))
    @test iszero(dA)
    @test iszero(db)

    f_6(A, b) = sum(solve!(init(LinearProblem(A, b), LUFactorization())).u)
    cache = Mooncake.prepare_gradient_cache(f_6, copy(A), copy(b1))
    _, (_, dA, db) = Mooncake.value_and_gradient!!(cache, f_6, copy(A), copy(b1))
    @test dA ≈ ForwardDiff.gradient(x -> f_6(x, eltype(x).(b1)), copy(A))
    @test db ≈ ForwardDiff.gradient(x -> f_6(eltype(x).(A), x), copy(b1))
end

@testset "Reused cache with a cotangent on only one solve" begin
    function f_7(A, b1, b2)
        cache = init(LinearProblem(A, b1), LUFactorization())
        s1 = copy(solve!(cache).u)
        cache.b = b2
        s2 = copy(solve!(cache).u)
        return (s1, s2)
    end
    A7 = [3.0 1.0; -2.0 4.0]
    b17 = [0.0, 14.0]
    b27 = [7.0, 0.0]
    rule = Mooncake.build_rrule(f_7, copy(A7), copy(b17), copy(b27))
    for (seed, dA_ref, db1_ref, db2_ref) in (
            ((zeros(2), [1.0, -2.0]), [0.0 0.0; 1.0 0.5], zeros(2), [0.0, -0.5]),
            (([1.0, -2.0], zeros(2)), [0.0 0.0; -0.5 1.5], [0.0, -0.5], zeros(2)),
        )
        _, (_, dA, db1, db2) = Mooncake.value_and_pullback!!(
            rule, seed, f_7, copy(A7), copy(b17), copy(b27)
        )
        @test dA ≈ dA_ref
        @test db1 ≈ db1_ref
        @test db2 ≈ db2_ref
    end
end

A = rand(n, n);
b1 = rand(n);

function fnice(A, b, alg)
    prob = LinearProblem(A, b)
    sol1 = solve(prob, alg)
    return sum(sol1.u)
end

@testset for alg in (
        LUFactorization(),
        RFLUFactorization(),
        KrylovJL_GMRES(),
    )
    # for B
    fb_closure = b -> fnice(A, b, alg)
    fd_jac_b = FiniteDiff.finite_difference_jacobian(fb_closure, b1) |> vec

    val, en_jac = Mooncake.value_and_gradient!!(
        prepare_gradient_cache(fnice, copy(A), copy(b1), alg),
        fnice, copy(A), copy(b1), alg
    )
    @test en_jac[3] ≈ fd_jac_b rtol = 5.0e-5

    # For A
    fA_closure = A -> fnice(A, b1, alg)
    fd_jac_A = FiniteDiff.finite_difference_jacobian(fA_closure, A) |> vec
    A_grad = en_jac[2] |> vec
    @test A_grad ≈ fd_jac_A rtol = 1.0e-4
end

# Cotangent of `A` for `x = pinv(A) * b` and output cotangent `g`, from the SVD
# pseudoinverse, for a direction that keeps the rank of `A`.
function pinv_solution_cotangent(A, b, g)
    P = pinv(A)
    x = P * b
    λ = P' * g
    return -λ * x' + (b - A * x) * (P * λ)' + (P' * x) * (g - P * (A * g))'
end

@testset "QR fallback RHS gradient agrees with ForwardDiff and centered differences" begin
    A = [1.0 0.0; 1.0 0.0]
    b = [1.0, 3.0]
    cache = init(LinearProblem(copy(A), copy(b)); verbose = false)
    @test LinearSolve.SciMLBase.successful_retcode(solve!(cache))
    @test cache.cacheval.fell_back_to_qr

    loss(b) = solve!(init(LinearProblem(copy(A), b); verbose = false)).u[1]
    h = 1.0e-5
    central = [(loss(b + h * d) - loss(b - h * d)) / (2h) for d in eachcol(Matrix{Float64}(I, 2, 2))]
    forward = ForwardDiff.gradient(loss, copy(b))
    grad_cache = prepare_gradient_cache(loss, copy(b))
    _, (_, db) = Mooncake.value_and_gradient!!(grad_cache, loss, copy(b))
    @test central ≈ [0.5, 0.5] rtol = 1.0e-9
    @test forward ≈ [0.5, 0.5] rtol = 1.0e-12
    @test db ≈ central rtol = 1.0e-9
    @test db ≈ forward rtol = 1.0e-12
end

# `solve(prob)` goes through a different rule, so it serves as the reference for `db`.
@testset "solve! after the default LU falls back to QR (n = $n)" for n in (4, 8, 50)
    rng = StableRNG(n)
    if n == 4
        Asing = [1.0 2 3 4; 1 2 3 4; 2 1 5 3; 7 1 1 2]
    else
        Asing = randn(rng, n, n) + 5I
        Asing[:, 3] .= 0
    end
    c1 = Asing * randn(rng, n)
    c2 = Asing * randn(rng, n)
    w = randn(rng, n)

    primal_cache = init(LinearProblem(copy(Asing), copy(c1)))
    solve!(primal_cache)
    @test primal_cache.cacheval.fell_back_to_qr

    relerr(x, ref) = norm(x - ref) / norm(ref)
    function grad(loss, args...)
        grad_cache = prepare_gradient_cache(loss, map(copy, args)...)
        return Mooncake.value_and_gradient!!(grad_cache, loss, map(copy, args)...)[2][2:end]
    end

    once_cache(A, b) = dot(w, solve!(init(LinearProblem(A, b))).u)
    once_solve(A, b) = dot(w, solve(LinearProblem(A, b)).u)
    dA, db = grad(once_cache, Asing, c1)
    _, db_ref = grad(once_solve, Asing, c1)
    @test relerr(dA, pinv_solution_cotangent(Asing, c1, w)) < 1.0e-10
    @test relerr(db, pinv(Asing)' * w) < 1.0e-10
    @test relerr(db, db_ref) < 1.0e-10

    # A second `solve!` on the same cache reuses the QR factorization.
    function twice_cache(A, b1, b2)
        cache = init(LinearProblem(A, b1))
        s1 = copy(solve!(cache).u)
        cache.b = b2
        s2 = copy(solve!(cache).u)
        return dot(w, s1 + s2)
    end
    twice_solve(A, b1, b2) = once_solve(A, b1) + once_solve(A, b2)
    dA, db1, db2 = grad(twice_cache, Asing, c1, c2)
    _, db1_ref, db2_ref = grad(twice_solve, Asing, c1, c2)
    dA_ref = pinv_solution_cotangent(Asing, c1, w) + pinv_solution_cotangent(Asing, c2, w)
    @test relerr(dA, dA_ref) < 1.0e-10
    @test relerr(db1, pinv(Asing)' * w) < 1.0e-10
    @test relerr(db2, pinv(Asing)' * w) < 1.0e-10
    @test relerr(db1, db1_ref) < 1.0e-10
    @test relerr(db2, db2_ref) < 1.0e-10
end

@testset "Matrix gradient after QR fallback: A = [1 t; 0 0] (t = $t)" for t in (0.0, 0.5)
    b = [1.0, 0.0]
    Aof(t) = [1.0 t; 0.0 0.0]
    primal_cache = init(LinearProblem(Aof(t), copy(b)); verbose = false)
    @test LinearSolve.SciMLBase.successful_retcode(solve!(primal_cache))
    @test primal_cache.cacheval.fell_back_to_qr

    via_cache(t) = solve!(init(LinearProblem(Aof(t), copy(b)); verbose = false)).u[2]
    via_solve(t) = solve(LinearProblem(Aof(t), copy(b)); verbose = false).u[2]
    exact = (1 - t^2) / (1 + t^2)^2
    h = 1.0e-6
    central = (via_solve(t + h) - via_solve(t - h)) / 2h
    grad_cache = prepare_gradient_cache(via_cache, t)
    val, (_, dt) = Mooncake.value_and_gradient!!(grad_cache, via_cache, t)
    @test via_solve(t) ≈ t / (1 + t^2)
    @test val ≈ t / (1 + t^2)
    @test central ≈ exact rtol = 1.0e-8
    @test dt ≈ exact rtol = 1.0e-12
    @test dt ≈ ForwardDiff.derivative(s -> s / (1 + s^2), t) rtol = 1.0e-12
end

# From #1495: `A` has rank 1 for every `t`, and `b` is in its range.
@testset "Matrix gradient after QR fallback: rank-1 A from #1495" begin
    u = [1.0, 2, 3, 4]
    w = [2.0, -1, 0, 0]
    Aof(t) = u * [t, 2, 3, 4]'
    dAdt = u * [1.0, 0, 0, 0]'
    via_cache(A) = dot(w, solve!(init(LinearProblem(A, copy(u)); verbose = false)).u)
    via_solve(A) = dot(w, solve(LinearProblem(A, copy(u)); verbose = false).u)
    primal_cache = init(LinearProblem(Aof(1.0), copy(u)); verbose = false)
    @test LinearSolve.SciMLBase.successful_retcode(solve!(primal_cache))
    @test primal_cache.cacheval.fell_back_to_qr

    h = 1.0e-5
    central = (via_solve(Aof(1 + h)) - via_solve(Aof(1 - h))) / 2h
    grad_cache = prepare_gradient_cache(via_cache, Aof(1.0))
    _, (_, dA) = Mooncake.value_and_gradient!!(grad_cache, via_cache, Aof(1.0))
    @test central ≈ 1 / 15 rtol = 1.0e-8
    @test dot(dA, dAdt) ≈ 1 / 15 rtol = 1.0e-12
    @test dA ≈ pinv_solution_cotangent(Aof(1.0), u, w) rtol = 1.0e-12
end

# `b` is outside the range of `A` and `w` has a component in its null space, so all three
# terms of the cotangent contribute. `A(t)` has rank 3 for every `t`.
@testset "Matrix gradient after QR fallback: inconsistent b ($T)" for T in (Float64, ComplexF64)
    rng = StableRNG(3)
    A0 = zeros(T, 4, 4)
    A0[1:3, 1:3] = randn(rng, T, 3, 3)
    X = randn(rng, T, 4, 4)
    Y = randn(rng, T, 4, 4)
    Aof(t) = (I + t * X) * A0 * (I + t * Y)
    dAdt = X * A0 + A0 * Y
    b = randn(rng, T, 4)
    w = randn(rng, T, 4)
    loss(A) = real(dot(w, solve!(init(LinearProblem(A, copy(b)); verbose = false)).u))

    primal_cache = init(LinearProblem(copy(A0), copy(b)); verbose = false)
    @test LinearSolve.SciMLBase.successful_retcode(solve!(primal_cache))
    @test primal_cache.cacheval.fell_back_to_qr
    @test norm(b - A0 * primal_cache.u) > 0.1

    h = 1.0e-5
    pinv_loss(t) = real(dot(w, pinv(Aof(t)) * b))
    central = (pinv_loss(h) - pinv_loss(-h)) / 2h
    dA_ref = pinv_solution_cotangent(A0, b, w)
    grad_cache = prepare_gradient_cache(loss, copy(A0))
    _, (_, dA) = Mooncake.value_and_gradient!!(grad_cache, loss, copy(A0))
    @test real(dot(dA_ref, dAdt)) ≈ central rtol = 1.0e-7
    @test real(dot(dA, dAdt)) ≈ central rtol = 1.0e-7
    @test dA ≈ dA_ref rtol = 1.0e-12
end

# `P λ` and `P' x` overflow for this tiny scale, while the residual and null-space parts they
# multiply are zero or of order `TINY`, and the exact cotangents are finite.
const TINY = 1.0e-155
@testset "Matrix gradient after QR fallback: tiny A (A = $A, b = $b)" for (A, b, dA_exact) in (
        ([TINY 0.0; 0.0 0.0], [TINY, 0.0], [-1 / TINY 0.0; 0.0 0.0]),
        ([TINY 0.0; 0.0 0.0], [TINY, TINY], [-1 / TINY 0.0; 1 / TINY 0.0]),
        ([TINY TINY; 0.0 0.0], [TINY, 0.0], [0.0 -1 / (2TINY); 0.0 0.0]),
    )
    loss(A) = solve!(init(LinearProblem(A, copy(b)); verbose = false)).u[1]
    primal_cache = init(LinearProblem(copy(A), copy(b)); verbose = false)
    @test LinearSolve.SciMLBase.successful_retcode(solve!(primal_cache))
    @test primal_cache.cacheval.fell_back_to_qr
    grad_cache = prepare_gradient_cache(loss, copy(A))
    _, (_, dA) = Mooncake.value_and_gradient!!(grad_cache, loss, copy(A))
    @test norm(dA - dA_exact) <= 1.0e-12 * norm(dA_exact)
end

# Here `P λ` is finite and the residual is large, so moving its norm inside would overflow
# `λ`; the exact cotangent is `r (P λ)' = [0 0; 1e300 0]`.
@testset "Matrix gradient after QR fallback: large residual" begin
    A = [1.0e100 0.0; 0.0 0.0]
    b = [0.0, 1.0e200]
    loss(A) = 1.0e300 * solve!(init(LinearProblem(A, copy(b)); verbose = false)).u[1]
    primal_cache = init(LinearProblem(copy(A), copy(b)); verbose = false)
    @test LinearSolve.SciMLBase.successful_retcode(solve!(primal_cache))
    @test primal_cache.cacheval.fell_back_to_qr
    grad_cache = prepare_gradient_cache(loss, copy(A))
    _, (_, dA) = Mooncake.value_and_gradient!!(grad_cache, loss, copy(A))
    dA_exact = [0.0 0.0; 1.0e300 0.0]
    @test norm(dA - dA_exact) <= 1.0e-12 * norm(dA_exact)
end

# A solve outside AD falls back and leaves the QR factors in `cache.A`; a later `solve!`
# on that cache reuses them, so its pullback must use the matrix that was factorized.
@testset "Matrix gradient after QR fallback: cache solved before differentiation" begin
    A = [1.0 0.0; 1.0 0.0]
    b = [2.0, 0.0]
    cache = init(LinearProblem(copy(A), [1.0, 0.0]); verbose = false)
    solve!(cache)
    @test cache.cacheval.fell_back_to_qr
    @test cache.A != A
    loss(cache, b) = (cache.b = b; sum(solve!(cache).u))
    grad_cache = prepare_gradient_cache(loss, cache, copy(b))
    _, (_, dcache, db) = Mooncake.value_and_gradient!!(grad_cache, loss, cache, copy(b))
    @test db ≈ pinv(A)' * ones(2)
    @test dcache.fields.A ≈ pinv_solution_cotangent(A, b, ones(2))
end

# Partial pivoting grows this Wilkinson-type matrix by 1.9^59, so LU overflows where
# QR does not, and this full-rank matrix (condition number 2e9) reaches the QR
# fallback. Its cotangent is `-λ x'` alone.
@testset "Matrix gradient after QR fallback: full-rank ill-conditioned A" begin
    n = 60
    A = Matrix{Float64}(I, n, n)
    for i in 1:n, j in 1:(i - 1)
        A[i, j] = -0.9
    end
    A[:, n] .= 1.0e-8
    b = 1.0e295 * sin.(1:n)
    w = 1.0e-10 * cos.(1:n)
    primal_cache = init(LinearProblem(copy(A), copy(b)); verbose = false)
    @test LinearSolve.SciMLBase.successful_retcode(solve!(primal_cache))
    @test primal_cache.cacheval.fell_back_to_qr

    loss(A, b) = dot(w, solve!(init(LinearProblem(A, b); verbose = false)).u)
    grad_cache = prepare_gradient_cache(loss, copy(A), copy(b))
    _, (_, dA, db) = Mooncake.value_and_gradient!!(grad_cache, loss, copy(A), copy(b))
    λ = big.(A)' \ big.(w)
    dA_ref = -λ * (big.(A) \ big.(b))'
    @test norm(dA - dA_ref) / norm(dA_ref) < 1.0e-12
    @test norm(db - λ) / norm(λ) < 1.0e-12
end

@testset "QR fallback keeps distinct cotangents for multiple right-hand sides" begin
    A = [1.0 0.0; 0.0 0.0]
    B = [2.0 3.0; 5.0 7.0]
    W = [4.0 6.0; 8.0 9.0]
    cache = init(LinearProblem(copy(A), copy(B)); verbose = false)
    @test LinearSolve.SciMLBase.successful_retcode(solve!(cache))
    @test cache.cacheval.fell_back_to_qr
    loss(cache) = dot(W, solve!(cache).u)
    grad_cache = prepare_gradient_cache(loss, cache)
    _, (_, dc) = Mooncake.value_and_gradient!!(grad_cache, loss, cache)
    @test dc.fields.b ≈ pinv(A)' * W
    @test dc.fields.A ≈ pinv_solution_cotangent(A, B, W)
end

@testset "Truncated QR uses only the leading pivots to move the range" begin
    Aof(t) = Float32[2 1; 0 t; 0 0]
    b = Float32[0, 1, 0]
    t = 3.0f-8
    h = 1.0f-8
    for s in (t - h, t, t + h)
        cache = init(LinearProblem(Aof(s), copy(b)); verbose = false)
        sol = solve!(cache)
        @test LinearSolve.SciMLBase.successful_retcode(sol)
        @test cache.cacheval.fell_back_to_qr
        @test iszero(sol.u[2])
    end
    loss(A) = solve!(init(LinearProblem(A, copy(b)); verbose = false)).u[2]
    grad_cache = prepare_gradient_cache(loss, Aof(t))
    _, (_, dA) = Mooncake.value_and_gradient!!(grad_cache, loss, Aof(t))
    @test abs(dA[2, 2]) <= 8eps(Float32)
    @test dA[2, 1] ≈ 0.1f0
end

# The small discarded entry can still affect the reduced matrix when a
# leading pivot column rotates. The exact slope at zero is one.
@testset "Truncated QR differentiates the projected trailing column" begin
    Aof(t) = [1.0 0.0; t 1.0e-16; 0.0 0.0]
    b = [1.0e16, 0.0, 0.0]
    loss(A) = solve!(init(LinearProblem(A, copy(b)); verbose = false)).u[2]
    h = 1.0e-5
    for t in (-h, 0.0, h)
        cache = init(LinearProblem(Aof(t), copy(b)); verbose = false)
        @test LinearSolve.SciMLBase.successful_retcode(solve!(cache))
        @test cache.cacheval.fell_back_to_qr
    end
    central = (loss(Aof(h)) - loss(Aof(-h))) / (2h)
    grad_cache = prepare_gradient_cache(loss, Aof(0.0))
    _, (_, dA) = Mooncake.value_and_gradient!!(grad_cache, loss, Aof(0.0))
    @test central ≈ 1.0 rtol = 1.0e-8
    @test dA[2, 1] ≈ 1.0 rtol = 1.0e-12
end

@testset "An underflowing intermediate can hide a large directional derivative" begin
    A = [1.0e170 0.0; 0.0 0.0]
    b = [0.0, 1.0e200]
    cache = init(LinearProblem(copy(A), copy(b)); verbose = false)
    @test LinearSolve.SciMLBase.successful_retcode(solve!(cache))
    @test cache.cacheval.fell_back_to_qr
    loss(A) = solve!(init(LinearProblem(A, copy(b)); verbose = false)).u[1]
    grad_cache = prepare_gradient_cache(loss, copy(A))
    _, (_, dA) = Mooncake.value_and_gradient!!(grad_cache, loss, copy(A))
    @test dA[2, 1] * 1.0e170 ≈ 1.0e30 rtol = 1.0e-12
end

# The second right-hand side overflows, so it falls back to QR after the first solve used LU.
@testset "LU solve followed by a QR fallback on the same cache" begin
    A = [1.0 0.0; 0.0 1.0e-20]
    b1 = [1.0, 0.0]
    b2 = [0.0, 1.0e300]
    function lu_then_qr(b1, b2)
        cache = init(LinearProblem(copy(A), b1))
        s1 = sum(solve!(cache).u)
        cache.b = b2
        solve!(cache)
        return s1
    end
    grad_cache = prepare_gradient_cache(lu_then_qr, copy(b1), copy(b2))
    _, (_, db1, _) = Mooncake.value_and_gradient!!(grad_cache, lu_then_qr, copy(b1), copy(b2))
    @test db1 ≈ [1.0, 1.0e20]
end

# A fresh LU of the backed-up matrix for the first pullback hits a zero pivot here,
# while the first solve's own LU factors solve the adjoint. The exact `db1` is [1, 0, 0].
@testset "LU solve followed by a QR fallback on the same cache (Float16)" begin
    A = Float16[-4 -5.99609375 10; 7 1 -27; 6 2 -22]
    b1 = A[:, 1]
    b2 = Float16[0, 7, -5]
    w = A[1, :]

    primal_cache = init(LinearProblem(copy(A), copy(b1)); verbose = false)
    sol1 = solve!(primal_cache)
    @test LinearSolve.SciMLBase.successful_retcode(sol1)
    @test !primal_cache.cacheval.fell_back_to_qr
    primal_cache.b = copy(b2)
    sol2 = solve!(primal_cache)
    @test LinearSolve.SciMLBase.successful_retcode(sol2)
    @test primal_cache.cacheval.fell_back_to_qr

    function lu_then_qr(b1, b2)
        cache = init(LinearProblem(copy(A), b1); verbose = false)
        y1 = dot(w, solve!(cache).u)
        cache.b = b2
        solve!(cache)
        return y1
    end
    grad_cache = prepare_gradient_cache(lu_then_qr, copy(b1), copy(b2))
    _, (_, db1, db2) = Mooncake.value_and_gradient!!(grad_cache, lu_then_qr, copy(b1), copy(b2))
    once_solve(b) = dot(w, solve(LinearProblem(copy(A), b); verbose = false).u)
    ref_cache = prepare_gradient_cache(once_solve, copy(b1))
    _, (_, db1_ref) = Mooncake.value_and_gradient!!(ref_cache, once_solve, copy(b1))
    @test all(isfinite, db1)
    @test db1 == db1_ref
    @test norm(db1 - Float16[1, 0, 0], Inf) <= 4 * eps(Float16)
    @test iszero(db2)
end

# These factorize into `cache.A`, which the rule replaces after the forward solve.
@testset "Second solve! reuses factors held in cache.A ($(nameof(typeof(alg))))" for alg in (
        GenericLUFactorization(), QRFactorization(),
    )
    rng = StableRNG(4)
    Ains = randn(rng, 4, 4) + 4I
    c1 = randn(rng, 4)
    c2 = randn(rng, 4)
    primal_cache = init(LinearProblem(copy(Ains), copy(c1)), alg)
    solve!(primal_cache)
    @test primal_cache.A != Ains

    function twice_factored(A, b1, b2)
        cache = init(LinearProblem(A, b1), alg)
        s1 = copy(solve!(cache).u)
        cache.b = b2
        s2 = copy(solve!(cache).u)
        return sum(s1 + s2)
    end
    grad_cache = prepare_gradient_cache(twice_factored, copy(Ains), copy(c1), copy(c2))
    _, (_, dA, db1, db2) = Mooncake.value_and_gradient!!(
        grad_cache, twice_factored, copy(Ains), copy(c1), copy(c2)
    )
    λ = Ains' \ ones(4)
    @test dA ≈ -λ * (Ains \ (c1 + c2))'
    @test db1 ≈ λ
    @test db2 ≈ λ
end

mutable struct CopiesToMatrix <: AbstractMatrix{Float64}
    data::Matrix{Float64}
end
Base.size(A::CopiesToMatrix) = size(A.data)
Base.getindex(A::CopiesToMatrix, i::Int, j::Int) = A.data[i, j]
Base.copy(A::CopiesToMatrix) = copy(A.data)
Base.convert(::Type{CopiesToMatrix}, A::Matrix{Float64}) = CopiesToMatrix(A)

# `init` is outside the differentiated function: its pullback does not support this matrix type.
# At `t = 0` the cotangent of `u` is zero and the derivative in `t` is the forward result.
@testset "solve! rule converts the saved copy back to the type of cache.A" begin
    M = [4.0 1.0; 1.0 3.0]
    c = [1.0, 2.0]
    w = [2.0, -1.0]
    krylov_cache = init(LinearProblem(CopiesToMatrix(M), c), KrylovJL_GMRES())
    loss(t) = t * dot(w, solve!(krylov_cache).u)
    grad_cache = prepare_gradient_cache(loss, 0.0)
    _, (_, dt) = Mooncake.value_and_gradient!!(grad_cache, loss, 0.0)
    @test krylov_cache.A isa CopiesToMatrix
    @test dt ≈ dot(w, M \ c)
end

@testset "init keeps its keyword arguments" begin
    A = [4.0 1.0; 2.0 3.0]
    b = [2.0, -1.0]
    f_kw(A, b) = sum(solve!(init(LinearProblem(A, b), LUFactorization(); verbose = None())).u)
    rule = Mooncake.build_rrule(f_kw, copy(A), copy(b))
    val, (_, dA, db) = Mooncake.value_and_pullback!!(rule, 1.0, f_kw, copy(A), copy(b))
    @test val ≈ -0.1
    @test db ≈ [0.1, 0.3]
    @test dA ≈ [-0.07 0.08; -0.21 0.24]

    A = [1.0 0.0; 0.0 1.0e-20]
    b = [1.0, 1.0]
    assumptions = OperatorAssumptions(true; condition = LinearSolve.OperatorCondition.SuperIllConditioned)
    cache, _ = CRC.rrule(init, LinearProblem(A, b), nothing; assumptions)
    @test cache.alg.alg == LinearSolve.DefaultAlgorithmChoice.SVDFactorization
    @test solve!(cache).u ≈ [1.0, 0.0]
    f_default(A, b) = sum(solve!(init(LinearProblem(A, b), nothing; assumptions)).u)
    rule = Mooncake.build_rrule(f_default, copy(A), copy(b))
    @test Mooncake.value_and_pullback!!(rule, 1.0, f_default, copy(A), copy(b))[1] ≈ 1.0

    for args in ((), (1,), (1, 2))
        _, pb = CRC.rrule(init, LinearProblem(A, b), LUFactorization(), args...)
        ∂ = pb((A = ones(2, 2), b = [1.0, 2.0]))
        @test length(∂) == 3 + length(args)
        @test ∂[2].A == ones(2, 2) && ∂[2].b == [1.0, 2.0]
        @test all(==(CRC.NoTangent()), ∂[4:end])
    end
end

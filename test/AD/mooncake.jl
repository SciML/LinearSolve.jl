using ForwardDiff
using LinearSolve, LinearAlgebra, Test
using FiniteDiff, RecursiveFactorization
using Mooncake
using SparseArrays
using StableRNGs
using StaticArrays: SMatrix, SVector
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

# https://github.com/SciML/LinearSolve.jl/issues/1309
@testset "non-square reverse" begin
    for (rows, cols) in ((9, 4), (4, 9))
        A = randn(rows, cols)
        b = randn(rows)
        grad_A = ForwardDiff.gradient(X -> sum(X \ b), A)
        algs = rows > cols ?
            (
                SVDFactorization(), QRFactorization(), NormalCholeskyFactorization(),
                KrylovJL_LSMR(), nothing,
            ) :
            (SVDFactorization(), QRFactorization(ColumnNorm()), KrylovJL_LSMR(), nothing)
        for alg in algs
            _, grad = Mooncake.value_and_gradient!!(
                prepare_gradient_cache(fnice, copy(A), copy(b), alg),
                fnice, copy(A), copy(b), alg
            )
            @test grad[2] ≈ grad_A rtol = 1.0e-8
        end
    end

    sensealg = LinearSolveAdjoint(linsolve = KrylovJL_LSMR())
    f_override(A, b) = sum(solve(LinearProblem(A, b), QRFactorization(ColumnNorm()); sensealg).u)
    A, b = [1.0 0.0 0.0; 0.0 1.0 0.5], [1.0, 2.0]
    _, grad = Mooncake.value_and_gradient!!(
        prepare_gradient_cache(f_override, copy(A), copy(b)), f_override, copy(A), copy(b)
    )
    @test grad[3] ≈ [1, 6 / 5]
    @test grad[2][1, 3] ≈ -2 / 5

    # rank one along a direction that keeps it so, with derivative 1
    f_tall(A) = solve(LinearProblem(A, [1.0, 1.0, 0.0]), SVDFactorization()).u[2]
    f_wide(A) = solve(LinearProblem(A, [0.0, 1.0]), SVDFactorization()).u[1]
    for (f, A, i, j) in (
            (f_tall, [1.0 0.0; 0.0 0.0; 0.0 0.0], 1, 2),
            (f_wide, [1.0 0.0 0.0; 0.0 0.0 0.0], 2, 1),
        )
        _, grad = Mooncake.value_and_gradient!!(prepare_gradient_cache(f, copy(A)), f, copy(A))
        @test grad[2][i, j] ≈ 1
    end

    # Two rectangular fallbacks must keep the first solve's factors for its pullback.
    A_fb = [1.0 0.0; 0.0 0.0; 0.0 0.0]
    b_fb = [1.0, 2.0, 3.0]
    for sa in (nothing, LinearSolveAdjoint(linsolve = KrylovJL_LSMR()))
        function twicefallback(A, b)
            k = sa === nothing ?
                init(LinearProblem(copy(A), copy(b)); verbose = false) :
                init(LinearProblem(copy(A), copy(b)); verbose = false, sensealg = sa)
            s = solve!(k).u[1]
            k.A = 2 .* A
            solve!(k)
            return s
        end
        _, (_, dA_fb, db_fb) = Mooncake.value_and_gradient!!(
            prepare_gradient_cache(twicefallback, copy(A_fb), copy(b_fb)),
            twicefallback, copy(A_fb), copy(b_fb)
        )
        @test dA_fb ≈ [-1.0 0.0; 2.0 0.0; 3.0 0.0]
        @test db_fb ≈ [1.0, 0.0, 0.0]
    end

    for alg in (QRFactorization(), SVDFactorization())
        A_rep = [1.0 0.0; 0.0 1.0; 0.5 0.0]
        b_rep = [1.0, 2.0, 3.0]
        function replace_A(A, b)
            k = init(LinearProblem(copy(A), copy(b)), alg)
            s = sum(solve!(k).u)
            k.A = 2 .* A
            solve!(k)
            return s
        end
        ref_A = ForwardDiff.gradient(X -> sum(X \ b_rep), A_rep)
        ref_b = ForwardDiff.gradient(y -> sum(A_rep \ y), b_rep)
        _, (_, dA_rep, db_rep) = Mooncake.value_and_gradient!!(
            prepare_gradient_cache(replace_A, copy(A_rep), copy(b_rep)),
            replace_A, copy(A_rep), copy(b_rep)
        )
        @test dA_rep ≈ ref_A rtol = 1.0e-8
        @test db_rep ≈ ref_b rtol = 1.0e-8
    end

    # Normal factorizations reuse factor buffers or multiply by `A` in the adjoint.
    A_n = [1.0; 0.0;;]
    b_n = [0.0, 1.0]
    function replace_normal(A, b)
        k = init(LinearProblem(copy(A), copy(b)), NormalCholeskyFactorization())
        s = solve!(k).u[1]
        k.A = 2 .* A
        solve!(k)
        return s
    end
    _, (_, dA_nc, db_nc) = Mooncake.value_and_gradient!!(
        prepare_gradient_cache(replace_normal, copy(A_n), copy(b_n)),
        replace_normal, copy(A_n), copy(b_n)
    )
    @test dA_nc ≈ [0.0; 1.0;;]
    @test db_nc ≈ [1.0, 0.0]

    function mutate_normal_bk(A, b)
        k = init(LinearProblem(copy(A), copy(b)), NormalBunchKaufmanFactorization())
        s = solve!(k).u[1]
        k.A .= 2 .* A
        k.isfresh = true
        solve!(k)
        return s
    end
    _, (_, dA_bk, db_bk) = Mooncake.value_and_gradient!!(
        prepare_gradient_cache(mutate_normal_bk, copy(A_n), copy(b_n)),
        mutate_normal_bk, copy(A_n), copy(b_n)
    )
    @test dA_bk ≈ [0.0; 1.0;;]
    @test db_bk ≈ [1.0, 0.0]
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
    _, db = grad(once_cache, Asing, c1)
    _, db_ref = grad(once_solve, Asing, c1)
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
    _, db1, db2 = grad(twice_cache, Asing, c1, c2)
    _, db1_ref, db2_ref = grad(twice_solve, Asing, c1, c2)
    @test relerr(db1, db1_ref) < 1.0e-10
    @test relerr(db2, db2_ref) < 1.0e-10
end

# Partial pivoting grows this Wilkinson-type matrix by 1.9^59, so LU overflows where QR
# does not, and this full-rank matrix (condition number 2e9) reaches the QR fallback.
function wilkinson_fallback_case()
    n = 60
    A = Matrix{Float64}(I, n, n)
    for i in 1:n, j in 1:(i - 1)
        A[i, j] = -0.9
    end
    A[:, n] .= 1.0e-8
    b = 1.0e295 * sin.(1:n)
    w = 1.0e-10 * cos.(1:n)
    λ = big.(A)' \ big.(w)
    return A, b, w, -λ * (big.(A) \ big.(b))', λ
end

# Replacing `cache.A` and solving again must not change the pullback of the first solve.
@testset "Matrix replaced after a solve that fell back to QR (n = $(length(b)))" for (A, b, w, dA_ref, db_ref) in (
        ([1.0 0.0; 0.0 0.0], [1.0, 0.0], [1.0, 0.0], [-1.0 0.0; 0.0 0.0], [1.0, 0.0]),
        wilkinson_fallback_case(),
    )
    primal_cache = init(LinearProblem(copy(A), copy(b)); verbose = false)
    @test LinearSolve.SciMLBase.successful_retcode(solve!(primal_cache))
    @test primal_cache.cacheval.fell_back_to_qr

    function two_solves(A, b)
        cache = init(LinearProblem(copy(A), copy(b)); verbose = false)
        s1 = dot(w, solve!(cache).u)
        cache.A = 2 .* A
        solve!(cache)
        return s1
    end
    grad_cache = prepare_gradient_cache(two_solves, copy(A), copy(b))
    _, (_, dA, db) = Mooncake.value_and_gradient!!(grad_cache, two_solves, copy(A), copy(b))
    @test norm(dA - dA_ref) / norm(dA_ref) < 1.0e-12
    @test norm(db - db_ref) / norm(db_ref) < 1.0e-12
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

# A structured or sparse `A` has a field-wise Mooncake tangent, so the gradient is
# checked against finite differences of the stored entries only.
@testset "Structured and sparse A" begin
    n = 4
    D = [0.3 * sin(i + 2j) for i in 1:n, j in 1:n] + 6I
    b = [1.0, 2, 3, 4]
    S = sparse(D .* [abs(i - j) <= 1 || (i, j) == (1, n) for i in 1:n, j in 1:n])
    cases = (
        "Symmetric, upper" => (M -> Symmetric(M, :U), D, A -> A.data),
        "Symmetric, lower" => (M -> Symmetric(M, :L), D, A -> A.data),
        "Hermitian, upper" => (M -> Hermitian(M, :U), D, A -> A.data),
        "UpperTriangular" => (M -> UpperTriangular(M), D, A -> A.data),
        "LowerTriangular" => (M -> LowerTriangular(M), D, A -> A.data),
        "Diagonal" => (v -> Diagonal(v), diag(D), A -> A.diag),
        "Tridiagonal" => (
            v -> Tridiagonal(v[1:(n - 1)], v[n:(2n - 1)], v[(2n):(3n - 2)]),
            [diag(D, -1); diag(D); diag(D, 1)], A -> [A.dl; A.d; A.du],
        ),
        "SparseMatrixCSC" => (
            v -> SparseMatrixCSC(n, n, S.colptr, S.rowval, v), copy(S.nzval),
            A -> A.nzval,
        ),
    )
    @testset "$name, $(nameof(typeof(alg)))" for (name, (ctor, x0, stored)) in cases,
            alg in (LUFactorization(), KrylovJL_GMRES())

        f(A, b) = sum(abs2, solve(LinearProblem(A, copy(b)), alg).u)
        A = ctor(copy(x0))
        cache = Mooncake.prepare_gradient_cache(f, A, copy(b))
        _, grad = Mooncake.value_and_gradient!!(cache, f, A, copy(b))
        @test stored(grad[2].fields) ≈
            FiniteDiff.finite_difference_gradient(x -> f(ctor(x), b), copy(x0)) rtol = 1.0e-5
        @test grad[3] ≈ FiniteDiff.finite_difference_gradient(x -> f(A, x), copy(b)) rtol = 1.0e-5
    end

    @testset "default algorithm, $name" for name in (
            "Symmetric, upper", "Symmetric, lower", "Hermitian, upper", "Tridiagonal",
            "SparseMatrixCSC",
        )
        ctor, x0, stored = Dict(cases)[name]
        f(A, b) = sum(abs2, solve(LinearProblem(A, copy(b)); reltol = 1.0e-10).u)
        A = ctor(copy(x0))
        cache = Mooncake.prepare_gradient_cache(f, A, copy(b))
        _, grad = Mooncake.value_and_gradient!!(cache, f, A, copy(b))
        @test stored(grad[2].fields) ≈
            FiniteDiff.finite_difference_gradient(x -> f(ctor(x), b), copy(x0)) rtol = 1.0e-5
    end
end

@testset "ChainRules structured solve pullback" begin
    ext = Base.get_extension(LinearSolve, :LinearSolveMooncakeExt)
    A = sparse([3.0 0.0; 1.0 2.0])
    b = [2.0, 1.0]
    prob, constructor_pullback = CRC.rrule(LinearProblem, A, b, SciMLBase.NullParameters())
    u = Matrix(A) \ b
    @test ext._solve_structured(prob, LUFactorization()).u ≈ u
    sol, solve_pullback = CRC.rrule(ext._solve_structured, prob, LUFactorization())
    @test sol.u ≈ u
    du = [1.0, 2.0]
    _, dprob, _ = solve_pullback(du)
    _, dA, db, _ = constructor_pullback(dprob)
    λ = Matrix(A)' \ du
    @test dA ≈ -λ * u'
    @test db ≈ λ
end

@testset "Mooncake sparse solve dispatch with a stored zero" begin
    A = sparse([1, 2, 1, 2], [1, 1, 2, 2], [3.0, 1.0, 0.0, 2.0])
    b = [2.0, 1.0]
    du = [2.0, 1.0]
    u = Matrix(A) \ b
    λ = Matrix(A)' \ du
    dA = -λ * u'

    default_loss(A, b) = dot(du, solve(LinearProblem(A, b), nothing).u)
    explicit_loss(A, b) = dot(du, solve(LinearProblem(A, b), LUFactorization(); reltol = 1.0e-10).u)
    for loss in (default_loss, explicit_loss)
        cache = Mooncake.prepare_gradient_cache(loss, A, b)
        value, grad = Mooncake.value_and_gradient!!(cache, loss, A, b)
        @test value ≈ dot(du, u)
        @test grad[2].fields.nzval ≈ vec(dA)
        @test grad[3] ≈ λ
    end
end

@testset "LinearProblem with immutable storage" begin
    b = [1.0, 2.0]
    diagonal_loss(d) = sum(LinearProblem(Diagonal(SVector{2}(d)), b).A.diag)
    triangular_loss(A) = LinearProblem(UpperTriangular(SMatrix{2, 2}(A)), b).A[1, 2]
    rhs_loss(b) = sum(LinearProblem(Diagonal([2.0, 3.0]), SVector{2}(b)).b)
    for (loss, x, expected) in (
            (diagonal_loss, [2.0, 3.0], [1.0, 1.0]),
            (triangular_loss, [2.0 1.0; 0.0 3.0], [0.0 1.0; 0.0 0.0]),
            (rhs_loss, b, [1.0, 1.0]),
        )
        cache = Mooncake.prepare_gradient_cache(loss, x)
        _, grad = Mooncake.value_and_gradient!!(cache, loss, x)
        @test grad[2] == expected
    end
end

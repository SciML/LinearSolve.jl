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

# https://github.com/SciML/LinearSolve.jl/issues/1533
function matrix_rhs_solve(A, B, W, alg)
    return real(sum(conj.(W) .* solve(LinearProblem(A, B), alg).u))
end
function matrix_rhs_solve!(A, B, W, alg)
    cache = init(LinearProblem(A, B), alg)
    return real(sum(conj.(W) .* solve!(cache).u))
end

@testset "matrix right-hand side gradients, $T with $k columns" for T in (
            Float64, ComplexF64,
        ), k in (1, 2, 4)
    rng = StableRNG(1533)
    M = rand(rng, T, 4, 4) + 4I
    B = rand(rng, T, 4, k)
    W = rand(rng, T, 4, k)
    @testset "$(nameof(typeof(alg)))" for (alg, A) in (
            (LUFactorization(), M), (QRFactorization(), M),
            (CholeskyFactorization(), Matrix(Hermitian(M' * M))), (nothing, M),
        )
        dB = A' \ W
        dA = -dB * (A \ B)'
        # Mooncake cannot compile `init` with `CholeskyFactorization` under
        # `--check-bounds=yes`, for a vector right-hand side too.
        fs = alg isa CholeskyFactorization ? (matrix_rhs_solve,) :
            (matrix_rhs_solve, matrix_rhs_solve!)
        @testset "$f" for f in fs
            rule = prepare_gradient_cache(f, copy(A), copy(B), W, alg)
            _, grad = Mooncake.value_and_gradient!!(rule, f, copy(A), copy(B), W, alg)
            @test grad[2] ≈ dA
            @test grad[3] ≈ dB
        end
    end
end

@testset "matrix right-hand side gradients, real A and complex B" begin
    rng = StableRNG(1533)
    M = rand(rng, 4, 4) + 4I
    B = rand(rng, ComplexF64, 4, 2)
    W = rand(rng, ComplexF64, 4, 2)
    @testset "$(nameof(typeof(alg))), $f" for alg in (LUFactorization(), nothing),
            f in (matrix_rhs_solve, matrix_rhs_solve!)
        dB = M' \ W
        rule = prepare_gradient_cache(f, copy(M), copy(B), W, alg)
        _, grad = Mooncake.value_and_gradient!!(rule, f, copy(M), copy(B), W, alg)
        @test grad[2] ≈ real(-dB * (M \ B)')
        @test grad[3] ≈ dB
    end

    _, pullback = CRC.rrule(solve, LinearProblem(copy(M), copy(B)), LUFactorization())
    ∂A = pullback((u = W,))[2].A
    @test eltype(∂A) <: Real
    @test ∂A ≈ real(-(M' \ W) * (M \ B)')
end

# The gradient of a non-square `A` needs a residual term that the rules do not have. A
# single column keeps the gradient of the vector right-hand side.
@testset "matrix right-hand side with a non-square A $(size_A)" for size_A in (
        (5, 3), (3, 5),
    )
    rng = StableRNG(1533)
    A = rand(rng, size_A...)
    B = rand(rng, size_A[1], 2)
    W = rand(rng, size_A[2], 2)
    alg = SVDFactorization()
    gradient(f, args...) = Mooncake.value_and_gradient!!(
        prepare_gradient_cache(f, map(copy, args[1:(end - 1)])..., args[end]), f,
        map(copy, args[1:(end - 1)])..., args[end]
    )[2]
    @test_throws ArgumentError gradient(matrix_rhs_solve, A, B, W, alg)

    one_column = gradient(matrix_rhs_solve, A, B[:, 1:1], W[:, 1:1], alg)
    vector = gradient(matrix_rhs_solve, A, B[:, 1], W[:, 1], alg)
    @test one_column[2] ≈ vector[2]
    @test vec(one_column[3]) ≈ vector[3]

end

# `SVDFactorization` and a pivoted `QRFactorization` solve a singular system with a
# pseudoinverse, whose derivative has more terms than the rule has.
@testset "matrix right-hand side with a rank-deficient A, $(nameof(typeof(alg)))" for alg in (
        SVDFactorization(), QRFactorization(ColumnNorm()),
    )
    A = [1.0 0.0; 0.0 0.0]
    B = [0.0 0.0 0.0; 1.0 0.0 0.0]
    W = [1.0 0.0 0.0; 0.0 0.0 0.0]
    # Preparing the cache already runs the pullback once.
    @test_throws ArgumentError begin
        rule = prepare_gradient_cache(matrix_rhs_solve, copy(A), copy(B), W, alg)
        Mooncake.value_and_gradient!!(rule, matrix_rhs_solve, copy(A), copy(B), W, alg)
    end
end

# A complex cotangent does not fit a real `A`, and its real part would be an incomplete
# gradient. `NormalCholeskyFactorization` is used because `QRFactorization` and
# `SVDFactorization` do not solve a real non-square system for a complex right-hand side.
@testset "non-square real A with a single complex column" begin
    rng = StableRNG(1533)
    A = rand(rng, 5, 3)
    B = rand(rng, ComplexF64, 5, 1)
    W = rand(rng, 3, 1)
    alg = NormalCholeskyFactorization()
    rule = prepare_gradient_cache(matrix_rhs_solve, copy(A), copy(B), W, alg)
    @test_throws InexactError Mooncake.value_and_gradient!!(
        rule, matrix_rhs_solve, copy(A), copy(B), W, alg
    )
end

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

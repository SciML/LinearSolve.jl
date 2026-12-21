using LinearSolve, LinearAlgebra, Test, ForwardDiff, ReverseDiff

function loss_lu(p, alg, alias_A)
    A = reshape([p[1], p[2], p[3], p[4]], 2, 2)
    alias = LinearAliasSpecifier(; alias_A)
    return sum(solve(LinearProblem(A, [p[1], p[4]]), alg; alias).u)
end

function loss_passthrough(p, alg, alias_A)
    u0 = eltype(p).([1.0, 2.0])
    A = reshape([p[1], p[2], p[3], p[4]], 2, 2)
    b = [p[1] * u0[1], p[4] * u0[2]]
    return sum(solve(LinearProblem(A, b), alg; alias = LinearAliasSpecifier(; alias_A)).u)
end

function loss_default_n(p, n)
    A = reshape([p[k] for k in 1:(n * n)], n, n)
    return sum(solve(LinearProblem(A, [p[k] for k in 1:n])).u)
end

@testset "ReverseDiff LU cache matches ForwardDiff" begin
    p0 = [3.0, 0.5, 0.2, 4.0]
    algs = (
        LUFactorization(),
        nothing,
        LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization),
    )
    for alg in algs, alias_A in (false, true)
        g_fd = ForwardDiff.gradient(p -> loss_lu(p, alg, alias_A), p0)
        g_rd = ReverseDiff.gradient(p -> loss_lu(p, alg, alias_A), p0)
        @test isapprox(g_rd, g_fd; rtol = 1.0e-8, atol = 1.0e-10)
        g_fd = ForwardDiff.gradient(p -> loss_passthrough(p, alg, alias_A), p0)
        g_rd = ReverseDiff.gradient(p -> loss_passthrough(p, alg, alias_A), p0)
        @test isapprox(g_rd, g_fd; rtol = 1.0e-8, atol = 1.0e-10)
    end

    # Larger dense problem so the default algorithm selects LU (not GenericLU).
    n = 12
    pb = vec(Matrix(20.0 * I, n, n) .+ 0.1 .* reshape(1:(n * n), n, n) ./ (n * n))
    g_fd = ForwardDiff.gradient(p -> loss_default_n(p, n), pb)
    g_rd = ReverseDiff.gradient(p -> loss_default_n(p, n), pb)
    @test isapprox(g_rd, g_fd; rtol = 1.0e-8, atol = 1.0e-10)
end

function cached_loss(p, n, alg, alias_A)
    A = reshape([p[i] for i in 1:(n * n)], n, n)
    b = [p[i] for i in 1:n]
    cache = init(LinearProblem(A, b), alg; alias = LinearAliasSpecifier(; alias_A))
    first = sum(solve!(cache).u)
    cache.b = 2 .* b
    return first + sum(solve!(cache).u)
end

@testset "ReverseDiff cached LU" begin
    forced_lu = LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization)
    for n in (2, 12)
        p = n == 2 ? [0.4, 3.0, 2.5, -1.5] :
            vec(Matrix(20.0 * I, n, n) .+ 0.1 .* reshape(1:(n * n), n, n) ./ (n * n))
        A = reshape(p, n, n)
        b = p[1:n]
        x = A \ b
        expected = [
            begin
                dA = reshape([i == j ? 1.0 : 0.0 for i in eachindex(p)], n, n)
                db = [i == j ? 1.0 : 0.0 for i in 1:n]
                3 * sum(A \ (db - dA * x))
            end for j in eachindex(p)
        ]
        algorithms = n == 2 ? (LUFactorization(), forced_lu) : (nothing,)
        for alg in algorithms, alias_A in (false, true)
            @test ReverseDiff.gradient(q -> cached_loss(q, n, alg, alias_A), p) ≈
                expected rtol = 1.0e-10 atol = 1.0e-12
        end
    end
end

@testset "ReverseDiff structured LU" begin
    forced_lu = LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization)
    for (wrapper, alg) in (
            (Hermitian, LUFactorization()),
            (Tridiagonal, LUFactorization()),
            (Tridiagonal, forced_lu),
        )
        loss = function (p)
            A = wrapper(reshape([p[i] for i in 1:4], 2, 2))
            cache = init(
                LinearProblem(A, [p[1], p[4]]), alg;
                alias = LinearAliasSpecifier(; alias_A = false)
            )
            return sum(solve!(cache).u)
        end
        p = [3.0, 0.5, 0.2, 4.0]
        A = Matrix(wrapper(reshape(p, 2, 2)))
        x = A \ [p[1], p[4]]
        expected = [
            begin
                basis = [i == j ? 1.0 : 0.0 for i in 1:4]
                dA = Matrix(wrapper(reshape(basis, 2, 2)))
                db = [j == 1 ? 1.0 : 0.0, j == 4 ? 1.0 : 0.0]
                sum(A \ (db - dA * x))
            end for j in 1:4
        ]
        @test ReverseDiff.gradient(loss, p) ≈ expected
    end
end

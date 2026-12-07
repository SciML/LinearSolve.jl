using LinearAlgebra, LinearSolve, Random
using Test
using RecursiveFactorization
using StaticArrays

# `ButterflyFactorization` randomizes the matrix before factorizing, drawing from the
# global RNG, and the right hand sides below are random too, so seed for reproducibility.
Random.seed!(0x0b0776e5)

# The residual itself scales with `norm(A) * norm(x)`, which grows with `n` and with the
# conditioning of `A`, so an absolute bound on it is not a stable claim about the solver.
# The Wilkinson set below asserted `norm(A * x - b) <= 1e-9` and sat only ~200x under it,
# close enough to fail intermittently on CI. What a backward stable factorization actually
# bounds is the normwise backward error, so assert that.
backward_error(A, x, b) = norm(A * x .- b) / (norm(A) * norm(x) + norm(b))

@testset "Random Matrices" begin
    for i in 490:510
        A = rand(i, i)
        b = rand(i)
        prob = LinearProblem(A, b)
        x = solve(prob, ButterflyFactorization())
        @test backward_error(A, x, b) <= 1.0e-8
    end
end

@testset "Cached adjoint solve" begin
    n = 16
    A = rand(n, n)
    b = rand(n)
    cache = init(LinearProblem(A, b), ButterflyFactorization())
    @test LinearSolve._can_reuse_cache_factorization(cache.alg, cache.cacheval)
    solve!(cache)
    adjoint_rhs = rand(n)
    adjoint_solution = LinearSolve._adjoint_factorization_solve(
        cache.alg, cache.cacheval, cache.A, adjoint_rhs
    )
    @test adjoint(A) * adjoint_solution ≈ adjoint_rhs
end

# `n = 8` is a multiple of 4, which the butterfly workspace takes without padding.
# The other sizes are padded to 8.
@testset "Cache reuse: n = $n" for n in (8, 5, 6, 7)
    A1 = rand(n, n) + n * I
    A2 = rand(n, n) + n * I
    b1 = rand(n)
    b2 = rand(n)
    cache = init(LinearProblem(A1, b1), ButterflyFactorization())
    sol = solve!(cache)
    @test sol.u ≈ A1 \ b1
    @test cache.u == sol.u
    @test cache.b == b1
    # a new `b`, same factorization
    cache.b = b2
    @test solve!(cache).u ≈ A1 \ b2
    # a new `A`
    cache.A = A2
    @test solve!(cache).u ≈ A2 \ b2
    # the same array again, refilled in place
    copyto!(cache.A, A1)
    cache.A = cache.A
    @test solve!(cache).u ≈ A1 \ b2
end

# The workspace factorizes its own copy of `A`.
@testset "A is not overwritten: n = $n, alias_A = $alias_A" for n in (8, 6),
        alias_A in (nothing, false, true)

    A1 = rand(n, n) + n * I
    A2 = rand(n, n) + n * I
    b = rand(n)
    A = copy(A1)
    cache = init(
        LinearProblem(A, b), ButterflyFactorization();
        alias = LinearAliasSpecifier(; alias_A)
    )
    @test solve!(cache).u ≈ A1 \ b
    @test A == A1
    A = copy(A2)
    cache.A = A
    @test solve!(cache).u ≈ A2 \ b
    @test A == A2
end

@testset "init does not copy A" begin
    A = rand(8, 8) + 8I
    @test init(LinearProblem(A, rand(8)), ButterflyFactorization()).A === A
end

@testset "Default aliasing for a matrix view" begin
    parent = 2 * Matrix{Float64}(I, 8, 8)
    A = @view parent[1:6, 1:6]
    cache = init(LinearProblem(A, ones(6)), ButterflyFactorization())
    @test solve!(cache).u ≈ fill(0.5, 6)
    @test cache.A isa Matrix{Float64}
    cache.A = 4 * Matrix{Float64}(I, 6, 6)
    @test solve!(cache).u ≈ fill(0.25, 6)
end

@testset "Solution destination shares caller storage: $input" for input in (:A, :b)
    A = fill(2.0, 1, 1)
    b = [1.0]
    u0 = input === :A ? vec(A) : b
    cache = init(
        LinearProblem(A, b; u0), ButterflyFactorization();
        alias = LinearAliasSpecifier(alias_A = false, alias_b = false)
    )
    for adjoint in (false, false, true)
        @test solve!(cache; adjoint).u ≈ [0.5]
        @test A == fill(2.0, 1, 1)
        @test b == [1.0]
    end
end

@testset "Replacement destination shares cached storage: $input, adjoint = $adjoint" for
    input in (:A, :b), adjoint in (false, true)

    A = fill(2.0, 1, 1)
    b = [1.0]
    cache = init(LinearProblem(A, b), ButterflyFactorization())
    solve!(cache)
    cache.u = input === :A ? vec(cache.A) : cache.b
    @test solve!(cache; adjoint).u ≈ [0.5]
    @test cache.A == fill(2.0, 1, 1)
    @test cache.b == [1.0]
end

@testset "Solution destination shares diagonal storage" begin
    diagonal = [2.0]
    cache = init(
        LinearProblem(Diagonal(diagonal), [1.0]; u0 = diagonal), ButterflyFactorization();
        alias = LinearAliasSpecifier(alias_A = false)
    )
    for adjoint in (false, true)
        @test solve!(cache; adjoint).u ≈ [0.5]
        @test diagonal == [2.0]
    end
    for adjoint in (false, true)
        cache.u = parent(cache.A)
        @test solve!(cache; adjoint).u ≈ [0.5]
        @test parent(cache.A) == [2.0]
    end
end

@testset "Padding as in RecursiveFactorization: n = $n" for n in (5, 6, 7)
    pad! = Base.get_extension(LinearSolve, :LinearSolveRecursiveFactorizationExt).pad!
    A = rand(n, n)
    expected = Matrix{Float64}(I, 8, 8)
    expected[1:n, 1:n] .= A
    @test pad!(rand(8, 8), A) == expected
end

@testset "Solution destination" begin
    A = 1.0e-40 * Matrix{Float64}(I, 8, 8)
    sol = solve(LinearProblem(A, ones(Float32, 8)), ButterflyFactorization())
    @test sol.u ≈ fill(1.0e40, 8)
    cache = init(LinearProblem(A, ones(Float32, 8)), ButterflyFactorization())
    for adjoint in (false, true)
        u = solve!(cache; adjoint).u
        @test u === cache.u
        @test all(isfinite, u)
        @test u ≈ fill(1.0e40, 8)
    end

    cache = init(LinearProblem(Matrix{Float64}(I, 8, 8), ones(8)), ButterflyFactorization())
    solve!(cache)
    reinit!(cache; A = Matrix{Float64}(I, 12, 12), b = ones(12))
    @test solve!(cache).u ≈ ones(12)

    prob = LinearProblem(Matrix{Float64}(I, 8, 8), ones(8); u0 = zero(SVector{8, Float64}))
    @test solve(prob, ButterflyFactorization()).u ≈ ones(8)
end

@testset "Public solves after resize: n = $n to $m" for (n, m) in ((6, 8), (8, 6))
    cache = init(LinearProblem(2 * Matrix{Float64}(I, n, n), ones(n)), ButterflyFactorization())
    solve!(cache)
    A = 4 * Matrix{Float64}(I, m, m)
    A[1, 2] = 1
    b = ones(m)
    reinit!(cache; A, b)
    u = solve!(cache).u
    @test u === cache.u
    @test length(u) == m
    @test u ≈ A \ b
    u = solve!(cache; adjoint = true).u
    @test u === cache.u
    @test length(u) == m
    @test u ≈ A' \ b
end

# `n = 102` is padded to 104. A new workspace would allocate several matrices.
@testset "Refactorization allocates no matrix: n = $n" for n in (100, 102)
    A1 = rand(n, n) + n * I
    A2 = rand(n, n) + n * I
    b = rand(n)
    cache = init(LinearProblem(A1, b), ButterflyFactorization())
    solve!(cache)
    refactorize!(cache, A) = (cache.A = A; solve!(cache))
    @test refactorize!(cache, A2).u ≈ A2 \ b
    @test @allocated(refactorize!(cache, A1)) < sizeof(A1)
end

# 5, 6 and 8 share a workspace of size 8. 3 and 12 need another one.
@testset "A new size: n = $n to $m" for (n, m) in ((5, 6), (6, 8), (8, 12), (8, 3))
    cache = init(LinearProblem(rand(n, n) + n * I, rand(n)), ButterflyFactorization())
    solve!(cache)
    A = rand(m, m) + m * I
    b = rand(m)
    reinit!(cache; A, b, u = zeros(m))
    @test solve!(cache).u ≈ A \ b
    y = LinearSolve._adjoint_factorization_solve(cache.alg, cache.cacheval, cache.A, b)
    @test y ≈ A' \ b
end

# `n = 6` is padded. The padding of `b` is mixed into the solution by the transform.
@testset "Padding of b" begin
    n = 6
    A = rand(n, n) + n * I
    b = 1.0e-12 * rand(n)
    cache = init(LinearProblem(A, b), ButterflyFactorization())
    @test solve!(cache).u ≈ A \ b
    # a large solution in between
    cache.b = 1.0e30 * rand(n)
    solve!(cache)
    cache.b = b
    @test solve!(cache).u ≈ A \ b
end

@testset "Float32: n = $n" for n in (8, 6)
    A = rand(Float32, n, n) + n * I
    b = rand(Float32, n)
    sol = solve(LinearProblem(A, b), ButterflyFactorization())
    @test sol.u isa Vector{Float32}
    @test sol.u ≈ A \ b
end

function wilkinson(N)
    A = zeros(N, N)
    A[1:(N + 1):(N * N)] .= 1
    A[:, end] .= 1
    for n in 1:(N - 1)
        for r in (n + 1):N
            @inbounds A[r, n] = -1
        end
    end
    return A
end

@testset "Wilkinson" begin
    for i in 790:810
        A = wilkinson(i)
        b = rand(i)
        prob = LinearProblem(A, b)
        x = solve(prob, ButterflyFactorization())
        @test backward_error(A, x, b) <= 1.0e-11
    end
end

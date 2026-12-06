using LinearSolve, LinearAlgebra, SparseArrays, Zygote, Random, Test
using BandedMatrices, StaticArrays

@testset "QR adjoints for sparse and wide matrices" begin
    rng = MersenneTwister(1362)
    for T in (Float64, ComplexF64), (m, n) in ((6, 6), (9, 4), (4, 9)),
            sparse_input in (false, true)
        A = randn(rng, T, m, n)
        sparse_input && (A = sparse(A))
        b = randn(rng, T, m)
        dy = randn(rng, T, n)
        algorithms = !sparse_input && m < n ? (QRFactorization(ColumnNorm()),) :
            (QRFactorization(), QRFactorization(ColumnNorm()))
        for alg in algorithms
            cache = init(LinearProblem(copy(A), copy(b)), alg)
            forward = copy(solve!(cache).u)
            F = sparse_input ? qr(A) : qr(copy(A), ColumnNorm())
            @test forward ≈ F \ b
            # Applying the forward map to a basis independently determines its adjoint,
            # including SPQR's choice of basic variables for a wide matrix.
            forward_map = F \ Matrix{T}(I, m, m)
            expected = forward_map' * dy
            @test LinearSolve._adjoint_solve(cache, dy) ≈ expected
            @test LinearSolve._adjoint_solve(cache, hcat(dy, 2dy)) ≈
                hcat(expected, 2expected)
            @test solve!(cache).u == forward
            db, = Zygote.gradient(
                y -> real(dot(dy, solve(LinearProblem(copy(A), y), alg).u)), b
            )
            @test db ≈ expected
            if m == n
                cache.b = copy(dy)
                @test solve!(cache; adjoint = true).u ≈ expected
            end
        end
    end

    for (m, n, sparse_input) in ((4, 9, false), (1001, 12, true))
        A = randn(rng, m, n)
        sparse_input && (A = sparse(A))
        b = randn(rng, m)
        dy = randn(rng, n)
        cache = init(LinearProblem(copy(A), copy(b)))
        forward = copy(solve!(cache).u)
        @test forward ≈ A \ b
        db, = Zygote.gradient(y -> dot(dy, solve(LinearProblem(copy(A), y)).u), b)
        @test db ≈ pinv(Matrix(A))' * dy
        @test LinearSolve._adjoint_solve(cache, hcat(dy, 2dy)) ≈
            pinv(Matrix(A))' * hcat(dy, 2dy)
        @test solve!(cache).u == forward
    end
end

@testset "Wide QR adjoint truncates the rank the forward solve does" begin
    dy = [0.0, 1.0, 1.0]
    for alg in (QRFactorization(ColumnNorm()), nothing), (ε, expected) in (
                (3.5e-16, [0.0, 0.0]), (3.5e-10, [0.0, 1 / 3.5e-10]),
            )
        A = [1.0 0 0; 0 ε ε]
        cache = init(LinearProblem(copy(A), ones(2)), alg)
        solve!(cache)
        @test LinearSolve._adjoint_solve(cache, dy) ≈ expected
        @test LinearSolve._adjoint_solve(cache, [dy [2.0, 0, 0]]) ≈ [expected [2.0, 0]]
        db, = Zygote.gradient(b -> dot(dy, solve(LinearProblem(A, b), alg).u), ones(2))
        @test db ≈ expected
    end

    # A static right-hand side promotes the factors, which keeps the small direction.
    A = Float32[1 0 0; 0 3.5f-8 3.5f-8]
    alg = QRFactorization(ColumnNorm())
    db, = Zygote.gradient(b -> dot(dy, solve(LinearProblem(A, b), alg).u), SVector(0.0, 1.0))
    @test db ≈ [0, 1 / 3.5e-8] rtol = 1.0e-6

    for alg in (QRFactorization(ColumnNorm()), nothing)
        prob(b) = LinearProblem(copy(A), b; u0 = zeros(Float32, 3))
        b = [1.0, 2.0]
        cache = init(prob(b), alg)
        @test solve!(cache).u == Float32[1, 0, 0]
        cache.b = dy
        @test iszero(solve!(cache; adjoint = true).u)
        _, pullback = Zygote.pullback(solve, prob(b), alg)
        dprob, _ = pullback((; u = dy))
        @test iszero(dprob.b)
    end

    cache = init(LinearProblem(zeros(0, 3), zeros(0)), alg)
    solve!(cache)
    @test LinearSolve._adjoint_solve(cache, dy) == zeros(0)
end

@testset "Matrix cotangent of rectangular QR solves" begin
    for alg in (QRFactorization(ColumnNorm()), nothing)
        dA, = Zygote.gradient(
            A -> solve(LinearProblem(A, [1.0, 0.0]), alg).u[3], [1.0 0 0; 0 1 0]
        )
        @test dA ≈ [0 0 1; 0 0 0]
    end

    rng = MersenneTwister(1394)
    rank_deficient = randn(rng, 3, 2) * randn(rng, 2, 6)
    for (A, sparse_input) in (
            (randn(rng, 4, 9), false), (rank_deficient, false),
            (randn(rng, ComplexF64, 4, 9), false),
            (Matrix(sprandn(rng, 12, 5, 0.3) + sparse(1.0I, 12, 5)), true),
            (Matrix(sprandn(rng, 5, 12, 0.3) + sparse(1.0I, 5, 12)), true),
        )
        m, n = size(A)
        convert_A = sparse_input ? sparse : identity
        b, dy = randn(rng, eltype(A), m), randn(rng, eltype(A), n)
        alg = QRFactorization(ColumnNorm())
        loss(A) = real(dot(dy, solve(LinearProblem(A, b), alg).u))
        dA, = Zygote.gradient(loss, convert_A(A))
        # Scaling by invertible matrices keeps the rank of a dense `A`, and the mask keeps
        # the sparsity pattern of a sparse one.
        M, N = randn(rng, eltype(A), m, m), randn(rng, eltype(A), n, n)
        dir = sparse_input ? (M * A) .* .!iszero.(A) : M * A + A * N
        perturb(h) = sparse_input ? sparse(A + h * dir) : (I + h * M) * A * (I + h * N)
        h = 1.0e-6
        reference = (loss(perturb(h)) - loss(perturb(-h))) / 2h
        @test real(dot(dA, dir)) ≈ reference rtol = 1.0e-5
    end

    A = sparse([1.0 0; 1 0])
    direction = sparse([1.0 0; 0 0])
    square_loss(A) = solve(LinearProblem(A, [1.0, 0.0]), QRFactorization()).u[1]
    dA, = Zygote.gradient(square_loss, A)
    h = 1.0e-5
    reference = (square_loss(A + h * direction) - square_loss(A - h * direction)) / 2h
    @test dot(dA, direction) ≈ reference atol = 1.0e-9
end

@testset "Public adjoint solve of a rectangular system" begin
    for (A, alg) in (
            ([1.0 0 0; 0 2 0], QRFactorization(ColumnNorm())),
            (sparse([1.0 0; 0 2; 1 1]), QRFactorization()),
            (sparse([1.0 1.0]), QRFactorization()),
        )
        m, n = size(A)
        b = collect(1.0:m)
        cache = init(LinearProblem(copy(A), copy(b)), alg)
        forward = copy(solve!(cache).u)
        c = collect(1.0:n)
        cache.b = copy(c)
        F = A isa Matrix ? qr(A, ColumnNorm()) : qr(A)
        @test solve!(cache; adjoint = true).u ≈ (F \ Matrix(1.0I, m, m))' * c
        @test cache.u == forward
        cache.b = copy(b)
        @test solve!(cache).u ≈ forward
    end
end

@testset "Tall pivoted QR adjoint truncates the forward rank" begin
    A = [1.0 0; 0 2.0e-16; 0 0]
    alg = QRFactorization(ColumnNorm())
    cache = init(LinearProblem(A, [1.0, 2.0, 3.0]), alg)
    @test solve!(cache).u == [1, 0]
    cache.b = [0.0, 1.0]
    @test iszero(solve!(cache; adjoint = true).u)
    @test LinearSolve._adjoint_solve(cache, [0.0 2; 1 3]) == [0 2; 0 0; 0 0]
end

@testset "Wide out-of-place banded QR adjoint" begin
    A = BandedMatrix([1.0 0 0; 0 2 0], (0, 0))
    cache = init(LinearProblem(A, ones(2)), QRFactorization(false))
    solve!(cache)
    @test LinearSolve._adjoint_solve(cache, [3.0, 4.0, 5.0]) ≈ [3, 2]
    db, = Zygote.gradient(
        b -> dot([3.0, 4.0, 5.0], solve(LinearProblem(A, b), QRFactorization(false)).u),
        ones(2)
    )
    @test db ≈ [3, 2]
end

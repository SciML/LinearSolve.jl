using LinearSolve, LinearAlgebra, SparseArrays, StaticArrays, Zygote, Random, Test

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

@testset "Wide QR adjoint follows the forward rank cutoff" begin
    basis = Matrix{Float64}(I, 2, 2)
    seeds = [0.0 2.0; 1.0 0.0; 1.0 1.0]
    for alg in (QRFactorization(ColumnNorm()), nothing), δ in (3.5e-16, 5.0e-16)
        A = [1.0 0.0 0.0; 0.0 δ δ]
        b = [1.0, 2.0]
        forward_map = hcat((solve(LinearProblem(A, e), alg).u for e in eachcol(basis))...)
        expected = forward_map' * seeds
        γ = δ > 2eps(Float64) ? inv(δ) : 0.0
        @test expected[1, :] ≈ [0.0, 2.0]
        @test expected[2, :] ≈ [γ, γ / 2]

        cache = init(LinearProblem(A, b), alg)
        solve!(cache)
        seed = seeds[:, 1]
        @test LinearSolve._adjoint_solve(cache, seed) ≈ expected[:, 1]
        batched_adjoint = LinearSolve._adjoint_solve(cache, seeds)
        @test batched_adjoint[1, :] ≈ expected[1, :]
        @test batched_adjoint[2, :] ≈ expected[2, :]
        db, = Zygote.gradient(y -> dot(seed, solve(LinearProblem(A, y), alg).u), b)
        @test db ≈ expected[:, 1]

        cache.b = seed
        @test solve!(cache; adjoint = true).u ≈ expected[:, 1]
    end
end

@testset "Wide QR adjoint uses the precision of the forward solve" begin
    cases = (
        (Float16, 2 * nextfloat(Float16(0)), SVector(1.0f0, 1.0f0)),
        (Float32, 3.5f-8, SVector(0.0, 1.0)),
        (Float32, 1.5f-7, SVector{2, ComplexF32}(1 + im, 1 - im)),
        (Float64, 5.0e-16, [1.0, 1.0]),
    )
    for (T, δ, b) in cases
        @testset "$T / $(eltype(b))" begin
            A = T[1 0 0; 0 δ δ]
            F = qr!(copy(A), ColumnNorm())
            basis = Matrix{eltype(b)}(I, 2, 2)
            forward_map = hcat((F \ typeof(b)(e) for e in eachcol(basis))...)
            seed = eltype(b)[0, 1, 1]
            for alg in (QRFactorization(ColumnNorm()), nothing)
                @test solve(LinearProblem(A, b), alg).u ≈ F \ b
                loss(y) = real(dot(seed, solve(LinearProblem(A, y), alg).u))
                db, = Zygote.gradient(loss, b)
                @test db ≈ forward_map' * seed
            end
        end
    end
end

@testset "Wide QR with a static complex right-hand side" begin
    # The real and complex LAPACK rank estimates fall on opposite sides of the cutoff.
    A = Float32[1 0.15625 -0.125 0; 0 0.75 -0.15625 0; 0 0 3.6559177f-7 0]
    F = qr(A, ColumnNorm())
    basis = Matrix{ComplexF32}(I, 3, 3)
    forward_map = hcat((F \ SVector{3, ComplexF32}(e) for e in eachcol(basis))...)
    seed = ComplexF32[1 + im, -2 + im, 3 - im, 0]
    expected_adjoint = forward_map' * seed

    for alg in (QRFactorization(ColumnNorm()), nothing), scale in (1.0f0, 1.0f34)
        b = SVector{3, ComplexF32}(0, 0, scale * im)
        cache = init(LinearProblem(A, b), alg)
        result = solve!(cache)
        @test result.retcode == ReturnCode.Success
        @test all(isfinite, result.u)
        @test result.u ≈ F \ b
        @test LinearSolve._adjoint_solve(cache, seed) ≈ expected_adjoint
    end
end

@testset "Wide QR with a generic static right-hand side" begin
    A = [2.0 0.0 0.0; 0.0 1.0 1.0]
    b = SVector(big"2.0", big"2.0")
    expected = qr(A, ColumnNorm()) \ b
    for alg in (QRFactorization(ColumnNorm()), nothing)
        cache = init(LinearProblem(A, b; u0 = zeros(BigFloat, 3)), alg)
        @test solve!(cache).u ≈ expected
        # Backslash handles the generic RHS using the original factors.
        fact = isnothing(alg) ? cache.cacheval.QRFactorizationPivoted : cache.cacheval
        @test fact isa QRPivoted{Float64}
        seed = BigFloat[1, 1, 1]
        expected_adjoint = BigFloat[0.5, 1]
        # The cached factors are Float64 even when the seed promotes the solve.
        @test LinearSolve._adjoint_solve(cache, seed) ≈ expected_adjoint rtol = 10eps(Float64)
        @test only(Zygote.gradient(y -> dot(seed, solve(LinearProblem(A, y), alg).u), b)) ≈
            expected_adjoint rtol = 10eps(Float64)
    end
end

@testset "Wide QR tracks rank from the in-place workspace" begin
    for alg in (QRFactorization(ColumnNorm()), nothing), δ in (0.0, 1.0e-18)
        A = [1.0 0.0 0.0; 0.0 δ δ]
        cache = init(LinearProblem(A, [1 // 1, 2 // 1]; u0 = zeros(3)), alg)
        @test solve!(cache).u ≈ [1.0, 0.0, 0.0]
        fact = isnothing(alg) ? cache.cacheval.QRFactorizationPivoted : cache.cacheval
        @test fact isa LinearSolve._PivotedQRCache && fact.rank == 1
        for seed in ([0.0, 1.0, 1.0], BigFloat[0, 1, 1])
            @test LinearSolve._adjoint_solve(cache, seed) == zeros(2)
        end
        cache.b = [0 // 1, 1 // 1, 1 // 1]
        @test solve!(cache; adjoint = true).u == zeros(2)
    end
end

@testset "QR refactorization allocations" begin
    function refactor_and_solve!(cache, work, A)
        copyto!(work, A)
        cache.A = work
        solve!(cache)
        return nothing
    end
    function refactor_reference!(slot, x, work, A, b)
        copyto!(work, A)
        slot[] = qr!(work, ColumnNorm())
        if b isa SVector
            x .= slot[] \ b
        else
            ldiv!(x, slot[], b)
        end
        return nothing
    end
    function refactor_allocations(f, args...)
        f(args...)
        return (bytes = @allocated(f(args...)), count = @allocations(f(args...)))
    end
    rng = MersenneTwister(1461)
    for (m, n, T) in ((128, 128, Float32), (256, 128, Float32), (4, 8, Float64)),
            alg in (
                QRFactorization(ColumnNorm()),
                LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.QRFactorizationPivoted),
            )
        A = randn(rng, T, m, n)
        b = T === Float32 ? SVector{m, Float64}(randn(rng, m)) : randn(rng, m)
        work = copy(A)
        cache = init(LinearProblem(work, b), alg; alias = LinearAliasSpecifier(alias_A = true))
        slot = Ref(qr(A, ColumnNorm()))
        x = zeros(Float64, size(A, 2))

        # Match the merge base's refactorization and forward solve.
        reference = refactor_allocations(refactor_reference!, slot, x, copy(A), A, b)
        actual = refactor_allocations(refactor_and_solve!, cache, work, A)
        @test actual.bytes <= reference.bytes
        if m < n
            @test actual.count <= reference.count
        end
        @test cache.u ≈ x
    end
end

@testset "Wide QR refreshes promoted factors" begin
    A = Float32[1 0 0; 0 1 1]
    b = SVector(1.0, 2.0)
    for alg in (QRFactorization(ColumnNorm()), nothing)
        cache = init(LinearProblem(A, b), alg)
        qr_cache() = isnothing(alg) ? cache.cacheval.QRFactorizationPivoted : cache.cacheval
        @test qr_cache().effective === nothing
        @test solve!(cache).u ≈ [1.0, 1.0, 1.0]
        promoted = qr_cache().effective
        @test promoted isa QRPivoted{Float64}
        solve!(cache)
        @test qr_cache().effective === promoted

        cache.A = Float32[2 0 0; 0 1.0f-20 1.0f-20]
        @test solve!(cache).u ≈ [0.5, 0.0, 0.0]
        @test qr_cache().effective !== promoted
        @test LinearSolve._adjoint_solve(cache, [2.0, 1.0, 1.0]) ≈ [1.0, 0.0]
    end
end

@testset "Wide QR adjoint with zero rows" begin
    cache = init(LinearProblem(zeros(0, 3), Float64[]), QRFactorization(ColumnNorm()))
    @test solve!(cache).u == zeros(3)
    cache.b = ones(3)
    @test solve!(cache; adjoint = true).u == Float64[]
    @test LinearSolve._adjoint_solve(cache, ones(3, 2)) == zeros(0, 2)
end

@testset "Wide QR rejects undersized zero-row workspaces" begin
    for alg in (QRFactorization(ColumnNorm()), nothing), columns in (nothing, 0, 1)
        b = columns === nothing ? Float64[] : zeros(0, columns)
        u = columns === nothing ? zeros(2) : zeros(2, columns)
        @test_throws DimensionMismatch solve(LinearProblem(zeros(0, 3), b; u0 = u), alg)
    end
end

@testset "Wide QR adjoint after an empty forward batch" begin
    function empty_batch_allocations(cache)
        return @allocated for _ in 1:3
            solve!(cache)
        end
    end
    A = [1.0 0.0 0.0; 0.0 3.5e-16 3.5e-16]
    for alg in (QRFactorization(ColumnNorm()), nothing)
        cache = init(LinearProblem(A, zeros(2, 0)), alg)
        @test size(solve!(cache).u) == (3, 0)
        empty_batch_allocations(cache)
        @test empty_batch_allocations(cache) == 0
        cache.b = [1.0 2.0; 1.0 -1.0; 1.0 1.0]
        @test solve!(cache; adjoint = true).u ≈ [1.0 2.0; 0.0 0.0]
        @test solve!(cache; adjoint = true).u ≈ [1.0 2.0; 0.0 0.0]
    end
end

@testset "Rectangular cached QR adjoint output and forward workspace" begin
    for A in ([1.0 0.0 0.0; 0.0 2.0 0.0], sparse([1.0 0.0; 0.0 2.0; 0.0 0.0]))
        m, n = size(A)
        b = collect(1.0:m)
        seed = collect(3.0:(n + 2))
        cache = init(LinearProblem(A, b), QRFactorization(ColumnNorm()))
        forward = copy(solve!(cache).u)
        workspace = cache.u
        cache.b = seed

        result = solve!(cache; adjoint = true).u
        @test length(result) == m
        @test result ≈ pinv(Matrix(A))' * seed
        @test cache.u === workspace
        @test cache.u == forward

        cache.b = b
        @test solve!(cache).u ≈ forward
    end
end

using LinearSolve, LinearAlgebra, Random, SparseArrays, StaticArrays, Test
using RecursiveFactorization
using FastLapackInterface, IterativeSolvers
using SciMLOperators: FunctionOperator

matrix_for(alg, n, m = n) = alg isa KLUFactorization ? sparse(rand(n, m)) : rand(n, m)

function check_bad_b_rejection(
        alg, A, b, n; explicit_alg::Bool = false, retcode = ReturnCode.Success
    )
    cache = init(LinearProblem(A, b), alg)
    solve!(cache)
    old_u = cache.u
    old_u_vals = copy(old_u)
    old_isfresh = cache.isfresh
    bad_b = rand(n)
    cache.b = bad_b
    @test_throws DimensionMismatch (explicit_alg ? solve!(cache, cache.alg) : solve!(cache))
    @test cache.b === bad_b
    @test cache.u === old_u
    @test cache.u == old_u_vals
    @test cache.isfresh === old_isfresh
    valid_b = 2 .* b
    cache.b = valid_b
    sol = explicit_alg ? solve!(cache, cache.alg) : solve!(cache)
    @test sol.retcode == retcode
    @test sol.u ≈ Matrix(A) \ valid_b
    return nothing
end

function check_bad_A_rejection(alg, A, b, bad_A; explicit_alg::Bool = false)
    cache = init(LinearProblem(A, b), alg)
    solve!(cache)
    old_b = cache.b
    old_u = cache.u
    old_u_vals = copy(old_u)
    cache.A = bad_A
    @test_throws DimensionMismatch (explicit_alg ? solve!(cache, cache.alg) : solve!(cache))
    @test cache.A === bad_A
    @test cache.b === old_b
    @test cache.u === old_u
    @test cache.u == old_u_vals
    @test cache.isfresh
    cache.A = copy(A)
    sol = explicit_alg ? solve!(cache, cache.alg) : solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ Matrix(A) \ b
    return nothing
end

function explicit_solve_allocations(cache, Awork, A)
    copyto!(Awork, A)
    cache.A = Awork
    solve!(cache, cache.alg)
    copyto!(Awork, A)
    cache.A = Awork
    return @allocated solve!(cache, cache.alg)
end

@testset "Linear problem and cache dimensions" begin
    rng = MersenneTwister(1377)
    A = rand(rng, 10, 10) + 10I
    b = rand(rng, 10)

    for alg in (
            nothing, GenericLUFactorization(), LUFactorization(),
            RFLUFactorization(), QRFactorization(), KLUFactorization(),
        )
        @testset "$(nameof(typeof(alg)))" begin
            AA = alg isa KLUFactorization ? sparse(A) : A

            @test_throws DimensionMismatch init(LinearProblem(AA, rand(9)), alg)
            @test_throws DimensionMismatch init(LinearProblem(AA, rand(11)), alg)
            @test_throws DimensionMismatch init(LinearProblem(AA, rand(9, 2)), alg)

            for explicit_alg in (false, true)
                check_bad_b_rejection(alg, AA, b, 9; explicit_alg)
                check_bad_b_rejection(alg, AA, b, 11; explicit_alg)
                check_bad_A_rejection(alg, AA, b, matrix_for(alg, 12); explicit_alg)
                check_bad_A_rejection(alg, AA, b, matrix_for(alg, 9); explicit_alg)
                check_bad_A_rejection(alg, AA, b, matrix_for(alg, 10, 11); explicit_alg)
            end

            cache = init(LinearProblem(AA, b), alg)
            cache.A = copy(AA)
            cache.b = copy(b)
            @test solve!(cache).u ≈ Matrix(AA) \ b

            cache = init(LinearProblem(AA, rand(10, 2)), alg)
            cache.b = rand(11, 2)
            @test_throws DimensionMismatch solve!(cache)
            B = rand(10, 3)
            cache.b = B
            cache.u = zeros(10, 3)
            @test size(cache.b) == (10, 3)
            @test solve!(cache).u ≈ Matrix(AA) \ B

            # `reinit!` explicitly replaces the problem and may change its size.
            cache = init(LinearProblem(AA, b), alg)
            A_new = matrix_for(alg, 12)
            b_new = rand(12)
            expected = Matrix(A_new) \ b_new
            reinit!(cache; A = copy(A_new), b = b_new, u = zeros(12))
            @test size(cache.A) == (12, 12)
            @test size(cache.b) == (12,)
            @test size(cache.u) == (12,)
            @test solve!(cache).u ≈ expected
            old_A, old_b, old_u = cache.A, cache.b, cache.u
            old_isfresh = cache.isfresh
            @test_throws DimensionMismatch reinit!(cache; A = matrix_for(alg, 13), b = b_new)
            @test cache.A === old_A
            @test cache.b === old_b
            @test cache.u === old_u
            @test cache.isfresh === old_isfresh

            # `resize!` explicitly announces a new problem size. Either A or b
            # may be assigned first, but a third size must still be rejected.
            cache = init(LinearProblem(AA, b), alg)
            resize!(cache, 12)
            cache.b = rand(12)
            @test_throws DimensionMismatch (cache.A = copy(AA))
            cache.A = matrix_for(alg, 12) + 12I
            cache.u = zeros(12)
            @test size(cache.A) == (12, 12)
            @test size(cache.b) == (12,)
            @test size(cache.u) == (12,)
        end
    end

    @testset "reinit! prepares conversions before mutation" begin
        cache = init(LinearProblem(A, b))
        solve!(cache)
        old_A, old_b, old_u = cache.A, cache.b, cache.u
        old_isfresh = cache.isfresh
        @test_throws MethodError reinit!(
            cache; A = rand(12, 12), b = rand(12), u = fill("invalid", 12)
        )
        @test cache.A === old_A
        @test cache.b === old_b
        @test cache.u === old_u
        @test cache.isfresh === old_isfresh
        @test getfield(cache, :resize_state) == 0
    end

    @testset "staged cache replacement" begin
        A_old = [2.0 0.0; 0.0 3.0]
        b_old = [2.0, 6.0]
        A_new = [2.0 1.0 0.0; 0.0 3.0 0.0; 0.0 1.0 4.0]
        x = [1.0, 2.0, 3.0]
        b_new = A_new * x
        for alg in (nothing, LUFactorization(), GenericLUFactorization()), fields in ((:A, :b), (:b, :A))
            @testset "$(typeof(alg)) $(first(fields)) first" begin
                cache = init(LinearProblem(A_old, b_old), alg)
                @test solve!(cache).u ≈ [1.0, 2.0]
                values = (; A = copy(A_new), b = copy(b_new))
                setproperty!(cache, first(fields), getproperty(values, first(fields)))
                @test_throws DimensionMismatch solve!(cache)
                setproperty!(cache, last(fields), getproperty(values, last(fields)))
                cache.u = zeros(3)
                @test solve!(cache).u ≈ x
            end
        end
    end

    @testset "extension solver RHS dimensions" begin
        A_ext = [2.0 0.0 0.0; 0.0 3.0 0.0; 0.0 0.0 4.0]
        b_ext = [2.0, 6.0, 12.0]
        for (name, alg, retcode) in (
                ("GMRES", IterativeSolversJL_GMRES(), ReturnCode.Success),
                ("MINRES", IterativeSolversJL_MINRES(), ReturnCode.Success),
                ("FastLU", FastLUFactorization(), ReturnCode.Default),
                ("FastQR", FastQRFactorization(), ReturnCode.Default),
            )
            @testset "$name, explicit=$explicit_alg, length=$n" for explicit_alg in (false, true), n in (2, 4)
                check_bad_b_rejection(alg, A_ext, b_ext, n; explicit_alg, retcode)
            end
        end
    end

    @testset "rectangular adjoint RHS" begin
        A_rect = [2.0 0.0 0.0; 0.0 3.0 0.0]
        cache = init(LinearProblem(A_rect, [2.0, 6.0]), SVDFactorization())
        @test_throws DimensionMismatch solve!(cache; adjoint = true)
        @test solve!(cache).u ≈ [1.0, 2.0, 0.0]
        cache.b = [2.0, 6.0, 0.0]
        cache.u = zeros(2)
        @test_throws DimensionMismatch solve!(cache)
        @test solve!(cache; adjoint = true).u ≈ [1.0, 2.0]
    end

    @testset "warm rectangular adjoint RHS reinitialization" begin
        A_rect = [2.0 0.0 0.0; 0.0 3.0 0.0]
        cache = init(LinearProblem(A_rect, [2.0, 6.0]), SVDFactorization())
        @test solve!(cache).u ≈ [1.0, 2.0, 0.0]
        reinit!(cache; b = [2.0, 6.0, 0.0], u = zeros(2))
        @test_throws DimensionMismatch solve!(cache)
        @test solve!(cache; adjoint = true).u ≈ [1.0, 2.0]
    end

    @testset "RHS reinit! during an announced resize" begin
        cache = init(LinearProblem([2.0 0.0; 0.0 3.0], [2.0, 6.0]), LUFactorization())
        @test solve!(cache).u ≈ [1.0, 2.0]
        resize!(cache, 3)
        old_A, old_b, old_u = cache.A, cache.b, cache.u
        state = getfield(cache, :resize_state)
        b_new = [1.0, 2.0, 3.0]
        @test_throws DimensionMismatch reinit!(cache; b = b_new, u = zeros(3))
        @test cache.A === old_A
        @test cache.b === old_b
        @test cache.u === old_u
        @test getfield(cache, :resize_state) == state
        reinit!(cache; A = Matrix(2.0I, 3, 3), b = b_new, u = zeros(3))
        @test getfield(cache, :resize_state) == 0
        @test solve!(cache).u ≈ b_new / 2
    end

    @testset "non-batched FunctionOperator prototype shapes" begin
        op!(w, v, u, p, t) = (w .= 2 .* v)
        inv!(w, v, u, p, t) = (w .= v ./ 2)
        Aop = FunctionOperator(op!, zeros(2, 2); op_inverse = inv!, batch = false)
        b2 = fill(6.0, 2, 2)
        for alg in (nothing, DirectLdiv!())
            @test solve(LinearProblem(Aop, b2; u0 = zeros(2, 2)), alg).u ≈ fill(3.0, 2, 2)
            @test solve(LinearProblem(Aop, vec(b2)), alg).u ≈ fill(3.0, 4)
            cache = init(LinearProblem(Aop, b2; u0 = zeros(2, 2)), alg)
            @test solve!(cache).u ≈ fill(3.0, 2, 2)
            cache.b = fill(8.0, 2, 2)
            @test solve!(cache).u ≈ fill(4.0, 2, 2)

            @test_throws DimensionMismatch init(LinearProblem(Aop, reshape(b2, 4, 1)), alg)
            @test_throws DimensionMismatch init(LinearProblem(Aop, fill(6.0, 3, 2)), alg)
            @test_throws DimensionMismatch solve(LinearProblem(Aop, b2; u0 = zeros(4)), alg)
            cache.b = fill(8.0, 2, 3)
            @test_throws DimensionMismatch solve!(cache)

            @test solve(LinearProblem(2 * Aop, b2; u0 = zeros(2, 2)), alg).u ≈ fill(1.5, 2, 2)
            @test_throws DimensionMismatch init(LinearProblem(2 * Aop, fill(6.0, 3, 2)), alg)
        end
    end

    @testset "StaticArrays solve and cache paths" begin
        As = SMatrix{10, 10}(A)
        bs = SVector{10}(b)
        short_b = SVector{9}(rand(9))
        @test_throws DimensionMismatch solve(LinearProblem(As, short_b))
        @test_throws DimensionMismatch solve(LinearProblem(As, short_b), LUFactorization())

        cache = init(LinearProblem(As, bs), LUFactorization())
        @test_throws DimensionMismatch (cache.b = short_b)
        @test_throws DimensionMismatch (cache.A = SMatrix{12, 12}(rand(12, 12)))
        @test size(cache.b) == (10,)
        @test size(cache.A) == (10, 10)
    end

    @testset "warm explicit-algorithm solve! allocations" begin
        A2 = rand(rng, 10, 10) + 10I
        for alg in (nothing, LUFactorization(), GenericLUFactorization())
            cache = init(
                LinearProblem(copy(A), copy(b)), alg;
                alias = LinearAliasSpecifier(alias_A = true)
            )
            alloc = explicit_solve_allocations(cache, cache.A, A2)
            if VERSION >= v"1.12"
                @test alloc == 0
            end
            @test cache.u ≈ A2 \ b
        end
    end
end

using LinearSolve, LinearAlgebra, SparseArrays, Random, SciMLBase
using Test
import ParU_jll

# SparseArrays installs Julia's counted allocator (`jl_malloc`/`jl_free`) into SuiteSparse on
# its first UMFPACK or CHOLMOD call. Make that call before any ParU solve, as a session that
# used `\` on a sparse matrix first does, so that every ParU call below runs under it.
lu(sparse([2.0 1.0; 1.0 2.0])) \ [1.0, 2.0]

Random.seed!(1234)

n = 8
A = Matrix(I, n, n)
b = ones(n)

A1 = sparse(A / 1)
b1 = rand(n)
x1 = zero(b)
A2 = sparse(A / 2)
b2 = rand(n)
x2 = zero(b)

prob1 = LinearProblem(A1, b1; u0 = x1)
prob2 = LinearProblem(A2, b2; u0 = x2)

cache_kwargs = (; verbose = true, abstol = 1.0e-8, reltol = 1.0e-8, maxiter = 30)

function test_interface(alg, prob1, prob2)
    A1, b1, x1 = prob1.A, prob1.b, prob1.u0
    A2, b2, x2 = prob2.A, prob2.b, prob2.u0

    y = solve(prob1, alg)
    @test A1 * y ≈ b1

    y = solve(prob2, alg)
    return @test A2 * y ≈ b2
end

struct AllocatorDepthRHS <: AbstractMatrix{Float64}
    data::Matrix{Float64}
    max_depth::Base.RefValue{Int}
end

Base.size(b::AllocatorDepthRHS) = size(b.data)
function Base.size(b::AllocatorDepthRHS, dim::Integer)
    ext = Base.get_extension(LinearSolve, :LinearSolveParUExt)
    b.max_depth[] = max(b.max_depth[], ext.UNCOUNTED_DEPTH[])
    return size(b.data, dim)
end
Base.getindex(b::AllocatorDepthRHS, i::Int, j::Int) = b.data[i, j]

struct ShiftedColumnRHS <: AbstractMatrix{Float64}
    data::Matrix{Float64}
end

Base.size(b::ShiftedColumnRHS) = size(b.data)
Base.axes(b::ShiftedColumnRHS) = (axes(b.data, 1), 7:(6 + size(b.data, 2)))
Base.getindex(b::ShiftedColumnRHS, i::Int, j::Int) = b.data[i, j - 6]

@testset "ParU Factorization" begin
    @test Base.get_extension(LinearSolve, :LinearSolveParUExt) !== nothing

    test_interface(ParUFactorization(), prob1, prob2)
    test_interface(ParUFactorization(reuse_symbolic = false), prob1, prob2)

    @testset "Matrix right-hand sides" begin
        A = sparse([4.0 1.0; 2.0 3.0])
        B = [1.0 3.0; 2.0 4.0]
        alg = ParUFactorization()
        cache = init(LinearProblem(A, B), alg)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ A \ B

        cache.b = reverse(B; dims = 2)
        @test solve!(cache).u ≈ A \ cache.b

        cache.b = ones(size(B, 1) + 1, size(B, 2))
        @test_throws DimensionMismatch solve!(cache)
        cache.b = B
        @test solve!(cache).u ≈ A \ B

        column = B[:, 1:1]
        cache.b = column
        @test solve!(cache).u ≈ A \ column

        tracked = AllocatorDepthRHS(column, Ref(-1))
        tracked_cache = init(
            LinearProblem(A, tracked; u0 = similar(column)), alg;
            alias = LinearAliasSpecifier(alias_b = true)
        )
        tracked.max_depth[] = -1
        @test solve!(tracked_cache).u ≈ A \ column
        @test tracked.max_depth[] == 0

        u0 = similar(column)
        shifted = solve(
            LinearProblem(A, ShiftedColumnRHS(column); u0), alg;
            alias = LinearAliasSpecifier(alias_b = true)
        )
        @test shifted.u === u0
        @test shifted.u ≈ A \ column

        cache.b = similar(B, size(B, 1), 0)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test size(sol.u) == size(cache.b)

        singular = solve(LinearProblem(spzeros(size(A)...), B), alg; verbose = false)
        @test !SciMLBase.successful_retcode(singular)
    end

    @testset "Cache reuse with matrix update" begin
        cache = SciMLBase.init(prob1, ParUFactorization(); cache_kwargs...)
        y = solve!(cache)
        @test A1 * y ≈ b1
        cache.A = A2
        @test A2 * solve!(cache) ≈ b1
    end

    @testset "Warm solve! allocates zero bytes" begin
        b_copy = copy(b1)
        prob = LinearProblem(copy(A1), b_copy)
        cache = SciMLBase.init(prob, ParUFactorization())
        solve!(cache)
        solve!(cache)
        @test (@allocated solve!(cache)) == 0
        @test b_copy == b1

        cache.b = b2
        y2 = solve!(cache)
        @test A1 * y2 ≈ b2
        @test (@allocated solve!(cache)) == 0
    end
end

# ParU allocates through SuiteSparse, from its OpenMP threads as well as the calling thread.
# Every byte it allocates has to be released through the same accounting, or the collector's
# heap size drifts with each factorization. Once it drifts below zero it wraps around, and
# every allocation in the process then runs a full collection.
@testset "Repeated solves keep the GC heap accounting balanced" begin
    m = 20_000
    A = spdiagm(-1 => fill(-1.0, m - 1), 0 => fill(2.01, m), 1 => fill(-1.0, m - 1))
    b = ones(m)
    solve_and_drop() = (solve!(SciMLBase.init(LinearProblem(A, b), ParUFactorization())); nothing)
    # Collecting between solves runs each cache's finalizer outside `solve!`, as it does
    # when a collection lands between two solves in user code.
    solve_and_drop()
    GC.gc()
    before = Base.gc_live_bytes()
    drift = 0
    for _ in 1:10
        solve_and_drop()
        GC.gc()
        drift = Base.gc_live_bytes() - before
        # One factorization of this matrix holds far more than 1 MiB, so an unbalanced
        # allocator call shows up well above this bound. Stop at the first one: a few more
        # would take the heap size below zero, and the test would then stall in collections
        # instead of failing.
        abs(drift) < 2^20 || break
    end
    @test abs(drift) < 2^20
end

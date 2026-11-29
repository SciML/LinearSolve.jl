using BorderedLinearSolve
using LinearAlgebra, SparseArrays, Random, Test
using LinearSolve: AbstractFactorization, LUFactorization, GenericLUFactorization, QRFactorization,
    KrylovJL_GMRES, LinearAliasSpecifier, LinearSolveFunction
using SciMLOperators: FunctionOperator, MatrixOperator
using SciMLBase: successful_retcode

# Reference: assemble the bordered matrix and solve it densely. Everything below is
# checked against this rather than against another code path in the package. A wide
# border is a tuple of states, with `d` an m x m matrix and `g` a vector.
function reference(J, b, c, d, f, g)
    columns(x) = reduce(hcat, [vec(xi) for xi in (x isa Tuple ? x : (x,))])
    M = [Matrix(J) columns(b); columns(c)' (d isa Number ? fill(d, 1, 1) : d)]
    x = M \ vcat(vec(f), g)
    n = length(f)
    return x[1:n], g isa Number ? x[end] : x[(n + 1):end]
end

# Test `sol` against the dense reference for the problem it solved.
function test_reference(sol, J, b, c, d, f, g; rtol)
    vref, σref = reference(J, b, c, d, f, g)
    @test successful_retcode(sol)
    @test vec(sol.v) ≈ vref rtol = rtol
    @test sol.σ ≈ σref rtol = rtol
    return nothing
end

# Every inner algorithm the correctness tests run, with the tolerance its answers meet.
# Each such testset loops over all of them: separate lists per testset once missed a bug
# that only the algorithms left out had.
const INNERS = (
    (nothing, 1.0e-9),
    (LUFactorization(), 1.0e-9),
    (GenericLUFactorization(), 1.0e-9),
    (QRFactorization(), 1.0e-9),
    (KrylovJL_GMRES(), 1.0e-6),
)

# A backend that solves and then overwrites its right-hand side, as some in-place solvers do,
# counting its calls in `OVERWRITES`. It stays out of `INNERS`: a `LinearSolveFunction` never
# clears `isfresh`, which the `reinit!` tests check.
const OVERWRITES = Ref(0)
const OVERWRITING = LinearSolveFunction(
    function (A, b, u, p, isfresh, Pl, Pr, cacheval; kwargs...)
        OVERWRITES[] += 1
        u .= A \ b
        fill!(b, NaN)
        return u
    end
)

# Bordering with and without correction sweeps, and assembly with both cache policies.
bordered_algorithms(inner) = (
    BorderingBLS(; inner), BorderingBLS(; inner, k = 2),
    DirectBLS(; inner), DirectBLS(; inner, reuse_factorization = true),
)

# Run `step()`, test that it leaves every array in `inputs` as it found it, and return its
# result. A solve must not overwrite the caller's problem, which BEC+k also re-reads.
function leaving_intact(step, inputs...)
    snapshots = map(copy, inputs)
    result = step()
    for (input, snapshot) in zip(inputs, snapshots)
        @test input == snapshot
    end
    return result
end

# The parts of a well-posed problem with state length `n` and border width `m`.
function random_parts(n, m)
    border() = m == 1 ? rand(n) : ntuple(_ -> rand(n), m)
    return (;
        J = rand(n, n) + n * I, b = border(), c = border(),
        d = m == 1 ? 1.5 : rand(m, m) + m * I, f = rand(n), g = m == 1 ? 0.7 : rand(m),
    )
end

# Change a part in place: the diagonal of a matrix, which keeps it well conditioned, every
# entry of a vector, and the first state of a wide border.
change!(x::AbstractMatrix) = (view(x, diagind(x)) .+= 3; x)
change!(x::AbstractVector) = (x .= rand(length(x)); x)
change!(x::Tuple) = (change!(first(x)); x)

# Reading the last entry of a broken matrix throws `err`, so a refresh that copies it fails partway.
# The matrix is mutable, so a test can change or break one the cache holds and repair it later.
mutable struct BreakableMatrix <: AbstractMatrix{Float64}
    data::Matrix{Float64}
    broken::Bool
    err::Exception
end
BreakableMatrix(data, broken) = BreakableMatrix(data, broken, ErrorException("read the last entry of a broken matrix"))
Base.size(A::BreakableMatrix) = size(A.data)
function Base.getindex(A::BreakableMatrix, i::Int, j::Int)
    A.broken && (i, j) == size(A) && throw(A.err)
    return A.data[i, j]
end

# An exception with an identity of its own, so a test can check that the caller gets the very
# object thrown.
mutable struct Sentinel <: Exception end

# A matrix-free `J` that scales row `i` of a state of any shape by `i`.
struct RowScaling end
Base.:*(::RowScaling, x::AbstractArray) = axes(x, 1) .* x

struct BulkMatrix <: AbstractMatrix{Any}
    data::Matrix{Float64}
end
Base.size(A::BulkMatrix) = size(A.data)
Base.Matrix(A::BulkMatrix) = copy(A.data)
Base.getindex(::BulkMatrix, ::Int, ::Int) = error("use bulk Matrix conversion")

struct BulkBorderBlock
    data::Matrix{Float64}
end
Base.Array(d::BulkBorderBlock) = copy(d.data)

@testset "BorderedLinearSolve" begin
    Random.seed!(560)

    @testset "wide RHS normalization and atomic updates" begin
        @testset "wide RHS with $(typeof(g)) and $mode" for
            g in (reshape([3.0, 4.0], 2, 1), (3.0, 4)),
                (mode, alg) in (
                    (:direct, DirectBLS()), (:reuse, DirectBLS(; reuse_factorization = true)),
                    (:bordering, BorderingBLS(; inner = LUFactorization(), k = 2, tol = 0.0)),
                )
            J = [2.0;;]
            b, c = ([0.1], [0.2]), ([0.0], [0.0])
            d, f = [1.0 0.0; 0.0 1.0], [3.1]
            cache = init(BorderedLinearProblem(J, b, c, d, f, g), alg)
            test_reference(solve!(cache), J, b, c, d, f, [3.0, 4.0]; rtol = 1.0e-9)
            reinit!(cache; g = 2 .* g)
            test_reference(solve!(cache), J, b, c, d, f, [6.0, 8.0]; rtol = 1.0e-9)
        end

        @testset "aliased rollback with $mode and $update" for
            (mode, alg) in (
                    (:direct, DirectBLS(; inner = LUFactorization())),
                    (:reuse, DirectBLS(; inner = LUFactorization(), reuse_factorization = true)),
                    (:bordering, BorderingBLS(LUFactorization())),
                ), update in (:reinit, :prob)
            A = [2.0 1.0; 1.0 3.0]
            J = copy(A)
            b, c, d, f, g = zeros(2), zeros(2), 1.0, [1.0, 0.0], 0.7
            prob = BorderedLinearProblem(J, b, c, d, f, g)
            cache = init(prob, alg; alias = LinearAliasSpecifier(alias_A = true))
            test_reference(solve!(cache), A, b, c, d, f, g; rtol = 1.0e-9)
            fields = ntuple(i -> getfield(cache, i), fieldcount(typeof(cache)))
            factors = isnothing(cache.inner) ? nothing : copy(cache.inner.A)
            if update === :reinit
                @test_throws DimensionMismatch reinit!(cache; J = ones(3, 3))
            else
                replacement = BorderedLinearProblem(copy(A), b, c, d, copy(f), g)
                resize!(replacement.f, 1)
                @test_throws DimensionMismatch cache.prob = replacement
            end
            @test all(i -> getfield(cache, i) === fields[i], eachindex(fields))
            @test isnothing(cache.inner) || !cache.inner.isfresh
            test_reference(solve!(cache), A, b, c, d, f, g; rtol = 1.0e-9)
            @test isnothing(cache.inner) || cache.inner.A == factors
        end
    end

    @testset "replacement and tuple RHS compatibility" begin
        @testset "wide border block materialized with Array" begin
            J = [2.0;;]
            b, c = ([0.1], [0.2]), ([0.0], [0.0])
            d, f, g = [1.0 0.0; 0.0 1.0], [3.1], [3.0, 4.0]
            for alg in bordered_algorithms(LUFactorization())
                sol = solve(BorderedLinearProblem(J, b, c, BulkBorderBlock(d), f, g), alg)
                test_reference(sol, J, b, c, d, f, g; rtol = 1.0e-9)
            end
        end

        @testset "sized iterables used as a wide RHS" begin
            J = [2.0;;]
            b, c = ([0.1], [0.2]), ([0.0], [0.0])
            d, f, g = [1.0 0.0; 0.0 1.0], [3.1], [3.0, 4.0]
            for rhs in ((a = 3.0, b = 4.0), 3.0 => 4.0, (x for x in g)), alg in bordered_algorithms(LUFactorization())
                sol = solve(BorderedLinearProblem(J, b, c, d, f, rhs), alg)
                test_reference(sol, J, b, c, d, f, g; rtol = 1.0e-9)
            end
        end

        @testset "same Jacobian reuses aliased LU" begin
            A = [2.0 1.0; 1.0 3.0]
            J = copy(A)
            b, c, d, f, g = zeros(2), zeros(2), 1.0, [1.0, 0.0], 0.7
            alg = BorderingBLS(LUFactorization())
            cache = init(BorderedLinearProblem(J, b, c, d, f, g), alg; alias = LinearAliasSpecifier(alias_A = true))
            test_reference(solve!(cache), A, b, c, d, f, g; rtol = 1.0e-9)
            @test J != A
            factors = copy(J)

            f = [0.0, 1.0]
            cache.prob = BorderedLinearProblem(J, b, c, d, f, g)
            @test !cache.inner.isfresh
            test_reference(solve!(cache), A, b, c, d, f, g; rtol = 1.0e-9)
            @test J == factors
        end

        @testset "wide tuple RHS with $(typeof(alg))" for alg in (
                DirectBLS(), DirectBLS(; reuse_factorization = true),
                BorderingBLS(; inner = LUFactorization(), k = 2, tol = 0.0),
            )
            J = [2.0 1.0; 1.0 3.0]
            b = ([0.4, 0.2], [0.1, 0.5]); c = ([0.1, 0.3], [0.2, 0.1])
            d, f, g = [1.4 0.2; 0.1 1.6], [1.0, 2.0], (4.0, 5.0)
            prob = BorderedLinearProblem(J, b, c, d, f, g)
            @test prob.g === g
            cache = init(prob, alg)
            test_reference(solve!(cache), J, b, c, d, f, collect(g); rtol = 1.0e-9)
            g = (2.0, 3.0)
            reinit!(cache; g)
            test_reference(solve!(cache), J, b, c, d, f, collect(g); rtol = 1.0e-9)
        end

        @testset "BorderingBLS rejects an invalid replacement before refreshing" begin
            A = [2.0 1.0; 1.0 3.0]
            J = copy(A)
            b, c = (zeros(2), zeros(2)), (zeros(2), zeros(2))
            d, f, g = [1.0 0.0; 0.0 1.0], [0.0, 1.0], [4.0, 5.0]
            prob = BorderedLinearProblem(J, b, c, d, f, g)
            alg = BorderingBLS(LUFactorization())
            cache = init(prob, alg; alias = LinearAliasSpecifier(alias_A = true))
            test_reference(solve!(cache), A, b, c, d, f, g; rtol = 1.0e-9)
            replacement = BorderedLinearProblem(J, b, c, d, f, copy(g))
            resize!(replacement.g, 1)
            @test_throws DimensionMismatch cache.prob = replacement
            @test cache.prob === prob
            test_reference(solve!(cache), A, b, c, d, f, g; rtol = 1.0e-9)
        end
    end

    @testset "every algorithm matches the assembled system" begin
        for n in (5, 50), (inner, rtol) in INNERS, alg in bordered_algorithms(inner)
            J = rand(n, n) + n * I
            b = rand(n); c = rand(n); d = 1.5; f = rand(n); g = 0.7
            sol = leaving_intact(J, b, c, f) do
                solve(BorderedLinearProblem(J, b, c, d, f, g), alg)
            end
            test_reference(sol, J, b, c, d, f, g; rtol)
        end
    end

    @testset "a backend that overwrites its right-hand side spoils nothing" begin
        # Bordering hands the inner solver `f` and each border part as right-hand sides, and
        # each correction sweep hands it the residuals, re-read from `f`. Each is copied in
        # first, or this backend would overwrite the caller's arrays and the sweeps would use
        # the garbage. A zero tolerance makes BEC+k run every sweep.
        states(x) = x isa Tuple ? x : (x,)
        n = 6
        algs = (
            BorderingBLS(; inner = OVERWRITING), BorderingBLS(; inner = OVERWRITING, k = 2, tol = 0.0),
            DirectBLS(; inner = OVERWRITING), DirectBLS(; inner = OVERWRITING, reuse_factorization = true),
        )
        for alg in algs, m in (1, 2)
            parts = random_parts(n, m)
            cache = init(BorderedLinearProblem(parts...), alg)
            for _ in 1:2
                calls = OVERWRITES[]
                sol = leaving_intact(() -> solve!(cache), parts.J, states(parts.b)..., states(parts.c)..., parts.f)
                # Bordering solves for `f` and each border part in the first pass and in each sweep.
                @test OVERWRITES[] - calls == (alg isa DirectBLS ? 1 : (1 + m) * (1 + alg.k))
                test_reference(sol, parts...; rtol = 1.0e-9)
                # A new right-hand side goes through `reinit!` and the same copies.
                parts = merge(parts, (; f = rand(n)))
                reinit!(cache; parts.f)
            end
        end
    end

    @testset "the inner cache is reused across the two solves" begin
        # This is the reason the package exists, so it is asserted rather than assumed:
        # after the first inner solve the cache is no longer fresh, meaning the second
        # solve reuses the factorization instead of rebuilding it.
        n = 30
        J = rand(n, n) + n * I
        prob = BorderedLinearProblem(J, rand(n), rand(n), 1.0, rand(n), 0.5)
        cache = init(prob, BorderingBLS(LUFactorization()))
        @test cache.inner.isfresh
        leaving_intact(() -> solve!(cache), J)
        @test !cache.inner.isfresh
    end

    @testset "DirectBLS factorization reuse skips reading J for a new RHS" begin
        A = [2.0 0.0; 0.0 3.0]
        J = BreakableMatrix(A, false)
        b, c, d, f, g = zeros(2), zeros(2), 1.0, [2.0, 6.0], 3.0
        alg = DirectBLS(; inner = LUFactorization(), reuse_factorization = true)
        cache = init(BorderedLinearProblem(J, b, c, d, f, g), alg)
        test_reference(solve!(cache), A, b, c, d, f, g; rtol = 1.0e-9)
        J.broken = true
        f = [4.0, 3.0]
        reinit!(cache; f)
        test_reference(solve!(cache), A, b, c, d, f, g; rtol = 1.0e-9)
        J.broken = false
        A[1, 1] = 4.0
        reinit!(cache; J)
        test_reference(solve!(cache), A, b, c, d, f, g; rtol = 1.0e-9)
    end

    @testset "DirectBLS reads in-place Jacobian changes on solve!" begin
        J = [2.0 0.0; 0.0 3.0]
        b, c, d, f, g = zeros(2), zeros(2), 1.0, [2.0, 6.0], 3.0
        cache = init(BorderedLinearProblem(J, b, c, d, f, g), DirectBLS(; inner = LUFactorization()))
        test_reference(solve!(cache), J, b, c, d, f, g; rtol = 1.0e-9)
        J[1, 1] = 4.0
        test_reference(solve!(cache), J, b, c, d, f, g; rtol = 1.0e-9)
    end

    @testset "BorderingBLS reinit! preserves Jacobian wrappers" begin
        for wrap in (adjoint, transpose)
            @testset "$wrap" begin
                A = ComplexF64[3 1 + im; 0 2]
                J = wrap(A)
                b, c, d, f, g = [0.3, 0.1], [0.2, 0.4], 1.5, ComplexF64[1, 2 - im], 0.7
                cache = init(BorderedLinearProblem(J, b, c, d, f, g), BorderingBLS(LUFactorization()))
                test_reference(solve!(cache), J, b, c, d, f, g; rtol = 1.0e-9)
                A[1, 1] = 4.0 + im
                reinit!(cache; J)
                @test cache.inner.A isa typeof(J)
                @test parent(cache.inner.A) !== A
                test_reference(solve!(cache), J, b, c, d, f, g; rtol = 1.0e-9)
            end
        end
    end

    @testset "DirectBLS reassembly" begin
        @testset "shrunken $part with reuse_factorization = $reuse_factorization" for
            part in (:b, :g), reuse_factorization in (false, true)
            J = [2.0 0.0; 0.0 3.0]
            b, c, d, f, g = if part === :b
                (ones(2), zeros(2), 1.0, [2.0, 6.0], 1.0)
            else
                ((ones(2), [0.0, 1.0]), (zeros(2), zeros(2)), [1.0 0.0; 0.0 1.0], [2.0, 6.0], [1.0, 2.0])
            end
            alg = DirectBLS(; inner = LUFactorization(), reuse_factorization)
            cache = init(BorderedLinearProblem(J, b, c, d, f, g), alg)
            test_reference(solve!(cache), J, b, c, d, f, g; rtol = 1.0e-9)
            shortened = part === :b ? b : g
            last_value = shortened[end]
            resize!(shortened, 1)
            @test_throws DimensionMismatch solve!(cache)
            push!(shortened, last_value)
            test_reference(solve!(cache), J, b, c, d, f, g; rtol = 1.0e-9)
        end

        @testset "in-place border edit promotes the matrix" begin
            J = [1.0 0.0; 0.0 1.0]
            b = AbstractVector[[1.0, 0.0], [0.0, 1.0]]
            c, d, f, g = (zeros(2), zeros(2)), copy(J), ComplexF64[2, 2], [1.0, 1.0]
            cache = init(BorderedLinearProblem(J, b, c, d, f, g), DirectBLS())
            test_reference(solve!(cache), J, Tuple(b), c, d, f, g; rtol = 1.0e-9)
            b[1] = ComplexF64[1 + im, 0]
            sol = solve!(cache)
            @test sol.v ≈ ComplexF64[1 - im, 1]
            test_reference(sol, J, Tuple(b), c, d, f, g; rtol = 1.0e-9)
        end

        @testset "bulk matrix conversion with reuse_factorization = $reuse_factorization" for reuse_factorization in (false, true)
            A = [2.0 0.0; 0.0 3.0]
            J = BulkMatrix(A)
            b, c, d, f, g = [0.2, 0.4], [0.1, 0.3], 1.5, [2.0, 6.0], 0.8
            alg = DirectBLS(; inner = LUFactorization(), reuse_factorization)
            cache = init(BorderedLinearProblem(J, b, c, d, f, g), alg)
            test_reference(solve!(cache), A, b, c, d, f, g; rtol = 1.0e-9)
            A[1, 1] = 4.0
            reuse_factorization && reinit!(cache; J)
            test_reference(solve!(cache), A, b, c, d, f, g; rtol = 1.0e-9)
        end
    end

    @testset "DirectBLS rejects changes to the assembled element type with reuse enabled" begin
        J = [2.0 0.0; 0.0 3.0]
        b = AbstractVector[[1.0, 0.0], [0.0, 1.0]]
        c, d, f, g = (zeros(2), zeros(2)), [1.0 0.0; 0.0 1.0], [2.0, 6.0], [3.0, 4.0]
        alg = DirectBLS(; inner = LUFactorization(), reuse_factorization = true)
        cache = init(BorderedLinearProblem(J, b, c, d, f, g), alg)
        test_reference(solve!(cache), J, Tuple(b), c, d, f, g; rtol = 1.0e-9)
        new_b = copy(b)
        new_b[1] = ComplexF64[1 + im, 0]
        @test_throws ArgumentError reinit!(cache; b = new_b)
        test_reference(solve!(cache), J, Tuple(b), c, d, f, g; rtol = 1.0e-9)
    end

    @testset "reinit! refactors for exactly the parts in the factorization" begin
        # When a cache reuses factors, pass parts changed in place to `reinit!` to invalidate
        # them. Each part changes alone, so a cache that misses any one fails here.
        # The border sits in DirectBLS's assembled matrix, and outside `J` for bordering. A
        # wide border makes `d` and `g` arrays, which can change in place too.
        n = 12
        for (inner, rtol) in INNERS, alg in bordered_algorithms(inner), m in (1, 2)
            refactoring = alg isa DirectBLS ? (:J, :b, :c, :d) : (:J,)
            for part in (:J, :b, :c, :d, :f, :g), in_place in (false, true)
                in_place && m == 1 && part in (:d, :g) && continue
                parts = random_parts(n, m)
                cache = init(BorderedLinearProblem(parts...), alg)
                leaving_intact(() -> solve!(cache), parts.J, parts.f)

                changed = NamedTuple{(part,)}((in_place ? change!(parts[part]) : random_parts(n, m)[part],))
                reinit!(cache; changed...)
                isnothing(cache.inner) || @test cache.inner.isfresh == (part in refactoring)
                parts = merge(parts, changed)
                sol = leaving_intact(() -> solve!(cache), parts.J, parts.f)
                test_reference(sol, parts...; rtol)
            end

            parts = random_parts(n, m)
            cache = init(BorderedLinearProblem(parts...), alg)
            solve!(cache)
            parts = random_parts(n, m)
            cache.prob = BorderedLinearProblem(parts...)
            isnothing(cache.inner) || @test cache.inner.isfresh
            test_reference(solve!(cache), parts...; rtol)
        end
    end

    @testset "a sparse J works and keeps J sparse" begin
        n = 60
        J = spdiagm(-1 => -ones(n - 1), 0 => 4ones(n), 1 => -ones(n - 1))
        b = rand(n); c = rand(n); d = 1.0
        f = rand(n); g = 0.25
        sol = leaving_intact(J, b, c, f) do
            solve(BorderedLinearProblem(J, b, c, d, f, g), BorderingBLS())
        end
        test_reference(sol, J, b, c, d, f, g; rtol = 1.0e-8)
    end

    @testset "BEC+k corrects a nearly singular J" begin
        # Block elimination loses accuracy as J approaches singular, which is exactly
        # where continuation spends its time. The correction sweeps should recover it.
        n = 30
        U, _ = qr(rand(n, n))
        svals = vcat(1.0e-11, range(1.0, 2.0; length = n - 1))
        J = Matrix(U) * Diagonal(svals) * Matrix(U)'
        b = rand(n); c = rand(n); d = 1.0
        f = rand(n); g = 0.4
        vref, σref = reference(J, b, c, d, f, g)

        plain, corrected = leaving_intact(J, b, c, f) do
            map(k -> solve(BorderedLinearProblem(J, b, c, d, f, g), BorderingBLS(; k)), (0, 3))
        end

        err(s) = norm(s.v - vref) / norm(vref) + abs(s.σ - σref) / abs(σref)
        println("  nearly singular: k=0 err=", err(plain), "  k=3 err=", err(corrected))
        @test err(corrected) <= err(plain)
    end

    @testset "a wide border" begin
        # A wide border is a tuple of states. It is not inferred from an array's shape,
        # because a state can itself be a matrix. Bordering makes m inner solves for the
        # border block, then a small m x m solve; DirectBLS assembles the whole thing.
        n, m = 8, 2
        for (inner, rtol) in INNERS, alg in bordered_algorithms(inner)
            J = rand(n, n) + n * I
            bt = ntuple(_ -> rand(n), m)
            ct = ntuple(_ -> rand(n), m)
            d = rand(m, m)
            f = rand(n); g = rand(m)
            assembled = [J reduce(hcat, collect(bt)); reduce(hcat, collect(ct))' d]
            cache = init(BorderedLinearProblem(J, bt, ct, d, f, g), alg)
            sol = leaving_intact(() -> solve!(cache), J, bt..., ct..., d, f, g)
            xref = assembled \ vcat(f, g)
            @test successful_retcode(sol)
            @test sol.v ≈ xref[1:n] rtol = rtol
            @test sol.σ ≈ xref[(n + 1):end] rtol = rtol

            f2, g2 = rand(n), rand(m)
            reinit!(cache; f = f2, g = g2)
            isnothing(cache.inner) || @test !cache.inner.isfresh
            sol = leaving_intact(() -> solve!(cache), J, bt..., ct..., d, f2, g2)
            xref = assembled \ vcat(f2, g2)
            @test sol.v ≈ xref[1:n] rtol = rtol
            @test sol.σ ≈ xref[(n + 1):end] rtol = rtol
        end
    end

    @testset "a border may be one state, a tuple of states or a vector of states" begin
        # At width one the correction sweeps took `c` itself for the state, so a tuple or a
        # vector holding one state threw a `DimensionMismatch` once `k` was above zero.
        n = 6
        for (inner, rtol) in INNERS, alg in bordered_algorithms(inner), m in (1, 2), form in (:state, :tuple, :vector)
            form === :state && m > 1 && continue
            J = rand(n, n) + n * I; f = rand(n)
            bs = [rand(n) for _ in 1:m]; cs = [rand(n) for _ in 1:m]
            border(x) = form === :state ? only(x) : form === :tuple ? Tuple(x) : x
            d = m == 1 ? 1.5 : rand(m, m) + m * I; g = m == 1 ? 0.7 : rand(m)
            sol = leaving_intact(J, bs..., cs..., f) do
                solve(BorderedLinearProblem(J, border(bs), border(cs), d, f, g), alg)
            end
            x = [J reduce(hcat, bs); reduce(hcat, cs)' d] \ vcat(f, g)
            @test successful_retcode(sol)
            @test sol.v ≈ x[1:n] rtol = rtol
            @test sol.σ ≈ (m == 1 ? x[end] : x[(n + 1):end]) rtol = rtol
        end
    end

    @testset "a failed update leaves the cache solving the old problem" begin
        # The candidate Jacobian throws during assembly or inner-cache initialization.
        n = 6
        for (inner, rtol) in INNERS, alg in bordered_algorithms(inner), update in (:reinit, :prob)
            J = rand(n, n) + n * I
            b = rand(n); c = rand(n); d = 1.5; f = rand(n); g = 0.7
            # Bordering hands `J` to the inner solver as it is; only a factorization reads it in
            # a refresh, to copy it. The default picks a Krylov solver for this matrix type.
            alg isa BorderingBLS && !(inner isa AbstractFactorization) && continue
            cache = init(BorderedLinearProblem(BreakableMatrix(J, false), b, c, d, f, g), alg)
            solve!(cache)
            reinit!(cache; J = BreakableMatrix(J, false))
            solve!(cache)
            broken, f2 = BreakableMatrix(J + I, true), rand(n)
            fail!() = update === :reinit ? reinit!(cache; J = broken, f = f2) :
                (cache.prob = BorderedLinearProblem(broken, b, c, d, f2, g))
            @test_throws ErrorException fail!()
            @test !cache.prob.J.broken
            test_reference(solve!(cache), J, b, c, d, f, g; rtol)
        end
    end

    @testset "a failed update rethrows the exception its refresh raised" begin
        # The update restores the old problem and rethrows. The caller must get the very object
        # the refresh threw, not one from reading the old `J` or a wrapper around it.
        n = 6
        for (inner, rtol) in INNERS, alg in bordered_algorithms(inner), update in (:reinit, :prob)
            # As above.
            alg isa BorderingBLS && !(inner isa AbstractFactorization) && continue
            J = rand(n, n) + n * I
            b = rand(n); c = rand(n); d = 1.5; f = rand(n); g = 0.7
            old = BreakableMatrix(J, false)
            cache = init(BorderedLinearProblem(old, b, c, d, f, g), alg)
            solve!(cache)
            # Reading the old `J` now throws an `ErrorException`, and reading the new one a `Sentinel`.
            old.broken = true
            broken = BreakableMatrix(J + I, true, Sentinel())
            thrown = try
                update === :reinit ? reinit!(cache; J = broken) :
                    (cache.prob = BorderedLinearProblem(broken, b, c, d, f, g))
                nothing
            catch err
                err
            end
            @test thrown === broken.err
        end
    end

    @testset "an in-place coefficient edit can be retried after a failed update" begin
        n = 6
        for (inner, rtol) in INNERS, alg in bordered_algorithms(inner), update in (:reinit, :prob)
            # As above.
            alg isa BorderingBLS && !(inner isa AbstractFactorization) && continue
            J = BreakableMatrix(rand(n, n) + n * I, false)
            b = rand(n); c = rand(n); d = 1.5; f = rand(n); g = 0.7
            cache = init(BorderedLinearProblem(J, b, c, d, f, g), alg)
            solve!(cache)
            old_prob, old_inner = cache.prob, cache.inner
            view(J.data, diagind(J.data)) .+= 1
            J.broken = true
            # Bordering refreshes on replacement with a different J or on explicit reinit!.
            replacement = alg isa BorderingBLS ? BreakableMatrix(J.data, true) : J
            @test_throws ErrorException update === :reinit ? reinit!(cache; J) :
                (cache.prob = BorderedLinearProblem(replacement, b, c, d, f, g))
            @test cache.prob === old_prob
            @test cache.inner === old_inner
            J.broken = false
            reinit!(cache; J)
            test_reference(solve!(cache), J.data, b, c, d, f, g; rtol)
            # Refactored, the cache keeps its factorization for a new right-hand side again.
            reinit!(cache; f = rand(n))
            isnothing(cache.inner) || @test !cache.inner.isfresh
        end
    end

    @testset "a rejected update with an in-place edit keeps the same cache" begin
        n = 6
        for (inner, rtol) in INNERS, alg in bordered_algorithms(inner), rejected in (:type, :size, :prob)
            J = rand(n, n) + n * I
            original_J = copy(J)
            b = rand(n); c = rand(n); d = 1.5; f = rand(n); g = 0.7
            cache = init(BorderedLinearProblem(J, b, c, d, f, g), alg)
            solve!(cache)
            old_prob, old_inner = cache.prob, cache.inner
            view(J, diagind(J)) .+= 1
            if rejected === :type
                @test_throws ArgumentError reinit!(cache; J, d = 2)
            elseif rejected === :size
                @test_throws DimensionMismatch reinit!(cache; J, f = rand(n + 1))
            else
                @test_throws ArgumentError cache.prob = BorderedLinearProblem(J, b, c, 2, f, g)
            end
            @test cache.prob === old_prob
            @test cache.inner === old_inner
            J .= original_J
            test_reference(solve!(cache), original_J, b, c, d, f, g; rtol)
        end
    end

    @testset "a failed update preserves live factors even when the original J cannot be read" begin
        n = 6
        aliasing = (NamedTuple(), (; alias = LinearAliasSpecifier(alias_A = true)))
        for (inner, rtol) in INNERS, alg in bordered_algorithms(inner), kwargs in aliasing,
                update in (:reinit, :prob), next in (:solve, :rhs)
            # As above, and aliasing would hand an in-place factorization the caller's read-only `J`.
            alg isa BorderingBLS && !(inner isa AbstractFactorization && isempty(kwargs)) && continue
            J = rand(n, n) + n * I
            b = rand(n); c = rand(n); d = 1.5; f = rand(n); g = 0.7
            old = BreakableMatrix(J, false)
            cache = init(BorderedLinearProblem(old, b, c, d, f, g), alg; kwargs...)
            solve!(cache)
            reinit!(cache; J = old)
            solve!(cache)
            old_inner = cache.inner
            factors = isnothing(old_inner) ? nothing : copy(old_inner.A)
            old.broken = true
            broken = BreakableMatrix(J + I, true)
            @test_throws ErrorException update === :reinit ? reinit!(cache; J = broken, f = rand(n)) :
                (cache.prob = BorderedLinearProblem(broken, b, c, d, rand(n), g))
            @test cache.prob.J === old
            @test cache.inner === old_inner
            @test isnothing(old_inner) || old_inner.A == factors
            if next === :rhs
                g = -0.3
                reinit!(cache; g)
            end
            # Correction sweeps and uncached assembly read the caller's Jacobian.
            if isnothing(old_inner) || (alg isa BorderingBLS && alg.k > 0)
                @test_throws ErrorException solve!(cache)
            else
                test_reference(solve!(cache), J, b, c, d, f, g; rtol)
            end
            old.broken = false
            test_reference(solve!(cache), J, b, c, d, f, g; rtol)
            # Refactored, the cache keeps its factorization for a new right-hand side again.
            reinit!(cache; f = rand(n))
            isnothing(cache.inner) || @test !cache.inner.isfresh
        end
    end

    @testset "an update may change the state size or the border width" begin
        # The caches kept their buffers for the old sizes. Bordering then threw at the next
        # solve!, and DirectBLS rewrote only part of its old matrix and returned a wrong answer
        # with a Success retcode.
        for (inner, rtol) in INNERS, alg in bordered_algorithms(inner), update in (:reinit, :prob)
            for (n1, n2) in ((6, 3), (3, 6))
                J = rand(n1, n1) + n1 * I
                prob = BorderedLinearProblem(J, rand(n1), rand(n1), 1.5, rand(n1), 0.7)
                cache = init(prob, alg; reltol = 1.0e-10)
                solve!(cache)
                J2 = rand(n2, n2) + n2 * I
                b = rand(n2); c = rand(n2); d = 0.9; f = rand(n2); g = -0.2
                update === :reinit ? reinit!(cache; J = J2, b, c, d, f, g) :
                    (cache.prob = BorderedLinearProblem(J2, b, c, d, f, g))
                # The new inner cache is built with the keywords given to `init`.
                isnothing(cache.inner) || @test cache.inner.reltol == 1.0e-10
                sol = leaving_intact(() -> solve!(cache), J2, b, c, f)
                test_reference(sol, J2, b, c, d, f, g; rtol)
            end

            n = 5
            J = rand(n, n) + n * I; f = rand(n)
            border(m) = [rand(n) for _ in 1:m]
            for (m1, m2) in ((2, 3), (3, 2))
                cache = init(BorderedLinearProblem(J, border(m1), border(m1), rand(m1, m1), f, rand(m1)), alg)
                solve!(cache)
                b, c, d, g = border(m2), border(m2), rand(m2, m2), rand(m2)
                update === :reinit ? reinit!(cache; b, c, d, g) :
                    (cache.prob = BorderedLinearProblem(J, b, c, d, f, g))
                sol = leaving_intact(() -> solve!(cache), J, b..., c..., d, f, g)
                x = [J reduce(hcat, b); reduce(hcat, c)' d] \ vcat(f, g)
                @test successful_retcode(sol)
                @test sol.v ≈ x[1:n] rtol = rtol
                @test sol.σ ≈ x[(n + 1):end] rtol = rtol
            end
        end
    end

    @testset "an update may reshape the state" begin
        # A matrix-free `J` acts on states of one shape. Bordering kept its operator for the old
        # shape when the length stayed the same: a wrong answer with a Success retcode.
        for (inner, rtol) in INNERS, alg in bordered_algorithms(inner), update in (:reinit, :prob)
            # Only a Krylov solver takes the matrix-free `J`. Assembly needs a matrix instead, and
            # applies it to the flattened state, whatever its shape.
            alg isa BorderingBLS && inner isa AbstractFactorization && continue
            J = alg isa BorderingBLS ? RowScaling() : rand(6, 6) + 6I
            # `J` on the flattened 3 x 2 state.
            Jflat = alg isa BorderingBLS ? kron(I(2), Diagonal(1.0:3.0)) : J
            cache = init(BorderedLinearProblem(J, rand(2, 3), rand(2, 3), 1.5, rand(2, 3), 0.7), alg)
            solve!(cache)
            b = rand(3, 2); c = rand(3, 2); f = rand(3, 2)
            update === :reinit ? reinit!(cache; b, c, f) :
                (cache.prob = BorderedLinearProblem(J, b, c, 1.5, f, 0.7))
            sol = leaving_intact(() -> solve!(cache), b, c, f)
            @test size(sol.v) == (3, 2)
            test_reference(sol, Jflat, b, c, 1.5, f, 0.7; rtol)
        end
    end

    @testset "an update cannot change the type of a part" begin
        # A cache's fields are typed at `init`. A tuple border of another length, or a wide
        # border for a single one, threw a `TypeError` from `setfield!` or a `MethodError`.
        n = 5
        for (inner, _) in INNERS, alg in bordered_algorithms(inner), (m1, m2) in ((2, 3), (1, 2), (2, 1)),
                update in (:reinit, :prob)
            old, new = random_parts(n, m1), random_parts(n, m2)
            cache = init(BorderedLinearProblem(old...), alg)
            sol = solve!(cache)
            names = fieldnames(typeof(cache))
            fields = map(name -> getfield(cache, name), names)
            @test_throws ArgumentError update === :reinit ? reinit!(cache; new.b, new.c, new.d, new.g) :
                (cache.prob = BorderedLinearProblem(old.J, new.b, new.c, new.d, old.f, new.g))
            # Nothing else changed: the cache holds the same objects and solves the old problem as before.
            @test all(map(===, fields, map(name -> getfield(cache, name), names)))
            isnothing(cache.inner) || @test !cache.inner.isfresh
            sol2 = solve!(cache)
            @test sol2.v == sol.v
            @test sol2.σ == sol.σ
        end
        # The error names the parts whose type changed and points to `init`.
        cache = init(BorderedLinearProblem(random_parts(n, 1)...), BorderingBLS())
        @test_throws ["d from Float64 to Int64", "call init"] reinit!(cache; d = 2)
    end

    @testset "a state that is not a vector" begin
        # A 2D problem keeps its state as a matrix. Requiring a vector would push
        # `vec`/`reshape` onto the caller, so the state shape is preserved end to end
        # and only the inner solve sees a flattened form.
        N = 4
        a = 3.0
        f2 = rand(N, N); b2 = rand(N, N); c2 = rand(N, N); d2 = 1.7; g2 = 0.3

        apply(v, u, p, t) = a .* v
        apply(w, v, u, p, t) = (w .= a .* v; w)
        J2 = FunctionOperator(apply, zeros(N, N), zeros(N, N); islinear = true)

        prob2 = BorderedLinearProblem(J2, b2, c2, d2, f2, g2)
        sol2 = leaving_intact(() -> solve(prob2, BorderingBLS(KrylovJL_GMRES())), b2, c2, f2)

        @test successful_retcode(sol2)
        # The state comes back in its own shape, not flattened.
        @test size(sol2.v) == size(f2)
        @test sol2.σ isa Number

        nn = N * N
        M2 = [a * Matrix(I, nn, nn) vec(b2); vec(c2)' fill(d2, 1, 1)]
        xref2 = M2 \ vcat(vec(f2), g2)
        @test vec(sol2.v) ≈ xref2[1:nn] rtol = 1.0e-8
        @test sol2.σ ≈ xref2[end] rtol = 1.0e-8
    end

    @testset "shape errors are caught" begin
        # The state fixes n, and b fixes the border width m; every other part must match them.
        # DirectBLS copied a misshapen J into its matrix entry by entry, then returned a wrong
        # answer with a Success retcode.
        n = 5
        J = rand(n, n); x = rand(n); wide = (rand(n), rand(n))
        for parts in (
                (rand(1, 4), rand(2), rand(2), 1.0, rand(2), 1.0),
                (rand(2, 2), rand(3), rand(3), 1.0, rand(3), 1.0),
                (rand(n, n + 1), x, x, 1.0, x, 1.0),
                (MatrixOperator(rand(n + 1, n + 1)), x, x, 1.0, x, 1.0),
                (J, rand(n + 1), x, 1.0, x, 1.0),
                (J, x, rand(n + 1), 1.0, x, 1.0),
                (J, x, x, 1.0, rand(n + 1), 1.0),
                (J, wide, x, 1.0, x, 1.0),
                (J, x, x, fill(1.0, 1, 1), x, 1.0),
                (J, x, x, 1.0, x, [1.0]),
                (J, wide, wide, rand(3, 3), x, rand(2)),
                (J, wide, wide, 1.0, x, rand(2)),
                (J, wide, wide, rand(2, 2), x, rand(3)),
                (J, wide, wide, rand(2, 2), x, (1.0,)),
                (J, wide, wide, rand(2, 2), x, reshape([1.0, 2.0], 1, 2)),
                (J, wide, wide, rand(2, 2), x, 1.0),
            )
            @test_throws DimensionMismatch BorderedLinearProblem(parts...)
        end
        # On a state that is not a vector, `J` acts on the state's own shape and is left to the
        # algorithm. Bordering applies this 2 x 2 `J` to each column of the 2 x 2 state, while
        # DirectBLS needs the 4 x 4 matrix of the whole map.
        prob = BorderedLinearProblem(rand(2, 2) + 2I, rand(2, 2), rand(2, 2), 1.0, rand(2, 2), 1.0)
        @test successful_retcode(solve(prob, BorderingBLS(KrylovJL_GMRES())))
        @test_throws DimensionMismatch init(prob, DirectBLS())
    end
end

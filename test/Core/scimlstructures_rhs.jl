using LinearSolve, LinearAlgebra, Test, Random
import SciMLStructures as SS

# A right-hand side that implements the SciMLStructures interface but is not an array
# used to fail in `__init` at `real(eltype(b))`, before any algorithm was reached.
# It is now canonicalized to a flat buffer and repacked. See SciML/LinearSolve.jl#1208.
#
# The type below is the parameter object from the SciMLStructures documentation.
mutable struct SubproblemParameters{P, Q, R}
    p::P
    q::Q
    r::R
end

mutable struct Parameters{P, C}
    subparams::P
    coeffs::C
end

SS.isscimlstructure(::Parameters) = true
SS.ismutablescimlstructure(::Parameters) = true
SS.hasportion(::SS.Tunable, ::Parameters) = true

function SS.canonicalize(::SS.Tunable, p::Parameters)
    buffer = vcat([subpar.p for subpar in p.subparams], vec(p.coeffs))
    repack = let p = p
        newbuffer -> SS.replace(SS.Tunable(), p, newbuffer)
    end
    return buffer, repack, false
end

function SS.replace(::SS.Tunable, p::Parameters, newbuffer)
    subparams = [
        SubproblemParameters(newbuffer[i], s.q, s.r)
            for (i, s) in enumerate(p.subparams)
    ]
    coeffs = reshape(
        view(newbuffer, (length(p.subparams) + 1):length(newbuffer)), size(p.coeffs)
    )
    return Parameters(subparams, coeffs)
end

function SS.replace!(::SS.Tunable, p::Parameters, newbuffer)
    for (s, v) in zip(p.subparams, newbuffer)
        s.p = v
    end
    copyto!(p.coeffs, view(newbuffer, (length(p.subparams) + 1):length(newbuffer)))
    return nothing
end

flatten(x) = first(SS.canonicalize(SS.Tunable(), x))

mutable struct AliasedParameters{T}
    values::Vector{T}
end

SS.isscimlstructure(::AliasedParameters) = true
SS.ismutablescimlstructure(::AliasedParameters) = true
SS.hasportion(::SS.Tunable, ::AliasedParameters) = true
SS.canonicalize(::SS.Tunable, p::AliasedParameters) =
    (p.values, AliasedParameters ∘ collect, true)
SS.replace(::SS.Tunable, ::AliasedParameters, values) = AliasedParameters(collect(values))
function SS.replace!(::SS.Tunable, p::AliasedParameters, values)
    copyto!(p.values, values)
    return p
end

struct TypedParameters{T}
    values::NTuple{2, T}
end

SS.isscimlstructure(::TypedParameters) = true
SS.ismutablescimlstructure(::TypedParameters) = false
SS.hasportion(::SS.Tunable, ::TypedParameters) = true
SS.canonicalize(::SS.Tunable, p::TypedParameters{T}) where {T} =
    (collect(p.values), TypedParameters{T} ∘ Tuple, false)
SS.replace(::SS.Tunable, ::TypedParameters{T}, values) where {T} =
    TypedParameters{T}(Tuple(values))

@testset "SciMLStructures right-hand side (#1208)" begin
    Random.seed!(1208)
    n = 5
    m = 10
    params() = Parameters(
        [SubproblemParameters(0.1i, 0.2i, 0.3i) for i in 1:n],
        cos.([0.1i + 0.33j for i in 1:n, j in 1:m])
    )
    p = params()
    N = length(flatten(p))
    A = rand(N, N) + N * I
    reference = A \ flatten(p)

    @testset "solves and comes back in the caller's type" begin
        for alg in (nothing, LUFactorization(), QRFactorization(), KrylovJL_GMRES())
            sol = alg === nothing ? solve(LinearProblem(A, p)) :
                solve(LinearProblem(A, p), alg)
            @test sol.retcode == LinearSolve.ReturnCode.Success
            @test sol.u isa Parameters
            @test flatten(sol.u) ≈ reference rtol = 1.0e-5
            # The structure is rebuilt, not flattened away.
            @test length(sol.u.subparams) == n
            @test size(sol.u.coeffs) == (n, m)
        end
    end

    # The solution is written into its own container, so solving must not clobber the
    # right-hand side the caller passed in.
    @testset "the right-hand side is not overwritten" begin
        q = params()
        before = copy(flatten(q))
        solve(LinearProblem(A, q), LUFactorization())
        @test flatten(q) == before
    end

    @testset "init and repeated solves" begin
        cache = init(LinearProblem(A, params()), KrylovJL_GMRES())
        @test flatten(solve!(cache).u) ≈ reference rtol = 1.0e-5

        # A new right-hand side has to be re-canonicalized into the flat cache.
        p2 = Parameters(
            [SubproblemParameters(0.5i, 0.2i, 0.3i) for i in 1:n], ones(n, m)
        )
        cache.b = p2
        sol = solve!(cache)
        @test sol.u isa Parameters
        @test flatten(sol.u) ≈ A \ flatten(p2) rtol = 1.0e-5

        # And a new matrix.
        A2 = rand(N, N) + 2N * I
        cache.A = A2
        @test flatten(solve!(cache).u) ≈ A2 \ flatten(p2) rtol = 1.0e-5
    end

    # `u0` seeds the flat cache, as it does for an array `b`, so a solve that starts
    # from `cache.u` (here GMRES with `WarmStart.Previous`) starts from it. It can be
    # given as the flat vector the solve runs on or in the caller's container type.
    @testset "u0 is the initial guess" begin
        q = params()
        x = A \ flatten(q)
        alg = KrylovJL_GMRES(warm_start = WarmStart.Previous)
        for u0 in (copy(x), SS.replace(SS.Tunable(), params(), copy(x)))
            cache = init(LinearProblem(A, q; u0), alg)
            @test cache.cache.u == x
            # Started from the solution, there is nothing left to iterate.
            sol = solve!(cache)
            @test sol.iters == 0
            @test flatten(sol.u) ≈ x
        end
    end

    @testset "an aliased u0 preserves the right-hand side" begin
        matrix = [2.0 0.0; 0.0 4.0]
        rhs = [2.0, 8.0]
        expected = matrix \ rhs
        alg = KrylovJL_GMRES(warm_start = WarmStart.Previous)
        for alias in (LinearAliasSpecifier(), LinearAliasSpecifier(alias_b = false)),
                make_guess in (AliasedParameters, values -> view(values, :))
            b = AliasedParameters(copy(rhs))
            cache = init(LinearProblem(matrix, b; u0 = make_guess(b.values)), alg; alias)
            for _ in 1:2
                sol = solve!(cache)
                @test sol.retcode == LinearSolve.ReturnCode.Success
                @test flatten(sol.u) ≈ expected
                @test flatten(b) == rhs
                @test flatten(cache.b) == cache.cache.b == rhs
            end
        end
    end

    @testset "u0 preserves solution precision" begin
        matrix = [3.0 0.0; 0.0 7.0]
        b = TypedParameters((2.0, 8.0))
        rhs = flatten(b)
        alg = KrylovJL_GMRES(warm_start = WarmStart.Previous)
        for u0 in (Float32[1, 1], TypedParameters((1.0f0, 1.0f0)))
            prob = LinearProblem(matrix, b; u0)
            for sol in (solve(prob), solve(prob, alg; reltol = 1.0e-12, abstol = 0.0))
                @test sol.retcode == LinearSolve.ReturnCode.Success
                @test sol.u isa typeof(b)
                @test norm(matrix * flatten(sol.u) - rhs) / norm(rhs) <= 1.0e-12
            end
        end
    end

    @testset "u0 uses the promoted right-hand side type" begin
        matrix = [3 0; 0 7]
        b = TypedParameters((2, 8))
        guess = Float32[0.5, 1.5]
        cache = init(LinearProblem(matrix, b; u0 = guess), LUFactorization())
        @test cache.cache.u == guess
        @test eltype(cache.cache.u) === Float64
    end

    @testset "u0 matches the flattened length" begin
        matrix = [3.0 0.0; 0.0 7.0]
        b = TypedParameters((2.0, 8.0))
        for u0 in ([1.0], [1.0, 1.0, 1.0])
            @test_throws DimensionMismatch init(LinearProblem(matrix, b; u0), LUFactorization())
        end
    end

    @testset "the cache exposes the flat problem it solves" begin
        cache = init(LinearProblem(A, params()), LUFactorization())
        @test cache.b isa Parameters
        @test cache.u isa Parameters
        # Forwarded from the inner flat cache.
        @test cache.maxiters == N
        @test cache.abstol isa Real
    end

    # Array right-hand sides must not be diverted through this path.
    @testset "ordinary arrays are unaffected" begin
        bvec = rand(N)
        sol = solve(LinearProblem(A, bvec), LUFactorization())
        @test sol.u isa Vector
        @test sol.u ≈ A \ bvec
    end
end

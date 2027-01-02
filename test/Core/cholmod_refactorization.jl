using LinearSolve, SparseArrays, LinearAlgebra, Random, Test

# Reused symbolic analysis is visible as the cache keeping the same pattern snapshot.
pattern(cache) = cache.cacheval isa Tuple ? cache.cacheval[2] :
    cache.cacheval.CHOLMODFactorization[2]

lap1(n) = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(2.0, n), 1 => fill(-1.0, n - 1))

# 3-D Laplacian: large enough fill that CHOLMOD picks its supernodal factorization.
function lap3(n)
    T, E = lap1(n), sparse(1.0I, n, n)
    return kron(T, E, E) + kron(E, T, E) + kron(E, E, T)
end

function hermitian_pattern(::Type{T}, n) where {T}
    Q = sprand(MersenneTwister(1), T, n, n, 3 / n)
    return sparse(Q + Q') + sparse(T(1) * I, n, n)
end

# Same stored pattern as `H`, with the diagonal replaced.
function with_diagonal(H, d)
    A = copy(H)
    for i in axes(A, 1)
        A[i, i] = d(i)
    end
    return A
end

function matches_fresh(cache, A, b, alg)
    cache.A = A
    sol = solve!(cache)
    ref = solve(LinearProblem(A, b), alg)
    @test sol.retcode == ref.retcode
    if ref.retcode == ReturnCode.Success
        @test sol.u ≈ ref.u rtol = sqrt(eps(real(eltype(b))))
    end
    return sol
end

wrappers(::Type{<:Real}) = (
    identity, A -> Symmetric(A, :U), A -> Symmetric(A, :L),
    A -> Hermitian(A, :U), A -> Hermitian(A, :L),
)
wrappers(::Type{<:Complex}) = (identity, A -> Hermitian(A, :U), A -> Hermitian(A, :L))

@static if Base.USE_GPL_LIBS
    @testset "CHOLMOD refactorization matches a fresh cache: $T" for T in (
            Float64, Float32, ComplexF64, ComplexF32,
        )
        n = 60
        H = hermitian_pattern(T, n)
        spd1 = with_diagonal(H, i -> T(20))
        spd2 = with_diagonal(H, i -> T(30 + i / n))
        indefinite = with_diagonal(H, i -> T(isodd(i) ? 20 : -20))
        singular = copy(spd1)
        nonzeros(singular) .= 0
        b = rand(MersenneTwister(2), T, n)

        for wrap in wrappers(T), alg in (CHOLMODFactorization(), nothing)
            # The default only picks CHOLMOD for wrapped matrices.
            alg === nothing && wrap === identity && continue
            cache = init(LinearProblem(wrap(spd1), b), alg)
            @test solve!(cache).retcode == ReturnCode.Success
            first_pattern = pattern(cache)

            matches_fresh(cache, wrap(spd2), b, alg)
            @test pattern(cache) === first_pattern

            for A in (indefinite, indefinite, spd1, spd2, singular, spd1, spd2)
                matches_fresh(cache, wrap(A), b, alg)
            end
        end
    end

    # `cholesky!` has no method for a complex `Symmetric`, which some versions of
    # `cholesky` accept when the values are real and others reject with an `ArgumentError`.
    # Before Julia 1.12 such a matrix has no working cacheval at all.
    @static if VERSION >= v"1.12"
        @testset "CHOLMOD complex Symmetric: $T" for T in (ComplexF64, ComplexF32)
            A1 = SparseMatrixCSC{T, Int}(lap1(30) + I)
            A2 = SparseMatrixCSC{T, Int}(lap1(30) + 2I)
            b = rand(MersenneTwister(7), T, 30)
            rejected = try
                cholesky(Symmetric(A1); check = false)
                false
            catch err
                err isa ArgumentError || rethrow()
                true
            end

            for uplo in (:U, :L), alg in (CHOLMODFactorization(), nothing)
                cache = init(LinearProblem(Symmetric(A1, uplo), b), alg)
                if rejected
                    @test_throws ArgumentError solve!(cache)
                    continue
                end
                for A in (A1, A2, A1)
                    cache.A = Symmetric(A, uplo)
                    sol = solve!(cache)
                    @test sol.retcode == ReturnCode.Success
                    @test sol.u ≈ Matrix(A) \ b
                end
                @test solve!(cache; adjoint = true).u ≈ Matrix(A1) \ b
            end
        end
    end

    @testset "CHOLMOD refactorization, supernodal" begin
        A0 = lap3(12)
        b = ones(size(A0, 1))
        cache = init(LinearProblem(Symmetric(A0 + 0.1I), b), CHOLMODFactorization())
        solve!(cache)
        first_pattern = pattern(cache)
        matches_fresh(cache, Symmetric(A0 + 0.7I), b, CHOLMODFactorization())
        @test pattern(cache) === first_pattern
        matches_fresh(cache, Symmetric(A0 - 3.0I), b, CHOLMODFactorization())
        matches_fresh(cache, Symmetric(A0 + 0.2I), b, CHOLMODFactorization())
    end

    @testset "CHOLMOD pattern changes" begin
        alg = CHOLMODFactorization()
        n = 40
        b = rand(MersenneTwister(3), n)
        tridiagonal = lap1(n) + I
        # Same number of stored entries as `tridiagonal`, in different places.
        p = randperm(MersenneTwister(4), n)
        permuted = tridiagonal[p, p]
        @test nnz(permuted) == nnz(tridiagonal)
        denser = tridiagonal + sparse([1, n], [n, 1], [0.1, 0.1], n, n)

        for wrap in (identity, Symmetric)
            cache = init(LinearProblem(wrap(tridiagonal), b), alg)
            solve!(cache)
            for A in (permuted, tridiagonal, denser, tridiagonal)
                previous = pattern(cache)
                matches_fresh(cache, wrap(A), b, alg)
                @test pattern(cache) !== previous
            end

            # The caller overwrites the index arrays of the matrix the cache has seen.
            A = copy(tridiagonal)
            cache = init(LinearProblem(wrap(A), b), alg; alias_A = true)
            solve!(cache)
            previous = pattern(cache)
            copyto!(SparseArrays.getcolptr(A), SparseArrays.getcolptr(permuted))
            copyto!(rowvals(A), rowvals(permuted))
            copyto!(nonzeros(A), nonzeros(permuted))
            matches_fresh(cache, wrap(A), b, alg)
            @test pattern(cache) !== previous
        end

        # Only `uplo` changes, and the two triangles hold different matrices.
        A = tridiagonal + sparse(UpperTriangular(tridiagonal))
        cache = init(LinearProblem(Symmetric(A, :U), b), alg)
        solve!(cache)
        for uplo in (:L, :U)
            previous = pattern(cache)
            matches_fresh(cache, Symmetric(A, uplo), b, alg)
            @test pattern(cache) !== previous
        end

        # An unwrapped matrix that stops being symmetric is rejected, as by a fresh cache.
        cache = init(LinearProblem(tridiagonal, b), alg)
        solve!(cache)
        nonsymmetric = copy(tridiagonal)
        nonsymmetric[1, 2] = 0.5
        @test_throws ArgumentError solve(LinearProblem(nonsymmetric, b), alg)
        cache.A = nonsymmetric
        @test_throws ArgumentError solve!(cache)
        matches_fresh(cache, 2tridiagonal, b, alg)
    end

    @testset "CHOLMOD cache reuse paths" begin
        alg = CHOLMODFactorization()
        A1 = Symmetric(lap1(30) + I)
        A2 = Symmetric(lap1(30) + 2I)
        b = rand(MersenneTwister(5), 30)

        cache = init(LinearProblem(A1, b), alg)
        solve!(cache)
        reinit!(cache; A = A2)
        @test solve!(cache).u ≈ Matrix(A2) \ b
        @test solve!(cache; adjoint = true).u ≈ Matrix(A2) \ b
        default = init(LinearProblem(A2, b))
        solve!(default)
        @test solve!(default; adjoint = true).u ≈ Matrix(A2) \ b

        # A factor someone else holds is not overwritten by the next refactorization.
        held = cache.cacheval[1]
        cache.A = A1
        solve!(cache)
        @test held \ b ≈ Matrix(A2) \ b

        # A `deepcopy`d cache does not refactorize from the factor it shares with the original.
        copied = deepcopy(cache)
        # The copy drops the pattern, so no address or `objectid` can bring reuse back.
        @test isempty(pattern(copied).colptr)
        @test isempty(pattern(deepcopy(copied)).colptr)
        previous = pattern(copied)
        copied.A = A2
        @test solve!(copied).u ≈ Matrix(A2) \ b
        @test pattern(copied) !== previous
        cache.isfresh = false
        @test solve!(cache).u ≈ Matrix(A1) \ b

        # A null `live` pointer, which is what `Serialization` reads back beside a
        # factor without CHOLMOD memory, stops that factor from being refactorized.
        p = pattern(cache)
        dead = typeof(p)(p.uplo, p.size, p.colptr, p.rowval, C_NULL)
        cache.cacheval = (cache.cacheval[1], dead)
        cache.A = A2
        @test solve!(cache).u ≈ Matrix(A2) \ b
        @test pattern(cache) !== dead
        @test pattern(cache).live != C_NULL
    end
end

# A custom `init_cacheval` that returns a bare CHOLMOD factor. It is selected by its `Pl`,
# so that it does not replace the package's method for the other testsets.
@static if Base.USE_GPL_LIBS
    const SparseInt32 = SparseMatrixCSC{Float64, Int32}
    struct BareFactorPl end

    function LinearSolve.init_cacheval(
            ::CHOLMODFactorization, A::Union{SparseInt32, Symmetric{Float64, SparseInt32}},
            b, u, Pl::BareFactorPl, Pr, maxiters::Int, abstol, reltol,
            verbose::Union{LinearSolve.LinearVerbosity, Bool},
            assumptions::LinearSolve.OperatorAssumptions
        )
        return cholesky(A; check = false)
    end

    # The pattern has to be kept in the matrix's own index type.
    @testset "CHOLMOD refactorization, Int32 indices: $T" for T in (Float64, ComplexF64)
        H = hermitian_pattern(T, 40)
        spd1, spd2 = with_diagonal(H, i -> T(20)), with_diagonal(H, i -> T(30))
        indefinite = with_diagonal(H, i -> T(isodd(i) ? 20 : -20))
        b = rand(MersenneTwister(8), T, 40)

        for wrap in wrappers(T), alg in (CHOLMODFactorization(), nothing)
            alg === nothing && wrap === identity && continue
            narrow(A) = wrap(SparseMatrixCSC{T, Int32}(A))
            cache = init(LinearProblem(narrow(spd1), b), alg)
            solve!(cache)
            first_pattern = pattern(cache)
            matches_fresh(cache, narrow(spd2), b, alg)
            @test pattern(cache) === first_pattern
            @test eltype(first_pattern.colptr) == Int32
            for A in (indefinite, spd1, spd2)
                matches_fresh(cache, narrow(A), b, alg)
            end
        end
    end

    @testset "CHOLMOD bare factor cacheval" begin
        A1 = SparseInt32(lap1(30) + I)
        A2 = SparseInt32(lap1(30) + 2I)
        b = rand(MersenneTwister(6), 30)

        for (wrap, alg) in ((identity, CHOLMODFactorization()), (Symmetric, nothing))
            cache = init(LinearProblem(wrap(A1), b), alg; Pl = BareFactorPl())
            @test (alg === nothing ? cache.cacheval.CHOLMODFactorization : cache.cacheval) isa
                SparseArrays.CHOLMOD.Factor
            for A in (A1, A2)
                cache.A = wrap(A)
                sol = solve!(cache)
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ Matrix(A) \ b
            end
            @test solve!(cache; adjoint = true).u ≈ Matrix(A2) \ b
        end
    end
end

using LinearSolve, LinearAlgebra, SparseArrays, Test, Random

# `LowRankUpdatedMatrix` carries `A + U C V'`, so the update is part of the problem rather
# than the algorithm. The solve factorizes `A` once and applies the Woodbury identity.
# See SciML/LinearSolve.jl#136.
@testset "Low-rank updated matrix (#136)" begin
    Random.seed!(136)
    n = 40
    k = 3

    formed(A, U, V, C) = C === I ? Matrix(A) + U * V' : Matrix(A) + U * C * V'
    asmat(x, n) = x isa AbstractVector ? reshape(x, n, 1) : x

    @testset "matches the assembled matrix" begin
        for (name, U, V, C) in (
                ("rank-1 vectors", rand(n), rand(n), I),
                ("rank-k matrices", rand(n, k), rand(n, k), I),
                ("with a middle factor", rand(n, k), rand(n, k), rand(k, k) + k * I),
            )
            @testset "$name" begin
                A = rand(n, n) + n * I
                b = rand(n)
                ref = formed(A, asmat(U, n), asmat(V, n), C) \ b

                sol = solve(LinearProblem(LowRankUpdatedMatrix(A, U, V; C = C), b))
                @test sol.retcode == LinearSolve.ReturnCode.Success
                @test sol.u ≈ ref rtol = 1.0e-9
            end
        end
    end

    @testset "behaves as a matrix" begin
        A = rand(n, n) + n * I
        U = rand(n, k)
        V = rand(n, k)
        M = LowRankUpdatedMatrix(A, U, V)
        dense = A + U * V'

        @test size(M) == (n, n)
        @test size(M, 1) == n
        @test eltype(M) == Float64
        @test M[3, 7] ≈ dense[3, 7]
        x = rand(n)
        @test M * x ≈ dense * x rtol = 1.0e-10
        y = similar(x)
        @test mul!(y, M, x) ≈ dense * x rtol = 1.0e-10
    end

    @testset "rejects mismatched shapes" begin
        A = rand(n, n) + n * I
        @test_throws DimensionMismatch LowRankUpdatedMatrix(A, rand(n + 1), rand(n))
        @test_throws DimensionMismatch LowRankUpdatedMatrix(A, rand(n), rand(n + 1))
        @test_throws DimensionMismatch LowRankUpdatedMatrix(A, rand(n, 2), rand(n, 3))
    end

    @testset "the factorization is reused across right-hand sides" begin
        A = rand(n, n) + n * I
        U = rand(n, k)
        V = rand(n, k)
        dense = A + U * V'

        cache = init(LinearProblem(LowRankUpdatedMatrix(A, U, V), rand(n)))
        solve!(cache)
        for _ in 1:3
            b = rand(n)
            cache.b = b
            @test solve!(cache).u ≈ dense \ b rtol = 1.0e-9
        end
    end

    # Numerical agreement alone does not show the Woodbury path ran: assembling the sum and
    # factorizing it densely gives the same answer. `__init` copies the matrix unless the
    # caller aliases it, and without a `copy` method the wrapper was materialized
    # elementwise into a dense `Matrix`, so every solve silently took the generic path.
    @testset "the low-rank path is actually taken" begin
        A = rand(n, n) + n * I
        U = rand(n, k)
        V = rand(n, k)
        M = LowRankUpdatedMatrix(A, U, V)

        @test copy(M) isa LowRankUpdatedMatrix
        @test copy(M) ≈ A + U * V'

        cache = init(LinearProblem(M, rand(n)), LUFactorization())
        @test cache.A isa LowRankUpdatedMatrix
        solve!(cache)
        @test cache.cacheval isa LinearSolve.LowRankUpdatedCache
    end

    # Every algorithm the type advertises has to reach `do_factorization`. Three of the
    # originally listed ones route through their own `solve!` instead and threw a
    # `MethodError`, so the list and the behaviour are pinned together here.
    @testset "every advertised factorization solves" begin
        spd = (X = rand(n, n); X'X + n * I)
        sym = (X = rand(n, n); Symmetric(X + X' + n * I))
        bases = Dict(
            LUFactorization => rand(n, n) + n * I,
            QRFactorization => rand(n, n) + n * I,
            SVDFactorization => rand(n, n) + n * I,
            CholeskyFactorization => spd,
            BunchKaufmanFactorization => sym,
        )
        @test Set(LinearSolve._LOWRANK_ALGS) == Set(keys(bases))

        for Alg in LinearSolve._LOWRANK_ALGS
            @testset "$(nameof(Alg))" begin
                A = bases[Alg]
                U = rand(n, k)
                V = rand(n, k)
                b = rand(n)
                cache = init(LinearProblem(LowRankUpdatedMatrix(A, U, V), b), Alg())
                sol = solve!(cache)
                @test cache.cacheval isa LinearSolve.LowRankUpdatedCache
                @test sol.u ≈ (Matrix(A) + U * V') \ b rtol = 1.0e-8
            end
        end
    end

    # A matrix-free method needs no factorization at all: `mul!` is enough, so the wrapper
    # goes straight through without ever being assembled.
    @testset "a Krylov method consumes the wrapper directly" begin
        A = rand(n, n) + n * I
        U = rand(n, k)
        V = rand(n, k)
        b = rand(n)
        M = LowRankUpdatedMatrix(A, U, V)
        for alg in (KrylovJL_GMRES(), SimpleGMRES())
            sol = solve(LinearProblem(M, b), alg)
            @test sol.u ≈ (A + U * V') \ b rtol = 1.0e-6
        end
    end

    # The point of the type: a dense update to a sparse base would otherwise assemble to a
    # dense matrix and force a dense factorization.
    @testset "a sparse base keeps its factorization" begin
        m = 200
        A = spdiagm(-1 => -ones(m - 1), 0 => 4ones(m), 1 => -ones(m - 1))
        u = rand(m)
        v = rand(m)
        b = rand(m)
        cache = init(LinearProblem(LowRankUpdatedMatrix(A, u, v), b))
        sol = solve!(cache)
        @test sol.u ≈ (Matrix(A) + u * v') \ b rtol = 1.0e-8
        # The sparse factorization of `A` is what has to survive, not just the answer.
        @test cache.cacheval.fact isa SparseArrays.UMFPACK.UmfpackLU
    end

    # An update that makes the whole matrix singular shows up as a singular capacitance
    # matrix, and has to be reported rather than returned as a wrong answer.
    @testset "singular base and singular update" begin
        A = Matrix{Float64}(I, 4, 4)
        u = [1.0, 0, 0, 0]
        v = [-1.0, 0, 0, 0]
        sol = solve(LinearProblem(LowRankUpdatedMatrix(A, u, v), rand(4)))
        @test sol.retcode == ReturnCode.Singular

        A[1, 1] = 0.0
        b = ones(4)
        M = LowRankUpdatedMatrix(A, u, u)
        @test Matrix(M) == Matrix{Float64}(I, 4, 4)
        @test solve(LinearProblem(M, b), LUFactorization()).retcode == ReturnCode.Failure
    end

    # Assigning a new wrapper marks the cache fresh and refactorizes `A`. A new
    # update with the same base only needs `A \ U` and the capacitance LU.
    @testset "update_lowrank! reuses the factorization of A" begin
        A = rand(n, n) + n * I
        U = rand(n, k)
        V = rand(n, k)
        b = rand(n)
        cache = init(LinearProblem(LowRankUpdatedMatrix(A, U, V), b), LUFactorization())
        solve!(cache)
        fact = cache.cacheval.fact

        U2 = rand(n, k)
        V2 = rand(n, k)
        update_lowrank!(cache, U2, V2)
        @test cache.cacheval.fact === fact
        @test cache.isfresh == false
        @test cache.A.U == U2
        @test cache.A.V == V2
        @test solve!(cache).u ≈ (A + U2 * V2') \ b rtol = 1.0e-9

        C = rand(k, k) + k * I
        ccache = init(
            LinearProblem(LowRankUpdatedMatrix(A, U, V; C = C), b), LUFactorization()
        )
        solve!(ccache)
        cfact = ccache.cacheval.fact
        C2 = rand(k, k) + k * I
        update_lowrank!(ccache, U2, V2; C = C2)
        @test ccache.cacheval.fact === cfact
        @test solve!(ccache).u ≈ (A + U2 * C2 * V2') \ b rtol = 1.0e-9

        cache.A = LowRankUpdatedMatrix(A, rand(n, k), rand(n, k))
        @test cache.isfresh == true
        solve!(cache)
        @test cache.cacheval.fact !== fact

        m = 80
        As = spdiagm(-1 => -ones(m - 1), 0 => 4ones(m), 1 => -ones(m - 1))
        bs = rand(m)
        us = rand(m)
        vs = rand(m)
        scache = init(LinearProblem(LowRankUpdatedMatrix(As, us, vs), bs))
        solve!(scache)
        sfact = scache.cacheval.fact
        us2 = rand(m)
        vs2 = rand(m)
        update_lowrank!(scache, us2, vs2)
        @test scache.cacheval.fact === sfact
        @test scache.cacheval.fact isa SparseArrays.UMFPACK.UmfpackLU
        @test solve!(scache).u ≈ (Matrix(As) + us2 * vs2') \ bs rtol = 1.0e-8
    end

    @testset "update_lowrank! matches a fresh solve" begin
        A = rand(n, n) + n * I
        b = rand(n)
        cache = init(
            LinearProblem(LowRankUpdatedMatrix(A, rand(n), rand(n)), b),
            LUFactorization()
        )
        solve!(cache)
        u2 = rand(n)
        v2 = rand(n)
        update_lowrank!(cache, u2, v2)
        @test solve!(cache).u ≈ (A + u2 * v2') \ b rtol = 1.0e-9

        spd = (X = rand(n, n); X'X + n * I)
        Us = rand(n, k)
        Vs = rand(n, k)
        scache = init(
            LinearProblem(LowRankUpdatedMatrix(spd, Us, Vs), b),
            CholeskyFactorization()
        )
        solve!(scache)
        sfact = scache.cacheval.fact
        Us2 = rand(n, k)
        Vs2 = rand(n, k)
        update_lowrank!(scache, Us2, Vs2)
        @test scache.cacheval.fact === sfact
        @test solve!(scache).u ≈ (spd + Us2 * Vs2') \ b rtol = 1.0e-8
    end

    @testset "update_lowrank! keeps view-backed factors" begin
        A = [4.0 1.0; 1.0 3.0]
        u = [1.0, 0.0]
        v = [1.0, 1.0]
        b = [1.0, 2.0]
        Cp = [2.0;;]
        Cp2 = [3.0;;]
        cache = init(
            LinearProblem(LowRankUpdatedMatrix(A, u, v; C = view(Cp, 1:1, 1:1)), b),
            LUFactorization()
        )
        solve!(cache)
        fact = cache.cacheval.fact
        parent2 = copy(Cp2)
        update_lowrank!(cache, u, v; C = view(parent2, 1:1, 1:1))
        parent2 .= 100.0
        @test cache.cacheval.fact === fact
        @test typeof(cache.A.C) === typeof(view(Cp, 1:1, 1:1))
        @test solve!(cache).u ≈ (A + u * 3.0 * v') \ b rtol = 1.0e-9
    end

    @testset "update_lowrank! rejects a non-low-rank cache" begin
        cache = init(LinearProblem(rand(n, n) + n * I, rand(n)), LUFactorization())
        @test_throws ArgumentError update_lowrank!(cache, rand(n), rand(n))
        A = rand(n, n) + n * I
        lcache = init(LinearProblem(LowRankUpdatedMatrix(A, rand(n), rand(n)), rand(n)))
        @test_throws DimensionMismatch update_lowrank!(lcache, rand(n + 1), rand(n))
    end

    @testset "update_lowrank! preserves cache state on failed updates" begin
        A = [4.0 1.0; 1.0 3.0]
        b = [1.0, 2.0]
        U = [1.0; 0.0;;]
        V = [1.0; 1.0;;]
        C = [2.0;;]
        ref_orig = (A + U * C * V') \ b

        cache = init(
            LinearProblem(LowRankUpdatedMatrix(A, U, V; C = C), b),
            LUFactorization()
        )
        @test solve!(cache).u ≈ ref_orig rtol = 1.0e-12
        M_orig = cache.A
        cv_orig = cache.cacheval
        fact_orig = cv_orig.fact

        # Singular C with distinct U and V must not corrupt the warm cache.
        U_bad = [0.0; 1.0;;]
        V_bad = [2.0; -1.0;;]
        @test_throws SingularException update_lowrank!(cache, U_bad, V_bad; C = [0.0;;])
        @test cache.isfresh == false
        @test cache.A === M_orig
        @test cache.cacheval === cv_orig
        @test cache.A.U == U
        @test cache.A.V == V
        @test cache.A.C == C
        sol_after = solve!(cache)
        @test sol_after.retcode == ReturnCode.Success
        @test sol_after.u ≈ ref_orig rtol = 1.0e-12

        # Mismatched size(C) (same rank k) must likewise leave the cache intact.
        @test_throws DimensionMismatch update_lowrank!(
            cache, U_bad, V_bad; C = Matrix{Float64}(I, 2, 2)
        )
        @test cache.isfresh == false
        @test cache.A === M_orig
        @test cache.cacheval === cv_orig
        sol_after = solve!(cache)
        @test sol_after.retcode == ReturnCode.Success
        @test sol_after.u ≈ ref_orig rtol = 1.0e-12

        # Mismatched size(C) with a rank change must also leave the cache intact.
        U2 = [1.0 0.0; 0.0 1.0]
        V2 = [0.5 -0.5; 1.0 0.5]
        @test_throws DimensionMismatch update_lowrank!(cache, U2, V2; C = [1.0;;])
        @test cache.isfresh == false
        @test cache.A === M_orig
        @test cache.cacheval === cv_orig
        sol_after = solve!(cache)
        @test sol_after.retcode == ReturnCode.Success
        @test sol_after.u ≈ ref_orig rtol = 1.0e-12

        # A subsequent valid update succeeds, reuses the base factor, and matches fresh.
        C_ok = [3.0;;]
        update_lowrank!(cache, U_bad, V_bad; C = C_ok)
        @test cache.isfresh == false
        @test cache.cacheval.fact === fact_orig
        ref_ok = (A + U_bad * C_ok * V_bad') \ b
        sol_ok = solve!(cache)
        @test sol_ok.retcode == ReturnCode.Success
        @test sol_ok.u ≈ ref_ok rtol = 1.0e-12

        # Cold/fresh cache keeps matrix assignment and invalidation flags coherent.
        cold = init(
            LinearProblem(LowRankUpdatedMatrix(A, U, V; C = C), b),
            LUFactorization()
        )
        @test cold.isfresh == true
        update_lowrank!(cold, U_bad, V_bad; C = C_ok)
        @test cold.isfresh == true
        @test cold.precsisfresh == true
        @test cold.A.U == U_bad
        @test cold.A.V == V_bad
        @test cold.A.C == C_ok
        @test solve!(cold).u ≈ ref_ok rtol = 1.0e-12
    end
end

using LinearSolve, LinearAlgebra, SparseArrays, Test

@testset "KLU re-pivoting frees the replaced numeric factorization" begin
    KLU = LinearSolve.KLU
    m = 20
    T = spdiagm(-1 => fill(-1.0, m - 1), 0 => fill(2.0, m), 1 => fill(-1.0, m - 1))
    A = kron(T, sparse(I, m, m)) + kron(sparse(I, m, m), T)
    x = collect(range(-1.0, 1.0; length = size(A, 1)))
    b = A * x
    # `memusage` is the memory KLU currently holds for this object's `common`.
    for Tv in (Float64, ComplexF64), Ti in unique((Int32, Int))
        F = KLU.klu(SparseMatrixCSC{Tv, Ti}(A))
        used = F.common.memusage
        for _ in 1:3
            KLU.klu_factor!(F)
            @test F.common.memusage == used
            @test F \ b ≈ x
        end
    end
    # Through `solve!`: each matrix has a different diagonal entry stored as zero. Some
    # refactorizations with the cached pivots are singular, causing `solve!` to re-pivot.
    cache = init(LinearProblem(A, b), KLUFactorization())
    solve!(cache)
    used = cache.cacheval.common.memusage
    repivots = 0
    for j in 1:m
        Z = copy(A)
        Z[j, j] = 0.0  # stays a stored entry
        numeric = cache.cacheval._numeric
        cache.A = Z
        cache.b = Z * x
        sol = solve!(cache)
        repivots += cache.cacheval._numeric != numeric
        @test SciMLBase.successful_retcode(sol)
        @test Z * sol.u ≈ cache.b
    end
    # How many of these refactorizations are singular depends on KLU's pivoting; the
    # `klu_factor!` loop above is the exact check.
    @test repivots >= 2
    # One numeric factorization is alive at a time; the pivots, and so the fill, may differ.
    @test cache.cacheval.common.memusage < 2 * used
end

@testset "KLU pointer self-assignment and clearing" begin
    KLU = LinearSolve.KLU
    for Tv in (Float64, ComplexF64), Ti in unique((Int32, Int))
        A = SparseMatrixCSC{Tv, Ti}(sparse(Tv[2 1; 1 3]))
        x = Tv[1, 2]
        b = A * x
        F = KLU.klu(A)
        used = F.common.memusage
        symbolic = F._symbolic

        # Assigning either pointer to itself must keep its allocation and factors valid.
        F._numeric = F._numeric
        @test F.common.memusage == used
        @test F \ b ≈ x
        F._symbolic = F._symbolic
        @test F.common.memusage == used
        @test F \ b ≈ x

        # Clearing the numeric object retains its symbolic analysis for refactorization.
        F._numeric = C_NULL
        @test F._numeric == C_NULL
        @test F._symbolic == symbolic
        symbolic_used = F.common.memusage
        @test 0 < symbolic_used < used
        F._numeric = C_NULL
        @test F.common.memusage == symbolic_used
        KLU.klu_factor!(F)
        @test F.common.memusage == used
        @test F \ b ≈ x

        # Clearing the analysis also releases the numeric object that depends on it.
        F._symbolic = C_NULL
        @test F._symbolic == C_NULL
        @test F._numeric == C_NULL
        @test F.common.memusage == 0
        F._symbolic = C_NULL
        @test F.common.memusage == 0
        KLU.klu_factor!(F)
        @test F.common.memusage == used
        @test F \ b ≈ x
        finalize(F)
        @test F.common.memusage == 0
        finalize(F)
        @test F.common.memusage == 0
    end
end

@testset "KLU refactorization refreshes unstable pivots" begin
    for T in (Float64, ComplexF64), Ti in unique((Int32, Int))
        A = SparseMatrixCSC{T, Ti}(sparse(T[1 1; 1 2]))
        expected = T[1, 2]
        cache = init(LinearProblem(A, A * expected), KLUFactorization())
        @test solve!(cache).u ≈ expected
        for pivot in (1.0e-10, 1.0e-16, 1.0e-20, 0.0, 1.0)
            A = SparseMatrixCSC{T, Ti}(sparse(T[1 1; 1 2]))
            A[1, 1] = pivot
            cache.A = A
            cache.b = A * expected
            solution = solve!(cache)
            @test SciMLBase.successful_retcode(solution)
            @test solution.u ≈ expected rtol = 1.0e-12 atol = 1.0e-12
            @test A * solution.u ≈ cache.b rtol = 1.0e-12 atol = 1.0e-12
        end
    end
end

@testset "KLU refactorization detects a zero pivot with a stored zero" begin
    for T in (Float64, ComplexF64), Ti in unique((Int32, Int))
        A = SparseMatrixCSC{T, Ti}(spdiagm(0 => T[1, 2]))
        b = T[4, 6]
        cache = init(LinearProblem(A, b), KLUFactorization())
        @test solve!(cache).retcode === ReturnCode.Success

        singular = copy(A)
        nonzeros(singular)[2] = zero(T)
        cache.A = singular
        @test solve!(cache).retcode === ReturnCode.Singular
        @test solve!(cache).retcode === ReturnCode.Singular

        cache.A = copy(A)
        @test solve!(cache).retcode === ReturnCode.Success
        @test solve!(cache).u ≈ T[4, 3]
    end
end

@testset "KLU diagnoses a singular multi-row block" begin
    for T in (Float64, ComplexF64), Ti in unique((Int32, Int))
        A = SparseMatrixCSC{T, Ti}(sparse(T[2 1; 1 4]))
        singular = SparseMatrixCSC{T, Ti}(sparse(ones(T, 2, 2)))
        b = T[3, 5]
        alg = KLUFactorization()
        @test solve(LinearProblem(copy(singular), copy(b)), alg).retcode === ReturnCode.Singular

        cache = init(LinearProblem(copy(A), copy(b)), alg)
        @test solve!(cache).retcode === ReturnCode.Success
        cache.A = singular
        @test solve!(cache).retcode === ReturnCode.Singular
        @test solve!(cache).retcode === ReturnCode.Singular

        cache.A = copy(A)
        sol = solve!(cache)
        @test sol.retcode === ReturnCode.Success
        @test sol.u ≈ ones(T, 2)
        cache.b = T[NaN, 5]
        @test solve!(cache).retcode === ReturnCode.Failure
    end
end

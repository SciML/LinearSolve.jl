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
        # A new symbolic analysis frees the old analysis and its numeric factorization.
        for _ in 1:3
            KLU.klu_analyze!(F)
            KLU.klu_factor!(F)
            @test F.common.memusage == used
            @test F \ b ≈ x
        end
    end
    # Through `solve!`: each matrix has a different diagonal entry stored as zero, so the
    # refactorization with the cached pivots is singular and `solve!` re-pivots.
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

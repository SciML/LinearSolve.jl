using LinearSolve, LinearAlgebra, SparseArrays, Test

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

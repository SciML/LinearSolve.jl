using LinearSolve, LinearAlgebra, SparseArrays, Test
using SciMLOperators: MatrixOperator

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

struct NonCSCMatrix{T} <: SparseArrays.AbstractSparseMatrix{T, Int}
    data::SparseMatrixCSC{T, Int}
end

Base.size(A::NonCSCMatrix) = size(A.data)
Base.getindex(A::NonCSCMatrix, i::Int, j::Int) = A.data[i, j]
SparseArrays.nonzeros(A::NonCSCMatrix) = nonzeros(A.data)

@testset "KLU solve inputs and outputs" begin
    @testset "KLU solves into padded matrix views" begin
        expected = [2.0 4.0; -1.0 -2.0]
        for T in (Float32, Float64)
            A = sparse(T[3 1; 2 5])
            B = T[5 10; -1 -2]
            parent = fill(-99.0, 3, 2)
            u0 = view(parent, 1:2, :)
            sol = solve(LinearProblem(A, B; u0), KLUFactorization())
            @test SciMLBase.successful_retcode(sol)
            @test sol.u === u0
            @test sol.u ≈ expected
            @test parent[3, :] == [-99.0, -99.0]
        end
    end

    @testset "KLU solves into a strided vector view" begin
        A = sparse([3.0 1.0; 2.0 5.0])
        b = [5.0, -1.0]
        expected = [2.0, -1.0]
        storage = fill(-99.0, 4)
        u0 = view(storage, 1:2:3)
        sol = solve(LinearProblem(A, b; u0), KLUFactorization())
        @test SciMLBase.successful_retcode(sol)
        @test sol.u === u0
        @test sol.u ≈ expected
        @test storage[2:2:4] == [-99.0, -99.0]
    end

    @testset "KLU requires CSC storage" begin
        for T in (Float32, ComplexF32)
            A = sparse(T[3 1; 2 5])
            b = T[5, -1]
            @test_throws ArgumentError init(LinearProblem(NonCSCMatrix(A), b), KLUFactorization())
            sol = solve(LinearProblem(MatrixOperator(A), b), KLUFactorization())
            @test SciMLBase.successful_retcode(sol)
            @test sol.u ≈ T[2, -1]
        end
    end

    @testset "KLU solves complex systems with real right-hand sides" begin
        A = sparse(ComplexF32[im 0; 0 1])
        b = Float32[1, 2]
        expected = ComplexF32[-im, 2]
        for operator in (A, MatrixOperator(A))
            sol = solve(LinearProblem(operator, b), KLUFactorization())
            @test SciMLBase.successful_retcode(sol)
            @test eltype(sol.u) === ComplexF32
            @test sol.u ≈ expected
        end

        batched = solve(LinearProblem(A, hcat(b, 2b)), KLUFactorization())
        @test SciMLBase.successful_retcode(batched)
        @test eltype(batched.u) === ComplexF32
        @test batched.u ≈ hcat(expected, 2expected)

        u0 = zeros(ComplexF64, 2)
        explicit = solve(LinearProblem(A, b; u0), KLUFactorization())
        @test SciMLBase.successful_retcode(explicit)
        @test explicit.u === u0
        @test explicit.u ≈ expected
    end
end

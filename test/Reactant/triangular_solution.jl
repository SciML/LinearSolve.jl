using LinearAlgebra: UnitLowerTriangular, UnitUpperTriangular
using LinearSolve
using Reactant
using Test

function triangular_solution(A, b, wrap = UnitLowerTriangular)
    return solve(LinearProblem(wrap(A), b), DirectLdiv!()).u
end

@testset "empty unit-triangular right-hand sides" begin
    for (order, shape) in ((3, (3, 0)), (0, (0,)))
        @testset "RHS shape $shape" begin
            A = Reactant.to_rarray(zeros(Float64, order, order))
            b = Reactant.to_rarray(zeros(Float64, shape))
            u = Array(@jit triangular_solution(A, b, UnitUpperTriangular))
            @test size(u) == shape
            @test eltype(u) === Float64
        end
    end

    A = Reactant.to_rarray(zeros(Float64, 3, 3))
    b = Reactant.to_rarray(zeros(Float64, 2, 0))
    @test_throws DimensionMismatch @jit triangular_solution(A, b, UnitUpperTriangular)
end

@testset "native unit-triangular solution array" begin
    A = Reactant.to_rarray(Float32[0 2; 3 0])
    b = Reactant.to_rarray(Float32[1, 3])
    @test Array(@jit triangular_solution(A, b)) == Float32[1, 0]
end

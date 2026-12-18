using LinearSolve, LinearAlgebra, SparseArrays, Test

matrix_storage(A::Union{Transpose, Adjoint}) = parent(A)
matrix_storage(A::SparseMatrixCSC) = nonzeros(A)

@testset "Matrix assignment honors the aliasing choice" begin
    @testset "alias_A = $alias_A" for alias_A in (nothing, false, true)
        cache = init(
            LinearProblem([2.0 1.0; 1.0 3.0], [6.0, 8.0]), QRFactorization();
            alias = LinearAliasSpecifier(; alias_A)
        )
        solve!(cache)

        A = [4.0 1.0; 2.0 3.0]
        original = copy(A)
        cache.A = A
        @test (cache.A === A) == (alias_A === true)
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [1.0, 2.0]

        if alias_A !== true
            @test A == original
            A .= 2 .* original
            @test solve!(cache).u ≈ [1.0, 2.0]

            cache.A = A
            @test solve!(cache).u ≈ [0.5, 1.0]
            @test A == 2 .* original
        end
    end

    @testset "Non-aliased $wrap coefficient storage" for (wrap, alg) in (
            (transpose, GenericFactorization()),
            (adjoint, GenericFactorization()),
            (sparse, UMFPACKFactorization()),
        )
        A = wrap([4.0 1.0; 2.0 3.0])
        cache = init(
            LinearProblem(A, A * [1.0, 2.0]), alg;
            alias = LinearAliasSpecifier(alias_A = false)
        )
        @test matrix_storage(cache.A) !== matrix_storage(A)

        A2 = wrap([8.0 2.0; 4.0 6.0])
        cache.A = A2
        @test typeof(cache.A) === typeof(A2)
        @test matrix_storage(cache.A) !== matrix_storage(A2)
        @test solve!(cache).u ≈ [0.5, 1.0]
    end
end

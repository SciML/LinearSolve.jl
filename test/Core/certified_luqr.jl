using LinearSolve, LinearAlgebra, Test

function certified_warm_solve_allocations(cache)
    solve!(cache)
    return @allocated solve!(cache)
end

@testset "CertifiedLUQR" begin
    A = [3.0 1 0; 1 2 1; 0 1 3]
    x = [1.0, 2, 3]
    u0 = [3.0, 0, 1]
    cache = init(LinearProblem(A, A * x; u0 = copy(u0)), CertifiedLUQR(reference = :u0))
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ x
    @test sol.stats.numerical_rank == 3
    @test sol.stats.relative_residual <= cache.reltol

    A = [1.0 1 0; 2 2 0; 0 0 1]
    b = [2.0, 4, 3]
    workspace = cache.cacheval.qr.factors
    reinit!(cache; A, b)
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ [2.5, -0.5, 3]
    @test A * sol.u ≈ b
    @test sol.stats.numerical_rank == 2
    @test cache.cacheval.relative_residual == sol.stats.relative_residual
    @test cache.cacheval.qr.factors === workspace
    @test solve(LinearProblem(A, b; u0 = copy(u0)), CertifiedLUQR()).u ≈ [1, 1, 3]

    cache.b = [2.0, 5, 3]
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Infeasible
    @test sol.stats.numerical_rank == 2
    @test sol.stats.relative_residual > cache.reltol
end

@testset "CertifiedLUQR reflector application and warm solves" begin
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        @testset "$T" begin
            # Non-real reflectors exercise conjugation in both Q and Q'.
            A = T[1 2 3; 2 1 4; 3 4 2]
            if T <: Complex
                A .+= T(0.5im) .* T[1 0 2; 3 1 0; 0 2 1]
            end
            F = qr(A, ColumnNorm())
            for adj in (false, true)
                x = T[1, 2, 3]
                expected = (adj ? F.Q' : F.Q) * x
                LinearSolve._certified_qmul!(F.Q, x, Val(adj))
                @test x ≈ expected
            end

            for rank in 0:3
                # Exactly dependent columns with a nontrivial pivot permutation.
                B = copy(A)
                for j in (rank + 1):3
                    B[:, j] .= rank == 0 ? zero(T) : B[:, 1]
                end
                b = B * T[1, 2, 3]
                cache = init(LinearProblem(B, b), CertifiedLUQR())
                qr_q, cod_q = cache.cacheval.qr_q, cache.cacheval.cod_q
                sol = solve!(cache)
                @test sol.retcode == ReturnCode.Success
                @test sol.stats.numerical_rank == rank
                @test sol.u ≈ pinv(B) * b
                @test certified_warm_solve_allocations(cache) == 0

                cache.b = 2 .* b
                sol = solve!(cache)
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ 2 .* (pinv(B) * b)
                @test certified_warm_solve_allocations(cache) == 0

                cache.A = 2 .* B
                sol = solve!(cache)
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ pinv(B) * b
                @test cache.cacheval.qr_q === qr_q
                @test cache.cacheval.cod_q === cod_q
                @test certified_warm_solve_allocations(cache) == 0
            end
        end
    end
end

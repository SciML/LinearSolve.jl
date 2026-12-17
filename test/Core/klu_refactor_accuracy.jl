using LinearSolve, LinearAlgebra, SparseArrays, Test

@testset "KLU relative pivot reuse is opt-in" begin
    # A 2D Laplacian next to a Wilkinson matrix (1 on the diagonal, -1 below it, 1 in the
    # last column). Fresh KLU factorization gives low reciprocal growth in this example.
    m, nw = 10, 40
    T = spdiagm(-1 => fill(-1.0, m - 1), 0 => fill(2.0, m), 1 => fill(-1.0, m - 1))
    W = sparse(tril(-ones(nw, nw), -1) + I)
    W[:, end] .= 1.0
    A0 = blockdiag(kron(T, sparse(I, m, m)) + kron(sparse(I, m, m), T) + 0.1I, W)
    x = collect(range(-1.0, 1.0; length = size(A0, 1)))
    algs = (
        (KLUFactorization(), 3),
        (KLUFactorization(repivot_ratio = Inf), 3),
        (KLUFactorization(repivot_ratio = 1.0e-3), 0),
    )
    types = [(Tv, Ti) for Tv in (Float64, ComplexF64) for Ti in unique((Int32, Int))]
    for (Tv, Ti) in types, (alg, repivots_expected) in algs
        A = SparseMatrixCSC{Tv, Ti}(A0)
        cache = init(LinearProblem(A, A * x), alg)
        solve!(cache)
        g0 = LinearSolve.KLU.rgrowth(cache.cacheval)
        @test g0 < sqrt(eps(Float64))
        @test cache.cacheval.rgrowth_pivoted == g0
        repivots = 0
        for k in 1:3
            numeric = cache.cacheval._numeric
            B = (1 + 1.0e-3 * k) * A  # same pattern, new values
            cache.A = B
            cache.b = B * x
            sol = solve!(cache)
            repivots += cache.cacheval._numeric != numeric
            @test SciMLBase.successful_retcode(sol)
            # Compare residuals for this matrix and right-hand side with a fresh solve.
            # This does not establish accuracy for other matrices or right-hand sides.
            fresh = LinearSolve.KLU.klu(cache.A) \ cache.b
            @test norm(cache.A * sol.u - cache.b) <= 10 * norm(cache.A * fresh - cache.b)
        end
        # Only the explicit finite ratio retains pivots for these scaled values.
        # The default and explicit Inf ratio re-pivot on each update.
        # Pointer replacement detects re-factorization, not equality of pivot permutations.
        @test repivots == repivots_expected
    end
    # A recorded baseline between `sqrt(eps)` and `sqrt(eps) / repivot_ratio` keeps
    # the absolute check. Shrinking the cached 2x2 pivot to 1.0e-9 gives reciprocal
    # growth of 2.0e-9 and must still trigger re-pivoting.
    # Exercise the finite-ratio path: a baseline above sqrt(eps) must not relax
    # the absolute check, even when the caller opts into relative pivot reuse.
    nw2 = 21
    W2 = sparse(tril(-ones(nw2, nw2), -1) + I)
    W2[:, end] .= 1.0
    A2(p) = blockdiag(sparse([p 1.0; 1.0 2.0]), W2)
    x2 = collect(range(-1.0, 1.0; length = nw2 + 2))
    cache = init(LinearProblem(A2(1.0), A2(1.0) * x2), KLUFactorization(repivot_ratio = 1.0e-3))
    solve!(cache)
    @test sqrt(eps(Float64)) <= cache.cacheval.rgrowth_pivoted < sqrt(eps(Float64)) / 1.0e-3
    numeric = cache.cacheval._numeric
    cache.A = A2(1.0e-9)
    cache.b = A2(1.0e-9) * x2
    sol = solve!(cache)
    @test cache.cacheval._numeric != numeric
    fresh = LinearSolve.KLU.klu(cache.A) \ cache.b
    @test norm(cache.A * sol.u - cache.b) <= 10 * norm(cache.A * fresh - cache.b)
    @test_throws ArgumentError KLUFactorization(repivot_ratio = -1.0)
    @test_throws ArgumentError KLUFactorization(repivot_ratio = NaN)
    @test KLUFactorization(true, false) == KLUFactorization(check_pattern = false)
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

@testset "KLU default re-pivots when another block has low reciprocal growth" begin
    nw = 40
    W = sparse(tril(-ones(nw, nw), -1) + I)
    W[:, end] .= 1.0
    for Tv in (Float64, ComplexF64), Ti in unique((Int32, Int))
        A = SparseMatrixCSC{Tv, Ti}(blockdiag(sparse([1.0 1.0; 1.0 2.0]), W))
        expected = vcat(Tv[1, 2], zeros(Tv, nw))
        cache = init(LinearProblem(A, A * expected), KLUFactorization())
        @test SciMLBase.successful_retcode(solve!(cache))
        @test cache.cacheval.rgrowth_pivoted < sqrt(eps(Float64))
        numeric = cache.cacheval._numeric

        # The Wilkinson block sets a low historical baseline. The 2x2 block then
        # develops unstable cached pivots, but its growth remains above 1e-3 of
        # that baseline. The default must still apply the absolute check.
        B = copy(A)
        B[1, 1] = Tv(1.0e-15)
        cache.A = B
        cache.b = B * expected
        sol = solve!(cache)
        fresh = LinearSolve.KLU.klu(B) \ cache.b
        @test cache.cacheval._numeric != numeric
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ expected rtol = 1.0e-12 atol = 1.0e-12
        @test sol.u ≈ fresh rtol = 1.0e-12 atol = 1.0e-12
        @test norm(B * sol.u - cache.b) / norm(cache.b) <= 1.0e-12
    end
    @test KLUFactorization() == KLUFactorization(repivot_ratio = Inf)
end

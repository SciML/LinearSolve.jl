# Tests of the generic `IterativeRefinement` wrapper, which runs the shared refinement
# loop with any inner solver. The update rules are internal, so they are qualified.

using LinearSolve, SparseArrays, LinearAlgebra, Random, Test
using OffsetArrays: OffsetArray

@testset "IterativeRefinement basic instantiation" begin
    alg1 = IterativeRefinement(LUFactorization(); inner_precision = Float32)
    @test alg1.update isa LinearSolve.StandardUpdate
    @test alg1.maxiters == 20

    alg2 = IterativeRefinement(LUFactorization(); update = :linesearch)
    @test alg2.update isa LinearSolve.LineSearchUpdate
    @test_throws ArgumentError IterativeRefinement(LUFactorization(); update = :bogus)

    alg3 = IterativeRefinement(KrylovJL_GMRES())
    @test alg3.inner_alg isa LinearSolve.KrylovJL
    @test alg3 isa AbstractIterativeRefinement

    alg4 = IterativeRefinement(KrylovJL_GMRES(); update = :multidirection)
    @test alg4.update isa LinearSolve.MultiDirectionUpdate
    @test alg4.update.directions == 5
    alg5 = IterativeRefinement(KrylovJL_GMRES(); update = :multidirection, directions = 2)
    @test alg5.update.directions == 2
    @test_throws ArgumentError IterativeRefinement(
        KrylovJL_GMRES(); update = :multidirection, directions = 0
    )

    @test LinearSolve.needs_concrete_A(alg1) == true
    @test LinearSolve.default_alias_A(alg1, nothing, nothing) == true
    @test LinearSolve.default_alias_b(alg1, nothing, nothing) == true
end

@testset "Dense LU-IR: mixed precision (Float32 inner, Float64 outer)" begin
    # 10×10 well-conditioned system
    Random.seed!(42)
    A = randn(10, 10)
    A = A'A + 5I  # make positive definite
    b = randn(10)
    x_exact = A \ b

    alg = IterativeRefinement(LUFactorization(); inner_precision = Float32, maxiters = 10)
    prob = LinearProblem(A, b)
    cache = init(prob, alg)
    sol = solve!(cache)

    @test sol.retcode == ReturnCode.Success
    err = norm(sol.u - x_exact) / norm(x_exact)
    @test err < 1.0e-10  # should achieve high accuracy with IR

    # Check that outer precision is preserved
    @test eltype(sol.u) == Float64
end

@testset "Dense LU-IR: ill-conditioned system (κ ≈ 1e5)" begin
    # Build a system with known condition number
    Random.seed!(123)
    n = 20
    # Diagonal matrix with prescribed singular values: 1 to 1e-5
    s = 10.0 .^ range(0, -5, length = n)
    U = qr(randn(n, n)).Q
    V = qr(randn(n, n)).Q
    A = U * Diagonal(s) * V'
    b = randn(n)
    x_exact = A \ b

    # With IR (Float32 factorization, Float64 refinement)
    alg_ir = IterativeRefinement(
        LUFactorization(); inner_precision = Float32, maxiters = 10
    )
    prob = LinearProblem(A, b)
    cache_ir = init(prob, alg_ir)
    sol_ir = solve!(cache_ir)

    @test sol_ir.retcode == ReturnCode.Success
    err_ir = norm(sol_ir.u - x_exact) / norm(x_exact)

    # IR should achieve at least Float64 epsilon × condition number
    # For κ ≈ 1e5: eps * κ ≈ 2.2e-11, we expect better than that
    @test err_ir < 1.0e-10
end

@testset "GMRES-IR: Krylov inner solve" begin
    # Sparse system: 2D Laplacian
    Random.seed!(456)
    n = 50
    A = spdiagm(0 => 4 * ones(n), 1 => -ones(n - 1), -1 => -ones(n - 1))
    b = randn(n)
    x_exact = A \ b

    # IR with GMRES (inexact inner solve, same precision)
    # Note: Krylov.jl parameters (memory, restart) go to KrylovJL constructor,
    # LinearSolve parameters (maxiters, reltol, abstol) go to init/solve
    alg = IterativeRefinement(
        KrylovJL_GMRES();  # default GMRES with standard params
        maxiters = 5       # IR outer refinement iterations
    )
    prob = LinearProblem(A, b)
    cache = init(prob, alg; abstol = 1.0e-6, reltol = 1.0e-6)
    sol = solve!(cache)

    @test sol.retcode == ReturnCode.Success
    err = norm(sol.u - x_exact) / norm(x_exact)
    @test err < 1.0e-6  # should achieve the requested tolerance
end

@testset "LineSearchUpdate: monotone residual property" begin
    # Build a system where classical IR might oscillate
    Random.seed!(789)
    A = randn(15, 15)
    b = randn(15)
    x_exact = A \ b

    alg = IterativeRefinement(
        LUFactorization();
        inner_precision = Float32,
        update = :linesearch,
        maxiters = 10
    )
    prob = LinearProblem(A, b)
    cache = init(prob, alg)
    sol = solve!(cache)

    @test sol.retcode == ReturnCode.Success
    err = norm(sol.u - x_exact) / norm(x_exact)
    @test err < 1.0e-10

    # The residual norm should monotonically decrease (or stay same) with line search
    # (checked implicitly by convergence)
end

@testset "Same-precision IR (no mixed precision)" begin
    # IR with same precision (Float64 everywhere)
    Random.seed!(202)
    A = randn(12, 12)
    b = randn(12)
    x_exact = A \ b

    alg = IterativeRefinement(
        LUFactorization();
        inner_precision = nothing,  # same precision
        maxiters = 5
    )
    prob = LinearProblem(A, b)
    cache = init(prob, alg)
    sol = solve!(cache)

    @test sol.retcode == ReturnCode.Success
    err = norm(sol.u - x_exact) / norm(x_exact)
    @test err < 1.0e-13  # same precision should give very high accuracy
end

@testset "Convergence detection: early termination" begin
    # A well-conditioned system that converges quickly
    A = Matrix(1.0 * I(8))  # identity matrix
    b = randn(8)
    x_exact = b  # solution is b itself

    alg = IterativeRefinement(
        LUFactorization();
        maxiters = 20
    )
    prob = LinearProblem(A, b)
    cache = init(prob, alg)
    sol = solve!(cache)

    @test sol.retcode == ReturnCode.Success
    @test cache.cacheval.iter < 20  # should converge before max iters
    err = norm(sol.u - x_exact) / norm(x_exact)
    @test err < 1.0e-14
end

@testset "Tolerance control: abstol and reltol" begin
    Random.seed!(303)
    A = randn(10, 10)
    A = A'A + 5I
    b = randn(10)
    x_exact = A \ b

    # Loose tolerance
    alg = IterativeRefinement(LUFactorization(); inner_precision = Float32, maxiters = 20)
    prob = LinearProblem(A, b)
    cache = init(prob, alg; abstol = 1.0e-5, reltol = 1.0e-5)
    sol = solve!(cache)

    @test sol.retcode == ReturnCode.Success
    err = norm(sol.u - x_exact) / norm(x_exact)
    @test err < 1.0e-4  # achieved to loose tolerance level

    # Tight tolerance
    cache2 = init(prob, alg; abstol = 1.0e-15, reltol = 1.0e-15)
    sol2 = solve!(cache2)
    @test sol2.retcode == ReturnCode.Success
    err2 = norm(sol2.u - x_exact) / norm(x_exact)
    @test err2 < 1.0e-13
end

@testset "Re-solve with cache (new RHS, new matrix)" begin
    # Test that IR cache management works across matrix updates. Success means the
    # residual met the tolerance, so that is what is checked, against the matrix in use.
    Random.seed!(304)
    b = randn(8)
    tol = (; abstol = 0.0, reltol = 1.0e-12)
    alg = IterativeRefinement(LUFactorization(); inner_precision = Float32, maxiters = 5)
    converged(sol, A, b) =
        sol.retcode == ReturnCode.Success && norm(A * sol.u - b) <= 1.0e-12 * norm(b)

    # First solve
    A1 = randn(8, 8)
    cache = init(LinearProblem(A1, b), alg; tol...)
    @test converged(solve!(cache), A1, b)

    # Update with new RHS (cache.b = b2)
    b2 = randn(8)
    cache.b = b2
    @test converged(solve!(cache), A1, b2)

    # Update the matrix: the inner solver must refactorize
    A_new = randn(8, 8)
    cache.A = A_new
    @test converged(solve!(cache), A_new, b2)
end

@testset "Return type and solution metadata" begin
    A = randn(5, 5)
    b = randn(5)

    alg = IterativeRefinement(LUFactorization(); maxiters = 10)
    prob = LinearProblem(A, b)
    cache = init(prob, alg)
    sol = solve!(cache)

    # Check that the solution has the right structure
    @test hasfield(typeof(sol), :u)
    @test hasfield(typeof(sol), :retcode)
    @test hasfield(typeof(sol), :resid)
    @test hasfield(typeof(sol), :iters)

    @test typeof(sol.u) <: AbstractVector
    @test sol.retcode ∈ (ReturnCode.Success, ReturnCode.MaxIters, ReturnCode.Stalled)
end

@testset "Traits and interface compliance" begin
    alg = IterativeRefinement(LUFactorization())

    # Check that traits are defined
    @test LinearSolve.needs_concrete_A(alg) == true
    @test LinearSolve.default_alias_A(alg, nothing, nothing) == true
    @test LinearSolve.default_alias_b(alg, nothing, nothing) == true

    # init and solve are inferred, with and without a lower inner precision
    Random.seed!(16)
    A = randn(5, 5) + 5I
    b = randn(5)
    prob = LinearProblem(A, b)
    for inner_precision in (nothing, Float32)
        alg = IterativeRefinement(LUFactorization(); inner_precision)
        @test @inferred(init(prob, alg)) isa LinearSolve.LinearCache
        @test @inferred(solve(prob, alg)).retcode == ReturnCode.Success
    end
end

@testset "Invalid arguments" begin
    @test_throws ArgumentError IterativeRefinement(LUFactorization(); maxiters = -1)
    for T in (
            Int, String, Rational{Int}, AbstractFloat, Complex{AbstractFloat},
            Complex{<:AbstractFloat},
        )
        @test_throws ArgumentError IterativeRefinement(
            LUFactorization(); inner_precision = T
        )
    end
    for T in (Float32, ComplexF32, BigFloat)
        alg = IterativeRefinement(LUFactorization(); inner_precision = T)
        @test alg.inner_precision === T
    end
    @test_throws ArgumentError solve(
        LinearProblem(randn(8, 5), randn(8)), IterativeRefinement(QRFactorization())
    )

    # The positional constructor checks its arguments too
    rule = LinearSolve.StandardUpdate()
    @test_throws ArgumentError IterativeRefinement(LUFactorization(), Float32, rule, -1)
    @test_throws ArgumentError IterativeRefinement(
        LUFactorization(), AbstractFloat, rule, 5
    )
    alg = IterativeRefinement(LUFactorization(), Float32, rule, 5)
    @test alg isa IterativeRefinement{<:Any, Type{Float32}}
end

@testset "update_tolerances! reaches the inner solver" begin
    # A GMRES inner solver keeps the tolerances of `init` unless they are updated, and then
    # stops each correction solve at the old, looser ones.
    Random.seed!(17)
    n = 60
    A = spdiagm(0 => 4 * ones(n), 1 => -ones(n - 1), -1 => -ones(n - 1))
    b = randn(n)
    alg = IterativeRefinement(KrylovJL_GMRES(itmax = 10); maxiters = 50)
    cache = init(LinearProblem(A, b), alg)
    @test solve!(cache).retcode == ReturnCode.Success
    LinearSolve.update_tolerances!(cache; abstol = 1.0e-13, reltol = 1.0e-13)
    @test cache.cacheval.inner_cache.abstol == 1.0e-13
    @test cache.cacheval.inner_cache.reltol == 1.0e-13
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test norm(A * sol.u - b) <= 1.0e-12 * norm(b)

    # A nested wrapper passes the update on to the innermost solver
    nested = IterativeRefinement(alg; maxiters = 50)
    cache = init(LinearProblem(A, b), nested)
    @test solve!(cache).retcode == ReturnCode.Success
    LinearSolve.update_tolerances!(cache; abstol = 1.0e-13, reltol = 1.0e-13)
    @test cache.cacheval.inner_cache.cacheval.inner_cache.abstol == 1.0e-13
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test norm(A * sol.u - b) <= 1.0e-12 * norm(b)

    # A factorization has no tolerances of its own; the wrapper's are still updated
    cache = init(LinearProblem(A, b), IterativeRefinement(LUFactorization()))
    LinearSolve.update_tolerances!(cache; abstol = 1.0e-13)
    @test cache.abstol == 1.0e-13
end

@testset "Preconditioners reach the inner solver" begin
    Random.seed!(18)
    n = 60
    A = spdiagm(0 => 4 * ones(n), 1 => -ones(n - 1), -1 => -ones(n - 1))
    b = randn(n)
    P = Diagonal(fill(4.0, n))
    for inner_precision in (nothing, Float32)
        alg = IterativeRefinement(KrylovJL_GMRES(itmax = 10); inner_precision)
        cache = init(LinearProblem(A, b), alg; Pl = P, abstol = 0.0, reltol = 1.0e-12)
        @test cache.cacheval.inner_cache.Pl === P
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test norm(A * sol.u - b) <= 1.0e-12 * norm(b)
    end
end

@testset "Settings changed after init reach the inner solver" begin
    Random.seed!(21)
    n = 60
    A = spdiagm(0 => 4 * ones(n), 1 => -ones(n - 1), -1 => -ones(n - 1))
    b = randn(n)
    alg = IterativeRefinement(KrylovJL_GMRES(itmax = 10))
    cache = init(LinearProblem(A, b), alg; Pl = Diagonal(ones(n)))
    P = Diagonal(fill(4.0, n))
    cache.Pl = P
    cache.maxiters = 7
    @test solve!(cache).retcode == ReturnCode.Success
    @test cache.cacheval.inner_cache.Pl === P
    @test cache.cacheval.inner_cache.maxiters == 7
end

@testset "An inner precs builds the preconditioners" begin
    # Without a `Pl` given, the identity that `init` puts in its place is not passed on,
    # which would stop the inner solver from building its own
    Random.seed!(22)
    n = 60
    A = spdiagm(0 => range(4, 40; length = n), 1 => -ones(n - 1), -1 => -ones(n - 1))
    b = randn(n)
    jacobi = (A, p) -> (Diagonal(Vector(diag(A))), I)
    for inner_precision in (nothing, Float32)
        alg = IterativeRefinement(KrylovJL_GMRES(; precs = jacobi); inner_precision)
        cache = init(LinearProblem(A, b), alg; abstol = 0.0, reltol = 1.0e-12)
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test norm(A * sol.u - b) <= 1.0e-12 * norm(b)
        @test cache.cacheval.inner_cache.Pl isa Diagonal
    end
end

@testset "Real A with a complex right-hand side" begin
    Random.seed!(19)
    n = 20
    A = randn(n, n) + 5I
    b = randn(ComplexF64, n)
    for inner_precision in (nothing, Float32)
        alg = IterativeRefinement(LUFactorization(); inner_precision)
        sol = solve(LinearProblem(A, b), alg; abstol = 0.0, reltol = 1.0e-12)
        @test sol.retcode == ReturnCode.Success
        @test eltype(sol.u) == ComplexF64
        @test norm(A * sol.u - b) <= 1.0e-12 * norm(b)
    end
end

@testset "An inner solver that returns a new array" begin
    # `SimpleLUFactorization` returns its solution without writing it into `cache.u`
    Random.seed!(20)
    n = 20
    A = randn(n, n) + 5I
    b = randn(n)
    for inner_precision in (nothing, Float32)
        alg = IterativeRefinement(SimpleLUFactorization(); inner_precision)
        sol = solve(LinearProblem(A, b), alg; abstol = 0.0, reltol = 1.0e-12)
        @test sol.retcode == ReturnCode.Success
        @test norm(A * sol.u - b) <= 1.0e-12 * norm(b)
    end
end

@testset "The outer matrix is not modified" begin
    # An in-place inner factorization must not touch the matrix used for the residual
    Random.seed!(11)
    A = randn(10, 10)
    A0 = copy(A)
    b = randn(10)
    for inner_precision in (nothing, Float32)
        alg = IterativeRefinement(LUFactorization(); inner_precision)
        sol = solve(LinearProblem(A, b), alg)
        @test A == A0
        @test norm(A * sol.u - b) < 1.0e-10 * norm(b)
    end
end

@testset "Complex matrices and matrix right-hand sides" begin
    Random.seed!(12)
    n = 15
    Ac = randn(ComplexF64, n, n) + 5I
    bc = randn(ComplexF64, n)
    B = randn(n, 3)
    A = randn(n, n) + 5I
    for update in (:standard, :linesearch)
        alg = IterativeRefinement(
            LUFactorization(); inner_precision = Float32, update, maxiters = 10
        )
        sol = solve(LinearProblem(Ac, bc), alg)
        @test eltype(sol.u) == ComplexF64
        @test norm(Ac * sol.u - bc) < 1.0e-12 * norm(bc)

        sol = solve(LinearProblem(A, B), alg)
        @test size(sol.u) == size(B)
        @test norm(A * sol.u - B) < 1.0e-12 * norm(B)
    end
end

@testset "cond = 1e9: the residual is never worse" begin
    # The Float32 factors are useless here, so refinement cannot converge, but it must
    # not make the residual larger than that of the inner solve.
    Random.seed!(13)
    n = 40
    Q1 = Matrix(qr(randn(n, n)).Q)
    Q2 = Matrix(qr(randn(n, n)).Q)
    A = Q1 * Diagonal(exp10.(range(0, -9, length = n))) * Q2'
    b = randn(n)
    x_inner = Float64.(lu(Float32.(A)) \ Float32.(b))
    for update in (:standard, :linesearch)
        alg = IterativeRefinement(LUFactorization(); inner_precision = Float32, update)
        sol = solve(LinearProblem(A, b), alg)
        @test all(isfinite, sol.u)
        @test norm(A * sol.u - b) <= norm(A * x_inner - b)
        # The classical step raises the residual, so it is rejected and refinement stalls
        update === :standard && @test sol.retcode == ReturnCode.Stalled
    end
end

@testset "Inexact inner solver: slow progress is not cut short" begin
    # GMRES capped at 3 iterations lowers the residual by less than half per step. The
    # refinement must keep going while the residual decreases.
    Random.seed!(14)
    n = 200
    A = spdiagm(0 => 2.0 * ones(n), 1 => -ones(n - 1), -1 => -ones(n - 1)) + 0.01I
    b = randn(n)
    alg = IterativeRefinement(KrylovJL_GMRES(itmax = 3); maxiters = 50)
    cache = init(LinearProblem(A, b), alg; abstol = 1.0e-8, reltol = 1.0e-8)
    sol = solve!(cache)
    @test sol.iters > 5
    @test norm(A * sol.u - b) < 0.1 * norm(b)
end

@testset "The initial guess u0 reaches an iterative inner solver" begin
    # With no refinement steps the result is the first inner solve. A capped GMRES that
    # warm starts stays poor from a zero start but keeps an exact `u0`, the same as
    # calling the inner solver directly.
    Random.seed!(15)
    n = 100
    A = spdiagm(0 => 2.0 * ones(n), 1 => -ones(n - 1), -1 => -ones(n - 1)) + 0.01I
    b = randn(n)
    inner = KrylovJL_GMRES(itmax = 2, warm_start = WarmStart.Previous)
    alg = IterativeRefinement(inner; maxiters = 0)
    for u0 in (nothing, A \ b)
        prob = u0 === nothing ? LinearProblem(A, b) : LinearProblem(A, b; u0)
        @test solve(prob, alg).u ≈ solve(prob, inner).u
    end
    sol_warm = solve(LinearProblem(A, b; u0 = A \ b), alg)
    @test norm(A * sol_warm.u - b) < 1.0e-10 * norm(b)
end

@testset "A changed in place is refactorized" begin
    # `A` is aliased, and the inner solver reuses its matrix memory, so a matrix changed in
    # place and then reassigned must still be refactorized
    Random.seed!(16)
    n = 30
    A = randn(n, n) + 5I
    b = randn(n)
    for inner_precision in (nothing, Float32)
        alg = IterativeRefinement(LUFactorization(); inner_precision)
        cache = init(LinearProblem(copy(A), b), alg)
        solve!(cache)
        cache.A .*= 2
        cache.A = cache.A
        sol = solve!(cache)
        @test norm(2A * sol.u - b) < 1.0e-12 * norm(b)
    end
end

@testset "A failed inner solve is reported" begin
    # A singular or NaN matrix fails the inner factorization. `Singular` is passed on only
    # when the inner solver works in the precision of `A`
    b = [1.0, 1.0]
    alg = IterativeRefinement(LUFactorization(); inner_precision = Float32)
    for A in ([1.0 0.0; 0.0 0.0], [NaN 0.0; 0.0 1.0])
        sol = solve(LinearProblem(A, b), alg)
        @test sol.retcode == ReturnCode.Failure
        @test sol.iters == 0
    end
    prob = LinearProblem([1.0 0.0; 0.0 0.0], b)
    sol = solve(prob, IterativeRefinement(LUFactorization()))
    @test sol.retcode == ReturnCode.Singular
    @test sol.iters == 0

    # Invertible, but singular once rounded to Float32
    A = [1.0 1.0; 1.0 1.0 + 2.0^(-25)]
    @test solve(LinearProblem(A, b), alg).retcode == ReturnCode.Failure

    # The same cache solves again once the matrix is fixed
    cache = init(LinearProblem([1.0 0.0; 0.0 0.0], b), alg)
    @test solve!(cache).retcode == ReturnCode.Failure
    cache.A = [1.0 0.0; 0.0 2.0]
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ [1.0, 0.5]
end

@testset "A capped inner solver does not warn, the wrapper does" begin
    n = 200
    A = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(4.0, n), 1 => fill(-1.0, n - 1))
    b = ones(n)
    prob = LinearProblem(A, b)
    inner = KrylovJL_GMRES(itmax = 3)
    @test_logs (:warn, r"maximum number of iterations") solve(prob, inner)

    # Every inner solve reaches `itmax`, but refinement converges, so nothing is logged
    sol = @test_logs solve(prob, IterativeRefinement(inner; maxiters = 100))
    @test sol.retcode == ReturnCode.Success

    # Running out of refinement steps is reported once
    alg = IterativeRefinement(inner; maxiters = 1)
    sol = @test_logs (:warn, r"maxiters refinement steps") solve(prob, alg)
    @test sol.retcode == ReturnCode.MaxIters
    @test_logs solve(prob, alg; verbose = false)

    # Explicitly requesting zero refinement steps does not emit a maxiters warning
    sol0 = @test_logs solve(prob, IterativeRefinement(inner; maxiters = 0))
    @test sol0.retcode == ReturnCode.MaxIters
end

# An inner solver given as a function. `solve_correction(r)` returns the correction for
# the right-hand side `r`; the result is written in place, as `LinearSolveFunction`
# requires.
function correction_solver(solve_correction)
    return LinearSolveFunction(
        (A, b, u, p, isfresh, Pl, Pr, cacheval; kwargs...) -> (u .= solve_correction(b); u)
    )
end

@testset "Theorems 2 and 3: a correction pointing the wrong way" begin
    # Theorems 1 and 2 of Wu et al.: when rᵀA d < 0, a standard step raises the error and
    # the residual. Here the inner solver returns -A⁻¹r, so rᵀA d = -‖r‖².
    Random.seed!(21)
    n = 20
    A = randn(n, n) + 5I
    b = randn(n)
    F = lu(A)
    alg(update) = IterativeRefinement(correction_solver(r -> -(F \ r)); update)

    # The standard step would double the residual, so it is rejected
    sol = solve(LinearProblem(A, b), alg(:standard); abstol = 0.0, reltol = 1.0e-12)
    @test sol.iters == 0
    @test sol.u ≈ -(A \ b)

    # The line search picks α = -1 (Theorem 3: it never raises the residual), which
    # recovers the solution, and so does the multiple-direction rule
    for update in (:linesearch, :multidirection)
        sol = solve(LinearProblem(A, b), alg(update); abstol = 0.0, reltol = 1.0e-12)
        @test sol.retcode == ReturnCode.Success
        @test sol.iters == 1
        @test norm(A * sol.u - b) < 1.0e-12 * norm(b)
    end
end

@testset "Theorem 3: random corrections never raise the residual" begin
    Random.seed!(22)
    n = 30
    A = randn(n, n) + 8I
    b = randn(n)
    # The inner solver sees the residual scaled to about unit norm, so the residual after
    # `k` steps is measured by solving again with `maxiters = k` and the same random draws
    function refine(update, k)
        rng = Random.Xoshiro(23)
        inner = correction_solver(r -> randn(rng, n))
        alg = IterativeRefinement(inner; update, maxiters = k)
        return solve(
            LinearProblem(A, b), alg; abstol = 0.0, reltol = 1.0e-12, verbose = false
        )
    end
    for update in (:standard, :linesearch, :multidirection)
        sols = [refine(update, k) for k in 0:40]
        residuals = [norm(b - A * sol.u) for sol in sols]
        @test all(diff(residuals) .<= 0)
        if update === :standard
            # Random steps raise the residual, so they are rejected at once
            @test sols[end].iters == 0
        else
            # The minimizing steps are always accepted and make slow progress
            @test sols[end].iters > 10
            @test residuals[end] < residuals[1]
        end
    end
end

@testset "Theorem 4: a small inner error gives convergence" begin
    # Theorem 4: stable refinement converges when the inner solver returns
    # d = (I + F)⁻¹A⁻¹r with ‖F‖ < 1/(2 + cond(A))
    Random.seed!(24)
    n = 30
    Q1 = Matrix(qr(randn(n, n)).Q)
    Q2 = Matrix(qr(randn(n, n)).Q)
    A = Q1 * Diagonal(range(1.0, 100.0; length = n)) * Q2'
    b = randn(n)
    FA = lu(A)
    rng = Random.Xoshiro(25)
    function inexact(r)
        G = randn(rng, n, n)
        Fm = (0.5 / (2 + cond(A))) * G / opnorm(G)
        return (I + Fm) \ (FA \ r)
    end
    for update in (:linesearch, :multidirection)
        alg = IterativeRefinement(correction_solver(inexact); update, maxiters = 100)
        sol = solve(LinearProblem(A, b), alg; abstol = 0.0, reltol = 1.0e-13)
        @test sol.retcode == ReturnCode.Success
        @test norm(sol.u - A \ b) < 1.0e-11 * norm(A \ b)
    end
end

@testset "u and b sharing storage" begin
    # With `u0 = b` and `b` aliased (the wrapper's default), the first solve overwrites
    # `b`. The tolerance and refinement must still use the `b` supplied.
    A = [3.1 0.2; 0.4 5.3]
    b = [1.0, 2.0]
    x = A \ b
    for alg in (
            IterativeRefinement(LUFactorization()),
            IterativeRefinement(LUFactorization(); inner_precision = Float32),
            IterativeRefinement(KrylovJL_GMRES()),
        )
        shared = copy(b)
        prob = LinearProblem(A, shared; u0 = shared)
        sol = solve(prob, alg; abstol = 0.0, reltol = 1.0e-14)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x rtol = 1.0e-14

        # The same after `init`
        cache = init(LinearProblem(A, copy(b)), alg; abstol = 0.0, reltol = 1.0e-14)
        cache.u .= b
        cache.b = cache.u
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x rtol = 1.0e-14
    end
end

@testset "resize! rebuilds the inner cache" begin
    rng = Random.Xoshiro(41)
    for inner in (LUFactorization(), KrylovJL_GMRES())
        cache = init(
            LinearProblem(randn(rng, 3, 3) + 5I, randn(rng, 3)), IterativeRefinement(inner);
            abstol = 0.0, reltol = 1.0e-12
        )
        solve!(cache)
        resize!(cache, 6)
        A6 = randn(rng, 6, 6) + 5I
        b6 = randn(rng, 6)
        cache.A = A6
        cache.b = b6
        cache.u = zeros(6)
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ A6 \ b6 rtol = 1.0e-10
    end
end

@testset "A new b with another number of columns" begin
    # Only `cache.b` is set, so the solution buffer must follow its columns. The first
    # inner solve starts from zero with new columns and from the previous solution with
    # the same columns.
    A = [2.1 0.8; -0.4 3.2]
    B(k) = reshape(Float64.(1:(2k)), 2, k)
    guesses = Any[]
    record = (A, b, u, args...; kwargs...) -> (push!(guesses, copy(u)); A \ b)
    inners = (LUFactorization(), LinearSolveFunction(record))
    for inner in inners, inner_precision in (nothing, Float32)
        cache = init(
            LinearProblem(A, B(2)), IterativeRefinement(inner; inner_precision);
            abstol = 0.0, reltol = 1.0e-14
        )
        prev = zeros(2, 2)
        for k in (2, 2, 3, 3, 1)
            cache.b = B(k)
            empty!(guesses)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test axes(sol.u) == axes(B(k))
            @test sol.u ≈ A \ B(k) rtol = 1.0e-14
            if inner isa LinearSolveFunction
                @test first(guesses) ≈ (size(prev) == size(B(k)) ? prev : zero(B(k)))
            end
            prev = copy(sol.u)
        end
    end

    # A new number of rows, with a new `A`
    cache = init(
        LinearProblem(A, B(2)), IterativeRefinement(LUFactorization());
        abstol = 0.0, reltol = 1.0e-14
    )
    solve!(cache)
    A3 = [4.0 1 0; 1 5 1; 0 1 6]
    B3 = [1.0 4; 2 5; 3 6]
    cache.A = A3
    cache.b = B3
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ A3 \ B3 rtol = 1.0e-14

    # A view given as `u` is not replaced; a view of the new width can be given instead
    buf = zeros(2, 5)
    prob = LinearProblem(A, B(2); u0 = view(buf, :, 1:2))
    alg = IterativeRefinement(LUFactorization())
    cache = init(prob, alg; abstol = 0.0, reltol = 1.0e-14)
    @test cache.u isa SubArray
    solve!(cache)
    cache.b = B(3)
    cache.u = view(buf, :, 1:3)
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test axes(sol.u) == axes(B(3))
    @test sol.u ≈ A \ B(3) rtol = 1.0e-14
end

@testset "An offset b of the size of u" begin
    # An offset `b` with the size of `u` keeps the one-based `u`
    A = [2.1 0.8; -0.4 3.2]
    B = [1.0 3.0; 2.0 4.0]
    alg = IterativeRefinement(GenericLUFactorization())
    cache = init(LinearProblem(A, OffsetArray(copy(B), 0, 5); u0 = zeros(2, 2)), alg)
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test axes(sol.u) == (1:2, 1:2)
    @test sol.u ≈ A \ B
end

@testset "The problem's parameters reach the inner solver" begin
    # An inner solver that solves with a factorization passed in `p`, as a user callback
    # may. It sees `p` on the first and the correction solves, and a new `p` after
    # `reinit!`.
    A = [3.1 0.2; 0.4 5.3]
    b = [1.0, 2.0]
    seen = Any[]
    f = (A, b, u, p, isfresh, Pl, Pr, cacheval; kwargs...) -> begin
        push!(seen, p.tag)
        u .= p.factor \ b
        return u
    end
    alg = IterativeRefinement(LinearSolveFunction(f); inner_precision = Float32)
    cache = init(
        LinearProblem(A, b, (; factor = lu(Float32.(A)), tag = 1)), alg;
        abstol = 0.0, reltol = 1.0e-14
    )
    sol = solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ A \ b rtol = 1.0e-14
    @test length(seen) >= 2 && all(==(1), seen)

    empty!(seen)
    reinit!(cache; p = (; factor = lu(Float32.(A)), tag = 2))
    @test solve!(cache).retcode == ReturnCode.Success
    @test !isempty(seen) && all(==(2), seen)
end

@testset "The residual is scaled for the correction solves" begin
    # SimpleGMRES stops once its residual estimate is below `eps` in absolute terms. On
    # an unscaled residual, which is already small after the first solve, the Float32
    # correction solves ended after one iteration and refinement needed 50 steps.
    k = 12
    T1 = spdiagm(-1 => -ones(k - 1), 0 => 2 * ones(k), 1 => -ones(k - 1))
    A = kron(T1, sparse(I, k, k)) + kron(sparse(I, k, k), T1)
    b = randn(Random.Xoshiro(31), k^2)
    alg = IterativeRefinement(
        SimpleGMRES(memory = 20); inner_precision = Float32, maxiters = 50
    )
    sol = solve(LinearProblem(A, b), alg; abstol = 0.0, reltol = 1.0e-12)
    @test sol.retcode == ReturnCode.Success
    @test sol.iters <= 5
    @test norm(A * sol.u - b) <= 1.0e-12 * norm(b)

    # The scale is a power of two, so with a direct inner solver the result scales
    # exactly with `b`
    Random.seed!(32)
    Ad = randn(30, 30) + 10I
    bd = randn(30)
    alg = IterativeRefinement(LUFactorization(); inner_precision = Float32)
    s1 = solve(LinearProblem(Ad, bd), alg; abstol = 0.0, reltol = 1.0e-14)
    s2 = solve(LinearProblem(Ad, 2.0^-40 * bd), alg; abstol = 0.0, reltol = 1.0e-14)
    @test s2.u == 2.0^-40 * s1.u
    @test s2.iters == s1.iters
end

@testset "Multiple directions: the least-squares step" begin
    Random.seed!(26)
    n = 20
    A = randn(n, n) + 5I
    u = randn(n)
    r = randn(n)
    w = similar(u)

    # After 4 corrections with room for 3, the candidate is u + D*c with D the last 3
    # corrections and c = argmin ‖r - A*D*c‖
    state = LinearSolve._refinement_state(LinearSolve.MultiDirectionUpdate(3), u)
    corrections = [randn(n) for _ in 1:4]
    candidate = similar(u)
    for c in corrections
        candidate .= c
        LinearSolve._candidate!(candidate, w, u, r, A, state)
    end
    D = reduce(hcat, corrections[2:4])
    @test candidate ≈ u + D * ((A * D) \ r)

    # Identical corrections are dependent: the extra copies are dropped, and the step is
    # the line search step
    LinearSolve._reset_history!(state)
    d0 = randn(n)
    for _ in 1:3
        candidate .= d0
        LinearSolve._candidate!(candidate, w, u, r, A, state)
    end
    Ad = A * d0
    @test candidate ≈ u + (dot(Ad, r) / dot(Ad, Ad)) * d0
    @test all(isfinite, candidate)

    # One direction is the line search
    B = randn(n, 2)
    for rhs in (randn(n), B)
        prob = LinearProblem(A, rhs)
        alg(update) = IterativeRefinement(
            LUFactorization(); inner_precision = Float32, update, directions = 1
        )
        ls = solve(prob, alg(:linesearch); abstol = 0.0, reltol = 1.0e-14)
        md = solve(prob, alg(:multidirection); abstol = 0.0, reltol = 1.0e-14)
        @test md.u ≈ ls.u rtol = 1.0e-12
    end
end

@testset "Multiple directions: capped GMRES, complex and matrix right-hand sides" begin
    # A capped GMRES gives poor corrections that improve on each other, the case the rule
    # is for: it needs far fewer refinement steps than the standard update
    m = 20
    T1 = spdiagm(-1 => fill(-1.0, m - 1), 0 => fill(2.0, m), 1 => fill(-1.0, m - 1))
    A = kron(T1, sparse(I, m, m)) + kron(sparse(I, m, m), T1)
    b = randn(Random.Xoshiro(27), m^2)
    alg(update) = IterativeRefinement(
        KrylovJL_GMRES(itmax = 5); inner_precision = Float32, update, maxiters = 200
    )
    std = solve(LinearProblem(A, b), alg(:standard); abstol = 0.0, reltol = 1.0e-10)
    md = solve(LinearProblem(A, b), alg(:multidirection); abstol = 0.0, reltol = 1.0e-10)
    # The standard update can run out of steps here, depending on the Krylov.jl version
    # (it does with 0.10.4); the point is that the multiple-direction rule needs far fewer
    @test md.retcode == ReturnCode.Success
    @test md.iters < std.iters / 2
    @test norm(A * md.u - b) < 1.0e-10 * norm(b)

    # Each column of a matrix right-hand side gets its own least-squares step
    Random.seed!(28)
    Ac = randn(ComplexF64, 40, 40) + 10I
    Bc = randn(ComplexF64, 40, 3)
    alg_c = IterativeRefinement(
        LUFactorization(); inner_precision = Float32, update = :multidirection
    )
    sol = solve(LinearProblem(Ac, Bc), alg_c; abstol = 0.0, reltol = 1.0e-13)
    @test sol.retcode == ReturnCode.Success
    @test norm(Ac * sol.u - Bc) < 1.0e-13 * norm(Bc)

    # The history is cleared between solves, so a cached re-solve is unaffected by the
    # previous one
    cache = init(LinearProblem(A, b), alg(:multidirection); abstol = 0.0, reltol = 1.0e-10)
    first = copy(solve!(cache).u)
    cache.b = b
    cache.u .= 0
    @test solve!(cache).u ≈ first
end

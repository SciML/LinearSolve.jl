using Test
using LinearAlgebra
using Random

# Load LinearSolve with the working directory
push!(LOAD_PATH, joinpath(@__DIR__, "..", ".."))
using LinearSolve

Random.seed!(123)

# Correction solves for testing the shared refinement loop
struct NaNCorrection end
(::NaNCorrection)(d, r) = fill!(d, NaN)

struct ZeroCorrection end
(::ZeroCorrection)(d, r) = fill!(d, 0)

struct ExactCorrection{TA}
    A::TA
end
(c::ExactCorrection)(d, r) = ldiv!(d, lu(c.A), r)

# Bytes allocated by a `solve!` that reuses the cached factorization
function cached_solve_allocs(alg, A, b)
    cache = init(LinearProblem(A, b), alg)
    solve!(cache)
    cache.b = rand(length(b))
    solve!(cache)
    cache.b = rand(length(b))
    return @allocated solve!(cache)
end

@testset "Mixed Precision LU Factorizations" begin
    n = 100
    A = rand(Float64, n, n)
    b = rand(Float64, n)

    # Make A better conditioned to avoid excessive precision loss
    A = A + 5.0 * I

    prob = LinearProblem(A, b)

    # Reference solution with full precision
    sol_ref = solve(prob, LUFactorization())

    @testset "MKL32MixedLUFactorization" begin
        if LinearSolve.usemkl
            sol_mixed = solve(prob, MKL32MixedLUFactorization())
            @test sol_mixed.retcode == ReturnCode.Success
            # Check that solution is reasonably close (allowing for reduced precision)
            @test norm(sol_mixed.u - sol_ref.u) / norm(sol_ref.u) < 1.0e-5
            # Verify it actually solves the system
            @test norm(A * sol_mixed.u - b) / norm(b) < 1.0e-5
        else
            @test_skip "MKL not available"
        end
    end

    @testset "AppleAccelerate32MixedLUFactorization" begin
        if Sys.isapple()
            sol_mixed = solve(prob, AppleAccelerate32MixedLUFactorization())
            @test sol_mixed.retcode == ReturnCode.Success
            # Check that solution is reasonably close (allowing for reduced precision)
            @test norm(sol_mixed.u - sol_ref.u) / norm(sol_ref.u) < 1.0e-5
            # Verify it actually solves the system
            @test norm(A * sol_mixed.u - b) / norm(b) < 1.0e-5
        else
            @test_skip "Apple Accelerate not available"
        end
    end

    @testset "OpenBLAS32MixedLUFactorization" begin
        if LinearSolve.useopenblas
            sol_mixed = solve(prob, OpenBLAS32MixedLUFactorization())
            @test sol_mixed.retcode == ReturnCode.Success
            # Check that solution is reasonably close (allowing for reduced precision)
            @test norm(sol_mixed.u - sol_ref.u) / norm(sol_ref.u) < 1.0e-5
            # Verify it actually solves the system
            @test norm(A * sol_mixed.u - b) / norm(b) < 1.0e-5
        else
            @test_skip "OpenBLAS not available"
        end
    end

    @testset "RF32MixedLUFactorization" begin
        # Test if RecursiveFactorization is available
        try
            using RecursiveFactorization
            sol_mixed = solve(prob, RF32MixedLUFactorization())
            @test sol_mixed.retcode == ReturnCode.Success
            # Check that solution is reasonably close (allowing for reduced precision)
            @test norm(sol_mixed.u - sol_ref.u) / norm(sol_ref.u) < 1.0e-5
            # Verify it actually solves the system
            @test norm(A * sol_mixed.u - b) / norm(b) < 1.0e-5

            # Test without pivoting
            sol_mixed_nopivot = solve(prob, RF32MixedLUFactorization(pivot = Val(false)))
            @test sol_mixed_nopivot.retcode == ReturnCode.Success
            @test norm(A * sol_mixed_nopivot.u - b) / norm(b) < 1.0e-5
        catch e
            if isa(e, ArgumentError) && occursin("RecursiveFactorization", e.msg)
                @test_skip "RecursiveFactorization not available"
            else
                rethrow(e)
            end
        end
    end

    @testset "Complex matrices" begin
        # Test with complex matrices
        A_complex = rand(ComplexF64, n, n) + 5.0 * I
        b_complex = rand(ComplexF64, n)
        prob_complex = LinearProblem(A_complex, b_complex)
        sol_ref_complex = solve(prob_complex, LUFactorization())

        if LinearSolve.usemkl
            sol_mixed = solve(prob_complex, MKL32MixedLUFactorization())
            @test sol_mixed.retcode == ReturnCode.Success
            @test norm(sol_mixed.u - sol_ref_complex.u) / norm(sol_ref_complex.u) < 1.0e-5
        end

        if Sys.isapple()
            sol_mixed = solve(prob_complex, AppleAccelerate32MixedLUFactorization())
            @test sol_mixed.retcode == ReturnCode.Success
            @test norm(sol_mixed.u - sol_ref_complex.u) / norm(sol_ref_complex.u) < 1.0e-5
        end

        if LinearSolve.useopenblas
            sol_mixed = solve(prob_complex, OpenBLAS32MixedLUFactorization())
            @test sol_mixed.retcode == ReturnCode.Success
            @test norm(sol_mixed.u - sol_ref_complex.u) / norm(sol_ref_complex.u) < 1.0e-5
        end

        # Note: RecursiveFactorization currently optimized for real matrices
        # Complex support may have different performance characteristics
        try
            using RecursiveFactorization
            sol_mixed = solve(prob_complex, RF32MixedLUFactorization())
            @test sol_mixed.retcode == ReturnCode.Success
            @test norm(sol_mixed.u - sol_ref_complex.u) / norm(sol_ref_complex.u) < 1.0e-5
        catch e
            if isa(e, ArgumentError) && occursin("RecursiveFactorization", e.msg)
                @test_skip "RecursiveFactorization not available"
            else
                # RecursiveFactorization may not support complex matrices well
                @test_skip "RF32MixedLUFactorization may not support complex matrices"
            end
        end
    end
end

@testset "Pivot failure in converted and native precision" begin
    A = [1.0 1.0; 1.0 1.0 + 2.0^(-25)]
    b = [3.0, 3.0 + 2.0^(-24)]
    full_precision = solve(LinearProblem(copy(A), b), LUFactorization())
    @test full_precision.retcode === ReturnCode.Success
    @test full_precision.u == [1.0, 2.0]

    for (available, algorithm) in (
            (LinearSolve.useopenblas, OpenBLAS32MixedLUFactorization),
            (LinearSolve.usemkl, MKL32MixedLUFactorization),
            (LinearSolve.__appleaccelerate_isavailable(), AppleAccelerate32MixedLUFactorization),
            (
                Base.get_extension(LinearSolve, :LinearSolveRecursiveFactorizationExt) !== nothing,
                RF32MixedLUFactorization,
            ),
        )
        available || continue
        alg = algorithm()
        @testset "$(nameof(typeof(alg)))" begin
            @test solve(LinearProblem(copy(A), b), alg).retcode === ReturnCode.Failure
            @test solve(LinearProblem(Float32.(A), Float32.(b)), alg).retcode === ReturnCode.Singular
            for invalid in (NaN, Inf)
                prob = LinearProblem(Float32[0 1; 0 invalid], Float32[1, 2])
                @test solve(prob, alg).retcode === ReturnCode.Failure
            end
        end
    end
end

# Note: CUDA and Metal tests would require those packages to be loaded
# and appropriate hardware to be available
@testset "GPU Mixed Precision (Mocked)" begin
    @test isdefined(LinearSolve, :CUDAOffload32MixedLUFactorization)
    @test isdefined(LinearSolve, :MetalOffload32MixedLUFactorization)

    # These would error without the appropriate packages loaded, which is expected
    @test_throws Exception CUDAOffload32MixedLUFactorization()
    @test_throws Exception MetalOffload32MixedLUFactorization()
end

# Iterative refinement for mixed-precision LU (opt-in via `refine = N`)
@testset "Mixed Precision LU: Iterative Refinement" begin
    # Backends that can actually run on this machine. MKL/AppleAccelerate/OpenBLAS
    # are gated; RF32 is added below if RecursiveFactorization loads.
    backends = Any[]
    LinearSolve.usemkl && push!(backends, MKL32MixedLUFactorization)
    LinearSolve.useopenblas && push!(backends, OpenBLAS32MixedLUFactorization)
    LinearSolve.appleaccelerate_isavailable() &&
        push!(backends, AppleAccelerate32MixedLUFactorization)
    if Base.find_package("RecursiveFactorization") !== nothing
        @eval using RecursiveFactorization
        push!(backends, RF32MixedLUFactorization)
    end
    if Sys.isapple() && Base.find_package("Metal") !== nothing
        @eval using Metal
        Metal.functional() && push!(backends, MetalOffload32MixedLUFactorization)
    end

    # The default is cond(A) ~ 1e5: the Float32 factorization alone gives ~1e-8 backward
    # error, while refinement against the Float64 matrix reaches ~1e-16.
    function illcond(::Type{T}, n, decades = 5) where {T}
        Q1, _ = qr(randn(T, n, n))
        Q2, _ = qr(randn(T, n, n))
        return Matrix(Q1) * Diagonal(exp10.(range(0, -decades, length = n))) * Matrix(Q2)'
    end
    backward_err(A, x, b) = norm(A * x - b) / (norm(A) * norm(x) + norm(b))

    @testset "Constructor validation" begin
        # `throwerror = false` builds the algorithms whose backend is not loaded, so every
        # constructor path is checked, including Metal's on other platforms
        constructors = (
            MKL32MixedLUFactorization, AppleAccelerate32MixedLUFactorization,
            OpenBLAS32MixedLUFactorization,
            (; kw...) -> RF32MixedLUFactorization(; throwerror = false, kw...),
            (; kw...) -> CUDAOffload32MixedLUFactorization(; throwerror = false, kw...),
            (; kw...) -> MetalOffload32MixedLUFactorization(; throwerror = false, kw...),
        )
        for make in constructors
            @test_throws ArgumentError make(refine_update = :bogus)
            # The multiple-direction rule is offered by `IterativeRefinement` only
            @test_throws ArgumentError make(refine_update = :multidirection)
            @test_throws ArgumentError make(refine = -1)
            @test make().refine == 0
            @test make().refine_update === :standard
            alg = make(refine = 3, refine_update = :linesearch)
            @test (alg.refine, alg.refine_update) == (3, :linesearch)
        end
    end

    @testset "Shared loop: guard and update rules" begin
        A = [2.0 0.0; 0.0 2.0]
        b = [1.0, 1.0]
        for rule in (:standard, :linesearch)
            update = LinearSolve._update_rule(rule)
            bufs() = (zeros(2), zeros(2), zeros(2))

            # A NaN correction must leave the solution untouched
            u = [0.4, 0.4]
            info = LinearSolve._refine!(
                NaNCorrection(), u, A, b, bufs(), update; maxiters = 3
            )
            @test u == [0.4, 0.4]
            @test info.iters == 0

            # An exact correction reaches the solution in one step and stops
            u = [0.4, 0.4]
            info = LinearSolve._refine!(
                ExactCorrection(A), u, A, b, bufs(), update; maxiters = 5, tol = 1.0e-12
            )
            @test u ≈ [0.5, 0.5]
            @test info.converged
            @test info.iters == 1

            # A zero correction does not lower the residual, so no step is counted
            u = [0.4, 0.4]
            info = LinearSolve._refine!(
                ZeroCorrection(), u, A, b, bufs(), update; maxiters = 3
            )
            @test u == [0.4, 0.4]
            @test info.iters == 0
        end
        @test_throws ArgumentError LinearSolve._update_rule(:bogus)

        # Each column of a matrix right-hand side gets its own line-search α, so a column
        # of the candidate matches the candidate for that column alone
        Am = randn(4, 4)
        dm, um, rm = randn(4, 3), randn(4, 3), randn(4, 3)
        rm[:, 2] .*= 1.0e6
        cm = LinearSolve._candidate!(
            copy(dm), similar(dm), um, rm, Am, LinearSolve.LineSearchUpdate()
        )
        for j in 1:3
            cj = LinearSolve._candidate!(
                dm[:, j], zeros(4), um[:, j], rm[:, j], Am, LinearSolve.LineSearchUpdate()
            )
            @test cm[:, j] ≈ cj
        end
    end

    for Alg in backends
        @testset "$(nameof(Alg))" begin
            n = 40
            Random.seed!(42)
            A = illcond(Float64, n)
            b = randn(n)
            B = randn(n, 3)

            @testset "vector RHS, :standard" begin
                x0 = solve(LinearProblem(A, b), Alg(refine = 0)).u
                x5 = solve(LinearProblem(A, b), Alg(refine = 5)).u
                @test backward_err(A, x0, b) > 1.0e-10   # unrefined is F32-accurate only
                @test backward_err(A, x5, b) < 1.0e-14
            end

            @testset "matrix RHS" begin
                X0 = solve(LinearProblem(A, B), Alg(refine = 0)).u
                X5 = solve(LinearProblem(A, B), Alg(refine = 5)).u
                @test backward_err(A, X0, B) > 1.0e-10
                @test backward_err(A, X5, B) < 1.0e-14
            end

            @testset ":linesearch" begin
                x = solve(
                    LinearProblem(A, b), Alg(refine = 5, refine_update = :linesearch)
                ).u
                @test all(isfinite, x)
                @test backward_err(A, x, b) < 1.0e-14
            end

            @testset "refine = 0 adds nothing" begin
                # The default constructor and an explicit refine = 0 are identical, and
                # allocate no refinement buffers.
                x_default = solve(LinearProblem(A, b), Alg()).u
                x_zero = solve(LinearProblem(A, b), Alg(refine = 0)).u
                @test x_default == x_zero
                @test last(init(LinearProblem(A, b), Alg()).cacheval) == ()

                # It is the plain Float32 solve
                Aw = randn(n, n) + 10I
                bw = randn(n)
                x32 = Float64.(lu(Float32.(Aw)) \ Float32.(bw))
                @test solve(LinearProblem(Aw, bw), Alg()).u ≈ x32 rtol = 1.0e-5
            end

            @testset "residualsafety" begin
                # Off by default. When on, it checks the final residual against the
                # tolerances of the solve, as for the other LU factorizations.
                @test Alg().residualsafety == false
                ok(sol) = sol.retcode in (ReturnCode.Success, ReturnCode.Default)
                tol = (; abstol = 0.0, reltol = 1.0e-10)
                prob = LinearProblem(A, b)
                @test ok(solve(prob, Alg(refine = 5, residualsafety = true); tol...))
                # The unrefined Float32 solution does not meet the tolerance
                @test solve(prob, Alg(residualsafety = true); tol...).retcode ==
                    ReturnCode.APosterioriSafetyFailure

                # A failed check still reports the refinement steps taken: one step
                # lowers the residual but does not reach a tolerance near roundoff
                sol = solve(
                    prob, Alg(refine = 1, residualsafety = true);
                    abstol = 0.0, reltol = 1.0e-15
                )
                @test sol.retcode == ReturnCode.APosterioriSafetyFailure
                @test sol.iters == 1

                # A matrix right-hand side is checked as a whole
                probm = LinearProblem(A, randn(n, 3))
                @test ok(solve(probm, Alg(refine = 5, residualsafety = true); tol...))
                @test solve(probm, Alg(residualsafety = true); tol...).retcode ==
                    ReturnCode.APosterioriSafetyFailure

                # Nor does refinement that cannot converge; without the check the same
                # solve succeeds
                Ah = illcond(Float64, n, 9)
                bh = randn(n)
                probh = LinearProblem(Ah, bh)
                sol = solve(probh, Alg(refine = 10, residualsafety = true); tol...)
                @test sol.retcode == ReturnCode.APosterioriSafetyFailure
                @test ok(solve(probh, Alg(refine = 10); tol...))

                # Only a solve that factorizes is checked, as for the other LUs
                cache = init(probh, Alg(refine = 10, residualsafety = true); tol...)
                @test solve!(cache).retcode == ReturnCode.APosterioriSafetyFailure
                cache.b = randn(n)
                @test ok(solve!(cache))
            end

            @testset "cond = 1e9: the residual is never worse" begin
                # The Float32 factors are useless here, so refinement cannot converge,
                # but it must not make the residual larger.
                Ah = illcond(Float64, n, 9)
                bh = randn(n)
                x0 = solve(LinearProblem(Ah, bh), Alg(refine = 0)).u
                for update in (:standard, :linesearch)
                    x = solve(
                        LinearProblem(Ah, bh), Alg(refine = 10, refine_update = update)
                    ).u
                    @test norm(Ah * x - bh) <= norm(Ah * x0 - bh)
                end
            end

            if Alg in (
                    MKL32MixedLUFactorization, OpenBLAS32MixedLUFactorization,
                    AppleAccelerate32MixedLUFactorization,
                )
                @testset "refinement adds no allocations to a cached solve" begin
                    for update in (:standard, :linesearch)
                        alg = Alg(refine = 3, refine_update = update)
                        @test cached_solve_allocs(alg, A, b) <=
                            cached_solve_allocs(Alg(refine = 0), A, b)
                    end
                end
            end

            @testset "complex" begin
                Ac = illcond(ComplexF64, n)
                bc = randn(ComplexF64, n)
                x0 = solve(LinearProblem(Ac, bc), Alg(refine = 0)).u
                x5 = solve(LinearProblem(Ac, bc), Alg(refine = 5)).u
                @test backward_err(Ac, x5, bc) < 1.0e-14
                @test backward_err(Ac, x5, bc) < backward_err(Ac, x0, bc)
                x5l = solve(
                    LinearProblem(Ac, bc), Alg(refine = 5, refine_update = :linesearch)
                ).u
                @test all(isfinite, x5l)
                @test backward_err(Ac, x5l, bc) < 1.0e-14
            end

            @testset "cache reuse" begin
                cache = init(LinearProblem(A, b), Alg(refine = 5))
                @test backward_err(A, solve!(cache).u, b) < 1.0e-14
                b2 = randn(n)
                cache.b = b2
                @test backward_err(A, solve!(cache).u, b2) < 1.0e-14
                A2 = illcond(Float64, n)
                cache.A = A2
                cache.b = b
                @test backward_err(A2, solve!(cache).u, b) < 1.0e-14
            end

            @testset "steps are reported and refinement stops at roundoff" begin
                @test solve(LinearProblem(A, b), Alg()).iters == 0
                # A well-conditioned matrix reaches roundoff in a few steps, so most of
                # the allowed steps are skipped
                Aw = illcond(Float64, n, 2)
                sol = solve(LinearProblem(Aw, b), Alg(refine = 20))
                @test 1 <= sol.iters <= 4
                @test backward_err(Aw, sol.u, b) < 1.0e-14

                # The cached norm of A, used by the stopping test, follows a new matrix.
                # Scaling A down scales u up, so a stale (larger) norm would loosen the
                # stopping test by the same factor and end refinement early.
                cache = init(LinearProblem(Aw, b), Alg(refine = 20))
                solve!(cache)
                As = 1.0e-8 .* Aw
                cache.A = As
                sol = solve!(cache)
                @test last(cache.cacheval)[4][] ≈ norm(As)
                @test backward_err(As, sol.u, b) < 1.0e-15
                @test sol.iters <= 4
            end

            @testset "u and b sharing storage" begin
                # With `u0 = b` and `b` aliased, writing the solution overwrites `b`.
                # Refinement and the residual check must still use the `b` supplied, so
                # the result is the one from separate buffers.
                alias = LinearAliasSpecifier(alias_b = true)
                for kw in (
                        (; refine = 10), (; refine = 10, residualsafety = true),
                        (; residualsafety = true),
                    )
                    control = solve(LinearProblem(A, copy(b)), Alg(; kw...))
                    shared = copy(b)
                    sol = solve(LinearProblem(A, shared; u0 = shared), Alg(; kw...); alias)
                    @test sol.retcode == control.retcode
                    @test sol.u ≈ control.u
                end
                shared = copy(b)
                sol = solve(LinearProblem(A, shared; u0 = shared), Alg(refine = 10); alias)
                @test backward_err(A, sol.u, b) < 1.0e-14
            end
        end
    end
end

using LinearSolve, LinearAlgebra, SparseArrays, StableRNGs
using CUDACore, cuSPARSE, cuSOLVER # or using CUDA, cuSPARSE
using Test

@testset "Test default solver choice for CuSparse" begin
    b = Float64[1, 2, 3, 4]
    b_gpu = CUDACore.adapt(CuArray, b)

    A = Float64[
        1 1 0 0
        0 1 1 0
        0 0 3 1
        0 0 0 4
    ]
    A_gpu_csr = cuSPARSE.CuSparseMatrixCSR(sparse(A))
    A_gpu_csc = cuSPARSE.CuSparseMatrixCSC(sparse(A))
    prob_csr = LinearProblem(A_gpu_csr, b_gpu)
    prob_csc = LinearProblem(A_gpu_csc, b_gpu)

    A_sym = Float64[
        1 1 0 0
        1 0 0 2
        0 0 3 0
        0 2 0 0
    ]
    A_gpu_sym_csr = cuSPARSE.CuSparseMatrixCSR(sparse(A_sym))
    A_gpu_sym_csc = cuSPARSE.CuSparseMatrixCSC(sparse(A_sym))
    prob_sym_csr = LinearProblem(A_gpu_sym_csr, b_gpu)
    prob_sym_csc = LinearProblem(A_gpu_sym_csc, b_gpu)

    @testset "Test without CUDSS loaded" begin
        # assert CuDSS is not loaded yet
        @test !LinearSolve.cudss_loaded(A_gpu_csr)
        # csr fallback to krylov
        alg = solve(prob_csr).alg
        @test alg.alg == LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES
        # csc fallback to krylov
        alg = solve(prob_csc).alg
        @test alg.alg == LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES
        # csr symmetric fallback to krylov
        alg = solve(prob_sym_csr).alg
        @test alg.alg == LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES
        # csc symmetric fallback to krylov
        alg = solve(prob_sym_csc).alg
        @test alg.alg == LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES
    end

    using CUDSS

    @testset "Test with CUDSS loaded" begin
        @test LinearSolve.cudss_loaded(A_gpu_csr)
        # csr uses LU
        alg = solve(prob_csr).alg
        @test alg.alg == LinearSolve.DefaultAlgorithmChoice.LUFactorization
        # csc fallback to krylov
        alg = solve(prob_csc).alg
        @test alg.alg == LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES
        # csr symmetric uses LU/cholesky
        alg = solve(prob_sym_csr).alg
        @test alg.alg == LinearSolve.DefaultAlgorithmChoice.LUFactorization
        # csc symmetric fallback to krylov
        alg = solve(prob_sym_csc).alg
        @test alg.alg == LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES
    end
end

CUDACore.allowscalar(false)

n = 8
A = Matrix(I, n, n)
b = ones(n)
A1 = A / 1;
b1 = rand(n);
x1 = zero(b);
A2 = A / 2;
b2 = rand(n);
x2 = zero(b);

prob1 = LinearProblem(A1, b1; u0 = x1)
prob2 = LinearProblem(A2, b2; u0 = x2)

cache_kwargs = (; abstol = 1.0e-8, reltol = 1.0e-8, maxiter = 30)

function test_interface(alg, prob1, prob2)
    A1 = prob1.A
    b1 = prob1.b
    x1 = prob1.u0
    A2 = prob2.A
    b2 = prob2.b
    x2 = prob2.u0

    y = solve(prob1, alg; cache_kwargs...)
    @test CUDACore.@allowscalar(Array(A1 * y) ≈ Array(b1))

    cache = SciMLBase.init(prob1, alg; cache_kwargs...) # initialize cache
    solve!(cache)
    @test CUDACore.@allowscalar(Array(A1 * cache.u) ≈ Array(b1))

    cache.A = copy(A2)
    solve!(cache)
    @test CUDACore.@allowscalar(Array(A2 * cache.u) ≈ Array(b1))

    cache.b = copy(b2)
    solve!(cache)
    @test CUDACore.@allowscalar(Array(A2 * cache.u) ≈ Array(b2))

    return
end

@testset "$alg" for alg in (CudaOffloadLUFactorization(), CudaOffloadQRFactorization(), NormalCholeskyFactorization())
    test_interface(alg, prob1, prob2)
end

@testset "Simple GMRES: restart = $restart" for restart in (true, false)
    test_interface(SimpleGMRES(; restart), prob1, prob2)
end

A1 = prob1.A;
b1 = prob1.b;
x1 = prob1.u0;
y = solve(prob1)
@test A1 * y ≈ b1

using BlockDiagonals

@testset "Block Diagonal Specialization" begin
    # Seeded, Float32 end-to-end, and gated against the direct solution. The
    # earlier form compared the blocked and unblocked iterative answers to each
    # other at the default isapprox rtol (~3.4f-4): on GPU each path converges
    # to within the solver's own Float32 tolerance, so two correct answers can
    # legitimately differ by ~1f-3 and the comparison flaked (measured 9/400
    # draws on a T4; worst observed error vs direct was 8.6f-4).
    rng_bd = StableRNG(42)
    A_cpu = BlockDiagonal([rand(rng_bd, Float32, 2, 2) + 2.0f0 * I for _ in 1:3])
    b_cpu = rand(rng_bd, Float32, size(A_cpu, 1))
    ref = Matrix(A_cpu) \ b_cpu
    A = A_cpu |> cu
    b = b_cpu |> cu

    x1 = zero(b) |> cu
    x2 = zero(b) |> cu
    prob1 = LinearProblem(A, b, x1)
    prob2 = LinearProblem(A, b, x2)

    test_interface(SimpleGMRES(; blocksize = 2), prob1, prob2)

    u1 = solve(prob1, SimpleGMRES(; blocksize = 2)).u
    u2 = solve(prob2, SimpleGMRES()).u
    @test Array(u1) ≈ ref rtol = 5.0f-3
    @test Array(u2) ≈ ref rtol = 5.0f-3
    @test u1 ≈ u2 rtol = 5.0f-3
end

# Test Dispatches for Adjoint/Transpose Types
rng = StableRNG(0)

A = Matrix(Hermitian(rand(rng, 5, 5) + I)) |> cu
b = rand(rng, 5) |> cu
prob1 = LinearProblem(A', b)
prob2 = LinearProblem(transpose(A), b)

@testset "Adjoint/Transpose Type: $(alg)" for alg in (
        NormalCholeskyFactorization(),
        CholeskyFactorization(), LUFactorization(), QRFactorization(), nothing,
    )
    sol = solve(
        prob1, alg;
        alias = LinearAliasSpecifier(alias_A = false)
    )
    @test norm(A' * sol.u .- b) < 1.0e-5

    sol = solve(prob2, alg; alias = LinearAliasSpecifier(alias_A = false))
    @test norm(transpose(A) * sol.u .- b) < 1.0e-5
end

@testset "CUDSS" begin
    T = Float32
    n = 100
    A_cpu = sprand(rng, T, n, n, 0.05) + I
    x_cpu = zeros(T, n)
    b_cpu = rand(rng, T, n)

    A_gpu_csr = CuSparseMatrixCSR(A_cpu)
    b_gpu = CuVector(b_cpu)

    prob = LinearProblem(A_gpu_csr, b_gpu)
    sol = solve(prob)
end

# cuDSS's default analysis returned NaN with `info = 0` on this kind of matrix: a
# well-conditioned saddle-point system [M + hK B'; B 0] whose rows are permuted, so
# almost every diagonal entry is zero.
function saddle_permuted(m; h = 1.0e-2, rng = StableRNG(1))
    L1 = spdiagm(-1 => fill(-1.0, m - 1), 0 => fill(2.0, m), 1 => fill(-1.0, m - 1))
    Id = sparse(1.0I, m, m)
    K = kron(Id, L1) + kron(L1, Id)
    n = m * m
    nc = n ÷ 4
    B = sparse(1:nc, 4 .* (1:nc), ones(nc), nc, n) -
        sparse(1:nc, 4 .* (1:nc) .- 1, ones(nc), nc, n)
    A = [sparse(1.0I, n, n) + h * K B'; B spzeros(nc, nc)]
    return A[sortperm(rand(rng, size(A, 1))), :], rand(rng, size(A, 1))
end

@testset "CUDSS: mostly zero diagonal gives a finite solution" begin
    if !CUDACore.functional()
        @info "CUDA not functional, skipping the cuDSS zero-diagonal test"
        @test_skip false
    else
        A, b = saddle_permuted(60)
        @test count(iszero, diag(A)) > 0.9 * size(A, 1)
        relres(x) = norm(A * Array(x) - b) / norm(b)
        dA = CuSparseMatrixCSR{Float64, Int32}(A)
        db = CuVector(b)
        function matched(solver)
            return pkgversion(CUDSS) < v"0.8" ? CUDSS.cudss_get(solver, "use_matching") == 1 :
                CUDSS.cudss_get(solver, "matching_alg") != 0
        end

        function unmatched_analysis(A)
            if pkgversion(CUDSS) < v"1"
                return LinearSolve.ArrayInterface.lu_instance(A)
            end
            solver = CUDSS.CudssSolver(A, "G", 'F')
            CUDSS.cudss_set(solver, "matching_alg", "none")
            n = size(A, 1)
            CUDSS.cudss("analysis", solver, similar(A.nzVal, n), similar(A.nzVal, n))
            return solver
        end

        @testset "$name" for (name, alg) in (("default", nothing), ("LUFactorization", LUFactorization()))
            cache = init(LinearProblem(dA, db), alg)
            sol = solve!(cache)
            @test SciMLBase.successful_retcode(sol)
            @test all(isfinite, Array(sol.u))
            @test relres(sol.u) < 1.0e-10
            # Same pattern, new values: the refactorization keeps the matched analysis.
            cache.A = CuSparseMatrixCSR{Float64, Int32}(2 * A)
            sol = solve!(cache)
            @test SciMLBase.successful_retcode(sol)
            @test norm(2 * A * Array(sol.u) - b) / norm(b) < 1.0e-10
        end

        @testset "value updates can invalidate matching with identical indices" begin
            for Ti in (Int32, Int64), alg in (nothing, LUFactorization())
                S, rhs = saddle_permuted(8)
                shifted = copy(transpose(S + 5.0I))
                M = CuSparseMatrixCSR{Float64, Ti}(
                    CuArray(Ti.(shifted.colptr)), CuArray(Ti.(rowvals(shifted))),
                    CuArray(nonzeros(shifted)), size(S)
                )
                cache = init(
                    LinearProblem(M, CuArray(rhs)), alg;
                    alias = LinearAliasSpecifier(alias_A = true)
                )
                @test cache.A === M
                @test SciMLBase.successful_retcode(solve!(cache))
                # Restore the original diagonal without dropping stored zeros.
                for i in axes(S, 1)
                    shifted[i, i] = S[i, i]
                end
                copyto!(M.nzVal, nonzeros(shifted))
                cache.A = M
                sol = solve!(cache)
                @test SciMLBase.successful_retcode(sol)
                @test norm(S * Array(sol.u) - rhs) / norm(rhs) < 1.0e-10
                cache.b = CuArray(2rhs)
                sol = solve!(cache)
                @test SciMLBase.successful_retcode(sol)
                @test norm(S * Array(sol.u) - 2rhs) / norm(2rhs) < 1.0e-10
            end
        end

        @testset "matching with an aliased right-hand side" begin
            bu = CuArray(b)
            cache = init(
                LinearProblem(dA, bu; u0 = bu), LUFactorization();
                alias = LinearAliasSpecifier(alias_b = true)
            )
            @test cache.u === cache.b
            cache.cacheval = unmatched_analysis(dA)
            sol = solve!(cache)
            @test SciMLBase.successful_retcode(sol)
            @test relres(sol.u) < 1.0e-10
        end

        @testset "zero diagonal threshold" begin
            ext = Base.get_extension(LinearSolve, :LinearSolveCUDSSExt)
            D = spdiagm(ones(10))
            D[1, 1] = 0.0
            @test !ext.needs_matching(CuSparseMatrixCSR(D))
            D[2, 2] = 0.0
            @test ext.needs_matching(CuSparseMatrixCSR(D))
            dropzeros!(D)
            @test ext.needs_matching(CuSparseMatrixCSR(D))
        end

        @testset "the analysis is matched up front" begin
            cache = init(LinearProblem(dA, db), LUFactorization())
            @test matched(cache.cacheval)
        end

        # Whether the unmatched analysis gives NaN on this matrix depends on the GPU and the
        # cuDSS version (it was reported with CUDSS.jl 0.8.1 on an H100), so only the end
        # result is asserted here; the next testset forces the retry.
        @testset "an unmatched analysis ends with a finite solution" begin
            cache = init(LinearProblem(dA, db), LUFactorization())
            cache.cacheval = unmatched_analysis(dA)
            sol = solve!(cache)
            @test SciMLBase.successful_retcode(sol)
            @test all(isfinite, Array(sol.u))
            @test relres(sol.u) < 1.0e-10
        end

        # A NaN in `b` makes every solve non-finite, so the retry is certain to run and
        # certain to fail: it must leave a matched factorization and report Failure.
        @testset "a non-finite solution is retried with matching, then fails" begin
            b_nan = copy(b)
            b_nan[1] = NaN
            cache = init(LinearProblem(dA, CuVector(b_nan)), LUFactorization())
            cache.cacheval = unmatched_analysis(dA)
            @test !matched(cache.cacheval)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Failure
            @test matched(cache.cacheval)

            # Matching already on is redone too: its scalings may be stale.
            cache = init(LinearProblem(dA, CuVector(b_nan)), LUFactorization())
            previous = cache.cacheval
            @test matched(previous)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Failure
            @test cache.cacheval !== previous
            @test matched(cache.cacheval)
        end
    end
end

# Include CUSOLVERRF tests if available
if Base.find_package("CUSOLVERRF") !== nothing
    @testset "CUSOLVERRF" begin
        include("cusolverrf.jl")
    end
end

# A `WOperator` with a device Jacobian used to default to `LHLFactorization`, whose
# reduction runs on the host: `CuArray <: DenseArray`, so `A.J isa DenseMatrix` holds on
# the GPU and `_lhl_defaultable` accepted it. The solve then died on scalar indexing.
@testset "WOperator on the GPU does not default to LHLFactorization" begin
    n = 64
    γ = 0.1
    J = CUDACore.adapt(CuArray, rand(n, n) + n * I)
    b_gpu = CUDACore.adapt(CuArray, rand(n))
    W = LinearSolve.WOperator{true}(I, γ, J, similar(b_gpu))

    @test LinearSolve.defaultalg(W, b_gpu, OperatorAssumptions(true)).alg !==
        LinearSolve.DefaultAlgorithmChoice.LHLFactorization

    sol = solve(LinearProblem(W, b_gpu))
    @test SciMLBase.successful_retcode(sol)
    ref = Array(J - I / γ) \ Array(b_gpu)
    @test Array(sol.u) ≈ ref rtol = 1.0e-6

    # A host `WOperator` of the same shape still takes the LHL path.
    Jc = rand(n, n) + n * I
    bc = rand(n)
    Wc = LinearSolve.WOperator{true}(I, γ, Jc, similar(bc))
    @test LinearSolve.defaultalg(Wc, bc, OperatorAssumptions(true)).alg ===
        LinearSolve.DefaultAlgorithmChoice.LHLFactorization
end

# Two separate failures kept a non-square GPU `A` from solving at all.
#
# `_init_default_cacheval` builds a cacheval for every algorithm slot before it knows
# which one it will use, and two of those slots called `cholesky` on `A` itself, so
# `init` threw `DimensionMismatch` before any algorithm ran. Then for a wide `A`, the
# QR solve itself threw: a GPU `qr` factors a wide matrix, but solving with the result
# builds `UpperTriangular(R)` on a non-square `R`.
# See https://github.com/SciML/NonlinearSolve.jl/issues/746 and #857.
@testset "Non-square GPU matrices" begin
    tall = CUDACore.adapt(CuArray, Float32[1 2; 3 4; 5 6; 7 8])
    btall = CUDACore.adapt(CuArray, Float32[1, 2, 3, 4])
    wide = CUDACore.adapt(CuArray, Float32[1 2 3 4; 5 6 7 8])
    bwide = CUDACore.adapt(CuArray, Float32[1, 2])

    @testset "$name" for (name, A, b) in (("tall", tall, btall), ("wide", wide, bwide))
        ref = Array(A) \ Array(b)

        # `init` is where every slot gets built, and where this used to throw.
        cache = init(LinearProblem(A, b))
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test Array(sol.u) ≈ ref rtol = 1.0e-4

        @test LinearSolve.defaultalg(A, b, OperatorAssumptions(false)).alg ===
            LinearSolve.DefaultAlgorithmChoice.QRFactorization
        @test Array(solve(LinearProblem(A, b), QRFactorization()).u) ≈ ref rtol = 1.0e-4
    end

    # The wide solve has to be the minimum-norm one, which is what dense `\` gives on
    # the CPU. Agreeing on the residual alone would not distinguish it from any other
    # point on the solution manifold.
    xwide = Array(solve(LinearProblem(wide, bwide)).u)
    @test norm(xwide) ≈ norm(Array(wide) \ Array(bwide)) rtol = 1.0e-4
    @test Array(wide) * xwide ≈ Array(bwide) rtol = 1.0e-4
end

# `CUSPARSE.ilu02(A)` returns the ILU factors packed back into a CuSparseMatrix, which
# holds the factorization but cannot apply it. Passing it as `Pl` used to fail inside
# the Krylov iteration with a bare `MethodError` on `ldiv!`, naming neither the
# preconditioner nor a way forward. See https://github.com/SciML/LinearSolve.jl/issues/341.
@testset "A raw CUSPARSE matrix is rejected as a preconditioner (#341)" begin
    n = 200
    A_cpu = spdiagm(-1 => -ones(n - 1), 0 => 4ones(n), 1 => -ones(n - 1))
    b_cpu = rand(StableRNG(341), n)
    ref = Matrix(A_cpu) \ b_cpu

    A_gpu = cuSPARSE.CuSparseMatrixCSR(cuSPARSE.CuSparseMatrixCSC(A_cpu))
    b_gpu = CUDACore.adapt(CuArray, b_cpu)

    P_raw = cuSPARSE.ilu02(copy(A_gpu), 'O')
    # The three-argument `ldiv!` exists for this type while the two-argument one the
    # preconditioner path calls does not, which is precisely why the old failure was a
    # `MethodError` from inside the iteration rather than anything actionable.
    @test !LinearSolve._has_ldiv(P_raw, b_gpu)

    err = try
        solve(LinearProblem(A_gpu, b_gpu), KrylovJL_GMRES(); Pl = P_raw)
        nothing
    catch e
        e
    end
    @test err !== nothing
    @test !(err isa MethodError)
    @test occursin("kp_ilu0", sprint(showerror, err))

    # A preconditioner coming from `precs` goes through the same check.
    err_precs = try
        solve(
            LinearProblem(A_gpu, b_gpu),
            KrylovJL_GMRES(precs = (A, p) -> (cuSPARSE.ilu02(copy(A), 'O'), I))
        )
        nothing
    catch e
        e
    end
    @test err_precs !== nothing
    @test !(err_precs isa MethodError)

    # Defining `ldiv!` yourself is the way out, so it must not be caught. A Jacobi
    # preconditioner is used for the solve so this asserts the check, not a
    # hand-rolled ILU application.
    dinv = CUDACore.adapt(CuArray, 1 ./ diag(Matrix(A_cpu)))
    Pd = LinearSolve.InvPreconditioner(Diagonal(dinv))
    @test LinearSolve._check_preconditioner_support(Pd, b_gpu) === nothing
    sol = solve(LinearProblem(A_gpu, b_gpu), KrylovJL_GMRES(); Pl = Pd, maxiters = 400)
    @test Array(sol.u) ≈ ref rtol = 1.0e-6

    # Only the preconditioner slot is affected; the same type as `A` still solves.
    @test Array(solve(LinearProblem(A_gpu, b_gpu), KrylovJL_GMRES(); maxiters = 400).u) ≈
        ref rtol = 1.0e-6
end

@testset "CUDAOffload32MixedLUFactorization: iterative refinement" begin
    rng = StableRNG(21)
    n = 100
    # cond(A) = 1e5: the Float32 factorization alone gives about 1e-8 backward error
    Q1 = Matrix(qr(randn(rng, n, n)).Q)
    Q2 = Matrix(qr(randn(rng, n, n)).Q)
    A = Q1 * Diagonal(exp10.(range(0, -5, length = n))) * Q2'
    b = randn(rng, n)
    backward_err(A, x, b) = norm(A * x - b) / (norm(A) * norm(x) + norm(b))

    sol0 = solve(LinearProblem(A, b), CUDAOffload32MixedLUFactorization())
    @test sol0.iters == 0
    @test backward_err(A, sol0.u, b) > 1.0e-10
    for refine_update in (:standard, :linesearch)
        alg = CUDAOffload32MixedLUFactorization(; refine = 10, refine_update)
        sol = solve(LinearProblem(A, b), alg)
        @test backward_err(A, sol.u, b) < 1.0e-14
        @test 1 <= sol.iters <= 10
    end

    # Cache reuse: new right-hand side, then a new matrix
    cache = init(LinearProblem(A, b), CUDAOffload32MixedLUFactorization(refine = 10))
    solve!(cache)
    b2 = randn(rng, n)
    cache.b = b2
    @test backward_err(A, solve!(cache).u, b2) < 1.0e-14
    A2 = A + I
    cache.A = A2
    @test backward_err(A2, solve!(cache).u, b2) < 1.0e-14

    # residualsafety: the refined solution passes the residual check, the unrefined
    # Float32 solution does not. Without the check the retcode is `Default`, as on main.
    tol = (; abstol = 0.0, reltol = 1.0e-10)
    prob = LinearProblem(A, b)
    alg_rs(refine) = CUDAOffload32MixedLUFactorization(; refine, residualsafety = true)
    @test solve(prob, alg_rs(10); tol...).retcode == ReturnCode.Default
    @test solve(prob, alg_rs(0); tol...).retcode == ReturnCode.APosterioriSafetyFailure
    @test solve(prob, CUDAOffload32MixedLUFactorization(); tol...).retcode ==
        ReturnCode.Default

    # With `u0 = b` and `b` aliased, writing the solution overwrites `b`. Refinement and
    # the residual check must use the `b` supplied, as with separate buffers.
    alias = LinearAliasSpecifier(alias_b = true)
    for kw in ((; refine = 10), (; refine = 10, residualsafety = true))
        alg = CUDAOffload32MixedLUFactorization(; kw...)
        control = solve(LinearProblem(A, copy(b)), alg)
        shared = copy(b)
        sol = solve(LinearProblem(A, shared; u0 = shared), alg; alias)
        @test sol.retcode == control.retcode
        @test sol.u ≈ control.u
        @test backward_err(A, sol.u, b) < 1.0e-14
    end
end

@testset "cuDSS symbolic reuse with a mutable CSR matrix" begin
    # The first move changes only colVal. The next changes only rowPtr.
    a = sparse([4.0 0 0 0; 0 4 1 0; 0 1 4 0; 0 0 0 4])
    b = sparse([4.0 0 0 0; 0 4 0 1; 0 1 4 0; 0 0 0 4])
    c = sparse([4.0 1 0 1; 0 4 0 0; 0 0 4 0; 0 0 0 4])
    d = spdiagm(fill(4.0, 4))
    x = [1.0, 2.0, 3.0, 4.0]
    for Ti in (Int32, Int64), alg in (LUFactorization(), nothing)
        function csr(M)
            # Older cuSPARSE releases lack CSR-to-CSR index conversion.
            Mt = copy(transpose(M))
            return CuSparseMatrixCSR{Float64, Ti}(
                CuArray(Ti.(Mt.colptr)), CuArray(Ti.(rowvals(Mt))),
                CuArray(nonzeros(Mt)), size(M)
            )
        end
        A = csr(a)
        prob = LinearProblem(A, CuArray(a * x))
        cache = init(prob, alg; alias = LinearSolve.LinearAliasSpecifier(alias_A = true))
        factor() = alg === nothing ? cache.cacheval.LUFactorization : cache.cacheval
        # Analysis already ran in init. Change the structure before the first solve.
        for (M, reuse) in (
                (b, false), (2b, true), (c, false), (2c, true),
                (d, false), (a, false), (2a, true), (b, false), (a, false),
            )
            prior = factor()
            copyto!(A, csr(M))
            cache.A = A
            cache.b = CuArray(M * x)
            sol = solve!(cache)
            @test SciMLBase.successful_retcode(sol)
            @test Array(sol.u) ≈ x
            @test (prior === factor()) == reuse
        end
        prior = factor()
        cache.b = CuArray(a * (2x))
        @test Array(solve!(cache).u) ≈ 2x
        @test factor() === prior
    end
end

using LinearSolve
using LinearAlgebra
using Krylov: GmresWorkspace
using SparseArrays
using Random
using SciMLLogging
using Test

function _ilu0_test_lap1d(n::Int; shift = 0.1, T = Float64)
    return spdiagm(
        -1 => fill(T(-1), n - 1), 0 => fill(T(2 + shift), n), 1 => fill(T(-1), n - 1)
    )
end

function _ilu0_test_lap2d_5pt(nx::Int; shift = 0.0, T = Float64)
    T1 = spdiagm(
        -1 => fill(T(-1), nx - 1), 0 => fill(T(2), nx), 1 => fill(T(-1), nx - 1)
    )
    In = sparse(I, nx, nx)
    A = kron(In, T1) + kron(T1, In)
    return iszero(shift) ? A : A + T(shift) * I
end

function _ilu0_test_lap3d_7pt(nx::Int; shift = 0.0, T = Float64)
    T1 = spdiagm(
        -1 => fill(T(-1), nx - 1), 0 => fill(T(2), nx), 1 => fill(T(-1), nx - 1)
    )
    In = sparse(I, nx, nx)
    In2 = sparse(I, nx^2, nx^2)
    A = kron(In2, T1) + kron(In, kron(T1, In)) + kron(T1, In2)
    return iszero(shift) ? A : A + T(shift) * I
end

function _ilu0_test_bcr_like(n::Int; nhubs::Int = max(5, div(n, 200)), seed::Int = 7, T = Float64)
    rng = MersenneTwister(seed)
    Is = Int[]
    Js = Int[]
    Vs = T[]
    for i in 1:n
        push!(Is, i)
        push!(Js, i)
        push!(Vs, T(-100 - 10^(rand(rng) * 3 - 2)))
        i < n && (push!(Is, i + 1); push!(Js, i); push!(Vs, T(10^(rand(rng) * 1.5 - 1))))
        i > 1 && rand(rng) < 0.7 &&
            (push!(Is, i - 1); push!(Js, i); push!(Vs, T(10^(rand(rng) * 1.5 - 1))))
        for _ in 1:2
            j = rand(rng, 1:n)
            j != i && (push!(Is, j); push!(Js, i); push!(Vs, T(rand(rng))))
        end
    end
    for h in randperm(rng, n)[1:nhubs]
        for k in randperm(rng, n)[1:min(25, n)]
            k == h && continue
            push!(Is, h)
            push!(Js, k)
            push!(Vs, T(rand(rng)))
            push!(Is, k)
            push!(Js, h)
            push!(Vs, T(rand(rng)))
        end
    end
    return sparse(Is, Js, Vs, n, n)
end

function _ilu0_default_warm_allocs(cache, Awork)
    cache.A = Awork
    solve!(cache)
    cache.A = Awork
    return @allocated solve!(cache)
end

@testset "DefaultLinearSolver ILU(0)-GMRES" begin
    DAC = LinearSolve.DefaultAlgorithmChoice

    @testset "Selection predicate and defaultalg" begin
        # Non-selected cases: small, 1D, diagonal, dense-in-sparse, missing/zero diag,
        # saddle-point, non-square, BigFloat, batched RHS
        @test LinearSolve.defaultalg(
            _ilu0_test_lap3d_7pt(8), zeros(512), OperatorAssumptions(true)
        ).alg === DAC.KLUFactorization
        @test LinearSolve.defaultalg(
            _ilu0_test_lap1d(2000), zeros(2000), OperatorAssumptions(true)
        ).alg === DAC.SupernodalLUFactorization
        @test LinearSolve.defaultalg(
            _ilu0_test_lap1d(16000), zeros(16000), OperatorAssumptions(true)
        ).alg === DAC.SupernodalLUFactorization
        @test LinearSolve.defaultalg(
            spdiagm(0 => ones(2000)), zeros(2000), OperatorAssumptions(true)
        ).alg === DAC.SupernodalLUFactorization
        @test LinearSolve.defaultalg(
            spdiagm(0 => ones(9000)), zeros(9000), OperatorAssumptions(true)
        ).alg === DAC.KLUFactorization

        if Sys.WORD_SIZE == 64
            A_dense_sp = sprand(1200, 1200, 0.05) + 10I
            @test LinearSolve.defaultalg(
                A_dense_sp, zeros(1200), OperatorAssumptions(true)
            ).alg === DAC.SupernodalLUFactorization
        end

        A_missing = _ilu0_test_bcr_like(1200)
        A_missing[1, 1] = 0.0
        dropzeros!(A_missing)
        @test LinearSolve.defaultalg(
            A_missing, zeros(1200), OperatorAssumptions(true)
        ).alg !== DAC.KrylovJL_GMRES_ILU0

        A_zerodiag = _ilu0_test_bcr_like(1200)
        A_zerodiag[5, 5] = 0.0
        @test LinearSolve.defaultalg(
            A_zerodiag, zeros(1200), OperatorAssumptions(true)
        ).alg !== DAC.KrylovJL_GMRES_ILU0

        # Non-square sparse
        @test LinearSolve.defaultalg(
            sprand(1200, 1000, 0.005), zeros(1200), OperatorAssumptions(false)
        ).alg !== DAC.KrylovJL_GMRES_ILU0

        # Batched RHS
        A3d_12 = _ilu0_test_lap3d_7pt(12; shift = 0.1)
        @test !LinearSolve._use_sparse_ilu0_gmres(A3d_12, zeros(size(A3d_12, 1), 2))

        # BigFloat stays on PureKLU
        A_bf = _ilu0_test_lap3d_7pt(11; T = BigFloat)
        @test LinearSolve.defaultalg(
            A_bf, zeros(BigFloat, size(A_bf, 1)), OperatorAssumptions(true)
        ).alg === DAC.KLUFactorization

        # Selected high-fill cases (3D 7-pt and BCR-like)
        @test LinearSolve.defaultalg(
            A3d_12, zeros(size(A3d_12, 1)), OperatorAssumptions(true)
        ).alg === DAC.KrylovJL_GMRES_ILU0

        A_bcr = _ilu0_test_bcr_like(1122)
        @test LinearSolve.defaultalg(
            A_bcr, zeros(size(A_bcr, 1)), OperatorAssumptions(true)
        ).alg === DAC.KrylovJL_GMRES_ILU0

        # All-zero prototype with valid 3D pattern still selects ILU0-GMRES
        A_proto = SparseMatrixCSC(
            A3d_12.m, A3d_12.n, copy(A3d_12.colptr), copy(rowvals(A3d_12)),
            zeros(nnz(A3d_12))
        )
        @test LinearSolve.defaultalg(
            A_proto, zeros(size(A_proto, 1)), OperatorAssumptions(true)
        ).alg === DAC.KrylovJL_GMRES_ILU0

        # Large 2D 5-pt stencil: unshifted stays on SupernodalLU, shifted selects ILU0-GMRES
        if Sys.WORD_SIZE == 64
            A2d_unshifted = _ilu0_test_lap2d_5pt(125)
            @test size(A2d_unshifted, 1) >= 15_000
            @test LinearSolve.defaultalg(
                A2d_unshifted, zeros(size(A2d_unshifted, 1)), OperatorAssumptions(true)
            ).alg === DAC.SupernodalLUFactorization

            # Weakly shifted 2D 5-pt stencils (ratio 1.0025 / 1.0125) stay on SupernodalLU:
            # ILU(0)-GMRES takes too many iterations to beat direct LU on refactor / re-solve.
            for weak_shift in (0.01, 0.05)
                A2d_weak = _ilu0_test_lap2d_5pt(125; shift = weak_shift)
                @test LinearSolve.defaultalg(
                    A2d_weak, zeros(size(A2d_weak, 1)), OperatorAssumptions(true)
                ).alg === DAC.SupernodalLUFactorization
            end

            # Neumann-boundary 2D FD at N = 40_000 with δ = 0.01 (ratio 1.0025) stays direct.
            d_neu = fill(2.0, 200)
            d_neu[1] = 1.0
            d_neu[end] = 1.0
            T_neu = spdiagm(-1 => fill(-1.0, 199), 0 => d_neu, 1 => fill(-1.0, 199))
            I_neu = sparse(I, 200, 200)
            A2d_neu_weak = kron(I_neu, T_neu) + kron(T_neu, I_neu) + 0.01 * I
            @test LinearSolve.defaultalg(
                A2d_neu_weak, zeros(size(A2d_neu_weak, 1)), OperatorAssumptions(true)
            ).alg === DAC.SupernodalLUFactorization

            A2d_large = _ilu0_test_lap2d_5pt(125; shift = 0.1)
            @test size(A2d_large, 1) >= 15_000
            @test LinearSolve.defaultalg(
                A2d_large, zeros(size(A2d_large, 1)), OperatorAssumptions(true)
            ).alg === DAC.KrylovJL_GMRES_ILU0
        end

        # All 4 BLAS element types and Int32/Int64 index types
        idx_types = Sys.WORD_SIZE == 64 ? (Int64, Int32) : (Int32,)
        for T in (Float32, Float64, ComplexF32, ComplexF64), Ti in idx_types
            At = SparseMatrixCSC{T, Ti}(_ilu0_test_lap3d_7pt(11; shift = 0.2, T))
            if T <: Complex
                At = At + T(0.1im) * I
            end
            bt = ones(T, size(At, 1))
            @test LinearSolve.defaultalg(At, bt, OperatorAssumptions(true)).alg ===
                DAC.KrylovJL_GMRES_ILU0
        end
    end

    @testset "Lazy init_cacheval and type inference" begin
        # Dense cache must not hold an ILU(0)-GMRES cache object
        c_dense = init(LinearProblem(rand(8, 8) + 8I, ones(8)))
        @test getfield(c_dense.cacheval, :KrylovJL_GMRES_ILU0) === nothing

        # Small sparse cache shares the immutable placeholder until used
        A_small = _ilu0_test_lap2d_5pt(5; shift = 0.1)
        c_small = init(LinearProblem(A_small, ones(size(A_small, 1))))
        @test c_small.alg.alg === DAC.KLUFactorization
        @test getfield(c_small.cacheval, :KrylovJL_GMRES_ILU0) ===
            LinearSolve.PREALLOCATED_SPARSE_ILU0_GMRES_F64

        # Inference checks on both small and large sparse problems
        A3d = _ilu0_test_lap3d_7pt(11; shift = 0.2)
        b3d = ones(size(A3d, 1))
        @inferred init(LinearProblem(A_small, ones(size(A_small, 1))), nothing)
        @inferred init(LinearProblem(A3d, b3d), nothing)
        @inferred solve(LinearProblem(A3d, b3d))
    end

    @testset "Sparse ILU(0)-GMRES cache constructors" begin
        T = ComplexF32
        A = SparseMatrixCSC{T, Int32}(spdiagm(0 => T[2, 3]))
        b = view(T[2, 3, 0], 1:2)
        alg = LinearSolve.DefaultLinearSolver(DAC.KrylovJL_GMRES_ILU0)
        c = @inferred LinearSolve._init_sparse_ilu0_gmres_cacheval(alg, A, b)
        @test c.ws === nothing
        ws = GmresWorkspace(A, b)
        filled = @inferred LinearSolve._SparseILU0GMRESCache(c.precs, ws, false, false)
        @test typeof(filled) === typeof(c)
        @test filled.ws === ws
        @test typeof(@inferred LinearSolve._fresh_sparse_ilu0_gmres_cache(filled)) === typeof(c)
        @test_throws MethodError LinearSolve._SparseILU0GMRESCache(c.precs, nothing, false, false)
    end

    @testset "Accuracy across all 4 BLAS element types" begin
        rng = MersenneTwister(1643)
        for T in (Float64, Float32, ComplexF64, ComplexF32)
            A = _ilu0_test_lap3d_7pt(11; shift = 0.2, T)
            if T <: Complex
                A = A + T(0.15im) * I
            end
            n = size(A, 1)
            x_true = T <: Complex ?
                T.(randn(rng, n) .+ im .* randn(rng, n)) :
                T.(randn(rng, n))
            b = A * x_true
            sol = solve(LinearProblem(A, b))
            @test sol.retcode === ReturnCode.Success
            @test eltype(sol.u) === T
            @test sol.cache === nothing
            tol = real(T) === Float64 ? 1.0e-10 : 1.0f-4
            @test norm(A * sol.u - b) / norm(b) < tol
            @test norm(sol.u - x_true) / norm(x_true) < tol * 100
        end
    end

    @testset "Warm init/solve!/reinit! cache lifecycle" begin
        rng = MersenneTwister(42)
        A = _ilu0_test_lap3d_7pt(12; shift = 0.2)
        n = size(A, 1)
        x1 = randn(rng, n)
        b1 = A * x1
        cache = init(LinearProblem(copy(A), copy(b1)))
        @test cache.alg.alg === DAC.KrylovJL_GMRES_ILU0
        sol1 = solve!(cache)
        @test sol1.retcode === ReturnCode.Success
        @test norm(A * sol1.u - b1) / norm(b1) < 1.0e-10
        @test sol1.cache === nothing

        sc = getfield(cache.cacheval, :KrylovJL_GMRES_ILU0)
        P1 = sc.precs.precon
        ws1 = sc.ws
        @test P1 isa ILU0Preconditioner{Float64, Int}
        @test ws1 !== nothing

        # RHS-only update (via setproperty! and reinit!) must NOT refactorize
        inv_diag_copy = copy(P1.inv_diag)
        nonzeros(cache.A) .*= 5.0 # silent mutation without marking fresh
        b2 = A * (2.0 .* x1)
        cache.b = b2
        @test !cache.isfresh
        @test !cache.precsisfresh
        solve!(cache)
        @test sc.precs.precon === P1
        @test sc.ws === ws1
        @test P1.inv_diag == inv_diag_copy
        nonzeros(cache.A) ./= 5.0

        reinit!(cache; b = b1)
        @test !cache.isfresh
        @test !cache.precsisfresh
        sol_r = solve!(cache)
        @test sc.precs.precon === P1
        @test P1.inv_diag == inv_diag_copy
        @test norm(A * sol_r.u - b1) / norm(b1) < 1.0e-10

        # Same-pattern numeric update reuses exact preconditioner and workspace
        A2 = copy(A)
        nonzeros(A2) .*= 1.5
        b_a2 = A2 * x1
        cache.A = A2
        cache.b = b_a2
        sol2 = solve!(cache)
        @test sol2.retcode === ReturnCode.Success
        @test sc.precs.precon === P1
        @test sc.ws === ws1
        @test P1.inv_diag != inv_diag_copy
        @test norm(A2 * sol2.u - b_a2) / norm(b_a2) < 1.0e-10

        # Check warm refactor + solve allocation budget
        alloc = _ilu0_default_warm_allocs(cache, A2)
        @test alloc <= 256

        # Changed sparsity pattern rebuilds preconditioner cleanly
        A3 = copy(A2)
        A3[1, 10] = 0.05
        A3[10, 1] = 0.05
        b_a3 = A3 * x1
        reinit!(cache; A = A3, b = b_a3)
        sol3 = solve!(cache)
        @test sol3.retcode === ReturnCode.Success
        @test sc.precs.precon !== P1
        @test norm(A3 * sol3.u - b_a3) / norm(b_a3) < 1.0e-10

        # Aliasing u0 === b with alias_b = true
        buf = copy(b1)
        cache_alias = init(
            LinearProblem(copy(A), buf; u0 = buf);
            alias = LinearAliasSpecifier(alias_b = true)
        )
        sol_alias = solve!(cache_alias)
        @test sol_alias.retcode === ReturnCode.Success
        @test norm(A * sol_alias.u - b1) / norm(b1) < 1.0e-10
    end

    @testset "Tolerance propagation" begin
        rng = MersenneTwister(99)
        A = _ilu0_test_lap3d_7pt(12; shift = 0.01)
        b = randn(rng, size(A, 1))

        sol_default = solve(LinearProblem(A, b))
        sol_loose = solve(LinearProblem(A, b); reltol = 1.0e-3, abstol = 1.0e-3)
        @test sol_loose.retcode === ReturnCode.Success
        @test sol_loose.iters < sol_default.iters
        @test norm(A * sol_loose.u - b) / norm(b) < 1.0e-2

        cache = init(LinearProblem(A, b))
        sol_init = solve!(cache)
        LinearSolve.update_tolerances!(cache; abstol = 1.0e-3, reltol = 1.0e-3)
        sol_updated_loose = solve!(cache)
        @test sol_updated_loose.retcode === ReturnCode.Success
        @test sol_updated_loose.iters < sol_init.iters

        LinearSolve.update_tolerances!(cache; abstol = 1.0e-11, reltol = 1.0e-11)
        sol_updated_tight = solve!(cache)
        @test sol_updated_tight.retcode === ReturnCode.Success
        @test norm(A * sol_updated_tight.u - b) / norm(b) < 1.0e-10
    end

    @testset "Fallbacks and verbosity" begin
        rng = MersenneTwister(77)
        A_base = _ilu0_test_lap3d_7pt(11; shift = 0.2)
        n = size(A_base, 1)
        b = randn(rng, n)
        alg_ilu0 = LinearSolve.DefaultLinearSolver(DAC.KrylovJL_GMRES_ILU0)
        alg_nofb = LinearSolve.DefaultLinearSolver(DAC.KrylovJL_GMRES_ILU0; safetyfallback = false)

        # 1. ILU(0) breakdown (zero pivot) falls back to SupernodalLU
        A_zero_piv = copy(A_base)
        A_zero_piv[1, 1] = 0.0
        @test_logs (:warn, r"ILU\(0\).*SupernodalLUFactorization") solve(
            LinearProblem(A_zero_piv, b), alg_ilu0;
            verbose = LinearVerbosity(default_lu_fallback = WarnLevel())
        )
        # Standard and Minimal presets must remain silent on fallback
        @test_logs solve(
            LinearProblem(A_zero_piv, b), alg_ilu0;
            verbose = LinearVerbosity(Standard())
        )
        @test_logs solve(
            LinearProblem(A_zero_piv, b), alg_ilu0;
            verbose = LinearVerbosity(Minimal())
        )
        sol_fb = solve(LinearProblem(A_zero_piv, b), alg_ilu0)
        @test sol_fb.retcode === ReturnCode.Success
        @test norm(A_zero_piv * sol_fb.u - b) / norm(b) < 1.0e-10

        # safetyfallback = false reports failure instead of falling back
        sol_nofb = solve(LinearProblem(A_zero_piv, b), alg_nofb; verbose = false)
        @test sol_nofb.retcode === ReturnCode.Failure

        # 2. GMRES non-convergence (maxiters = 1) falls back to SupernodalLU
        @test_logs (:warn, r"ILU\(0\)-GMRES failed to converge.*SupernodalLUFactorization") solve(
            LinearProblem(A_base, b), alg_ilu0;
            maxiters = 1,
            verbose = LinearVerbosity(default_lu_fallback = WarnLevel())
        )
        sol_mi_nofb = solve(
            LinearProblem(A_base, b), alg_nofb; maxiters = 1, verbose = false
        )
        @test sol_mi_nofb.retcode === ReturnCode.MaxIters

        # 3. Fallback cache reuse on RHS update and reset on new A
        cache_fb = init(LinearProblem(copy(A_zero_piv), copy(b)), alg_ilu0)
        sol_fb1 = solve!(cache_fb)
        @test sol_fb1.retcode === ReturnCode.Success
        sc_fb = getfield(cache_fb.cacheval, :KrylovJL_GMRES_ILU0)
        @test sc_fb.fell_back_to_lu
        b2 = randn(rng, n)
        cache_fb.b = b2
        sol_fb2 = solve!(cache_fb)
        @test sol_fb2.retcode === ReturnCode.Success
        @test sc_fb.fell_back_to_lu
        @test norm(A_zero_piv * sol_fb2.u - b2) / norm(b2) < 1.0e-10
        # Updating A to a valid matrix clears fell_back_to_lu and returns to ILU(0)-GMRES
        cache_fb.A = copy(A_base)
        @test !sc_fb.fell_back_to_lu
        sol_recovered = solve!(cache_fb)
        @test sol_recovered.retcode === ReturnCode.Success
        @test !sc_fb.fell_back_to_lu
        @test norm(A_base * sol_recovered.u - b2) / norm(b2) < 1.0e-10

        # 4. Chained fallback: ILU(0) -> SupernodalLU -> sparse QR on singular Float64 & Float32
        for T in (Float64, Float32)
            A_sing = _ilu0_test_lap3d_7pt(6; shift = 0.2, T)
            A_sing[1, :] .= zero(T)
            A_sing[:, 1] .= zero(T)
            A_sing = dropzeros(A_sing)
            b_sing = ones(T, size(A_sing, 1))
            b_sing[1] = zero(T)
            sol_sing = solve(LinearProblem(A_sing, b_sing), alg_ilu0; verbose = false)
            @test sol_sing.retcode === ReturnCode.Success
            @test all(isfinite, sol_sing.u)
        end

        # 5. Aliasing u0 === b during fallback preserves b for SupernodalLU
        buf_fb = copy(b)
        cache_alias_fb = init(
            LinearProblem(copy(A_zero_piv), buf_fb; u0 = buf_fb), alg_ilu0;
            alias = LinearAliasSpecifier(alias_b = true)
        )
        sol_alias_fb = solve!(cache_alias_fb)
        @test sol_alias_fb.retcode === ReturnCode.Success
        @test norm(A_zero_piv * sol_alias_fb.u - b) / norm(b) < 1.0e-10
    end

    @testset "Adjoint solve and NonstructuralZeros integration" begin
        rng = MersenneTwister(321)
        A = _ilu0_test_lap3d_7pt(11; shift = 0.2)
        A[2, 1] *= 2.0 # asymmetric
        b = randn(rng, size(A, 1))
        cache = init(LinearProblem(A, b))
        @test cache.alg.alg === DAC.KrylovJL_GMRES_ILU0
        sol_adj = solve!(cache; adjoint = true)
        @test sol_adj.retcode === ReturnCode.Success
        @test norm(adjoint(A) * sol_adj.u - b) / norm(b) < 1.0e-10

        # NonstructuralZeros.Present with explicit KrylovJL_GMRES_ILU0
        A_nz = copy(A)
        A_nz[1, 2] = 0.0
        sol_nz = solve(
            LinearProblem(A_nz, b),
            LinearSolve.DefaultLinearSolver(DAC.KrylovJL_GMRES_ILU0);
            assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Present)
        )
        @test sol_nz.retcode === ReturnCode.Success
        @test norm(A_nz * sol_nz.u - b) / norm(b) < 1.0e-10
    end
end

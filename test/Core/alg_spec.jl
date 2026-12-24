using LinearAlgebra
using LinearSolve
using SciMLBase
using SparseArrays
using Test

function _collect_linear_specs()
    specs = SciMLBase.LinearAlgSpec[]
    for T in (
            LinearSolve.DefaultLinearSolver,
            LUFactorization, GenericLUFactorization, OpenBLASLUFactorization,
            MKLLUFactorization, AppleAccelerateLUFactorization, RFLUFactorization,
            FastLUFactorization, SimpleLUFactorization, ButterflyFactorization,
            LHLFactorization, BLISLUFactorization, QRFactorization,
            CholeskyFactorization, LDLtFactorization, BunchKaufmanFactorization,
            SVDFactorization, NormalCholeskyFactorization,
            UMFPACKFactorization, KLUFactorization, PureKLUFactorization,
            PureUMFPACKFactorization, SupernodalLUFactorization, PardisoJL,
            SparspakFactorization, ParUFactorization, CHOLMODFactorization,
            SparseColumnPivotedQRFactorization, KrylovJL, SimpleGMRES,
            CudaOffloadLUFactorization, CudaOffloadQRFactorization,
            CUDAOffload32MixedLUFactorization, MetalLUFactorization,
            CUSOLVERRFFactorization, PETScAlgorithm, HYPREAlgorithm,
            MUMPSFactorization, SuperLUDISTFactorization,
        )
        res = SciMLBase.alg_spec(T)
        if res isa Tuple
            for s in res
                push!(specs, s)
            end
        else
            push!(specs, res)
        end
    end
    return specs
end

if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :LinearAlgSpec)
    @testset "LinearSolve SciMLBase.alg_spec metadata" begin
        specs = _collect_linear_specs()
        @test length(specs) == length(unique(s.id for s in specs))
        @test all(s -> s.domains == (:linear,), specs)

        # Dense LU discovery & solve
        A_dense = [4.0 1.0 0.5; 1.0 5.0 0.2; 0.5 0.2 6.0]
        b_dense = [1.0, 2.0, 3.0]
        x_ref = A_dense \ b_dense
        dense_lu_types = (
            LUFactorization, GenericLUFactorization, OpenBLASLUFactorization,
            SimpleLUFactorization, LHLFactorization, QRFactorization,
            CholeskyFactorization, SVDFactorization,
        )
        for T in dense_lu_types
            s = SciMLBase.alg_spec(T)
            @test s isa SciMLBase.LinearAlgSpec
            @test s.dense === true
            alg = s.constructor === nothing ? T() : s.constructor()
            sol = solve(LinearProblem(copy(A_dense), copy(b_dense)), alg)
            @test sol.u ≈ x_ref atol = 1.0e-10
        end

        # Sparse direct discovery & solve (matches SparseDirect.jmd / MatrixDepot.jmd)
        n = 16
        A_sp = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(4.0, n), 1 => fill(-1.0, n - 1))
        b_sp = collect(1.0:n)
        x_sp_ref = Matrix(A_sp) \ b_sp
        for T in (UMFPACKFactorization, KLUFactorization, PureKLUFactorization, CHOLMODFactorization)
            s = SciMLBase.alg_spec(T)
            @test s.sparse === true
            @test s.dense === false
            sol = solve(LinearProblem(copy(A_sp), copy(b_sp)), T())
            @test sol.u ≈ x_sp_ref atol = 1.0e-10
        end
        sn_specs = SciMLBase.alg_spec(SupernodalLUFactorization)
        @test sn_specs isa Tuple && length(sn_specs) == 2
        for s in sn_specs
            sol = solve(LinearProblem(copy(A_sp), copy(b_sp)), s.constructor())
            @test sol.u ≈ x_sp_ref atol = 1.0e-10
        end

        # Sparse rectangular QRFactorization (SPQR)
        @test SciMLBase.alg_spec(QRFactorization).sparse === true
        A_rect_sp = sparse([4.0 1.0; 1.0 5.0; 0.0 2.0])
        b_rect = [1.0, 2.0, 3.0]
        sol_rect = solve(LinearProblem(copy(A_rect_sp), copy(b_rect)), QRFactorization())
        @test sol_rect.u ≈ Matrix(A_rect_sp) \ b_rect atol = 1.0e-10

        # Krylov tuple & instance dispatch
        k_specs = SciMLBase.alg_spec(KrylovJL)
        @test k_specs isa Tuple && length(k_specs) == 8
        @test SciMLBase.alg_spec(KrylovJL_GMRES()).id === :krylov_gmres
        @test SciMLBase.alg_spec(KrylovJL_CG()).spd_only === true
        @test SciMLBase.alg_spec(KrylovJL_BICGSTAB()).id === :krylov_bicgstab
        @test SciMLBase.alg_spec(KrylovJL_MINRES()).id === :krylov_minres
        @test SciMLBase.alg_spec(KrylovJL_LSMR()).rectangular === true
        @test SciMLBase.alg_spec(KrylovJL_FGMRES()).id === :krylov_fgmres
        @test SciMLBase.alg_spec(KrylovJL_CRAIGMR()).id === :krylov_craigmr
        @test SciMLBase.alg_spec(KrylovJL_CRAIGMR()).rectangular === true
        @test SciMLBase.alg_spec(KrylovJL_MINARES()).id === :krylov_minares
        @test SciMLBase.alg_spec(KrylovJL(; KrylovAlg = LinearSolve.Krylov.lsqr!)) === nothing
        for s in k_specs
            @test s.iterative && s.dense && s.sparse
            sol = solve(LinearProblem(copy(A_sp), copy(b_sp)), s.constructor())
            @test sol.u ≈ x_sp_ref atol = 1.0e-6
        end

        # GPU & distributed capability flags
        @test SciMLBase.alg_spec(CudaOffloadLUFactorization).gpu === true
        @test SciMLBase.alg_spec(CudaOffloadLUFactorization).dense === true
        @test SciMLBase.alg_spec(CUDAOffload32MixedLUFactorization).tags == (:gpu, :offload, :cuda, :mixed_precision)
        @test SciMLBase.alg_spec(PETScAlgorithm).distributed === true
        @test SciMLBase.alg_spec(MUMPSFactorization).distributed === true
        @test SciMLBase.alg_spec(QRFactorization).rectangular === true
        @test SciMLBase.alg_spec(LUFactorization).rectangular === false
        for T in (LDLtFactorization, BunchKaufmanFactorization)
            s = SciMLBase.alg_spec(T)
            @test :symmetric in s.families
            @test :symmetric_only in s.tags
        end
    end
else
    @testset "LinearSolve fallback without SciMLBase.alg_spec" begin
        A = [4.0 1.0; 1.0 3.0]
        b = [1.0, 2.0]
        sol = solve(LinearProblem(copy(A), copy(b)), LUFactorization())
        @test sol.u ≈ A \ b atol = 1.0e-10
    end
end

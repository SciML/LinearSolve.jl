# Co-located SciMLBase.alg_spec metadata for LinearSolve algorithms.

_ext_loaded(name::Symbol) = () -> Base.get_extension(LinearSolve, name) !== nothing

SciMLBase.alg_spec(::Type{<:DefaultLinearSolver}) = SciMLBase.LinearAlgSpec(
    id = :default_linear_solver,
    name = "Default",
    provider = :linearsolve,
    families = (:polyalgorithm,),
    coverage = :core,
    roles = (:reference,),
    dense = true,
    sparse = true,
    iterative = true,
    rectangular = true,
    gpu = true,
)

# --- Dense direct factorizations ---

SciMLBase.alg_spec(::Type{<:LUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :lu,
    name = "LUFactorization",
    provider = :linearsolve,
    families = (:lu,),
    coverage = :core,
    roles = (:reference,),
    dense = true,
)

SciMLBase.alg_spec(::Type{<:GenericLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :generic_lu,
    name = "GenericLUFactorization",
    provider = :linearsolve,
    families = (:lu,),
    coverage = :comprehensive,
    dense = true,
)

SciMLBase.alg_spec(::Type{<:OpenBLASLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :openblas_lu,
    name = "OpenBLASLUFactorization",
    provider = :linearsolve,
    families = (:lu,),
    coverage = :recommended,
    dense = true,
)

SciMLBase.alg_spec(::Type{<:MKLLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :mkl_lu,
    name = "MKLLUFactorization",
    provider = :linearsolve,
    families = (:lu,),
    coverage = :recommended,
    tags = (:mkl,),
    dense = true,
    applicable = () -> usemkl,
)

SciMLBase.alg_spec(::Type{<:AppleAccelerateLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :apple_accelerate_lu,
    name = "AppleAccelerateLUFactorization",
    provider = :linearsolve,
    families = (:lu,),
    coverage = :recommended,
    tags = (:apple_accelerate,),
    dense = true,
    applicable = () -> appleaccelerate_isavailable(),
)

SciMLBase.alg_spec(::Type{<:RFLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :rf_lu,
    name = "RFLUFactorization",
    provider = :linearsolve,
    families = (:lu,),
    coverage = :recommended,
    tags = (:recursive_factorization,),
    dense = true,
    applicable = () -> userecursivefactorization(nothing),
)

SciMLBase.alg_spec(::Type{<:FastLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :fast_lu,
    name = "FastLUFactorization",
    provider = :linearsolve,
    families = (:lu,),
    coverage = :comprehensive,
    dense = true,
    applicable = _ext_loaded(:LinearSolveFastLapackInterfaceExt),
)

SciMLBase.alg_spec(::Type{<:SimpleLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :simple_lu,
    name = "SimpleLUFactorization",
    provider = :linearsolve,
    families = (:lu,),
    coverage = :comprehensive,
    dense = true,
)

SciMLBase.alg_spec(::Type{<:ButterflyFactorization}) = SciMLBase.LinearAlgSpec(
    id = :butterfly_lu,
    name = "ButterflyFactorization",
    provider = :linearsolve,
    families = (:lu,),
    coverage = :comprehensive,
    dense = true,
    constructor = () -> ButterflyFactorization(Val(true)),
    applicable = () -> userecursivefactorization(nothing),
)

SciMLBase.alg_spec(::Type{<:LHLFactorization}) = SciMLBase.LinearAlgSpec(
    id = :lhl_lu,
    name = "LHLFactorization",
    provider = :linearsolve,
    families = (:lu,),
    coverage = :recommended,
    dense = true,
)

SciMLBase.alg_spec(::Type{<:BLISLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :blis_lu,
    name = "BLISLUFactorization",
    provider = :linearsolve,
    families = (:lu,),
    coverage = :comprehensive,
    tags = (:blis,),
    dense = true,
    applicable = () -> useblis(nothing),
)

SciMLBase.alg_spec(::Type{<:QRFactorization}) = SciMLBase.LinearAlgSpec(
    id = :qr,
    name = "QRFactorization",
    provider = :linearsolve,
    families = (:qr,),
    coverage = :core,
    dense = true,
    sparse = true,
    rectangular = true,
)

SciMLBase.alg_spec(::Type{<:CholeskyFactorization}) = SciMLBase.LinearAlgSpec(
    id = :cholesky,
    name = "CholeskyFactorization",
    provider = :linearsolve,
    families = (:cholesky,),
    coverage = :recommended,
    dense = true,
    spd_only = true,
)

SciMLBase.alg_spec(::Type{<:LDLtFactorization}) = SciMLBase.LinearAlgSpec(
    id = :ldlt,
    name = "LDLtFactorization",
    provider = :linearsolve,
    families = (:symmetric,),
    coverage = :comprehensive,
    tags = (:symmetric_only,),
    dense = true,
)

SciMLBase.alg_spec(::Type{<:BunchKaufmanFactorization}) = SciMLBase.LinearAlgSpec(
    id = :bunch_kaufman,
    name = "BunchKaufmanFactorization",
    provider = :linearsolve,
    families = (:symmetric,),
    coverage = :comprehensive,
    tags = (:symmetric_only,),
    dense = true,
)

SciMLBase.alg_spec(::Type{<:SVDFactorization}) = SciMLBase.LinearAlgSpec(
    id = :svd,
    name = "SVDFactorization",
    provider = :linearsolve,
    families = (:svd,),
    coverage = :comprehensive,
    dense = true,
    rectangular = true,
)

SciMLBase.alg_spec(::Type{<:NormalCholeskyFactorization}) = SciMLBase.LinearAlgSpec(
    id = :normal_cholesky,
    name = "NormalCholeskyFactorization",
    provider = :linearsolve,
    families = (:cholesky, :least_squares),
    coverage = :comprehensive,
    dense = true,
    rectangular = true,
)

# --- Sparse direct factorizations ---

SciMLBase.alg_spec(::Type{<:UMFPACKFactorization}) = SciMLBase.LinearAlgSpec(
    id = :umfpack,
    name = "UMFPACKFactorization",
    provider = :linearsolve,
    families = (:sparse_lu,),
    coverage = :core,
    roles = (:reference,),
    sparse = true,
)

SciMLBase.alg_spec(::Type{<:KLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :klu,
    name = "KLUFactorization",
    provider = :linearsolve,
    families = (:sparse_lu,),
    coverage = :core,
    roles = (:reference,),
    sparse = true,
)

SciMLBase.alg_spec(::Type{<:PureKLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :pure_klu,
    name = "PureKLUFactorization",
    provider = :linearsolve,
    families = (:sparse_lu,),
    coverage = :recommended,
    tags = (:pure_julia,),
    sparse = true,
)

SciMLBase.alg_spec(::Type{<:PureUMFPACKFactorization}) = SciMLBase.LinearAlgSpec(
    id = :pure_umfpack,
    name = "PureUMFPACKFactorization",
    provider = :linearsolve,
    families = (:sparse_lu,),
    coverage = :recommended,
    tags = (:pure_julia,),
    sparse = true,
    applicable = _ext_loaded(:LinearSolvePureUMFPACKExt),
)

SciMLBase.alg_spec(::Type{<:SupernodalLUFactorization}) = (
    SciMLBase.LinearAlgSpec(
        id = :supernodal_lu,
        name = "SupernodalLUFactorization",
        provider = :linearsolve,
        families = (:sparse_lu,),
        coverage = :recommended,
        tags = (:pure_julia,),
        sparse = true,
        constructor = () -> SupernodalLUFactorization(),
    ),
    SciMLBase.LinearAlgSpec(
        id = :supernodal_lu_threaded,
        name = "SupernodalLUFactorization (threaded)",
        provider = :linearsolve,
        families = (:sparse_lu,),
        coverage = :comprehensive,
        tags = (:pure_julia, :threaded),
        sparse = true,
        constructor = () -> SupernodalLUFactorization(threaded = true),
    ),
)

SciMLBase.alg_spec(::Type{<:PardisoJL}) = SciMLBase.LinearAlgSpec(
    id = :mkl_pardiso,
    name = "MKLPardisoFactorize",
    provider = :pardiso,
    families = (:sparse_lu,),
    coverage = :recommended,
    tags = (:external, :pardiso),
    sparse = true,
    constructor = () -> MKLPardisoFactorize(),
    applicable = _ext_loaded(:LinearSolvePardisoExt),
)

SciMLBase.alg_spec(::Type{<:SparspakFactorization}) = SciMLBase.LinearAlgSpec(
    id = :sparspak,
    name = "SparspakFactorization",
    provider = :sparspak,
    families = (:sparse_lu,),
    coverage = :recommended,
    tags = (:external, :sparspak),
    sparse = true,
    applicable = _ext_loaded(:LinearSolveSparspakExt),
)

SciMLBase.alg_spec(::Type{<:ParUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :paru,
    name = "ParUFactorization",
    provider = :paru,
    families = (:sparse_lu,),
    coverage = :comprehensive,
    tags = (:external, :paru),
    sparse = true,
    applicable = _ext_loaded(:LinearSolveParUExt),
)

SciMLBase.alg_spec(::Type{<:CHOLMODFactorization}) = SciMLBase.LinearAlgSpec(
    id = :cholmod,
    name = "CHOLMODFactorization",
    provider = :linearsolve,
    families = (:sparse_cholesky,),
    coverage = :recommended,
    sparse = true,
    spd_only = true,
)

SciMLBase.alg_spec(::Type{<:SparseColumnPivotedQRFactorization}) = SciMLBase.LinearAlgSpec(
    id = :sparse_cpqr,
    name = "SparseColumnPivotedQRFactorization",
    provider = :linearsolve,
    families = (:sparse_qr,),
    coverage = :comprehensive,
    sparse = true,
    rectangular = true,
)

# --- Iterative / Krylov solvers ---

const _KRYLOVJL_SPECS = (
    SciMLBase.LinearAlgSpec(
        id = :krylov_gmres,
        name = "KrylovJL_GMRES",
        provider = :krylov,
        families = (:krylov,),
        coverage = :core,
        roles = (:reference,),
        dense = true,
        sparse = true,
        iterative = true,
        gpu = true,
        constructor = () -> KrylovJL_GMRES(),
    ),
    SciMLBase.LinearAlgSpec(
        id = :krylov_cg,
        name = "KrylovJL_CG",
        provider = :krylov,
        families = (:krylov,),
        coverage = :recommended,
        dense = true,
        sparse = true,
        iterative = true,
        spd_only = true,
        gpu = true,
        constructor = () -> KrylovJL_CG(),
    ),
    SciMLBase.LinearAlgSpec(
        id = :krylov_bicgstab,
        name = "KrylovJL_BICGSTAB",
        provider = :krylov,
        families = (:krylov,),
        coverage = :recommended,
        dense = true,
        sparse = true,
        iterative = true,
        gpu = true,
        constructor = () -> KrylovJL_BICGSTAB(),
    ),
    SciMLBase.LinearAlgSpec(
        id = :krylov_minres,
        name = "KrylovJL_MINRES",
        provider = :krylov,
        families = (:krylov,),
        coverage = :comprehensive,
        dense = true,
        sparse = true,
        iterative = true,
        gpu = true,
        constructor = () -> KrylovJL_MINRES(),
    ),
    SciMLBase.LinearAlgSpec(
        id = :krylov_lsmr,
        name = "KrylovJL_LSMR",
        provider = :krylov,
        families = (:krylov, :least_squares),
        coverage = :comprehensive,
        dense = true,
        sparse = true,
        iterative = true,
        rectangular = true,
        gpu = true,
        constructor = () -> KrylovJL_LSMR(),
    ),
    SciMLBase.LinearAlgSpec(
        id = :krylov_fgmres,
        name = "KrylovJL_FGMRES",
        provider = :krylov,
        families = (:krylov,),
        coverage = :comprehensive,
        dense = true,
        sparse = true,
        iterative = true,
        gpu = true,
        constructor = () -> KrylovJL_FGMRES(),
    ),
    SciMLBase.LinearAlgSpec(
        id = :krylov_craigmr,
        name = "KrylovJL_CRAIGMR",
        provider = :krylov,
        families = (:krylov, :least_norm),
        coverage = :comprehensive,
        dense = true,
        sparse = true,
        iterative = true,
        rectangular = true,
        gpu = true,
        constructor = () -> KrylovJL_CRAIGMR(),
    ),
    SciMLBase.LinearAlgSpec(
        id = :krylov_minares,
        name = "KrylovJL_MINARES",
        provider = :krylov,
        families = (:krylov,),
        coverage = :comprehensive,
        dense = true,
        sparse = true,
        iterative = true,
        gpu = true,
        constructor = () -> KrylovJL_MINARES(),
    ),
)

SciMLBase.alg_spec(::Type{<:KrylovJL}) = _KRYLOVJL_SPECS

function SciMLBase.alg_spec(alg::KrylovJL)
    m = alg.KrylovAlg
    m === Krylov.gmres! && return _KRYLOVJL_SPECS[1]
    m === Krylov.cg! && return _KRYLOVJL_SPECS[2]
    m === Krylov.bicgstab! && return _KRYLOVJL_SPECS[3]
    m === Krylov.minres! && return _KRYLOVJL_SPECS[4]
    m === Krylov.lsmr! && return _KRYLOVJL_SPECS[5]
    m === Krylov.fgmres! && return _KRYLOVJL_SPECS[6]
    m === Krylov.craigmr! && return _KRYLOVJL_SPECS[7]
    m === Krylov.minares! && return _KRYLOVJL_SPECS[8]
    return nothing
end

SciMLBase.alg_spec(::Type{<:SimpleGMRES}) = SciMLBase.LinearAlgSpec(
    id = :simple_gmres,
    name = "SimpleGMRES",
    provider = :linearsolve,
    families = (:krylov,),
    coverage = :comprehensive,
    dense = true,
    sparse = true,
    iterative = true,
)

# --- GPU offload & GPU sparse ---

SciMLBase.alg_spec(::Type{<:CudaOffloadLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :cuda_offload_lu,
    name = "CudaOffloadLUFactorization",
    provider = :cuda,
    families = (:lu, :gpu_offload),
    coverage = :recommended,
    tags = (:gpu, :offload, :cuda),
    dense = true,
    gpu = true,
    applicable = () -> usecuda(nothing),
)

SciMLBase.alg_spec(::Type{<:CudaOffloadQRFactorization}) = SciMLBase.LinearAlgSpec(
    id = :cuda_offload_qr,
    name = "CudaOffloadQRFactorization",
    provider = :cuda,
    families = (:qr, :gpu_offload),
    coverage = :comprehensive,
    tags = (:gpu, :offload, :cuda),
    dense = true,
    rectangular = true,
    gpu = true,
    applicable = () -> usecuda(nothing),
)

SciMLBase.alg_spec(::Type{<:CUDAOffload32MixedLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :cuda_offload_mixed32_lu,
    name = "CUDAOffload32MixedLUFactorization",
    provider = :cuda,
    families = (:lu, :gpu_offload),
    coverage = :comprehensive,
    tags = (:gpu, :offload, :cuda, :mixed_precision),
    dense = true,
    gpu = true,
    applicable = () -> usecuda(nothing),
)

SciMLBase.alg_spec(::Type{<:MetalLUFactorization}) = SciMLBase.LinearAlgSpec(
    id = :metal_lu,
    name = "MetalLUFactorization",
    provider = :metal,
    families = (:lu, :gpu_offload),
    coverage = :recommended,
    tags = (:gpu, :offload, :metal),
    dense = true,
    gpu = true,
    applicable = () -> usemetal(nothing),
)

SciMLBase.alg_spec(::Type{<:CUSOLVERRFFactorization}) = SciMLBase.LinearAlgSpec(
    id = :cusolverrf,
    name = "CUSOLVERRFFactorization",
    provider = :cuda,
    families = (:sparse_lu,),
    coverage = :comprehensive,
    tags = (:gpu, :cuda),
    sparse = true,
    gpu = true,
    applicable = _ext_loaded(:LinearSolveCUSOLVERRFExt),
)

# --- Distributed / MPI solvers ---

SciMLBase.alg_spec(::Type{<:PETScAlgorithm}) = SciMLBase.LinearAlgSpec(
    id = :petsc,
    name = "PETScAlgorithm",
    provider = :petsc,
    families = (:krylov, :distributed),
    coverage = :comprehensive,
    tags = (:external, :petsc, :mpi),
    sparse = true,
    iterative = true,
    distributed = true,
    applicable = _ext_loaded(:LinearSolvePETScExt),
)

SciMLBase.alg_spec(::Type{<:HYPREAlgorithm}) = SciMLBase.LinearAlgSpec(
    id = :hypre,
    name = "HYPREAlgorithm",
    provider = :hypre,
    families = (:krylov, :distributed),
    coverage = :comprehensive,
    tags = (:external, :hypre, :mpi),
    sparse = true,
    iterative = true,
    distributed = true,
    applicable = _ext_loaded(:LinearSolveHYPREExt),
)

SciMLBase.alg_spec(::Type{<:MUMPSFactorization}) = SciMLBase.LinearAlgSpec(
    id = :mumps,
    name = "MUMPSFactorization",
    provider = :mumps,
    families = (:sparse_lu, :distributed),
    coverage = :comprehensive,
    tags = (:external, :mumps, :mpi),
    sparse = true,
    distributed = true,
    applicable = _ext_loaded(:LinearSolveMUMPSExt),
)

SciMLBase.alg_spec(::Type{<:SuperLUDISTFactorization}) = SciMLBase.LinearAlgSpec(
    id = :superlu_dist,
    name = "SuperLUDISTFactorization",
    provider = :superlu_dist,
    families = (:sparse_lu, :distributed),
    coverage = :comprehensive,
    tags = (:external, :superlu_dist, :mpi),
    sparse = true,
    distributed = true,
    applicable = _ext_loaded(:LinearSolveSuperLUDISTExt),
)

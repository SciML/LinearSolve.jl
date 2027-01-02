# SparseArrays support for LinearSolve: the former `ext/LinearSolveSparseArraysExt.jl`,
# moved here verbatim apart from its module header and import list.
#
# SparseArrays is an unconditional `[deps]` entry (`src/SupernodalLU` loads it at
# package load time), so the extension always loaded -- but it loaded *after* the root
# module precompiled, invalidating the default-path methods the root
# `@compile_workload` had just cached. In `src/` the methods exist before the workload
# runs.
#
# Kept as one self-contained unit so it can be excised again if SparseArrays ever
# becomes genuinely optional. To turn it back into an extension: move this file to
# `ext/`, wrap it in `module LinearSolveSparseArraysExt ... end` with a
# `using LinearSolve: ...` import list, point its `include` back at
# `../src/KLU/klu.jl`, restore the `getcolptr`/`rowvals`/`nonzeros` stubs and drop the
# `include` in `src/LinearSolve.jl`, restore the `[extensions]` entry, and re-add
# SparseArrays to the trigger lists of the fourteen extensions that co-trigger on it
# (CUSOLVERRF, CliqueTrees, Enzyme, Ginkgo, HSL, MUMPS, PETSc, PETScMPI, ParU,
# PureUMFPACK, Pardiso, SuperLUDIST, STRUMPACK, Sparspak).

using SciMLOperators: AbstractSciMLOperator, has_concretization
using ArrayInterface: ArrayInterface
using LinearAlgebra: LinearAlgebra, I, Hermitian, Symmetric, cholesky, ldiv!, lu, lu!
using SparseArrays: SparseArrays, AbstractSparseArray, AbstractSparseMatrixCSC,
    SparseMatrixCSC,
    nonzeros, rowvals, getcolptr, sparse, sprand, dropzeros!, nnz, nzrange
using SciMLLogging: @SciMLMessage
using SpecializedDeepcopy: specialized_deepcopy

@static if Base.USE_GPL_LIBS
    using SparseArrays.UMFPACK: UMFPACK_OK,
        get_umfpack_control,
        JL_UMFPACK_PRL, JL_UMFPACK_DENSE_ROW, JL_UMFPACK_DENSE_COL,
        JL_UMFPACK_BLOCK_SIZE, JL_UMFPACK_ORDERING,
        JL_UMFPACK_FIXQ, JL_UMFPACK_AMD_DENSE, JL_UMFPACK_AGGRESSIVE,
        JL_UMFPACK_SINGLETONS, JL_UMFPACK_ALLOC_INIT,
        JL_UMFPACK_SYM_PIVOT_TOLERANCE, JL_UMFPACK_SCALE,
        JL_UMFPACK_FRONT_ALLOC_INIT, JL_UMFPACK_DROPTOL, JL_UMFPACK_IRSTEP

    # UMFPACK_WARNING_singular_matrix in the public umfpack.h status codes.
    const UMFPACK_SINGULAR_STATUS = 1
end
using Base: /, \, convert
using SciMLBase: SciMLBase, LinearProblem, ReturnCode
import StaticArraysCore: SVector

# Can't `using KLU` because cannot have a dependency in there without
# requiring the user does `using KLU`
# But there's no reason to require it because SparseArrays will already
# load SuiteSparse and thus all of the underlying KLU code
include("KLU/klu.jl")
# PureKLU (pure-Julia, no SuiteSparse) is a hard dependency and the default
# sparse LU; the SuiteSparse `KLUFactorization` above is unchanged.
import PureKLU
# SupernodalLU (pure-Julia supernodal left-right-looking LU, Schenk-Gärtner
# method) is vendored in src/SupernodalLU: the BLAS-3 sparse LU for
# structured systems.
const SNLU = LinearSolve.SupernodalLU
# SparseColumnPivotedQR (pure-Julia, rank-revealing column-pivoted sparse QR) is a
# hard dependency: the default sparse QR and the singular-LU fallback.
import SparseColumnPivotedQR
const SCPQR = SparseColumnPivotedQR
# Loading AMD activates SparseColumnPivotedQR's AMD extension, so its `:default`
# ordering resolves to AMD (1.5-2x faster factorization than natural ordering).
import AMD

LinearSolve.issparsematrixcsc(A::AbstractSparseMatrixCSC) = true
LinearSolve.issparsematrix(A::AbstractSparseArray) = true
LinearSolve.make_SparseMatrixCSC(A::SparseMatrixCSC) = A
function LinearSolve.make_SparseMatrixCSC(A::AbstractSparseArray)
    return SparseMatrixCSC(size(A)..., getcolptr(A), rowvals(A), nonzeros(A))
end
function LinearSolve.makeempty_SparseMatrixCSC(A::AbstractSparseArray)
    return SparseMatrixCSC(0, 0, [1], Int[], eltype(A)[])
end

function LinearSolve.init_cacheval(
        alg::RFLUFactorization,
        A::Union{AbstractSparseArray, AbstractSciMLOperator}, b, u, Pl, Pr,
        maxiters::Int,
        abstol, reltol, verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing, nothing
end

function LinearSolve.handle_sparsematrixcsc_lu(A::AbstractSparseMatrixCSC)
    return @static if Base.USE_GPL_LIBS
        lu(
            SparseMatrixCSC(size(A)..., getcolptr(A), rowvals(A), nonzeros(A)),
            check = false
        )
    else
        error("Sparse LU factorization requires GPL libraries (UMFPACK). Use `using Sparspak` for a non-GPL alternative or rebuild Julia with USE_GPL_LIBS=1")
    end
end

@static if Base.USE_GPL_LIBS
    function LinearSolve.defaultalg(
            A::Symmetric{<:BLASELTYPES, <:SparseMatrixCSC}, b, ::OperatorAssumptions{Bool}
        )
        LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.CHOLMODFactorization)
    end

    function LinearSolve.defaultalg(
            A::Hermitian{<:BLASELTYPES, <:SparseMatrixCSC}, b, ::OperatorAssumptions{Bool}
        )
        LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.CHOLMODFactorization)
    end
else
    function LinearSolve.defaultalg(
            A::Symmetric{<:BLASELTYPES, <:SparseMatrixCSC}, b, ::OperatorAssumptions{Bool}
        )
        LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.CholeskyFactorization)
    end

    function LinearSolve.defaultalg(
            A::Hermitian{<:BLASELTYPES, <:SparseMatrixCSC}, b, ::OperatorAssumptions{Bool}
        )
        LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.CholeskyFactorization)
    end
end # @static if Base.USE_GPL_LIBS

function LinearSolve.defaultalg(
        A::AbstractSparseMatrixCSC{Tv, Ti}, b,
        assump::OperatorAssumptions{Bool}
    ) where {Tv, Ti}
    # PureKLU is a pure-Julia, hard dependency that factors any `Number` element
    # type, so it is the default sparse LU for generic (non-BLAS) eltypes such as
    # BigFloat — no `using Sparspak` required. Unlike Sparspak's symbolic reuse,
    # PureKLU re-analyzes when the sparsity pattern changes across solves (e.g. the
    # per-solve dropzeros of the nonstructural_zeros path), which previously
    # produced invalid factorizations and stalled BVP Newton iterations. A
    # (near-)singular matrix falls back to the generic column-pivoted sparse QR via
    # the default polyalgorithm's sparse-LU fallback chain.
    return if assump.issq
        if A isa SparseMatrixCSC{<:BLASELTYPES} && LinearSolve._use_sparse_ilu0_gmres(A, b)
            LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES_ILU0)
        else
            LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.KLUFactorization)
        end
    else
        error("Generic number sparse factorization for non-square is not currently handled")
    end
end

function LinearSolve.init_cacheval(
        alg::GenericFactorization,
        A::Union{
            Hermitian{T, <:SparseMatrixCSC},
            Symmetric{T, <:SparseMatrixCSC},
        }, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    ) where {T}
    newA = copy(convert(AbstractMatrix, A))
    return LinearSolve.do_factorization(alg, newA, b, u)
end

# The method above is specific on `A` (a sparse `Symmetric`/`Hermitian`) but generic
# on the algorithm, while LinearSolve declares
# `init_cacheval(::GenericFactorization{typeof(f)}, ::AbstractMatrix, ...)` for each
# wrapped factorization function -- specific on the algorithm, generic on `A`. Neither
# is more specific than the other, so every combination is ambiguous. Define the
# intersections here; a sparse `Symmetric`/`Hermitian` operand takes the sparse path
# above regardless of which factorization function is wrapped.
for f in (
        :(LinearAlgebra.lu), :(LinearAlgebra.lu!),
        :(LinearAlgebra.qr), :(LinearAlgebra.qr!),
        :(LinearAlgebra.svd), :(LinearAlgebra.svd!),
        :(LinearAlgebra.cholesky), :(LinearAlgebra.cholesky!),
    )
    @eval function LinearSolve.init_cacheval(
            alg::GenericFactorization{typeof($f)},
            A::Union{
                Hermitian{T, <:SparseMatrixCSC},
                Symmetric{T, <:SparseMatrixCSC},
            }, b, u, Pl, Pr,
            maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
            assumptions::OperatorAssumptions
        ) where {T}
        newA = copy(convert(AbstractMatrix, A))
        return LinearSolve.do_factorization(alg, newA, b, u)
    end
end

# The Bunch-Kaufman pair needs a single method rather than one per function: the
# LinearSolve side declares both in one signature (`Union{GenericFactorization{
# typeof(bunchkaufman)}, GenericFactorization{typeof(bunchkaufman!)}}`), and splitting
# the intersection across two methods leaves the original pair ambiguous even though
# the two together cover it.
function LinearSolve.init_cacheval(
        alg::Union{
            GenericFactorization{typeof(LinearAlgebra.bunchkaufman)},
            GenericFactorization{typeof(LinearAlgebra.bunchkaufman!)},
        },
        A::Union{
            Hermitian{T, <:SparseMatrixCSC},
            Symmetric{T, <:SparseMatrixCSC},
        }, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    ) where {T}
    newA = copy(convert(AbstractMatrix, A))
    return LinearSolve.do_factorization(alg, newA, b, u)
end

@static if Base.USE_GPL_LIBS
    const PREALLOCATED_UMFPACK = SparseArrays.UMFPACK.UmfpackLU(
        SparseMatrixCSC(
            0, 0, [1],
            Int[], Float64[]
        )
    )

    function LinearSolve.is_shared_placeholder(F::SparseArrays.UMFPACK.UmfpackLU)
        return F === PREALLOCATED_UMFPACK
    end
end # @static if Base.USE_GPL_LIBS

# UMFPACK's `UmfpackLU` only exists for `Float64`/`ComplexF64` (SuiteSparse's
# `UMFVTypes`). The other BLAS eltypes are not a subset of it, so cachevals for
# UMFPACK-backed algorithms must be bounded by this, not by `BLASELTYPES`.
const UMFPACKELTYPES = Union{Float64, ComplexF64}

function LinearSolve.init_cacheval(
        alg::LUFactorization, A::AbstractSparseArray{<:Number, <:Integer}, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

function LinearSolve.init_cacheval(
        alg::GenericLUFactorization, A::AbstractSparseArray{<:Number, <:Integer}, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

function LinearSolve.init_cacheval(
        alg::UMFPACKFactorization, A::AbstractArray, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

@static if Base.USE_GPL_LIBS
    @static if VERSION >= v"1.14.0-DEV.0"
        function LinearSolve.init_cacheval(
                alg::LUFactorization,
                A::Union{Symmetric{T, SparseMatrixCSC{T, Ti}}, Hermitian{T, SparseMatrixCSC{T, Ti}}},
                b, u, Pl, Pr, maxiters::Int, abstol, reltol,
                verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
            ) where {T <: BLASELTYPES, Ti <: Union{Int32, Int64}}
            # Julia's sparse wrapper LU promotes single precision to UMFPACK's types.
            Tv = T <: Real ? Float64 : ComplexF64
            Tv === Float64 && Ti === Int64 && return PREALLOCATED_UMFPACK
            return SparseArrays.UMFPACK.UmfpackLU(
                SparseMatrixCSC{Tv, Ti}(0, 0, Ti[1], Ti[], Tv[])
            )
        end
    end
    function LinearSolve.init_cacheval(
            alg::LUFactorization, A::AbstractSparseArray{Float64, Int64}, b, u,
            Pl, Pr,
            maxiters::Int, abstol, reltol,
            verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
        )
        if LinearSolve.is_cusparse(A)
            return LinearSolve.cudss_lu_instance(A)
        end
        return PREALLOCATED_UMFPACK
    end
    function LinearSolve.init_cacheval(
            alg::LUFactorization, A::AbstractSparseArray{T, Int64}, b, u,
            Pl, Pr,
            maxiters::Int, abstol, reltol,
            verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
        ) where {T <: UMFPACKELTYPES}
        if LinearSolve.is_cusparse(A)
            LinearSolve.cudss_lu_instance(A)
        else
            SparseArrays.UMFPACK.UmfpackLU(
                SparseMatrixCSC{T, Int64}(
                    zero(Int64), zero(Int64), [Int64(1)], Int64[], T[]
                )
            )
        end
    end
    function LinearSolve.init_cacheval(
            alg::LUFactorization, A::AbstractSparseArray{T, Int32}, b, u,
            Pl, Pr,
            maxiters::Int, abstol, reltol,
            verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
        ) where {T <: UMFPACKELTYPES}
        if LinearSolve.is_cusparse(A)
            LinearSolve.cudss_lu_instance(A)
        else
            SparseArrays.UMFPACK.UmfpackLU(
                SparseMatrixCSC{T, Int32}(
                    zero(Int32), zero(Int32), [Int32(1)], Int32[], T[]
                )
            )
        end
    end
end # @static if Base.USE_GPL_LIBS

# Single-precision sparse: no UMFPACK cacheval exists, but a cuDSS-backed
# CuSparse matrix still needs its `lu_instance`.
function LinearSolve.init_cacheval(
        alg::LUFactorization, A::AbstractSparseArray{T, <:Union{Int32, Int64}}, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {T <: BLASELTYPES}
    if LinearSolve.is_cusparse(A)
        return LinearSolve.cudss_lu_instance(A)
    else
        return nothing
    end
end

function LinearSolve.init_cacheval(
        alg::LUFactorization, A::LinearSolve.GPUArraysCore.AnyGPUArray, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return ArrayInterface.lu_instance(A)
end

function LinearSolve.init_cacheval(
        alg::UMFPACKFactorization, A::LinearSolve.GPUArraysCore.AnyGPUArray, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

@static if Base.USE_GPL_LIBS
    function LinearSolve.init_cacheval(
            alg::UMFPACKFactorization, A::AbstractSparseArray{Float64, Int}, b, u, Pl, Pr,
            maxiters::Int, abstol,
            reltol,
            verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
        )
        PREALLOCATED_UMFPACK
    end

    function LinearSolve.init_cacheval(
            alg::UMFPACKFactorization, A::AbstractSparseArray{T, Int64}, b, u,
            Pl, Pr,
            maxiters::Int, abstol, reltol,
            verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
        ) where {T <: UMFPACKELTYPES}
        SparseArrays.UMFPACK.UmfpackLU(
            SparseMatrixCSC{T, Int64}(
                zero(Int64), zero(Int64), [Int64(1)], Int64[], T[]
            )
        )
    end

    function LinearSolve.init_cacheval(
            alg::UMFPACKFactorization, A::AbstractSparseArray{T, Int32}, b, u,
            Pl, Pr,
            maxiters::Int, abstol, reltol,
            verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
        ) where {T <: UMFPACKELTYPES}
        SparseArrays.UMFPACK.UmfpackLU(
            SparseMatrixCSC{T, Int32}(
                zero(Int32), zero(Int32), [Int32(1)], Int32[], T[]
            )
        )
    end

    # `UMFPACK_CONTROL_KEYS` mapped to their index in UMFPACK's control vector.
    # Keyed by name rather than exposing the raw vector so a caller never has to
    # know the layout, and so an unknown setting is an error at construction
    # instead of a silently ignored index.
    const _UMFPACK_CONTROL_INDEX = (
        prl = JL_UMFPACK_PRL,
        dense_row = JL_UMFPACK_DENSE_ROW,
        dense_col = JL_UMFPACK_DENSE_COL,
        block_size = JL_UMFPACK_BLOCK_SIZE,
        ordering = JL_UMFPACK_ORDERING,
        fixq = JL_UMFPACK_FIXQ,
        amd_dense = JL_UMFPACK_AMD_DENSE,
        aggressive = JL_UMFPACK_AGGRESSIVE,
        singletons = JL_UMFPACK_SINGLETONS,
        alloc_init = JL_UMFPACK_ALLOC_INIT,
        sym_pivot_tolerance = JL_UMFPACK_SYM_PIVOT_TOLERANCE,
        scale = JL_UMFPACK_SCALE,
        front_alloc_init = JL_UMFPACK_FRONT_ALLOC_INIT,
        droptol = JL_UMFPACK_DROPTOL,
        irstep = JL_UMFPACK_IRSTEP,
    )

    # UMFPACK's control vector for `alg`, or `nothing` when it asks for no
    # overrides and SparseArrays' own defaults should stand.
    #
    # The vector is built fresh from `get_umfpack_control` rather than by editing
    # a factorization's own `control` in place: the `Float64`/`Int` cacheval is
    # the shared `PREALLOCATED_UMFPACK` const, and mutating it would leak the
    # settings into every other cache. Starting from `get_umfpack_control` also
    # keeps the entries the caller did not name, which a hand-built vector would
    # drop (notably SparseArrays disabling iterative refinement).
    function _umfpack_control(
            alg::UMFPACKFactorization, ::Type{Tv}, ::Type{Ti}
        ) where {Tv, Ti}
        isempty(alg.control) && return nothing
        control = get_umfpack_control(Tv, Ti)
        for (setting, value) in pairs(alg.control)
            control[_UMFPACK_CONTROL_INDEX[setting]] = value
        end
        return control
    end

    # `lu!` takes no `control`, so these settings can only ride in on a fresh
    # `lu`. That is the path every first solve takes (the preallocated cacheval
    # holds no stored entries, so the length check below always sends it here),
    # and the reuse branch then inherits the control from the factorization this
    # produced.
    function _umfpack_lu(
            alg::UMFPACKFactorization, S::SparseMatrixCSC{Tv, Ti}
        ) where {Tv, Ti}
        control = _umfpack_control(alg, Tv, Ti)
        return control === nothing ? lu(S; check = false) :
            lu(S; check = false, control = control)
    end

    function SciMLBase.solve!(
            cache::LinearSolve.LinearCache, alg::UMFPACKFactorization; kwargs...
        )
        A = cache.A
        A = LinearSolve.reduce_operand!(cache.sparse_reduction, A, cache.isfresh)
        A = convert(AbstractMatrix, A)
        if cache.isfresh
            cacheval = LinearSolve.@get_cacheval(cache, :UMFPACKFactorization)
            if alg.reuse_symbolic
                # Caches the symbolic factorization: https://github.com/JuliaLang/julia/pull/33738
                if length(cacheval.nzval) != length(nonzeros(A)) ||
                        _reduction_changed(cache.sparse_reduction) ||
                        alg.check_pattern && pattern_changed(cacheval, A)
                    fact = _umfpack_lu(
                        alg,
                        SparseMatrixCSC(
                            size(A)..., getcolptr(A), rowvals(A),
                            nonzeros(A)
                        )
                    )
                else
                    fact = lu!(
                        cacheval,
                        SparseMatrixCSC(
                            size(A)..., getcolptr(A), rowvals(A),
                            nonzeros(A)
                        ), check = false
                    )
                end
            else
                fact = _umfpack_lu(
                    alg,
                    SparseMatrixCSC(size(A)..., getcolptr(A), rowvals(A), nonzeros(A))
                )
            end
            cache.cacheval = fact
            cache.isfresh = false
        end

        F = LinearSolve.@get_cacheval(cache, :UMFPACKFactorization)
        if F.status == UMFPACK_OK
            y = ldiv!(cache.u, F, cache.b)
            SciMLBase.build_linear_solution(
                alg, y, nothing, nothing; retcode = ReturnCode.Success
            )
        elseif F.status == UMFPACK_SINGULAR_STATUS
            @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
            SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode = ReturnCode.Singular
            )
        else
            @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
            SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode = ReturnCode.Failure
            )
        end
    end

else
    function SciMLBase.solve!(
            cache::LinearSolve.LinearCache, alg::UMFPACKFactorization; kwargs...
        )
        error("UMFPACKFactorization requires GPL libraries (UMFPACK). Rebuild Julia with USE_GPL_LIBS=1 or use an alternative algorithm like SparspakFactorization")
    end
end # @static if Base.USE_GPL_LIBS

function LinearSolve.init_cacheval(
        alg::KLUFactorization, A::AbstractArray, b, u, Pl,
        Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

function LinearSolve.init_cacheval(
        alg::KLUFactorization, A::LinearSolve.GPUArraysCore.AnyGPUArray, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

const PREALLOCATED_KLU = KLU.KLUFactorization(
    SparseMatrixCSC(
        0, 0, [1], Int[],
        Float64[]
    )
)

function LinearSolve.init_cacheval(
        alg::KLUFactorization, A::AbstractSparseArray{Float64, Int64}, b, u, Pl, Pr,
        maxiters::Int, abstol,
        reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return PREALLOCATED_KLU
end

# KLU supports Float64 and ComplexF64 (KLUTypes)
function LinearSolve.init_cacheval(
        alg::KLUFactorization, A::AbstractSparseArray{T, Int64}, b, u, Pl, Pr,
        maxiters::Int, abstol,
        reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {T <: KLU.KLUTypes}
    return KLU.KLUFactorization(
        SparseMatrixCSC{T, Int64}(
            0, 0, [Int64(1)], Int64[], T[]
        )
    )
end

function LinearSolve.init_cacheval(
        alg::KLUFactorization, A::AbstractSparseArray{Float64, Int32}, b, u, Pl, Pr,
        maxiters::Int, abstol,
        reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return KLU.KLUFactorization(
        SparseMatrixCSC{Float64, Int32}(
            0, 0, [Int32(1)], Int32[], Float64[]
        )
    )
end

function LinearSolve.init_cacheval(
        alg::KLUFactorization, A::AbstractSparseArray{T, Int32}, b, u, Pl, Pr,
        maxiters::Int, abstol,
        reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {T <: KLU.KLUTypes}
    return KLU.KLUFactorization(
        SparseMatrixCSC{T, Int32}(
            0, 0, [Int32(1)], Int32[], T[]
        )
    )
end

# AbstractSciMLOperator handling for sparse factorizations
function LinearSolve.init_cacheval(
        alg::KLUFactorization, A::AbstractSciMLOperator, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    if has_concretization(A)
        return LinearSolve.init_cacheval(
            alg, convert(AbstractMatrix, A), b, u, Pl, Pr,
            maxiters, abstol, reltol, verbose, assumptions
        )
    else
        nothing
    end
end

function LinearSolve.init_cacheval(
        alg::UMFPACKFactorization, A::AbstractSciMLOperator, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    if has_concretization(A)
        return LinearSolve.init_cacheval(
            alg, convert(AbstractMatrix, A), b, u, Pl, Pr,
            maxiters, abstol, reltol, verbose, assumptions
        )
    else
        nothing
    end
end

function LinearSolve.init_cacheval(
        alg::CHOLMODFactorization, A::AbstractSciMLOperator, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    if has_concretization(A)
        return LinearSolve.init_cacheval(
            alg, convert(AbstractMatrix, A), b, u, Pl, Pr,
            maxiters, abstol, reltol, verbose, assumptions
        )
    else
        nothing
    end
end


function LinearSolve.init_cacheval(
        alg::NormalCholeskyFactorization, A::AbstractSciMLOperator, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    if has_concretization(A)
        return LinearSolve.init_cacheval(
            alg, convert(AbstractMatrix, A), b, u, Pl, Pr,
            maxiters, abstol, reltol, verbose, assumptions
        )
    else
        nothing
    end
end

function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::KLUFactorization; kwargs...)
    A = cache.A
    # Drop persistent nonstructural zeros when the assumption requests it; a no-op
    # (returns `A`) for the default solver and when no reduction is active.
    A = LinearSolve.reduce_operand!(cache.sparse_reduction, A, cache.isfresh)
    A = convert(AbstractMatrix, A)
    if cache.isfresh
        cacheval = LinearSolve.@get_cacheval(cache, :KLUFactorization)
        if alg.reuse_symbolic
            if length(cacheval.nzval) != length(nonzeros(A)) ||
                    _reduction_changed(cache.sparse_reduction) ||
                    alg.check_pattern && pattern_changed(cacheval, A)
                fact = KLU.klu(
                    LinearSolve.make_SparseMatrixCSC(A),
                    check = false
                )
            else
                fact = KLU.klu!(cacheval, nonzeros(A), check = false)
                # Refactorization fixes the old pivots, which can become unstable as A changes.
                # Pivot growth can miss a column of stored zeros, so also check the pivot magnitudes.
                if fact.common.status == KLU.KLU_SINGULAR ||
                        (
                        fact.common.status == KLU.KLU_OK &&
                            (KLU.rgrowth(fact) < sqrt(eps(Float64)) || iszero(KLU.rcond(fact)))
                    )
                    KLU.klu_factor!(fact; check = false)
                end
            end
        else
            # New fact each time since the sparsity pattern can change
            # and thus it needs to reallocate. `check = false` matches the
            # `reuse_symbolic = true` branch and keeps singular matrices from
            # throwing `LinearAlgebra.SingularException`; the status check
            # below maps that to `ReturnCode.Singular` instead. Fixes
            # https://github.com/SciML/LinearSolve.jl/issues/991.
            fact = KLU.klu(
                LinearSolve.make_SparseMatrixCSC(A),
                check = false
            )
        end
        cache.cacheval = fact
        cache.isfresh = false
    end
    F = LinearSolve.@get_cacheval(cache, :KLUFactorization)
    return if F.common.status == KLU.KLU_OK
        y = ldiv!(cache.u, F, cache.b)
        if all(isfinite, y)
            SciMLBase.build_linear_solution(
                alg, y, nothing, nothing; retcode = ReturnCode.Success
            )
        else
            # KLU can leave the factor status OK for a zero pivot in a larger block.
            # A zero rcond alone can also come from underflow in a full-rank factor.
            singular = all(isfinite, nonzeros(A)) && iszero(KLU.rcond(F)) &&
                F.common.status == KLU.KLU_SINGULAR
            retcode = singular ? ReturnCode.Singular : ReturnCode.Failure
            @SciMLMessage("Solver produced non-finite values", cache.verbose, :solver_failure)
            SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode
            )
        end
    else
        @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
        retcode = F.common.status == KLU.KLU_SINGULAR ? ReturnCode.Singular :
            ReturnCode.Failure
        SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing; retcode
        )
    end
end

# --- PureKLU: pure-Julia KLU, the default sparse LU (no SuiteSparse dependency) ---

function LinearSolve.init_cacheval(
        alg::PureKLUFactorization, A::AbstractArray, b, u, Pl,
        Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

function LinearSolve.init_cacheval(
        alg::PureKLUFactorization, A::LinearSolve.GPUArraysCore.AnyGPUArray, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

const PREALLOCATED_PUREKLU = PureKLU.KLUFactorization(
    SparseMatrixCSC(
        0, 0, [1], Int[],
        Float64[]
    )
)

function LinearSolve.init_cacheval(
        alg::PureKLUFactorization, A::AbstractSparseArray{Float64, Int64}, b, u, Pl, Pr,
        maxiters::Int, abstol,
        reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return PREALLOCATED_PUREKLU
end

function LinearSolve.init_cacheval(
        alg::PureKLUFactorization, A::AbstractSparseArray{T, Int64}, b, u, Pl, Pr,
        maxiters::Int, abstol,
        reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {T <: Union{Float64, ComplexF64}}
    return PureKLU.KLUFactorization(
        SparseMatrixCSC{T, Int64}(
            0, 0, [Int64(1)], Int64[], T[]
        )
    )
end

function LinearSolve.init_cacheval(
        alg::PureKLUFactorization, A::AbstractSparseArray{Float64, Int32}, b, u, Pl, Pr,
        maxiters::Int, abstol,
        reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return PureKLU.KLUFactorization(
        SparseMatrixCSC{Float64, Int32}(
            0, 0, [Int32(1)], Int32[], Float64[]
        )
    )
end

function LinearSolve.init_cacheval(
        alg::PureKLUFactorization, A::AbstractSparseArray{T, Int32}, b, u, Pl, Pr,
        maxiters::Int, abstol,
        reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {T <: Union{Float64, ComplexF64}}
    return PureKLU.KLUFactorization(
        SparseMatrixCSC{T, Int32}(
            0, 0, [Int32(1)], Int32[], T[]
        )
    )
end

# Generic element types (e.g. BigFloat): PureKLU is pure-Julia and factors any
# `Number` element type, so it serves as the default sparse LU for non-BLAS
# eltypes too (replacing Sparspak in the default polyalgorithm). The empty
# cacheval carries the correct element type so `klu!`/`klu` dispatch is concrete.
function LinearSolve.init_cacheval(
        alg::PureKLUFactorization, A::AbstractSparseArray{T, Ti}, b, u, Pl, Pr,
        maxiters::Int, abstol,
        reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {T <: Number, Ti <: Integer}
    return PureKLU.KLUFactorization(
        SparseMatrixCSC{T, Ti}(
            0, 0, [one(Ti)], Ti[], T[]
        )
    )
end

function LinearSolve.init_cacheval(
        alg::PureKLUFactorization, A::AbstractSciMLOperator, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    if has_concretization(A)
        return LinearSolve.init_cacheval(
            alg, convert(AbstractMatrix, A), b, u, Pl, Pr,
            maxiters, abstol, reltol, verbose, assumptions
        )
    else
        nothing
    end
end

function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::PureKLUFactorization; kwargs...
    )
    A = cache.A
    A = LinearSolve.reduce_operand!(cache.sparse_reduction, A, cache.isfresh)
    A = convert(AbstractMatrix, A)
    if cache.isfresh
        # PureKLU occupies the default polyalgorithm's `:KLUFactorization` slot
        # (the default's KLU choice resolves to PureKLU), so it reads that field.
        cacheval = LinearSolve.@get_cacheval(cache, :KLUFactorization)
        if alg.reuse_symbolic
            if length(cacheval.nzval) != length(nonzeros(A)) ||
                    _reduction_changed(cache.sparse_reduction) ||
                    alg.check_pattern && pattern_changed(cacheval, A)
                fact = PureKLU.klu(
                    SparseMatrixCSC(
                        size(A)..., getcolptr(A), rowvals(A),
                        nonzeros(A)
                    ),
                    check = false, use_fma = alg.use_fma, tol = alg.tol,
                    fully_preallocated = alg.fully_preallocated
                )
            else
                fact = PureKLU.klu!(cacheval, nonzeros(A); check = false)
                # Refactorization fixes the old pivots, which can become unstable as A changes.
                unstable_pivots = fact.common.status == PureKLU.KLU_SINGULAR ||
                    fact.common.status == PureKLU.KLU_OK &&
                    PureKLU.rgrowth(fact) < sqrt(eps(Float64))
                unstable_pivots && PureKLU.klu_factor!(fact; check = false)
            end
        else
            # New fact each time since the sparsity pattern can change and thus
            # it needs to reallocate. `check = false` keeps singular matrices from
            # throwing; the status check below maps that to `ReturnCode.Singular`.
            fact = PureKLU.klu(
                SparseMatrixCSC(
                    size(A)..., getcolptr(A), rowvals(A),
                    nonzeros(A)
                ),
                check = false, use_fma = alg.use_fma, tol = alg.tol,
                fully_preallocated = alg.fully_preallocated
            )
        end
        cache.cacheval = fact
        cache.isfresh = false
    end
    F = LinearSolve.@get_cacheval(cache, :KLUFactorization)
    return if F.common.status == PureKLU.KLU_OK
        y = ldiv!(cache.u, F, cache.b)
        if all(isfinite, y)
            SciMLBase.build_linear_solution(
                alg, y, nothing, nothing; retcode = ReturnCode.Success
            )
        else
            @SciMLMessage("Solver produced non-finite values", cache.verbose, :solver_failure)
            SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode = ReturnCode.Failure
            )
        end
    else
        @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
        retcode = F.common.status == PureKLU.KLU_SINGULAR ? ReturnCode.Singular :
            ReturnCode.Failure
        SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing; retcode
        )
    end
end

# --- SupernodalLU: pure-Julia supernodal left-right-looking LU (Schenk-Gärtner) ---
# The BLAS-3 sparse LU for structured (PDE-mesh-like) systems (vendored in src/SupernodalLU).

function LinearSolve.init_cacheval(
        alg::SupernodalLUFactorization, A::AbstractArray, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

function LinearSolve.init_cacheval(
        alg::SupernodalLUFactorization, A::LinearSolve.GPUArraysCore.AnyGPUArray, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

function LinearSolve.init_cacheval(
        alg::SupernodalLUFactorization, A::AbstractSparseArray{Float64, Int64}, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return SNLU.snlu(
        SparseMatrixCSC{Float64, Int64}(0, 0, [Int64(1)], Int64[], Float64[]);
        dense_alg = alg.dense_alg
    )
end

# SupernodalLU is pure Julia and factors any `Number` element type.  The empty
# prototype must resolve the same dense block algorithm as a real
# factorization (hence `dense_alg = alg.dense_alg`), because the block-cache
# type is part of the factorization type and the cacheval field is pinned to
# whatever this returns.
function LinearSolve.init_cacheval(
        alg::SupernodalLUFactorization, A::AbstractSparseArray{T, Ti}, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {T <: Number, Ti <: Integer}
    return SNLU.snlu(
        SparseMatrixCSC{T, Ti}(0, 0, [one(Ti)], Ti[], T[]);
        dense_alg = alg.dense_alg
    )
end

function LinearSolve.init_cacheval(
        alg::SupernodalLUFactorization, A::AbstractSciMLOperator, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    if has_concretization(A)
        return LinearSolve.init_cacheval(
            alg, convert(AbstractMatrix, A), b, u, Pl, Pr,
            maxiters, abstol, reltol, verbose, assumptions
        )
    else
        nothing
    end
end

function LinearSolve.pattern_changed(
        F::SNLU.SupernodalLUFactor, A::SparseArrays.AbstractSparseMatrixCSC
    )
    size(A) == size(F) || return true
    for j in axes(A, 2)
        F.Acolptr[j] == first(nzrange(A, j)) || return true
    end
    return F.Acolptr[end] != nnz(A) + 1 || F.Arowval != rowvals(A)
end

function _snlu_residual!(F, y, b)
    r = F.ir_r
    LinearAlgebra.mul!(r, F.A, y)
    r .-= b
    return r
end

# `‖Ay - b‖ / (‖A‖₁‖y‖ + ‖b‖)`, reusing the factor-owned residual buffer so the check
# costs one sparse mat-vec and no allocation.
function _snlu_backward_error(F, y::AbstractVector, b::AbstractVector)
    r = _snlu_residual!(F, y, b)
    denom = LinearAlgebra.opnorm(F.A, 1) * LinearAlgebra.norm(y) + LinearAlgebra.norm(b)
    return iszero(denom) ? zero(real(eltype(r))) : LinearAlgebra.norm(r) / denom
end

# Solve with the default refinement; also report whether refinement rejected a step.
function _snlu_solve!(u, F, b)
    u isa AbstractVector || return SNLU.solve!(u, F, b), false
    return u, SNLU._refine_solve!(u, F, b, SNLU._refine_steps(F, :auto))
end

# max_i |r_i| / (|A| |y| + |b|)_i for r = A y - b, using F.ir_dx as scratch. Unlike a
# norm of r, one large entry of b cannot hide the rows the perturbed pivots affect.
function _snlu_rowwise_error(F, y::AbstractVector, b::AbstractVector, r::AbstractVector)
    den, A = F.ir_dx, F.A
    den .= abs.(b)
    for j in axes(A, 2), k in SparseArrays.nzrange(A, j)
        den[rowvals(A)[k]] += abs(nonzeros(A)[k]) * abs(y[j])
    end
    return maximum(i -> iszero(r[i]) ? zero(real(eltype(r))) : abs(r[i]) / real(den[i]), eachindex(r))
end

function _snlu_try_chain!(cache, alg, A, F)
    chain = F.chain
    if cache.isfresh
        if chain === nothing && alg.reuse_symbolic && !pattern_changed(F, A)
            return :stock
        end
        if chain === nothing || !alg.reuse_symbolic || !SNLU.chain_pattern_matches(chain, getcolptr(A), rowvals(A))
            chain = SNLU.chain_plan(A)
            F.chain = chain
        end
        chain === nothing && return :fallback
        chain.active = try
            SNLU.chain_refactor!(chain, nonzeros(A), alg.matching === false)
        catch error
            error isa LinearAlgebra.SingularException || rethrow()
            false
        end
        chain.active || return :fallback
    end
    (chain === nothing || !chain.active) && return :stock
    full = chain.full
    factor = full !== nothing && full.active ? full : chain
    if SNLU.chain_solve!(cache.u, factor, nonzeros(A), cache.b)
        cache.isfresh = false
        return :success
    end
    chain.active = false
    return :fallback
end

function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::SupernodalLUFactorization; kwargs...
    )
    try_chain = alg.ordering === :block_tridiagonal
    red = cache.sparse_reduction
    # Residual checks use slots in the factored CSC pattern. A new RHS
    # must keep that layout without advancing the reduction again.
    A = if try_chain && !cache.isfresh && red isa SparseReduction && red.active
        red.reduced
    else
        LinearSolve.reduce_operand!(red, cache.A, cache.isfresh)
    end
    A = convert(AbstractMatrix, A)
    reused = false
    As = SparseMatrixCSC(size(A)..., getcolptr(A), rowvals(A), nonzeros(A))
    ordering = try_chain ? :natural : alg.ordering
    matching = alg.matching
    needs_stock_factors = false
    if try_chain && As isa SparseMatrixCSC{Float64} &&
            cache.u isa Vector{Float64} && cache.b isa Vector{Float64} &&
            alg.matching !== true && !alg.threaded && alg.dense_alg === nothing
        F = LinearSolve.@get_cacheval(cache, :SupernodalLUFactorization)
        result = _snlu_try_chain!(cache, alg, As, F)
        if result === :success
            return SciMLBase.build_linear_solution(alg, cache.u, nothing, nothing; retcode = ReturnCode.Success)
        end
        if F.chain !== nothing
            # Avoid fill between fields, and scale before static pivoting so
            # small independent equations survive a rejected block solve.
            F.chain.step == 1 && (ordering = :amd)
            matching === :auto && (matching = true)
        end
        needs_stock_factors = result === :fallback
    end
    if cache.isfresh || needs_stock_factors
        cacheval = LinearSolve.@get_cacheval(cache, :SupernodalLUFactorization)
        if alg.reuse_symbolic && size(cacheval) == size(As) &&
                length(cacheval.Vpos) == nnz(As) &&
                !_reduction_changed(cache.sparse_reduction) &&
                !((try_chain || alg.check_pattern) && pattern_changed(cacheval, As))
            # numeric-only refactorization: reuses the analysis, matching, and
            # all numeric storage (allocation-free)
            fact = SNLU.snlu!(cacheval, As)
            # Old matching scales can perturb a new pivot even when this RHS
            # is zero on that row. Refresh once before solving any RHS.
            reused = matching !== true || !fact.matched || iszero(SNLU.nperturbed(fact))
        end
        if !reused
            # `check = false`: static pivoting never aborts — numerically
            # singular systems surface through the finiteness check below.
            fact = SNLU.snlu(
                As; ordering, matching,
                eps_pivot = alg.eps_pivot, threaded = alg.threaded,
                dense_alg = alg.dense_alg, check = false
            )
            # A numeric block failure leaves its pattern plan available for the next matrix.
            fact.chain = cacheval.chain
            cache.cacheval = fact
        end
        cache.isfresh = false
    end
    F = LinearSolve.@get_cacheval(cache, :SupernodalLUFactorization)
    y, rejected = _snlu_solve!(cache.u, F, cache.b)
    # A reused analysis carries the MC64 matching and its scaling, both derived from the
    # values of the matrix it was built on. New values can leave those stale and cost most
    # of the working precision without perturbing a pivot, so the check below cannot catch
    # it. Measure the backward error once and redo the analysis when it has degraded past
    # what a stable factorization of this size should deliver. See
    # https://github.com/SciML/LinearSolve.jl/issues/1314.
    if reused && F.matched && y isa AbstractVector && all(isfinite, y)
        if _snlu_backward_error(F, y, cache.b) >
                size(As, 2) * eps(real(eltype(As)))
            fact = SNLU.snlu(
                As; ordering, matching,
                eps_pivot = alg.eps_pivot, threaded = alg.threaded,
                dense_alg = alg.dense_alg, check = false
            )
            fact.chain = F.chain
            cache.cacheval = fact
            F = LinearSolve.@get_cacheval(cache, :SupernodalLUFactorization)
            y, rejected = _snlu_solve!(cache.u, F, cache.b)
        end
    end
    if !all(isfinite, y)
        @SciMLMessage("Solver produced non-finite values", cache.verbose, :solver_failure)
        return SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing; retcode = ReturnCode.Failure
        )
    end
    # Static pivoting can produce inaccurate solutions for both singular and
    # ill-conditioned full-rank systems. Check the residual when pivots changed.
    ok = true
    if SNLU.nperturbed(F) > 0
        bn = LinearAlgebra.norm(cache.b)
        limit = 1.0e-6 * max(bn, floatmin(real(eltype(F.ir_r))))
        if rejected
            # F.ir_dx holds the rejected candidate until the rowwise check reuses it.
            trial_norm = LinearAlgebra.norm(_snlu_residual!(F, F.ir_dx, cache.b))
            ok = isfinite(trial_norm) && trial_norm <= limit
        end
        if ok
            r = _snlu_residual!(F, y, cache.b)
            check_rows = rejected || F.chain !== nothing
            ok = LinearAlgebra.norm(r) <= limit &&
                (!check_rows || _snlu_rowwise_error(F, y, cache.b, r) <= 1.0e-6)
        end
    end
    return if ok
        SciMLBase.build_linear_solution(
            alg, y, nothing, nothing; retcode = ReturnCode.Success
        )
    else
        # A zero column proves singularity. For the other rejected solves, the
        # residual alone only tells us that the computed solution is inaccurate.
        vals = nonzeros(As)
        zero_column = any(axes(As, 2)) do j
            all(k -> iszero(vals[k]), SparseArrays.nzrange(As, j))
        end
        retcode = zero_column ? ReturnCode.Singular : ReturnCode.APosterioriSafetyFailure
        @SciMLMessage(
            "Solver failed the residual check after perturbing pivots",
            cache.verbose, :solver_failure
        )
        SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing; retcode
        )
    end
end

# --- SupernodalQR: pure-Julia multifrontal Householder QR (no GPL) ---
# The BLAS-3 sparse QR for structured / larger least-squares systems (vendored in
# src/SupernodalQR).

const SNQR = LinearSolve.SupernodalQR

function LinearSolve.init_cacheval(
        alg::SupernodalQRFactorization, A::AbstractArray, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    if A isa AbstractMatrix && !(A isa LinearSolve.GPUArraysCore.AnyGPUArray)
        return _snqr_empty_factor(A)
    end
    return nothing
end

function LinearSolve.init_cacheval(
        alg::SupernodalQRFactorization, A::LinearSolve.GPUArraysCore.AnyGPUArray, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

# SupernodalQR is pure Julia and factors any `Number` element type.  An empty
# factorization of the matching type pins the cacheval slot to a concrete type.
function LinearSolve.init_cacheval(
        alg::SupernodalQRFactorization, A::AbstractSparseArray{T, Ti}, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {T <: Number, Ti <: Integer}
    return SNQR.snqr(SparseMatrixCSC{T, Ti}(0, 0, [one(Ti)], Ti[], T[]))
end

function LinearSolve.init_cacheval(
        alg::SupernodalQRFactorization, A::AbstractSciMLOperator, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    if has_concretization(A)
        return LinearSolve.init_cacheval(
            alg, convert(AbstractMatrix, A), b, u, Pl, Pr,
            maxiters, abstol, reltol, verbose, assumptions
        )
    else
        nothing
    end
end

# Adjoint / transpose wrappers of a sparse matrix (e.g. the operand of the generic
# adjoint fallback, which solves `LinearProblem(adjoint(A), b)`) are materialized
# to CSC, so the cacheval is the same concrete factorization type.
function LinearSolve.init_cacheval(
        alg::SupernodalQRFactorization,
        A::Union{
            LinearAlgebra.Adjoint{T, <:SparseArrays.AbstractSparseMatrixCSC{T, Ti}},
            LinearAlgebra.Transpose{T, <:SparseArrays.AbstractSparseMatrixCSC{T, Ti}},
        },
        b, u, Pl, Pr, maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {T <: Number, Ti <: Integer}
    return SNQR.snqr(SparseMatrixCSC{T, Ti}(0, 0, [one(Ti)], Ti[], T[]))
end

# The pattern is compared against the factorization's own snapshot: `F.A` shares
# its index arrays with `cache.A`, so it would follow an in-place pattern change.
function LinearSolve.pattern_changed(
        F::SNQR.SupernodalQRFactor, A::SparseArrays.AbstractSparseMatrixCSC
    )
    return !SNQR.same_pattern(F, A)
end

_snqr_csc(A::SparseArrays.AbstractSparseMatrixCSC) =
    SparseMatrixCSC(size(A)..., getcolptr(A), rowvals(A), nonzeros(A))
_snqr_csc(A::AbstractMatrix) = SparseMatrixCSC(A)

function _snqr_empty_factor(A::AbstractMatrix)
    As = _snqr_csc(A)
    T = eltype(As)
    Ti = eltype(getcolptr(As))
    return SNQR.snqr(SparseMatrixCSC{T, Ti}(0, 0, [one(Ti)], Ti[], T[]))
end

function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::SupernodalQRFactorization; kwargs...
    )
    A = cache.A
    A = LinearSolve.reduce_operand!(cache.sparse_reduction, A)
    A = convert(AbstractMatrix, A)
    As = _snqr_csc(A)
    if cache.isfresh
        cacheval = LinearSolve.@get_cacheval(cache, :SupernodalQRFactorization)
        fact = if alg.reuse_symbolic && size(cacheval) == size(As) &&
                nnz(cacheval.A) == nnz(As) &&
                !(alg.check_pattern && pattern_changed(cacheval, As))
            SNQR.snqr!(cacheval, As)
        else
            SNQR.snqr(As; ordering = alg.ordering, tol = alg.tol, wide = alg.wide)
        end
        cache.cacheval = fact
        cache.isfresh = false
    end
    F = LinearSolve.@get_cacheval(cache, :SupernodalQRFactorization)
    y = SNQR.solve!(cache.u, F, cache.b)
    return if all(isfinite, y)
        SciMLBase.build_linear_solution(
            alg, y, nothing, nothing; retcode = ReturnCode.Success
        )
    else
        @SciMLMessage(
            "Solver produced a non-finite solution", cache.verbose, :solver_failure
        )
        SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing; retcode = ReturnCode.Infeasible
        )
    end
end

# --- SparseColumnPivotedQR: pure-Julia rank-revealing column-pivoted sparse QR ---
# The default sparse QR (non-square sparse systems) and the singular-LU fallback.

# One preallocated factorization per supported element type. They give the
# default solver's cacheval slot a concrete element type so the singular-LU
# fallback can store its factorization into it type-stably.
const PREALLOCATED_SCPQR_F64 = SCPQR.scpqr(sparse(reshape([1.0], 1, 1)))
const PREALLOCATED_SCPQR_C64 = SCPQR.scpqr(sparse(reshape([ComplexF64(1)], 1, 1)))

function LinearSolve.init_cacheval(
        alg::SparseColumnPivotedQRFactorization, A::AbstractArray, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

function LinearSolve.init_cacheval(
        alg::SparseColumnPivotedQRFactorization, A::LinearSolve.GPUArraysCore.AnyGPUArray,
        b, u, Pl, Pr, maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

function LinearSolve.init_cacheval(
        alg::SparseColumnPivotedQRFactorization, A::AbstractSparseArray{Float64, <:Integer},
        b, u, Pl, Pr, maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return PREALLOCATED_SCPQR_F64
end

function LinearSolve.init_cacheval(
        alg::SparseColumnPivotedQRFactorization, A::AbstractSparseArray{ComplexF64, <:Integer},
        b, u, Pl, Pr, maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return PREALLOCATED_SCPQR_C64
end

# Generic element types (e.g. BigFloat): SparseColumnPivotedQR is pure-Julia and
# factors any `Number` element type. Returning a matching-eltype placeholder
# (rather than `nothing`) keeps the default polyalgorithm's
# `:SparseColumnPivotedQRFactorization` slot concretely typed so the sparse-LU
# singular fallback (`_do_sparse_qr_fallback`) can `setfield!` a real
# factorization into it for non-BLAS eltypes.
function LinearSolve.init_cacheval(
        alg::SparseColumnPivotedQRFactorization, A::AbstractSparseArray{T, <:Integer},
        b, u, Pl, Pr, maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {T <: Number}
    return SCPQR.scpqr(sparse(reshape([one(T)], 1, 1)))
end

function LinearSolve.init_cacheval(
        alg::SparseColumnPivotedQRFactorization, A::AbstractSciMLOperator, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    if has_concretization(A)
        return LinearSolve.init_cacheval(
            alg, convert(AbstractMatrix, A), b, u, Pl, Pr,
            maxiters, abstol, reltol, verbose, assumptions
        )
    else
        nothing
    end
end

function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::SparseColumnPivotedQRFactorization; kwargs...
    )
    A = cache.A
    A = LinearSolve.reduce_operand!(cache.sparse_reduction, A, cache.isfresh)
    A = convert(AbstractMatrix, A)
    if cache.isfresh
        cacheval = LinearSolve.@get_cacheval(cache, :SparseColumnPivotedQRFactorization)
        Acsc = convert(SparseMatrixCSC, A)
        # Reuse the cached factorization's symbolic analysis + workspace when the
        # shape matches (it re-analyzes internally if the sparsity pattern changed);
        # otherwise factor fresh. The preallocated factorizations are shared by every
        # cache, and a 1×1 `A` matches their shape, so never refactorize into them.
        fact = if alg.reuse_symbolic && cacheval isa SCPQR.SparseColumnPivotedQRFactorization &&
                cacheval !== PREALLOCATED_SCPQR_F64 && cacheval !== PREALLOCATED_SCPQR_C64 &&
                size(cacheval) == size(A)
            SCPQR.scpqr_refactor!(cacheval, Acsc)
        else
            SCPQR.scpqr(Acsc; ordering = alg.ordering)
        end
        cache.cacheval = fact
        cache.isfresh = false
    end
    F = LinearSolve.@get_cacheval(cache, :SparseColumnPivotedQRFactorization)
    y = LinearSolve._ldiv!(cache.u, F, cache.b)
    return SciMLBase.build_linear_solution(
        alg, y, nothing, nothing; retcode = ReturnCode.Success
    )
end

LinearSolve._custom_can_reuse_adjoint_factorization(
    ::SparseColumnPivotedQRFactorization,
    ::SCPQR.SparseColumnPivotedQRFactorization
) = true

function LinearSolve._custom_adjoint_factorization_solve(
        ::SparseColumnPivotedQRFactorization,
        factorization::SCPQR.SparseColumnPivotedQRFactorization,
        A, b
    )
    return adjoint(factorization) \ b
end

function LinearSolve._basic_qr_active_cols(
        ::SparseColumnPivotedQRFactorization,
        F::SCPQR.SparseColumnPivotedQRFactorization
    )
    return F.q_eff[1:LinearAlgebra.rank(F)]
end

# SparseColumnPivotedQR's ldiv! only accepts vector right-hand sides; batched
# (matrix) right-hand sides solve column-by-column against the one factorization.
function LinearSolve._ldiv!(
        x::AbstractMatrix,
        F::SCPQR.SparseColumnPivotedQRFactorization, b::AbstractMatrix
    )
    for j in axes(b, 2)
        ldiv!(view(x, :, j), F, view(b, :, j))
    end
    return x
end

# Build a column-pivoted sparse QR factorization for the default sparse-LU
# singular fallback (`_do_sparse_qr_fallback` in src/default.jl).
function LinearSolve.sparse_colpivqr_factorize(A)
    return SCPQR.scpqr(convert(SparseMatrixCSC, convert(AbstractMatrix, A)))
end

function LinearSolve.init_cacheval(
        alg::CHOLMODFactorization,
        A::AbstractArray, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

@static if Base.USE_GPL_LIBS
    const PREALLOCATED_CHOLMOD = cholesky(sparse(reshape([1.0], 1, 1)))

    function LinearSolve.init_cacheval(
            alg::CHOLMODFactorization,
            A::Union{
                SparseMatrixCSC{T, Int}, Symmetric{T, SparseMatrixCSC{T, Int}},
                Hermitian{T, SparseMatrixCSC{T, Int}},
            }, b, u,
            Pl, Pr,
            maxiters::Int, abstol, reltol,
            verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
        ) where {
            T <:
            Float64,
        }
        PREALLOCATED_CHOLMOD
    end

    function LinearSolve.init_cacheval(
            alg::CHOLMODFactorization,
            A::Union{
                SparseMatrixCSC{T, Ti}, Symmetric{T, SparseMatrixCSC{T, Ti}},
                Hermitian{T, SparseMatrixCSC{T, Ti}},
            }, b, u,
            Pl, Pr,
            maxiters::Int, abstol, reltol,
            verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
        ) where {
            T <: BLASELTYPES, Ti <: Union{Int32, Int},
        }
        cholesky(sparse(Ti[1], Ti[1], [one(T)], 1, 1))
    end

    # A serialized CHOLMOD factor has a null pointer and throws when displayed, so these
    # are built on first use and `__init__` discards any built during precompilation.
    const PREALLOCATED_CHOLMOD_SLOT_F64 =
        Ref{Union{Nothing, SparseArrays.CHOLMOD.Factor{Float64, Int}}}(nothing)
    const PREALLOCATED_CHOLMOD_SLOT_C64 =
        Ref{Union{Nothing, SparseArrays.CHOLMOD.Factor{ComplexF64, Int}}}(nothing)

    function _cholmod_placeholder(slot, ::Type{T}) where {T}
        F = slot[]
        F === nothing || return F
        return slot[] = cholesky(sparse(reshape([one(T)], 1, 1)))
    end

    const PREALLOCATED_SPQR_F64 = qr(sparse(reshape([1.0], 1, 1)))
    const PREALLOCATED_SPQR_C64 = qr(sparse(reshape([1.0 + 0im], 1, 1)))

    for (T, cholmod, spqr) in (
            (:Float64, :PREALLOCATED_CHOLMOD_SLOT_F64, :PREALLOCATED_SPQR_F64),
            (:ComplexF64, :PREALLOCATED_CHOLMOD_SLOT_C64, :PREALLOCATED_SPQR_C64),
        )
        @eval begin
            function LinearSolve.init_cacheval(
                    alg::CholeskyFactorization,
                    A::Union{
                        SparseMatrixCSC{$T, Int}, Symmetric{$T, SparseMatrixCSC{$T, Int}},
                    }, b, u, Pl, Pr,
                    maxiters::Int, abstol, reltol,
                    verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
                )
                return _cholmod_placeholder($cholmod, $T)
            end

            function LinearSolve.init_cacheval(
                    alg::NormalCholeskyFactorization,
                    A::Union{
                        SparseMatrixCSC{$T, Int}, Symmetric{$T, SparseMatrixCSC{$T, Int}},
                    }, b, u, Pl, Pr,
                    maxiters::Int, abstol, reltol,
                    verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
                )
                return _cholmod_placeholder($cholmod, $T)
            end

            function LinearSolve.init_cacheval(
                    alg::QRFactorization, A::SparseMatrixCSC{$T, Int}, b, u, Pl, Pr,
                    maxiters::Int, abstol, reltol,
                    verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
                )
                return $spqr
            end
        end
    end
end # @static if Base.USE_GPL_LIBS

function LinearSolve.init_cacheval(
        alg::NormalCholeskyFactorization,
        A::Union{
            AbstractSparseArray{<:BLASELTYPES},
            LinearSolve.GPUArraysCore.AnyGPUArray,
            Symmetric{<:BLASELTYPES, <:AbstractSparseArray},
        }, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    return if LinearSolve.is_cusparse_csc(A)
        nothing
    elseif LinearSolve.is_cusparse_csr(A) && !LinearSolve.cudss_loaded(A)
        nothing
    elseif A isa LinearSolve.GPUArraysCore.AnyGPUArray && !assumptions.issq
        # `cholesky_instance` needs a square matrix, and the default solver reaches this
        # slot for every `A` before it knows which algorithm it will use. A 0x0 is square,
        # so instance that instead of returning `nothing`. Sparse CPU input is left alone:
        # `cholesky_instance` handles a non-square sparse `A` and `solve!` stores a real
        # factorization into the slot afterwards.
        ArrayInterface.cholesky_instance(convert(AbstractMatrix, similar(A, 0, 0)))
    else
        ArrayInterface.cholesky_instance(convert(AbstractMatrix, A))
    end
end

# Ambiguity removal
function LinearSolve._ldiv!(
        ::SVector,
        A::Union{LinearAlgebra.QR, LinearAlgebra.QRCompactWY},
        b::AbstractVector
    )
    return (A \ b)
end
function LinearSolve._ldiv!(
        ::SVector,
        A::Union{LinearAlgebra.QR, LinearAlgebra.QRCompactWY},
        b::SVector
    )
    return (A \ b)
end

@static if Base.USE_GPL_LIBS
    # ldiv!() for CHOLMOD was added in 1.12: https://github.com/JuliaSparse/SparseArrays.jl/pull/547
    @static if VERSION < v"1.12"
        function LinearSolve._ldiv!(
                x::Vector,
                A::SparseArrays.CHOLMOD.Factor, b::Vector
            )
            x .= A \ b
        end
        function LinearSolve._ldiv!(
                x::AbstractVecOrMat,
                A::SparseArrays.CHOLMOD.Factor, b::AbstractVecOrMat
            )
            x .= A \ b
        end
    end

    # ldiv!() for SPQR was added in 1.13: https://github.com/JuliaSparse/SparseArrays.jl/pull/676
    @static if VERSION < v"1.13"
        function LinearSolve._ldiv!(
                x::Vector,
                A::SparseArrays.SPQR.QRSparse, b::Vector
            )
            x .= A \ b
        end
        function LinearSolve._ldiv!(
                x::AbstractVector,
                A::SparseArrays.SPQR.QRSparse, b::AbstractVector
            )
            x .= A \ b
        end

        # Disambiguate the method above against the `SVector` methods below and
        # against LinearSolve's generic `_ldiv!(x, A, b::SVector)`: `SVector` is an
        # `AbstractVector`, so those overlap without either being more specific.
        # An `SVector` output cannot be written into, hence the `A \ b` returns.
        function LinearSolve._ldiv!(
                ::SVector, A::SparseArrays.SPQR.QRSparse, b::AbstractVector
            )
            (A \ b)
        end
        # SPQR's `\`, like CHOLMOD's, has no method for an `SVector`
        # right-hand side, so solve against a `Vector` copy.
        function LinearSolve._ldiv!(
                ::SVector, A::SparseArrays.SPQR.QRSparse, b::SVector
            )
            (A \ Vector(b))
        end
        function LinearSolve._ldiv!(
                x::AbstractVector, A::SparseArrays.SPQR.QRSparse, b::SVector
            )
            x .= A \ Vector(b)
        end
    end

    # SPQR has no in-place matrix (batched) ldiv! on any current Julia version,
    # so route batched right-hand sides through the allocating `\`.
    function LinearSolve._ldiv!(
            x::AbstractMatrix,
            A::SparseArrays.SPQR.QRSparse, b::AbstractMatrix
        )
        x .= A \ b
    end

    # Disambiguate the CHOLMOD `_ldiv!(::AbstractVecOrMat, ::Factor,
    # ::AbstractVecOrMat)` above against LinearSolve's generic `SVector`
    # methods (src/factorization.jl), mirroring the SPQR trio. These must be
    # per-type: a `Union` in the factor position is less specific than
    # `CHOLMOD.Factor`, so a Union-typed method covers the intersections
    # without resolving them (LinearSolve.jl#1141).
    # CHOLMOD's `\` has no method for an `SVector` right-hand side, so those
    # bodies solve against a `Vector` copy.
    function LinearSolve._ldiv!(
            ::SVector, A::SparseArrays.CHOLMOD.Factor, b::AbstractVecOrMat
        )
        (A \ b)
    end
    function LinearSolve._ldiv!(
            ::SVector, A::SparseArrays.CHOLMOD.Factor, b::SVector
        )
        (A \ Vector(b))
    end
    function LinearSolve._ldiv!(
            x::AbstractVecOrMat, A::SparseArrays.CHOLMOD.Factor, b::SVector
        )
        x .= A \ Vector(b)
    end

    """
        _spqr_adjoint_solve(F::SparseArrays.SPQR.QRSparse, dy)

    Transpose of the basic-solution map `F \\ b` applies (`_ldiv_basic` in the
    SparseArrays stdlib), using the stored factorization's own rank estimate
    and permutations: gather `dy` by `pcol`, adjoint-solve the leading
    `rank(F)` triangle of `R`, zero-pad, apply `Q`, scatter by `prow`. An
    adjoint computed from a different factorization differentiates a different
    basic-solution map — different QR implementations need not select the same
    basic variables — so the stored `F` itself must be used. `QRSparse` has no
    adjoint `ldiv` upstream, hence this manual transpose.
    """
    function _spqr_adjoint_solve(
            F::SparseArrays.SPQR.QRSparse, dy::AbstractVector
        )
        rnk = LinearAlgebra.rank(F)
        y = isempty(F.pcol) ? dy : dy[F.pcol]
        z = UpperTriangular(F.R[Base.OneTo(rnk), Base.OneTo(rnk)])' \ y[Base.OneTo(rnk)]
        u = zeros(eltype(z), size(F, 1))
        u[Base.OneTo(rnk)] = z
        v = LinearAlgebra.lmul!(F.Q, u)
        λ = similar(v)
        λ[F.prow] = v
        return λ
    end
    function _spqr_adjoint_solve(
            F::SparseArrays.SPQR.QRSparse, dy::AbstractMatrix
        )
        rnk = LinearAlgebra.rank(F)
        y = isempty(F.pcol) ? dy : dy[F.pcol, :]
        z = UpperTriangular(F.R[Base.OneTo(rnk), Base.OneTo(rnk)])' \ y[Base.OneTo(rnk), :]
        u = zeros(eltype(z), size(F, 1), size(dy, 2))
        u[Base.OneTo(rnk), :] = z
        v = LinearAlgebra.lmul!(F.Q, u)
        λ = similar(v)
        λ[F.prow, :] = v
        return λ
    end

    _is_basic_qr(::SparseArrays.SPQR.QRSparse) = true
    _cached_factorization_adjoint_solve(F::SparseArrays.SPQR.QRSparse, b) =
        _spqr_adjoint_solve(F, b)
    function _basic_qr_active_cols(::QRFactorization, F::SparseArrays.SPQR.QRSparse)
        rnk = LinearAlgebra.rank(F)
        return isempty(F.pcol) ? collect(1:rnk) : F.pcol[1:rnk]
    end
end # @static if Base.USE_GPL_LIBS

function LinearSolve._outer_add!(
        dA::SparseArrays.SparseMatrixCSC, u::AbstractVector, v::AbstractVector
    )
    rows = SparseArrays.rowvals(dA)
    vals = SparseArrays.nonzeros(dA)
    colptr = SparseArrays.getcolptr(dA)
    @inbounds for col in 1:size(dA, 2)
        vc = conj(v[col])
        for idx in colptr[col]:(colptr[col + 1] - 1)
            vals[idx] += u[rows[idx]] * vc
        end
    end
    return dA
end

function LinearSolve.pattern_changed(
        fact::Nothing,
        A::SparseArrays.AbstractSparseMatrixCSC{<:Any, <:Integer}
    )
    return true
end

function LinearSolve.pattern_changed(fact, A::SparseArrays.AbstractSparseMatrixCSC{<:Any, <:Integer})
    colptr0 = fact.colptr # has 0-based indices
    colptr1 = SparseArrays.getcolptr(A) # has 1-based indices
    length(colptr0) == length(colptr1) || return true
    @inbounds for i in eachindex(colptr0)
        colptr0[i] + 1 == colptr1[i] || return true
    end
    rowval0 = fact.rowval
    rowval1 = SparseArrays.rowvals(A)
    length(rowval0) == length(rowval1) || return true
    @inbounds for i in eachindex(rowval0)
        rowval0[i] + 1 == rowval1[i] || return true
    end
    return false
end

# Heuristic shared by the sparse default's LU and QR branches. `true` (small, or
# medium and very sparse / "less structure") favors the pure-Julia KLU-style
# solvers: PureKLU for LU and SparseColumnPivotedQR for QR. `false` ("more
# structure") favors the SuiteSparse solvers: UMFPACK for LU and SPQR for QR.
# The `size(b, 1) <= 1_000` branch is the "small enough" fast path; the second is
# the "medium and sufficiently sparse" rule.
function LinearSolve.use_klulike_sparse_structure(A::AbstractSparseMatrixCSC, b)
    return size(b, 1) <= 1_000 ||
        (size(b, 1) <= 10_000 && length(nonzeros(A)) / length(A) < 2.0e-4)
end

const _ILU0_GMRES_HIGH_FILL_MIN_SIZE = 1_024
const _ILU0_GMRES_LARGE_MIN_SIZE = 15_000
const _ILU0_GMRES_HIGH_FILL_BW_RATIO = 1.0
const _ILU0_GMRES_LARGE_BW_RATIO = 0.4
# Moderate-bandwidth 2D stencils need a meaningful diagonal-dominance margin before
# ILU(0)-GMRES beats SupernodalLU on both first solve and same-pattern refactorization
# (weakly shifted 2D FD with ratio ~1.0025 takes >100 iterations vs ~40 at >=1.02).
const _ILU0_GMRES_LARGE_DD_FACTOR = 1.02
const _ILU0_GMRES_MIN_AVG_DEG = 3.5
const _ILU0_GMRES_MAX_DENSITY = 0.02

_use_sparse_ilu0_gmres(A, b) = false

function _use_sparse_ilu0_gmres(
        A::SparseMatrixCSC{<:BLASELTYPES, Ti}, b::StridedVector{<:BLASELTYPES}
    ) where {Ti <: Integer}
    m, n = size(A)
    m == n || return false
    n >= _ILU0_GMRES_HIGH_FILL_MIN_SIZE || return false
    nnzA = nnz(A)
    Float64(nnzA) >= _ILU0_GMRES_MIN_AVG_DEG * n || return false
    Float64(nnzA) <= _ILU0_GMRES_MAX_DENSITY * Float64(n) * Float64(n) || return false

    colptr = getcolptr(A)
    rv = rowvals(A)
    nz = nonzeros(A)
    all_zero = true
    @inbounds for k in eachindex(nz)
        if !iszero(nz[k])
            all_zero = false
            break
        end
    end
    bw_sum = Int64(0)
    offdiag_cnt = 0
    dd_cols = 0
    @inbounds for j in 1:n
        has_diag = false
        diag_abs = zero(real(eltype(nz)))
        off_abs = zero(real(eltype(nz)))
        for p in Int(colptr[j]):(Int(colptr[j + 1]) - 1)
            r = Int(rv[p])
            if r == j
                if !all_zero && iszero(nz[p])
                    return false
                end
                diag_abs = abs(nz[p])
                has_diag = true
            else
                bw_sum += abs(r - j)
                offdiag_cnt += 1
                off_abs += abs(nz[p])
            end
        end
        has_diag || return false
        if diag_abs > oftype(diag_abs, _ILU0_GMRES_LARGE_DD_FACTOR) * off_abs
            dd_cols += 1
        end
    end
    offdiag_cnt > 0 || return false
    mean_bw = bw_sum / offdiag_cnt
    bw_ratio = mean_bw / sqrt(Float64(n))
    return bw_ratio >= _ILU0_GMRES_HIGH_FILL_BW_RATIO ||
        (
        n >= _ILU0_GMRES_LARGE_MIN_SIZE &&
            bw_ratio >= _ILU0_GMRES_LARGE_BW_RATIO &&
            (all_zero || dd_cols * 2 >= n)
    )
end

function LinearSolve.defaultalg(
        A::AbstractSparseMatrixCSC{<:Union{Float64, ComplexF64}, Ti}, b,
        assump::OperatorAssumptions{Bool}
    ) where {Ti}
    klulike = LinearSolve.use_klulike_sparse_structure(A, b)
    return if assump.issq
        # Less structure → PureKLU; more structure → SupernodalLU; large / high-fill
        # square CPU CSC with BLAS eltypes → ILU(0)-preconditioned GMRES (with
        # SupernodalLU fallback). All are pure Julia, so the sparse default does not
        # depend on Base.USE_GPL_LIBS.
        if A isa SparseMatrixCSC && LinearSolve._use_sparse_ilu0_gmres(A, b)
            LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES_ILU0)
        elseif klulike
            LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.KLUFactorization)
        else
            LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.SupernodalLUFactorization)
        end
    else
        @static if Base.USE_GPL_LIBS
            # Sparse QR: less structure → SparseColumnPivotedQR (pure-Julia);
            # more structure → SuiteSparse SPQR (`QRFactorization`).
            if klulike
                LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.SparseColumnPivotedQRFactorization)
            else
                LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.QRFactorization)
            end
        else
            # No SuiteSparse SPQR available: pure-Julia sparse QR throughout.
            LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.SparseColumnPivotedQRFactorization)
        end
    end
end

# SPQR Handling
function LinearSolve.init_cacheval(
        alg::QRFactorization, A::AbstractSparseArray{<:Number, <:Integer}, b, u,
        Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

function LinearSolve.init_cacheval(
        alg::QRFactorization, A::SparseMatrixCSC{Float64, <:Integer}, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    return ArrayInterface.qr_instance(convert(AbstractMatrix, A), alg.pivot)
end

function LinearSolve.init_cacheval(
        alg::QRFactorization, A::SparseMatrixCSC{ComplexF64, <:Integer}, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    return ArrayInterface.qr_instance(convert(AbstractMatrix, A), alg.pivot)
end

function LinearSolve.init_cacheval(
        alg::QRFactorization, A::Symmetric{<:Number, <:SparseMatrixCSC}, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    return nothing
end

const SparseTriangular = Union{
    UpperTriangular{<:Number, <:AbstractSparseArray},
    LowerTriangular{<:Number, <:AbstractSparseArray},
    UnitUpperTriangular{<:Number, <:AbstractSparseArray},
    UnitLowerTriangular{<:Number, <:AbstractSparseArray},
}

# `cholesky_instance` really factorizes, and CHOLMOD rejects a triangular matrix as not
# symmetric, so the eager slot build throws from `init`.
function LinearSolve.init_cacheval(
        alg::CholeskyFactorization, A::SparseTriangular, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    return nothing
end

# CHOLMOD needs a `SparseMatrixCSC`, so a wrapped one is factorized as the matrix it
# stands for, and the slot is typed from a 1x1 of that type without factorizing `A`
@static if Base.USE_GPL_LIBS
    function LinearSolve.init_cacheval(
            alg::CholeskyFactorization,
            A::Union{
                Adjoint{T, <:AbstractSparseMatrixCSC},
                Transpose{T, <:AbstractSparseMatrixCSC},
            }, b, u, Pl, Pr,
            maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
            assumptions::OperatorAssumptions
        ) where {T <: BLASELTYPES}
        Ti = eltype(rowvals(parent(A)))
        return cholesky(sparse(Ti[1], Ti[1], [one(T)], 1, 1))
    end

    function LinearSolve.do_factorization(
            alg::CholeskyFactorization,
            A::Union{
                Adjoint{<:BLASELTYPES, <:AbstractSparseMatrixCSC},
                Transpose{<:BLASELTYPES, <:AbstractSparseMatrixCSC},
            }, b, u
        )
        Ti = eltype(rowvals(parent(A)))
        return LinearSolve.do_factorization(alg, SparseMatrixCSC{eltype(A), Ti}(A), b, u)
    end
end

LinearSolve.PrecompileTools.@compile_workload begin
    A = sprand(4, 4, 0.3) + I
    b = rand(4)
    prob = LinearProblem(A, b)
    sol = solve(prob, PureKLUFactorization())
    sol = solve(prob, KLUFactorization())
    sol = solve(prob, SparseColumnPivotedQRFactorization())
    if Base.USE_GPL_LIBS
        sol = solve(prob, UMFPACKFactorization())
    end
end

# --- Nonstructural-zero reduction (shared helper for sparse solvers) ---
#
# Two strategies, chosen per `OperatorAssumptions(...; nonstructural_zeros)`:
#
#   * union caching (`cache_union = true`): drop only entries numerically zero in
#     every solve so far — the kept set is the running union of ever-nonzero
#     positions, which only grows, so `reduced` is a valid superset of the current
#     nonzeros and the inner symbolic factorization stays reusable. Best when the
#     zeros are persistent (stable positions).
#
#   * per-solve dropzeros (`cache_union = false`): drop *this* matrix's zeros each
#     solve and hand the inner solver a fresh pattern. No cross-solve symbolic
#     caching is assumed (the inner solver re-analyzes when the pattern changes).
#     Best when the zeros are inconsistent (wobble too much for a stable union).
#
# In `auto` mode the reduction starts in union caching and deactivates (`active = false`,
# returning to the full stored pattern to preserve symbolic reuse) if the union bloats
# past `NONPERSISTENT_ZERO_FRACTION` (the zeros turned out not to be persistent). Per-solve
# dropzeros is used for explicit `NonstructuralZeros.Present` (or if `auto` sees a
# caller-driven stored pattern change). `active` / `cache_union` are runtime fields (not
# types), so `init_sparse_reduction` returns a concrete type either way — type-stable.
mutable struct SparseReduction{Tv, Ti}
    active::Bool
    # `Auto` waits for values that reflect the matrix's actual zero fraction.
    pending::Bool
    cache_union::Bool             # true: union caching; false: per-solve dropzeros
    auto::Bool                    # may deactivate on bloat or fall back on pattern change
    nstart_zeros::Int             # # stored entries zero on the starting matrix
    colptr::Vector{Ti}            # full stored pattern (reference, for validation)
    rowval::Vector{Ti}
    mask::Vector{Bool}            # over full nnz positions: kept (ever-nonzero)?
    keep::Vector{Int}             # kept positions into the full nzval (CSC order)
    reduced::SparseMatrixCSC{Tv, Ti}
    nanalyze::Int
    nrefactor::Int
    # Tracks whether the most recent reduction step changed the operand's pattern
    # (activation, union growth, per-solve pattern change, or deactivation), including
    # a change that leaves nnz the same. Symbolic reuse is only valid while that
    # pattern holds, so the sparse solvers read this to invalidate.
    structure_changed::Bool
end

# The operand handed to the factorization is `reduced`, so symbolic reuse stands or falls
# on that matrix's structure, not on the caller's stored pattern.
_same_structure(A::SparseMatrixCSC, B::SparseMatrixCSC) =
    size(A) == size(B) && nnz(A) == nnz(B) &&
    getcolptr(A) == getcolptr(B) && rowvals(A) == rowvals(B)

# Only called with the dimensions of a valid CSC and its freshly packed
# subset. As in SpecializedDeepcopy, keep sparse constructor diagnostics
# out of the compiled KLU path. Fall back if the storage layout changes.
@generated function _reduced_csc(
        fields::Tuple{Int, Int, Vector{Ti}, Vector{Ti}, Vector{Tv}}
    ) where {Ti, Tv}
    T = SparseMatrixCSC{Tv, Ti}
    if fieldnames(T) == (:m, :n, :colptr, :rowval, :nzval) &&
            fieldtypes(T) == fieldtypes(fields)
        return Expr(:splatnew, T, :fields)
    end
    return :(SparseMatrixCSC(fields...))
end

function _persistent_reduced(
        A::AbstractSparseMatrixCSC{Tv, Ti}, colptr::Vector{Ti}, rowval, mask,
        nzval::AbstractVector{Tv}
    ) where {Ti, Tv}
    m, n = Int.(size(A))
    # A growing union needs independent indices for symbolic reuse checks.
    # Allocate only the retained entries, even if the prototype is much larger.
    nkept = count(@view mask[1:(colptr[end] - 1)])
    keep = Vector{Int}(undef, nkept)
    rcolptr = Vector{Ti}(undef, n + 1)
    rrowval = Vector{Ti}(undef, nkept)
    rnzval = Vector{Tv}(undef, nkept)
    k = 1
    @inbounds for j in 1:n
        rcolptr[j] = k
        for p in colptr[j]:(colptr[j + 1] - 1)
            if mask[p]
                keep[k] = p
                rrowval[k] = rowval[p]
                rnzval[k] = nzval[p]
                k += 1
            end
        end
    end
    rcolptr[n + 1] = k
    reduced = _reduced_csc((m, n, rcolptr, rrowval, rnzval))
    return keep, reduced
end

# Sparsity prototypes can store zeros or ones in every slot before assembly.
_is_unfilled_prototype(nz) = all(iszero, nz) || all(isone, nz)

function LinearSolve.init_sparse_reduction(
        A::AbstractSparseMatrixCSC{Tv, Ti}, assumptions
    ) where {Tv, Ti}
    nsz = LinearSolve.__nonstructural_zeros(assumptions)
    NZ = LinearSolve.NonstructuralZeros
    nz = nonzeros(A)
    auto = nsz == NZ.Auto
    pending = auto && !isempty(nz) && _is_unfilled_prototype(nz)
    active = if nsz == NZ.Persistent || nsz == NZ.Present
        true
    elseif nsz == NZ.None || pending
        false
    else  # Auto, on a matrix that carries values
        !isempty(nz) &&
            count(iszero, nz) / length(nz) >= LinearSolve.PERSISTENT_ZERO_FRACTION_THRESHOLD
    end
    cache_union = nsz != NZ.Present     # Present => per-solve dropzeros from the start
    colptr = copy(getcolptr(A))
    rowval = copy(rowvals(A))
    if active
        mask = Bool[!iszero(v) for v in nz]
        nstart_zeros = count(iszero, nz)
        keep, reduced = _persistent_reduced(A, colptr, rowval, mask, nz)
        return SparseReduction{Tv, Ti}(
            true, false, cache_union, auto, nstart_zeros, colptr, rowval, mask, keep,
            reduced, 1, 0, false
        )
    else
        reduced = LinearSolve.make_SparseMatrixCSC(A)
        return SparseReduction{Tv, Ti}(
            false, pending, cache_union, auto, 0, colptr, rowval, Bool[], Int[], reduced,
            0, 0, false
        )
    end
end

function _resolve_pending!(red::SparseReduction, A)
    nz = nonzeros(A)
    _is_unfilled_prototype(nz) && return red
    red.pending = false
    count(iszero, nz) / length(nz) >=
        LinearSolve.PERSISTENT_ZERO_FRACTION_THRESHOLD || return red
    red.active = true
    red.nstart_zeros = count(iszero, nz)
    red.colptr = copy(getcolptr(A))
    red.rowval = copy(rowvals(A))
    red.mask = Bool[!iszero(v) for v in nz]
    red.keep, red.reduced = _persistent_reduced(A, red.colptr, red.rowval, red.mask, nz)
    red.nanalyze += 1
    # The operand handed to the factorization now has a different structure than the one the
    # cache was initialized with, so cached symbolic factorizations must be redone.
    red.structure_changed = true
    return red
end

# The reduction can change the operand's pattern even when the caller's own is constant.
_reduction_changed(::Nothing) = false
_reduction_changed(red::SparseReduction) = red.structure_changed

# Preserve the previous CSC indices for symbolic reuse. On a mismatch the
# caller replaces the entire operand, so a partially written prefix is fine.
function _refresh_reduced_values!(workspace, A::SparseMatrixCSC)
    size(workspace) == size(A) || return false
    Base.mightalias(nonzeros(workspace), nonzeros(A)) && return false
    rows, values = rowvals(A), nonzeros(A)
    compact_rows, compact_values = rowvals(workspace), nonzeros(workspace)
    @inbounds for j in axes(A, 2)
        compact_range = nzrange(workspace, j)
        k = first(compact_range)
        for p in nzrange(A, j)
            if !iszero(values[p])
                if k > last(compact_range) || rows[p] != compact_rows[k]
                    return false
                end
                compact_values[k] = values[p]
                k += 1
            end
        end
        k <= last(compact_range) && return false
    end
    return true
end

# Only advance the reduction when updating the factors. A warm solve must
# leave the previous pattern intact for the next symbolic reuse check.
function LinearSolve.reduce_operand!(red::SparseReduction, A, isfresh::Bool)
    return isfresh ? LinearSolve.reduce_operand!(red, A) : A
end

function LinearSolve.reduce_operand!(red::SparseReduction, A)
    if red.pending
        _resolve_pending!(red, A)
        return red.active ? red.reduced : A
    end
    if !red.active
        # Track the full CSC pattern after Auto deactivates so later pattern changes invalidate.
        if red.auto && !isempty(red.mask)
            changed = nnz(A) != red.colptr[end] - 1 ||
                getcolptr(A) != red.colptr || rowvals(A) != red.rowval
            red.structure_changed = changed
            if changed
                red.colptr = copy(getcolptr(A))
                red.rowval = copy(rowvals(A))
                red.nanalyze += 1
            end
        else
            red.structure_changed = false
        end
        return A
    end
    nz = nonzeros(A)
    # A change in the stored pattern breaks union caching: `mask`/`keep` index into the
    # starting matrix's positions, and `_persistent_reduced` lays the kept values out on
    # the starting `colptr`/`rowval`, so a different pattern would scatter this matrix's
    # values onto the wrong structure. An explicit `Persistent` assumption promised a
    # constant pattern (error), while `Auto` drops the union and falls back to per-solve
    # dropzeros, handled like the non-union case below. Ordered cheapest first: the nnz
    # count, then `colptr` (O(n)), then `rowval` (O(nnz), the same order as the scatter
    # this guards).
    pattern_changed = red.cache_union && (
        length(nz) != length(red.mask) ||
            getcolptr(A) != red.colptr || rowvals(A) != red.rowval
    )
    if pattern_changed
        red.auto || throw(ArgumentError("nonstructural_zeros reduction requires a constant \
                             stored sparsity pattern across solves"))
        red.cache_union = false
    end
    # per-solve dropzeros: drop this matrix's own zeros and let the inner solver
    # re-analyze when the pattern changes (no cross-solve union assumed).
    if !red.cache_union
        if A isa SparseMatrixCSC && _refresh_reduced_values!(red.reduced, A)
            red.structure_changed = false
            red.nrefactor += 1
            return red.reduced
        end
        new_reduced = specialized_deepcopy(LinearSolve.make_SparseMatrixCSC(A))
        dropzeros!(new_reduced)
        # Dropping entries that were being dropped anyway changes the stored pattern and
        # leaves the operand alone, so `pattern_changed` is not the question here. A
        # different set of dropped zeros can also leave nnz the same.
        red.structure_changed = !_same_structure(new_reduced, red.reduced)
        red.reduced = new_reduced
        if red.structure_changed
            red.nanalyze += 1
        else
            red.nrefactor += 1
        end
        return red.reduced
    end
    grew = false
    @inbounds for i in eachindex(nz)
        if !red.mask[i] && !iszero(nz[i])
            red.mask[i] = true
            grew = true
        end
    end
    if grew
        nkept = count(red.mask)
        red.nanalyze += 1
        activated = nkept - (length(red.mask) - red.nstart_zeros)
        # Deactivate once the union covers every stored entry (dead weight), or in
        # auto mode once too many starting zeros have activated (non-persistent zeros:
        # returning to the full stored pattern preserves symbolic reuse instead of
        # re-analyzing per solve).
        if nkept == length(red.mask) ||
                (
                red.auto && red.nstart_zeros > 0 &&
                    activated > LinearSolve.NONPERSISTENT_ZERO_FRACTION * red.nstart_zeros
            )
            red.active = false
            red.structure_changed = true
            return A
        end
        red.keep, red.reduced = _persistent_reduced(
            A, red.colptr, red.rowval, red.mask, nz
        )
        red.structure_changed = true
    else
        rnz = nonzeros(red.reduced)
        keep = red.keep
        @inbounds @simd for j in eachindex(keep)
            rnz[j] = nz[keep[j]]
        end
        red.structure_changed = false
        red.nrefactor += 1
    end
    return red.reduced
end


# Zero-preserving sparse subtraction and diagonal shift assembly for
# diagonal-mass LHL solves (see src/lhl_diagonal.jl).
function _lhl_sparse_sub(A::SparseMatrixCSC, B::SparseMatrixCSC)
    @boundscheck size(A) == size(B) ||
        throw(DimensionMismatch("matrices must have matching sizes"))
    T = promote_type(eltype(A), eltype(B))
    Ti = promote_type(eltype(rowvals(A)), eltype(rowvals(B)))
    m, n = size(A)
    ptrA, rowA, valA = getcolptr(A), rowvals(A), nonzeros(A)
    ptrB, rowB, valB = getcolptr(B), rowvals(B), nonzeros(B)
    if _same_structure(A, B)
        vals = Vector{T}(undef, length(valA))
        @inbounds for k in eachindex(vals, valA, valB)
            vals[k] = convert(T, valA[k]) - convert(T, valB[k])
        end
        out_ptr = eltype(ptrA) === Ti ? copy(ptrA) : convert(Vector{Ti}, ptrA)
        out_row = eltype(rowA) === Ti ? copy(rowA) : convert(Vector{Ti}, rowA)
        return SparseMatrixCSC{T, Ti}(m, n, out_ptr, out_row, vals)
    end
    colptr = Vector{Ti}(undef, n + 1)
    colptr[1] = 1
    @inbounds for j in 1:n
        ka, ea = ptrA[j], ptrA[j + 1]
        kb, eb = ptrB[j], ptrB[j + 1]
        cnt = 0
        while ka < ea && kb < eb
            ra, rb = rowA[ka], rowB[kb]
            if ra < rb
                ka += 1
            elseif rb < ra
                kb += 1
            else
                ka += 1
                kb += 1
            end
            cnt += 1
        end
        cnt += (ea - ka) + (eb - kb)
        colptr[j + 1] = colptr[j] + cnt
    end
    nnz_out = colptr[n + 1] - 1
    rows = Vector{Ti}(undef, nnz_out)
    vals = Vector{T}(undef, nnz_out)
    p = 1
    @inbounds for j in 1:n
        ka, ea = ptrA[j], ptrA[j + 1]
        kb, eb = ptrB[j], ptrB[j + 1]
        while ka < ea && kb < eb
            ra, rb = rowA[ka], rowB[kb]
            if ra < rb
                rows[p] = ra
                vals[p] = convert(T, valA[ka])
                ka += 1
            elseif rb < ra
                rows[p] = rb
                vals[p] = -convert(T, valB[kb])
                kb += 1
            else
                rows[p] = ra
                vals[p] = convert(T, valA[ka]) - convert(T, valB[kb])
                ka += 1
                kb += 1
            end
            p += 1
        end
        while ka < ea
            rows[p] = rowA[ka]
            vals[p] = convert(T, valA[ka])
            ka += 1
            p += 1
        end
        while kb < eb
            rows[p] = rowB[kb]
            vals[p] = -convert(T, valB[kb])
            kb += 1
            p += 1
        end
    end
    return SparseMatrixCSC{T, Ti}(m, n, colptr, rows, vals)
end

function _lhl_assembled(J::SparseMatrixCSC{T, Ti}, m, γ) where {T, Ti}
    @boundscheck (size(J, 1) == size(J, 2) == length(m)) ||
        throw(DimensionMismatch("mass and Jacobian sizes differ"))
    n = size(J, 2)
    rows = rowvals(J)
    vals = nonzeros(J)
    all_stored = true
    @inbounds for j in 1:n
        d_j = convert(T, convert(T, m[j]) / γ)
        (!iszero(m[j]) || !iszero(d_j)) || continue
        cr = nzrange(J, j)
        pos = searchsortedfirst(@view(rows[cr]), j)
        if pos > length(cr) || rows[first(cr) + pos - 1] != j
            all_stored = false
            break
        end
    end
    if all_stored
        S = copy(J)
        svals = nonzeros(S)
        @inbounds for j in 1:n
            d_j = convert(T, convert(T, m[j]) / γ)
            iszero(d_j) && continue
            cr = nzrange(S, j)
            pos = searchsortedfirst(@view(rows[cr]), j)
            svals[first(cr) + pos - 1] -= d_j
        end
        return S
    end
    colptr = Vector{Ti}(undef, n + 1)
    colptr[1] = 1
    @inbounds for j in 1:n
        d_j = convert(T, convert(T, m[j]) / γ)
        need_diag = !iszero(m[j]) || !iszero(d_j)
        cr = nzrange(J, j)
        extra = 0
        if need_diag
            pos = searchsortedfirst(@view(rows[cr]), j)
            (pos > length(cr) || rows[first(cr) + pos - 1] != j) && (extra = 1)
        end
        colptr[j + 1] = colptr[j] + length(cr) + extra
    end
    nnz_out = colptr[n + 1] - 1
    new_rows = Vector{Ti}(undef, nnz_out)
    new_vals = Vector{T}(undef, nnz_out)
    p = 1
    @inbounds for j in 1:n
        d_j = convert(T, convert(T, m[j]) / γ)
        inserted = iszero(m[j]) && iszero(d_j)
        for k in nzrange(J, j)
            r = rows[k]
            if !inserted && r > j
                new_rows[p] = j
                new_vals[p] = -d_j
                p += 1
                inserted = true
            end
            new_rows[p] = r
            new_vals[p] = r == j ? vals[k] - d_j : vals[k]
            r == j && (inserted = true)
            p += 1
        end
        if !inserted
            new_rows[p] = j
            new_vals[p] = -d_j
            p += 1
        end
    end
    return SparseMatrixCSC{T, Ti}(n, n, colptr, new_rows, new_vals)
end

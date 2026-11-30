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
    nonzeros, rowvals, getcolptr, sparse, sprand, dropzeros!, nnz
using SciMLLogging: @SciMLMessage
using SpecializedDeepcopy: specialized_deepcopy

@static if Base.USE_GPL_LIBS
    using SparseArrays.UMFPACK: UMFPACK_OK, get_umfpack_control,
        JL_UMFPACK_PRL, JL_UMFPACK_DENSE_ROW, JL_UMFPACK_DENSE_COL,
        JL_UMFPACK_BLOCK_SIZE, JL_UMFPACK_ORDERING,
        JL_UMFPACK_FIXQ, JL_UMFPACK_AMD_DENSE, JL_UMFPACK_AGGRESSIVE,
        JL_UMFPACK_SINGLETONS, JL_UMFPACK_ALLOC_INIT,
        JL_UMFPACK_SYM_PIVOT_TOLERANCE, JL_UMFPACK_SCALE,
        JL_UMFPACK_FRONT_ALLOC_INIT, JL_UMFPACK_DROPTOL, JL_UMFPACK_IRSTEP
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

const _WrappedSparseMatrixCSC = Union{
    Adjoint{<:Number, <:AbstractSparseMatrixCSC}, Transpose{<:Number, <:AbstractSparseMatrixCSC},
}
LinearSolve._is_wrapped_sparse(::_WrappedSparseMatrixCSC) = true

function _wrapped_sparse_prototype(A::_WrappedSparseMatrixCSC)
    return SparseMatrixCSC{eltype(A), eltype(rowvals(parent(A)))}(ones(1, 1))
end

function _wrapped_sparse_uses_spqr(A::_WrappedSparseMatrixCSC)
    return Base.USE_GPL_LIBS && eltype(A) <: Union{BLASELTYPES, Float16, ComplexF16} &&
        eltype(rowvals(parent(A))) <: Union{Int32, Int64}
end

function _wrapped_sparse_qr(A::_WrappedSparseMatrixCSC, alg::QRFactorization; prototype = false)
    use_spqr = _wrapped_sparse_uses_spqr(A)
    if !use_spqr && !prototype && VERSION < v"1.11" && !alg.inplace
        # The out-of-place wrapper path on Julia 1.10 already uses generic QR.
        return qr(A, alg.pivot)
    end
    W = if prototype
        _wrapped_sparse_prototype(A)
    elseif use_spqr && !isempty(A) && is_underdetermined(A)
        # The QR of Aᴴ gives an orthogonal basis of the row space.
        SparseMatrixCSC(adjoint(A))
    else
        SparseMatrixCSC(A)
    end
    # The same qr call for the prototype tracks the stdlib's precision promotion.
    # qr! with an explicit pivot uses generic QR on the private CSC copy.
    use_spqr && !isempty(W) && return qr(W)
    F = qr!(float(W), alg.pivot)
    if !prototype && !isempty(W)
        n = min(size(F)...)
        dmin, dmax = extrema(abs(F.factors[i, i]) for i in 1:n)
        if !(dmax isa AbstractFloat && isfinite(dmax) && dmin > n * eps(typeof(dmax)) * dmax)
            throw(ArgumentError("generic wrapped sparse QR requires full numerical rank"))
        end
    end
    return F
end

function _check_wrapped_qr_dimensions(u, b, m, n)
    size(b, 1) == m && size(u) == (n, size(b)[2:end]...) ||
        throw(DimensionMismatch("incompatible wrapped sparse QR solve dimensions"))
    return nothing
end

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
        LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.KLUFactorization)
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
    function LinearSolve.init_cacheval(
            alg::LUFactorization, A::AbstractSparseArray{Float64, Int64}, b, u,
            Pl, Pr,
            maxiters::Int, abstol, reltol,
            verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
        )
        PREALLOCATED_UMFPACK
    end
    function LinearSolve.init_cacheval(
            alg::LUFactorization, A::AbstractSparseArray{T, Int64}, b, u,
            Pl, Pr,
            maxiters::Int, abstol, reltol,
            verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
        ) where {T <: UMFPACKELTYPES}
        if LinearSolve.is_cusparse(A)
            LinearSolve.cudss_loaded(A) ? ArrayInterface.lu_instance(A) : nothing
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
            LinearSolve.cudss_loaded(A) ? ArrayInterface.lu_instance(A) : nothing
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
        return LinearSolve.cudss_loaded(A) ? ArrayInterface.lu_instance(A) : nothing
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
        A = LinearSolve.reduce_operand!(cache.sparse_reduction, A)
        A = convert(AbstractMatrix, A)
        if cache.isfresh
            cacheval = LinearSolve.@get_cacheval(cache, :UMFPACKFactorization)
            if alg.reuse_symbolic
                # Caches the symbolic factorization: https://github.com/JuliaLang/julia/pull/33738
                if length(cacheval.nzval) != length(nonzeros(A)) || alg.check_pattern && pattern_changed(cacheval, A)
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
        else
            @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
            SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode = ReturnCode.Infeasible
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
    A = LinearSolve.reduce_operand!(cache.sparse_reduction, A)
    A = convert(AbstractMatrix, A)
    if cache.isfresh
        cacheval = LinearSolve.@get_cacheval(cache, :KLUFactorization)
        if alg.reuse_symbolic
            if length(cacheval.nzval) != length(nonzeros(A)) || alg.check_pattern && pattern_changed(cacheval, A)
                fact = KLU.klu(
                    LinearSolve.make_SparseMatrixCSC(A),
                    check = false
                )
            else
                fact = KLU.klu!(cacheval, nonzeros(A), check = false)
                # Refactorization fixes the old pivots, which can become unstable as A changes.
                if fact.common.status == KLU.KLU_SINGULAR ||
                        (fact.common.status == KLU.KLU_OK && KLU.rgrowth(fact) < sqrt(eps(Float64)))
                    KLU.klu_factor!(fact; check = false)
                end
            end
        else
            # New fact each time since the sparsity pattern can change
            # and thus it needs to reallocate. `check = false` matches the
            # `reuse_symbolic = true` branch and keeps singular matrices from
            # throwing `LinearAlgebra.SingularException`; the status check
            # below maps that to `ReturnCode.Infeasible` instead. Fixes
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
            # KLU can report `KLU_OK` on a numerically singular matrix (a
            # tiny-but-nonzero pivot, common when explicit stored zeros mask a
            # rank deficiency) yet produce non-finite output. Surface that as a
            # failure instead of a silent NaN `Success`, matching the default
            # solver's finiteness check.
            @SciMLMessage(
                "Solver produced non-finite values; matrix is likely singular",
                cache.verbose, :solver_failure
            )
            SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode = ReturnCode.Infeasible
            )
        end
    else
        @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
        SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing; retcode = ReturnCode.Infeasible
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
    A = LinearSolve.reduce_operand!(cache.sparse_reduction, A)
    A = convert(AbstractMatrix, A)
    if cache.isfresh
        # PureKLU occupies the default polyalgorithm's `:KLUFactorization` slot
        # (the default's KLU choice resolves to PureKLU), so it reads that field.
        cacheval = LinearSolve.@get_cacheval(cache, :KLUFactorization)
        if alg.reuse_symbolic
            if length(cacheval.nzval) != length(nonzeros(A)) ||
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
            # throwing; the status check below maps that to `ReturnCode.Infeasible`.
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
            # PureKLU (like SuiteSparse KLU) can report `KLU_OK` on a numerically
            # singular matrix (a tiny-but-nonzero pivot, common when explicit
            # stored zeros mask a rank deficiency) yet produce non-finite output.
            # Surface that as a failure instead of a silent NaN `Success`,
            # matching the default solver's finiteness check.
            @SciMLMessage(
                "Solver produced non-finite values; matrix is likely singular",
                cache.verbose, :solver_failure
            )
            SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode = ReturnCode.Infeasible
            )
        end
    else
        @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
        SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing; retcode = ReturnCode.Infeasible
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
    Aold = F.A
    return getcolptr(Aold) != getcolptr(A) || rowvals(Aold) != rowvals(A)
end

# `‖Ay - b‖ / (‖A‖₁‖y‖ + ‖b‖)`, reusing the factor-owned residual buffer so the check
# costs one sparse mat-vec and no allocation.
function _snlu_backward_error(F, y::AbstractVector, b::AbstractVector)
    r = F.ir_r
    LinearAlgebra.mul!(r, F.A, y)
    r .-= b
    denom = LinearAlgebra.opnorm(F.A, 1) * LinearAlgebra.norm(y) + LinearAlgebra.norm(b)
    return iszero(denom) ? zero(real(eltype(r))) : LinearAlgebra.norm(r) / denom
end

function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::SupernodalLUFactorization; kwargs...
    )
    A = cache.A
    A = LinearSolve.reduce_operand!(cache.sparse_reduction, A)
    A = convert(AbstractMatrix, A)
    reused = false
    As = SparseMatrixCSC(size(A)..., getcolptr(A), rowvals(A), nonzeros(A))
    if cache.isfresh
        cacheval = LinearSolve.@get_cacheval(cache, :SupernodalLUFactorization)
        if alg.reuse_symbolic && size(cacheval) == size(As) &&
                nnz(cacheval.A) == nnz(As) &&
                !(alg.check_pattern && pattern_changed(cacheval, As))
            # numeric-only refactorization: reuses the analysis, matching, and
            # all numeric storage (allocation-free)
            fact = SNLU.snlu!(cacheval, As)
            reused = true
        else
            # `check = false`: static pivoting never aborts — numerically
            # singular systems surface through the finiteness check below.
            fact = SNLU.snlu(
                As; ordering = alg.ordering, matching = alg.matching,
                eps_pivot = alg.eps_pivot, threaded = alg.threaded,
                dense_alg = alg.dense_alg, check = false
            )
        end
        cache.cacheval = fact
        cache.isfresh = false
    end
    F = LinearSolve.@get_cacheval(cache, :SupernodalLUFactorization)
    y = SNLU.solve!(cache.u, F, cache.b)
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
                As; ordering = alg.ordering, matching = alg.matching,
                eps_pivot = alg.eps_pivot, threaded = alg.threaded,
                dense_alg = alg.dense_alg, check = false
            )
            cache.cacheval = fact
            F = LinearSolve.@get_cacheval(cache, :SupernodalLUFactorization)
            y = SNLU.solve!(cache.u, F, cache.b)
        end
    end
    # Static pivoting never aborts: a numerically singular system factors with
    # perturbed pivots and produces a finite but meaningless solution. When
    # pivots were perturbed (rare), verify the residual (one sparse mat-vec)
    # so singularity surfaces as `Infeasible` instead of a silent `Success`.
    ok = all(isfinite, y)
    if ok && SNLU.nperturbed(F) > 0
        r = F.ir_r                      # factor-owned residual buffer
        LinearAlgebra.mul!(r, F.A, y)
        r .-= cache.b
        bn = LinearAlgebra.norm(cache.b)
        ok = LinearAlgebra.norm(r) <= 1.0e-6 * max(bn, floatmin(real(eltype(r))))
    end
    return if ok
        SciMLBase.build_linear_solution(
            alg, y, nothing, nothing; retcode = ReturnCode.Success
        )
    else
        @SciMLMessage(
            "Solver produced a non-finite or inaccurate solution; matrix is likely singular",
            cache.verbose, :solver_failure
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
    A = LinearSolve.reduce_operand!(cache.sparse_reduction, A)
    A = convert(AbstractMatrix, A)
    if cache.isfresh
        cacheval = LinearSolve.@get_cacheval(cache, :SparseColumnPivotedQRFactorization)
        Acsc = convert(SparseMatrixCSC, A)
        # Reuse the cached factorization's symbolic analysis + workspace when the
        # shape matches (it re-analyzes internally if the sparsity pattern changed);
        # otherwise factor fresh. The preallocated factorization has a different
        # shape, so the first real solve always factors fresh.
        fact = if alg.reuse_symbolic && cacheval isa SCPQR.SparseColumnPivotedQRFactorization &&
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
                SparseMatrixCSC{T, Int}, Symmetric{T, SparseMatrixCSC{T, Int}},
                Hermitian{T, SparseMatrixCSC{T, Int}},
            }, b, u,
            Pl, Pr,
            maxiters::Int, abstol, reltol,
            verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
        ) where {
            T <:
            BLASELTYPES,
        }
        cholesky(sparse(reshape([one(T)], 1, 1)))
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

    function LinearSolve._ldiv!(
            x, F::SparseArrays.SPQR.QRSparse, b,
            A::_WrappedSparseMatrixCSC, ::QRFactorization
        )
        if !is_underdetermined(A)
            if x isa StridedVecOrMat && b isa StridedVecOrMat && eltype(x) === eltype(b) === eltype(F)
                return _ldiv!(x, F, b)
            end
            y = _spqr_solve(F, b)
            return x isa SVector ? y : copyto!(x, y)
        end
        return _spqr_min_norm_ldiv!(x, F, b)
    end

    function _spqr_min_norm_ldiv!(x, F::SparseArrays.SPQR.QRSparse, b)
        x = x isa SVector ? Vector{eltype(x)}(undef, length(x)) : x
        rnk = LinearAlgebra.rank(F)
        iszero(rnk) && return fill!(x, zero(eltype(x)))

        # SPQR factors Aᴴ[prow, pcol] = Q*R. Keep only the first rnk
        # coordinates of Qᴴ*x[prow] to minimize the norm.
        rhs = isempty(F.pcol) ? Array(b) : Array(selectdim(b, 1, F.pcol))
        z = if rnk == size(F, 2)
            adjoint(UpperTriangular(F.R)) \ rhs
        else
            # The leading rows of R give a full-column-rank least-squares
            # problem for those coordinates when A is rank deficient.
            _spqr_solve(_spqr_reduced_qr(F, rnk), rhs)
        end
        work = zeros(eltype(z), size(x))
        copyto!(selectdim(work, 1, 1:rnk), z)
        LinearAlgebra.lmul!(F.Q, work)
        selectdim(x, 1, F.prow) .= work
        return x
    end

    function _spqr_solve(F::SparseArrays.SPQR.QRSparse, b)
        T = eltype(F)
        Tb = T <: Real && eltype(b) <: Complex ? Complex{T} : T
        return F \ Array{Tb}(b)
    end

    function _spqr_reduced_qr(F::SparseArrays.SPQR.QRSparse, rnk)
        return qr(SparseMatrixCSC(adjoint(F.R[1:rnk, :])); tol = 0.0)
    end

    function _wrapped_spqr_adjoint_solve(F::SparseArrays.SPQR.QRSparse, A, b)
        is_underdetermined(A) || return _spqr_adjoint_solve(F, b)
        # In the wide case F already represents Aᴴ. The reduced QR gives the
        # minimum-norm adjoint result when F has dependent columns.
        rnk = LinearAlgebra.rank(F)
        rnk == size(F, 2) && return _spqr_solve(F, b)
        iszero(rnk) && return zeros(eltype(b), size(A, 1), size(b)[2:end]...)
        T = promote_type(eltype(F), eltype(b))
        w = Array{T}(selectdim(b, 1, F.prow))
        LinearAlgebra.lmul!(adjoint(F.Q), w)
        y = _spqr_adjoint_solve(_spqr_reduced_qr(F, rnk), selectdim(w, 1, 1:rnk))
        return isempty(F.pcol) ? y : selectdim(y, 1, invperm(F.pcol))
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
end # @static if Base.USE_GPL_LIBS

function _qr_adjoint_solve(F, A::_WrappedSparseMatrixCSC, b)
    size(b, 1) == size(A, 2) || throw(DimensionMismatch("incompatible adjoint QR solve dimensions"))
    isempty(A) && return zeros(eltype(b), size(A, 1), size(b)[2:end]...)
    @static if Base.USE_GPL_LIBS
        F isa SparseArrays.SPQR.QRSparse && return _wrapped_spqr_adjoint_solve(F, A, b)
    end
    return adjoint(F) \ b
end

function _adjoint_factorization_solve(::QRFactorization, F, A::_WrappedSparseMatrixCSC, b)
    return _qr_adjoint_solve(F, A, b)
end

function _wrapped_qr_cachefactor(cache)
    alg = cache.alg
    alg isa QRFactorization && return cache.cacheval
    if alg isa DefaultLinearSolver
        if alg.alg === DefaultAlgorithmChoice.QRFactorization
            return cache.cacheval.QRFactorization
        elseif alg.alg === DefaultAlgorithmChoice.QRFactorizationPivoted
            return cache.cacheval.QRFactorizationPivoted
        end
    end
    return nothing
end

function _check_adjoint_solve_dimensions(cache, A::_WrappedSparseMatrixCSC)
    if _wrapped_qr_cachefactor(cache) !== nothing
        _check_wrapped_qr_dimensions(cache.u, cache.b, size(A, 2), size(A, 1))
    end
    return nothing
end

@static if Base.USE_GPL_LIBS
    function _public_adjoint_solve(cache, A::_WrappedSparseMatrixCSC)
        F = _wrapped_qr_cachefactor(cache)
        if F isa SparseArrays.SPQR.QRSparse && 0 < size(A, 2) < size(A, 1) &&
                LinearAlgebra.rank(F) < size(A, 2)
            # F factors A. Solve the adjoint system using all columns of the
            # retained rows of R, as in the forward solve of a wide wrapper.
            return _spqr_min_norm_ldiv!(similar(cache.u), F, cache.b)
        end
        return _adjoint_solve(cache, cache.b)
    end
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

function LinearSolve.defaultalg(
        A::AbstractSparseMatrixCSC{<:Union{Float64, ComplexF64}, Ti}, b,
        assump::OperatorAssumptions{Bool}
    ) where {Ti}
    klulike = LinearSolve.use_klulike_sparse_structure(A, b)
    return if assump.issq
        # Less structure → PureKLU; more structure → the supernodal LU.  Both
        # are pure Julia, so the sparse LU default does not depend on
        # Base.USE_GPL_LIBS.
        if klulike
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

# a 1x1 factor types the slot, as CHOLMOD rejects `A` in `init` when it isn't symmetric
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
        return cholesky(sparse(reshape([one(T)], 1, 1)))
    end
end

function LinearSolve.init_cacheval(
        alg::QRFactorization,
        A::_WrappedSparseMatrixCSC, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    return _wrapped_sparse_qr(A, alg; prototype = true)
end

# an unfactorized `LU` types the slot, as factorizing a wrapped sparse `A` here is O(n^3)
function LinearSolve.init_cacheval(
        alg::GenericLUFactorization,
        A::_WrappedSparseMatrixCSC, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    ipiv = Vector{LinearAlgebra.BlasInt}(undef, min(size(A)...))
    fact = LinearAlgebra.LU{eltype(A), typeof(A), typeof(ipiv)}(
        A, ipiv, zero(LinearAlgebra.BlasInt)
    )
    return _GenericLUFactorizationCache(fact, ipiv, nothing)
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
# In `auto` mode the reduction starts in union caching and switches to per-solve
# dropzeros if the union bloats past `NONPERSISTENT_ZERO_FRACTION` (the zeros turned out
# not to be persistent). `active` / `cache_union` are runtime fields (not types),
# so `init_sparse_reduction` returns a concrete type either way — type-stable.
mutable struct SparseReduction{Tv, Ti}
    active::Bool
    # `Auto` only: the activation decision is deferred until the first solve whose matrix
    # carries a nonzero. A cache is commonly initialized from a *prototype* — the intended
    # sparsity pattern with values not filled in yet (all zero) — which says nothing about
    # nonstructural zeros. Taking it at face value activates the reduction on an all-zero
    # mask, and the first real solve then bloats the union and degrades to per-solve
    # dropzeros for the rest of the run. Deciding on the first filled matrix sees real values.
    pending::Bool
    cache_union::Bool             # true: union caching; false: per-solve dropzeros
    auto::Bool                    # may switch union -> per-solve on bloat
    nstart_zeros::Int             # # stored entries zero on the starting matrix
    colptr::Vector{Ti}            # full stored pattern (reference, for validation)
    rowval::Vector{Ti}
    mask::Vector{Bool}            # over full nnz positions: kept (ever-nonzero)?
    keep::Vector{Int}             # kept positions into the full nzval (CSC order)
    reduced::SparseMatrixCSC{Tv, Ti}
    nanalyze::Int
    nrefactor::Int
    # Tracks whether the most recent per-solve dropzeros changed the structure
    # of `reduced` (i.e. nnz changed). Set to `false` after the first per-solve
    # dropzeros call so the first call never triggers a false "changed" signal.
    # Used by the DefaultLinearSolver to decide whether to invalidate cached
    # symbolic factorizations (Sparspak, KLU) whose symbolic reuse is only valid
    # when the matrix structure is stable across calls.
    reduced_nnz::Int
    structure_changed::Bool
end

function _persistent_reduced(
        A::AbstractSparseMatrixCSC{Tv, Ti}, colptr::Vector{Ti}, rowval, mask,
        nzval::AbstractVector{Tv}
    ) where {Ti, Tv}
    _, k = size(A)
    keep = Int[]
    rcolptr = Vector{Ti}(undef, k + 1)
    rrowval = Ti[]
    rnzval = Tv[]
    @inbounds for j in 1:k
        rcolptr[j] = length(rrowval) + 1
        for p in colptr[j]:(colptr[j + 1] - 1)
            if mask[p]
                push!(keep, p)
                push!(rrowval, rowval[p])
                push!(rnzval, nzval[p])
            end
        end
    end
    rcolptr[k + 1] = length(rrowval) + 1
    reduced = specialized_deepcopy(LinearSolve.make_SparseMatrixCSC(A))
    copyto!(getcolptr(reduced), rcolptr)
    resize!(rowvals(reduced), length(rrowval))
    copyto!(rowvals(reduced), rrowval)
    resize!(nonzeros(reduced), length(rnzval))
    copyto!(nonzeros(reduced), rnzval)
    return keep, reduced
end

function LinearSolve.init_sparse_reduction(
        A::AbstractSparseMatrixCSC{Tv, Ti}, assumptions
    ) where {Tv, Ti}
    nsz = LinearSolve.__nonstructural_zeros(assumptions)
    NZ = LinearSolve.NonstructuralZeros
    nz = nonzeros(A)
    auto = nsz == NZ.Auto
    # An all-zero starting matrix is a prototype whose values are not filled in yet: its zero
    # fraction carries no information, so defer the `Auto` decision to the first filled solve.
    pending = auto && !isempty(nz) && all(iszero, nz)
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
            reduced, 1, 0, nnz(reduced), false
        )
    else
        reduced = LinearSolve.make_SparseMatrixCSC(A)
        return SparseReduction{Tv, Ti}(
            false, pending, cache_union, auto, 0, colptr, rowval, Bool[], Int[], reduced,
            0, 0, 0, false
        )
    end
end

# Resolve a deferred `Auto` activation (see `SparseReduction.pending`) against the first
# matrix that carries values. A still-all-zero matrix remains uninformative, so keep waiting;
# there is nothing worth reducing in it either way.
function _resolve_pending!(red::SparseReduction, A)
    nz = nonzeros(A)
    (isempty(nz) || all(iszero, nz)) && return red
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
    red.reduced_nnz = nnz(red.reduced)
    # The operand handed to the factorization now has a different structure than the one the
    # cache was initialized with, so cached symbolic factorizations must be redone.
    red.structure_changed = true
    return red
end

function LinearSolve.reduce_operand!(red::SparseReduction, A)
    red.pending && _resolve_pending!(red, A)
    red.active || return A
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
        new_reduced = specialized_deepcopy(LinearSolve.make_SparseMatrixCSC(A))
        dropzeros!(new_reduced)
        new_nnz = nnz(new_reduced)
        # `pattern_changed` is load-bearing: a pattern change whose post-dropzeros nnz
        # happens to match the previous one is still a structure change to the consumers
        # of this flag.
        red.structure_changed = pattern_changed || new_nnz != red.reduced_nnz
        red.reduced_nnz = new_nnz
        red.reduced = new_reduced
        red.nrefactor += 1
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
        red.keep, red.reduced = _persistent_reduced(
            A, red.colptr, red.rowval, red.mask, nz
        )
        red.nanalyze += 1
        # The union only ever grows, so once it covers every stored entry no future matrix
        # can have anything dropped: the reduction is dead weight from here on. Deactivating
        # is safe rather than merely cheap — `reduced` currently equals the full pattern, so
        # the operand handed to the factorization keeps the same structure it just had.
        if length(red.keep) == length(red.mask)
            red.active = false
            red.structure_changed = false
            return A
        end
        # auto mode: if more than NONPERSISTENT_ZERO_FRACTION of the starting zeros
        # have activated, the zeros are not persistent — stop caching the union and
        # drop per solve instead (this matrix's own zeros only). `activated` is
        # `keep` minus the initial keep count (`length(mask) - nstart_zeros`).
        activated = length(red.keep) - (length(red.mask) - red.nstart_zeros)
        if red.auto && red.nstart_zeros > 0 &&
                activated > LinearSolve.NONPERSISTENT_ZERO_FRACTION * red.nstart_zeros
            red.cache_union = false
            red.reduced = specialized_deepcopy(LinearSolve.make_SparseMatrixCSC(A))
            dropzeros!(red.reduced)
            # First per-solve reduction after switching from union caching.
            # No "previous" per-solve result, so no structure change yet.
            red.reduced_nnz = nnz(red.reduced)
            red.structure_changed = false
        end
    else
        rnz = nonzeros(red.reduced)
        keep = red.keep
        @inbounds @simd for j in eachindex(keep)
            rnz[j] = nz[keep[j]]
        end
        red.nrefactor += 1
    end
    return red.reduced
end

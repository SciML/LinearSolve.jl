module LinearSolveSTRUMPACKExt

using LinearSolve: LinearSolve, LinearVerbosity, OperatorAssumptions
using SparseArrays: SparseArrays, AbstractSparseMatrixCSC, getcolptr, rowvals, nonzeros
using SciMLBase: SciMLBase, ReturnCode
using SciMLLogging: @SciMLMessage
using STRUMPACK_jll: libstrumpack
using Libdl: Libdl

const STRUMPACK_SUCCESS = Cint(0)
const STRUMPACK_MATRIX_NOT_SET = Cint(1)
const STRUMPACK_REORDERING_ERROR = Cint(2)
const STRUMPACK_ZERO_PIVOT = Cint(3)
const STRUMPACK_NO_CONVERGENCE = Cint(4)
const STRUMPACK_INACCURATE_INERTIA = Cint(5)

# The last `STRUMPACK_KRYLOV_SOLVER` that takes a matrix `b`: the Krylov methods follow it.
const STRUMPACK_REFINE = Cint(2)

const STRUMPACK_DOUBLE = Cint(1)
const STRUMPACK_MT = Cint(0)

struct STRUMPACKSparseSolver
    solver::Ptr{Cvoid}
    precision::Cint
    interface::Cint
end

const _libstrumpack = Ref{Union{Nothing, Ptr{Cvoid}}}(nothing)
const _options_lock = ReentrantLock()

function _load_libstrumpack()
    if libstrumpack isa AbstractString
        handle = Libdl.dlopen_e(libstrumpack)
        handle != C_NULL && return handle
    elseif libstrumpack isa Ptr
        libpath = try
            Libdl.dlpath(libstrumpack)
        catch
            nothing
        end
        if libpath !== nothing
            handle = Libdl.dlopen_e(libpath)
            handle != C_NULL && return handle
        end
    end

    for name in (
            "libstrumpack.so",
            "libstrumpack.so.8",
            "libstrumpack.so.7",
            "libstrumpack.dylib",
            "strumpack",
        )
        handle = Libdl.dlopen_e(name)
        handle != C_NULL && return handle
    end
    return nothing
end

function __init__()
    return _libstrumpack[] = _load_libstrumpack()
end

strumpack_isavailable() = _libstrumpack[] !== nothing

function _strumpack_fptr(name::Symbol)
    lib = _libstrumpack[]
    lib === nothing && error("STRUMPACK library is not loaded")
    return Libdl.dlsym(lib, name)
end

mutable struct STRUMPACKCache
    solver::Ref{STRUMPACKSparseSolver}
    rowptr::Vector{Int32}
    colind::Vector{Int32}
    nzval::Vector{Float64}
    option_storage::Vector{Vector{UInt8}}
    option_ptrs::Vector{Ptr{UInt8}}

    function STRUMPACKCache()
        cache = new(
            Ref(STRUMPACKSparseSolver(C_NULL, 0, 0)),
            Int32[],
            Int32[],
            Float64[],
            Vector{Vector{UInt8}}(),
            Ptr{UInt8}[]
        )
        finalizer(_strumpack_destroy!, cache)
        return cache
    end
end

function _strumpack_destroy!(cache::STRUMPACKCache)
    _libstrumpack[] === nothing && return
    cache.solver[].solver == C_NULL && return
    ccall(_strumpack_fptr(:STRUMPACK_destroy), Cvoid, (Ref{STRUMPACKSparseSolver},), cache.solver)
    cache.solver[] = STRUMPACKSparseSolver(C_NULL, 0, 0)
    return
end

function _set_runtime_options!(cache::STRUMPACKCache, alg::LinearSolve.STRUMPACKFactorization)
    empty!(cache.option_storage)
    empty!(cache.option_ptrs)

    # STRUMPACK parses the options as a command line: the first entry is the program name.
    for opt in ["LinearSolve"; alg.options]
        bytes = Vector{UInt8}(codeunits(opt))
        push!(bytes, 0x00)
        push!(cache.option_storage, bytes)
        push!(cache.option_ptrs, pointer(bytes))
    end

    return
end

function _ensure_initialized!(cache::STRUMPACKCache, alg::LinearSolve.STRUMPACKFactorization)
    cache.solver[].solver != C_NULL && return
    _set_runtime_options!(cache, alg)

    argc = Cint(length(cache.option_ptrs))
    argv = isempty(cache.option_ptrs) ? Ptr{Ptr{UInt8}}(C_NULL) : Ptr{Ptr{UInt8}}(pointer(cache.option_ptrs))

    ccall(
        _strumpack_fptr(:STRUMPACK_init_mt),
        Cvoid,
        (Ref{STRUMPACKSparseSolver}, Cint, Cint, Cint, Ptr{Ptr{UInt8}}, Cint),
        cache.solver,
        STRUMPACK_DOUBLE,
        STRUMPACK_MT,
        argc,
        argv,
        Cint(0)
    )
    # `STRUMPACK_init_mt` only stores the options.
    lock(_options_lock) do
        ccall(
            _strumpack_fptr(:STRUMPACK_set_from_options),
            Cvoid,
            (STRUMPACKSparseSolver,),
            cache.solver[]
        )
    end
    return
end

# The value of one of STRUMPACK's option getters: an integer or enum, such as
# `:STRUMPACK_maxit`, or a tolerance, such as `:STRUMPACK_rel_tol`.
function _strumpack_option(cache::STRUMPACKCache, getter::Symbol)
    return ccall(_strumpack_fptr(getter), Cint, (STRUMPACKSparseSolver,), cache.solver[])
end
function _strumpack_tolerance(cache::STRUMPACKCache, getter::Symbol)
    return ccall(_strumpack_fptr(getter), Cdouble, (STRUMPACKSparseSolver,), cache.solver[])
end

function _csc_to_csr_0based(A::AbstractSparseMatrixCSC)
    n = size(A, 1)
    colptr = getcolptr(A)
    rowval = rowvals(A)
    vals = nonzeros(A)

    nnz = length(vals)
    rowptr = zeros(Int32, n + 1)

    @inbounds for idx in eachindex(rowval)
        rowptr[Int(rowval[idx]) + 1] += 1
    end

    @inbounds for i in 1:n
        rowptr[i + 1] += rowptr[i]
    end

    nextidx = copy(rowptr)
    colind = Vector{Int32}(undef, nnz)
    outvals = Vector{Float64}(undef, nnz)

    @inbounds for j in 1:size(A, 2)
        for p in colptr[j]:(colptr[j + 1] - 1)
            row = Int(rowval[p])
            pos = Int(nextidx[row] + 1)
            nextidx[row] += 1
            colind[pos] = Int32(j - 1)
            outvals[pos] = Float64(vals[p])
        end
    end

    return rowptr, colind, outvals
end

# `b` and `u` are caller-owned. Assigning `cache.b` does not resize `cache.u`, and
# `STRUMPACK_matsolve` writes one column per right-hand side with no destination count.
function _strumpack_rhs_counts(A, b, u)
    n, m = size(A)
    brows, bcols = size(b, 1), size(b, 2)
    urows, ucols = size(u, 1), size(u, 2)
    if brows != n || urows != m || bcols != ucols
        throw(
            DimensionMismatch(
                "STRUMPACKFactorization expected `b` with $n rows and `u` with $m rows and the same number of columns, got size(b) = $(size(b)) and size(u) = $(size(u))"
            )
        )
    end
    return bcols, brows, urows
end

function _retcode_from_strumpack(info::Cint)
    return if info == STRUMPACK_SUCCESS
        ReturnCode.Success
    elseif info == STRUMPACK_ZERO_PIVOT
        ReturnCode.Infeasible
    elseif info == STRUMPACK_NO_CONVERGENCE
        ReturnCode.ConvergenceFailure
    elseif info == STRUMPACK_INACCURATE_INERTIA
        ReturnCode.Unstable
    elseif info == STRUMPACK_MATRIX_NOT_SET || info == STRUMPACK_REORDERING_ERROR
        ReturnCode.Failure
    else
        ReturnCode.Failure
    end
end

function LinearSolve.init_cacheval(
        ::LinearSolve.STRUMPACKFactorization,
        A::AbstractSparseMatrixCSC{<:AbstractFloat}, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return STRUMPACKCache()
end

function LinearSolve.init_cacheval(
        ::LinearSolve.STRUMPACKFactorization,
        A, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

function SciMLBase.solve!(
        cache::LinearSolve.LinearCache,
        alg::LinearSolve.STRUMPACKFactorization;
        kwargs...
    )
    if _libstrumpack[] === nothing
        error("STRUMPACKFactorization requires `using SparseArrays` and loading `STRUMPACK_jll` (for example `import STRUMPACK_jll`)")
    end

    A = convert(AbstractMatrix, cache.A)
    if !(A isa AbstractSparseMatrixCSC)
        error("STRUMPACKFactorization currently supports only sparse CSC matrices")
    end
    size(A, 1) == size(A, 2) || error("STRUMPACKFactorization requires a square matrix")

    scache = LinearSolve.@get_cacheval(cache, :STRUMPACKFactorization)
    if scache === nothing
        error("STRUMPACKFactorization currently supports `AbstractSparseMatrixCSC{<:AbstractFloat}`")
    end

    _ensure_initialized!(scache, alg)

    nrhs, ldb, ldx = _strumpack_rhs_counts(A, cache.b, cache.u)

    if nrhs > 1 && _strumpack_option(scache, :STRUMPACK_Krylov_solver) > STRUMPACK_REFINE
        throw(
            ArgumentError(
                "STRUMPACK's Krylov solvers take a single right-hand side. For a batched " *
                    "(matrix) `b`, set `--sp_Krylov_solver` to `auto`, `direct` or " *
                    "`refinement`, or solve column-by-column."
            )
        )
    end

    if cache.isfresh
        scache.rowptr, scache.colind, scache.nzval = _csc_to_csr_0based(A)
        nref = Ref{Cint}(Cint(size(A, 1)))
        ccall(
            _strumpack_fptr(:STRUMPACK_set_csr_matrix),
            Cvoid,
            (STRUMPACKSparseSolver, Ref{Cint}, Ref{Cint}, Ref{Cint}, Ref{Cdouble}, Cint),
            scache.solver[],
            nref,
            scache.rowptr,
            scache.colind,
            scache.nzval,
            Cint(0)
        )

        info = ccall(_strumpack_fptr(:STRUMPACK_factor), Cint, (STRUMPACKSparseSolver,), scache.solver[])
        if info != STRUMPACK_SUCCESS
            @SciMLMessage(
                "STRUMPACK factorization failed (code $(Int(info)))",
                cache.verbose,
                :solver_failure
            )
            cache.isfresh = false
            return SciMLBase.build_linear_solution(
                alg,
                cache.u,
                nothing,
                nothing;
                retcode = _retcode_from_strumpack(info)
            )
        end
        cache.isfresh = false
    end

    bvec = Float64.(cache.b)
    xvec = Float64.(cache.u)

    # `STRUMPACK_solve` takes a single right-hand side.
    info = ccall(
        _strumpack_fptr(:STRUMPACK_matsolve),
        Cint,
        (STRUMPACKSparseSolver, Cint, Ref{Cdouble}, Cint, Ref{Cdouble}, Cint, Cint),
        scache.solver[],
        nrhs,
        bvec,
        ldb,
        xvec,
        ldx,
        Cint(alg.use_initial_guess)
    )

    if info != STRUMPACK_SUCCESS
        @SciMLMessage(
            "STRUMPACK solve failed (code $(Int(info)))",
            cache.verbose,
            :solver_failure
        )
        return SciMLBase.build_linear_solution(
            alg,
            cache.u,
            nothing,
            nothing;
            retcode = _retcode_from_strumpack(info)
        )
    end

    copyto!(cache.u, xvec)
    return SciMLBase.build_linear_solution(
        alg,
        cache.u,
        nothing,
        nothing;
        retcode = ReturnCode.Success
    )
end

end

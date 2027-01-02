module LinearSolveParUExt

using LinearSolve
using LinearSolve: LinearVerbosity, OperatorAssumptions
using SparseArrays
using SparseArrays: AbstractSparseMatrixCSC, nonzeros, rowvals, getcolptr
import LinearAlgebra
import SciMLBase
import SciMLBase: ReturnCode
using SciMLLogging: @SciMLMessage
import ParU_jll

const libparu = ParU_jll.libparu
const KLU = LinearSolve.KLU

# ParU return codes  (ParU_Info enum, see ParU.h)
const PARU_SUCCESS = Int32(0)
const PARU_OUT_OF_MEMORY = Int32(-1)
const PARU_INVALID = Int32(-2)
const PARU_SINGULAR = Int32(-3)
const PARU_TOO_LARGE = Int32(-4)

#-------------------------------------------------------------------------------
# ParU's memory stays off Julia's GC accounting.
#
# ParU allocates through SuiteSparse's process-wide allocator, from its OpenMP worker
# threads as well as the calling thread. SparseArrays points that allocator at Julia's
# counted `jl_malloc`/`jl_free` on its first UMFPACK or CHOLMOD call. Julia versions without
# JuliaLang/julia#64856 do not count a `jl_malloc` made on a thread Julia does not know, but
# do count the `jl_free` that later releases the block on a Julia thread. Each factorization
# then lowers the collector's heap size by the memory ParU's workers allocated. Once it falls
# below zero it wraps around, and every allocation in the process runs a full collection
# (SciML/LinearSolve.jl#1142).
#
# So every ParU call that can allocate or free runs with SuiteSparse on plain libc
# `malloc`/`free`, including the frees in the finalizer, and no ParU memory is ever counted.
# The bodies of these regions make ccalls only: a Julia allocation inside one could run a
# collection, and its finalizers would release other libraries' counted SuiteSparse memory
# through the uncounted `free`. The allocator is process-wide: a UMFPACK, KLU or CHOLMOD
# call on another Julia thread during a ParU call also allocates through plain `malloc`, and
# the counted `jl_free` that later releases that block lowers the heap size in the same way.
# Running ParU concurrently with another SuiteSparse solver can therefore still drift it.
#-------------------------------------------------------------------------------

# Concurrent ParU calls share one switch: the first to enter saves the allocator and the
# last to leave restores it. `SpinLock` also keeps finalizers from running while it is held.
const ALLOCATOR_LOCK = Threads.SpinLock()
const UNCOUNTED_DEPTH = Ref(0)
const SAVED_ALLOCATOR = Ref((C_NULL, C_NULL, C_NULL, C_NULL))

function _enter_uncounted_allocator()
    lock(ALLOCATOR_LOCK)
    if UNCOUNTED_DEPTH[] == 0
        SAVED_ALLOCATOR[] = (
            KLU.SuiteSparse_config_malloc_func_get(),
            KLU.SuiteSparse_config_calloc_func_get(),
            KLU.SuiteSparse_config_realloc_func_get(),
            KLU.SuiteSparse_config_free_func_get(),
        )
        KLU.SuiteSparse_config_malloc_func_set(cglobal(:malloc))
        KLU.SuiteSparse_config_calloc_func_set(cglobal(:calloc))
        KLU.SuiteSparse_config_realloc_func_set(cglobal(:realloc))
        KLU.SuiteSparse_config_free_func_set(cglobal(:free))
    end
    UNCOUNTED_DEPTH[] += 1
    unlock(ALLOCATOR_LOCK)
    return nothing
end

function _leave_uncounted_allocator()
    lock(ALLOCATOR_LOCK)
    UNCOUNTED_DEPTH[] -= 1
    if UNCOUNTED_DEPTH[] == 0
        malloc_func, calloc_func, realloc_func, free_func = SAVED_ALLOCATOR[]
        KLU.SuiteSparse_config_malloc_func_set(malloc_func)
        KLU.SuiteSparse_config_calloc_func_set(calloc_func)
        KLU.SuiteSparse_config_realloc_func_set(realloc_func)
        KLU.SuiteSparse_config_free_func_set(free_func)
    end
    unlock(ALLOCATOR_LOCK)
    return nothing
end

function _with_uncounted_suitesparse_allocator(f)
    _enter_uncounted_allocator()
    return try
        f()
    finally
        _leave_uncounted_allocator()
    end
end

#-------------------------------------------------------------------------------
# ParUCache — holds the symbolic and numeric factorization objects plus the
# ParU control struct.  A finalizer ensures the ParU memory is freed.
#-------------------------------------------------------------------------------

mutable struct ParUCache
    sym::Ptr{Cvoid}       # ParU_C_Symbolic  (opaque C pointer, freed by ParU)
    num::Ptr{Cvoid}       # ParU_C_Numeric   (opaque C pointer, freed by ParU)
    control::Ptr{Cvoid}   # ParU_C_Control   (opaque C pointer, freed by ParU)
    # Stored sparsity pattern (1-based) for reuse-symbolic checks
    colptr::Vector{Int64}
    rowval::Vector{Int64}
    nnz::Int
    # Status of the most recent numeric factorization (mirrors PARU_* constants).
    # Checked before attempting to solve so that a null `num` pointer is never
    # passed to ParU after a failed factorization.
    last_factorize_info::Int32
    # Reusable column-major input/output buffers.
    b_vec::Vector{Float64}
    x_vec::Vector{Float64}

    function ParUCache()
        @static if !Base.USE_GPL_LIBS
            error(
                "ParUFactorization requires GPL libraries (CHOLMOD/UMFPACK). " *
                    "Rebuild Julia with USE_GPL_LIBS=1"
            )
        end
        ctrl_ref = Ref{Ptr{Cvoid}}(C_NULL)
        info = _with_uncounted_suitesparse_allocator() do
            ccall((:ParU_C_InitControl, libparu), Int32, (Ref{Ptr{Cvoid}},), ctrl_ref)
        end
        if info != PARU_SUCCESS
            error("ParU_C_InitControl failed with code $info")
        end
        cache = new(C_NULL, C_NULL, ctrl_ref[], Int64[], Int64[], 0, PARU_INVALID, Float64[], Float64[])
        finalizer(_paru_free_cache!, cache)
        return cache
    end
end

function _paru_free_cache!(cache::ParUCache)
    cache.control == C_NULL && return
    num_ref = Ref(cache.num)
    sym_ref = Ref(cache.sym)
    ctrl_ref = Ref(cache.control)
    _with_uncounted_suitesparse_allocator() do
        _paru_free_numeric!(num_ref, ctrl_ref[])
        _paru_free_symbolic!(sym_ref, ctrl_ref[])
        ccall((:ParU_C_FreeControl, libparu), Int32, (Ref{Ptr{Cvoid}},), ctrl_ref)
    end
    cache.num = C_NULL
    cache.sym = C_NULL
    cache.control = C_NULL
    return
end

function _paru_free_numeric!(num_ref, ctrl)
    num_ref[] == C_NULL && return
    ccall(
        (:ParU_C_FreeNumeric, libparu), Int32,
        (Ref{Ptr{Cvoid}}, Ptr{Cvoid}), num_ref, ctrl
    )
    num_ref[] = C_NULL
    return
end

function _paru_free_symbolic!(sym_ref, ctrl)
    sym_ref[] == C_NULL && return
    ccall(
        (:ParU_C_FreeSymbolic, libparu), Int32,
        (Ref{Ptr{Cvoid}}, Ptr{Cvoid}), sym_ref, ctrl
    )
    sym_ref[] = C_NULL
    return
end

#-------------------------------------------------------------------------------
# The matrix ParU reads, as a `cholmod_sparse` header over Julia-owned arrays, so
# that handing ParU a matrix allocates nothing inside SuiteSparse.
#-------------------------------------------------------------------------------

# C layout of CHOLMOD's `cholmod_sparse` (CHOLMOD 5, SuiteSparse 7).
struct CholmodSparse
    nrow::Csize_t
    ncol::Csize_t
    nzmax::Csize_t
    p::Ptr{Int64}
    i::Ptr{Int64}
    nz::Ptr{Cvoid}
    x::Ptr{Float64}
    z::Ptr{Cvoid}
    stype::Cint
    itype::Cint
    xtype::Cint
    dtype::Cint
    sorted::Cint
    packed::Cint
end

const CHOLMOD_LONG = Cint(2)
const CHOLMOD_REAL = Cint(1)
const CHOLMOD_DOUBLE = Cint(0)

# 0-based column pointers and row indices with the values, plus a header pointing at
# them. Keep the whole struct alive (`GC.@preserve`) while ParU reads the header.
struct ParUMatrix
    colptr::Vector{Int64}
    rowval::Vector{Int64}
    nzval::Vector{Float64}
    header::Base.RefValue{CholmodSparse}
end

function ParUMatrix(A::AbstractSparseMatrixCSC)
    colptr = Int64[p - 1 for p in getcolptr(A)]
    rowval = Int64[i - 1 for i in rowvals(A)]
    nzval = Vector{Float64}(nonzeros(A))
    # stype = 0: ParU takes the general unsymmetric matrix, both triangles stored.
    header = Ref(
        CholmodSparse(
            size(A, 1), size(A, 2), length(nzval),
            pointer(colptr), pointer(rowval), C_NULL, pointer(nzval), C_NULL,
            Cint(0), CHOLMOD_LONG, CHOLMOD_REAL, CHOLMOD_DOUBLE, Cint(1), Cint(1)
        )
    )
    return ParUMatrix(colptr, rowval, nzval, header)
end

#-------------------------------------------------------------------------------
# Helpers for symbolic reuse: store and compare sparsity patterns
#-------------------------------------------------------------------------------

function _pattern_changed(cache::ParUCache, A::AbstractSparseMatrixCSC)
    cp = getcolptr(A)
    rv = rowvals(A)
    length(cache.colptr) == length(cp) && length(cache.rowval) == length(rv) || return true
    @inbounds for i in eachindex(cp)
        cache.colptr[i] == Int64(cp[i]) || return true
    end
    @inbounds for i in eachindex(rv)
        cache.rowval[i] == Int64(rv[i]) || return true
    end
    return false
end

function _store_pattern!(cache::ParUCache, A::AbstractSparseMatrixCSC)
    cache.colptr = Int64.(getcolptr(A))
    cache.rowval = Int64.(rowvals(A))
    return cache.nnz = length(nonzeros(A))
end

#-------------------------------------------------------------------------------
# init_cacheval
#-------------------------------------------------------------------------------

function LinearSolve.init_cacheval(
        alg::LinearSolve.ParUFactorization,
        A::AbstractSparseMatrixCSC{<:AbstractFloat}, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return ParUCache()
end

# Generic fallback for type mismatches
function LinearSolve.init_cacheval(
        alg::LinearSolve.ParUFactorization, A, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return nothing
end

#-------------------------------------------------------------------------------
# SciMLBase.solve!
#-------------------------------------------------------------------------------

# Free the stale numeric factorization, redo the symbolic analysis if asked, and factorize.
# Returns the ParU status and whether it came from the symbolic analysis.
function _paru_factorize!(M::ParUMatrix, sym_ref, num_ref, ctrl, do_symbolic::Bool)
    _paru_free_numeric!(num_ref, ctrl)
    if do_symbolic
        _paru_free_symbolic!(sym_ref, ctrl)
        info = ccall(
            (:ParU_C_Analyze, libparu), Int32,
            (Ref{CholmodSparse}, Ref{Ptr{Cvoid}}, Ptr{Cvoid}),
            M.header, sym_ref, ctrl
        )
        info == PARU_SUCCESS || return (info, true)
    end
    info = ccall(
        (:ParU_C_Factorize, libparu), Int32,
        (Ref{CholmodSparse}, Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Ptr{Cvoid}),
        M.header, sym_ref[], num_ref, ctrl
    )
    return (info, false)
end

function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::LinearSolve.ParUFactorization;
        kwargs...
    )
    A = cache.A
    A = convert(AbstractMatrix, A)

    paru_cache = LinearSolve.@get_cacheval(cache, :ParUFactorization)

    if paru_cache === nothing
        error(
            "ParUFactorization currently only supports sparse Float64 matrices " *
                "(AbstractSparseMatrixCSC{<:AbstractFloat})"
        )
    end

    b = cache.b
    if b isa AbstractMatrix
        rows = size(b, 1)
        expected_rows = size(A, 1)
        rows == expected_rows || throw(
            DimensionMismatch(lazy"ParU matrix RHS has $rows rows, expected $expected_rows")
        )
    end

    ctrl = paru_cache.control

    if cache.isfresh
        # Decide whether we need a fresh symbolic analysis
        do_symbolic = (
            !alg.reuse_symbolic ||
                paru_cache.sym == C_NULL ||
                length(nonzeros(A)) != paru_cache.nnz ||
                _pattern_changed(paru_cache, A)
        )

        M = ParUMatrix(A)
        sym_ref = Ref(paru_cache.sym)
        num_ref = Ref(paru_cache.num)
        info, in_analysis = GC.@preserve M _with_uncounted_suitesparse_allocator() do
            _paru_factorize!(M, sym_ref, num_ref, ctrl, do_symbolic)
        end
        paru_cache.sym = sym_ref[]
        paru_cache.num = num_ref[]

        if in_analysis
            @SciMLMessage(
                "ParU symbolic analysis failed (code $info)",
                cache.verbose, :solver_failure
            )
            paru_cache.last_factorize_info = info
            cache.isfresh = false
            return SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode = ReturnCode.Failure
            )
        end
        do_symbolic && _store_pattern!(paru_cache, A)

        if info == PARU_SINGULAR
            @SciMLMessage(
                "ParU factorization: matrix is numerically singular",
                cache.verbose, :solver_failure
            )
            paru_cache.last_factorize_info = PARU_SINGULAR
            cache.isfresh = false
            return SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode = ReturnCode.Singular
            )
        elseif info != PARU_SUCCESS
            @SciMLMessage(
                "ParU numeric factorization failed (code $info)",
                cache.verbose, :solver_failure
            )
            paru_cache.last_factorize_info = info
            cache.isfresh = false
            return SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode = ReturnCode.Failure
            )
        end
        paru_cache.last_factorize_info = PARU_SUCCESS
        cache.isfresh = false
    end

    # --- Solve Ax = b ---
    # Guard against null numeric pointer from a prior failed factorization.
    if paru_cache.last_factorize_info == PARU_SINGULAR
        @SciMLMessage(
            "ParU: cannot solve — prior factorization detected a singular matrix",
            cache.verbose, :solver_failure
        )
        return SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing; retcode = ReturnCode.Singular
        )
    elseif paru_cache.last_factorize_info != PARU_SUCCESS
        @SciMLMessage(
            "ParU: cannot solve — prior factorization failed (code $(paru_cache.last_factorize_info))",
            cache.verbose, :solver_failure
        )
        return SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing; retcode = ReturnCode.Failure
        )
    end

    nrhs = b isa AbstractMatrix ? Int64(size(b, 2)) : Int64(1)
    b_vec = paru_cache.b_vec
    x_vec = paru_cache.x_vec
    nb = length(b)
    if length(b_vec) != nb
        resize!(b_vec, nb)
        resize!(x_vec, nb)
    end
    copyto!(b_vec, b)
    sym = paru_cache.sym
    num = paru_cache.num
    info = if nrhs == 0
        PARU_SUCCESS
    elseif b isa AbstractMatrix
        _with_uncounted_suitesparse_allocator() do
            return ccall(
                (:ParU_C_Solve_AXB, libparu), Int32,
                (Ptr{Cvoid}, Ptr{Cvoid}, Int64, Ptr{Float64}, Ptr{Float64}, Ptr{Cvoid}),
                sym, num, nrhs, b_vec, x_vec, ctrl
            )
        end
    else
        _with_uncounted_suitesparse_allocator() do
            return ccall(
                (:ParU_C_Solve_Axb, libparu), Int32,
                (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}, Ptr{Cvoid}),
                sym, num, b_vec, x_vec, ctrl
            )
        end
    end
    if info != PARU_SUCCESS
        @SciMLMessage("ParU solve failed (code $info)", cache.verbose, :solver_failure)
        return SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing; retcode = ReturnCode.Failure
        )
    end

    u = cache.u
    if u isa AbstractMatrix && b isa AbstractMatrix
        dims = size(b)
        if size(u) != dims
            dest = similar(u, dims)
            dest isa typeof(u) || throw(DimensionMismatch("cannot resize the solution buffer"))
            cache.u = dest
            u = dest
        end
    end
    copyto!(u, x_vec)
    return SciMLBase.build_linear_solution(
        alg, u, nothing, nothing; retcode = ReturnCode.Success
    )
end

end # module LinearSolveParUExt

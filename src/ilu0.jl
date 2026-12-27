# Pure-Julia, MIT-licensed ILU(0) sparse preconditioner.
#
# Architecture chosen by head-to-head benchmarking (see PR for full tables):
#   - Split strictly-lower CSC (L) and strictly-upper CSC (U) plus reciprocal
#     diagonal `inv_diag[j] = inv(U[j, j])`. Splitting L and U eliminates
#     branching and cache-line waste in `ldiv!`; storing `inv_diag` replaces
#     per-column division with multiplication. On our benchmark suite this
#     beats packed CSC and CSR-U/CSR-LU in `ldiv!` (1.4x-1.6x faster than the
#     packed OrdinaryDiffEq baseline and 1.9x-2.4x faster than ILUZero.jl).
#   - Fused first factorization that populates `l_rowval`/`u_rowval`, builds a
#     flat per-column update schedule, and computes the numeric factors in one
#     pass. On warm `ilu0!` calls:
#       * Sorted inputs use branch-free contiguous slice copies into `u_nzval`
#         and `l_nzval` with `ujj` held in a register.
#       * Patterns with no off-diagonal updates (1D tridiag, 2D 5-pt, 3D 7-pt,
#         2D advection-diffusion) execute pure diagonal `muladd` updates, with
#         a branch-free specialization when every upper entry hits the diagonal.
#       * Patterns with off-diagonal updates (2D 9-pt, reaction networks) use
#         flattened per-column `U`-update and `L`-update lists to avoid empty
#         inner-loop overhead.
#       * If off-diagonal updates exceed `cap_factor * (nnz + n)` (dense hub
#         columns), the schedule is skipped in favor of a reusable dense
#         accumulator `w`. Because every entry read from `w` in column `j` is
#         freshly overwritten at the start of column `j`, `w` never needs to be
#         cleared between columns.
#   - Finiteness checks are hoisted out of the innermost update loops: each
#     column checks `iszero(ujj) || !isfinite(ujj) || !isfinite(inv_ujj)`, and
#     a linear scan at the end verifies all off-diagonal factor entries are
#     finite.
#   - Unsorted CSC columns are handled via a column-local permutation built once
#     at symbolic analysis time without mutating the input matrix.

const _ILU0_SCHEDULE_CAP_FACTOR = 16

"""
    ILU0Preconditioner{Tv, Ti <: Integer}

Reusable zero-fill incomplete LU (ILU(0)) preconditioner ``P = L U`` with unit
lower-triangular ``L`` and upper-triangular ``U``, storing strictly lower and
strictly upper factors in split CSC arrays alongside reciprocal diagonals
`inv_diag[j] = inv(U[j, j])`.

Construct with [`ilu0`](@ref) and refactorize in place with zero allocations on
a matching sparsity pattern with [`ilu0!`](@ref). For iterative solvers such as
[`KrylovJL_GMRES`](@ref), prefer [`ILU0Precs`](@ref).

# Interface

  - `Base.size(P)` and `Base.size(P, d)`
  - `Base.eltype(P)` and `Base.eltype(typeof(P))`
  - `LinearAlgebra.issuccess(P)`: `false` if factorization broke down (missing
    unshifted diagonal, zero pivot, or non-finite value)
  - `SparseArrays.nnz(P)`: structural nonzeros in the factorization
  - `LinearAlgebra.ldiv!(y, P, x)` (aliasing-safe for `y === x` and `y !== x`,
    zero-allocation), `LinearAlgebra.ldiv!(P, x)`, `P \\ x` (vectors and matrices)

When `issuccess(P)` is `false`, `ldiv!` acts cleanly as the identity operator
so Krylov iterations are never poisoned with `NaN` or `Inf`.
"""
mutable struct ILU0Preconditioner{Tv, Ti <: Integer}
    n::Int
    l_colptr::Vector{Int}
    l_rowval::Vector{Int}
    l_nzval::Vector{Tv}
    u_colptr::Vector{Int}
    u_rowval::Vector{Int}
    u_nzval::Vector{Tv}
    inv_diag::Vector{Tv}
    # Source pattern metadata (Ti matches the source SparseMatrixCSC index type)
    src_colptr::Vector{Ti}
    src_rowval::Vector{Ti}
    src_diag::Vector{Int}
    src_sorted::Bool
    # Non-empty only when `!src_sorted`: maps source position `p` to
    #   dst > 0 => u_nzval[dst], dst < 0 => l_nzval[-dst], dst == 0 => diagonal.
    src_map::Vector{Int}
    # Column indices missing from the source pattern (non-empty only when the
    # source lacked one or more structural diagonals).
    missing_diag_cols::Vector{Int}
    inserted_diag::Bool
    has_full_diag::Bool
    # Flat per-column update schedule
    use_schedule::Bool
    has_offdiag::Bool
    diag_full::Bool
    upd_diag_l::Vector{Int}
    col_uu_ptr::Vector{Int}
    uu_u::Vector{Int}
    uu_l::Vector{Int}
    uu_dst::Vector{Int}
    col_ul_ptr::Vector{Int}
    ul_u::Vector{Int}
    ul_l::Vector{Int}
    ul_dst::Vector{Int}
    # Fallback accumulator when schedule exceeds cap
    w::Vector{Tv}
    valid::Bool
end

Base.size(P::ILU0Preconditioner) = (P.n, P.n)
function Base.size(P::ILU0Preconditioner, d::Integer)
    d < 1 && throw(BoundsError(P, d))
    return d <= 2 ? P.n : 1
end
Base.eltype(::Type{<:ILU0Preconditioner{Tv}}) where {Tv} = Tv
Base.eltype(P::ILU0Preconditioner) = eltype(typeof(P))
LinearAlgebra.issuccess(P::ILU0Preconditioner) = P.valid
function SparseArrays.nnz(P::ILU0Preconditioner)
    ndiag = P.has_full_diag ? P.n : P.n - length(P.missing_diag_cols)
    return length(P.l_rowval) + length(P.u_rowval) + ndiag
end

function _empty_ilu0(::Type{Tv}, ::Type{Ti}; n::Int = 0, valid::Bool = false) where {Tv, Ti <: Integer}
    return ILU0Preconditioner{Tv, Ti}(
        n, Int[1], Int[], Tv[], Int[1], Int[], Tv[], Tv[],
        Ti[one(Ti)], Ti[], Int[], true, Int[], Int[], false, valid,
        true, false, true, Int[], Int[1], Int[], Int[], Int[],
        Int[1], Int[], Int[], Int[], Tv[], valid
    )
end

@inline _ilu0_val(::Type{Tv}, x::Tv) where {Tv} = x
@inline _ilu0_val(::Type{Tv}, x) where {Tv} = convert(Tv, SciMLBase.value(x))

@inline _ilu0_unwrap(A) = A
@inline _ilu0_unwrap(A::MatrixOperator) = convert(AbstractMatrix, A)

@noinline function _ilu0_throw_nonsquare(m::Int, n::Int)
    throw(DimensionMismatch(lazy"ILU(0) requires a square matrix, got size ($m, $n)"))
end

@noinline function _ilu0_throw_pattern_mismatch()
    throw(ArgumentError("matrix sparsity pattern does not match ILU0Preconditioner; call ilu0(A) or use ILU0Precs to rebuild"))
end

@noinline function _ilu0_throw_diag_mismatch()
    throw(ArgumentError("WOperator mass-matrix diagonal presence is incompatible with ILU0Preconditioner's inserted diagonals; call ilu0(W) or use ILU0Precs to rebuild"))
end

@noinline function _ilu0_throw_zero_pivot(j::Int)
    throw(LinearAlgebra.ZeroPivotException(j))
end

@noinline function _ilu0_throw_nonfinite()
    throw(ArgumentError("ILU(0) encountered a non-finite value"))
end

@noinline function _ilu0_throw_ldiv_dim(ylen::Int, xlen::Int, n::Int)
    throw(DimensionMismatch(lazy"ldiv! dimensions mismatch: length(y) = $ylen, length(x) = $xlen, expected $n"))
end

@noinline function _ilu0_throw_unsupported(A)
    throw(ArgumentError(lazy"ilu0 does not support matrix/operator of type $(typeof(A))"))
end

@inline function _ilu0_same_pattern(
        colptr1::Vector{Ti}, rowval1::Vector{Ti},
        colptr2::Vector{Ti2}, rowval2::Vector{Ti2}
    ) where {Ti <: Integer, Ti2 <: Integer}
    length(colptr1) == length(colptr2) || return false
    length(rowval1) == length(rowval2) || return false
    @inbounds for i in eachindex(colptr1, colptr2)
        colptr1[i] == colptr2[i] || return false
    end
    @inbounds for i in eachindex(rowval1, rowval2)
        rowval1[i] == rowval2[i] || return false
    end
    return true
end

# Scan CSC structure in one pass: detect sortedness, diagonal positions, and
# missing diagonals. Also computes strictly-lower / strictly-upper column ptrs.
function _ilu0_scan_structure(colptr, rowval, n::Int)
    l_colptr = Vector{Int}(undef, n + 1)
    u_colptr = Vector{Int}(undef, n + 1)
    src_diag = zeros(Int, n)
    missing_diag_cols = Int[]
    l_colptr[1] = 1
    u_colptr[1] = 1
    lnnz = 0
    unnz = 0
    sorted = true
    @inbounds for j in 1:n
        prev = 0
        cs = Int(colptr[j])
        ce = Int(colptr[j + 1]) - 1
        for p in cs:ce
            r = Int(rowval[p])
            if r <= prev
                sorted = false
            end
            prev = r
            if r < j
                unnz += 1
            elseif r == j
                src_diag[j] = p
            else
                lnnz += 1
            end
        end
        if src_diag[j] == 0
            push!(missing_diag_cols, j)
        end
        l_colptr[j + 1] = lnnz + 1
        u_colptr[j + 1] = unnz + 1
    end
    return l_colptr, u_colptr, src_diag, missing_diag_cols, lnnz, unnz, sorted
end

# Build `src_map` and populate sorted `l_rowval`/`u_rowval` for unsorted CSC input.
function _ilu0_build_unsorted_map!(
        l_rowval::Vector{Int}, u_rowval::Vector{Int},
        l_colptr::Vector{Int}, u_colptr::Vector{Int},
        colptr, rowval, n::Int
    )
    src_map = zeros(Int, length(rowval))
    order = Int[]
    rows_buf = Int[]
    @inbounds for j in 1:n
        cs = Int(colptr[j])
        ce = Int(colptr[j + 1]) - 1
        len = ce - cs + 1
        resize!(order, len)
        resize!(rows_buf, len)
        for k in 1:len
            order[k] = cs + k - 1
            rows_buf[k] = Int(rowval[cs + k - 1])
        end
        perm = sortperm(rows_buf)
        up = u_colptr[j]
        lp = l_colptr[j]
        for idx in perm
            p = order[idx]
            r = rows_buf[idx]
            if r < j
                u_rowval[up] = r
                src_map[p] = up
                up += 1
            elseif r > j
                l_rowval[lp] = r
                src_map[p] = -lp
                lp += 1
            else
                src_map[p] = 0
            end
        end
    end
    return src_map
end

# Copy unsorted CSC values into split factor buffers via `src_map` (and fill
# `inv_diag` temporarily with raw diagonals before the factorization loop).
function _ilu0_scatter_unsorted!(
        l_nzval::Vector{Tv}, u_nzval::Vector{Tv}, diag_tmp::Vector{Tv},
        anz, src_map::Vector{Int}, src_diag::Vector{Int}
    ) where {Tv}
    @inbounds for p in eachindex(src_map)
        dst = src_map[p]
        if dst > 0
            u_nzval[dst] = _ilu0_val(Tv, anz[p])
        elseif dst < 0
            l_nzval[-dst] = _ilu0_val(Tv, anz[p])
        end
    end
    @inbounds for j in eachindex(src_diag)
        dj = src_diag[j]
        diag_tmp[j] = dj == 0 ? zero(Tv) : _ilu0_val(Tv, anz[dj])
    end
    return nothing
end

@inline function _ilu0_copy_col_sorted!(
        u_nzval::Vector{Tv}, l_nzval::Vector{Tv},
        anz, as::Int, ae::Int, dj::Int,
        ustart::Int, uend::Int, lstart::Int, lend::Int
    ) where {Tv}
    off = as - ustart
    @inbounds for q in ustart:uend
        u_nzval[q] = _ilu0_val(Tv, anz[q + off])
    end
    if dj != 0
        ujj = _ilu0_val(Tv, anz[dj])
        loff = (dj + 1) - lstart
    else
        ujj = zero(Tv)
        loff = (as + (uend - ustart + 1)) - lstart
    end
    @inbounds for q in lstart:lend
        l_nzval[q] = _ilu0_val(Tv, anz[q + loff])
    end
    return ujj
end

@inline function _ilu0_shift_val(::Type{Tv}, ::Val{:none}, shift, j::Int) where {Tv}
    return zero(Tv)
end
@inline function _ilu0_shift_val(::Type{Tv}, ::Val{:uniform}, shift::Tv, j::Int) where {Tv}
    return shift
end
@inline function _ilu0_shift_val(::Type{Tv}, ::Val{:diagonal}, shift::Tuple{Tv, V}, j::Int) where {Tv, V}
    inv_gamma, mdiag = shift
    return _ilu0_val(Tv, mdiag[j]) * inv_gamma
end

@inline function _ilu0_check_finite_factors(u_nzval::Vector{Tv}, l_nzval::Vector{Tv}) where {Tv}
    @inbounds for v in u_nzval
        isfinite(v) || return false
    end
    @inbounds for v in l_nzval
        isfinite(v) || return false
    end
    return true
end

# Unified core numeric refactorization kernel (zero allocations).
# `shift_mode`:
#   Val(:none)     -> plain matrix A
#   Val(:uniform)  -> WOperator with UniformScaling mass matrix; shift::Tv = -λ / γ
#   Val(:diagonal) -> WOperator with Diagonal mass matrix; shift = (-1/γ, M.diag)
function _ilu0_factor_core!(
        P::ILU0Preconditioner{Tv}, A::SparseMatrixCSC,
        shift_mode::Val, shift, check::Bool
    ) where {Tv}
    if !P.has_full_diag
        P.valid = false
        if check
            _ilu0_throw_zero_pivot(isempty(P.missing_diag_cols) ? 1 : P.missing_diag_cols[1])
        end
        return P
    end
    n = P.n
    if n == 0
        P.valid = true
        return P
    end
    acol = A.colptr
    anz = nonzeros(A)
    l_colptr = P.l_colptr
    l_nzval = P.l_nzval
    u_colptr = P.u_colptr
    u_nzval = P.u_nzval
    inv_diag = P.inv_diag
    src_diag = P.src_diag
    sorted = P.src_sorted

    if !sorted
        _ilu0_scatter_unsorted!(l_nzval, u_nzval, inv_diag, anz, P.src_map, src_diag)
    end

    ok = true
    fail_col = 0
    fail_nonfinite = false
    if P.use_schedule
        upd_diag_l = P.upd_diag_l
        if !P.has_offdiag && P.diag_full && sorted
            @inbounds for j in 1:n
                as = Int(acol[j])
                ae = Int(acol[j + 1]) - 1
                dj = src_diag[j]
                ustart = u_colptr[j]
                uend = u_colptr[j + 1] - 1
                lstart = l_colptr[j]
                lend = l_colptr[j + 1] - 1
                ujj = _ilu0_copy_col_sorted!(u_nzval, l_nzval, anz, as, ae, dj, ustart, uend, lstart, lend)
                ujj += _ilu0_shift_val(Tv, shift_mode, shift, j)
                for q in ustart:uend
                    ujj = muladd(-l_nzval[upd_diag_l[q]], u_nzval[q], ujj)
                end
                inv_ujj = inv(ujj)
                if iszero(ujj) || !isfinite(ujj) || !isfinite(inv_ujj)
                    ok = false
                    fail_col = j
                    fail_nonfinite = !iszero(ujj)
                    break
                end
                inv_diag[j] = inv_ujj
                for q in lstart:lend
                    l_nzval[q] *= inv_ujj
                end
            end
        elseif !P.has_offdiag
            @inbounds for j in 1:n
                ustart = u_colptr[j]
                uend = u_colptr[j + 1] - 1
                lstart = l_colptr[j]
                lend = l_colptr[j + 1] - 1
                if sorted
                    as = Int(acol[j])
                    ae = Int(acol[j + 1]) - 1
                    dj = src_diag[j]
                    ujj = _ilu0_copy_col_sorted!(u_nzval, l_nzval, anz, as, ae, dj, ustart, uend, lstart, lend)
                else
                    ujj = inv_diag[j]
                end
                ujj += _ilu0_shift_val(Tv, shift_mode, shift, j)
                for q in ustart:uend
                    dl = upd_diag_l[q]
                    if dl != 0
                        ujj = muladd(-l_nzval[dl], u_nzval[q], ujj)
                    end
                end
                inv_ujj = inv(ujj)
                if iszero(ujj) || !isfinite(ujj) || !isfinite(inv_ujj)
                    ok = false
                    fail_col = j
                    fail_nonfinite = !iszero(ujj)
                    break
                end
                inv_diag[j] = inv_ujj
                for q in lstart:lend
                    l_nzval[q] *= inv_ujj
                end
            end
        else
            col_uu_ptr = P.col_uu_ptr
            uu_u = P.uu_u
            uu_l = P.uu_l
            uu_dst = P.uu_dst
            col_ul_ptr = P.col_ul_ptr
            ul_u = P.ul_u
            ul_l = P.ul_l
            ul_dst = P.ul_dst
            @inbounds for j in 1:n
                ustart = u_colptr[j]
                uend = u_colptr[j + 1] - 1
                lstart = l_colptr[j]
                lend = l_colptr[j + 1] - 1
                if sorted
                    as = Int(acol[j])
                    ae = Int(acol[j + 1]) - 1
                    dj = src_diag[j]
                    ujj = _ilu0_copy_col_sorted!(u_nzval, l_nzval, anz, as, ae, dj, ustart, uend, lstart, lend)
                else
                    ujj = inv_diag[j]
                end
                ujj += _ilu0_shift_val(Tv, shift_mode, shift, j)
                for t in col_uu_ptr[j]:(col_uu_ptr[j + 1] - 1)
                    dst = uu_dst[t]
                    u_nzval[dst] = muladd(-l_nzval[uu_l[t]], u_nzval[uu_u[t]], u_nzval[dst])
                end
                for q in ustart:uend
                    dl = upd_diag_l[q]
                    if dl != 0
                        ujj = muladd(-l_nzval[dl], u_nzval[q], ujj)
                    end
                end
                for t in col_ul_ptr[j]:(col_ul_ptr[j + 1] - 1)
                    dst = ul_dst[t]
                    l_nzval[dst] = muladd(-l_nzval[ul_l[t]], u_nzval[ul_u[t]], l_nzval[dst])
                end
                inv_ujj = inv(ujj)
                if iszero(ujj) || !isfinite(ujj) || !isfinite(inv_ujj)
                    ok = false
                    fail_col = j
                    fail_nonfinite = !iszero(ujj)
                    break
                end
                inv_diag[j] = inv_ujj
                for q in lstart:lend
                    l_nzval[q] *= inv_ujj
                end
            end
        end
    else
        # Fallback: dense accumulator `w` (never needs clearing between columns
        # because every entry read in column `j` is overwritten at column start).
        arow = rowvals(A)
        l_rowval = P.l_rowval
        u_rowval = P.u_rowval
        w = P.w
        @inbounds for j in 1:n
            ustart = u_colptr[j]
            uend = u_colptr[j + 1] - 1
            lstart = l_colptr[j]
            lend = l_colptr[j + 1] - 1
            if sorted
                for p in Int(acol[j]):(Int(acol[j + 1]) - 1)
                    w[Int(arow[p])] = _ilu0_val(Tv, anz[p])
                end
                if src_diag[j] == 0
                    w[j] = _ilu0_shift_val(Tv, shift_mode, shift, j)
                elseif !(shift_mode isa Val{:none})
                    w[j] += _ilu0_shift_val(Tv, shift_mode, shift, j)
                end
            else
                for up in ustart:uend
                    w[u_rowval[up]] = u_nzval[up]
                end
                w[j] = inv_diag[j] + _ilu0_shift_val(Tv, shift_mode, shift, j)
                for lp in lstart:lend
                    w[l_rowval[lp]] = l_nzval[lp]
                end
            end
            for up in ustart:uend
                k = u_rowval[up]
                ukj = w[k]
                u_nzval[up] = ukj
                for lp in l_colptr[k]:(l_colptr[k + 1] - 1)
                    r = l_rowval[lp]
                    w[r] = muladd(-l_nzval[lp], ukj, w[r])
                end
            end
            ujj = w[j]
            inv_ujj = inv(ujj)
            if iszero(ujj) || !isfinite(ujj) || !isfinite(inv_ujj)
                ok = false
                fail_col = j
                fail_nonfinite = !iszero(ujj)
                break
            end
            inv_diag[j] = inv_ujj
            for lp in lstart:lend
                l_nzval[lp] = w[l_rowval[lp]] * inv_ujj
            end
        end
    end

    if ok
        if !_ilu0_check_finite_factors(u_nzval, l_nzval)
            P.valid = false
            check && _ilu0_throw_nonfinite()
            return P
        end
        P.valid = true
    else
        P.valid = false
        if check
            fail_nonfinite ? _ilu0_throw_nonfinite() : _ilu0_throw_zero_pivot(fail_col)
        end
    end
    return P
end

# Fused symbolic schedule build + first numeric factorization.
function _ilu0_build_and_factor(
        A::SparseMatrixCSC, ::Type{Tv}, ::Type{Ti},
        shift_mode::Val, shift, insert_missing_diag::Bool, check::Bool;
        has_full_diag_override::Union{Nothing, Bool} = nothing,
    ) where {Tv, Ti <: Integer}
    m, n = size(A)
    m == n || _ilu0_throw_nonsquare(m, n)
    if n == 0
        return _empty_ilu0(Tv, Ti; valid = true)
    end
    acol = A.colptr
    arow = rowvals(A)
    anz = nonzeros(A)
    src_colptr = Vector{Ti}(acol)
    src_rowval = Vector{Ti}(arow)

    l_colptr, u_colptr, src_diag, missing_diag_cols, lnnz, unnz, sorted =
        _ilu0_scan_structure(acol, arow, n)

    inserted_diag = insert_missing_diag && !isempty(missing_diag_cols)
    has_full_diag = if has_full_diag_override === nothing
        isempty(missing_diag_cols) || inserted_diag
    else
        has_full_diag_override
    end

    l_rowval = Vector{Int}(undef, lnnz)
    u_rowval = Vector{Int}(undef, unnz)
    l_nzval = Vector{Tv}(undef, lnnz)
    u_nzval = Vector{Tv}(undef, unnz)
    inv_diag = Vector{Tv}(undef, n)

    src_map = if sorted
        Int[]
    else
        _ilu0_build_unsorted_map!(l_rowval, u_rowval, l_colptr, u_colptr, acol, arow, n)
    end

    # When sorted, we can populate l_rowval/u_rowval, build the flat per-column
    # schedule, and compute the numeric factorization in a single fused pass.
    # If `!sorted`, we populate via `src_map` first, then run the same pass.
    if !sorted && has_full_diag
        _ilu0_scatter_unsorted!(l_nzval, u_nzval, inv_diag, anz, src_map, src_diag)
    end

    max_updates = _ILU0_SCHEDULE_CAP_FACTOR * (lnnz + unnz + n)
    upd_diag_l = zeros(Int, unnz)
    col_uu_ptr = Vector{Int}(undef, n + 1)
    col_ul_ptr = Vector{Int}(undef, n + 1)
    col_uu_ptr[1] = 1
    col_ul_ptr[1] = 1
    uu_u = Int[]
    uu_l = Int[]
    uu_dst = Int[]
    ul_u = Int[]
    ul_l = Int[]
    ul_dst = Int[]
    row_to_pos = zeros(Int, n)
    use_schedule = true
    diag_full = true
    total_offdiag = 0
    ok = has_full_diag
    fail_col = 0
    fail_nonfinite = false

    @inbounds for j in 1:n
        ustart = u_colptr[j]
        uend = u_colptr[j + 1] - 1
        lstart = l_colptr[j]
        lend = l_colptr[j + 1] - 1
        if sorted
            as = Int(acol[j])
            ae = Int(acol[j + 1]) - 1
            dj = src_diag[j]
            up = ustart
            lp = lstart
            if dj != 0
                for p in as:(dj - 1)
                    r = Int(arow[p])
                    u_rowval[up] = r
                    u_nzval[up] = _ilu0_val(Tv, anz[p])
                    row_to_pos[r] = up
                    up += 1
                end
                ujj = _ilu0_val(Tv, anz[dj])
                for p in (dj + 1):ae
                    r = Int(arow[p])
                    l_rowval[lp] = r
                    l_nzval[lp] = _ilu0_val(Tv, anz[p])
                    row_to_pos[r] = -lp
                    lp += 1
                end
            else
                u_end_src = as + (uend - ustart)
                for p in as:u_end_src
                    r = Int(arow[p])
                    u_rowval[up] = r
                    u_nzval[up] = _ilu0_val(Tv, anz[p])
                    row_to_pos[r] = up
                    up += 1
                end
                ujj = zero(Tv)
                for p in (u_end_src + 1):ae
                    r = Int(arow[p])
                    l_rowval[lp] = r
                    l_nzval[lp] = _ilu0_val(Tv, anz[p])
                    row_to_pos[r] = -lp
                    lp += 1
                end
            end
        else
            for up in ustart:uend
                row_to_pos[u_rowval[up]] = up
            end
            for lp in lstart:lend
                row_to_pos[l_rowval[lp]] = -lp
            end
            ujj = has_full_diag ? inv_diag[j] : zero(Tv)
        end

        ujj += _ilu0_shift_val(Tv, shift_mode, shift, j)

        for up in ustart:uend
            k = u_rowval[up]
            ukj = u_nzval[up]
            dl = 0
            for q in l_colptr[k]:(l_colptr[k + 1] - 1)
                r = l_rowval[q]
                if r == j
                    dl = q
                    if ok
                        ujj = muladd(-l_nzval[q], ukj, ujj)
                    end
                else
                    pos = row_to_pos[r]
                    if pos > 0
                        if ok
                            u_nzval[pos] = muladd(-l_nzval[q], ukj, u_nzval[pos])
                        end
                        if use_schedule
                            push!(uu_u, up)
                            push!(uu_l, q)
                            push!(uu_dst, pos)
                            total_offdiag += 1
                        end
                    elseif pos < 0
                        if ok
                            l_nzval[-pos] = muladd(-l_nzval[q], ukj, l_nzval[-pos])
                        end
                        if use_schedule
                            push!(ul_u, up)
                            push!(ul_l, q)
                            push!(ul_dst, -pos)
                            total_offdiag += 1
                        end
                    end
                end
            end
            if use_schedule
                upd_diag_l[up] = dl
                dl == 0 && (diag_full = false)
                if total_offdiag > max_updates
                    use_schedule = false
                end
            end
        end

        if use_schedule
            col_uu_ptr[j + 1] = length(uu_u) + 1
            col_ul_ptr[j + 1] = length(ul_u) + 1
        end
        for up in ustart:uend
            row_to_pos[u_rowval[up]] = 0
        end
        for lp in lstart:lend
            row_to_pos[l_rowval[lp]] = 0
        end

        if ok
            inv_ujj = inv(ujj)
            if iszero(ujj) || !isfinite(ujj) || !isfinite(inv_ujj)
                ok = false
                fail_col = j
                fail_nonfinite = !iszero(ujj)
            else
                inv_diag[j] = inv_ujj
                for lp in lstart:lend
                    l_nzval[lp] *= inv_ujj
                end
            end
        end
    end

    if !use_schedule
        empty!(upd_diag_l)
        empty!(col_uu_ptr)
        empty!(col_ul_ptr)
        empty!(uu_u)
        empty!(uu_l)
        empty!(uu_dst)
        empty!(ul_u)
        empty!(ul_l)
        empty!(ul_dst)
        diag_full = false
    end
    has_offdiag = use_schedule && total_offdiag > 0
    w = use_schedule ? Tv[] : zeros(Tv, n)

    valid = ok && _ilu0_check_finite_factors(u_nzval, l_nzval)
    P = ILU0Preconditioner{Tv, Ti}(
        n, l_colptr, l_rowval, l_nzval,
        u_colptr, u_rowval, u_nzval,
        inv_diag, src_colptr, src_rowval, src_diag, sorted, src_map,
        missing_diag_cols, inserted_diag, has_full_diag,
        use_schedule, has_offdiag, diag_full,
        upd_diag_l, col_uu_ptr, uu_u, uu_l, uu_dst,
        col_ul_ptr, ul_u, ul_l, ul_dst,
        w, valid
    )
    if !valid && check
        if !has_full_diag
            _ilu0_throw_zero_pivot(isempty(missing_diag_cols) ? 1 : missing_diag_cols[1])
        elseif fail_col > 0
            fail_nonfinite ? _ilu0_throw_nonfinite() : _ilu0_throw_zero_pivot(fail_col)
        else
            _ilu0_throw_nonfinite()
        end
    end
    return P
end

# Check whether WOperator mass matrix shift matches the diagonal slots inserted in P.
@inline function _ilu0_wop_compat_uniform(P::ILU0Preconditioner, need_diag::Bool)
    isempty(P.missing_diag_cols) && return true
    return P.inserted_diag == need_diag
end

@inline function _ilu0_wop_compat_diagonal(P::ILU0Preconditioner, mdiag)
    isempty(P.missing_diag_cols) && return true
    all_nonzero = true
    @inbounds for j in P.missing_diag_cols
        if iszero(mdiag[j])
            all_nonzero = false
            break
        end
    end
    return P.inserted_diag == all_nonzero && (all_nonzero || !P.has_full_diag)
end

function _ilu0_wop_eltype(J::SparseMatrixCSC, M, gamma)
    T_M = M isa UniformScaling ? typeof(M.λ) : eltype(M)
    return float(promote_type(eltype(J), T_M, typeof(gamma)))
end

function _ilu0_diagonal_all_missing_nonzero(J::SparseMatrixCSC, mdiag)
    n = size(J, 1)
    acol = J.colptr
    arow = rowvals(J)
    any_missing = false
    all_nonzero = true
    @inbounds for j in 1:n
        found = false
        for p in Int(acol[j]):(Int(acol[j + 1]) - 1)
            if Int(arow[p]) == j
                found = true
                break
            end
        end
        if !found
            any_missing = true
            if iszero(mdiag[j])
                all_nonzero = false
                break
            end
        end
    end
    return any_missing, all_nonzero
end

# -----------------------------------------------------------------------------
# Public constructors: `ilu0` and `ilu0!`
# -----------------------------------------------------------------------------

"""
    ilu0(A; check = false) -> ILU0Preconditioner

Compute a zero-fill incomplete LU (ILU(0)) preconditioner ``P = L U`` for `A`.

Supported inputs:

  - `SparseMatrixCSC` (real or complex floating-point, integer promoted via
    `float`, arbitrary integer index type, sorted or unsorted columns).
  - `SciMLOperators.WOperator` with a fast path when `J` is a `SparseMatrixCSC`
    (or `MatrixOperator` wrapping one) and `mass_matrix` is a `UniformScaling`
    or `Diagonal`, inserting missing structural diagonals once at symbolic
    build time when shifted.
  - `Adjoint` and `Transpose` of a `SparseMatrixCSC`.
  - Convertible `SciMLOperators.AbstractSciMLOperator`.

If `check = false` (default), a breakdown (missing unshifted diagonal, zero
pivot, or non-finite value) marks `issuccess(P) == false` and `ldiv!` falls
back cleanly to the identity. If `check = true`, `ZeroPivotException` or
`ArgumentError` is thrown instead.
"""
function ilu0(A::SparseMatrixCSC{Tv0, Ti}; check::Bool = false) where {Tv0, Ti <: Integer}
    Tv = float(Tv0)
    return _ilu0_build_and_factor(A, Tv, Ti, Val(:none), nothing, false, check)
end

function ilu0(
        A::Union{Adjoint{<:Any, <:SparseMatrixCSC}, Transpose{<:Any, <:SparseMatrixCSC}};
        check::Bool = false
    )
    return ilu0(SparseMatrixCSC(A); check)
end

function ilu0(A::WOperator; check::Bool = false)
    J = _ilu0_unwrap(A.J)
    M = _ilu0_unwrap(A.mass_matrix)
    if J isa SparseMatrixCSC && M isa UniformScaling
        Tv = _ilu0_wop_eltype(J, M, A.gamma)
        Ti = eltype(rowvals(J))
        m, n = size(J)
        m == n || _ilu0_throw_nonsquare(m, n)
        raw_shift = -SciMLBase.value(M.λ) / SciMLBase.value(A.gamma)
        shift = convert(Tv, raw_shift)
        if !isfinite(raw_shift) || !isfinite(shift)
            check && _ilu0_throw_nonfinite()
            return _empty_ilu0(Tv, Ti; valid = false)
        end
        need_diag = !iszero(shift)
        return _ilu0_build_and_factor(J, Tv, Ti, Val(:uniform), shift, need_diag, check)
    elseif J isa SparseMatrixCSC && M isa Diagonal
        Tv = _ilu0_wop_eltype(J, M, A.gamma)
        Ti = eltype(rowvals(J))
        m, n = size(J)
        m == n || _ilu0_throw_nonsquare(m, n)
        inv_gamma = -inv(convert(Tv, SciMLBase.value(A.gamma)))
        if !isfinite(inv_gamma)
            check && _ilu0_throw_nonfinite()
            return _empty_ilu0(Tv, Ti; valid = false)
        end
        mdiag = M.diag
        length(mdiag) == n || _ilu0_throw_nonsquare(length(mdiag), n)
        any_missing, all_nonzero = _ilu0_diagonal_all_missing_nonzero(J, mdiag)
        insert_diag = any_missing && all_nonzero
        return _ilu0_build_and_factor(
            J, Tv, Ti, Val(:diagonal), (inv_gamma, mdiag), insert_diag, check;
            has_full_diag_override = !any_missing || all_nonzero
        )
    elseif J isa SparseMatrixCSC && M isa AbstractMatrix
        S = J - M / A.gamma
        return ilu0(S isa SparseMatrixCSC ? S : sparse(S); check)
    elseif SciMLOperators.isconvertible(A) && _woperator_convert_rebuilds(A)
        S = convert(AbstractMatrix, A)
        return ilu0(S isa SparseMatrixCSC ? S : sparse(S); check)
    end
    return _ilu0_throw_unsupported(A)
end

function ilu0(A::AbstractSciMLOperator; check::Bool = false)
    SciMLOperators.isconvertible(A) || _ilu0_throw_unsupported(A)
    S = convert(AbstractMatrix, A)
    return ilu0(S isa SparseMatrixCSC ? S : sparse(S); check)
end

"""
    ilu0!(P::ILU0Preconditioner, A; check = false) -> ILU0Preconditioner

Refactorize `P` in place for a matrix or operator `A` with the same sparsity
pattern as the one used to build `P`.

This path is zero-allocation for `SparseMatrixCSC` and for `WOperator` with a
`SparseMatrixCSC` Jacobian (directly or via `MatrixOperator`) and a
`UniformScaling` or `Diagonal` mass matrix. A dimension or sparsity-pattern
mismatch throws `DimensionMismatch` or `ArgumentError` so stale symbolic
analysis is never silently reused.

If a previous `ilu0!` call failed (`issuccess(P) == false`), a subsequent call
with a well-posed matrix on the same pattern recovers cleanly to
`issuccess(P) == true`.
"""
function ilu0!(
        P::ILU0Preconditioner{Tv, Ti}, A::SparseMatrixCSC;
        check::Bool = false
    ) where {Tv, Ti <: Integer}
    m, n = size(A)
    (m == P.n && n == P.n) || _ilu0_throw_nonsquare(m, n)
    _ilu0_same_pattern(P.src_colptr, P.src_rowval, A.colptr, rowvals(A)) ||
        _ilu0_throw_pattern_mismatch()
    return _ilu0_factor_core!(P, A, Val(:none), nothing, check)
end

function ilu0!(
        P::ILU0Preconditioner{Tv, Ti},
        A::Union{Adjoint{<:Any, <:SparseMatrixCSC}, Transpose{<:Any, <:SparseMatrixCSC}};
        check::Bool = false
    ) where {Tv, Ti <: Integer}
    return ilu0!(P, SparseMatrixCSC(A); check)
end

function ilu0!(
        P::ILU0Preconditioner{Tv, Ti}, A::WOperator;
        check::Bool = false
    ) where {Tv, Ti <: Integer}
    J = _ilu0_unwrap(A.J)
    M = _ilu0_unwrap(A.mass_matrix)
    if J isa SparseMatrixCSC && M isa UniformScaling
        m, n = size(J)
        (m == P.n && n == P.n) || _ilu0_throw_nonsquare(m, n)
        _ilu0_same_pattern(P.src_colptr, P.src_rowval, J.colptr, rowvals(J)) ||
            _ilu0_throw_pattern_mismatch()
        raw_shift = -SciMLBase.value(M.λ) / SciMLBase.value(A.gamma)
        shift = _ilu0_val(Tv, raw_shift)
        if !isfinite(raw_shift) || !isfinite(shift)
            P.valid = false
            check && _ilu0_throw_nonfinite()
            return P
        end
        need_diag = !iszero(shift)
        _ilu0_wop_compat_uniform(P, need_diag) || _ilu0_throw_diag_mismatch()
        return _ilu0_factor_core!(P, J, Val(:uniform), shift, check)
    elseif J isa SparseMatrixCSC && M isa Diagonal
        m, n = size(J)
        (m == P.n && n == P.n) || _ilu0_throw_nonsquare(m, n)
        _ilu0_same_pattern(P.src_colptr, P.src_rowval, J.colptr, rowvals(J)) ||
            _ilu0_throw_pattern_mismatch()
        inv_gamma = -inv(_ilu0_val(Tv, A.gamma))
        if !isfinite(inv_gamma)
            P.valid = false
            check && _ilu0_throw_nonfinite()
            return P
        end
        mdiag = M.diag
        length(mdiag) == n || _ilu0_throw_nonsquare(length(mdiag), n)
        _ilu0_wop_compat_diagonal(P, mdiag) || _ilu0_throw_diag_mismatch()
        return _ilu0_factor_core!(P, J, Val(:diagonal), (inv_gamma, mdiag), check)
    elseif J isa SparseMatrixCSC && M isa AbstractMatrix
        S = J - M / A.gamma
        return ilu0!(P, S isa SparseMatrixCSC ? S : sparse(S); check)
    elseif SciMLOperators.isconvertible(A) && _woperator_convert_rebuilds(A)
        S = convert(AbstractMatrix, A)
        return ilu0!(P, S isa SparseMatrixCSC ? S : sparse(S); check)
    end
    return _ilu0_throw_unsupported(A)
end

function ilu0!(
        P::ILU0Preconditioner{Tv, Ti}, A::AbstractSciMLOperator;
        check::Bool = false
    ) where {Tv, Ti <: Integer}
    SciMLOperators.isconvertible(A) || _ilu0_throw_unsupported(A)
    S = convert(AbstractMatrix, A)
    return ilu0!(P, S isa SparseMatrixCSC ? S : sparse(S); check)
end

# -----------------------------------------------------------------------------
# Triangular solves: `ldiv!` and `\`
# -----------------------------------------------------------------------------

function LinearAlgebra.ldiv!(
        y::AbstractVector, P::ILU0Preconditioner, x::AbstractVector
    )
    Base.require_one_based_indexing(y, x)
    n = P.n
    if !P.valid && n == 0
        length(y) == length(x) || _ilu0_throw_ldiv_dim(length(y), length(x), length(x))
        y !== x && copyto!(y, x)
        return y
    end
    (length(y) == n && length(x) == n) || _ilu0_throw_ldiv_dim(length(y), length(x), n)
    if y !== x
        copyto!(y, x)
    end
    if !P.valid || n == 0
        return y
    end
    l_colptr = P.l_colptr
    l_rowval = P.l_rowval
    l_nzval = P.l_nzval
    u_colptr = P.u_colptr
    u_rowval = P.u_rowval
    u_nzval = P.u_nzval
    inv_diag = P.inv_diag
    @inbounds for j in 1:n
        yj = y[j]
        for p in l_colptr[j]:(l_colptr[j + 1] - 1)
            r = l_rowval[p]
            y[r] = muladd(-l_nzval[p], yj, y[r])
        end
    end
    @inbounds for j in n:-1:1
        yj = y[j] * inv_diag[j]
        y[j] = yj
        for p in u_colptr[j]:(u_colptr[j + 1] - 1)
            r = u_rowval[p]
            y[r] = muladd(-u_nzval[p], yj, y[r])
        end
    end
    return y
end

function LinearAlgebra.ldiv!(P::ILU0Preconditioner, x::AbstractVector)
    return ldiv!(x, P, x)
end

function Base.:\(P::ILU0Preconditioner, x::AbstractVector)
    T = promote_type(eltype(P), eltype(x))
    return ldiv!(similar(x, T), P, x)
end

function LinearAlgebra.ldiv!(
        Y::AbstractMatrix, P::ILU0Preconditioner, X::AbstractMatrix
    )
    Base.require_one_based_indexing(Y, X)
    size(Y) == size(X) ||
        throw(DimensionMismatch(lazy"ldiv! dimensions mismatch: size(Y) = $(size(Y)), size(X) = $(size(X))"))
    if !P.valid && P.n == 0
        Y !== X && copyto!(Y, X)
        return Y
    end
    size(X, 1) == P.n ||
        throw(DimensionMismatch(lazy"ldiv! dimensions mismatch: size(X, 1) = $(size(X, 1)), expected $(P.n)"))
    if Y !== X
        copyto!(Y, X)
    end
    if !P.valid || P.n == 0
        return Y
    end
    @inbounds for k in axes(Y, 2)
        ldiv!(view(Y, :, k), P, view(Y, :, k))
    end
    return Y
end

function LinearAlgebra.ldiv!(P::ILU0Preconditioner, X::AbstractMatrix)
    return ldiv!(X, P, X)
end

function Base.:\(P::ILU0Preconditioner, X::AbstractMatrix)
    T = promote_type(eltype(P), eltype(X))
    return ldiv!(similar(X, T), P, X)
end

# -----------------------------------------------------------------------------
# `ILU0Precs` factory for Krylov solvers
# -----------------------------------------------------------------------------

"""
    ILU0Precs(; check = false)
    ILU0Precs{Tv, Ti}(; check = false)

Callable preconditioner factory `(A, p) -> (Pl, I)` compatible with the `precs`
keyword of [`KrylovJL_GMRES`](@ref), [`KrylovJL_BICGSTAB`](@ref),
[`KrylovJL_FGMRES`](@ref), and other iterative solvers.

The factory owns an internal [`ILU0Preconditioner`](@ref) and updates it in
place with zero allocations whenever the sparsity pattern, size, and element
types match. If the pattern, size, or element type changes, or if a
`WOperator`'s mass-matrix diagonal presence changes on a column missing from
`J`, the preconditioner is rebuilt cleanly.

Use `ILU0Precs()` for automatic value/index type selection, or
`ILU0Precs{Tv, Ti}()` for strictly concrete, type-stable caching (for example
`ILU0Precs{Float64, Int}()`).

Unsupported, non-square, or non-convertible operators produce an invalid
preconditioner (identity fallback) when `check = false`, or throw when
`check = true`.
"""
mutable struct ILU0Precs{Tv, Ti, P}
    precon::P
    check::Bool
end

ILU0Precs(; check::Bool = false) = ILU0Precs{Nothing, Nothing, Any}(nothing, check)
function ILU0Precs{Tv, Ti}(; check::Bool = false) where {Tv, Ti <: Integer}
    return ILU0Precs{Tv, Ti, Union{Nothing, ILU0Preconditioner{Tv, Ti}}}(nothing, check)
end

function _ilu0precs_invalid!(precs::ILU0Precs{Tv, Ti}, n::Int = 0) where {Tv, Ti <: Integer}
    P = precs.precon
    if P === nothing || P.n != n
        P = _empty_ilu0(Tv, Ti; n, valid = false)
        precs.precon = P
    else
        P.valid = false
    end
    return P
end

function _ilu0precs_invalid!(precs::ILU0Precs{Nothing, Nothing}, n::Int = 0)
    P = precs.precon
    if P isa ILU0Preconditioner && P.n == n
        P.valid = false
        return P
    end
    Pnew = _empty_ilu0(Float64, Int; n, valid = false)
    precs.precon = Pnew
    return Pnew
end

function _ilu0precs_factor_csc!(
        precs::ILU0Precs{Tv, Ti}, S::SparseMatrixCSC
    ) where {Tv, Ti <: Integer}
    m, n = size(S)
    if m != n
        precs.check && _ilu0_throw_nonsquare(m, n)
        return _ilu0precs_invalid!(precs)
    end
    P = precs.precon
    if P !== nothing && P.n == n && !P.inserted_diag &&
            _ilu0_same_pattern(P.src_colptr, P.src_rowval, S.colptr, rowvals(S))
        return _ilu0_factor_core!(P, S, Val(:none), nothing, precs.check)
    end
    Pnew = _ilu0_build_and_factor(S, Tv, Ti, Val(:none), nothing, false, precs.check)
    precs.precon = Pnew
    return Pnew
end

function _ilu0precs_factor_csc!(
        precs::ILU0Precs{Nothing, Nothing}, S::SparseMatrixCSC{Tv0, Ti}
    ) where {Tv0, Ti <: Integer}
    Tv = float(Tv0)
    m, n = size(S)
    if m != n
        precs.check && _ilu0_throw_nonsquare(m, n)
        return _ilu0precs_invalid!(precs)
    end
    P = precs.precon
    if P isa ILU0Preconditioner{Tv, Ti} && P.n == n && !P.inserted_diag &&
            _ilu0_same_pattern(P.src_colptr, P.src_rowval, S.colptr, rowvals(S))
        return _ilu0_factor_core!(P, S, Val(:none), nothing, precs.check)
    end
    Pnew = _ilu0_build_and_factor(S, Tv, Ti, Val(:none), nothing, false, precs.check)
    precs.precon = Pnew
    return Pnew
end

function _ilu0precs_factor_wop_uniform!(
        precs::ILU0Precs, ::Type{Tv}, ::Type{Ti}, J::SparseMatrixCSC, M::UniformScaling, gamma
    ) where {Tv, Ti <: Integer}
    m, n = size(J)
    if m != n
        precs.check && _ilu0_throw_nonsquare(m, n)
        return _ilu0precs_invalid!(precs)
    end
    raw_shift = -SciMLBase.value(M.λ) / SciMLBase.value(gamma)
    shift = _ilu0_val(Tv, raw_shift)
    if !isfinite(raw_shift) || !isfinite(shift)
        precs.check && _ilu0_throw_nonfinite()
        return _ilu0precs_invalid!(precs)
    end
    need_diag = !iszero(shift)
    P = precs.precon
    if P isa ILU0Preconditioner{Tv, Ti} && P.n == n &&
            _ilu0_same_pattern(P.src_colptr, P.src_rowval, J.colptr, rowvals(J)) &&
            _ilu0_wop_compat_uniform(P, need_diag)
        return _ilu0_factor_core!(P, J, Val(:uniform), shift, precs.check)
    end
    Pnew = _ilu0_build_and_factor(J, Tv, Ti, Val(:uniform), shift, need_diag, precs.check)
    precs.precon = Pnew
    return Pnew
end

function _ilu0precs_factor_wop_diagonal!(
        precs::ILU0Precs, ::Type{Tv}, ::Type{Ti}, J::SparseMatrixCSC, M::Diagonal, gamma
    ) where {Tv, Ti <: Integer}
    m, n = size(J)
    if m != n
        precs.check && _ilu0_throw_nonsquare(m, n)
        return _ilu0precs_invalid!(precs)
    end
    mdiag = M.diag
    if length(mdiag) != n
        precs.check && _ilu0_throw_nonsquare(length(mdiag), n)
        return _ilu0precs_invalid!(precs)
    end
    inv_gamma = -inv(_ilu0_val(Tv, gamma))
    if !isfinite(inv_gamma)
        precs.check && _ilu0_throw_nonfinite()
        return _ilu0precs_invalid!(precs)
    end
    P = precs.precon
    if P isa ILU0Preconditioner{Tv, Ti} && P.n == n &&
            _ilu0_same_pattern(P.src_colptr, P.src_rowval, J.colptr, rowvals(J)) &&
            _ilu0_wop_compat_diagonal(P, mdiag)
        return _ilu0_factor_core!(P, J, Val(:diagonal), (inv_gamma, mdiag), precs.check)
    end
    any_missing, all_nonzero = _ilu0_diagonal_all_missing_nonzero(J, mdiag)
    insert_diag = any_missing && all_nonzero
    Pnew = _ilu0_build_and_factor(
        J, Tv, Ti, Val(:diagonal), (inv_gamma, mdiag), insert_diag, precs.check;
        has_full_diag_override = !any_missing || all_nonzero
    )
    precs.precon = Pnew
    return Pnew
end

function (precs::ILU0Precs{Tv, Ti})(A, p) where {Tv, Ti <: Integer}
    if A isa WOperator
        J = _ilu0_unwrap(A.J)
        M = _ilu0_unwrap(A.mass_matrix)
        if J isa SparseMatrixCSC && M isa UniformScaling
            return _ilu0precs_factor_wop_uniform!(precs, Tv, Ti, J, M, A.gamma), I
        elseif J isa SparseMatrixCSC && M isa Diagonal
            return _ilu0precs_factor_wop_diagonal!(precs, Tv, Ti, J, M, A.gamma), I
        elseif J isa SparseMatrixCSC && M isa AbstractMatrix
            S = J - M / A.gamma
            return _ilu0precs_factor_csc!(precs, S isa SparseMatrixCSC ? S : sparse(S)), I
        elseif SciMLOperators.isconvertible(A) && _woperator_convert_rebuilds(A)
            S = convert(AbstractMatrix, A)
            return _ilu0precs_factor_csc!(precs, S isa SparseMatrixCSC ? S : sparse(S)), I
        end
        precs.check && _ilu0_throw_unsupported(A)
        return _ilu0precs_invalid!(precs), I
    elseif A isa SparseMatrixCSC
        return _ilu0precs_factor_csc!(precs, A), I
    elseif A isa Union{Adjoint{<:Any, <:SparseMatrixCSC}, Transpose{<:Any, <:SparseMatrixCSC}}
        return _ilu0precs_factor_csc!(precs, SparseMatrixCSC(A)), I
    elseif A isa AbstractSciMLOperator && SciMLOperators.isconvertible(A)
        S = convert(AbstractMatrix, A)
        return _ilu0precs_factor_csc!(precs, S isa SparseMatrixCSC ? S : sparse(S)), I
    end
    precs.check && _ilu0_throw_unsupported(A)
    return _ilu0precs_invalid!(precs), I
end

function (precs::ILU0Precs{Nothing, Nothing})(A, p)
    if A isa WOperator
        J = _ilu0_unwrap(A.J)
        M = _ilu0_unwrap(A.mass_matrix)
        if J isa SparseMatrixCSC && M isa UniformScaling
            Tv = _ilu0_wop_eltype(J, M, A.gamma)
            Ti = eltype(rowvals(J))
            return _ilu0precs_factor_wop_uniform!(precs, Tv, Ti, J, M, A.gamma), I
        elseif J isa SparseMatrixCSC && M isa Diagonal
            Tv = _ilu0_wop_eltype(J, M, A.gamma)
            Ti = eltype(rowvals(J))
            return _ilu0precs_factor_wop_diagonal!(precs, Tv, Ti, J, M, A.gamma), I
        elseif J isa SparseMatrixCSC && M isa AbstractMatrix
            S = J - M / A.gamma
            return _ilu0precs_factor_csc!(precs, S isa SparseMatrixCSC ? S : sparse(S)), I
        elseif SciMLOperators.isconvertible(A) && _woperator_convert_rebuilds(A)
            S = convert(AbstractMatrix, A)
            return _ilu0precs_factor_csc!(precs, S isa SparseMatrixCSC ? S : sparse(S)), I
        end
        precs.check && _ilu0_throw_unsupported(A)
        return _ilu0precs_invalid!(precs), I
    elseif A isa SparseMatrixCSC
        return _ilu0precs_factor_csc!(precs, A), I
    elseif A isa Union{Adjoint{<:Any, <:SparseMatrixCSC}, Transpose{<:Any, <:SparseMatrixCSC}}
        return _ilu0precs_factor_csc!(precs, SparseMatrixCSC(A)), I
    elseif A isa AbstractSciMLOperator && SciMLOperators.isconvertible(A)
        S = convert(AbstractMatrix, A)
        return _ilu0precs_factor_csc!(precs, S isa SparseMatrixCSC ? S : sparse(S)), I
    end
    precs.check && _ilu0_throw_unsupported(A)
    return _ilu0precs_invalid!(precs), I
end

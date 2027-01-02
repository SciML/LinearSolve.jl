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

struct ILU0MatchState{Tv, Ti <: Integer}
    active::Bool
    rowperm::Vector{Int}
    perm_cycle_ptr::Vector{Int}
    perm_cycle_pos::Vector{Int}
    rowscale::Vector{Tv}
    colscale::Vector{Tv}
    scaled_pivot_threshold::Tv
    src_map::Vector{Int}
    B::SparseMatrixCSC{Tv, Ti}
    base::SparseMatrixCSC{Tv, Ti}
    base_map::Vector{Int}
    base_diag::Vector{Int}
    use_base::Bool
end

"""
    ILU0Preconditioner{Tv, Ti <: Integer}

Reusable zero-fill incomplete LU (ILU(0)) preconditioner ``P = L U`` with unit
lower-triangular ``L`` and upper-triangular ``U``, storing strictly lower and
strictly upper factors in split CSC arrays alongside reciprocal diagonals
`inv_diag[j] = inv(U[j, j])`.

Construct with [`ilu0`](@ref) and refactorize in place with [`ilu0!`](@ref).
Successful warm refactorizations are zero-allocation on a matching sparsity
pattern. Cold recovery that constructs a new matching after a breakdown may
allocate once; subsequent warm updates reuse that workspace without allocating.
For iterative solvers such as [`KrylovJL_GMRES`](@ref), prefer
[`ILU0Precs`](@ref).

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
    # Static pivot perturbation (disabled when pivot_eps is zero). The
    # threshold is cached from the first matrix as documented. Time-dependent
    # mass shifts are deliberately excluded: otherwise the small first step of
    # a stiff integrator can fix an enormous threshold for the whole solve.
    pivot_eps::Tv
    pivot_threshold::Tv
    nperturbed::Int
    matching_fallback::Bool
    match::ILU0MatchState{Tv, Ti}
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

function _empty_csc(::Type{Tv}, ::Type{Ti}) where {Tv, Ti <: Integer}
    return SparseMatrixCSC{Tv, Ti}(0, 0, Ti[one(Ti)], Ti[], Tv[])
end

function _empty_ilu0_match(::Type{Tv}, ::Type{Ti}) where {Tv, Ti <: Integer}
    empty = _empty_csc(Tv, Ti)
    return ILU0MatchState{Tv, Ti}(
        false, Int[], Int[1], Int[], Tv[], Tv[], zero(Tv), Int[], empty, empty, Int[], Int[], false
    )
end

function _empty_ilu0(::Type{Tv}, ::Type{Ti}; n::Int = 0, valid::Bool = false) where {Tv, Ti <: Integer}
    return ILU0Preconditioner{Tv, Ti}(
        n, Int[1], Int[], Tv[], Int[1], Int[], Tv[], Tv[],
        Ti[one(Ti)], Ti[], Int[], true, Int[], Int[], false, valid,
        true, false, true, Int[], Int[1], Int[], Int[], Int[],
        Int[1], Int[], Int[], Int[], Tv[], zero(Tv), zero(Tv), 0,
        false, _empty_ilu0_match(Tv, Ti), valid
    )
end

@inline _ilu0_val(::Type{Tv}, x::Tv) where {Tv} = x
@inline _ilu0_val(::Type{Tv}, x) where {Tv} = convert(Tv, SciMLBase.value(x))

@inline function _ilu0_pivot_value(d::Real, epsv)
    return d < 0 ? -epsv : epsv
end
@inline function _ilu0_pivot_value(d::Complex, epsv)
    return iszero(d) ? oftype(d, complex(epsv)) : d / abs(d) * epsv
end

@inline function _ilu0_maybe_perturb_pivot(
        ujj::Tv, pivot_eps::Tv, pivot_threshold::Tv, npert::Int
    ) where {Tv}
    iszero(pivot_eps) && return ujj, npert
    if iszero(ujj) || abs(ujj) <= abs(pivot_threshold)
        return _ilu0_pivot_value(ujj, pivot_threshold), npert + 1
    end
    return ujj, npert
end

function _ilu0_entry_maxabs(::Type{Tv}, anz) where {Tv}
    scale = abs(zero(Tv))
    @inbounds for x in anz
        a = abs(_ilu0_val(Tv, x))
        a > scale && (scale = a)
    end
    return scale
end

function _ilu0_pivot_threshold(pivot_eps::Tv, entries) where {Tv}
    iszero(pivot_eps) && return zero(Tv)
    return convert(Tv, pivot_eps * _ilu0_entry_maxabs(Tv, entries))
end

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
        shift_mode::Val, shift, check::Bool, pivot_threshold::Tv = P.pivot_threshold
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
    npert = 0
    pivot_eps = P.pivot_eps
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
                ujj, npert = _ilu0_maybe_perturb_pivot(ujj, pivot_eps, pivot_threshold, npert)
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
                ujj, npert = _ilu0_maybe_perturb_pivot(ujj, pivot_eps, pivot_threshold, npert)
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
                ujj, npert = _ilu0_maybe_perturb_pivot(ujj, pivot_eps, pivot_threshold, npert)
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
            ujj, npert = _ilu0_maybe_perturb_pivot(ujj, pivot_eps, pivot_threshold, npert)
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
    P.nperturbed = npert
    return P
end

# Fused symbolic schedule build + first numeric factorization.
function _ilu0_build_and_factor(
        A::SparseMatrixCSC, ::Type{Tv}, ::Type{Ti},
        shift_mode::Val, shift, insert_missing_diag::Bool, check::Bool;
        has_full_diag_override::Union{Nothing, Bool} = nothing,
        pivot_eps::Real = 0.0, matching_fallback::Bool = false,
        pivot_entries = nonzeros(A), pivot_threshold::Union{Nothing, Tv} = nothing,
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
    npert = 0
    pivot_eps_tv = convert(Tv, pivot_eps)
    pivot_threshold = pivot_threshold === nothing ?
        _ilu0_pivot_threshold(pivot_eps_tv, pivot_entries) : pivot_threshold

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
            ujj, npert = _ilu0_maybe_perturb_pivot(ujj, pivot_eps_tv, pivot_threshold, npert)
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
        w, pivot_eps_tv, pivot_threshold, npert,
        matching_fallback, _empty_ilu0_match(Tv, Ti), valid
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
# MC64 matching/scaling fallback
# -----------------------------------------------------------------------------

# Position map from source CSC nonzeros to destination CSC nonzeros. `rowmap`
# translates source row labels to destination row labels (`nothing` is identity).
function _ilu0_position_map(src::SparseMatrixCSC, dst::SparseMatrixCSC, rowmap, n::Int)
    map = zeros(Int, nnz(src))
    rowpos = zeros(Int, n)
    scol = src.colptr
    srow = rowvals(src)
    dcol = dst.colptr
    drow = rowvals(dst)
    @inbounds for j in 1:n
        for q in Int(dcol[j]):(Int(dcol[j + 1]) - 1)
            rowpos[Int(drow[q])] = q
        end
        for p in Int(scol[j]):(Int(scol[j + 1]) - 1)
            r = Int(srow[p])
            rd = rowmap === nothing ? r : rowmap[r]
            q = rowpos[rd]
            q == 0 && throw(ArgumentError("internal ILU(0) matching pattern construction failed"))
            map[p] = q
        end
        for q in Int(dcol[j]):(Int(dcol[j + 1]) - 1)
            rowpos[Int(drow[q])] = 0
        end
    end
    return map
end

function _ilu0_diag_positions(A::SparseMatrixCSC)
    n = size(A, 1)
    diag = zeros(Int, n)
    acol = A.colptr
    arow = rowvals(A)
    @inbounds for j in 1:n
        for p in Int(acol[j]):(Int(acol[j + 1]) - 1)
            if Int(arow[p]) == j
                diag[j] = p
                break
            end
        end
    end
    return diag
end

# Materialize the shifted effective sparse matrix once on the matching-fallback
# path. The sparse union is built explicitly because sparse matrix addition
# drops exact zeros, while ILU(0) refactorization needs a fixed structure.
function _ilu0_shifted_csc(
        source::SparseMatrixCSC, ::Type{Tv}, ::Type{Ti}, shift_mode::Val, shift
    ) where {Tv, Ti <: Integer}
    n = size(source, 1)
    Is = Int[]
    Js = Int[]
    Vs = Tv[]
    sizehint!(Is, nnz(source) + n)
    sizehint!(Js, nnz(source) + n)
    sizehint!(Vs, nnz(source) + n)
    scol = source.colptr
    srow = rowvals(source)
    snz = nonzeros(source)
    @inbounds for j in 1:n
        sv = _ilu0_shift_val(Tv, shift_mode, shift, j)
        sawdiag = false
        for p in Int(scol[j]):(Int(scol[j + 1]) - 1)
            r = Int(srow[p])
            v = _ilu0_val(Tv, snz[p])
            if r == j
                sawdiag = true
                v += sv
            end
            push!(Is, r)
            push!(Js, j)
            push!(Vs, v)
        end
        if !sawdiag && !iszero(sv)
            push!(Is, j)
            push!(Js, j)
            push!(Vs, sv)
        end
    end
    S0 = sparse(Is, Js, Vs, n, n)
    return SparseMatrixCSC{Tv, Ti}(S0)
end

function _ilu0_effective_base(
        source::SparseMatrixCSC, ::Type{Tv}, ::Type{Ti}, shift_mode::Val, shift
    ) where {Tv, Ti <: Integer}
    if shift_mode isa Val{:none}
        return _empty_csc(Tv, Ti), Int[], Int[], false
    end
    base = _ilu0_shifted_csc(source, Tv, Ti, shift_mode, shift)
    base_map = _ilu0_position_map(source, base, nothing, size(source, 1))
    base_diag = _ilu0_diag_positions(base)
    source_diag = _ilu0_diag_positions(source)
    # Negative positions identify diagonals contributed solely by the mass shift.
    @inbounds for j in eachindex(base_diag, source_diag)
        if iszero(source_diag[j])
            base_diag[j] = -base_diag[j]
        end
    end
    return base, base_map, base_diag, true
end

# Return false if the shift adds or removes a structural diagonal.
function _ilu0_refresh_shifted_base!(
        base::SparseMatrixCSC{Tv}, base_map::Vector{Int}, base_diag::Vector{Int},
        source::SparseMatrixCSC, shift_mode::Val, shift
    ) where {Tv}
    bnz = nonzeros(base)
    snz = nonzeros(source)
    scol = source.colptr
    n = size(source, 1)
    @inbounds for j in 1:n
        for p in Int(scol[j]):(Int(scol[j + 1]) - 1)
            bnz[base_map[p]] = _ilu0_val(Tv, snz[p])
        end
    end
    @inbounds for j in 1:n
        sv = _ilu0_shift_val(Tv, shift_mode, shift, j)
        q = base_diag[j]
        if q > 0
            bnz[q] += sv
        elseif q < 0
            iszero(sv) && return false
            bnz[-q] = sv
        elseif !iszero(sv)
            return false
        end
    end
    return true
end

function _ilu0_permutation_cycles(rowperm::Vector{Int})
    n = length(rowperm)
    seen = falses(n)
    pos = Vector{Int}(undef, n)
    ptr = Int[1]
    writepos = 1
    @inbounds for start in 1:n
        seen[start] && continue
        k = start
        while !seen[k]
            seen[k] = true
            pos[writepos] = k
            writepos += 1
            k = rowperm[k]
        end
        push!(ptr, writepos)
    end
    return ptr, pos
end

# Permute and scale stored entries directly. Sparse row indexing is only valid
# for sorted columns, while ILU(0) explicitly accepts unsorted CSC inputs.
function _ilu0_permuted_scaled_csc(
        S::SparseMatrixCSC, invrowperm::Vector{Int}, rowscale::Vector{Tv}, colscale::Vector{Tv},
        ::Type{Ti}
    ) where {Tv, Ti <: Integer}
    n = size(S, 1)
    nz = nnz(S)
    Is = Vector{Int}(undef, nz)
    Js = Vector{Int}(undef, nz)
    Vs = Vector{Tv}(undef, nz)
    scol = S.colptr
    srow = rowvals(S)
    snz = nonzeros(S)
    k = 0
    @inbounds for j in 1:n
        cj = colscale[j]
        for p in Int(scol[j]):(Int(scol[j + 1]) - 1)
            k += 1
            r = Int(srow[p])
            Is[k] = invrowperm[r]
            Js[k] = j
            Vs[k] = rowscale[r] * _ilu0_val(Tv, snz[p]) * cj
        end
    end
    return SparseMatrixCSC{Tv, Ti}(sparse(Is, Js, Vs, n, n))
end

function _ilu0_build_match_state(
        S::SparseMatrixCSC, ::Type{Tv}, ::Type{Ti},
        base::SparseMatrixCSC{Tv, Ti}, base_map::Vector{Int}, base_diag::Vector{Int}, use_base::Bool,
        pivot_eps::Real
    ) where {Tv, Ti <: Integer}
    n = size(S, 1)
    ms = SupernodalLU.mc64_matching(S)
    ms.ok || return nothing
    rowscale = Vector{Tv}(undef, n)
    colscale = Vector{Tv}(undef, n)
    @inbounds for i in 1:n
        rowscale[i] = convert(Tv, ms.r[i])
        colscale[i] = convert(Tv, ms.c[i])
    end
    invrowperm = invperm(ms.rowperm)
    B = _ilu0_permuted_scaled_csc(S, invrowperm, rowscale, colscale, Ti)
    scaled_threshold = _ilu0_pivot_threshold(convert(Tv, pivot_eps), nonzeros(B))
    src_map = _ilu0_position_map(S, B, invrowperm, n)
    perm_cycle_ptr, perm_cycle_pos = _ilu0_permutation_cycles(ms.rowperm)
    return ILU0MatchState{Tv, Ti}(
        true, ms.rowperm, perm_cycle_ptr, perm_cycle_pos, rowscale, colscale, scaled_threshold, src_map, B,
        base, base_map, base_diag, use_base
    )
end

function _ilu0_refresh_matched_values!(
        P::ILU0Preconditioner{Tv}, source::SparseMatrixCSC, shift_mode::Val, shift
    ) where {Tv}
    state = P.match
    S = if state.use_base
        _ilu0_refresh_shifted_base!(
            state.base, state.base_map, state.base_diag, source, shift_mode, shift
        ) || return false
        state.base
    else
        source
    end
    scol = S.colptr
    srow = rowvals(S)
    snz = nonzeros(S)
    bnz = nonzeros(state.B)
    rowscale = state.rowscale
    colscale = state.colscale
    src_map = state.src_map
    n = P.n
    @inbounds for j in 1:n
        cj = colscale[j]
        for p in Int(scol[j]):(Int(scol[j + 1]) - 1)
            r = Int(srow[p])
            bnz[src_map[p]] = rowscale[r] * _ilu0_val(Tv, snz[p]) * cj
        end
    end
    return true
end

function _ilu0_build_matched_preconditioner(
        source::SparseMatrixCSC, ::Type{Tv}, ::Type{Ti}, shift_mode::Val, shift,
        pivot_eps::Real, pivot_threshold::Tv, matching_fallback::Bool
    ) where {Tv, Ti <: Integer}
    base, base_map, base_diag, use_base = _ilu0_effective_base(source, Tv, Ti, shift_mode, shift)
    S = use_base ? base : source
    state = _ilu0_build_match_state(S, Tv, Ti, base, base_map, base_diag, use_base, pivot_eps)
    state === nothing && return nothing
    Q = _ilu0_build_and_factor(
        state.B, Tv, Ti, Val(:none), nothing, false, false;
        pivot_eps, pivot_threshold = state.scaled_pivot_threshold, matching_fallback
    )
    Q.src_colptr = Vector{Ti}(source.colptr)
    Q.src_rowval = Vector{Ti}(rowvals(source))
    Q.pivot_threshold = pivot_threshold
    Q.match = state
    return Q
end

function _ilu0_copy_preconditioner!(
        P::ILU0Preconditioner{Tv, Ti}, Q::ILU0Preconditioner{Tv, Ti}
    ) where {Tv, Ti <: Integer}
    P.n = Q.n
    P.l_colptr = Q.l_colptr
    P.l_rowval = Q.l_rowval
    P.l_nzval = Q.l_nzval
    P.u_colptr = Q.u_colptr
    P.u_rowval = Q.u_rowval
    P.u_nzval = Q.u_nzval
    P.inv_diag = Q.inv_diag
    P.src_colptr = Q.src_colptr
    P.src_rowval = Q.src_rowval
    P.src_diag = Q.src_diag
    P.src_sorted = Q.src_sorted
    P.src_map = Q.src_map
    P.missing_diag_cols = Q.missing_diag_cols
    P.inserted_diag = Q.inserted_diag
    P.has_full_diag = Q.has_full_diag
    P.use_schedule = Q.use_schedule
    P.has_offdiag = Q.has_offdiag
    P.diag_full = Q.diag_full
    P.upd_diag_l = Q.upd_diag_l
    P.col_uu_ptr = Q.col_uu_ptr
    P.uu_u = Q.uu_u
    P.uu_l = Q.uu_l
    P.uu_dst = Q.uu_dst
    P.col_ul_ptr = Q.col_ul_ptr
    P.ul_u = Q.ul_u
    P.ul_l = Q.ul_l
    P.ul_dst = Q.ul_dst
    P.w = Q.w
    P.pivot_eps = Q.pivot_eps
    P.pivot_threshold = Q.pivot_threshold
    P.nperturbed = Q.nperturbed
    P.matching_fallback = Q.matching_fallback
    P.match = Q.match
    P.valid = Q.valid
    return P
end

@inline function _ilu0_shift_nonfinite(::Val{:none}, shift)
    return false
end
@inline function _ilu0_shift_nonfinite(::Val{:uniform}, shift)
    return !isfinite(shift)
end
@inline function _ilu0_shift_nonfinite(::Val{:diagonal}, shift)
    inv_gamma, mdiag = shift
    !isfinite(inv_gamma) && return true
    @inbounds for m in mdiag
        !isfinite(m) && return true
    end
    return false
end

function _ilu0_matching_failure(
        P::ILU0Preconditioner, source::SparseMatrixCSC, shift_mode::Val, shift, check::Bool
    )
    check || return P
    nonfinite = _ilu0_shift_nonfinite(shift_mode, shift)
    if !nonfinite
        for v in nonzeros(source)
            if !isfinite(v)
                nonfinite = true
                break
            end
        end
    end
    nonfinite ? _ilu0_throw_nonfinite() : _ilu0_throw_zero_pivot(1)
    return P
end

function _ilu0_matching_fallback(
        P::ILU0Preconditioner{Tv, Ti}, source::SparseMatrixCSC,
        shift_mode::Val, shift, check::Bool
    ) where {Tv, Ti <: Integer}
    (P.matching_fallback && !issuccess(P)) || return P
    Q = _ilu0_build_matched_preconditioner(
        source, Tv, Ti, shift_mode, shift, abs(P.pivot_eps), P.pivot_threshold, P.matching_fallback
    )
    if Q === nothing || !issuccess(Q)
        return _ilu0_matching_failure(P, source, shift_mode, shift, check)
    end
    return Q
end

function _ilu0_rebuild_matching_fallback!(
        P::ILU0Preconditioner{Tv, Ti}, source::SparseMatrixCSC,
        shift_mode::Val, shift, check::Bool
    ) where {Tv, Ti <: Integer}
    P.matching_fallback || return P
    Q = _ilu0_build_matched_preconditioner(
        source, Tv, Ti, shift_mode, shift, abs(P.pivot_eps), P.pivot_threshold, P.matching_fallback
    )
    if Q === nothing || !issuccess(Q)
        return _ilu0_matching_failure(P, source, shift_mode, shift, check)
    end
    return _ilu0_copy_preconditioner!(P, Q)
end

_ilu0_scalar_build_config(::SparseMatrixCSC, ::Val{:none}, shift) = (false, nothing)
_ilu0_scalar_build_config(::SparseMatrixCSC, ::Val{:uniform}, shift) = (!iszero(shift), nothing)
function _ilu0_scalar_build_config(source::SparseMatrixCSC, ::Val{:diagonal}, shift)
    inv_gamma, mdiag = shift
    any_missing, all_nonzero = _ilu0_diagonal_all_missing_nonzero(source, mdiag)
    return any_missing && all_nonzero, !any_missing || all_nonzero
end

function _ilu0_build_scalar_preconditioner(
        source::SparseMatrixCSC, ::Type{Tv}, ::Type{Ti}, shift_mode::Val, shift,
        pivot_eps::Real, pivot_threshold::Tv, matching_fallback::Bool
    ) where {Tv, Ti <: Integer}
    insert_missing_diag, has_full_diag_override = _ilu0_scalar_build_config(source, shift_mode, shift)
    return _ilu0_build_and_factor(
        source, Tv, Ti, shift_mode, shift, insert_missing_diag, false;
        has_full_diag_override, pivot_eps, pivot_threshold, matching_fallback
    )
end

function _ilu0_rebuild_scalar_if_valid!(
        P::ILU0Preconditioner{Tv, Ti}, source::SparseMatrixCSC, shift_mode::Val, shift
    ) where {Tv, Ti <: Integer}
    Q = _ilu0_build_scalar_preconditioner(
        source, Tv, Ti, shift_mode, shift, abs(P.pivot_eps), P.pivot_threshold, P.matching_fallback
    )
    issuccess(Q) || return P
    return _ilu0_copy_preconditioner!(P, Q)
end


# Numeric refactorization hot path. This is the allocation-free path used in
# warm time-stepping loops. Cold recovery from a breakdown is deliberately kept
# outside it: building a new matching necessarily allocates symbolic workspace.
function _ilu0_factor_hot!(
        P::ILU0Preconditioner, source::SparseMatrixCSC, shift_mode::Val, shift, check::Bool
    )
    check_scalar = check && !P.matching_fallback
    if P.match.active
        representable = _ilu0_refresh_matched_values!(P, source, shift_mode, shift)
        if representable
            _ilu0_factor_core!(
                P, P.match.B, Val(:none), nothing, check_scalar, P.match.scaled_pivot_threshold
            )
        else
            P.valid = false
        end
    else
        _ilu0_factor_core!(P, source, shift_mode, shift, check_scalar)
    end
    return P
end

function _ilu0_factor_or_fallback!(
        P::ILU0Preconditioner, source::SparseMatrixCSC, shift_mode::Val, shift, check::Bool
    )
    incompatible_match = P.match.active && (P.match.use_base == (shift_mode isa Val{:none}))
    if incompatible_match
        P.valid = false
    else
        _ilu0_factor_hot!(P, source, shift_mode, shift, check)
    end
    if !issuccess(P) && P.matching_fallback
        if P.match.active
            _ilu0_rebuild_scalar_if_valid!(P, source, shift_mode, shift)
            issuccess(P) && return P
        end
        return _ilu0_rebuild_matching_fallback!(P, source, shift_mode, shift, check)
    end
    return P
end

# -----------------------------------------------------------------------------
# Public constructors: `ilu0` and `ilu0!`
# -----------------------------------------------------------------------------

"""
    ilu0(A; check = false, pivot_eps = 0.0, matching_fallback = false) -> ILU0Preconditioner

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

With `matching_fallback = true`, scalar breakdown is retried once with MC64
row matching and row/column scaling. This recovery is lazy, so a matrix that
already factors successfully does not pay the matching cost. The matching is
reused across warm value-only updates and rebuilt if the matched factorization
itself breaks down. The default `matching_fallback = false` keeps strict
unpermuted scalar ILU(0).

Set `pivot_eps` to a positive relative tolerance to opt into static pivot
perturbation: pivots with magnitude at most `pivot_eps` times the maximum
absolute entry of the matrix being factored are replaced by a same-sign (or
same-phase complex) pivot of that magnitude. For a `WOperator`, the variable
mass-matrix shift is excluded from that scale. The threshold is computed once
when the preconditioner is built and reused by warm `ilu0!` calls, so healthy
factorizations keep bitwise-identical factors and bear no norm recomputation
cost.
"""
function ilu0(
        A::SparseMatrixCSC{Tv0, Ti}; check::Bool = false, pivot_eps::Real = 0.0,
        matching_fallback::Bool = false
    ) where {Tv0, Ti <: Integer}
    pivot_eps >= 0 || throw(ArgumentError("pivot_eps must be non-negative"))
    return _ilu0_factor_csc(A, check, pivot_eps, matching_fallback)
end

function _ilu0_factor_csc(
        A::SparseMatrixCSC{Tv0, Ti}, check::Bool, pivot_eps::Real, matching_fallback::Bool,
        pivot_entries = nonzeros(A)
    ) where {Tv0, Ti <: Integer}
    Tv = float(Tv0)
    P = _ilu0_build_and_factor(
        A, Tv, Ti, Val(:none), nothing, false, check && !matching_fallback;
        pivot_eps, pivot_entries, matching_fallback
    )
    return _ilu0_matching_fallback(P, A, Val(:none), nothing, check)
end

function ilu0(
        A::Union{Adjoint{<:Any, <:SparseMatrixCSC}, Transpose{<:Any, <:SparseMatrixCSC}};
        check::Bool = false, pivot_eps::Real = 0.0, matching_fallback::Bool = false
    )
    return ilu0(SparseMatrixCSC(A); check, pivot_eps, matching_fallback)
end

function ilu0(
        A::WOperator; check::Bool = false, pivot_eps::Real = 0.0,
        matching_fallback::Bool = false
    )
    pivot_eps >= 0 || throw(ArgumentError("pivot_eps must be non-negative"))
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
        P = _ilu0_build_and_factor(
            J, Tv, Ti, Val(:uniform), shift, need_diag, check && !matching_fallback;
            pivot_eps, matching_fallback
        )
        return _ilu0_matching_fallback(P, J, Val(:uniform), shift, check)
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
        P = _ilu0_build_and_factor(
            J, Tv, Ti, Val(:diagonal), (inv_gamma, mdiag), insert_diag,
            check && !matching_fallback;
            has_full_diag_override = !any_missing || all_nonzero, pivot_eps, matching_fallback
        )
        return _ilu0_matching_fallback(P, J, Val(:diagonal), (inv_gamma, mdiag), check)
    elseif J isa SparseMatrixCSC && M isa AbstractMatrix
        S = J - M / A.gamma
        return _ilu0_factor_csc(
            S isa SparseMatrixCSC ? S : sparse(S), check, pivot_eps, matching_fallback, nonzeros(J)
        )
    elseif SciMLOperators.isconvertible(A) && _woperator_convert_rebuilds(A)
        S = convert(AbstractMatrix, A)
        return ilu0(S isa SparseMatrixCSC ? S : sparse(S); check, pivot_eps, matching_fallback)
    end
    return _ilu0_throw_unsupported(A)
end

function ilu0(
        A::AbstractSciMLOperator; check::Bool = false, pivot_eps::Real = 0.0,
        matching_fallback::Bool = false
    )
    SciMLOperators.isconvertible(A) || _ilu0_throw_unsupported(A)
    S = convert(AbstractMatrix, A)
    return ilu0(S isa SparseMatrixCSC ? S : sparse(S); check, pivot_eps, matching_fallback)
end

"""
    ilu0!(P::ILU0Preconditioner, A; check = false) -> ILU0Preconditioner

Refactorize `P` in place for a matrix or operator `A` with the same sparsity
pattern as the one used to build `P`.

Successful warm refactorizations are zero-allocation for `SparseMatrixCSC`
and for `WOperator` with a `SparseMatrixCSC` Jacobian (directly or via
`MatrixOperator`) and a `UniformScaling` or `Diagonal` mass matrix. Cold
matching recovery after a breakdown may allocate once and is then reused
allocation-free. A dimension or sparsity-pattern mismatch throws
`DimensionMismatch` or `ArgumentError` so stale symbolic analysis is never
silently reused.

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
    return _ilu0_factor_or_fallback!(P, A, Val(:none), nothing, check)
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
        (P.match.active || _ilu0_wop_compat_uniform(P, need_diag)) ||
            _ilu0_throw_diag_mismatch()
        return _ilu0_factor_or_fallback!(P, J, Val(:uniform), shift, check)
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
        (P.match.active || _ilu0_wop_compat_diagonal(P, mdiag)) ||
            _ilu0_throw_diag_mismatch()
        return _ilu0_factor_or_fallback!(P, J, Val(:diagonal), (inv_gamma, mdiag), check)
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

function _ilu0_triangular_solve!(P::ILU0Preconditioner, y::AbstractVector)
    n = P.n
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

function _ilu0_gather_matched_rhs!(P::ILU0Preconditioner, y::AbstractVector)
    state = P.match
    rowscale = state.rowscale
    ptr = state.perm_cycle_ptr
    pos = state.perm_cycle_pos
    @inbounds for c in 1:(length(ptr) - 1)
        firstidx = ptr[c]
        lastidx = ptr[c + 1] - 1
        first = pos[firstidx]
        tmp = rowscale[first] * y[first]
        for q in firstidx:(lastidx - 1)
            dst = pos[q]
            src = pos[q + 1]
            y[dst] = rowscale[src] * y[src]
        end
        y[pos[lastidx]] = tmp
    end
    return y
end

function _ilu0_scale_matched_solution!(P::ILU0Preconditioner, y::AbstractVector)
    colscale = P.match.colscale
    @inbounds for j in 1:(P.n)
        y[j] = colscale[j] * y[j]
    end
    return y
end

function _ilu0_matched_triangular_solve_inplace!(P::ILU0Preconditioner, y::AbstractVector)
    _ilu0_gather_matched_rhs!(P, y)
    _ilu0_triangular_solve!(P, y)
    return _ilu0_scale_matched_solution!(P, y)
end

function _ilu0_matched_triangular_solve!(P::ILU0Preconditioner, y::AbstractVector, work::AbstractVector)
    state = P.match
    rowperm = state.rowperm
    rowscale = state.rowscale
    colscale = state.colscale
    n = P.n
    @inbounds for k in 1:n
        i = rowperm[k]
        work[k] = rowscale[i] * y[i]
    end
    _ilu0_triangular_solve!(P, work)
    @inbounds for j in 1:n
        y[j] = colscale[j] * work[j]
    end
    return y
end

function LinearAlgebra.ldiv!(
        y::AbstractVector, P::ILU0Preconditioner{Tv}, x::AbstractVector
    ) where {Tv}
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
    if P.match.active
        if eltype(y) === Tv
            return _ilu0_matched_triangular_solve_inplace!(P, y)
        else
            Twork = promote_type(eltype(y), Tv)
            return _ilu0_matched_triangular_solve!(P, y, Vector{Twork}(undef, n))
        end
    end
    return _ilu0_triangular_solve!(P, y)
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
    ILU0Precs(; check = false, pivot_eps = 0.0, matching_fallback = false)
    ILU0Precs{Tv, Ti}(; check = false, pivot_eps = 0.0, matching_fallback = false)

Callable preconditioner factory `(A, p) -> (Pl, I)` compatible with the `precs`
keyword of [`KrylovJL_GMRES`](@ref), [`KrylovJL_BICGSTAB`](@ref),
[`KrylovJL_FGMRES`](@ref), and other iterative solvers. `pivot_eps` and
`matching_fallback` have the same meaning as in [`ilu0`](@ref).

The factory owns an internal [`ILU0Preconditioner`](@ref) and updates it in
place with zero allocations on successful warm refactorizations whenever the
sparsity pattern, size, and element types match. Cold matching recovery after
a breakdown may allocate once and is then reused allocation-free. If the
pattern, size, or element type changes, or if a `WOperator`'s mass-matrix
diagonal presence changes on a column missing from `J`, the preconditioner is
rebuilt cleanly.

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
    pivot_eps::Float64
    matching_fallback::Bool
end

function ILU0Precs(; check::Bool = false, pivot_eps::Real = 0.0, matching_fallback::Bool = false)
    pivot_eps >= 0 || throw(ArgumentError("pivot_eps must be non-negative"))
    return ILU0Precs{Nothing, Nothing, Any}(
        nothing, check, Float64(pivot_eps), matching_fallback
    )
end
function ILU0Precs{Tv, Ti}(;
        check::Bool = false, pivot_eps::Real = 0.0, matching_fallback::Bool = false
    ) where {Tv, Ti <: Integer}
    pivot_eps >= 0 || throw(ArgumentError("pivot_eps must be non-negative"))
    return ILU0Precs{Tv, Ti, Union{Nothing, ILU0Preconditioner{Tv, Ti}}}(
        nothing, check, Float64(pivot_eps), matching_fallback
    )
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
        precs::ILU0Precs{Tv, Ti}, S::SparseMatrixCSC, pivot_entries = nonzeros(S)
    ) where {Tv, Ti <: Integer}
    m, n = size(S)
    if m != n
        precs.check && _ilu0_throw_nonsquare(m, n)
        return _ilu0precs_invalid!(precs)
    end
    P = precs.precon
    if P !== nothing && P.n == n && !P.inserted_diag &&
            _ilu0_same_pattern(P.src_colptr, P.src_rowval, S.colptr, rowvals(S))
        return _ilu0_factor_or_fallback!(P, S, Val(:none), nothing, precs.check)
    end
    Pnew = _ilu0_build_and_factor(
        S, Tv, Ti, Val(:none), nothing, false, precs.check && !precs.matching_fallback;
        pivot_eps = precs.pivot_eps, pivot_entries, matching_fallback = precs.matching_fallback
    )
    Pnew = _ilu0_matching_fallback(Pnew, S, Val(:none), nothing, precs.check)
    precs.precon = Pnew
    return Pnew
end

function _ilu0precs_factor_csc!(
        precs::ILU0Precs{Nothing, Nothing}, S::SparseMatrixCSC{Tv0, Ti}, pivot_entries = nonzeros(S)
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
        return _ilu0_factor_or_fallback!(P, S, Val(:none), nothing, precs.check)
    end
    Pnew = _ilu0_build_and_factor(
        S, Tv, Ti, Val(:none), nothing, false, precs.check && !precs.matching_fallback;
        pivot_eps = precs.pivot_eps, pivot_entries, matching_fallback = precs.matching_fallback
    )
    Pnew = _ilu0_matching_fallback(Pnew, S, Val(:none), nothing, precs.check)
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
            (P.match.active || _ilu0_wop_compat_uniform(P, need_diag))
        return _ilu0_factor_or_fallback!(P, J, Val(:uniform), shift, precs.check)
    end
    Pnew = _ilu0_build_and_factor(
        J, Tv, Ti, Val(:uniform), shift, need_diag, precs.check && !precs.matching_fallback;
        pivot_eps = precs.pivot_eps, matching_fallback = precs.matching_fallback
    )
    Pnew = _ilu0_matching_fallback(Pnew, J, Val(:uniform), shift, precs.check)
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
            (P.match.active || _ilu0_wop_compat_diagonal(P, mdiag))
        return _ilu0_factor_or_fallback!(P, J, Val(:diagonal), (inv_gamma, mdiag), precs.check)
    end
    any_missing, all_nonzero = _ilu0_diagonal_all_missing_nonzero(J, mdiag)
    insert_diag = any_missing && all_nonzero
    Pnew = _ilu0_build_and_factor(
        J, Tv, Ti, Val(:diagonal), (inv_gamma, mdiag), insert_diag,
        precs.check && !precs.matching_fallback;
        has_full_diag_override = !any_missing || all_nonzero,
        pivot_eps = precs.pivot_eps, matching_fallback = precs.matching_fallback
    )
    Pnew = _ilu0_matching_fallback(Pnew, J, Val(:diagonal), (inv_gamma, mdiag), precs.check)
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
            return _ilu0precs_factor_csc!(precs, S isa SparseMatrixCSC ? S : sparse(S), nonzeros(J)), I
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
            return _ilu0precs_factor_csc!(precs, S isa SparseMatrixCSC ? S : sparse(S), nonzeros(J)), I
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

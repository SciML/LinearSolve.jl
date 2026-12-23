# SPDX-FileCopyrightText: 2026 Chris Rackauckas <accounts@chrisrackauckas.com> and contributors
# SPDX-License-Identifier: MIT
#
# Solve phase: supernodal forward/back substitution over the dense panels,
# plus iterative refinement (the Schenk–Gärtner recipe for recovering
# accuracy lost to static pivot perturbation).  Single-RHS solves run through gemv-shaped
# kernels on a factor-owned workspace; multi-RHS solves run the same sweeps
# with gemm-shaped kernels over a scratch matrix grown on demand — both are
# allocation-free after warmup.
#
# Index spaces: with V = M[qf,qf] and P·V = L·U, the forward solve runs in
# factor-row space (update rows via `rowsfac`), the back solve in column space
# (U12 columns are the un-permuted column ids in `rows`).

# Supernode panels are small — for a 2D Poisson factorization the pivot block
# width `np` has mean ~12 and median 6 — so the BLAS `trsv`/`gemv` calls that
# would serve them are dominated by call overhead rather than arithmetic: a
# 12x12 unit-triangular solve (~72 flops) measured ~260 ns through BLAS.  Below
# `PANEL_BLAS_CUTOFF` the sweeps therefore use the column-oriented kernels
# below, which are the same algorithms written out with `@inbounds`/`@simd`;
# above it BLAS wins and is used unchanged.  Measured on `_solve_panels!`:
# -43 % (n=400), -40 % (n=1600), -37 % (n=3600), -35 % (n=10000), taking a
# poisson-2D k=40 solve from 124 us to ~77 us (UMFPACK 71 us, PureKLU 66 us).
# BLAS thread count is irrelevant at these sizes (123.1 us at 1 thread vs
# 122.8 us at 64).  Results are bit-comparable to the BLAS path to ~2e-16.
const PANEL_BLAS_CUTOFF = 64

# x := L11 \ x for the unit-lower-triangular pivot block stored in W[1:np,1:np]
# (column-oriented forward substitution: subtract each solved entry's column).
@inline function _unit_lower_solve!(W::AbstractMatrix{Tv}, x::AbstractVector{Tv}, np::Int) where {Tv}
    @inbounds for j in 1:np
        xj = x[j]
        iszero(xj) && continue
        @simd for i in (j + 1):np
            x[i] = muladd(-W[i, j], xj, x[i])
        end
    end
    return nothing
end

# x := U11 \ x for the upper-triangular pivot block (column-oriented backward
# substitution; the diagonal carries U's pivots).
@inline function _upper_solve!(W::AbstractMatrix{Tv}, x::AbstractVector{Tv}, np::Int) where {Tv}
    @inbounds for j in np:-1:1
        xj = x[j] / W[j, j]
        x[j] = xj
        iszero(xj) && continue
        @simd for i in 1:(j - 1)
            x[i] = muladd(-W[i, j], xj, x[i])
        end
    end
    return nothing
end

# Multi-RHS pivot-block solves.  Three backends, picked by panel width.
#
# `LinearAlgebra.ldiv!` on a triangular wrapper is not one of them: it
# heap-allocates a fixed 64 B per call on Julia 1.11 for a matrix right-hand
# side (not for a vector, and not on 1.10 or 1.12), which breaks the
# allocation-free guarantee for every panel of every sweep.
#
#   nrhs == 1                   the in-tree column kernels at every panel width.
#   no TriangularSolve          kernels through `PANEL_KERNEL_MAX_NP`, then BLAS.
#   TriangularSolve available   TriangularSolve through `PANEL_BLAS_MIN_NP`, then
#                               BLAS (apart from the one-column case above).
#
# With RecursiveFactorization loaded, SciML/LinearSolve.jl#1172 measured
# TriangularSolve through panels of width 1792.  The no-extension fallback
# stays conservative at 256.
const PANEL_KERNEL_MAX_NP = 256
const PANEL_BLAS_MIN_NP = 1792

# `trsm!` needs a BLAS element type in a strided array; everything else stays on
# the kernels, which are generic and beat the stdlib fallback for those types.
@inline _panel_blas_eligible(::Type{Tv}) where {Tv} = Tv <: LinearAlgebra.BlasFloat

@inline function _unit_lower_solve!(W::AbstractMatrix{Tv}, X::AbstractMatrix{Tv}, np::Int) where {Tv}
    @inbounds for r in axes(X, 2)
        _unit_lower_solve!(W, view(X, :, r), np)
    end
    return nothing
end

@inline function _upper_solve!(W::AbstractMatrix{Tv}, X::AbstractMatrix{Tv}, np::Int) where {Tv}
    @inbounds for r in axes(X, 2)
        _upper_solve!(W, view(X, :, r), np)
    end
    return nothing
end

# `trsm!` for the BLAS element types; anything else keeps the kernels.
_panel_unit_lower_trsm!(Ws::AbstractMatrix{Tv}, Yb::AbstractMatrix{Tv}, np::Int) where {Tv} =
    _unit_lower_solve!(Ws, Yb, np)
function _panel_unit_lower_trsm!(
        Ws::StridedMatrix{Tv}, Yb::StridedMatrix{Tv}, np::Int
    ) where {Tv <: LinearAlgebra.BlasFloat}
    BLAS.trsm!('L', 'L', 'N', 'U', one(Tv), view(Ws, 1:np, 1:np), Yb)
    return nothing
end

_panel_upper_trsm!(Ws::AbstractMatrix{Tv}, Yb::AbstractMatrix{Tv}, np::Int) where {Tv} =
    _upper_solve!(Ws, Yb, np)
function _panel_upper_trsm!(
        Ws::StridedMatrix{Tv}, Yb::StridedMatrix{Tv}, np::Int
    ) where {Tv <: LinearAlgebra.BlasFloat}
    BLAS.trsm!('L', 'U', 'N', 'N', one(Tv), view(Ws, 1:np, 1:np), Yb)
    return nothing
end

function supernodal_panel_solve!(
        W::AbstractMatrix, B::AbstractMatrix, np::Integer;
        operation::Symbol, algorithm::Symbol = :auto
    )
    selected_algorithm =
        algorithm === :auto ? _panel_algorithm(W, B, Int(np), operation) : algorithm
    return supernodal_panel_solve_backend!(
        Val(selected_algorithm), W, B, Int(np); operation
    )
end

function _panel_algorithm(W::AbstractMatrix, B::AbstractMatrix, np::Int, operation::Symbol)
    operation === :factor_right_upper && return :triangularsolve
    operation === :factor_lower && return :triangularsolve
    operation === :lower || operation === :upper ||
        throw(ArgumentError("unknown supernodal panel operation: $operation"))
    if np <= PANEL_KERNEL_MAX_NP || size(B, 2) == 1 || !_panel_blas_eligible(eltype(W))
        return :kernel
    end
    return np > PANEL_BLAS_MIN_NP ? :blas : :triangularsolve
end

function supernodal_panel_solve_backend!(
        ::Val{:kernel}, W::AbstractMatrix, B::AbstractMatrix, np::Int; operation::Symbol
    )
    if operation === :lower
        _unit_lower_solve!(W, B, np)
    elseif operation === :upper
        _upper_solve!(W, B, np)
    else
        return supernodal_panel_solve_backend!(Val(:triangularsolve), W, B, np; operation)
    end
    return B
end

function supernodal_panel_solve_backend!(
        ::Val{:blas}, W::AbstractMatrix, B::AbstractMatrix, np::Int; operation::Symbol
    )
    if operation === :lower
        _panel_unit_lower_trsm!(W, B, np)
    elseif operation === :upper
        _panel_upper_trsm!(W, B, np)
    else
        return supernodal_panel_solve_backend!(Val(:triangularsolve), W, B, np; operation)
    end
    return B
end

function supernodal_panel_solve_backend!(
        ::Val{:triangularsolve}, W::AbstractMatrix, B::AbstractMatrix, np::Int; operation::Symbol
    )
    if operation === :factor_right_upper
        rdiv!(B, UpperTriangular(view(W, 1:np, 1:np)))
    elseif operation === :factor_lower
        ldiv!(UnitLowerTriangular(view(W, 1:np, 1:np)), B)
    elseif operation === :lower || operation === :upper
        return supernodal_panel_solve_backend!(Val(:blas), W, B, np; operation)
    else
        throw(ArgumentError("unknown supernodal panel operation: $operation"))
    end
    return B
end

function _panel_solve_unit_lower!(
        W::AbstractMatrix{Tv}, B::AbstractMatrix{Tv}, np::Int
    ) where {Tv}
    if np <= PANEL_KERNEL_MAX_NP || size(B, 2) == 1 || !_panel_blas_eligible(Tv)
        _unit_lower_solve!(W, B, np)
    elseif np > PANEL_BLAS_MIN_NP
        _panel_unit_lower_trsm!(W, B, np)
    else
        supernodal_panel_solve_backend!(Val(:triangularsolve), W, B, np; operation = :lower)
    end
    return B
end

function _panel_solve_upper!(
        W::AbstractMatrix{Tv}, B::AbstractMatrix{Tv}, np::Int
    ) where {Tv}
    if np <= PANEL_KERNEL_MAX_NP || size(B, 2) == 1 || !_panel_blas_eligible(Tv)
        _upper_solve!(W, B, np)
    elseif np > PANEL_BLAS_MIN_NP
        _panel_upper_trsm!(W, B, np)
    else
        supernodal_panel_solve_backend!(Val(:triangularsolve), W, B, np; operation = :upper)
    end
    return B
end

# t := A * x for the L21 block W[np+1:np+nu, 1:np] (column-oriented gemv).
@inline function _panel_gemv!(
        t::AbstractVector{Tv}, W::AbstractMatrix{Tv}, x::AbstractVector{Tv},
        np::Int, nu::Int
    ) where {Tv}
    @inbounds for k in 1:nu
        t[k] = zero(Tv)
    end
    @inbounds for j in 1:np
        xj = x[j]
        iszero(xj) && continue
        @simd for k in 1:nu
            t[k] = muladd(W[np + k, j], xj, t[k])
        end
    end
    return nothing
end

# x := x - Z * t for the U12 block (column-oriented gemv, accumulating into x).
@inline function _panel_gemv_sub!(
        x::AbstractVector{Tv}, Z::AbstractMatrix{Tv}, t::AbstractVector{Tv},
        np::Int, nu::Int
    ) where {Tv}
    @inbounds for k in 1:nu
        tk = t[k]
        iszero(tk) && continue
        @simd for i in 1:np
            x[i] = muladd(-Z[i, k], tk, x[i])
        end
    end
    return nothing
end

# Ensure the panel scratch can hold the widest update-row set times `nrhs`.
# Called once per solve so the sweeps below carry no growth branch and are
# provably allocation-free (see the AllocCheck test in test/qa/allocations.jl).
@inline function _ensure_panel_scratch!(F::SupernodalLUFactor, nrhs::Int)
    need = F.sym.maxnu * nrhs
    length(F.gbuf) < need && resize!(F.gbuf, need)
    return nothing
end

# y := U \ (L \ (P * y)) in permuted space; y enters as V-row-ordered rhs.
# Precondition: `_ensure_panel_scratch!(F, 1)` has been called.
function _solve_panels!(y::AbstractVector{Tv}, F::SupernodalLUFactor{Tv}) where {Tv}
    sym = F.sym
    sstart = sym.sstart
    nsuper = length(sstart) - 1
    buf = F.gbuf
    @inbounds for s in 1:nsuper                       # L c = y  (forward)
        c1 = sstart[s]
        c2 = sstart[s + 1] - 1
        np = c2 - c1 + 1
        Rf = F.rowsfac[s]
        nu = length(Rf)
        Ws = F.W[s]
        xb = view(y, c1:c2)
        if np < PANEL_BLAS_CUTOFF
            _unit_lower_solve!(Ws, xb, np)
        else
            ldiv!(UnitLowerTriangular(view(Ws, 1:np, 1:np)), xb)
        end
        if nu > 0
            t = view(buf, 1:nu)
            if np < PANEL_BLAS_CUTOFF
                _panel_gemv!(t, Ws, xb, np, nu)
            else
                mul!(t, view(Ws, (np + 1):(np + nu), 1:np), xb)
            end
            @simd for k in 1:nu
                y[Rf[k]] -= t[k]
            end
        end
    end
    @inbounds for s in nsuper:-1:1                    # U z = c  (backward)
        c1 = sstart[s]
        c2 = sstart[s + 1] - 1
        np = c2 - c1 + 1
        R = sym.rows[s]
        nu = length(R)
        Ws = F.W[s]
        xb = view(y, c1:c2)
        if nu > 0
            t = view(buf, 1:nu)
            @simd for k in 1:nu
                t[k] = y[R[k]]
            end
            if np < PANEL_BLAS_CUTOFF
                _panel_gemv_sub!(xb, F.Z[s], t, np, nu)
            else
                mul!(xb, F.Z[s], t, -one(Tv), one(Tv))
            end
        end
        if np < PANEL_BLAS_CUTOFF
            _upper_solve!(Ws, xb, np)
        else
            ldiv!(UpperTriangular(view(Ws, 1:np, 1:np)), xb)
        end
    end
    return y
end

# Multi-RHS variant: same sweeps with gemm-shaped updates on an n×nrhs block.
# Precondition: `_ensure_panel_scratch!(F, nrhs)` has been called.
function _solve_panels!(Y::AbstractMatrix{Tv}, F::SupernodalLUFactor{Tv}) where {Tv}
    sym = F.sym
    sstart = sym.sstart
    nsuper = length(sstart) - 1
    nrhs = size(Y, 2)
    buf = F.gbuf
    @inbounds for s in 1:nsuper                       # forward
        c1 = sstart[s]
        c2 = sstart[s + 1] - 1
        np = c2 - c1 + 1
        Rf = F.rowsfac[s]
        nu = length(Rf)
        Ws = F.W[s]
        Yb = view(Y, c1:c2, :)
        _panel_solve_unit_lower!(Ws, Yb, np)
        if nu > 0
            T = reshape(view(buf, 1:(nu * nrhs)), nu, nrhs)
            mul!(T, view(Ws, (np + 1):(np + nu), 1:np), Yb)
            for r in 1:nrhs, k in 1:nu
                Y[Rf[k], r] -= T[k, r]
            end
        end
    end
    @inbounds for s in nsuper:-1:1                    # backward
        c1 = sstart[s]
        c2 = sstart[s + 1] - 1
        np = c2 - c1 + 1
        R = sym.rows[s]
        nu = length(R)
        Ws = F.W[s]
        Yb = view(Y, c1:c2, :)
        if nu > 0
            T = reshape(view(buf, 1:(nu * nrhs)), nu, nrhs)
            for r in 1:nrhs, k in 1:nu
                T[k, r] = Y[R[k], r]
            end
            mul!(Yb, F.Z[s], T, -one(Tv), one(Tv))
        end
        _panel_solve_upper!(Ws, Yb, np)
    end
    return Y
end

@inline function _check_solve_args(x::AbstractVector, F::SupernodalLUFactor, b::AbstractVector)
    require_one_based_indexing(x, b)
    n = F.sym.n
    if length(x) != n || length(b) != n
        throw(DimensionMismatch("length(b) = $(length(b)), length(x) = $(length(x)), but the factorization is $(n)×$(n)"))
    end
    return nothing
end

# x .= A \ b through the factorization (no refinement).  With matching the
# factorized matrix is M = (Dr·A·Dc)[σ,:], so gather picks up σ and Dr, and
# the scatter applies Dc.  Safe when x aliases b (b is fully read first).
function _solve_once!(x::AbstractVector{Tv}, F::SupernodalLUFactor{Tv}, b::AbstractVector) where {Tv}
    _check_solve_args(x, F, b)
    n = F.sym.n
    y = F.work
    p = F.p
    qf = F.sym.qf
    rp = F.rowperm
    Rs = F.Rs
    Cs = F.Cs
    _ensure_panel_scratch!(F, 1)
    @inbounds for k in 1:n
        i = rp[p[k]]
        y[k] = Rs[i] * b[i]
    end
    _solve_panels!(y, F)
    @inbounds for j in 1:n
        jq = qf[j]
        x[jq] = Cs[jq] * y[j]
    end
    return x
end

# Grow-on-demand multi-RHS workspace (reallocates only when nrhs exceeds every
# earlier solve).
function _scratch_mat!(F::SupernodalLUFactor{Tv}, nrhs::Int) where {Tv}
    S = F.solve_scratch
    if size(S, 2) < nrhs
        S = Matrix{Tv}(undef, F.sym.n, nrhs)
        F.solve_scratch = S
    end
    return view(S, :, 1:nrhs)
end

@inline function _check_solve_args(X::AbstractMatrix, F::SupernodalLUFactor, B::AbstractMatrix)
    require_one_based_indexing(X, B)
    n = F.sym.n
    if size(X, 1) != n || size(B, 1) != n || size(X, 2) != size(B, 2)
        throw(DimensionMismatch("size(B) = $(size(B)), size(X) = $(size(X)), but the factorization is $(n)×$(n)"))
    end
    return nothing
end

function _solve_once!(X::AbstractMatrix{Tv}, F::SupernodalLUFactor{Tv}, B::AbstractMatrix) where {Tv}
    _check_solve_args(X, F, B)
    n = F.sym.n
    nrhs = size(B, 2)
    Y = _scratch_mat!(F, nrhs)
    _ensure_panel_scratch!(F, nrhs)
    p = F.p
    qf = F.sym.qf
    rp = F.rowperm
    Rs = F.Rs
    Cs = F.Cs
    @inbounds for r in 1:nrhs, k in 1:n
        i = rp[p[k]]
        Y[k, r] = Rs[i] * B[i, r]
    end
    _solve_panels!(Y, F)
    @inbounds for r in 1:nrhs, j in 1:n
        jq = qf[j]
        X[jq, r] = Cs[jq] * Y[j, r]
    end
    return X
end

# `Base.mightalias` can report two views of one array as distinct when either selects with
# `CartesianIndex`es, so those are compared by the memory they come from instead.
_integer_selectors(x) = true
function _integer_selectors(x::SubArray)
    return all(i -> i isa Union{Integer, AbstractArray{<:Integer}}, parentindices(x))
end
function _mightalias(x, b)
    _integer_selectors(x) && _integer_selectors(b) && return Base.mightalias(x, b)
    return invoke(Base.mightalias, Tuple{AbstractArray, AbstractArray}, x, b)
end

# `Diagonal` has no `dataids` of its own, so `mightalias` never sees its storage.
_mightalias(x, b::LinearAlgebra.Diagonal) = _mightalias(x, parent(b))

# `mightalias` cannot tell two column selections of one matrix apart, and gives up on rows
# selected by vectors. Two views of one matrix are distinct if their rows or columns are. Only
# selectors that each index one dimension qualify, so that the two views' selectors line up.
const _LineSelector = Union{AbstractVector{<:Integer}, AbstractVector{CartesianIndex{1}}}
const _MatrixView = SubArray{<:Any, 2, <:Matrix, <:Tuple{_LineSelector, _LineSelector}}

_disjoint_views(X, B) = false
function _disjoint_views(X::_MatrixView, B::_MatrixView)
    # Separate matrices stay distinct even when the views share a selector vector.
    parent(X) === parent(B) || return !Base.mightalias(parent(X), parent(B))
    return any(map(_disjoint_selectors, parentindices(X), parentindices(B)))
end

# A `CartesianIndex{1}` never compares equal to the same integer position.
_positions(i::AbstractVector{<:Integer}) = i
_positions(i::AbstractVector{CartesianIndex{1}}) = reinterpret(Int, i)

# Allocation-free: unsorted selectors with interleaved ranges count as overlapping.
_disjoint_selectors(a, b) = _disjoint_positions(_positions(a), _positions(b))
function _disjoint_positions(a, b)
    (isempty(a) || isempty(b)) && return true
    (lo_a, hi_a), (lo_b, hi_b) = extrema(a), extrema(b)
    (hi_a < lo_b || hi_b < lo_a) && return true
    up_a, up_b = issorted(a), issorted(b)
    (up_a || issorted(a; rev = true)) && (up_b || issorted(b; rev = true)) || return false
    # Walk both from their smallest element.
    i, di = up_a ? (firstindex(a), 1) : (lastindex(a), -1)
    j, dj = up_b ? (firstindex(b), 1) : (lastindex(b), -1)
    while checkbounds(Bool, a, i) && checkbounds(Bool, b, j)
        a[i] == b[j] && return false
        a[i] < b[j] ? (i += di) : (j += dj)
    end
    return true
end

# A function barrier, so that `B` has one type in the loop whether or not it was copied. Writing
# `X` leaves `B` intact unless they are one array, so the columns need no alias check of their own.
function _refine_columns!(X, F::SupernodalLUFactor, B, nref::Integer)
    for r in 1:size(B, 2)
        x, b = view(X, :, r), view(B, :, r)
        X === B ? _refine_solve!(x, F, b, nref) : _refine_distinct!(x, F, b, nref)
    end
    return X
end

# Refinement exists to recover the accuracy lost to *perturbed* pivots.  MC64
# matching improves conditioning rather than degrading it, so a matched factor
# with no perturbed pivot needs none — refining there measured a 2.0-2.2x cost
# per solve for a residual change of ~1.5e-15 -> 7e-16.
_auto_refine(F::SupernodalLUFactor) = F.nperturbed > 0 ? 3 : 0

# Dispatch on the `refine` type rather than branching on its value: a value
# branch leaves `Int(refine::Symbol)` reachable, which is both a runtime
# dispatch and a MethodError instead of a usable message for a bad symbol.
_refine_steps(::SupernodalLUFactor, refine::Integer) = Int(refine)
function _refine_steps(F::SupernodalLUFactor, refine::Symbol)
    refine === :auto ||
        throw(ArgumentError("`refine` must be `:auto` or an integer number of steps"))
    return _auto_refine(F)
end

"""
    solve!(x, F::SupernodalLUFactor, b; refine=:auto) -> x
    solve(F::SupernodalLUFactor, b; refine=:auto) -> x

Solve `A x = b` (also accepts matrix right-hand sides).  `refine` is the
number of iterative-refinement steps; `:auto` refines (up to 3 steps,
stopping early on stagnation) whenever the factorization was numerically
delicate — static pivot perturbation occurred or MC64 matching preprocessing
was applied — and does 0 steps otherwise.  This is the accuracy-recovery
mechanism the Schenk–Gärtner method prescribes for restricted pivoting.  Unrefined solves reuse
the factor's workspaces once they are large enough.  Some refined solves allocate a copy of the
right-hand side when it may share storage with the destination.  A destination with repeated
storage, such as a view selecting one column twice, is not supported.  Storage shared through a
view of a `Diagonal` or through a `Bidiagonal` band is not detected.
"""
function solve!(
        x::AbstractVector{Tv}, F::SupernodalLUFactor{Tv}, b::AbstractVector;
        refine::Union{Symbol, Integer} = :auto
    ) where {Tv}
    _refine_solve!(x, F, b, _refine_steps(F, refine))
    return x
end

# A copy of `b` in its own eltype: converting a wider one to `Tv` can overflow before the
# row scaling brings it into range.
_copy_rhs!(F::SupernodalLUFactor{Tv}, b::AbstractVector{Tv}) where {Tv} = copyto!(F.btmp, b)
_copy_rhs!(::SupernodalLUFactor, b::AbstractVector) = Vector(b)
# The column-by-column path leaves the matrix workspace free to hold the copy.
function _copy_rhs!(F::SupernodalLUFactor{Tv}, B::AbstractMatrix{Tv}) where {Tv}
    return copyto!(_scratch_mat!(F, size(B, 2)), B)
end
_copy_rhs!(::SupernodalLUFactor, B::AbstractMatrix) = copy(B)

# Solve with up to `nref` refinement steps. Returns `true` if a step was rejected
# because it did not lower the residual.
function _refine_solve!(
        x::AbstractVector{Tv}, F::SupernodalLUFactor{Tv}, b::AbstractVector, nref::Integer
    ) where {Tv}
    # The residuals need the right-hand side after `x` has been written.
    if nref > 0 && _mightalias(x, b)
        _check_solve_args(x, F, b)                   # the copy would hide a bad `b`
        return _refine_distinct!(x, F, _copy_rhs!(F, b), nref)
    end
    return _refine_distinct!(x, F, b, nref)
end

# The steps of `_refine_solve!` once writing `x` leaves `b` intact; also a function
# barrier, so that `b` has one type here.
function _refine_distinct!(
        x::AbstractVector{Tv}, F::SupernodalLUFactor{Tv}, b::AbstractVector, nref::Integer
    ) where {Tv}
    _solve_once!(x, F, b)
    rejected = false
    if nref > 0
        r = F.ir_r
        dx = F.ir_dx
        copyto!(r, b)
        mul!(r, F.A, x, -one(Tv), one(Tv))           # r = b - A x
        rn = norm(r)
        for _ in 1:nref
            (iszero(rn) || !isfinite(rn)) && break   # converged, or residual overflowed
            _solve_once!(dx, F, r)
            dx .+= x                                 # candidate; x is kept until accepted
            copyto!(r, b)
            mul!(r, F.A, dx, -one(Tv), one(Tv))
            rn_new = norm(r)
            if !(rn_new < rn)                        # not better (or NaN): keep x
                rejected = true
                break
            end
            copyto!(x, dx)
            stagnated = rn_new >= 0.5 * rn
            rn = rn_new
            stagnated && break
        end
    end
    return rejected
end

function solve!(
        X::AbstractMatrix{Tv}, F::SupernodalLUFactor{Tv}, B::AbstractMatrix;
        refine::Union{Symbol, Integer} = :auto
    ) where {Tv}
    _check_solve_args(X, F, B)
    nref = _refine_steps(F, refine)
    if nref == 0
        return _solve_once!(X, F, B)
    end
    # Writing one column of `X` must not change a later column of `B`. When `X === B`
    # each column aliases only itself, which the vector solve handles.
    if X !== B && _mightalias(X, B) && !_disjoint_views(X, B)
        return _refine_columns!(X, F, _copy_rhs!(F, B), nref)
    end
    return _refine_columns!(X, F, B, nref)           # refined: column-by-column
end

function solve(F::SupernodalLUFactor{Tv}, b::AbstractVecOrMat; kwargs...) where {Tv}
    x = similar(b, promote_type(Tv, eltype(b)))
    return solve!(x, F, b; kwargs...)
end

function LinearAlgebra.ldiv!(
        x::AbstractVecOrMat, F::SupernodalLUFactor, b::AbstractVecOrMat
    )
    return solve!(x, F, b)
end

function LinearAlgebra.ldiv!(F::SupernodalLUFactor{Tv}, b::AbstractVector) where {Tv}
    require_one_based_indexing(b)
    n = F.sym.n
    length(b) == n ||
        throw(DimensionMismatch("length(b) = $(length(b)), but the factorization is $(n)×$(n)"))
    copyto!(F.btmp, b)
    return solve!(b, F, F.btmp)
end

function LinearAlgebra.ldiv!(F::SupernodalLUFactor{Tv}, B::AbstractMatrix) where {Tv}
    require_one_based_indexing(B)
    n = F.sym.n
    size(B, 1) == n ||
        throw(DimensionMismatch("size(B) = $(size(B)), but the factorization is $(n)×$(n)"))
    for r in 1:size(B, 2)
        br = view(B, :, r)
        copyto!(F.btmp, br)
        solve!(br, F, F.btmp)
    end
    return B
end

Base.:\(F::SupernodalLUFactor, b::AbstractVecOrMat) = solve(F, b)

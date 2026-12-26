# SPDX-FileCopyrightText: 2026 Chris Rackauckas <accounts@chrisrackauckas.com> and contributors
# SPDX-License-Identifier: MIT
#
# Solves.  Right-hand sides are processed as blocks (one column per RHS), so
# every per-front operation is a dense GEMM / triangular solve.
#
# B = A (the default, any shape): with the column singletons first,
#     A ~ [R11 R12; 0 A22],
# the singleton rows can be satisfied exactly for any x2, so the least-squares
# problem is A22 x2 ≈ b2 — x2[q] = R⁻¹ (Qᴴb2)[rows of R], Qᴴ applied front by
# front in postorder on the slot vector, R back-substituted in reverse — then
# x1 = R11⁻¹ (b1 - R12 x2) by substitution.  Dead columns get zero (Heath's
# basic solution, as SPQR).
#
# B = Aᴴ (`wide = :minnorm`; B[:, q] = QR, so A[q, :] = Rᴴ Qᴴ): with L the live part of Rᴴ
# (square lower triangular) and E the rows of Rᴴ at dead columns (equations of
# dependent rows of A), A[q, :] x = b[q] becomes, for x = Q y with y on the
# live rows of R,
#     L y ≈ c₁,   E y ≈ c₂.
# Full row rank (no E): y = L⁻¹ c₁, the minimum-norm solution.  Otherwise y is
# the least-squares solution of the retained rows of R transposed and
# conjugated, including the equations at dead columns.  That auxiliary sparse
# QR is cached on the factor and rebuilt with each numeric factorization.
# Scatter y into the live slots and apply Q.  Since x = Q y stays in the range
# of the live columns of Aᴴ, this is the minimum-norm least-squares solution.

mutable struct SNQRSolveWS{T}
    W::Matrix{T}
    C::Matrix{T}
    Y::Matrix{T}
    Z::Matrix{T}
    U::Matrix{T}
end

function _ensure_rhs!(F::SupernodalQRFactor{Tv}, k::Int) where {Tv}
    size(F.C, 2) >= k && return F
    sym = F.sym
    F.W = Matrix{Tv}(undef, sym.m, k)
    F.C = Matrix{Tv}(undef, sym.nmf, k)
    F.Y = Matrix{Tv}(undef, max(F.maxmf, 1), k)
    F.Z = Matrix{Tv}(undef, max(sym.maxnp, 1), k)
    F.U = Matrix{Tv}(undef, max(sym.maxnu, 1), k)
    return F
end

function _ensure_ws!(F::SupernodalQRFactor{Tv}, ::Type{Tv}, k::Int) where {Tv}
    _ensure_rhs!(F, k)
    if size(F.Y, 1) < max(F.maxmf, 1)
        F.Y = Matrix{Tv}(undef, max(F.maxmf, 1), size(F.Y, 2))
    end
    return F
end

function _ensure_ws!(F::SupernodalQRFactor, ::Type{T}, k::Int) where {T}
    ws = F.mixed
    yrows = max(F.maxmf, 1)
    if !(ws isa SNQRSolveWS{T}) || size(ws.C, 2) < k || size(ws.Y, 1) < yrows
        kk = ws isa SNQRSolveWS{T} ? max(k, size(ws.C, 2)) : k
        kk = max(kk, 1)
        sym = F.sym
        F.mixed = SNQRSolveWS{T}(
            Matrix{T}(undef, sym.m, kk),
            Matrix{T}(undef, sym.nmf, kk),
            Matrix{T}(undef, yrows, kk),
            Matrix{T}(undef, max(sym.maxnp, 1), kk),
            Matrix{T}(undef, max(sym.maxnu, 1), kk),
        )
    end
    return F.mixed
end

# Workspace views shaped like the right-hand-side block: vectors for a single
# right-hand side, so the per-front products are BLAS-2 (gemv/trsv) rather
# than one-column BLAS-3 calls.
_zview(ws, n::Int, ::AbstractVector) = view(ws.Z, 1:n, 1)
_zview(ws, n::Int, C::AbstractMatrix) = view(ws.Z, 1:n, 1:size(C, 2))
_uview(ws, n::Int, ::AbstractVector) = view(ws.U, 1:n, 1)
_uview(ws, n::Int, C::AbstractMatrix) = view(ws.U, 1:n, 1:size(C, 2))
_bview(M::Matrix, ::AbstractVector) = view(M, :, 1)
_bview(M::Matrix, B::AbstractMatrix) = view(M, :, 1:size(B, 2))

# Apply Q_sᴴ (adj) or Q_s to the slot rows of W for every front: postorder
# for Qᴴ = Q_Sᴴ ⋯ Q_1ᴴ, reverse postorder for Q = Q_1 ⋯ Q_S.
function _apply_q!(F::SupernodalQRFactor, ws, W::AbstractVecOrMat, adj::Bool)
    ns = length(F.sym.sstart) - 1
    for ss in 1:ns
        _apply_front_q!(W, F, ws, adj ? ss : ns - ss + 1, adj)
    end
    return W
end

function _apply_front_q!(W::AbstractVecOrMat, F::SupernodalQRFactor, ws, s::Int, adj::Bool)
    nr = F.nrefl[s]
    nr == 0 && return W
    g = F.frows[s]
    mf = length(g)
    Fs = F.fronts[s]
    tau = F.tau[s]
    hc = F.hcol[s]
    ve = F.vend[s]
    k = size(W, 2)
    Y = view(ws.Y, 1:mf, 1:k)
    @inbounds for c in 1:k, i in 1:mf
        Y[i, c] = W[g[i], c]
    end
    @inbounds for c in 1:k, kk in 1:nr
        q = adj ? kk : nr - kk + 1
        j = hc[q]
        τ = adj ? conj(tau[q]) : tau[q]
        iszero(τ) && continue
        last = ve[q]                 # the reflector's staircase end
        mx = abs(Y[q, c])
        for i in (q + 1):last
            mx = max(mx, abs(Y[i, c]))
        end
        Tr = typeof(mx)
        ys = one(Tr)
        if isfinite(mx) && mx > sqrt(floatmax(Tr))
            ys = ldexp(one(Tr), exponent(mx))
        end
        acc = Y[q, c] / ys
        @simd for i in (q + 1):last
            acc += conj(Fs[i, j]) * (Y[i, c] / ys)
        end
        acc *= τ
        acc *= ys
        Y[q, c] -= acc
        @simd for i in (q + 1):last
            Y[i, c] -= Fs[i, j] * acc
        end
    end
    @inbounds for c in 1:k, i in 1:mf
        W[g[i], c] = Y[i, c]
    end
    return W
end

# Live R rows read from / written to their slots, indexed by pivot column.
function _slots_to_cols!(C::AbstractVecOrMat, F::SupernodalQRFactor, W::AbstractVecOrMat)
    sym = F.sym
    @inbounds for s in 1:(length(sym.sstart) - 1)
        c1 = sym.sstart[s]
        g = F.frows[s]
        hc = F.hcol[s]
        for q in 1:F.npiv[s], c in axes(C, 2)
            C[c1 + hc[q] - 1, c] = W[g[q], c]
        end
    end
    return C
end

function _cols_to_slots!(W::AbstractVecOrMat, F::SupernodalQRFactor, C::AbstractVecOrMat)
    sym = F.sym
    fill!(W, zero(eltype(W)))
    @inbounds for s in 1:(length(sym.sstart) - 1)
        c1 = sym.sstart[s]
        g = F.frows[s]
        hc = F.hcol[s]
        for q in 1:F.npiv[s], c in axes(C, 2)
            W[g[q], c] = C[c1 + hc[q] - 1, c]
        end
    end
    return W
end

# R x = c in place: on entry C[pivot column of each live R row] holds its
# right-hand side; on exit C holds x (dead columns zero).
function _r_backward!(C::AbstractVecOrMat, F::SupernodalQRFactor, ws)
    Tv = eltype(C)
    sym = F.sym
    k = size(C, 2)
    @inbounds for s in (length(sym.sstart) - 1):-1:1
        c1 = sym.sstart[s]
        np = sym.sstart[s + 1] - c1
        npv = F.npiv[s]
        if npv == 0
            for c in 1:k, a in 1:np
                C[c1 + a - 1, c] = zero(Tv)
            end
            continue
        end
        hc = F.hcol[s]
        Z = _zview(ws, npv, C)
        for c in 1:k, q in 1:npv
            Z[q, c] = C[c1 + hc[q] - 1, c]
        end
        Rp = F.Rp[s]
        if !isempty(Rp)
            # packed live rows: [R11 | R12] over live columns only
            rc = F.Rcols[s]
            nl = length(rc)
            if nl > 0
                Ub = _uview(ws, nl, C)
                for c in 1:k, t in 1:nl
                    Ub[t, c] = C[rc[t], c]
                end
                mul!(Z, view(Rp, :, (npv + 1):(npv + nl)), Ub, -one(Tv), one(Tv))
            end
            ldiv!(UpperTriangular(view(Rp, :, 1:npv)), Z)
            for c in 1:k, a in 1:np
                C[c1 + a - 1, c] = zero(Tv)
            end
            for c in 1:k, q in 1:npv
                C[c1 + hc[q] - 1, c] = Z[q, c]
            end
            continue
        end
        U = sym.cols[s]
        nu = length(U)
        Fs = F.fronts[s]
        if nu > 0
            Ub = _uview(ws, nu, C)
            for c in 1:k, t in 1:nu
                Ub[t, c] = C[U[t], c]
            end
            mul!(Z, view(Fs, 1:npv, (np + 1):(np + nu)), Ub, -one(Tv), one(Tv))
        end
        if npv == np
            ldiv!(UpperTriangular(view(Fs, 1:np, 1:np)), Z)
        else
            for q in npv:-1:1
                j = hc[q]
                piv = Fs[q, j]
                for c in 1:k
                    zq = Z[q, c] / piv
                    Z[q, c] = zq
                    for q2 in 1:(q - 1)
                        Z[q2, c] -= Fs[q2, j] * zq
                    end
                end
            end
        end
        for c in 1:k, a in 1:np
            C[c1 + a - 1, c] = zero(Tv)
        end
        for c in 1:k, q in 1:npv
            C[c1 + hc[q] - 1, c] = Z[q, c]
        end
    end
    return C
end

# Rᴴ y = c in place, column by column in postorder: on exit C[pivot column of
# each live R row] holds y, and C at each dead column holds what is left of
# its equation, c_dead - (E y).
function _rh_forward!(C::AbstractVecOrMat, F::SupernodalQRFactor, ws)
    sym = F.sym
    k = size(C, 2)
    @inbounds for s in 1:(length(sym.sstart) - 1)
        npv = F.npiv[s]
        npv == 0 && continue
        c1 = sym.sstart[s]
        np = sym.sstart[s + 1] - c1
        U = sym.cols[s]
        nu = length(U)
        Fs = F.fronts[s]
        hc = F.hcol[s]
        Z = _zview(ws, npv, C)
        if npv == np
            for c in 1:k, a in 1:np
                Z[a, c] = C[c1 + a - 1, c]
            end
            ldiv!(UpperTriangular(view(Fs, 1:np, 1:np))', Z)
        else
            for q in 1:npv
                j = hc[q]
                piv = conj(Fs[q, j])
                for c in 1:k
                    zq = C[c1 + j - 1, c] / piv
                    Z[q, c] = zq
                    for t in (j + 1):np
                        C[c1 + t - 1, c] -= conj(Fs[q, t]) * zq
                    end
                end
            end
        end
        if nu > 0
            Ub = _uview(ws, nu, C)
            mul!(Ub, view(Fs, 1:npv, (np + 1):(np + nu))', Z)
            for c in 1:k, t in 1:nu
                C[U[t], c] -= Ub[t, c]
            end
        end
        for c in 1:k, q in 1:npv
            C[c1 + hc[q] - 1, c] = Z[q, c]
        end
    end
    return C
end

function _build_minnorm_aux!(F::SupernodalQRFactor)
    if !F.sym.transposed || isempty(F.dead) || !F.finite
        F.aux = nothing
        return F
    end
    live = findall(==(0), F.deadidx)
    if isempty(live)
        F.aux = nothing
        return F
    end
    R = _extract_R(F)
    M = sparse(R[live, :]')
    smax = maximum(j -> F.colscale[j], F.sym.qf)
    rows = rowvals(M)
    vals = nonzeros(M)
    @inbounds for p in eachindex(vals)
        vals[p] *= F.colscale[F.sym.qf[rows[p]]] / smax
    end
    F.aux = snqr(M; wide = :basic)
    return F
end

function _check_dims(F::SupernodalQRFactor, x::AbstractVecOrMat, b::AbstractVecOrMat)
    m, n = size(F)
    size(b, 1) == m || throw(DimensionMismatch("b has $(size(b, 1)) rows, expected $m"))
    size(x, 1) == n || throw(DimensionMismatch("x has $(size(x, 1)) rows, expected $n"))
    size(x, 2) == size(b, 2) || throw(DimensionMismatch("x and b have different numbers of columns"))
    return nothing
end

@inline function _scaled_rhs(v, s)
    return isone(s) ? v : v / s
end

# Power-of-two RHS scale used only when every nonzero entry survives the
# division; mixed tiny entries stay unscaled so they are not flushed to zero.
function _safe_rhs_scale(B::AbstractVecOrMat)
    Tr = real(float(eltype(B)))
    mx = zero(Tr)
    mn = Tr(Inf)
    @inbounds for v in B
        a = Tr(abs(v))
        isfinite(a) || return one(Tr)
        iszero(a) && continue
        mx = max(mx, a)
        mn = min(mn, a)
    end
    (iszero(mx) || mx <= sqrt(floatmax(Tr))) && return one(Tr)
    s = ldexp(one(Tr), exponent(mx))
    iszero(mn / s) && return one(Tr)
    return s
end

function _unscale_cols!(X::AbstractVecOrMat, F::SupernodalQRFactor)
    cs = F.colscale
    @inbounds for c in 1:size(X, 2), j in 1:size(X, 1)
        s = cs[j]
        isone(s) || (X[j, c] /= s)
    end
    return X
end

function _scale_rhs_sol!(X::AbstractVecOrMat, sb)
    isone(sb) && return X
    @inbounds for c in 1:size(X, 2), j in 1:size(X, 1)
        X[j, c] *= sb
    end
    return X
end

function _solve_block!(X::AbstractVecOrMat, F::SupernodalQRFactor{Tv}, B::AbstractVecOrMat) where {Tv}
    T = promote_type(Tv, eltype(B), eltype(X))
    sym = F.sym
    qf = sym.qf
    k = size(B, 2)
    ws = _ensure_ws!(F, T, k)
    W = _bview(ws.W, B)
    C = _bview(ws.C, B)
    if sym.transposed
        if F.aux === nothing
            @inbounds for c in 1:k, i in eachindex(qf)
                j = qf[i]
                C[i, c] = _scaled_rhs(B[j, c], F.colscale[j])
            end
        else
            smax = maximum(j -> F.colscale[j], qf)
            @inbounds for c in 1:k, i in eachindex(qf)
                C[i, c] = _scaled_rhs(B[qf[i], c], smax)
            end
        end
        sb = _safe_rhs_scale(C)
        if !isone(sb)
            @inbounds for c in 1:k, i in eachindex(qf)
                C[i, c] = _scaled_rhs(C[i, c], sb)
            end
        end
        if F.aux === nothing
            if isempty(F.dead)
                _rh_forward!(C, F, ws)
            else
                fill!(C, zero(T))
            end
        else
            Ylive = F.aux \ C
            fill!(C, zero(T))
            livek = 0
            if C isa AbstractVector
                @inbounds for i in 1:sym.nmf
                    F.deadidx[i] == 0 || continue
                    livek += 1
                    C[i] = Ylive[livek]
                end
            else
                @inbounds for i in 1:sym.nmf
                    F.deadidx[i] == 0 || continue
                    livek += 1
                    for c in 1:k
                        C[i, c] = Ylive[livek, c]
                    end
                end
            end
        end
        _cols_to_slots!(W, F, C)
        _apply_q!(F, ws, W, false)
        copyto!(X, W)
        _scale_rhs_sol!(X, sb)
    else
        sb = _safe_rhs_scale(B)
        @inbounds for c in 1:k, i in axes(B, 1)
            W[i, c] = _scaled_rhs(B[i, c], sb)
        end
        _apply_q!(F, ws, W, true)
        _slots_to_cols!(C, F, W)
        _r_backward!(C, F, ws)
        @inbounds for c in 1:k
            for i in eachindex(qf)
                X[qf[i], c] = C[i, c]
            end
            for j in sym.ecol
                X[j, c] = zero(eltype(X))
            end
        end
        _singleton_solve!(X, F, B, sb)
        _unscale_cols!(X, F)
        _scale_rhs_sol!(X, sb)
    end
    return X
end

# x1 = R11⁻¹ (b1 - R12 x2) by substitution over the compacted singleton rows,
# in reverse discovery order (R11 is upper triangular in that order).
# Singleton R is stored in column-scaled units, so X holds S x until
# `_unscale_cols!`.
function _singleton_solve!(
        X::AbstractVecOrMat, F::SupernodalQRFactor, B::AbstractVecOrMat, sb
    )
    sym = F.sym
    nsing = length(sym.scol)
    nsing == 0 && return X
    sptr = F.sptr
    scolx = F.scolx
    sval = F.sval
    @inbounds for c in axes(B, 2), l in nsing:-1:1
        acc = _scaled_rhs(B[sym.srow[l], c], sb)
        for p in sptr[l]:(sptr[l + 1] - 1)
            acc -= sval[p] * X[scolx[p], c]
        end
        X[sym.scol[l], c] = acc / F.spiv[l]
    end
    return X
end

function _fill_nonfinite!(x::AbstractVecOrMat)
    T = eltype(x)
    fill!(x, zero(T) / zero(T))
    return x
end

"""
    solve!(x, F::SupernodalQRFactor, b) -> x

Least-squares solution of `A x ≈ b`: a basic solution (as SPQR) when `A` is
wide or rank deficient, or the minimum-norm least-squares solution for a wide
`A` factored with `wide = :minnorm`.  `b` and `x` may be vectors or matrices.
"""
function solve!(x::AbstractVecOrMat, F::SupernodalQRFactor, b::AbstractVecOrMat)
    _check_dims(F, x, b)
    F.finite || return _fill_nonfinite!(x)
    return _solve_block!(x, F, b)
end

# A real factorization applied to a complex right-hand side: the solution map
# is real-linear, so solve the real and imaginary parts as one 2k-column block.
function solve!(
        x::AbstractVecOrMat, F::SupernodalQRFactor{Tv}, b::AbstractVecOrMat{<:Complex}
    ) where {Tv <: Real}
    _check_dims(F, x, b)
    F.finite || return _fill_nonfinite!(x)
    T = promote_type(Tv, real(eltype(b)))
    k = size(b, 2)
    B2 = Matrix{T}(undef, size(b, 1), 2k)
    @inbounds for c in 1:k, i in axes(b, 1)
        B2[i, c] = real(b[i, c])
        B2[i, k + c] = imag(b[i, c])
    end
    X2 = _solve_block!(Matrix{T}(undef, size(x, 1), 2k), F, B2)
    @inbounds for c in 1:k, i in axes(x, 1)
        x[i, c] = complex(X2[i, c], X2[i, k + c])
    end
    return x
end

function Base.:\(F::SupernodalQRFactor{Tv}, b::AbstractVector) where {Tv}
    T = promote_type(Tv, eltype(b))
    return solve!(Vector{T}(undef, size(F, 2)), F, b)
end

function Base.:\(F::SupernodalQRFactor{Tv}, B::AbstractMatrix) where {Tv}
    T = promote_type(Tv, eltype(B))
    return solve!(Matrix{T}(undef, size(F, 2), size(B, 2)), F, B)
end

LinearAlgebra.ldiv!(x::AbstractVecOrMat, F::SupernodalQRFactor, b::AbstractVecOrMat) =
    solve!(x, F, b)

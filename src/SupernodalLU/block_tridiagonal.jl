# SPDX-FileCopyrightText: 2026 Chris Rackauckas <accounts@chrisrackauckas.com> and contributors
# SPDX-License-Identifier: MIT

# The first p equations of each cell are D*x + B*y = f, with D diagonal.
# Eliminating x gives a tridiagonal chain of Q-by-Q blocks for y.
mutable struct BlockTridiagonalFactor{Ti, Q, M}
    colptr::Vector{Ti}
    rowval::Vector{Ti}
    slots::Array{Int, 3}
    step::Int
    stride::Int
    dinv::Matrix{Float64}
    top::Matrix{SVector{Q, Float64}}
    coupling::Array{SVector{Q, Float64}, 3}
    inverse::Vector{M}
    lower::Vector{M}
    inverse_upper::Vector{M}
    forward::Vector{SVector{Q, Float64}}
    trial::Vector{Float64}
    residual::Vector{Float64}
    scale::Vector{Float64}
    norminf::Float64
    active::Bool
    full::Union{Nothing, BlockTridiagonalFactor{Ti}}
end

@inline _cell(k, m, w, byfield) = byfield ? reverse(fldmod1(k, m)) : fldmod1(k, w)
@inline _index(F, i, r) = 1 + (i - 1) * F.step + (r - 1) * F.stride

function _chain_layout(A, m, w, byfield)
    p = min(w - 1, 8)
    links = 0
    directions = zeros(UInt8, m - 1)
    rows = rowvals(A)
    for col in axes(A, 2)
        j, c = _cell(col, m, w, byfield)
        for k in nzrange(A, col)
            i, r = _cell(rows[k], m, w, byfield)
            if i == j
                # Both indices cannot lie in D for an off-diagonal entry.
                r == c || (p = min(p, max(r, c) - 1))
            else
                abs(i - j) == 1 || return nothing
                p = min(p, r - 1)
                directions[min(i, j)] |= i > j ? 0x01 : 0x02
                links += 1
            end
            p > 0 && w - p <= 8 || return nothing
        end
    end
    all(==(0x03), directions) || return nothing
    return p, links
end

function chain_plan(A::SparseMatrixCSC{Float64})
    n = size(A, 1)
    size(A, 2) == n || return nothing
    for w in 2:16
        m, rem = divrem(n, w)
        m >= 2 && rem == 0 || continue
        for byfield in (false, true)
            layout = _chain_layout(A, m, w, byfield)
            layout === nothing && continue
            p, links = layout
            q = w - p
            # Wide, weakly linked cells are usually cheaper with sparse LU.
            q > 3 && links < 2q * (m - 1) && continue
            return _chain_plan(A, m, w, byfield, Val(q))
        end
    end
    return nothing
end
chain_plan(::SparseMatrixCSC) = nothing

function _chain_plan(A, m, w, byfield, q)
    rows = rowvals(A)
    slots = zeros(Int, w * w, 3, m)
    for col in axes(A, 2)
        j, c = _cell(col, m, w, byfield)
        for k in nzrange(A, col)
            i, r = _cell(rows[k], m, w, byfield)
            slots[r + w * (c - 1), j - i + 2, i] = k
        end
    end
    return _chain_storage(copy(getcolptr(A)), copy(rows), slots, byfield ? 1 : w, byfield ? m : 1, m, w, q)
end

function _chain_storage(cols, rows, slots, step, stride, m, w, ::Val{Q}) where {Q}
    n = m * w
    p = w - Q
    M = SMatrix{Q, Q, Float64, Q * Q}
    V = SVector{Q, Float64}
    return BlockTridiagonalFactor(
        cols, rows, slots, step, stride,
        Matrix{Float64}(undef, p, m), Matrix{V}(undef, p, m), Array{V}(undef, p, 3, m),
        Vector{M}(undef, m), Vector{M}(undef, m - 1), Vector{M}(undef, m - 1),
        Vector{V}(undef, m), Vector{Float64}(undef, n), Vector{Float64}(undef, n),
        Vector{Float64}(undef, n), 0.0, false, nothing
    )
end

chain_pattern_matches(F::BlockTridiagonalFactor, cols, rows) =
    F.colptr == cols && F.rowval == rows

@inline function _entry(F, values, i, band, r, c, w)
    k = @inbounds F.slots[r + w * (c - 1), band, i]
    return k == 0 ? 0.0 : @inbounds values[k]
end

@inline function _chain_band(F::BlockTridiagonalFactor{Ti, Q, M}, values, i, band) where {Ti, Q, M}
    p = size(F.dinv, 1)
    w = p + Q
    j = i + band - 2
    S = M(
        ntuple(Val(Q * Q)) do k
            c, r = fldmod1(k, Q)
            _entry(F, values, i, band, p + r, p + c, w)
        end
    )
    @inbounds for c in 1:p
        v = SVector{Q}(ntuple(r -> _entry(F, values, i, band, p + r, c, w), Val(Q)))
        F.coupling[c, band, i] = v
        S -= v * transpose(F.top[c, j])
    end
    return S
end

function chain_refactor!(F::BlockTridiagonalFactor{Ti, Q}, values, allow_full) where {Ti, Q}
    # Always retry local elimination. A coupled equation can supply a missing
    # pivot, so retain the full-cell buffers across updates of the same pattern.
    full = F.full
    full === nothing || (full.active = false)
    _chain_refactor!(F, values) && return true
    p, m = size(F.dinv)
    w = p + Q
    allow_full && w <= 8 || return false
    if full === nothing
        full = F.full = _chain_storage(F.colptr, F.rowval, F.slots, F.step, F.stride, m, w, Val(w))
    end
    full.active = _chain_refactor!(full, values)
    return full.active
end

function _chain_refactor!(F::BlockTridiagonalFactor{Ti, Q}, values) where {Ti, Q}
    fill!(F.scale, 0.0)
    @inbounds for k in 1:(F.colptr[end] - 1)
        F.scale[F.rowval[k]] += abs(values[k])
    end
    F.norminf = maximum(F.scale)
    isfinite(F.norminf) || return false
    p, m = size(F.dinv)
    w = p + Q
    limit = inv(sqrt(eps(Float64)))
    @inbounds for i in 1:m, r in 1:p
        # Bound elimination multipliers using only this pivot's row and column.
        k = _index(F, i, r)
        scale = F.scale[k]
        for j in F.colptr[k]:(F.colptr[k + 1] - 1)
            scale = max(scale, abs(values[j]))
        end
        d = inv(_entry(F, values, i, 2, r, r, w))
        abs(d) * scale < limit || return false
        F.dinv[r, i] = d
        F.top[r, i] = d * SVector{Q}(ntuple(c -> _entry(F, values, i, 2, r, p + c, w), Val(Q)))
    end
    @inbounds for i in 1:m
        D = _chain_band(F, values, i, 2)
        if i > 1
            L = _chain_band(F, values, i, 1)
            F.lower[i - 1] = L
            D -= L * F.inverse_upper[i - 1]
        end
        Di = inv(D)
        maximum(abs, D) * maximum(abs, Di) < limit || return false
        F.inverse[i] = Di
        if i < m
            F.inverse_upper[i] = Di * _chain_band(F, values, i, 3)
        end
    end
    return true
end

function _chain_sweep!(out, F::BlockTridiagonalFactor{Ti, Q}, b) where {Ti, Q}
    p, m = size(F.dinv)
    # The correction sweep aliases b and out. Finish each local RHS before
    # consuming it in any neighboring cell.
    @inbounds for i in 1:m, r in 1:p
        k = _index(F, i, r)
        out[k] = F.dinv[r, i] * b[k]
    end
    @inbounds for i in 1:m
        rhs = SVector{Q}(ntuple(r -> b[_index(F, i, p + r)], Val(Q)))
        for j in max(1, i - 1):min(m, i + 1), c in 1:p
            rhs -= F.coupling[c, j - i + 2, i] * out[_index(F, j, c)]
        end
        i > 1 && (rhs -= F.lower[i - 1] * F.forward[i - 1])
        F.forward[i] = F.inverse[i] * rhs
    end
    y = zero(SVector{Q, Float64})
    @inbounds for i in m:-1:1
        y = i == m ? F.forward[i] : F.forward[i] - F.inverse_upper[i] * y
        for r in 1:Q
            out[_index(F, i, p + r)] = y[r]
        end
        for r in 1:p
            out[_index(F, i, r)] -= LinearAlgebra.dot(F.top[r, i], y)
        end
    end
    return nothing
end

# Allow for rounding a subnormal solution component by one representable step.
function _chain_subnormal_ok(F::BlockTridiagonalFactor{Ti, Q}, values, i, r) where {Ti, Q}
    abs(r) < floatmin(Float64) || return false
    p, m = size(F.dinv)
    w = p + Q
    block, row = _cell(i, m, w, F.step == 1)
    weight = 0.0
    @inbounds for band in 1:3, c in 1:w
        k = F.slots[row + w * (c - 1), band, block]
        k == 0 && continue
        j = _index(F, block + band - 2, c)
        if abs(F.trial[j]) <= floatmin(Float64)
            weight += abs(values[k])
        end
    end
    return abs(r) <= eps(0.0) * weight
end

function _chain_residual_ok!(F, values, b, first_sweep)
    residual, scale, x = F.residual, F.scale, F.trial
    copyto!(residual, b)
    scale .= abs.(b)
    rows, cols = F.rowval, F.colptr
    xmax = bmax = 0.0
    @inbounds for j in eachindex(x)
        isfinite(x[j]) || return false
        xmax = max(xmax, abs(x[j]))
        first_sweep && (bmax = max(bmax, abs(b[j])))
        for k in cols[j]:(cols[j + 1] - 1)
            i = rows[k]
            product = values[k] * x[j]
            residual[i] = muladd(-values[k], x[j], residual[i])
            scale[i] += abs(product)
        end
    end
    # A bad first sweep can inflate ||x|| and mask its own residual.
    # Cap the refinement trigger using the original RHS. After refinement
    # judge backward error relative to the corrected solution.
    scale_inf = first_sweep ? min(bmax, F.norminf * xmax) : F.norminf * xmax
    norm_bound = 4 * eps(Float64) * max(scale_inf, floatmin(Float64))
    tolerance = 64 * eps(Float64)
    return all(eachindex(residual)) do i
        @inbounds isfinite(scale[i]) && (
            abs(residual[i]) <= min(norm_bound, tolerance * max(scale[i], floatmin(Float64))) ||
                _chain_subnormal_ok(F, values, i, residual[i])
        )
    end
end

function chain_solve!(x, F::BlockTridiagonalFactor, values, b)
    length(x) == length(b) == length(F.trial) ||
        throw(DimensionMismatch("right-hand side and solution must match the block factorization size"))
    _chain_sweep!(F.trial, F, b)
    if !_chain_residual_ok!(F, values, b, true)
        # Try one correction with the same factors before discarding them. The
        # forward sweep consumes the residual before the backward sweep writes it.
        all(isfinite, F.trial) && all(isfinite, F.residual) || return false
        _chain_sweep!(F.residual, F, F.residual)
        F.trial .+= F.residual
        _chain_residual_ok!(F, values, b, false) || return false
    end
    copyto!(x, F.trial)
    return true
end

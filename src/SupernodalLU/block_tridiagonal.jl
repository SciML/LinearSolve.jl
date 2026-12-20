# SPDX-FileCopyrightText: 2026 Chris Rackauckas <accounts@chrisrackauckas.com> and contributors
# SPDX-License-Identifier: MIT

const ChainBlock = SMatrix{6, 6, Float64, 36}
const ChainNode = SVector{6, Float64}
const CHAIN_TOP = @SVector [1, 2, 3]
const CHAIN_BOTTOM = @SVector [4, 5, 6]

mutable struct BlockTridiagonalFactor{Ti}
    colptr::Vector{Ti}
    rowval::Vector{Ti}
    slots::Array{Int, 3}
    inverse::Vector{ChainBlock}
    lower::Vector{ChainBlock}
    inverse_upper::Vector{ChainBlock}
    forward::Vector{ChainNode}
    trial::Vector{Float64}
    residual::Vector{Float64}
    scale::Vector{Float64}
    norminf::Float64
    active::Bool
end

function chain_plan(A::SparseMatrixCSC{Float64})
    n = size(A, 1)
    size(A, 2) == n && n >= 12 && n % 6 == 0 || return nothing
    blocks = n ÷ 6
    # Each node's first three rows have a diagonal leading block and no coupling
    # to other nodes. Elimination therefore leaves those three rows unchanged.
    lower = falses(blocks - 1)
    upper = falses(blocks - 1)
    slots = zeros(Int, 36, 3, blocks)
    rows = rowvals(A)
    @inbounds for col in 1:n
        cb = cld(col, 6)
        c = col - 6 * (cb - 1)
        for k in nzrange(A, col)
            row = rows[k]
            rb = cld(row, 6)
            r = row - 6 * (rb - 1)
            offset = cb - rb
            abs(offset) <= 1 || return nothing
            r <= 3 && (offset != 0 || (c <= 3 && r != c)) && return nothing
            slots[r + 6 * (c - 1), offset + 2, rb] = k
            if offset == -1
                lower[cb] = true
            elseif offset == 1
                upper[rb] = true
            end
        end
    end
    all(lower) && all(upper) || return nothing
    return BlockTridiagonalFactor(
        copy(getcolptr(A)), copy(rows), slots, Vector{ChainBlock}(undef, blocks),
        Vector{ChainBlock}(undef, blocks - 1), Vector{ChainBlock}(undef, blocks - 1),
        Vector{ChainNode}(undef, blocks), Vector{Float64}(undef, n),
        Vector{Float64}(undef, n), Vector{Float64}(undef, n), 0.0, false
    )
end

chain_plan(::SparseMatrixCSC) = nothing

chain_pattern_matches(F::BlockTridiagonalFactor, A) =
    F.colptr == getcolptr(A) && F.rowval == rowvals(A)

@inline function _chain_block(slots, values, band, node)
    return ChainBlock(
        ntuple(Val(36)) do entry
            k = @inbounds slots[entry, band, node]
            k == 0 ? 0.0 : @inbounds values[k]
        end
    )
end

@inline function _chain_inverse(D)
    # Eliminating a small leading pivot can lose the entire top-left block
    # to cancellation. Use pivoted LU on the full node in that case.
    @inbounds for j in 1:3
        if abs(D[j, j]) < max(abs(D[4, j]), abs(D[5, j]), abs(D[6, j]))
            return inv(D)
        end
    end
    Pi = SMatrix{3, 3}(LinearAlgebra.Diagonal(SVector(inv(D[1, 1]), inv(D[2, 2]), inv(D[3, 3]))))
    QR = Pi * D[CHAIN_TOP, CHAIN_BOTTOM]
    RP = D[CHAIN_BOTTOM, CHAIN_TOP] * Pi
    Si = inv(D[CHAIN_BOTTOM, CHAIN_BOTTOM] - RP * D[CHAIN_TOP, CHAIN_BOTTOM])
    U = -QR * Si
    return vcat(hcat(Pi - U * RP, U), hcat(-Si * RP, Si))
end

function chain_refactor!(F::BlockTridiagonalFactor, A)
    values, rows = nonzeros(A), rowvals(A)
    # Reuse the residual scratch to compute the matrix infinity norm once
    # per numeric update. A later RHS can reuse the same bound.
    fill!(F.scale, 0.0)
    @inbounds for k in 1:nnz(A)
        F.scale[rows[k]] += abs(values[k])
    end
    F.norminf = maximum(F.scale)
    isfinite(F.norminf) || return false
    D = _chain_block(F.slots, values, 2, 1)
    @inbounds for node in eachindex(F.inverse)
        # A singular or poorly scaled Schur block needs the general solver's
        # matching and pivot handling. `inv` of a 3×3 static matrix may return Inf.
        Di = _chain_inverse(D)
        maximum(abs, D) * maximum(abs, Di) < inv(sqrt(eps(Float64))) || return false
        F.inverse[node] = Di
        if node < length(F.inverse)
            lower = _chain_block(F.slots, values, 1, node + 1) * Di
            upper = _chain_block(F.slots, values, 3, node)
            F.lower[node] = lower
            F.inverse_upper[node] = Di * upper
            D = _chain_block(F.slots, values, 2, node + 1) - lower * upper
        end
    end
    return true
end

@inline function _chain_product(A, x)
    first = muladd(A[:, 1], x[1], A[:, 2] * x[2])
    middle = muladd(A[:, 3], x[3], A[:, 4] * x[4])
    last = muladd(A[:, 5], x[5], A[:, 6] * x[6])
    return (first + middle) + last
end

function _chain_sweep!(out, F, b)
    forward = F.forward
    rhs = reinterpret(ChainNode, b)
    x = reinterpret(ChainNode, out)
    @inbounds begin
        forward[1] = rhs[1]
        for node in 2:length(forward)
            forward[node] = rhs[node] - _chain_product(F.lower[node - 1], forward[node - 1])
        end
        x[end] = _chain_product(F.inverse[end], forward[end])
        for node in (length(x) - 1):-1:1
            x[node] = _chain_product(F.inverse[node], forward[node]) -
                _chain_product(F.inverse_upper[node], x[node + 1])
        end
    end
    return out
end

# For a subnormal x[j], the spacing is eps(0.0) even when multiplication
# by a large coefficient makes one such step span many residual ulps.
# Inspect just the failed row. Only subnormal residuals get this allowance.
function _chain_subnormal_ok(F, values, i, r)
    abs(r) < floatmin(Float64) || return false
    block, row = fldmod1(i, 6)
    weight = 0.0
    @inbounds for band in 1:3, c in 1:6
        k = F.slots[row + 6 * (c - 1), band, block]
        k == 0 && continue
        j = 6 * (block + band - 3) + c
        if abs(F.trial[j]) <= floatmin(Float64)
            weight += abs(values[k])
        end
    end
    return abs(r) <= eps(0.0) * weight
end

function _chain_residual_ok!(F, A, b)
    residual, scale, x = F.residual, F.scale, F.trial
    copyto!(residual, b)
    scale .= abs.(b)
    rows, values = rowvals(A), nonzeros(A)
    xmax = 0.0
    @inbounds for j in eachindex(x)
        isfinite(x[j]) || return false
        xmax = max(xmax, abs(x[j]))
        for k in nzrange(A, j)
            i = rows[k]
            product = values[k] * x[j]
            residual[i] = muladd(-values[k], x[j], residual[i])
            scale[i] += abs(product)
        end
    end
    # Each row has at most 18 products. Allow for roundoff in their accumulation,
    # but refine larger errors from cancellation in the explicit block inverses.
    # Subnormal rows use the smallest normal scale as a floor.
    # A small componentwise residual can still be amplified by a later
    # pivot. Also bound the infinity norm relative to ||A||∞ ||x||∞.
    # Reserve half the 8-epsilon budget for residual accumulation error.
    norm_bound = 4 * eps(Float64) * max(F.norminf * xmax, floatmin(Float64))
    tolerance = 64 * eps(Float64)
    return all(eachindex(residual)) do i
        @inbounds isfinite(scale[i]) && (
            abs(residual[i]) <= min(norm_bound, tolerance * max(scale[i], floatmin(Float64))) ||
                _chain_subnormal_ok(F, values, i, residual[i])
        )
    end
end

function chain_solve!(x, F::BlockTridiagonalFactor, A, b)
    length(x) == length(b) == length(F.trial) ||
        throw(DimensionMismatch("right-hand side and solution must match the block factorization size"))
    _chain_sweep!(F.trial, F, b)
    if !_chain_residual_ok!(F, A, b)
        # Try one correction with the same factors before discarding them. The
        # forward sweep consumes the residual before the backward sweep writes it.
        all(isfinite, F.trial) && all(isfinite, F.residual) || return false
        _chain_sweep!(F.residual, F, F.residual)
        F.trial .+= F.residual
        _chain_residual_ok!(F, A, b) || return false
    end
    copyto!(x, F.trial)
    return true
end

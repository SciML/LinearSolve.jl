# A run of CSC columns whose row indices advance by one per column. Pack
# their diagonals contiguously so each multiply streams through both vectors.
struct LHLColumnRun
    col::Int
    len::Int
    start::Int
    width::Int
end

struct LHLProductSpan
    col::Int
    row::Int
    start::Int
    len::Int
end

struct LHLProduct{T}
    runs::Vector{LHLColumnRun}
    values::Vector{T}
    spans::Vector{LHLProductSpan}
    ndiags::Int
end

function _lhl_shifted_column(rows, k, w)
    @inbounds for i in k:(k + w - 1)
        rows[i + w] == rows[i] + 1 || return false
    end
    return true
end

function _lhl_product(J)
    ptr, rows = getcolptr(J), rowvals(J)
    runs = LHLColumnRun[]
    col = 1
    n = size(J, 2)
    while col <= n
        first = col
        w = ptr[col + 1] - ptr[col]
        while col < n && ptr[col + 2] - ptr[col + 1] == w &&
                _lhl_shifted_column(rows, ptr[col], w)
            col += 1
        end
        push!(runs, LHLColumnRun(first, col - first + 1, ptr[first], w))
        # Amortize loop setup over at least four columns per diagonal.
        length(runs) * 4 > n && return nothing
        col += 1
    end
    ndiags = sum(r -> r.width, runs; init = 0)
    return LHLProduct(runs, similar(nonzeros(J)), LHLProductSpan[], ndiags)
end

function _lhl_pack!(p, J)
    values = nonzeros(J)
    rows = rowvals(J)
    empty!(p.spans)
    @inbounds for run in p.runs
        n, k, w = run.len, run.start, run.width
        # A stored diagonal can be identically zero for one Jacobian only.
        # Recompute the active spans on every numeric refresh in CSC sum order.
        for t in (w - 1):-1:0
            active = false
            @simd ivdep for i in 0:(n - 1)
                a = values[k + i * w + t]
                p.values[k + t * n + i] = a
                active |= !iszero(a)
            end
            active && push!(p.spans, LHLProductSpan(run.col, rows[k + t], k + t * n, n))
        end
    end
    return p
end

function _lhl_refresh_product!(c, A, alg, analyze)
    T = eltype(c.residual)
    if alg.refine > 0 && T <: Union{Float32, Float64} &&
            A.J isa SparseArrays.SparseMatrixCSC{T} && A.mass_matrix isa Diagonal{T, Vector{T}} &&
            A.gamma isa T && isnothing(A.jacvec) && !c.assembled && c.schur === nothing
        analyze && (c.product = _lhl_product(A.J))
        c.product === nothing || _lhl_pack!(c.product, A.J)
    else
        c.product = nothing
    end
    return c.product
end

function _lhl_product_mul!(r::Vector{T}, p, rows, x) where {T}
    if length(p.spans) == p.ndiags
        return _lhl_product_all!(r, p, rows, x)
    end
    # Zero coefficients still participate in 0 * Inf and 0 * NaN.
    finite = true
    @inbounds @simd for i in eachindex(x)
        finite &= isfinite(x[i])
    end
    if finite
        fill!(r, zero(T))
        @inbounds for span in p.spans
            @simd ivdep for i in 0:(span.len - 1)
                r[span.row + i] = muladd(p.values[span.start + i], x[span.col + i], r[span.row + i])
            end
        end
        return r
    end
    return _lhl_product_all!(r, p, rows, x)
end

function _lhl_product_all!(r::Vector{T}, p, rows, x) where {T}
    fill!(r, zero(T))
    @inbounds for run in p.runs
        n, k = run.len, run.start
        # Larger row offsets contribute to any given row from earlier
        # columns. Visit those first to retain the CSC accumulation order.
        for t in (run.width - 1):-1:0
            row = rows[k + t]
            @simd ivdep for i in 0:(n - 1)
                r[row + i] = muladd(p.values[k + t * n + i], x[run.col + i], r[row + i])
            end
        end
    end
    return r
end

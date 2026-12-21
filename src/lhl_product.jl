# A run of CSC columns whose row indices advance by one per column. Pack
# their diagonals contiguously so each multiply streams through both vectors.
struct LHLColumnRun
    col::Int
    len::Int
    start::Int
    width::Int
end

struct LHLProduct{T}
    runs::Vector{LHLColumnRun}
    values::Vector{T}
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
        # Amortize loop setup over at least one SIMD vector per diagonal.
        length(runs) * 8 > n && return nothing
        col += 1
    end
    return LHLProduct(runs, similar(nonzeros(J)))
end

function _lhl_pack!(p, J)
    values = nonzeros(J)
    @inbounds for run in p.runs
        n, k, w = run.len, run.start, run.width
        for t in 0:(w - 1)
            @simd ivdep for i in 0:(n - 1)
                p.values[k + t * n + i] = values[k + i * w + t]
            end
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

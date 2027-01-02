module LinearSolveEnzymeExt

using LinearSolve: LinearSolve
using LinearAlgebra: LinearAlgebra, diag
using EnzymeCore: EnzymeCore, EnzymeRules, Active, Const, Duplicated
using SparseArrays: AbstractSparseMatrixCSC, SparseMatrixCSC

const UnarySolve = Union{typeof(LinearSolve.solve!), typeof(LinearSolve._solve_default!)}

@inline EnzymeCore.EnzymeRules.inactive_type(::Type{<:LinearSolve.SciMLLinearSolveAlgorithm}) = true

# Helper functions for sparse-safe gradient accumulation
# These avoid broadcast operations that can change sparsity patterns
#
# Key insight: Enzyme.make_zero shares structural arrays (rowval, colptr) between
# primal and shadow sparse matrices. Broadcast operations like `dA .-= z * y'` can
# change the sparsity pattern, corrupting both shadow AND primal. We must operate
# directly on nzval to preserve the sparsity pattern.

using SparseArrays: nonzeros, nzrange, rowvals, getcolptr

"""
    _safe_add!(dst, src)

Add `src` to `dst` in a way that preserves the sparsity pattern of sparse matrices.
For sparse matrices with matching sparsity patterns (as with Enzyme shadows),
this operates directly on the nonzeros array.
"""
function _safe_add!(dst::AbstractSparseMatrixCSC, src::AbstractSparseMatrixCSC)
    nonzeros(dst) .+= nonzeros(src)
    return dst
end

function _safe_add!(dst::AbstractArray, src::AbstractArray)
    dst .+= src
    return dst
end

function _safe_add!(dst::LinearAlgebra.Symmetric, src::LinearAlgebra.Symmetric)
    return _safe_add!(dst, parent(src))
end

function _safe_add!(dst::LinearAlgebra.Symmetric, src::AbstractArray)
    parent(dst) .+= dst.uplo == 'U' ? LinearAlgebra.triu(src) : LinearAlgebra.tril(src)
    return dst
end

function _safe_add!(dst::LinearAlgebra.Hermitian, src::LinearAlgebra.Hermitian)
    parent(dst) .+= parent(src)
    return dst
end

function _safe_add!(dst::LinearAlgebra.Hermitian, src::AbstractArray)
    parent(dst) .+= src
    return dst
end

function _safe_add!(dst::LinearAlgebra.UpperTriangular, src::LinearAlgebra.UpperTriangular)
    return _safe_add!(dst, parent(src))
end

function _safe_add!(dst::LinearAlgebra.UpperTriangular, src::AbstractArray)
    parent(dst) .+= LinearAlgebra.triu(src)
    return dst
end

function _safe_add!(dst::LinearAlgebra.LowerTriangular, src::LinearAlgebra.LowerTriangular)
    return _safe_add!(dst, parent(src))
end

function _safe_add!(dst::LinearAlgebra.LowerTriangular, src::AbstractArray)
    parent(dst) .+= LinearAlgebra.tril(src)
    return dst
end

function _safe_add!(dst::LinearAlgebra.UnitUpperTriangular, src::LinearAlgebra.UnitUpperTriangular)
    return _safe_add!(dst, parent(src))
end

function _safe_add!(dst::LinearAlgebra.UnitUpperTriangular, src::AbstractArray)
    parent(dst) .+= LinearAlgebra.triu(src, 1)
    return dst
end

function _safe_add!(dst::LinearAlgebra.UnitLowerTriangular, src::LinearAlgebra.UnitLowerTriangular)
    return _safe_add!(dst, parent(src))
end

function _safe_add!(dst::LinearAlgebra.UnitLowerTriangular, src::AbstractArray)
    parent(dst) .+= LinearAlgebra.tril(src, -1)
    return dst
end

function _safe_add!(dst::LinearAlgebra.Diagonal, src::LinearAlgebra.Diagonal)
    dst.diag .+= src.diag
    return dst
end

function _safe_add!(dst::LinearAlgebra.Diagonal, src::AbstractArray)
    dst.diag .+= diag(src)
    return dst
end

function _safe_add!(dst::LinearAlgebra.Bidiagonal, src::LinearAlgebra.Bidiagonal)
    dst.dv .+= src.dv
    dst.ev .+= src.ev
    return dst
end

function _safe_add!(dst::LinearAlgebra.Tridiagonal, src::LinearAlgebra.Tridiagonal)
    dst.dl .+= src.dl
    dst.d .+= src.d
    dst.du .+= src.du
    return dst
end

function _safe_add!(dst::LinearAlgebra.SymTridiagonal, src::LinearAlgebra.SymTridiagonal)
    dst.dv .+= src.dv
    dst.ev .+= src.ev
    return dst
end

"""
    _add_converted!(dst, src)

Add `src`, the cotangent of the copy that a cache keeps of a matrix, to `dst`, the shadow
of that matrix. The copy may have a different type. Entries that a wrapper reads from
the same stored value are summed into that value.
"""
_add_converted!(dst, src) = _safe_add!(dst, src)

# Only stored entries have a shadow. A broadcast would store all entries of `src` and
# change the structure that `dst` shares with the matrix of the caller.
function _add_converted!(dst::AbstractSparseMatrixCSC, src::AbstractMatrix)
    vals, rows = nonzeros(dst), rowvals(dst)
    for j in axes(dst, 2), k in nzrange(dst, j)
        vals[k] += src[rows[k], j]
    end
    return dst
end

function _add_converted!(dst::AbstractSparseMatrixCSC, src::AbstractSparseMatrixCSC)
    if getcolptr(dst) == getcolptr(src) && rowvals(dst) == rowvals(src)
        return _safe_add!(dst, src)
    end
    return invoke(_add_converted!, Tuple{AbstractSparseMatrixCSC, AbstractMatrix}, dst, src)
end

# The parent can be sparse. The loop also sums entries that a view with repeated indices
# reads more than once.
function _add_converted!(dst::SubArray{<:Any, 2}, src::AbstractMatrix)
    dst isa StridedMatrix && return _safe_add!(dst, src)
    full = zeros(eltype(src), size(parent(dst)))
    part = view(full, parentindices(dst)...)
    for I in CartesianIndices(part)
        part[I] += src[I]
    end
    _add_converted!(parent(dst), full)
    return dst
end

function _add_converted!(dst::LinearAlgebra.Adjoint, src)
    _add_converted!(parent(dst), copy(adjoint(src)))
    return dst
end

function _add_converted!(dst::LinearAlgebra.Transpose, src)
    _add_converted!(parent(dst), copy(transpose(src)))
    return dst
end

function _add_converted!(
        dst::Union{LinearAlgebra.Symmetric, LinearAlgebra.Hermitian}, src::AbstractMatrix
    )
    mirrored = copy(dst isa LinearAlgebra.Hermitian ? adjoint(src) : transpose(src))
    half = if dst.uplo == 'U'
        LinearAlgebra.triu(src) + LinearAlgebra.triu(mirrored, 1)
    else
        LinearAlgebra.tril(src) + LinearAlgebra.tril(mirrored, -1)
    end
    if dst isa LinearAlgebra.Hermitian
        # A `Hermitian` reads only the real part of its diagonal.
        for i in axes(half, 1)
            half[i, i] = real(half[i, i])
        end
    end
    _add_converted!(parent(dst), half)
    return dst
end

# The shadow of the same wrapper already holds the sum in its stored triangle.
function _add_converted!(dst::LinearAlgebra.Symmetric, src::LinearAlgebra.Symmetric)
    half = dst.uplo == 'U' ? LinearAlgebra.triu(parent(src)) : LinearAlgebra.tril(parent(src))
    _add_converted!(parent(dst), half)
    return dst
end

function _add_converted!(dst::LinearAlgebra.Hermitian, src::LinearAlgebra.Hermitian)
    _add_converted!(parent(dst), parent(src))
    return dst
end

for (T, triangle, k) in (
        (:UpperTriangular, :triu, 0), (:UnitUpperTriangular, :triu, 1),
        (:LowerTriangular, :tril, 0), (:UnitLowerTriangular, :tril, -1),
    )
    @eval function _add_converted!(dst::LinearAlgebra.$T, src::AbstractMatrix)
        stored = src isa LinearAlgebra.$T ? parent(src) : src
        _add_converted!(parent(dst), LinearAlgebra.$triangle(stored, $k))
        return dst
    end
end

"""
    _safe_zero!(A)

Zero out `A` in a way that preserves the sparsity pattern of sparse matrices.
For sparse matrices, this operates directly on the nonzeros array.
"""
function _safe_zero!(A::AbstractSparseMatrixCSC)
    fill!(nonzeros(A), zero(eltype(A)))
    return A
end

function _safe_zero!(A::AbstractArray)
    fill!(A, zero(eltype(A)))
    return A
end

function _safe_zero!(A::LinearAlgebra.Symmetric)
    fill!(parent(A), zero(eltype(A)))
    return A
end

function _safe_zero!(A::LinearAlgebra.Hermitian)
    fill!(parent(A), zero(eltype(A)))
    return A
end

function _safe_zero!(A::LinearAlgebra.UpperTriangular)
    fill!(parent(A), zero(eltype(A)))
    return A
end

function _safe_zero!(A::LinearAlgebra.LowerTriangular)
    fill!(parent(A), zero(eltype(A)))
    return A
end

function _safe_zero!(A::LinearAlgebra.UnitUpperTriangular)
    fill!(parent(A), zero(eltype(A)))
    return A
end

function _safe_zero!(A::LinearAlgebra.UnitLowerTriangular)
    fill!(parent(A), zero(eltype(A)))
    return A
end

function _safe_zero!(A::LinearAlgebra.Diagonal)
    fill!(A.diag, zero(eltype(A)))
    return A
end

function _safe_zero!(A::LinearAlgebra.Bidiagonal)
    fill!(A.dv, zero(eltype(A)))
    fill!(A.ev, zero(eltype(A)))
    return A
end

function _safe_zero!(A::LinearAlgebra.Tridiagonal)
    fill!(A.dl, zero(eltype(A)))
    fill!(A.d, zero(eltype(A)))
    fill!(A.du, zero(eltype(A)))
    return A
end

function _safe_zero!(A::LinearAlgebra.SymTridiagonal)
    fill!(A.dv, zero(eltype(A)))
    fill!(A.ev, zero(eltype(A)))
    return A
end

"""
    _sparse_outer_sub!(dA, z, y)

Compute `dA .-= z * adjoint(y)` in a sparsity-preserving manner.

For sparse matrices, only accumulates gradients into existing non-zero positions.
This is mathematically correct for sparse matrix AD: gradients are only meaningful
at positions where the matrix can be modified.
"""
function _sparse_outer_sub!(dA::SparseMatrixCSC, z::AbstractVector, y::AbstractVector)
    rows = rowvals(dA)
    vals = nonzeros(dA)
    colptr = getcolptr(dA)

    # Non-allocating loop over CSC structure
    # This is efficient and cache-friendly (column-major order)
    @inbounds for col in 1:size(dA, 2)
        y_col = conj(y[col])
        for idx in colptr[col]:(colptr[col + 1] - 1)
            vals[idx] -= z[rows[idx]] * y_col
        end
    end

    return dA
end

# GPU sparse matrices (CuSparseMatrixCSC, ROCSparseMatrixCSC, etc.)
# Use vectorized operations that work on GPU arrays
function _sparse_outer_sub!(dA::AbstractSparseMatrixCSC, z::AbstractVector, y::AbstractVector)
    rows = rowvals(dA)
    vals = nonzeros(dA)
    colptr = getcolptr(dA)
    n_cols = size(dA, 2)

    # Build column indices for each stored value (allocates O(nnz) memory)
    # This is needed for GPU-compatible vectorized operations
    col_indices = _expand_colptr_to_col_indices(rows, colptr, n_cols)

    # Vectorized update - works on GPU via broadcasting
    # vals[i] -= z[rows[i]] * y[col_indices[i]]
    vals .-= z[rows] .* conj.(y[col_indices])

    return dA
end

"""
    _expand_colptr_to_col_indices(rows, colptr, n_cols)

Convert CSC column pointer array to per-element column indices.
Returns a vector where element i contains the column index of the i-th stored value.
The output array is allocated on the same device as `rows`.
"""
function _expand_colptr_to_col_indices(rows::Vector, colptr::Vector, n_cols::Integer)
    # CPU path - use efficient loop
    nnz = length(rows)
    col_indices = Vector{eltype(colptr)}(undef, nnz)
    @inbounds for col in 1:n_cols
        for idx in colptr[col]:(colptr[col + 1] - 1)
            col_indices[idx] = col
        end
    end
    return col_indices
end

function _expand_colptr_to_col_indices(
        rows::AbstractVector, colptr::AbstractVector, n_cols::Integer
    )
    # GPU path - copy colptr to CPU, build indices, copy back
    # This avoids slow scalar indexing on GPU arrays
    colptr_cpu = collect(colptr)
    nnz = length(rows)

    # Build on CPU (fast)
    col_indices_cpu = Vector{eltype(colptr_cpu)}(undef, nnz)
    @inbounds for col in 1:n_cols
        for idx in colptr_cpu[col]:(colptr_cpu[col + 1] - 1)
            col_indices_cpu[idx] = col
        end
    end

    # Copy to GPU (matching rows array type)
    col_indices = similar(rows, eltype(colptr_cpu), nnz)
    copyto!(col_indices, col_indices_cpu)
    return col_indices
end

function _sparse_outer_sub!(dA::AbstractArray, z::AbstractVector, y::AbstractVector)
    dA .-= z .* adjoint(y)
    return dA
end

function _sparse_outer_sub!(
        dA::LinearAlgebra.Symmetric, z::AbstractVector, y::AbstractVector
    )
    # `Symmetric` disallows writing off-diagonal entries via `setindex!` on the wrapper.
    # Accumulate directly into the parent storage while preserving symmetry by updating
    # only the stored triangle with the reduced gradient for unique symmetric entries.
    A_parent = parent(dA)
    n = size(A_parent, 1)

    @assert size(A_parent, 1) == size(A_parent, 2)
    @assert length(z) == n
    @assert length(y) == n

    if dA.uplo == 'U'
        @inbounds for j in 1:n
            zj = z[j]
            yj = conj(y[j])
            for i in 1:(j - 1)
                A_parent[i, j] -= z[i] * yj + zj * conj(y[i])
            end
            A_parent[j, j] -= zj * yj
        end
    else
        @inbounds for j in 1:n
            zj = z[j]
            yj = conj(y[j])
            A_parent[j, j] -= zj * yj
            for i in (j + 1):n
                A_parent[i, j] -= z[i] * yj + zj * conj(y[i])
            end
        end
    end

    return dA
end

function _sparse_outer_sub!(
        dA::LinearAlgebra.Hermitian, z::AbstractVector, y::AbstractVector
    )
    # `Hermitian` disallows writing off-diagonal entries via `setindex!` on the wrapper.
    # Accumulate directly into the parent storage. For a Hermitian matrix H = H†, the
    # stored triangle holds unique entries; the gradient contribution from (i,j) and its
    # conjugate (j,i) must both be folded into the stored triangle with conjugation.
    A_parent = parent(dA)
    n = size(A_parent, 1)

    if dA.uplo == :U
        @inbounds for j in 1:n
            zj = z[j]
            yj_c = conj(y[j])
            for i in 1:(j - 1)
                A_parent[i, j] -= z[i] * yj_c + conj(zj) * y[i]
            end
            # Diagonal must remain real for Hermitian matrices
            A_parent[j, j] -= real(zj * yj_c)
        end
    else
        @inbounds for j in 1:n
            zj = z[j]
            yj_c = conj(y[j])
            A_parent[j, j] -= real(zj * yj_c)
            for i in (j + 1):n
                A_parent[i, j] -= z[i] * yj_c + conj(zj) * y[i]
            end
        end
    end

    return dA
end

function _sparse_outer_sub!(
        dA::LinearAlgebra.UpperTriangular, z::AbstractVector, y::AbstractVector
    )
    # Only the upper triangle (including diagonal) is stored. Accumulate gradients
    # only into those entries, operating through parent to bypass setindex! guards.
    A_parent = parent(dA)
    n = size(A_parent, 1)
    @inbounds for j in 1:n
        yj = conj(y[j])
        for i in 1:j
            A_parent[i, j] -= z[i] * yj
        end
    end
    return dA
end

function _sparse_outer_sub!(
        dA::LinearAlgebra.LowerTriangular, z::AbstractVector, y::AbstractVector
    )
    # Only the lower triangle (including diagonal) is stored.
    A_parent = parent(dA)
    n = size(A_parent, 1)
    @inbounds for j in 1:n
        yj = conj(y[j])
        for i in j:n
            A_parent[i, j] -= z[i] * yj
        end
    end
    return dA
end

function _sparse_outer_sub!(
        dA::LinearAlgebra.UnitUpperTriangular, z::AbstractVector, y::AbstractVector
    )
    # The diagonal is fixed at 1 (not stored as a free parameter), so we only accumulate
    # into the strict upper triangle.
    A_parent = parent(dA)
    n = size(A_parent, 1)
    @inbounds for j in 1:n
        yj = conj(y[j])
        for i in 1:(j - 1)
            A_parent[i, j] -= z[i] * yj
        end
    end
    return dA
end

function _sparse_outer_sub!(
        dA::LinearAlgebra.UnitLowerTriangular, z::AbstractVector, y::AbstractVector
    )
    # The diagonal is fixed at 1, so only accumulate into the strict lower triangle.
    A_parent = parent(dA)
    n = size(A_parent, 1)
    @inbounds for j in 1:n
        yj = conj(y[j])
        for i in (j + 1):n
            A_parent[i, j] -= z[i] * yj
        end
    end
    return dA
end

function _sparse_outer_sub!(
        dA::LinearAlgebra.Diagonal, z::AbstractVector, y::AbstractVector
    )
    # Only the diagonal entries are free parameters.
    @inbounds for i in eachindex(dA.diag)
        dA.diag[i] -= z[i] * conj(y[i])
    end
    return dA
end

function _sparse_outer_sub!(
        dA::LinearAlgebra.Bidiagonal, z::AbstractVector, y::AbstractVector
    )
    # Bidiagonal stores a main diagonal (dv) and one off-diagonal (ev).
    # uplo == :U → superdiagonal (row i, col i+1); uplo == :L → subdiagonal (row i+1, col i).
    n = length(dA.dv)
    @inbounds for i in 1:n
        dA.dv[i] -= z[i] * y[i]
    end
    if dA.uplo == :U
        @inbounds for i in 1:(n - 1)
            dA.ev[i] -= z[i] * y[i + 1]
        end
    else
        @inbounds for i in 1:(n - 1)
            dA.ev[i] -= z[i + 1] * y[i]
        end
    end
    return dA
end

function _sparse_outer_sub!(
        dA::LinearAlgebra.Tridiagonal, z::AbstractVector, y::AbstractVector
    )
    # Tridiagonal stores dl (subdiagonal), d (diagonal), du (superdiagonal).
    n = length(dA.d)
    @inbounds for i in 1:n
        dA.d[i] -= z[i] * y[i]
    end
    @inbounds for i in 1:(n - 1)
        dA.du[i] -= z[i] * y[i + 1]   # superdiagonal: row i, col i+1
        dA.dl[i] -= z[i + 1] * y[i]   # subdiagonal:   row i+1, col i
    end
    return dA
end

function _sparse_outer_sub!(
        dA::LinearAlgebra.SymTridiagonal, z::AbstractVector, y::AbstractVector
    )
    # SymTridiagonal stores dv (diagonal) and ev (superdiagonal, also represents subdiagonal
    # by symmetry). Fold both (i, i+1) and (i+1, i) gradient contributions into ev[i].
    n = length(dA.dv)
    @inbounds for i in 1:n
        dA.dv[i] -= z[i] * y[i]
    end
    @inbounds for i in 1:(n - 1)
        dA.ev[i] -= z[i] * y[i + 1] + z[i + 1] * y[i]
    end
    return dA
end
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{1},
        func::Const{typeof(LinearSolve.init)}, ::Type{RT}, prob::EnzymeCore.Annotation{LP},
        alg::Const; kwargs...
    ) where {RT, LP <: LinearSolve.LinearProblem}
    @assert !(prob isa Const)
    res = func.val(prob.val, alg.val; kwargs...)
    if RT <: Const
        if EnzymeRules.needs_primal(config)
            return res
        else
            return nothing
        end
    end

    dres = func.val(prob.dval, alg.val; kwargs...)

    if dres.b == res.b
        _safe_zero!(dres.b)
    end
    if dres.A == res.A
        _safe_zero!(dres.A)
    end

    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(res, dres)
    elseif EnzymeRules.needs_shadow(config)
        return dres
    elseif EnzymeRules.needs_primal(config)
        return res
    else
        return nothing
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{1}, func::Const{<:UnarySolve},
        ::Type{RT}, linsolve::EnzymeCore.Annotation{LP};
        kwargs...
    ) where {RT, LP <: LinearSolve.LinearCache}
    @assert !(linsolve isa Const)

    res = func.val(linsolve.val; kwargs...)

    if RT <: Const
        if EnzymeRules.needs_primal(config)
            return res
        else
            return nothing
        end
    end
    if linsolve.val.alg isa LinearSolve.AbstractKrylovSubspaceMethod
        error("Algorithm $(_linsolve.alg) is currently not supported by Enzyme rules on LinearSolve.jl. Please open an issue on LinearSolve.jl detailing which algorithm is missing the adjoint handling")
    end

    res = deepcopy(res)  # Without this copy, the next solve will end up mutating the result

    b = linsolve.val.b
    linsolve.val.b = linsolve.dval.b - linsolve.dval.A * res.u
    dres = func.val(linsolve.val; kwargs...)
    linsolve.val.b = b

    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(res, dres)
    elseif EnzymeRules.needs_shadow(config)
        return dres
    elseif EnzymeRules.needs_primal(config)
        return res
    else
        return nothing
    end
end

function EnzymeRules.augmented_primal(
        config, func::Const{typeof(LinearSolve.init)},
        ::Type{RT}, prob::EnzymeCore.Annotation{LP}, alg::Const;
        kwargs...
    ) where {RT, LP <: LinearSolve.LinearProblem}
    res = func.val(prob.val, alg.val; kwargs...)
    dres = if EnzymeRules.width(config) == 1
        func.val(prob.dval, alg.val; kwargs...)
    else
        ntuple(Val(EnzymeRules.width(config))) do i
            Base.@_inline_meta
            func.val(prob.dval[i], alg.val; kwargs...)
        end
    end
    d_A = if EnzymeRules.width(config) == 1
        dres.A
    else
        (dval.A for dval in dres)
    end
    d_b = if EnzymeRules.width(config) == 1
        dres.b
    else
        (dval.b for dval in dres)
    end

    prob_d_A = if EnzymeRules.width(config) == 1
        prob.dval.A
    else
        (dval.A for dval in prob.dval)
    end
    prob_d_b = if EnzymeRules.width(config) == 1
        prob.dval.b
    else
        (dval.b for dval in prob.dval)
    end

    return EnzymeRules.AugmentedReturn(res, dres, (d_A, d_b, prob_d_A, prob_d_b))
end

function EnzymeRules.reverse(
        config, func::Const{typeof(LinearSolve.init)}, ::Type{RT},
        cache, prob::EnzymeCore.Annotation{LP}, alg::Const;
        kwargs...
    ) where {RT, LP <: LinearSolve.LinearProblem}
    d_A, d_b, prob_d_A, prob_d_b = cache

    if EnzymeRules.width(config) == 1
        if d_A !== prob_d_A
            # Use sparse-safe addition to preserve sparsity pattern
            _safe_add!(prob_d_A, d_A)
            _safe_zero!(d_A)
        end
        if d_b !== prob_d_b
            _safe_add!(prob_d_b, d_b)
            _safe_zero!(d_b)
        end
    else
        for (_prob_d_A, _d_A, _prob_d_b, _d_b) in zip(prob_d_A, d_A, prob_d_b, d_b)
            if _d_A !== _prob_d_A
                _safe_add!(_prob_d_A, _d_A)
                _safe_zero!(_d_A)
            end
            if _d_b !== _prob_d_b
                _safe_add!(_prob_d_b, _d_b)
                _safe_zero!(_d_b)
            end
        end
    end

    return (nothing, nothing)
end

"""
    _shadow_of_constant(x)

Shadow value to store alongside a constant assigned into a cache. A constant carries no
derivative, so an array shadow is zeroed; anything else is a field the shadow cache holds
verbatim (the staleness flags, the algorithm, a cacheval), and is passed through.
"""
_shadow_of_constant(x::AbstractArray) = zero(x)
_shadow_of_constant(x) = x

# Enzyme works out the shadow of a `LinearProblem` from the activity of the arguments it
# was built from. With `A` active and `b` constant, or the other way round, that means
# storing constant memory into a struct it has to treat as differentiable, which its
# static analysis rejects: "Constant memory is stored (or returned) to a differentiable
# variable". Building the shadow here instead, with a zero standing in for each constant
# argument, keeps every field differentiable and lets a plain `Reverse` through, so
# callers do not need `set_runtime_activity` just because one of `A` and `b` is a
# captured constant. See https://github.com/SciML/LinearSolve.jl/issues/766.
#
# Nothing has to be propagated in reverse: an active argument contributes its own `dval`
# to the shadow, so whatever accumulates into the shadow problem is already accumulating
# into the caller's array. A constant contributes a fresh zero, which absorbs its share
# and is dropped, which is what a constant should get.
# Only the plain dense and sparse matrices need this. Structured types already
# differentiate through the generic path, and routing them through a hand-built shadow
# trips an assertion inside Enzyme, so they are left alone.
const _LP_RULE_MATRIX = Union{Matrix, AbstractSparseMatrixCSC}

_lp_shadow(x::Const, _) = _shadow_of_constant(x.val)
_lp_shadow(x::Duplicated, _) = x.dval
_lp_shadow(x::EnzymeCore.BatchDuplicated, i::Int) = x.dval[i]
_lp_shadow(x, _) = x.dval

# `u0` and `f` arrive as keywords rather than as annotated arguments, so their activity is
# not visible here. Zeroing any array among them keeps the shadow from aliasing the
# primal, which would otherwise let an accumulation into the shadow corrupt the problem.
_lp_shadow_kwargs(kwargs) =
    NamedTuple{keys(kwargs)}(map(_shadow_of_constant, values(values(kwargs))))

function EnzymeRules.augmented_primal(
        config, func::Const{<:Type{LinearSolve.LinearProblem}}, ::Type{RT},
        A::EnzymeCore.Annotation{<:_LP_RULE_MATRIX}, b::EnzymeCore.Annotation,
        args::EnzymeCore.Annotation...; kwargs...
    ) where {RT}
    primal = func.val(A.val, b.val, map(x -> x.val, args)...; kwargs...)
    EnzymeRules.needs_shadow(config) ||
        return EnzymeRules.AugmentedReturn(primal, nothing, nothing)

    dkwargs = _lp_shadow_kwargs(kwargs)
    shadow = if EnzymeRules.width(config) == 1
        func.val(
            _lp_shadow(A, 1), _lp_shadow(b, 1),
            map(x -> _lp_shadow(x, 1), args)...; dkwargs...
        )
    else
        ntuple(Val(EnzymeRules.width(config))) do i
            Base.@_inline_meta
            func.val(
                _lp_shadow(A, i), _lp_shadow(b, i),
                map(x -> _lp_shadow(x, i), args)...; dkwargs...
            )
        end
    end
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config, func::Const{<:Type{LinearSolve.LinearProblem}}, ::Type{RT}, tape,
        A::EnzymeCore.Annotation{<:_LP_RULE_MATRIX}, b::EnzymeCore.Annotation,
        args::EnzymeCore.Annotation...; kwargs...
    ) where {RT}
    return ntuple(_ -> nothing, Val(2 + length(args)))
end

# `setproperty!` is the public way to change a `LinearCache` between solves, so it is the
# one place that has to copy. Reverse restores what the assignment overwrote, which walks
# the cache backwards into the state each earlier `solve!` ran against, and that is what
# lets the `solve!` rule hold the live cache instead of copying it defensively every time.
# See https://github.com/SciML/LinearSolve.jl/issues/380.
function EnzymeRules.augmented_primal(
        config, func::Const{typeof(Base.setproperty!)}, ::Type{RT},
        cache::EnzymeCore.Annotation{<:LinearSolve.LinearCache},
        name::Const{Symbol}, x::EnzymeCore.Annotation
    ) where {RT}
    field = name.val
    old = getfield(cache.val, field)
    # Assigning any of these also flips the staleness flags, so they rewind together.
    old_isfresh = getfield(cache.val, :isfresh)
    old_precsisfresh = getfield(cache.val, :precsisfresh)
    # A new `A` is what invalidates the factorization, and the next `solve!` builds the
    # replacement over the same cacheval, so this is the assignment that has to copy.
    old_cacheval = field === :A ? deepcopy(getfield(cache.val, :cacheval)) : nothing

    func.val(cache.val, field, x.val)
    old_dAs = copied_dAs = nothing
    if !(cache isa Const)
        dcaches = EnzymeRules.width(config) == 1 ? (cache.dval,) : cache.dval
        dxs = if x isa Const
            ntuple(_ -> _shadow_of_constant(x.val), Val(EnzymeRules.width(config)))
        elseif EnzymeRules.width(config) == 1
            (x.dval,)
        else
            x.dval
        end
        if field === :A
            # If the cache stores `x` itself, its shadow is `dx` itself. If it stores a
            # copy, the copy needs its own shadow, which reverse adds to `dx`. Otherwise
            # reversing a later write to `x` would also erase the cotangent of the copy.
            A = getfield(cache.val, :A)
            copied = A isa AbstractArray && A !== x.val
            dAs = copied ? map(_ -> EnzymeCore.make_zero(A), dxs) : dxs
            old_dAs = map(dcache -> getfield(dcache, :A), dcaches)
            for (dcache, dA) in zip(dcaches, dAs)
                setfield!(dcache, :A, dA)
            end
            copied && !(x isa Const) && (copied_dAs = dAs)
        else
            for (dcache, dx) in zip(dcaches, dxs)
                func.val(dcache, field, dx)
            end
        end
    end

    tape = (
        field, old, old_isfresh, old_precsisfresh, old_cacheval, old_dAs, copied_dAs,
    )
    primal = EnzymeRules.needs_primal(config) ? x.val : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, tape)
end

function EnzymeRules.reverse(
        config, func::Const{typeof(Base.setproperty!)}, ::Type{RT}, tape,
        cache::EnzymeCore.Annotation{<:LinearSolve.LinearCache},
        name::Const{Symbol}, x::EnzymeCore.Annotation
    ) where {RT}
    field, old, old_isfresh, old_precsisfresh, old_cacheval, old_dAs, copied_dAs = tape
    if copied_dAs !== nothing
        dxs = EnzymeRules.width(config) == 1 ? (x.dval,) : x.dval
        for (dx, dA) in zip(dxs, copied_dAs)
            # With runtime activity, the shadow of an inactive `x` is `x` itself.
            dx === x.val || _add_converted!(dx, dA)
        end
    end
    if old_dAs !== nothing
        dcaches = EnzymeRules.width(config) == 1 ? (cache.dval,) : cache.dval
        for (dcache, dA) in zip(dcaches, old_dAs)
            setfield!(dcache, :A, dA)
        end
    end
    # `setfield!` rather than `setproperty!`: this is a rewind, so it must not re-run the
    # bookkeeping that the forward assignment already did.
    setfield!(cache.val, field, old)
    setfield!(cache.val, :isfresh, old_isfresh)
    setfield!(cache.val, :precsisfresh, old_precsisfresh)
    old_cacheval === nothing || setfield!(cache.val, :cacheval, old_cacheval)
    return (nothing, nothing, nothing)
end

# y=inv(A) B
#   dA −= z y^T
#   dB += z, where  z = inv(A^T) dy
function EnzymeRules.augmented_primal(
        config, func::Const{<:UnarySolve},
        ::Type{RT}, linsolve::EnzymeCore.Annotation{LP};
        kwargs...
    ) where {RT, LP <: LinearSolve.LinearCache}
    # Only strided and CSC matrices get the non-square correction.
    A = linsolve.val.A
    nonsquare = !LinearSolve.issquare(A) && A isa Union{StridedMatrix, SparseMatrixCSC}
    A_ns = nonsquare ? LinearSolve._original_A(linsolve.val) : A
    b_ns = nonsquare ? copy(linsolve.val.b) : linsolve.val.b
    res = func.val(linsolve.val; kwargs...)

    dres = if EnzymeRules.width(config) == 1
        deepcopy(res)
    else
        ntuple(Val(EnzymeRules.width(config))) do i
            Base.@_inline_meta
            deepcopy(res)
        end
    end

    if EnzymeRules.width(config) == 1
        dres.u .= 0
    else
        for dr in dres
            dr.u .= 0
        end
    end

    resvals = if EnzymeRules.width(config) == 1
        dres.u
    else
        ntuple(Val(EnzymeRules.width(config))) do i
            Base.@_inline_meta
            dres[i].u
        end
    end

    dAs = if EnzymeRules.width(config) == 1
        (linsolve.dval.A,)
    else
        ntuple(Val(EnzymeRules.width(config))) do i
            Base.@_inline_meta
            linsolve.dval[i].A
        end
    end

    dbs = if EnzymeRules.width(config) == 1
        (linsolve.dval.b,)
    else
        ntuple(Val(EnzymeRules.width(config))) do i
            Base.@_inline_meta
            linsolve.dval[i].b
        end
    end

    # No copy: the `setproperty!` rules above rewind the cache as the tape unwinds, so by
    # the time this solve's reverse runs the live cache is back to what this solve saw.
    cache = (copy(res.u), resvals, linsolve.val, dAs, dbs, nonsquare, A_ns, b_ns)

    _res = EnzymeRules.needs_primal(config) ? res : nothing
    _dres = EnzymeRules.needs_shadow(config) ? dres : nothing

    return EnzymeRules.augmented_rule_return_type(config, RT)(_res, _dres, cache)
end

function EnzymeRules.reverse(
        config, func::Const{<:UnarySolve},
        ::Type{RT}, cache, linsolve::EnzymeCore.Annotation{LP};
        kwargs...
    ) where {RT, LP <: LinearSolve.LinearCache}
    y, dys, _linsolve, dAs, dbs, nonsquare, A_ns, b_ns = cache

    @assert !(linsolve isa Const)
    @assert !(linsolve isa Active)

    if EnzymeRules.width(config) == 1
        dys = (dys,)
        dlinsolves = (linsolve.dval,)
        if (iszero(linsolve.dval.A) || iszero(linsolve.dval.b)) && !iszero(linsolve.dval.u)
            error("Adjoint case currently not handled. Instead of using `solve!(cache); s1 = copy(cache.u) ...`, use `sol = solve!(cache); s1 = copy(sol.u)`.")
        end
    else
        dlinsolves = linsolve.dval
        if any(x -> (iszero(x.A) || iszero(x.b)) && !iszero(x.u), linsolve.dval)
            error("Adjoint case currently not handled. Instead of using `solve!(cache); s1 = copy(cache.u) ...`, use `sol = solve!(cache); s1 = copy(sol.u)`.")
        end
    end

    for (dA, db, dy, dy2) in zip(dAs, dbs, dys, dlinsolves)

        # Add the contribution from direct `linsolve.u` modifications
        dy .+= dy2.u

        # Same route as `solve!(cache; adjoint = true)`. The cache is the one this solve
        # ran against, so `A` is read from it rather than passed separately.
        z = LinearSolve._adjoint_solve(_linsolve, dy)

        # Use sparse-safe outer product subtraction to preserve sparsity pattern
        _sparse_outer_sub!(dA, z, y)
        if nonsquare
            LinearSolve._add_nonsquare_pullback!(dA, _linsolve, A_ns, b_ns, y, z, dy)
        end
        db .+= z
        dy .= eltype(dy)(0)
    end

    return (nothing,)
end

end

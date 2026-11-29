"""
    DirectBLS(; inner = nothing, reuse_factorization = false)

Assemble the full bordered matrix and hand it to `LinearSolve`. By default, each
`solve!` reassembles and refactors from the current `J` and border.

With `reuse_factorization = true`, changing only the right-hand side reuses the
factorization. Pass changed coefficients (`J`, `b`, `c`, or `d`) to [`reinit!`](@ref),
including after in-place changes, so the next `solve!` refactors.
Call `init` again if the promoted element type of the matrix or right-hand side changes.

What this gives up is the reuse across a changing `J` that [`BorderingBLS`](@ref) exists
for, and for a sparse `J` the assembled matrix has a dense row and column that the
factorization has to carry. It is here because it is the reference the bordering result
should be checked against, and because for a small `J` it is simply faster than repeated
inner solves.

Assembling requires a `J` that is an actual matrix and a state that can be flattened,
so unlike [`BorderingBLS`](@ref) this is not available for a matrix-free `J`.

```jldoctest
julia> using BorderedLinearSolve

julia> J = [2.0;;]; prob = BorderedLinearProblem(J, [0.0], [0.0], 1.0, [2.0], 3.0);

julia> cache = init(prob, DirectBLS());

julia> only(solve!(cache).v)
1.0

julia> J[1, 1] = 4.0; only(solve!(cache).v)
0.5
```
"""
Base.@kwdef struct DirectBLS{S}
    inner::S = nothing
    reuse_factorization::Bool = false
end

DirectBLS(inner) = DirectBLS(; inner)
DirectBLS{S}(inner) where {S} = DirectBLS{S}(inner, false)

"""
    DirectCache

Holds the current problem and solver settings. With factorization reuse enabled, it
also holds the assembled matrix, stacked right-hand side, and inner solver cache.
"""
mutable struct DirectCache{A, M, R, C, P, K}
    alg::A
    matrix::M
    rhs::R
    inner::C
    prob::P
    # The `init` keywords for building the inner cache.
    kwargs::K
    # Whether a refresh threw since the last one that finished; see `_sync!`.
    stale::Bool
end

function SciMLBase.init(prob::BorderedLinearProblem, alg::DirectBLS; kwargs...)
    _check_problem_sizes(prob)
    if alg.reuse_factorization
        return DirectCache(alg, _direct_parts(prob, alg, kwargs)..., prob, kwargs, false)
    end
    J = prob.J isa AbstractMatrix ? prob.J : Matrix(prob.J)
    _check_jacobian_size(J, length(prob.f))
    return DirectCache(alg, nothing, nothing, nothing, prob, kwargs, false)
end

function _assemble(prob::BorderedLinearProblem)
    _check_problem_sizes(prob)
    J = Matrix(prob.J)
    _check_jacobian_size(J, length(prob.f))
    bcols = reduce(hcat, [vec(x) for x in _border_parts(prob.b)])
    ccols = reduce(hcat, [vec(x) for x in _border_parts(prob.c)])
    d = _border_width(prob.b) == 1 ? fill(prob.d, 1, 1) : Array(prob.d)
    return [J bcols; ccols' d]
end

function _direct_eltypes(prob::BorderedLinearProblem)
    matrix_type = promote_type(
        eltype(prob.J), map(eltype, _border_parts(prob.b))...,
        map(eltype, _border_parts(prob.c))..., eltype(prob.d)
    )
    rhs_type = promote_type(eltype(prob.f), eltype(prob.g))
    return matrix_type, rhs_type
end

# The assembled matrix and stacked right-hand side of `prob`, and the `LinearSolve` cache over them.
function _direct_parts(prob::BorderedLinearProblem, alg::DirectBLS, kwargs)
    n, m = length(prob.f), _border_width(prob.b)
    matrix_type, rhs_type = _direct_eltypes(prob)
    matrix = _assemble!(Matrix{matrix_type}(undef, n + m, n + m), prob)
    rhs = _stack_rhs!(Vector{rhs_type}(undef, n + m), prob)
    return matrix, rhs, init(LinearProblem(matrix, rhs), alg.inner; kwargs...)
end

# Every entry of `matrix` is written, so it may hold anything before, factors included.
function _assemble!(matrix::AbstractMatrix, prob::BorderedLinearProblem)
    n, m = length(prob.f), _border_width(prob.b)
    J = _as_matrix(prob.J)
    _check_jacobian_size(J, n)
    copyto!(view(matrix, 1:n, 1:n), J)
    for (i, bi) in enumerate(_border_parts(prob.b))
        copyto!(view(matrix, 1:n, n + i), vec(bi))
    end
    for (i, ci) in enumerate(_border_parts(prob.c))
        view(matrix, n + i, 1:n) .= conj.(vec(ci))
    end
    if m == 1
        matrix[n + 1, n + 1] = prob.d
    else
        copyto!(view(matrix, (n + 1):(n + m), (n + 1):(n + m)), prob.d)
    end
    return matrix
end

_as_matrix(J::Matrix) = J
_as_matrix(J) = Matrix(J)

function _stack_rhs!(rhs::AbstractVector, prob::BorderedLinearProblem)
    n = length(prob.f)
    copyto!(view(rhs, 1:n), vec(prob.f))
    if _border_width(prob.b) == 1
        rhs[n + 1] = prob.g
    else
        copyto!(view(rhs, (n + 1):length(rhs)), prob.g)
    end
    return rhs
end

# The border sits in the assembled matrix, so a new one refactors too.
_refactors(::DirectCache, J, b, c, d) = !(isnothing(J) && isnothing(b) && isnothing(c) && isnothing(d))

# Validate coefficient updates before accepting them, as for the reusable cache.
function _refresh!(cache::DirectCache{<:Any, Nothing}, refactor::Bool)
    refactor && _assemble(cache.prob)
    return nothing
end

# The matrix-side refresh behind `reinit!` and `cache.prob = prob`. A new state size or border
# width gets a new matrix, right-hand side and inner cache, built as at `init`.
function _refresh!(cache::DirectCache, refactor::Bool)
    prob = cache.prob
    _check_problem_sizes(prob)
    matrix_type, rhs_type = _direct_eltypes(prob)
    if matrix_type !== eltype(cache.matrix) || rhs_type !== eltype(cache.rhs)
        throw(
            ArgumentError(
                "a DirectBLS cache requires the same assembled matrix and right-hand side element types; call init with the new problem instead"
            )
        )
    end
    if length(cache.rhs) != length(prob.f) + _border_width(prob.b)
        cache.matrix, cache.rhs, cache.inner = _direct_parts(prob, cache.alg, cache.kwargs)
    elseif refactor
        cache.inner.A = _assemble!(cache.matrix, prob)
    end
    return nothing
end

function SciMLBase.solve!(cache::DirectCache{<:Any, Nothing})
    prob = cache.prob
    matrix = _assemble(prob)
    cache.stale = false
    rhs = vcat(vec(prob.f), _border_width(prob.b) == 1 ? [prob.g] : collect(prob.g))
    sol = solve!(init(LinearProblem(matrix, rhs), cache.alg.inner; cache.kwargs...))
    return _direct_solution(sol, prob)
end

function SciMLBase.solve!(cache::DirectCache)
    cache.stale && _sync!(cache, true)
    prob = cache.prob
    _check_problem_sizes(prob)
    length(cache.rhs) == length(prob.f) + _border_width(prob.b) || throw(
        DimensionMismatch("problem size changed in place; call reinit! before solving with factorization reuse")
    )
    # Some backends solve in place and overwrite `b`, so it is restacked for every solve.
    cache.inner.b = _stack_rhs!(cache.rhs, prob)
    return _direct_solution(solve!(cache.inner), prob)
end

function _direct_solution(sol, prob)
    n, m = length(prob.f), _border_width(prob.b)
    # Give `v` the shape of the state back, so a 2D state comes out 2D.
    v = reshape(sol.u[1:n], size(prob.f))
    tail = sol.u[(n + 1):end]
    return BorderedLinearSolution(v, m == 1 ? tail[1] : tail, sol.retcode)
end

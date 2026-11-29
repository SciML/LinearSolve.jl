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
end

function SciMLBase.init(prob::BorderedLinearProblem, alg::DirectBLS; kwargs...)
    g = _check_problem_sizes(prob)
    if alg.reuse_factorization
        J = _as_matrix(prob.J)
        return DirectCache(alg, _direct_parts(prob, J, g, alg, kwargs)..., prob, kwargs)
    end
    J = prob.J isa AbstractMatrix ? prob.J : Matrix(prob.J)
    _check_jacobian_size(J, length(prob.f))
    return DirectCache(alg, nothing, nothing, nothing, prob, kwargs)
end

function _assemble(prob::BorderedLinearProblem)
    J = Matrix(prob.J)
    _check_jacobian_size(J, length(prob.f))
    bcols = reduce(hcat, [vec(x) for x in _border_parts(prob.b)])
    ccols = reduce(hcat, [vec(x) for x in _border_parts(prob.c)])
    d = _border_width(prob.b) == 1 ? fill(prob.d, 1, 1) : Array(prob.d)
    return [J bcols; ccols' d]
end

function _direct_matrix_eltype(prob::BorderedLinearProblem, J)
    return promote_type(
        eltype(J), map(eltype, _border_parts(prob.b))...,
        map(eltype, _border_parts(prob.c))..., eltype(prob.d)
    )
end

_direct_rhs_eltype(prob, g) = promote_type(eltype(prob.f), eltype(g))

# The assembled matrix and stacked right-hand side of `prob`, and the `LinearSolve` cache over them.
function _direct_parts(
        prob::BorderedLinearProblem, J, g, alg::DirectBLS, kwargs,
        matrix_type = _direct_matrix_eltype(prob, J), rhs_type = _direct_rhs_eltype(prob, g)
    )
    n, m = length(prob.f), _border_width(prob.b)
    matrix = _assemble!(Matrix{matrix_type}(undef, n + m, n + m), J, prob)
    rhs = _stack_rhs!(Vector{rhs_type}(undef, n + m), prob, g)
    return matrix, rhs, init(LinearProblem(matrix, rhs), alg.inner; kwargs...)
end

function _assemble!(matrix::AbstractMatrix, J, prob::BorderedLinearProblem)
    n, m = length(prob.f), _border_width(prob.b)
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

function _stack_rhs!(rhs::AbstractVector, prob::BorderedLinearProblem, g)
    n = length(prob.f)
    copyto!(view(rhs, 1:n), vec(prob.f))
    if _border_width(prob.b) == 1
        rhs[n + 1] = g
    else
        copyto!(view(rhs, (n + 1):length(rhs)), g)
    end
    return rhs
end

# The border sits in the assembled matrix, so a new one refactors too.
_refactors(::DirectCache, J, b, c, d) = !(isnothing(J) && isnothing(b) && isnothing(c) && isnothing(d))

# Validate coefficient updates before accepting them, as for the reusable cache.
function _refresh!(::DirectCache{<:Any, Nothing}, prob, g, refactor::Bool)
    refactor && _assemble(prob)
    return nothing
end

# Prepare replacements without writing where the live LU factors or RHS may be stored.
function _refresh!(cache::DirectCache, prob, g, refactor::Bool)
    refactor |= length(cache.rhs) != length(prob.f) + _border_width(prob.b)
    J = refactor ? _as_matrix(prob.J) : cache.matrix
    matrix_type = refactor ? _direct_matrix_eltype(prob, J) : eltype(cache.matrix)
    rhs_type = _direct_rhs_eltype(prob, g)
    if matrix_type !== eltype(cache.matrix) || rhs_type !== eltype(cache.rhs)
        throw(
            ArgumentError(
                "a DirectBLS cache requires the same assembled matrix and right-hand side element types; call init with the new problem instead"
            )
        )
    end
    if refactor
        matrix, rhs, inner = _direct_parts(prob, J, g, cache.alg, cache.kwargs, matrix_type, rhs_type)
        cache.inner = inner
        # The element type checks above ensure these buffers have the exact field types.
        setfield!(cache, :matrix, matrix)
        setfield!(cache, :rhs, rhs)
    end
    return nothing
end

function SciMLBase.solve!(cache::DirectCache{<:Any, Nothing})
    prob = cache.prob
    g = _check_problem_sizes(prob)
    matrix = _assemble(prob)
    rhs = vcat(vec(prob.f), g isa Number ? [g] : collect(g))
    sol = solve!(init(LinearProblem(matrix, rhs), cache.alg.inner; cache.kwargs...))
    return _direct_solution(sol, prob)
end

function SciMLBase.solve!(cache::DirectCache)
    prob = cache.prob
    g = _check_problem_sizes(prob)
    length(cache.rhs) == length(prob.f) + _border_width(prob.b) || throw(
        DimensionMismatch("problem size changed in place; call reinit! before solving with factorization reuse")
    )
    # Some backends solve in place and overwrite `b`, so it is restacked for every solve.
    cache.inner.b = _stack_rhs!(cache.rhs, prob, g)
    return _direct_solution(solve!(cache.inner), prob)
end

function _direct_solution(sol, prob)
    n, m = length(prob.f), _border_width(prob.b)
    # Give `v` the shape of the state back, so a 2D state comes out 2D.
    v = reshape(sol.u[1:n], size(prob.f))
    tail = sol.u[(n + 1):end]
    return BorderedLinearSolution(v, m == 1 ? tail[1] : tail, sol.retcode)
end

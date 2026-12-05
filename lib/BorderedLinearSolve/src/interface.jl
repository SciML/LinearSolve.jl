"""
    solve(prob::BorderedLinearProblem, alg)

Solve the bordered system in one shot. Use `init` plus `solve!` instead when the
same `J` is solved against repeatedly, which is the case this package is for.
"""
SciMLBase.solve(prob::BorderedLinearProblem, alg; kwargs...) =
    solve!(SciMLBase.init(prob, alg; kwargs...))

SciMLBase.solve(prob::BorderedLinearProblem; kwargs...) =
    SciMLBase.solve(prob, BorderingBLS(); kwargs...)

"""
    reinit!(cache; J = nothing, b = nothing, c = nothing, d = nothing, f = nothing, g = nothing)

Replace the given parts of the cached problem and keep the rest, as `LinearSolve`'s
`reinit!` does for its own cache.

Passing `J` prepares a fresh factorization for the next `solve!`, including when `J`
is the same array changed in place. For [`BorderingBLS`](@ref), pass `J` after each
in-place change. Updating only the border or the right-hand side reuses its factorization.
With aliasing enabled, an LU solve may overwrite `J` with its factors, so restore the
full coefficient matrix or pass a fresh one before calling `reinit!`.

[`DirectBLS`](@ref) assembles and refactors on every solve.

Assigning `cache.prob = prob` replaces the whole problem. `DirectBLS` refactors after a
replacement. `BorderingBLS` keeps its factors when the replacement has the identical
`J` and state shape. After changing `J` in place, call `reinit!(cache; J)` explicitly.

The new parts may change the state's size or shape. For `BorderingBLS`, changes that
require a refactor build a fresh inner cache before replacing the current one.

An update that throws leaves the previous problem and its cached factors intact. If you
edited a caller-owned array in place before a rejected update, restore its contents or
retry the update successfully before solving against the changed coefficients.

Neither way of updating may change the type of a part, since the cache is typed for its
problem. A tuple border of another length, a wide border for a single one, or an `Int` for
a `Float64` throws an `ArgumentError`. Call `init` for such a problem instead, or give a
border whose width will change as a vector of states.
"""
function SciMLBase.reinit!(
        cache::Union{BorderedCache, DirectCache};
        J = nothing, b = nothing, c = nothing, d = nothing, f = nothing, g = nothing
    )
    old = getfield(cache, :prob)
    prob = BorderedLinearProblem(
        something(J, old.J), something(b, old.b), something(c, old.c),
        something(d, old.d), something(f, old.f), something(g, old.g)
    )
    _install!(cache, prob, _refactors(cache, J, b, c, d))
    return nothing
end

# Whether a change of these parts invalidates the cache's factorization: that of `J`.
_refactors(cache, J, b, c, d) = !isnothing(J)
_refactors(::DirectCache, J, b, c, d) = !(isnothing(J) && isnothing(b) && isnothing(c) && isnothing(d))

function Base.setproperty!(cache::Union{BorderedCache, DirectCache}, name::Symbol, x)
    if name === :prob
        _replace_problem!(cache, x)
    else
        setfield!(cache, name, convert(fieldtype(typeof(cache), name), x))
    end
    return x
end

function _replace_problem!(cache::BorderedCache, prob::BorderedLinearProblem)
    # An aliased Jacobian may already hold its factors. Reuse them for the same J.
    return _install!(cache, prob, prob.J !== cache.prob.J)
end

_replace_problem!(cache::DirectCache, prob::BorderedLinearProblem) = _install!(cache, prob, true)

# Validate the new problem and any replacement inner cache before publishing `prob`.
function _install!(cache, prob::BorderedLinearProblem, refactor::Bool)
    _check_types(cache, prob)
    _check_problem_sizes(prob)
    # A matrix-free J acts on states of one shape, so a new shape refactors too.
    _refresh!(cache, prob, refactor || size(prob.f) != size(cache.prob.f))
    setfield!(cache, :prob, prob)
    return nothing
end

function _refresh!(::DirectCache, prob, refactor::Bool)
    refactor && _direct_jacobian(prob)
    return nothing
end

# A cache's buffers are typed for the problem it was built for, so an update cannot change
# the type of any part, such as the length of a tuple border.
function _check_types(cache, prob::BorderedLinearProblem)
    P = fieldtype(typeof(cache), :prob)
    prob isa P && return nothing
    changed = [
        "$name from $(fieldtype(P, name)) to $(fieldtype(typeof(prob), name))"
            for name in fieldnames(P) if fieldtype(P, name) != fieldtype(typeof(prob), name)
    ]
    throw(
        ArgumentError(
            "an update cannot change the type of a part of the problem, but this one changes " *
                "$(join(changed, ", ")); call init with the new problem instead"
        )
    )
end

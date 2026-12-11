# Shared iterative refinement core.
#
# One guarded refinement loop, `_refine!`, serves every algorithm that refines a solution
# with a cheaper solver: the mixed-precision LU factorizations (`refine = N`) and the
# generic `IterativeRefinement` wrapper. A caller supplies only how to solve for the
# correction, as a callable `correct!(d, r)`, and the update rule.

"""
    AbstractRefinementUpdate

Supertype of the rules that decide how a correction `d` changes the iterate `u`.
"""
abstract type AbstractRefinementUpdate end

"""
    StandardUpdate()

Classical refinement update `u ← u + d`.
"""
struct StandardUpdate <: AbstractRefinementUpdate end

"""
    LineSearchUpdate()

Refinement update `u ← u + α*d`, where `α = ⟨A*d, r⟩ / ‖A*d‖²` minimizes the residual norm
`‖r - α*A*d‖`. It costs one extra product with `A` per step. For a matrix right-hand side
each column gets its own `α`, which minimizes the residual of that column.
"""
struct LineSearchUpdate <: AbstractRefinementUpdate end

"""
    _update_rule(rule::Symbol) -> AbstractRefinementUpdate

Convert `:standard` or `:linesearch` to the matching update rule. Any other symbol throws
an `ArgumentError`.
"""
function _update_rule(rule::Symbol)
    rule === :standard && return StandardUpdate()
    rule === :linesearch && return LineSearchUpdate()
    throw(
        ArgumentError(
            "`refine_update` must be `:standard` or `:linesearch`, got `$rule`"
        )
    )
end

# Check the refinement keywords in a constructor: `refine` must be nonnegative, and
# `refine_update` must name a rule (the `ArgumentError` comes from `_update_rule`)
function _validate_refine(refine, rule)
    refine >= 0 ||
        throw(ArgumentError("`refine` must be nonnegative, got `$refine`"))
    _update_rule(rule)
    return nothing
end

# r = b - A*u, and its norm
function _residual!(r, A, b, u)
    copyto!(r, b)
    mul!(r, A, u, -one(eltype(r)), one(eltype(r)))
    return norm(r)
end

# Overwrite the correction `d` with the candidate solution
function _candidate!(d, w, u, r, A, ::StandardUpdate)
    d .+= u
    return d
end

function _candidate!(d, w, u, r, A, ::LineSearchUpdate)
    mul!(w, A, d)
    _linesearch_step!(d, w, u, r)
    return d
end

_linesearch_step!(d::AbstractVector, w, u, r) = _linesearch_column!(d, w, u, r)
function _linesearch_step!(d::AbstractMatrix, w, u, r)
    for j in axes(d, 2)
        _linesearch_column!(view(d, :, j), view(w, :, j), view(u, :, j), view(r, :, j))
    end
    return d
end

function _linesearch_column!(d, w, u, r)
    ww = real(dot(w, w))
    α = iszero(ww) ? one(eltype(u)) : dot(w, r) / ww
    @. d = u + α * d
    return d
end

"""
    _refine!(correct!, u, A, b, buffers, update; maxiters, tol = 0, stagnation = 0.5)

Refine `u`, an approximate solution of `A*u = b` (a vector or a matrix), in place. Each
step computes the residual `r = b - A*u`, asks `correct!(d, r)` to fill `d` with an
approximate solution of `A*d = r`, and forms a candidate from `d` with `update`.

A step is accepted only if it lowers `‖r‖`, so the residual of the result is never larger
than that of the input. A smaller residual usually, but not always, means a more accurate
solution. A candidate whose residual is not smaller, or is `NaN`, ends the loop and is
discarded.
The loop also ends when `‖r‖ ≤ tol`, after `maxiters` steps, or when a step lowers `‖r‖`
by less than a factor `stagnation`.

`buffers` is `(r, d, w)`, arrays shaped like `u`. Returns `(; iters, resnorm, converged)`:
the accepted steps, the final residual norm, and whether `‖r‖ ≤ tol`.
"""
function _refine!(
        correct!, u, A, b, buffers, update::AbstractRefinementUpdate;
        maxiters::Integer, tol::Real = 0, stagnation::Real = 0.5
    )
    r, d, w = buffers
    rn = _residual!(r, A, b, u)
    iters = 0
    for _ in 1:maxiters
        (rn ≤ tol || !isfinite(rn)) && break

        correct!(d, r)
        _candidate!(d, w, u, r, A, update) # `d` now holds the candidate solution
        rn_new = _residual!(r, A, b, d)

        # Written as a negated comparison so that a NaN residual is rejected. A step that
        # leaves the residual unchanged (a zero correction, say) is rejected too.
        !(rn_new < rn) && break
        copyto!(u, d)
        iters += 1

        stagnated = rn_new ≥ stagnation * rn
        rn = rn_new
        stagnated && break
    end
    return (; iters, resnorm = rn, converged = rn ≤ tol)
end

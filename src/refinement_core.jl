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
    MultiDirectionUpdate(directions)

Refinement update `u ← u + D*c`, where the columns of `D` are the last `directions`
corrections and `c` minimizes the residual norm `‖r - A*D*c‖`. With `directions = 1` it is
`LineSearchUpdate`. It costs one extra product with `A` per step, as the line
search does, and `O(n * directions²)` for the small least-squares problem. A
configuration only: `_refinement_state` builds the `MultiDirectionState` that
holds the history.
"""
struct MultiDirectionUpdate <: AbstractRefinementUpdate
    directions::Int
    function MultiDirectionUpdate(directions::Integer)
        directions ≥ 1 ||
            throw(ArgumentError("`directions` must be at least 1, got $directions"))
        return new(directions)
    end
end

"""
    MultiDirectionState

The history of a `MultiDirectionUpdate`: the last `k` corrections `D[i]`, their
products `W[i] = A*D[i]`, and work space for the least-squares problem. Each array is
shaped like `u`, and a matrix right-hand side solves one least-squares problem per column.
"""
mutable struct MultiDirectionState{V, T, TR} <: AbstractRefinementUpdate
    D::Vector{V}      # corrections, a ring buffer
    W::Vector{V}      # A * D[i]
    Q::Vector{V}      # orthonormal basis of the kept W columns, for the current column
    R::Matrix{T}      # upper triangular factor, for the current column
    y::Vector{T}      # least-squares coefficients of the kept columns
    s::Vector{TR}     # scales ‖W[i]‖ of the kept columns
    keep::Vector{Int} # ring buffer indices of the kept columns
    count::Int        # corrections stored
    head::Int         # index of the newest correction
end

"""
    _refinement_state(update, u)

The update rule to pass to `_refine!`: the rule itself for the rules without history, and
a `MultiDirectionState` with arrays shaped like `u` for a
`MultiDirectionUpdate`. Built once per cache.
"""
_refinement_state(update::AbstractRefinementUpdate, u) = update
function _refinement_state(update::MultiDirectionUpdate, u)
    k = update.directions
    T = eltype(u)
    arrays() = [similar(u) for _ in 1:k]
    return MultiDirectionState(
        arrays(), arrays(), arrays(), zeros(T, k, k), zeros(T, k), zeros(real(T), k),
        zeros(Int, k), 0, 0
    )
end

# Clear the history at the start of a solve; the rules without history have none
_reset_history!(update::AbstractRefinementUpdate) = update
function _reset_history!(state::MultiDirectionState)
    state.count = 0
    state.head = 0
    return state
end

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

function _candidate!(d, w, u, r, A, state::MultiDirectionState)
    k = length(state.D)
    state.head = mod1(state.head + 1, k)
    state.count = min(state.count + 1, k)
    copyto!(state.D[state.head], d)
    mul!(state.W[state.head], A, d)
    if d isa AbstractVector
        _multidirection_column!(d, u, r, state, identity)
    else
        for j in axes(d, 2)
            col = _Column(j)
            _multidirection_column!(col(d), col(u), col(r), state, col)
        end
    end
    return d
end

# Column `j` of a matrix right-hand side
struct _Column
    j::Int
end
(c::_Column)(x) = view(x, :, c.j)

# Overwrite `d` with `u + D*c`, `c = argmin ‖r - W*c‖`, for one column. The small problem
# is solved by QR: the columns of `W` are normalized, then orthogonalized newest first by
# modified Gram-Schmidt with one reorthogonalization. A column with little left after
# that is dropped. The newest correction is always kept, so in exact arithmetic the step
# reduces the residual at least as much as the line search does.
function _multidirection_column!(d, u, r, state, col)
    (; D, W, Q, R, y, s, keep) = state
    k = length(D)
    drop = sqrt(eps(real(eltype(R))))
    m = 0
    for age in 0:(state.count - 1)
        i = mod1(state.head - age, k)
        wi = col(W[i])
        si = norm(wi)
        (iszero(si) || !isfinite(si)) && continue
        q = col(Q[m + 1])
        @. q = wi / si
        for p in 1:m
            R[p, m + 1] = 0
        end
        for _ in 1:2, p in 1:m
            qp = col(Q[p])
            h = dot(qp, q)
            R[p, m + 1] += h
            @. q -= h * qp
        end
        nq = norm(q)
        nq > drop || continue
        @. q /= nq
        m += 1
        R[m, m] = nq
        s[m] = si
        keep[m] = i
    end
    copyto!(d, u)
    m == 0 && return d
    for p in 1:m
        y[p] = dot(col(Q[p]), r)
    end
    for p in m:-1:1
        for l in (p + 1):m
            y[p] -= R[p, l] * y[l]
        end
        y[p] /= R[p, p]
    end
    for p in 1:m
        c = y[p] / s[p]
        @. d += c * $(col(D[keep[p]]))
    end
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
by less than a factor `stagnation`. The mixed precision LUs keep the default `0.5`: with an
LU correction, more steps after such a step gave no gain in our tests. `IterativeRefinement`
passes `1`, so only a step that does not lower `‖r‖` ends the loop, because a capped
Krylov inner solver lowers it by less than half per step and still converges.

`buffers` is `(r, d, w)`, arrays shaped like `u`. Returns `(; iters, resnorm, converged)`:
the accepted steps, the final residual norm, and whether `‖r‖ ≤ tol`.
"""
function _refine!(
        correct!, u, A, b, buffers, update::AbstractRefinementUpdate;
        maxiters::Integer, tol::Real = 0, stagnation::Real = 0.5
    )
    r, d, w = buffers
    _reset_history!(update)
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

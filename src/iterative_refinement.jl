# Iterative Refinement (IR): a meta-algorithm that wraps any inner solver, optionally
# solving in a lower precision, and refines the solution against the original matrix with
# the shared loop `_refine!` of `refinement_core.jl`.
#
# Reference: Wu, Squillante, Kalantzis, Horesh, "Stable iterative refinement for
# solving linear systems with inaccurate computation", Journal of Computational and
# Applied Mathematics 471 (2026) 116746, doi:10.1016/j.cam.2025.116746;
# arXiv:2309.07865v3 (2025).

"""
    AbstractIterativeRefinement <: SciMLLinearSolveAlgorithm

Supertype of the iterative refinement algorithms. They wrap an inner solver and refine
its solution against the original matrix.
"""
abstract type AbstractIterativeRefinement <: SciMLLinearSolveAlgorithm end

needs_concrete_A(::AbstractIterativeRefinement) = true
# Non-destructive, like the Krylov methods: `A` and `b` are only read, and the inner
# solver works on its own copy of `A`, so there is no need to copy them
default_alias_A(::AbstractIterativeRefinement, A, b) = true
default_alias_b(::AbstractIterativeRefinement, A, b) = true

"""
    IterativeRefinement(
        inner_alg::SciMLLinearSolveAlgorithm;
        inner_precision = nothing, update = :standard, directions = 5, maxiters = 20
    )

Solve `A*u = b` with `inner_alg`, then refine `u` with corrections from `inner_alg`,
computing the residual `b - A*u` in the precision of `A`.

# Keywords

  - `inner_precision`: element type for `inner_alg`, e.g. `Float32`, a real or complex
    floating-point type. `nothing` (default) uses the precision of `A`. A complex `A` or
    `b` gets the matching complex type.
  - `update`: the refinement algorithm.
      + `:standard`: classical refinement, `u ← u + d` (Algorithm 1 of [1]).
      + `:linesearch`: stable refinement, `u ← u + α*d` with `α` minimizing the residual
        norm (Algorithm 2 of [1]).
      + `:multidirection`: stable refinement with multiple directions, `u ← u + D*c`,
        where `D` holds the last `directions` corrections and `c` minimizes the residual
        norm (Algorithm 3 of [2]). It can help an inner Krylov solver with a capped
        iteration count, whose corrections are poor but improve on each other.
  - `directions`: corrections kept by `:multidirection`, at least 1. Ignored otherwise.
  - `maxiters`: maximum refinement steps, at least 0. The `maxiters` of `solve` goes to
    `inner_alg`.

The preconditioners `Pl` and `Pr` given to `solve` or `init` are passed to `inner_alg`,
which applies them to vectors in the inner precision. Without them, a `precs` of
`inner_alg` builds the preconditioners from the inner matrix, again when `A` or `p`
changes. The problem's parameters `p` are passed to `inner_alg` too.

Refinement stops at `‖r‖ ≤ abstol + reltol*‖b‖` (both default to `√eps`; lower both for
full accuracy), after `maxiters` steps, or when the residual stops decreasing. A step
that does not lower the residual is rejected. The return code is `Success`, `MaxIters`,
`Stalled`, or `Failure` if the first inner solve fails or the residual is not finite. An
inner solver that reports `Singular` gives `Singular` when it works in the precision of
`A`, and `Failure` otherwise, as the mixed precision LUs do: a matrix rounded to a lower
precision can be singular when `A` is not. The inner solver's `max_iters` messages are
silenced; the wrapper reports its own.

A Float32 inner LU can be expected to converge for `cond(A)` up to about `1e7`, as for the
mixed precision LUs. `:linesearch` helps when the corrections do not already minimize the
residual. With an LU inner solver it gave no gain over `:standard` in our tests, and it
costs one more product with `A` per step. `:multidirection` gave no gain with an LU inner
solver either.

# Examples

```julia
alg = IterativeRefinement(LUFactorization(); inner_precision = Float32)
alg = IterativeRefinement(
    KrylovJL_GMRES(itmax = 20); inner_precision = Float32, update = :multidirection
)
sol = solve(LinearProblem(A, b), alg)
```

# References

 1. C. W. Wu, M. S. Squillante, V. Kalantzis and L. Horesh, "Stable iterative refinement
    for solving linear systems with inaccurate computation", Journal of Computational and
    Applied Mathematics 471 (2026) 116746,
    [doi:10.1016/j.cam.2025.116746](https://doi.org/10.1016/j.cam.2025.116746).
 2. C. W. Wu, M. S. Squillante, V. Kalantzis and L. Horesh, "Stable iterative refinement
    algorithms for solving linear systems", 2025,
    [arXiv:2309.07865](https://arxiv.org/abs/2309.07865).
"""
struct IterativeRefinement{
        I <: SciMLLinearSolveAlgorithm, P, U <: AbstractRefinementUpdate,
    } <: AbstractIterativeRefinement
    inner_alg::I
    # `P` is `Nothing` or `Type{T}` for `inner_precision = T`, so that the inner element
    # type, and with it the inner cache, is known from the algorithm's type
    inner_precision::P
    update::U
    maxiters::Int

    function IterativeRefinement(
            inner_alg::SciMLLinearSolveAlgorithm, inner_precision::Union{Type, Nothing},
            update::AbstractRefinementUpdate, maxiters::Integer
        )
        _validate_inner_precision(inner_precision)
        maxiters >= 0 ||
            throw(ArgumentError("`maxiters` must be nonnegative, got `$maxiters`"))
        P = inner_precision === nothing ? Nothing : Type{inner_precision}
        return new{typeof(inner_alg), P, typeof(update)}(
            inner_alg, inner_precision, update, maxiters
        )
    end
end

function IterativeRefinement(
        inner_alg::SciMLLinearSolveAlgorithm;
        inner_precision::Union{Type, Nothing} = nothing,
        update::Symbol = :standard, directions::Int = 5, maxiters::Int = 20
    )
    rule = _wrapper_update_rule(update, directions)
    return IterativeRefinement(inner_alg, inner_precision, rule, maxiters)
end

_validate_inner_precision(::Nothing) = nothing
function _validate_inner_precision(T::Type)
    # Concrete, with a concrete real part: `Complex{AbstractFloat}` is concrete but its
    # parts are not
    T <: Union{AbstractFloat, Complex{<:AbstractFloat}} && isconcretetype(T) &&
        isconcretetype(real(T)) && return nothing
    throw(
        ArgumentError(
            "`inner_precision` must be `nothing` or a concrete floating-point type " *
                "such as `Float32`, got `$T`"
        )
    )
end

function _wrapper_update_rule(update::Symbol, directions::Int)
    update === :standard && return StandardUpdate()
    update === :linesearch && return LineSearchUpdate()
    update === :multidirection && return MultiDirectionUpdate(directions)
    throw(
        ArgumentError(
            "`update` must be `:standard`, `:linesearch` or `:multidirection`, " *
                "got `$update`"
        )
    )
end

# Element type for the inner solver: a complex `T` keeps a complex inner type
_inner_eltype(::Nothing, ::Type{T}) where {T} = T
function _inner_eltype(::Type{S}, ::Type{T}) where {S, T}
    return T <: Complex && !(S <: Complex) ? Complex{S} : S
end

# A copy of `A` for the inner solver. It is never `A` itself, because an in-place
# factorization would destroy the matrix that the residual needs.
function _inner_matrix(A, ::Type{T}) where {T}
    A_inner = convert(AbstractMatrix{T}, A)
    return A_inner === A ? copy(A) : A_inner
end

# Give the inner solver the current `A` in its precision. A dense inner matrix of the right
# size is overwritten in place, which avoids allocating a new one. Assigning `inner.A`
# marks the inner cache for refactorization either way.
function _set_inner_matrix!(inner, A)
    A_inner = inner.A
    if A_inner isa Matrix && size(A_inner) == size(A) && A_inner !== A
        A_inner .= A
        inner.A = A_inner
    else
        inner.A = _inner_matrix(A, eltype(A_inner))
    end
    return nothing
end

# The verbosity of the inner solver, with `max_iters` silenced: a capped inner solver
# reaches its limit at every step by design, and the wrapper reports its own limit
_inner_verbosity(verbose) = _inner_verbosity(first(_process_verbose_param(verbose)))
_inner_verbosity(verbose::LinearVerbosity{false}) = verbose
function _inner_verbosity(verbose::LinearVerbosity)
    levels = (name => getfield(verbose, name) for name in fieldnames(typeof(verbose)))
    # `levels` includes `max_iters`; the explicit keyword after the splat overrides it
    return LinearVerbosity(; levels..., max_iters = SciMLLogging.Silent())
end

mutable struct IterativeRefinementCache{TC, TB, TU, TR}
    inner_cache::TC # LinearCache of the inner solver, in the inner precision
    buffers::TB     # `(r, d, w)` in the outer precision
    update::TU      # the update rule, with its history for `:multidirection`
    iter::Int       # refinement steps taken by the last solve
    resnorm::TR     # residual norm after the last solve
end

function init_cacheval(
        alg::IterativeRefinement, A, b, u, Pl, Pr, maxiters::Int, abstol, reltol,
        verbose, assumptions::OperatorAssumptions, p = SciMLBase.NullParameters()
    )
    A = convert(AbstractMatrix, A)
    # A real `A` with a complex `b` keeps a real inner matrix and a complex inner `b`
    TA = _inner_eltype(alg.inner_precision, eltype(A))
    Tb = _inner_eltype(alg.inner_precision, promote_type(eltype(A), eltype(b)))
    inner_prob = LinearProblem(_inner_matrix(A, TA), similar(b, Tb), p)
    # The inner problem's arrays are private to this cache, so the inner solver may use
    # them directly instead of copying them
    inner_cache = init(
        inner_prob, alg.inner_alg; maxiters, abstol, reltol,
        Pl = _given_precond(Pl), Pr = _given_precond(Pr),
        verbose = _inner_verbosity(verbose), assumptions,
        alias = LinearAliasSpecifier(alias_A = true, alias_b = true)
    )
    return IterativeRefinementCache(
        inner_cache, (similar(u), similar(u), similar(u)),
        _refinement_state(alg.update, u), 0, zero(real(eltype(u)))
    )
end

# `init` turns a preconditioner that was not given into an `IdentityOperator`. Passing that
# on would stop the inner solver from building its own from its `precs`.
_given_precond(::IdentityOperator) = nothing
_given_precond(P) = P

# Pass on the settings changed since `init`. An inner solver with a `precs` keeps the
# preconditioners it builds. An identity `Pl` or `Pr` is the default and is not passed;
# each field keeps the type it had at `init`, so a preconditioner given then never is one.
function _sync_inner!(inner, cache)
    if !_has_own_precs(inner.alg)
        cache.Pl isa IdentityOperator || inner.Pl === cache.Pl || (inner.Pl = cache.Pl)
        cache.Pr isa IdentityOperator || inner.Pr === cache.Pr || (inner.Pr = cache.Pr)
    end
    inner.maxiters = cache.maxiters
    # Only on a change: setting `p` marks the inner preconditioners for rebuilding
    inner.p === cache.p || (inner.p = cache.p)
    return nothing
end

# Solves `A*d = r` with the inner solver: converts `r` to the inner precision, solves
# from a zero initial guess, and converts the result back. The result is read from the
# returned solution, since not every solver writes it into `cache.u`.
#
# `r` shrinks at every step, towards the bottom of the inner precision's range, so it is
# scaled to about unit norm first. Otherwise a stopping test on the absolute residual
# (an `abstol`, or `SimpleGMRES` stopping once `‖r‖ + 1 == 1`) ends the solve early. The
# scale is a power of two, which is exact, so a direct solver gives the same correction.
struct InnerCorrection{C}
    inner_cache::C
end

function (c::InnerCorrection)(d, r)
    inner = c.inner_cache
    s = _residual_scale(r)
    inner.b .= r ./ s
    fill!(inner.u, 0)
    d .= solve!(inner).u .* s
    return d
end

# A power of two near `‖r‖`, or 1 for a zero or non-finite `‖r‖`
function _residual_scale(r)
    rn = norm(r)
    return iszero(rn) || !isfinite(rn) ? one(rn) : exp2(oftype(rn, exponent(rn)))
end

# The cache's arrays were built for the shapes of `A`, `b` and `u` at `init`. After
# `resize!`, or with a `b` of another number of columns, they no longer fit and are built
# again.
function _cacheval_fits(ir, A, b, u)
    return size(ir.inner_cache.A) == size(A) && size(ir.inner_cache.b) == size(b) &&
        size(first(ir.buffers)) == size(u)
end

function SciMLBase.solve!(cache::LinearCache, alg::IterativeRefinement; kwargs...)
    A = convert(AbstractMatrix, cache.A)
    # A `b` of another size gets a new solution buffer, zeroed because it is the initial
    # guess. An offset `b` of the same size keeps `u`.
    u = cache.u
    if u isa AbstractMatrix && cache.b isa AbstractMatrix && size(u) != size(cache.b)
        fill!(_batch_buffer!(cache, cache.b), zero(eltype(u)))
    end
    if !_cacheval_fits(cache.cacheval, A, cache.b, cache.u)
        cache.cacheval = init_cacheval(
            alg, A, cache.b, cache.u, cache.Pl, cache.Pr, cache.maxiters, cache.abstol,
            cache.reltol, cache.verbose, cache.assumptions, cache.p
        )
    end
    ir = cache.cacheval
    inner = ir.inner_cache
    _sync_inner!(inner, cache)
    if cache.isfresh
        _set_inner_matrix!(inner, A)
        cache.isfresh = false
    end

    # `b` as supplied: writing the solution into `cache.u` overwrites `cache.b` when they
    # share storage
    b = Base.mightalias(cache.u, cache.b) ? copy(cache.b) : cache.b

    # First solve, in the inner precision. The current `cache.u` (`u0`, or the previous
    # solution) is the initial guess, which iterative inner solvers use.
    copyto!(inner.b, b)
    copyto!(inner.u, cache.u)
    inner_sol = solve!(inner)
    copyto!(cache.u, inner_sol.u)
    if inner_sol.retcode == ReturnCode.Failure || inner_sol.retcode == ReturnCode.Singular
        ir.iter = 0
        ir.resnorm = _residual!(ir.buffers[1], A, b, cache.u)
        retcode = eltype(inner.A) == eltype(A) ? inner_sol.retcode : ReturnCode.Failure
        return SciMLBase.build_linear_solution(
            alg, cache.u, ir.resnorm, nothing; retcode, iters = 0
        )
    end

    tol = cache.abstol + cache.reltol * norm(b)
    info = _refine!(
        InnerCorrection(inner), cache.u, A, b, ir.buffers, ir.update;
        maxiters = alg.maxiters, tol, stagnation = 1
    )
    ir.iter = info.iters
    ir.resnorm = info.resnorm

    retcode = if !isfinite(info.resnorm)
        ReturnCode.Failure
    elseif info.converged
        ReturnCode.Success
    elseif info.iters >= alg.maxiters
        alg.maxiters > 0 && @SciMLMessage(
            "IterativeRefinement reached maxiters refinement steps",
            cache.verbose, :max_iters
        )
        ReturnCode.MaxIters
    else
        ReturnCode.Stalled
    end
    return SciMLBase.build_linear_solution(
        alg, cache.u, info.resnorm, nothing; retcode, iters = info.iters
    )
end

# The outer tolerances are read from the cache at solve time. The inner cache gets the new
# values too: a Krylov inner solver stops once its residual is below its `abstol`, so a
# looser `abstol` left from `init` would end each correction solve at once. An inner
# solver that keeps its tolerances elsewhere (HYPRE, a nested `IterativeRefinement`) is
# then told to update them; a factorization has none.
function update_tolerances_internal!(
        cache::LinearCache, alg::IterativeRefinement, abstol, reltol
    )
    inner = cache.cacheval.inner_cache
    abstol === nothing || (inner.abstol = abstol)
    reltol === nothing || (inner.reltol = reltol)
    inner.alg isa AbstractFactorization ||
        update_tolerances_internal!(inner, inner.alg, abstol, reltol)
    return nothing
end

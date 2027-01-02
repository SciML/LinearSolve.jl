module LinearSolveMooncakeExt

using Mooncake: Mooncake, @from_chainrules, MinimalCtx, ReverseMode, NoRData,
    @is_primitive, primal, zero_fcodual, CoDual, rdata, fdata
using LinearSolve: LinearSolve, SciMLLinearSolveAlgorithm, init, solve!, LinearProblem,
    LinearCache, LinearSolveAdjoint,
    OperatorAssumptions, defaultalg
using SciMLBase: SciMLBase

@from_chainrules MinimalCtx Tuple{typeof(SciMLBase.solve), LinearProblem, Nothing} true ReverseMode
@from_chainrules MinimalCtx Tuple{
    typeof(SciMLBase.solve), LinearProblem, SciMLLinearSolveAlgorithm,
} true ReverseMode

function Mooncake.increment_and_get_rdata!(f, r::NoRData, t::LinearProblem)
    f.data.A .+= t.A
    f.data.b .+= t.b

    return NoRData()
end

function Mooncake.increment_and_get_rdata!(f, r::NoRData, t::LinearCache)
    f.fields.A .+= t.A
    f.fields.b .+= t.b
    f.fields.u .+= t.u

    return NoRData()
end

# `init` keeps `prob.A` / `prob.b` when the corresponding alias flag is true.
@is_primitive MinimalCtx ReverseMode Tuple{
    typeof(init), LinearProblem, Union{SciMLLinearSolveAlgorithm, Nothing},
}
@is_primitive MinimalCtx ReverseMode Tuple{
    typeof(Core.kwcall), NamedTuple, typeof(init), LinearProblem,
    Union{SciMLLinearSolveAlgorithm, Nothing},
}

function _init_rrule!!(_prob, _alg, args, kwargs)
    prob = primal(_prob)
    cache = init(prob, primal(_alg), map(primal, args)...; kwargs...)
    y = zero_fcodual(cache)
    A_alias = cache.A === prob.A
    b_alias = cache.b === prob.b
    fields = merge(
        y.dx.fields, (;
            A = A_alias ? _prob.dx.data.A : y.dx.fields.A,
            b = b_alias ? _prob.dx.data.b : y.dx.fields.b,
        )
    )
    function init_adjoint(::NoRData)
        if !A_alias
            _prob.dx.data.A .+= fields.A
        end
        if !b_alias
            _prob.dx.data.b .+= fields.b
        end
        return ntuple(_ -> NoRData(), 3 + length(args))
    end
    return CoDual(cache, typeof(y.dx)(fields)), init_adjoint
end

function Mooncake.rrule!!(
        ::CoDual{typeof(init)}, _prob::CoDual{<:LinearProblem},
        _alg::CoDual{<:Union{SciMLLinearSolveAlgorithm, Nothing}}, args::Vararg{Any, N}
    ) where {N}
    return _init_rrule!!(_prob, _alg, args, (;))
end

function Mooncake.rrule!!(
        ::CoDual{typeof(Core.kwcall)}, _kwargs::CoDual{<:NamedTuple},
        ::CoDual{typeof(init)}, _prob::CoDual{<:LinearProblem},
        _alg::CoDual{<:Union{SciMLLinearSolveAlgorithm, Nothing}}, args::Vararg{Any, N}
    ) where {N}
    kwargs = primal(_kwargs)
    y, pb = _init_rrule!!(_prob, _alg, args, kwargs)
    function init_kw_adjoint(y_rdata)
        rd = pb(y_rdata)
        return (NoRData(), rdata(Mooncake.zero_tangent(kwargs)), rd...)
    end
    return y, init_kw_adjoint
end

# Pre-factorization `A` snapshots for caches whose `solve!` overwrites `cache.A` in-place.
const _SAVED_A_LOCK = ReentrantLock()
const _SAVED_A = WeakKeyDict{LinearCache, Any}()

_preserves_matrix(::LinearSolve.AbstractKrylovSubspaceMethod) = true
function _preserves_matrix(alg::LinearSolve.DefaultLinearSolver)
    return alg.alg === LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES ||
        alg.alg === LinearSolve.DefaultAlgorithmChoice.KrylovJL_CRAIGMR ||
        alg.alg === LinearSolve.DefaultAlgorithmChoice.KrylovJL_LSMR
end
_preserves_matrix(alg) = false

function LinearSolve._cache_A_updated!(cache::LinearCache, A)
    lock(_SAVED_A_LOCK) do
        if haskey(_SAVED_A, cache) && !_preserves_matrix(cache.alg)
            _SAVED_A[cache] = convert(typeof(cache.A), copy(A))
        end
    end
    return nothing
end
@is_primitive MinimalCtx ReverseMode Tuple{
    typeof(LinearSolve._cache_A_updated!), LinearCache, Any,
}
function Mooncake.rrule!!(
        ::CoDual{typeof(LinearSolve._cache_A_updated!)},
        _cache::CoDual{<:LinearCache}, _A::CoDual
    )
    LinearSolve._cache_A_updated!(primal(_cache), primal(_A))
    return zero_fcodual(nothing), _ -> (NoRData(), NoRData(), NoRData())
end

# rrules for solve!
@is_primitive MinimalCtx Tuple{typeof(SciMLBase.solve!), LinearCache, SciMLLinearSolveAlgorithm, Vararg}
@is_primitive MinimalCtx Tuple{typeof(SciMLBase.solve!), LinearCache, Nothing, Vararg}

function Mooncake.rrule!!(sig::CoDual{typeof(SciMLBase.solve!)}, _cache::CoDual{<:LinearSolve.LinearCache}, _alg::CoDual{Nothing}, args::Vararg{Any, N}; kwargs...) where {N}
    cache = primal(_cache)
    assump = OperatorAssumptions()
    _alg.x = defaultalg(cache.A, cache.b, assump)
    return Mooncake.rrule!!(sig, _cache, _alg, args...; kwargs...)
end

function Mooncake.rrule!!(
        ::CoDual{typeof(SciMLBase.solve!)}, _cache::CoDual{<:LinearSolve.LinearCache}, _alg::CoDual{<:SciMLLinearSolveAlgorithm}, args::Vararg{Any, N}; alias_A = zero_fcodual(
            LinearSolve.default_alias_A(
                _alg.x, _cache.x.A, _cache.x.b
            )
        ), kwargs...
    ) where {N}

    cache = primal(_cache)
    alg = primal(_alg)

    (; A, b, sensealg) = cache
    was_fresh = cache.isfresh
    preserves_A = _preserves_matrix(alg)
    A_saved = if preserves_A || was_fresh
        convert(typeof(A), copy(A))
    else
        saved = lock(_SAVED_A_LOCK) do
            get(_SAVED_A, cache, nothing)
        end
        convert(typeof(A), copy(saved === nothing ? A : saved))
    end
    b_orig = copy(b)

    @assert sensealg isa LinearSolveAdjoint "Currently only `LinearSolveAdjoint` is supported for adjoint sensitivity analysis."

    A_ = nothing
    if sensealg.linsolve === missing
        can_reuse_factorization = LinearSolve._can_reuse_cache_factorization(
            alg, cache.cacheval
        )
        if !(
                can_reuse_factorization || alg isa LinearSolve.AbstractKrylovSubspaceMethod ||
                    alg isa LinearSolve.DefaultLinearSolver
            )
            A_ = alg isa LinearSolve.AbstractFactorization ? deepcopy(A_saved) :
                alias_A ? deepcopy(A_saved) : A_saved
        end
    else
        A_ = deepcopy(A_saved)
    end

    sol = zero_fcodual(solve!(cache))
    if was_fresh && !cache.isfresh && !preserves_A
        lock(_SAVED_A_LOCK) do
            _SAVED_A[cache] = convert(typeof(A_saved), copy(A_saved))
        end
    end
    # The route this solve took: a later solve on the same matrix can fall back to QR
    # after this one used LU, and the pullback must still use this solve's LU.
    fell_back = cache.cacheval isa LinearSolve.DefaultLinearSolverInit &&
        cache.cacheval.fell_back_to_qr && !cache.isfresh
    # The matrix a dense QR fallback solved: a later solve overwrites the cache's backup of
    # it, and `cache.A` can hold QR factors.
    A_fwd = sensealg.linsolve === missing && fell_back &&
        !LinearSolve._used_sparse_qr_fallback(cache.alg) ? copy(cache.cacheval.A_backup) : nothing
    fwd = LinearSolve._snapshot_forward_solver(cache, fell_back)
    # Keep the forward solution for the pullback, so it need not re-factorise and
    # re-solve the system to recover it (`cache.u` may be overwritten by later solves).
    u_fwd = copy(sol.x.u)

    function solve!_adjoint(::NoRData)
        ∂∅ = NoRData()
        ∂u = sol.dx.data.u
        # Only a direct read of `cache.u` puts a cotangent on it; `sol.u` has its own.
        if !iszero(fdata(_cache.dx).fields.u)
            error("Adjoint case currently not handled. Instead of using `solve!(cache); s1 = copy(cache.u) ...`, use `sol = solve!(cache); s1 = copy(sol.u)`.")
        end
        if iszero(∂u)
            return (∂∅, rdata(_cache.dx), ∂∅, ntuple(_ -> ∂∅, length(args))...)
        end

        A_adj = A_ === nothing ? A_saved : A_
        λ = LinearSolve._adjoint_solve(
            cache, ∂u, A_adj; use_override = true, fell_back, A_fwd, fwd
        )

        tu = adjoint(u_fwd)
        ∂A = .-(λ .* tu)
        ∂A = LinearSolve._add_nonsquare_pullback!(
            ∂A, cache, A_saved, b_orig, u_fwd, λ, ∂u;
            A_adj, use_override = true, fell_back, A_fwd, fwd
        )
        ∂b = λ

        fdata(_cache.dx).fields.A .+= ∂A
        fdata(_cache.dx).fields.b .+= ∂b

        # rdata for cache is a struct with NoRdata field values
        return (∂∅, rdata(_cache.dx), ∂∅, ntuple(_ -> ∂∅, length(args))...)
    end

    return sol, solve!_adjoint
end

end

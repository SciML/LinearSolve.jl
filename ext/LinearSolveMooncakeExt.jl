module LinearSolveMooncakeExt

using Mooncake: Mooncake, @from_chainrules, MinimalCtx, ReverseMode, NoRData,
    @is_primitive, primal, zero_fcodual, CoDual, rdata, fdata
using LinearSolve: LinearSolve, SciMLLinearSolveAlgorithm, init, solve!, LinearProblem,
    LinearCache, LinearSolveAdjoint,
    OperatorAssumptions, defaultalg, solve
using SciMLBase: SciMLBase

@from_chainrules MinimalCtx Tuple{typeof(SciMLBase.solve), LinearProblem, Nothing} true ReverseMode
@from_chainrules MinimalCtx Tuple{
    typeof(SciMLBase.solve), LinearProblem, SciMLLinearSolveAlgorithm,
} true ReverseMode

# `LinearProblem` stores `A` and `b` by reference, so the result must share those
# tangents. `@from_chainrules` allocates a fresh tangent and is only valid when the
# result does not alias its inputs.
@is_primitive MinimalCtx ReverseMode Tuple{
    Type{<:LinearProblem}, AbstractMatrix, AbstractVector, SciMLBase.NullParameters,
}
@is_primitive MinimalCtx ReverseMode Tuple{
    typeof(Core.kwcall), NamedTuple, Type{<:LinearProblem}, AbstractMatrix, AbstractVector,
    SciMLBase.NullParameters,
}

function _linearproblem_codual(prob, A_fdata, b_fdata, u0_fdata)
    y = zero_fcodual(prob)
    data = merge(y.dx.data, (; A = A_fdata, b = b_fdata, u0 = u0_fdata))
    return CoDual(prob, typeof(y.dx)(data))
end

function Mooncake.rrule!!(
        ::CoDual{<:Type{<:LinearProblem}}, _A::CoDual, _b::CoDual, _p::CoDual
    )
    A, b, p = primal(_A), primal(_b), primal(_p)
    prob = LinearProblem(A, b, p)
    u0_fdata = zero_fcodual(prob).dx.data.u0
    y = _linearproblem_codual(prob, _A.dx, _b.dx, u0_fdata)
    linearproblem_adjoint(::NoRData) = (NoRData(), NoRData(), NoRData(), NoRData())
    return y, linearproblem_adjoint
end

function Mooncake.rrule!!(
        ::CoDual{typeof(Core.kwcall)}, _kwargs::CoDual{<:NamedTuple},
        _T::CoDual{<:Type{<:LinearProblem}}, _A::CoDual, _b::CoDual, _p::CoDual
    )
    kwargs = primal(_kwargs)
    A, b, p = primal(_A), primal(_b), primal(_p)
    prob = LinearProblem(A, b, p; kwargs...)
    kw_fdata = _kwargs.dx
    u0_fdata = if haskey(kwargs, :u0) && prob.u0 === kwargs.u0 &&
            kw_fdata isa NamedTuple && haskey(kw_fdata, :u0)
        kw_fdata.u0
    else
        zero_fcodual(prob).dx.data.u0
    end
    y = _linearproblem_codual(prob, _A.dx, _b.dx, u0_fdata)
    function linearproblem_kw_adjoint(::NoRData)
        return (
            NoRData(), rdata(Mooncake.zero_tangent(kwargs)), NoRData(), NoRData(),
            NoRData(), NoRData(),
        )
    end
    return y, linearproblem_kw_adjoint
end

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
    typeof(init), LinearProblem, SciMLLinearSolveAlgorithm,
}
@is_primitive MinimalCtx ReverseMode Tuple{typeof(init), LinearProblem, Nothing}
@is_primitive MinimalCtx ReverseMode Tuple{
    typeof(Core.kwcall), NamedTuple, typeof(init), LinearProblem, SciMLLinearSolveAlgorithm,
}
@is_primitive MinimalCtx ReverseMode Tuple{
    typeof(Core.kwcall), NamedTuple, typeof(init), LinearProblem, Nothing,
}

function _init_codual(cache, prob, prob_fdata)
    y = zero_fcodual(cache)
    A_tan = cache.A === prob.A ? prob_fdata.data.A : y.dx.fields.A
    b_tan = cache.b === prob.b ? prob_fdata.data.b : y.dx.fields.b
    fields = merge(y.dx.fields, (; A = A_tan, b = b_tan))
    return CoDual(cache, typeof(y.dx)(fields))
end

function _init_pullback!!(_prob, cache_cd, cache, prob)
    cache_fdata = cache_cd.dx
    if cache.A !== prob.A
        _prob.dx.data.A .+= cache_fdata.fields.A
    end
    if cache.b !== prob.b
        _prob.dx.data.b .+= cache_fdata.fields.b
    end
    return (NoRData(), NoRData(), NoRData())
end

function _init_rrule!!(_prob, _alg, args, kwargs)
    prob = primal(_prob)
    cache = init(prob, primal(_alg), map(primal, args)...; kwargs...)
    cache_cd = _init_codual(cache, prob, _prob.dx)
    function init_adjoint(::NoRData)
        pb = _init_pullback!!(_prob, cache_cd, cache, prob)
        return (pb[1], pb[2], pb[3], ntuple(_ -> NoRData(), length(args))...)
    end
    return cache_cd, init_adjoint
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

    (; A, sensealg) = cache
    was_fresh = cache.isfresh
    A_saved = if was_fresh
        convert(typeof(A), copy(A))
    else
        saved = lock(_SAVED_A_LOCK) do
            get(_SAVED_A, cache, nothing)
        end
        convert(typeof(A), copy(saved === nothing ? A : saved))
    end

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
    if was_fresh && !cache.isfresh
        lock(_SAVED_A_LOCK) do
            if isequal(cache.A, A_saved)
                delete!(_SAVED_A, cache)
            else
                _SAVED_A[cache] = convert(typeof(A_saved), copy(A_saved))
            end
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
        if sensealg.linsolve === missing && A_fwd !== nothing
            λ = LinearSolve._qr_fallback_adjoint_eval(cache, ∂u, A_fwd)
        elseif sensealg.linsolve === missing &&
                LinearSolve._default_adjoint_uses_forward_factors(cache.alg)
            λ = LinearSolve.defaultalg_adjoint_eval(cache, ∂u, fell_back)
        elseif sensealg.linsolve === missing
            # Same route as `solve!(cache; adjoint = true)`. `A_adj` is the matrix
            # saved from before the forward solve, because `cache.A` may now hold
            # factors and is left in place.
            λ = LinearSolve._adjoint_solve(cache, ∂u, A_adj)
        else
            adj_Pl, adj_Pr = LinearSolve._adjoint_precs(
                sensealg.linsolve, sensealg, cache.Pl, cache.Pr
            )
            invprob = LinearProblem(LinearSolve._adjoint_operand(sensealg.linsolve, A_adj), ∂u)
            λ = solve(
                invprob, sensealg.linsolve; cache.abstol, cache.reltol, cache.verbose,
                Pl = adj_Pl, Pr = adj_Pr
            ).u
        end

        tu = adjoint(u_fwd)
        ∂A = .-(λ .* tu)
        ∂b = λ

        fdata(_cache.dx).fields.A .+= ∂A
        fdata(_cache.dx).fields.b .+= ∂b

        # rdata for cache is a struct with NoRdata field values
        return (∂∅, rdata(_cache.dx), ∂∅, ntuple(_ -> ∂∅, length(args))...)
    end

    return sol, solve!_adjoint
end

end

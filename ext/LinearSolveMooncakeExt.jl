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
@from_chainrules MinimalCtx Tuple{
    Type{<:LinearProblem}, AbstractMatrix, AbstractVector, SciMLBase.NullParameters,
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

# rrules for LinearCache
@from_chainrules MinimalCtx Tuple{typeof(init), LinearProblem, SciMLLinearSolveAlgorithm} true ReverseMode
@from_chainrules MinimalCtx Tuple{typeof(init), LinearProblem, Nothing} true ReverseMode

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
    A_orig = copy(A)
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
            A_ = alg isa LinearSolve.AbstractFactorization ? deepcopy(A) :
                alias_A ? deepcopy(A) : A
        end
    else
        A_ = deepcopy(A)
    end

    sol = zero_fcodual(solve!(cache))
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
    setfield!(cache, :A, convert(typeof(cache.A), A_orig))
    cache.b = b_orig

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

        u_fwd isa AbstractMatrix && size(u_fwd, 2) > 1 &&
            LinearSolve._check_matrix_rhs_cotangent(cache)

        if sensealg.linsolve === missing && A_fwd !== nothing
            λ = LinearSolve._qr_fallback_adjoint_eval(cache, ∂u, A_fwd)
        elseif sensealg.linsolve === missing &&
                LinearSolve._default_adjoint_uses_forward_factors(cache.alg)
            λ = LinearSolve.defaultalg_adjoint_eval(cache, ∂u, fell_back)
        elseif sensealg.linsolve === missing
            # Same route as `solve!(cache; adjoint = true)`. `A_` is the copy preserved
            # above when the factorization may have overwritten `cache.A`.
            λ = LinearSolve._adjoint_solve(cache, ∂u, A_ === nothing ? cache.A : A_)
        else
            adj_Pl, adj_Pr = LinearSolve._adjoint_precs(
                sensealg.linsolve, sensealg, cache.Pl, cache.Pr
            )
            invprob = LinearProblem(LinearSolve._adjoint_operand(sensealg.linsolve, A_), ∂u)
            λ = solve(
                invprob, sensealg.linsolve; cache.abstol, cache.reltol, cache.verbose,
                Pl = adj_Pl, Pr = adj_Pr
            ).u
        end

        tu = adjoint(u_fwd)
        # A matrix right-hand side sums the outer products of the columns.
        ∂A = λ isa AbstractMatrix ? (-λ) * tu : .-(λ .* tu)
        # `∂A` is complex when the right-hand side is. A non-square `A` has no complete
        # gradient here, so it is left as it is, to fail on the addition below.
        if λ isa AbstractMatrix && eltype(A_orig) <: Real && size(A_orig, 1) == size(A_orig, 2)
            ∂A = real(∂A)
        end
        ∂b = λ

        fdata(_cache.dx).fields.A .+= ∂A
        fdata(_cache.dx).fields.b .+= ∂b

        # rdata for cache is a struct with NoRdata field values
        return (∂∅, rdata(_cache.dx), ∂∅, ntuple(_ -> ∂∅, length(args))...)
    end

    return sol, solve!_adjoint
end

end

module LinearSolveMooncakeExt

using Mooncake: Mooncake, @from_chainrules, MinimalCtx, ReverseMode, NoRData,
    @is_primitive, primal, zero_fcodual, CoDual, rdata, fdata
using LinearSolve: LinearSolve, SciMLLinearSolveAlgorithm, init, solve!, LinearProblem,
    LinearCache, LinearSolveAdjoint,
    OperatorAssumptions, defaultalg
using SciMLBase: SciMLBase
using LinearAlgebra: LinearAlgebra

@from_chainrules MinimalCtx Tuple{typeof(SciMLBase.solve), LinearProblem, Nothing} true ReverseMode
@from_chainrules MinimalCtx Tuple{
    typeof(SciMLBase.solve), LinearProblem, SciMLLinearSolveAlgorithm,
} true ReverseMode
@from_chainrules MinimalCtx Tuple{
    Type{<:LinearProblem}, AbstractMatrix, AbstractVector, SciMLBase.NullParameters,
} true ReverseMode

# The ChainRules pullback of the constructor hands a lazy wrapper's tangent back as a
# `Tangent`, which `@from_chainrules` cannot accumulate, so copy the fdata back directly.
const MachineReal = Union{Float32, Float64}
const RealLazyTranspose{T} = Union{
    LinearAlgebra.Transpose{T, Matrix{T}}, LinearAlgebra.Adjoint{T, Matrix{T}},
}

@is_primitive MinimalCtx ReverseMode Tuple{
    Type{<:LinearProblem}, RealLazyTranspose{<:MachineReal},
    AbstractVector, SciMLBase.NullParameters,
}

# The problem shares the matrix and right-hand side with the caller, so its tangent shares
# their tangent storage: a later mutation of `b` then reaches the solve's cotangent.
function Mooncake.rrule!!(
        T::CoDual{<:Type{<:LinearProblem}},
        A::CoDual{<:RealLazyTranspose{<:MachineReal}},
        b::CoDual{<:AbstractVector}, p::CoDual{SciMLBase.NullParameters}
    )
    prob = zero_fcodual(primal(T)(primal(A), primal(b), primal(p)))
    shared = merge(prob.dx.data, (A = A.dx, b = b.dx))
    return CoDual(prob.x, typeof(prob.dx)(shared)), _ -> ntuple(_ -> NoRData(), 4)
end

_increment_A!(dA::AbstractArray, ∂A) = dA .+= ∂A
_increment_A!(dA, ∂A) = _increment_parent!(dA.data, ∂A)

# The solve rule hands a lazy `transpose(P)` or `adjoint(P)` its cotangent wrapped the same
# way, around the cotangent of `P`. The tangent of such a wrapper has the layout of any
# structured matrix over `P`, so the cotangent is accepted only in that form.
function _increment_parent!(
        dA::@NamedTuple{parent::Matrix{T}},
        ∂A::Union{LinearAlgebra.Transpose{T, Matrix{T}}, LinearAlgebra.Adjoint{T, Matrix{T}}}
    ) where {T <: MachineReal}
    return dA.parent .+= parent(∂A)
end

function _increment_parent!(dA, ∂A)
    throw(
        ArgumentError(
            lazy"Cannot accumulate a cotangent of type $(typeof(∂A)) into the tangent of a structured matrix of type $(typeof(dA))."
        )
    )
end

function Mooncake.increment_and_get_rdata!(f, r::NoRData, t::LinearProblem)
    _increment_A!(f.data.A, t.A)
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
    fwd = LinearSolve._snapshot_forward_solver(cache, fell_back)
    # Keep the forward solution for the pullback, so it need not re-factorise and
    # re-solve the system to recover it (`cache.u` may be overwritten by later solves).
    u_fwd = copy(sol.x.u)
    setfield!(cache, :A, convert(typeof(cache.A), copy(A_orig)))
    cache.b = copy(b_orig)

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

        A_adj = A_ === nothing ? A_orig : A_
        λ = LinearSolve._adjoint_solve(
            cache, ∂u, A_adj; use_override = true, fell_back, A_fwd, fwd
        )

        tu = adjoint(u_fwd)
        ∂A = .-(λ .* tu)
        ∂A = LinearSolve._add_nonsquare_pullback!(
            ∂A, cache, A_orig, b_orig, u_fwd, λ, ∂u;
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

module LinearSolveMooncakeExt

using Mooncake: Mooncake, @from_chainrules, MinimalCtx, ReverseMode, NoRData,
    @is_primitive, primal, zero_fcodual, CoDual, rdata, fdata
using LinearSolve: LinearSolve, SciMLLinearSolveAlgorithm, init, solve!, LinearProblem,
    LinearCache, LinearSolveAdjoint,
    OperatorAssumptions, defaultalg
using SciMLBase: SciMLBase
using ChainRulesCore: ChainRulesCore
using LinearAlgebra: Diagonal, Hermitian, LowerTriangular, Symmetric, Tridiagonal,
    UpperTriangular
using SparseArrays: SparseMatrixCSC, nzrange, rowvals

const StructuredMatrix = Union{
    Diagonal, Symmetric, Hermitian, UpperTriangular, LowerTriangular, Tridiagonal,
    SparseMatrixCSC,
}

const StructuredProblem = LinearProblem{<:Any, <:Any, <:StructuredMatrix}
const SolveAlgorithm = Union{Nothing, SciMLLinearSolveAlgorithm}

@from_chainrules MinimalCtx Tuple{typeof(SciMLBase.solve), LinearProblem, Nothing} true ReverseMode
@from_chainrules MinimalCtx Tuple{
    typeof(SciMLBase.solve), LinearProblem, SciMLLinearSolveAlgorithm,
} true ReverseMode
@from_chainrules MinimalCtx Tuple{typeof(SciMLBase.__solve), StructuredProblem, SolveAlgorithm} true ReverseMode
@from_chainrules MinimalCtx Tuple{
    Type{<:LinearProblem}, Matrix, AbstractVector, SciMLBase.NullParameters,
} true ReverseMode

struct StructuredProblemCotangent{A, D} <: ChainRulesCore.AbstractThunk
    primal_matrix::A
    problem_tangent::D
end

ChainRulesCore.unthunk(t::StructuredProblemCotangent) = getfield(t, :problem_tangent)
Base.getproperty(t::StructuredProblemCotangent, name::Symbol) =
    getproperty(ChainRulesCore.unthunk(t), name)
Base.propertynames(t::StructuredProblemCotangent, private::Bool = false) =
    propertynames(ChainRulesCore.unthunk(t), private)

function ChainRulesCore.rrule(
        ::typeof(SciMLBase.__solve), prob::LinearProblem, alg::SolveAlgorithm; kwargs...
    )
    return ChainRulesCore.rrule(SciMLBase.solve, prob, alg; kwargs...)
end

function ChainRulesCore.rrule(
        ::typeof(SciMLBase.__solve), prob::StructuredProblem, alg::SolveAlgorithm; kwargs...
    )
    sol, pullback = ChainRulesCore.rrule(SciMLBase.solve, prob, alg; kwargs...)
    function structured_pullback(dsol)
        df, dprob, dalg = pullback(dsol)
        return df, StructuredProblemCotangent(prob.A, dprob), dalg
    end
    return sol, structured_pullback
end

function Mooncake.rrule!!(
        ::CoDual{typeof(SciMLBase.solve)}, prob::CoDual{<:StructuredProblem},
        alg::CoDual{Nothing}
    )
    return Mooncake.rrule!!(zero_fcodual(SciMLBase.__solve), prob, alg)
end

function Mooncake.rrule!!(
        ::CoDual{typeof(SciMLBase.solve)}, prob::CoDual{<:StructuredProblem},
        alg::CoDual{<:SciMLLinearSolveAlgorithm}
    )
    return Mooncake.rrule!!(zero_fcodual(SciMLBase.__solve), prob, alg)
end

function Mooncake.rrule!!(
        kwcall::CoDual{typeof(Core.kwcall)}, kwargs::CoDual{<:NamedTuple},
        ::CoDual{typeof(SciMLBase.solve)}, prob::CoDual{<:StructuredProblem},
        alg::CoDual{Nothing}
    )
    return Mooncake.rrule!!(
        kwcall, kwargs, zero_fcodual(SciMLBase.__solve), prob, alg
    )
end

function Mooncake.rrule!!(
        kwcall::CoDual{typeof(Core.kwcall)}, kwargs::CoDual{<:NamedTuple},
        ::CoDual{typeof(SciMLBase.solve)}, prob::CoDual{<:StructuredProblem},
        alg::CoDual{<:SciMLLinearSolveAlgorithm}
    )
    return Mooncake.rrule!!(
        kwcall, kwargs, zero_fcodual(SciMLBase.__solve), prob, alg
    )
end

function _add_cotangent!(fA, A::Union{Symmetric, Hermitian}, G)
    D = fA.data.data
    for j in axes(D, 2)
        for i in (A.uplo == 'U' ? (1:(j - 1)) : ((j + 1):size(D, 1)))
            D[i, j] += G[i, j] + (A isa Hermitian ? conj(G[j, i]) : G[j, i])
        end
        D[j, j] += A isa Hermitian ? real(G[j, j]) : G[j, j]
    end
    return nothing
end

function _add_cotangent!(fA, A::Union{UpperTriangular, LowerTriangular}, G)
    D = fA.data.data
    for j in axes(D, 2), i in (A isa UpperTriangular ? (1:j) : (j:size(D, 1)))
        D[i, j] += G[i, j]
    end
    return nothing
end

function _add_cotangent!(fA, A::Diagonal, G)
    for i in eachindex(fA.data.diag)
        fA.data.diag[i] += G[i, i]
    end
    return nothing
end

function _add_cotangent!(fA, A::Tridiagonal, G)
    (; dl, d, du) = fA.data
    for i in eachindex(d)
        d[i] += G[i, i]
    end
    for i in eachindex(dl)
        dl[i] += G[i + 1, i]
        du[i] += G[i, i + 1]
    end
    return nothing
end

function _add_cotangent!(fA, A::SparseMatrixCSC, G)
    nz = fA.data.nzval
    rows = rowvals(A)
    for j in axes(A, 2), k in nzrange(A, j)
        nz[k] += G[rows[k], j]
    end
    return nothing
end

function Mooncake.increment_and_get_rdata!(f, r, t::StructuredProblemCotangent)
    _add_cotangent!(f.data.A, getfield(t, :primal_matrix), t.A)
    f.data.b .+= t.b
    return r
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

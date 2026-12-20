module LinearSolveMooncakeExt

using Mooncake: Mooncake, @from_chainrules, MinimalCtx, ReverseMode, NoRData,
    @is_primitive, primal, zero_fcodual, zero_rdata, CoDual, rdata, fdata
using LinearSolve: LinearSolve, SciMLLinearSolveAlgorithm, init, solve!, LinearProblem,
    LinearCache, LinearSolveAdjoint,
    OperatorAssumptions, defaultalg, solve
using SciMLBase: SciMLBase
using SparseArrays: SparseMatrixCSC, rowvals, nzrange

@from_chainrules MinimalCtx Tuple{typeof(SciMLBase.solve), LinearProblem, Nothing} true ReverseMode
@from_chainrules MinimalCtx Tuple{
    typeof(SciMLBase.solve), LinearProblem, SciMLLinearSolveAlgorithm,
} true ReverseMode

# Trace the constructor for sparse inputs. The ChainRules conversion of
# a CSC tangent loses the link between the indices and the stored values.
@from_chainrules MinimalCtx Tuple{
    Type{<:LinearProblem}, StridedMatrix, AbstractVector, SciMLBase.NullParameters,
} true ReverseMode

# These caches hold solver-owned factorizations, including opaque C
# pointers. Differentiation passes through A, b and u, never the factors.
Mooncake.tangent_type(::Type{<:LinearSolve.KLU.KLUFactorization}) = Mooncake.NoTangent
Mooncake.tangent_type(::Type{<:LinearSolve.DefaultLinearSolverInit}) = Mooncake.NoTangent

# The CSC tangent stores derivatives only in nzval. Copy these directly so
# the ChainRules bridge need not convert the sparse indices or factorization.
const CSCProblem = LinearProblem{U, I, A, B} where {U, I, A <: SparseMatrixCSC, B <: AbstractVecOrMat}

function _csc_init(prob, alg; kwargs...)
    cache = zero_fcodual(init(primal(prob), primal(alg); kwargs...))
    # Mutations through either name must affect the same primal and tangent.
    shared_b = primal(cache).b === primal(prob).b
    if shared_b
        cache.dx.fields = merge(cache.dx.fields, (; b = prob.dx.data.b))
    end
    function init_pullback(_)
        fields = fdata(cache.dx).fields
        prob.dx.data.A.data.nzval .+= fields.A.fields.nzval
        shared_b || (prob.dx.data.b .+= fields.b)
        return NoRData(), zero_rdata(primal(prob)), zero_rdata(primal(alg))
    end
    return cache, init_pullback
end

function _csc_solve(prob, alg; kwargs...)
    cache, init_pb = _csc_init(prob, alg; kwargs...)
    sol, solve_pb = Mooncake.rrule!!(zero_fcodual(solve!), cache, zero_fcodual(primal(cache).alg))
    return sol, dy -> init_pb(solve_pb(dy)[2])
end

# Match each @from_chainrules signature separately to avoid ambiguities.
for (fn, rule) in ((init, _csc_init), (solve, _csc_solve)), Alg in (SciMLLinearSolveAlgorithm, Nothing)
    @eval function Mooncake.rrule!!(
            ::CoDual{typeof($fn)}, prob::CoDual{<:CSCProblem}, alg::CoDual{<:$Alg}
        )
        return $rule(prob, alg)
    end
    @eval function Mooncake.rrule!!(
            ::CoDual{typeof(Core.kwcall)}, kw::CoDual{<:NamedTuple},
            ::CoDual{typeof($fn)}, prob::CoDual{<:CSCProblem}, alg::CoDual{<:$Alg}
        )
        y, pb = $rule(prob, alg; primal(kw)...)
        return y, dy -> (NoRData(), zero_rdata(primal(kw)), pb(dy)...)
    end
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
    # Keep the forward solution for the pullback, so it need not re-factorise and
    # re-solve the system to recover it (`cache.u` may be overwritten by later solves).
    u_fwd = copy(sol.x.u)
    setfield!(cache, :A, convert(typeof(cache.A), A_orig))
    if b isa Array && !Base.mightalias(b, cache.u)
        copyto!(b, b_orig)
        cache.b = b
    else
        cache.b = b_orig
    end

    function solve!_adjoint(_)
        ∂∅ = NoRData()
        ∂alg = zero_rdata(alg)
        ∂u = sol.dx.data.u
        # Only a direct read of `cache.u` puts a cotangent on it; `sol.u` has its own.
        if !iszero(fdata(_cache.dx).fields.u)
            error("Adjoint case currently not handled. Instead of using `solve!(cache); s1 = copy(cache.u) ...`, use `sol = solve!(cache); s1 = copy(sol.u)`.")
        end
        if iszero(∂u)
            return (∂∅, rdata(_cache.dx), ∂alg, ntuple(_ -> ∂∅, length(args))...)
        end

        if sensealg.linsolve === missing && A_fwd !== nothing
            λ = LinearSolve._qr_fallback_adjoint_eval(cache, ∂u, A_fwd)
        elseif sensealg.linsolve === missing && A_orig isa SparseMatrixCSC &&
                size(A_orig, 1) == size(A_orig, 2) && !fell_back &&
                (
                LinearSolve._default_adjoint_uses_forward_factors(alg) ||
                    LinearSolve._can_reuse_cache_factorization(alg, cache.cacheval)
            )
            # A later matrix update can overwrite the factors before this pullback.
            invprob = LinearProblem(copy(adjoint(A_orig)), ∂u)
            λ = solve(invprob, alg; cache.abstol, cache.reltol, cache.verbose).u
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

        fields = fdata(_cache.dx).fields
        if A_orig isa SparseMatrixCSC
            values = fields.A.fields.nzval
            # Contract over every RHS column. A vector has one implicit column.
            for q in axes(u_fwd, 2), j in axes(A_orig, 2), k in nzrange(A_orig, j)
                values[k] -= λ[rowvals(A_orig)[k], q] * conj(u_fwd[j, q])
            end
        else
            fields.A .-= λ .* adjoint(u_fwd)
        end
        fields.b .+= λ

        # rdata for cache is a struct with NoRdata field values
        return (∂∅, rdata(_cache.dx), ∂alg, ntuple(_ -> ∂∅, length(args))...)
    end

    return sol, solve!_adjoint
end

end

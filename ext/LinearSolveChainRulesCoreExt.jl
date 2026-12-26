module LinearSolveChainRulesCoreExt

using LinearSolve: LinearSolve, SciMLLinearSolveAlgorithm, AbstractFactorization,
    AbstractKrylovSubspaceMethod, DefaultLinearSolver, OperatorAssumptions,
    defaultalg, default_alias_A, LinearSolveAdjoint
using SciMLBase: SciMLBase, LinearProblem, init, solve, solve!
using SciMLOperators: issquare
using ChainRulesCore: ChainRulesCore, NoTangent, ProjectTo
using LinearAlgebra: Diagonal, Hermitian, LowerTriangular, Symmetric, Tridiagonal,
    UpperTriangular
using SparseArrays: SparseMatrixCSC

const CRC = ChainRulesCore

# Reverse-mode packages that store the tangent of `A` field by field (Mooncake) need the
# cotangent in the structure of `A` to know which entries are stored, so these are projected.
const StructuredMatrix = Union{
    Diagonal, Symmetric, Hermitian, UpperTriangular, LowerTriangular, Tridiagonal,
    SparseMatrixCSC,
}
_project_cotangent(A, ∂A) = ∂A
_project_cotangent(A::StructuredMatrix, ∂A) = ProjectTo(A)(∂A)

function CRC.rrule(
        T::typeof(SciMLBase.solve), prob::LinearProblem, alg::Nothing, args...; kwargs...
    )
    assump = OperatorAssumptions(issquare(prob.A))
    alg = defaultalg(prob.A, prob.b, assump)
    return CRC.rrule(T, prob, alg, args...; kwargs...)
end

function CRC.rrule(
        ::typeof(SciMLBase.solve), prob::LinearProblem,
        alg::SciMLLinearSolveAlgorithm, args...; alias_A = default_alias_A(
            alg, prob.A, prob.b
        ), kwargs...
    )
    # sol = solve(prob, alg, args...; kwargs...)
    cache = init(prob, alg, args...; kwargs...)
    (; A, sensealg) = cache

    @assert sensealg isa LinearSolveAdjoint "Currently only `LinearSolveAdjoint` is supported for adjoint sensitivity analysis."

    A_ = nothing
    if sensealg.linsolve === missing
        can_reuse_factorization = LinearSolve._can_reuse_cache_factorization(
            alg, cache.cacheval
        )
        if !(
                can_reuse_factorization || alg isa AbstractKrylovSubspaceMethod ||
                    alg isa DefaultLinearSolver
            )
            A_ = if alg isa AbstractFactorization
                deepcopy(A)
            else
                alias_A ? deepcopy(A) : A
            end
        end
    else
        A_ = deepcopy(A)
    end

    sol = solve!(cache)

    function ∇linear_solve(∂sol)
        ∂∅ = NoTangent()

        ∂u = hasproperty(∂sol, :u) ? ∂sol.u : ∂sol
        if sensealg.linsolve === missing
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

        tu = adjoint(sol.u)
        ∂A = _project_cotangent(prob.A, .-(λ .* tu))
        ∂b = λ
        ∂prob = LinearProblem(∂A, ∂b, ∂∅)

        return (∂∅, ∂prob, ∂∅, ntuple(_ -> ∂∅, length(args))...)
    end

    return sol, ∇linear_solve
end

function CRC.rrule(::Type{<:LinearProblem}, A, b, p; kwargs...)
    prob = LinearProblem(A, b, p)
    ∇prob(∂prob) = (NoTangent(), ∂prob.A, ∂prob.b, ∂prob.p)
    return prob, ∇prob
end

function CRC.rrule(::typeof(LinearSolve.init), prob::LinearSolve.LinearProblem, alg::Union{LinearSolve.SciMLLinearSolveAlgorithm, Nothing}, args...; kwargs...)
    init_res = LinearSolve.init(prob, alg, args...; kwargs...)
    function init_adjoint(∂init)
        ∂prob = LinearProblem(∂init.A, ∂init.b, NoTangent())
        return NoTangent(), ∂prob, NoTangent(), ntuple(_ -> NoTangent(), length(args))...
    end

    return init_res, init_adjoint
end

end

module LinearSolveChainRulesCoreExt

using LinearSolve: LinearSolve, SciMLLinearSolveAlgorithm, AbstractFactorization,
    AbstractKrylovSubspaceMethod, DefaultLinearSolver, OperatorAssumptions,
    defaultalg, default_alias_A, LinearSolveAdjoint
using SciMLBase: SciMLBase, LinearProblem, init, solve!
using SciMLOperators: issquare
using ChainRulesCore: ChainRulesCore, NoTangent

const CRC = ChainRulesCore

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

    needs_original = A isa AbstractMatrix && (
        !issquare(A) || alg isa Union{
            DefaultLinearSolver, LinearSolve.QRFactorization, LinearSolve.SVDFactorization,
            LinearSolve.SparseColumnPivotedQRFactorization,
        }
    )
    A_orig = needs_original ? LinearSolve._original_A(cache, prob.A, A_) : A
    b_orig = needs_original ? copy(cache.b) : nothing

    sol = solve!(cache)

    function ∇linear_solve(∂sol)
        ∂∅ = NoTangent()

        ∂u = hasproperty(∂sol, :u) ? ∂sol.u : ∂sol
        A_adj = A_ === nothing ? cache.A : A_
        λ = LinearSolve._adjoint_solve(cache, ∂u, A_adj; use_override = true)

        tu = adjoint(sol.u)
        ∂A = .-(λ .* tu)
        if needs_original
            ∂A = LinearSolve._add_nonsquare_pullback!(
                ∂A, cache, A_orig, b_orig, sol.u, λ, ∂u; A_adj, use_override = true
            )
        end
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

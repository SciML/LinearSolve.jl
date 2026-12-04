module LinearSolveFastLapackInterfaceExt

using LinearSolve: LinearSolve, FastLUFactorization, FastQRFactorization,
    LinearVerbosity, OperatorAssumptions
using SciMLBase: SciMLBase
using LinearAlgebra: LinearAlgebra, ColumnNorm, LAPACK, NoPivot, ldiv!
using ArrayInterface: ArrayInterface
using Setfield: @set!
using FastLapackInterface: FastLapackInterface, LUWs, QRWYWs

struct WorkspaceAndFactors{W, F}
    workspace::W
    factors::F
end

LinearSolve._custom_cache_factorization(
    ::Union{FastLUFactorization, FastQRFactorization}, cacheval::WorkspaceAndFactors
) = cacheval.factors

function LinearSolve.init_cacheval(
        ::FastLUFactorization, A, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    ws = LUWs(A)
    return WorkspaceAndFactors(
        ws, ArrayInterface.lu_instance(convert(AbstractMatrix, A))
    )
end

@inline function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::FastLUFactorization; kwargs...
    )
    LinearSolve._check_solve_problem_sizes(cache, false)
    return LinearSolve._solve_checked!(cache, alg; kwargs...)
end
LinearSolve._checks_solve_problem_sizes(::FastLUFactorization) = true

function LinearSolve._solve_checked!(
        cache::LinearSolve.LinearCache, alg::FastLUFactorization; kwargs...
    )
    A = cache.A
    A = convert(AbstractMatrix, A)
    ws_and_fact = LinearSolve.@get_cacheval(cache, :FastLUFactorization)
    if cache.isfresh
        # we will fail here if A is a different *size* than in a previous version of the same cache.
        # it may instead be desirable to resize the workspace.
        @set! ws_and_fact.factors = LinearAlgebra.LU(
            LAPACK.getrf!(
                ws_and_fact.workspace,
                A
            )...
        )
        cache.cacheval = ws_and_fact
        cache.isfresh = false
    end
    y = ldiv!(cache.u, cache.cacheval.factors, cache.b)
    return SciMLBase.build_linear_solution(alg, y, nothing, nothing)
end

function LinearSolve.init_cacheval(
        alg::FastQRFactorization{NoPivot}, A::AbstractMatrix, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    ws = QRWYWs(A; blocksize = alg.blocksize)
    return WorkspaceAndFactors(
        ws,
        ArrayInterface.qr_instance(convert(AbstractMatrix, A))
    )
end
function LinearSolve.init_cacheval(
        ::FastQRFactorization{ColumnNorm}, A::AbstractMatrix, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    ws = QRpWs(A)
    return WorkspaceAndFactors(
        ws,
        ArrayInterface.qr_instance(convert(AbstractMatrix, A))
    )
end

function LinearSolve.init_cacheval(
        alg::FastQRFactorization, A, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    return init_cacheval(
        alg, convert(AbstractMatrix, A), b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
end

@inline function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::FastQRFactorization; kwargs...
    )
    LinearSolve._check_solve_problem_sizes(cache, false)
    return LinearSolve._solve_checked!(cache, alg; kwargs...)
end
LinearSolve._checks_solve_problem_sizes(::FastQRFactorization) = true

function LinearSolve._solve_checked!(
        cache::LinearSolve.LinearCache, alg::FastQRFactorization{P};
        kwargs...
    ) where {P}
    A = cache.A
    A = convert(AbstractMatrix, A)
    ws_and_fact = LinearSolve.@get_cacheval(cache, :FastQRFactorization)
    if cache.isfresh
        # we will fail here if A is a different *size* than in a previous version of the same cache.
        # it may instead be desirable to resize the workspace.
        if P === NoPivot
            @set! ws_and_fact.factors = LinearAlgebra.QRCompactWY(
                LAPACK.geqrt!(
                    ws_and_fact.workspace,
                    A
                )...
            )
        else
            @set! ws_and_fact.factors = LinearAlgebra.QRPivoted(
                LAPACK.geqp3!(
                    ws_and_fact.workspace,
                    A
                )...
            )
        end
        cache.cacheval = ws_and_fact
        cache.isfresh = false
    end
    y = ldiv!(cache.u, cache.cacheval.factors, cache.b)
    return SciMLBase.build_linear_solution(alg, y, nothing, nothing)
end

end

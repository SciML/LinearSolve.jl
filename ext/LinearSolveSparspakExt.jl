module LinearSolveSparspakExt

using LinearSolve: LinearSolve, LinearVerbosity, OperatorAssumptions,
    SparspakFactorization
using SciMLBase: SciMLBase, LinearProblem, solve
using LinearAlgebra: LinearAlgebra, I, ldiv!
using Sparspak: Sparspak
using Sparspak.SparseCSCInterface: sparspaklu, sparspaklu!
using SparseArrays: SparseArrays, AbstractSparseMatrixCSC, SparseMatrixCSC, nonzeros,
    rowvals, getcolptr, sprand

const PREALLOCATED_SPARSEPAK = sparspaklu(
    SparseMatrixCSC(0, 0, [1], Int[], Float64[]),
    factorize = false
)

function LinearSolve.init_cacheval(
        ::SparspakFactorization, A::SparseMatrixCSC{Float64, Int}, b, u, Pl,
        Pr, maxiters::Int, abstol,
        reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return PREALLOCATED_SPARSEPAK
end

function LinearSolve.init_cacheval(
        ::SparspakFactorization, A::AbstractSparseMatrixCSC{Tv, Ti}, b, u, Pl, Pr, maxiters::Int, abstol,
        reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {Tv, Ti}
    return if size(A, 1) == size(A, 2)
        A = convert(AbstractMatrix, A)
        if A isa SparseArrays.AbstractSparseArray
            return sparspaklu(
                SparseMatrixCSC{Tv, Ti}(
                    size(A)..., getcolptr(A), rowvals(A),
                    nonzeros(A)
                ),
                factorize = false
            )
        else
            return sparspaklu(
                SparseMatrixCSC{Tv, Ti}(zero(Ti), zero(Ti), [one(Ti)], Ti[], eltype(A)[]),
                factorize = false
            )
        end
    else
        PREALLOCATED_SPARSEPAK
    end
end

function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::SparspakFactorization; kwargs...
    )
    LinearSolve._check_cache_solve_sizes!(cache, false)
    A = cache.A
    if cache.isfresh
        cached = LinearSolve.@get_cacheval(cache, :SparspakFactorization)
        # When the DefaultLinearSolver applies per-solve dropzeros, the reduced
        # matrix handed to us may have a different sparsity structure (nnz) than
        # what the cached symbolic factorization was built for. In that case
        # sparspaklu! (which reuses the symbolic ordering) would produce an invalid
        # factorization, causing wrong linear-solve results and stalled nonlinear
        # iterations. Detect this via the `structure_changed` flag on the
        # SparseReduction state and fall back to a full sparspaklu in that case.
        skip_symbolic_reuse = if cache.cacheval isa LinearSolve.DefaultLinearSolverInit
            red = cache.cacheval.sparse_reduction
            red !== nothing && !red.cache_union && red.active && red.structure_changed
        else
            false
        end
        if !skip_symbolic_reuse && !(cache.cacheval === PREALLOCATED_SPARSEPAK) &&
                !(cached === PREALLOCATED_SPARSEPAK) && alg.reuse_symbolic
            fact = sparspaklu!(
                cached,
                SparseMatrixCSC(
                    size(A)..., getcolptr(A), rowvals(A),
                    nonzeros(A)
                )
            )
        else
            fact = sparspaklu(
                SparseMatrixCSC(
                    size(A)..., getcolptr(A), rowvals(A),
                    nonzeros(A)
                )
            )
        end
        cache.cacheval = fact
        cache.isfresh = false
    end
    y = ldiv!(cache.u, LinearSolve.@get_cacheval(cache, :SparspakFactorization), cache.b)
    return SciMLBase.build_linear_solution(alg, y, nothing, nothing)
end

LinearSolve.PrecompileTools.@compile_workload begin
    A = sprand(4, 4, 0.3) + I
    b = rand(4)
    prob = LinearProblem(A * A', b)
    sol = solve(prob) # in case sparspak is used as default
    sol = solve(prob, SparspakFactorization())
end

end

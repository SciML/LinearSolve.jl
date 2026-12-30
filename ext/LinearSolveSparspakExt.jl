module LinearSolveSparspakExt

using LinearSolve: LinearSolve, LinearVerbosity, OperatorAssumptions,
    SparspakFactorization
using SciMLBase: SciMLBase, LinearProblem, ReturnCode, solve
using LinearAlgebra: LinearAlgebra, I, issuccess, ldiv!
using Sparspak: sparspaklu, sparspaklu!
using SparseArrays: SparseArrays, AbstractSparseMatrixCSC, SparseMatrixCSC, nonzeros,
    rowvals, getcolptr, sprand

# Sparspak 0.3.15 does not expose a factorization status.
const HAS_CHECK = hasmethod(sparspaklu, Tuple{SparseMatrixCSC{Float64, Int}}, (:check,))
const FACTOR_KWARGS = HAS_CHECK ? (; check = false) : (;)

const PREALLOCATED_SPARSEPAK = sparspaklu(
    SparseMatrixCSC(0, 0, [1], Int[], Float64[]),
    factorize = false
)

function output_predicate(::Type)
    interval_ext = Base.get_extension(LinearSolve, :LinearSolveSparspakIntervalArithmeticExt)
    return interval_ext === nothing ? isfinite : interval_ext.is_valid
end

# Floating-point output uses the same predicate regardless of the interval extension.
output_predicate(::Type{<:Union{AbstractFloat, Complex{<:AbstractFloat}}}) = isfinite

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
    A = cache.A
    if cache.isfresh
        cached = LinearSolve.@get_cacheval(cache, :SparspakFactorization)
        # When the DefaultLinearSolver's sparse reduction changes the operand
        # pattern (activation, union growth, per-solve dropzeros, or deactivation),
        # `sparspaklu!` would reuse a stale symbolic ordering. Fall back to a full
        # `sparspaklu` whenever `structure_changed` is set.
        skip_symbolic_reuse = if cache.cacheval isa LinearSolve.DefaultLinearSolverInit
            red = cache.cacheval.sparse_reduction
            red !== nothing && red.structure_changed
        else
            false
        end
        reuse_symbolic = !skip_symbolic_reuse && !(cache.cacheval === PREALLOCATED_SPARSEPAK) &&
            !(cached === PREALLOCATED_SPARSEPAK) && alg.reuse_symbolic
        matrix = SparseMatrixCSC(size(A)..., getcolptr(A), rowvals(A), nonzeros(A))
        fact = if reuse_symbolic
            sparspaklu!(cached, matrix; FACTOR_KWARGS...)
        else
            sparspaklu(matrix; FACTOR_KWARGS...)
        end
        cache.cacheval = fact
        cache.isfresh = false
    end
    fact = LinearSolve.@get_cacheval(cache, :SparspakFactorization)
    if HAS_CHECK && !issuccess(fact)
        return SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing; retcode = ReturnCode.Failure
        )
    end
    b = cache.b
    b_original = alg.residualsafety && Base.mightalias(b, cache.u) ? copy(b) : b
    y = ldiv!(cache.u, fact, b)
    # Sparspak can produce nonfinite output without reporting a factorization error.
    retcode = all(output_predicate(eltype(y)), y) ? ReturnCode.Success : ReturnCode.Failure
    if alg.residualsafety && retcode === ReturnCode.Success
        failed = LinearSolve._check_residual_safety(cache, alg, A, y; b = b_original)
        failed === nothing || return failed
    end
    return SciMLBase.build_linear_solution(alg, y, nothing, nothing; retcode)
end

LinearSolve.PrecompileTools.@compile_workload begin
    A = sprand(4, 4, 0.3) + I
    b = rand(4)
    prob = LinearProblem(A * A', b)
    sol = solve(prob) # in case sparspak is used as default
    sol = solve(prob, SparspakFactorization())
end

end

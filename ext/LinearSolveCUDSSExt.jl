module LinearSolveCUDSSExt

using LinearSolve: LinearSolve
using CUDSS: CUDSS, CudssSolver, cudss, cudss_set
using LinearAlgebra: checksquare, lu, lu!
using ArrayInterface: ArrayInterface
using SciMLBase: SciMLBase

const CuSparseMatrixCSR = CUDSS.cuSPARSE.CuSparseMatrixCSR
LinearSolve.cudss_loaded(A::CuSparseMatrixCSR) = true

# Uniform batches share indices but concatenate the values of several systems.
is_batch(A) = length(A.nzVal) != length(A.colVal)

# Reduce on the device. Only the count returns to the host.
function needs_matching(A)
    rows, cols, vals = A.rowPtr, A.colVal, A.nzVal
    n = checksquare(A)
    function missing_diagonal(start, i)
        i > n && return 0
        @inbounds for k in start:(rows[i + 1] - 1)
            cols[k] == i && !iszero(vals[k]) && return 0
        end
        return 1
    end
    return mapreduce(missing_diagonal, +, rows, eachindex(rows); init = 0) > 0.1 * n
end

function matched_analysis(A)
    G = CudssSolver(A, "G", 'F')
    pkgversion(CUDSS) < v"0.8" && cudss_set(G, "use_matching", 1)
    cudss_set(G, "matching_alg", "algo5")
    n = checksquare(A)
    cudss("analysis", G, similar(A.nzVal, n), similar(A.nzVal, n))
    return G
end

function LinearSolve.cudss_lu_instance(A::CuSparseMatrixCSR)
    !is_batch(A) && needs_matching(A) && return matched_analysis(A)
    return ArrayInterface.lu_instance(A)
end

function LinearSolve._lu_from_scratch(A::CuSparseMatrixCSR)
    !is_batch(A) && needs_matching(A) && return lu!(matched_analysis(A), A)
    return lu(A; check = false)
end

# Matching depends on the values. With unchanged indices cuDSS may report
# success and return a finite, inaccurate result after refactorization.
function LinearSolve._solve_lu!(
        cache, alg, A::CuSparseMatrixCSR, F::CudssSolver, A_original, check_safety
    )
    if is_batch(A)
        return LinearSolve._solve_lu_once!(cache, alg, F, A_original, cache.b, check_safety)
    end
    b = (cache.u === cache.b || Base.mightalias(cache.u, cache.b)) ? copy(cache.b) : cache.b
    sol = LinearSolve._solve_lu_once!(cache, alg, F, A, b, true)
    SciMLBase.successful_retcode(sol) && return sol

    G = lu!(matched_analysis(A), A)
    cache.cacheval = G
    return LinearSolve._solve_lu_once!(cache, alg, G, A, b, true)
end

end

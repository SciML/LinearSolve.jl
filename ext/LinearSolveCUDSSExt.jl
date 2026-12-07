module LinearSolveCUDSSExt

using LinearSolve: LinearSolve
using CUDSS: CUDSS, CudssSolver, cudss, cudss_get, cudss_set
using LinearAlgebra: LinearAlgebra, lu, lu!

const CuSparseMatrixCSR = CUDSS.cuSPARSE.CuSparseMatrixCSR

LinearSolve.cudss_loaded(A::CuSparseMatrixCSR) = true

# CUDSS.jl 0.7 (cuDSS 0.7) turns matching on with the `use_matching` flag. CUDSS.jl 0.8
# (cuDSS 0.8) removed the flag: any `matching_alg` other than "default" turns it on.
const MATCHING_FLAG = pkgversion(CUDSS) < v"0.8"
# Maximum diagonal product matching (MC64-style); the setting that solved the reported
# zero-diagonal matrix to round-off. Never "algo1" for `reordering_alg`: that setting
# corrupted the CUDA context on a 1e5-unknown system in the same report.
const MATCHING_ALG = "algo5"

function enable_matching!(solver::CudssSolver)
    MATCHING_FLAG && cudss_set(solver, "use_matching", 1)
    cudss_set(solver, "matching_alg", MATCHING_ALG)
    return solver
end

function matching_enabled(solver::CudssSolver)
    MATCHING_FLAG && return cudss_get(solver, "use_matching") == 1
    return cudss_get(solver, "matching_alg") != 0
end

# Copies the pattern and values to the host in three transfers: scalar reads of a
# device array are disallowed, and this runs once per analysis, not per solve.
function zero_diagonal_count(A::CuSparseMatrixCSR)
    return LinearSolve._csr_zero_diagonal_count(Array(A.rowPtr), Array(A.colVal), Array(A.nzVal))
end

# Matching is chosen during the analysis phase, so it has to be set before it.
function lu_analysis(A::CuSparseMatrixCSR, matching::Bool)
    n = LinearAlgebra.checksquare(A)
    solver = CudssSolver(A, "G", 'F')
    matching && enable_matching!(solver)
    cudss("analysis", solver, similar(A.nzVal, n), similar(A.nzVal, n))
    return solver
end

# `lu_analysis` describes a single system. A uniform batch keeps the setup LinearSolve
# used before (no matching, no retry), and is only checked for a finite result.
is_batch(A::CuSparseMatrixCSR) = LinearSolve._csr_nbatch(A.colVal, A.nzVal) > 1

function LinearSolve.cudss_lu_instance(A::CuSparseMatrixCSR)
    is_batch(A) && return invoke(LinearSolve.cudss_lu_instance, Tuple{Any}, A)
    matching = LinearSolve._cudss_auto_matching(zero_diagonal_count(A), size(A, 1))
    return lu_analysis(A, matching)
end

function LinearSolve._lu_from_scratch(A::CuSparseMatrixCSR)
    is_batch(A) && return lu(A; check = false)
    return lu!(LinearSolve.cudss_lu_instance(A), A)
end

LinearSolve._checks_lu_finiteness(::CudssSolver) = true

# Also when matching is already on: a reused analysis keeps matching scalings computed
# from earlier values, and those can fail on new ones.
function LinearSolve._retry_lu!(cache, F::CudssSolver, A::CuSparseMatrixCSR)
    is_batch(A) && return false
    G = lu!(lu_analysis(A, true), A)
    cache.cacheval = G
    LinearSolve._ldiv!(cache.u, G, cache.b)
    return true
end

end

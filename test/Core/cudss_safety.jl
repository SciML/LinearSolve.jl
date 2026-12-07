# CPU tests for the pieces of the cuDSS safety net that do not need a GPU: the
# zero-diagonal detection that turns matching on, and the policy that refuses to
# return a non-finite LU solution as a success. The GPU path itself is in
# test/GPU/cuda.jl.
using LinearSolve, LinearAlgebra, SparseArrays, Random, Test

# DAE-shaped saddle-point matrix [M + hK B'; B 0] with its rows permuted, so almost
# every diagonal entry is zero while the matrix stays well conditioned.
function saddle(m; h = 1.0e-2, seed = 1)
    rng = MersenneTwister(seed)
    L1 = spdiagm(-1 => fill(-1.0, m - 1), 0 => fill(2.0, m), 1 => fill(-1.0, m - 1))
    Id = sparse(1.0I, m, m)
    K = kron(Id, L1) + kron(L1, Id)
    n = m * m
    A11 = sparse(1.0I, n, n) + h * K
    nc = n ÷ 4
    B = sparse(1:nc, 4 .* (1:nc), ones(nc), nc, n) -
        sparse(1:nc, 4 .* (1:nc) .- 1, ones(nc), nc, n)
    A = [A11 B'; B spzeros(nc, nc)]
    p = randperm(rng, size(A, 1))
    return A[p, :], rand(rng, size(A, 1))
end

# The CSR arrays of `A` are the CSC arrays of its transpose.
function csr_arrays(A::SparseMatrixCSC)
    At = sparse(transpose(A))
    return At.colptr, At.rowval, At.nzval
end

@testset "zero-diagonal count on CSR arrays" begin
    A, _ = saddle(10)
    @test LinearSolve._csr_zero_diagonal_count(csr_arrays(A)...) == count(iszero, diag(A))

    @test LinearSolve._csr_zero_diagonal_count(csr_arrays(sparse(1.0I, 5, 5))...) == 0

    # An explicitly stored zero on the diagonal counts as zero, like a missing entry.
    D = sparse([1, 2, 3, 1], [1, 2, 3, 3], [1.0, 0.0, 2.0, 5.0], 3, 3)
    @test nnz(D) == 4
    @test LinearSolve._csr_zero_diagonal_count(csr_arrays(D)...) == 1

    # Int32 indices, as a CuSparseMatrixCSR{T, Cint} has.
    rowptr, colval, nzval = csr_arrays(A)
    @test LinearSolve._csr_zero_diagonal_count(Int32.(rowptr), Int32.(colval), nzval) ==
        count(iszero, diag(A))
end

@testset "matching is turned on for a mostly zero diagonal" begin
    A, _ = saddle(10)
    n = size(A, 1)
    @test LinearSolve._cudss_auto_matching(count(iszero, diag(A)), n)
    @test !LinearSolve._cudss_auto_matching(0, n)
    # A handful of isolated zeros keeps cuDSS's default analysis.
    @test !LinearSolve._cudss_auto_matching(1, 1000)
    f = LinearSolve.CUDSS_MATCHING_ZERO_DIAGONAL_FRACTION
    @test !LinearSolve._cudss_auto_matching(floor(Int, f * 1000), 1000)
    @test LinearSolve._cudss_auto_matching(floor(Int, f * 1000) + 1, 1000)
    @test !LinearSolve._cudss_auto_matching(0, 0)
end

# A matrix whose "factorization" returns NaN until it is redone from scratch with
# matching, which is how cuDSS behaves on `saddle`. The mock's retry follows the cuDSS
# extension's rule: a single system is always refactored once from a fresh matched
# analysis of the current values. `can_retry = false` models a uniform batch, which is
# not retried; `starts_matched = true` a backend that is fine; `scratch_matches = true`
# a from-scratch factorization that matches up front, as the cuDSS one does for a mostly
# zero diagonal; `stale = true` a factorization that is matched and still solves to NaN,
# as one reusing matching scalings computed from earlier values can.
struct NaNUntilMatched <: AbstractMatrix{Float64}
    A::Matrix{Float64}
    can_retry::Bool
    starts_matched::Bool
    scratch_matches::Bool
    stale::Bool
end
function NaNUntilMatched(A, can_retry, starts_matched, scratch_matches = false)
    return NaNUntilMatched(A, can_retry, starts_matched, scratch_matches, false)
end
Base.size(M::NaNUntilMatched) = size(M.A)
Base.getindex(M::NaNUntilMatched, i::Int, j::Int) = M.A[i, j]
function Base.copy(M::NaNUntilMatched)
    return NaNUntilMatched(copy(M.A), M.can_retry, M.starts_matched, M.scratch_matches, M.stale)
end

mutable struct MatchingMockLU
    F::LU{Float64, Matrix{Float64}, Vector{Int}}
    matched::Bool
    finite::Bool
    retries::Int
end
mock_lu(M::NaNUntilMatched) = MatchingMockLU(lu(M.A), M.starts_matched, M.starts_matched && !M.stale, 0)
LinearSolve.ArrayInterface.lu_instance(M::NaNUntilMatched) = mock_lu(M)
LinearAlgebra.lu(M::NaNUntilMatched; check = false) = mock_lu(M)
LinearAlgebra.lu(M::NaNUntilMatched, ::LinearAlgebra.PivotingStrategy; check = false) = mock_lu(M)
LinearAlgebra.lu!(M::NaNUntilMatched, ::LinearAlgebra.PivotingStrategy; check = false) = mock_lu(M)
function LinearSolve._lu_from_scratch(M::NaNUntilMatched)
    matched = M.starts_matched || M.scratch_matches
    return MatchingMockLU(lu(M.A), matched, matched && !M.stale, 0)
end
function LinearAlgebra.ldiv!(x::AbstractVector, F::MatchingMockLU, b::AbstractVector)
    return F.finite ? ldiv!(x, F.F, b) : fill!(x, NaN)
end

LinearSolve._checks_lu_finiteness(::MatchingMockLU) = true
function LinearSolve._retry_lu!(cache, F::MatchingMockLU, A::NaNUntilMatched)
    A.can_retry || return false
    F.matched = F.finite = true
    F.retries += 1
    ldiv!(cache.u, F, cache.b)
    return true
end

@testset "non-finite LU solutions are retried once, then reported as failures" begin
    A0 = [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]
    b = [1.0, 2.0, 3.0]

    @testset "finite on the first try: no retry" begin
        cache = init(LinearProblem(NaNUntilMatched(A0, true, true), b), LUFactorization())
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ A0 \ b
        @test cache.cacheval.retries == 0
    end

    @testset "NaN, then the retry fixes it" begin
        cache = init(LinearProblem(NaNUntilMatched(A0, true, false), b), LUFactorization())
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test all(isfinite, sol.u)
        @test sol.u ≈ A0 \ b
        @test cache.cacheval.retries == 1
        # The matched factorization is kept: the next right-hand side needs no retry.
        cache.b = [3.0, 2.0, 1.0]
        sol = solve!(cache)
        @test sol.u ≈ A0 \ [3.0, 2.0, 1.0]
        @test cache.cacheval.retries == 1
    end

    # Matching scalings depend on the values they were computed from; reused after the
    # values change they can solve to NaN. Matching being on is no reason not to redo it.
    @testset "a matched factorization that solves to NaN is redone once" begin
        cache = init(LinearProblem(NaNUntilMatched(A0, true, true, false, true), b), LUFactorization())
        @test cache.cacheval.matched
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ A0 \ b
        @test cache.cacheval.retries == 1
    end

    @testset "NaN and no retry possible: Failure, never Success" begin
        cache = init(LinearProblem(NaNUntilMatched(A0, false, false), b), LUFactorization())
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Failure
    end

    # With `b` aliased to `u`, the first solve overwrites `b` with NaN, so the retry
    # cannot recover the system; it has to end in Failure, not a wrong Success.
    @testset "b aliased to u: Failure, never Success" begin
        bu = copy(b)
        cache = init(
            LinearProblem(NaNUntilMatched(A0, true, false), bu; u0 = bu),
            LUFactorization(); alias = LinearAliasSpecifier(alias_b = true)
        )
        @test cache.u === cache.b
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Failure
        @test cache.cacheval.retries == 1
    end

    # Without symbolic reuse every factorization starts from scratch; it has to pick up
    # matching itself instead of solving unmatched first and retrying.
    @testset "reuse_symbolic = false factors from scratch with matching, no retry" begin
        cache = init(
            LinearProblem(NaNUntilMatched(A0, true, false, true), b),
            LUFactorization(reuse_symbolic = false);
            alias = LinearAliasSpecifier(alias_A = false)
        )
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ A0 \ b
        @test cache.cacheval.matched
        @test cache.cacheval.retries == 0
        cache.A = NaNUntilMatched(2 * A0, true, false, true)
        sol = solve!(cache)
        @test sol.u ≈ (2 * A0) \ b
        @test cache.cacheval.retries == 0
    end
end

@testset "uniform batches are recognised by CUDSS.jl's rule" begin
    colval = [1, 2, 1, 2]
    @test LinearSolve._csr_nbatch(colval, rand(4)) == 1
    @test LinearSolve._csr_nbatch(colval, rand(8)) == 2
    @test LinearSolve._csr_nbatch(Int32[], Float64[]) == 1
end

@testset "dense CPU LU does not opt in to the finiteness check" begin
    @test !LinearSolve._checks_lu_finiteness(lu(rand(3, 3)))
    @test !LinearSolve._retry_lu!(nothing, lu(rand(3, 3)), rand(3, 3))
    A = rand(3, 3) + 3I
    @test LinearSolve._lu_from_scratch(A).factors ≈ lu(A).factors
end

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

# A matrix whose "factorization" returns NaN until it is redone with matching, which
# is how cuDSS behaves on `saddle`. `can_match = false` models a retry that is not
# possible (matching already on), `starts_matched = true` a backend that is fine.
struct NaNUntilMatched <: AbstractMatrix{Float64}
    A::Matrix{Float64}
    can_match::Bool
    starts_matched::Bool
end
Base.size(M::NaNUntilMatched) = size(M.A)
Base.getindex(M::NaNUntilMatched, i::Int, j::Int) = M.A[i, j]
Base.copy(M::NaNUntilMatched) = NaNUntilMatched(copy(M.A), M.can_match, M.starts_matched)

mutable struct MatchingMockLU
    F::LU{Float64, Matrix{Float64}, Vector{Int}}
    matched::Bool
    retries::Int
end
mock_lu(M::NaNUntilMatched) = MatchingMockLU(lu(M.A), M.starts_matched, 0)
LinearSolve.ArrayInterface.lu_instance(M::NaNUntilMatched) = mock_lu(M)
LinearAlgebra.lu(M::NaNUntilMatched; check = false) = mock_lu(M)
LinearAlgebra.lu(M::NaNUntilMatched, ::LinearAlgebra.PivotingStrategy; check = false) = mock_lu(M)
LinearAlgebra.lu!(M::NaNUntilMatched, ::LinearAlgebra.PivotingStrategy; check = false) = mock_lu(M)
function LinearAlgebra.ldiv!(x::AbstractVector, F::MatchingMockLU, b::AbstractVector)
    return F.matched ? ldiv!(x, F.F, b) : fill!(x, NaN)
end

LinearSolve._checks_lu_finiteness(::MatchingMockLU) = true
function LinearSolve._retry_lu!(cache, F::MatchingMockLU, A::NaNUntilMatched)
    A.can_match || return false
    F.matched = true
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

    @testset "NaN and no retry possible: Failure, never Success" begin
        cache = init(LinearProblem(NaNUntilMatched(A0, false, false), b), LUFactorization())
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Failure
    end
end

@testset "dense CPU LU does not opt in to the finiteness check" begin
    @test !LinearSolve._checks_lu_finiteness(lu(rand(3, 3)))
    @test !LinearSolve._retry_lu!(nothing, lu(rand(3, 3)), rand(3, 3))
end

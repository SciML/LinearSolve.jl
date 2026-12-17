using HYPRE
using LinearSolve
using MPI
using SparseArrays
using Test

MPI.Init()
HYPRE.Init()

const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const comm_size = MPI.Comm_size(comm)

if comm_size != 2
    error("must run with 2 ranks")
end

if rank == 0
    ilower = 1
    iupper = 10
else
    ilower = 11
    iupper = 20
end
local_size = iupper - ilower + 1
local_sol = Vector{Float64}(undef, local_size)

# Create the matrix and vector
function getAb(scaling)
    A = HYPREMatrix(comm, ilower, iupper)
    b = HYPREVector(comm, ilower, iupper)
    assembler = HYPRE.start_assemble!(A, b)
    for idx in ilower:iupper
        a = fill(1.0, 1, 1)
        c = fill(scaling * idx, 1)
        HYPRE.assemble!(assembler, [idx], a, c)
    end
    HYPRE.finish_assemble!(assembler)
    return A, b
end

const TOL = LinearSolve.default_tol(HYPRE.LibHYPRE.HYPRE_Complex)

# Solve without initial guess (GMRES)
A, b = getAb(1.0)
alg = HYPREAlgorithm(HYPRE.GMRES)
prob = LinearProblem(A, b)
sol = solve(prob, alg)
@test sol.resid < TOL
@test sol.iters > 0
copy!(local_sol, sol.u)
@test local_sol ≈ ilower:iupper

# Solve with initial guess (PCG)
A, b = getAb(2.0)
alg = HYPREAlgorithm(HYPRE.PCG)
prob = LinearProblem(A, b; u0 = zero(b))
sol = solve(prob, alg)
@test sol.resid < TOL
@test sol.iters > 0
copy!(local_sol, sol.u)
@test local_sol ≈ 2 * (ilower:iupper)

# Solve with cache (BiCGSTAB)
A, b = getAb(3.0)
alg = HYPREAlgorithm(HYPRE.BiCGSTAB)
prob = LinearProblem(A, b)
cache = init(prob, alg)
sol = solve!(cache)
@test sol.resid < TOL
@test sol.iters > 0
copy!(local_sol, sol.u)
@test local_sol ≈ 3 * (ilower:iupper)

# Solve after updated b
_, b = getAb(4.0)
cache.b = b
sol = solve!(cache)
@test sol.resid < TOL
@test sol.iters > 0
copy!(local_sol, sol.u)
@test local_sol ≈ 4 * (ilower:iupper)

# Automatic distributed construction from plain Julia arrays
function get_julia_system(scale)
    diagvals = collect(1.0:20.0)
    A = spdiagm(0 => diagvals)
    b = scale .* diagvals
    return A, b
end

@testset "mixed native and replicated inputs" begin
    native_A, native_b = getAb(2.0)
    julia_A, julia_b = get_julia_system(1.0)
    alg = HYPREAlgorithm(HYPRE.PCG; comm = comm)
    for (A, b, expected) in (
            (native_A, julia_b, ilower:iupper),
            (julia_A, native_b, fill(2.0, local_size)),
        )
        @testset "$(typeof(A)) and $(typeof(b))" begin
            cache = init(LinearProblem{true}(A, b), alg)
            sol = solve!(cache)
            @test sol.retcode == SciMLBase.ReturnCode.Success
            copy!(local_sol, sol.u)
            @test local_sol ≈ expected
        end
    end

    shifted_A = HYPREMatrix(comm, ilower + 1, iupper + 1)
    shifted_b = HYPREVector(comm, ilower + 1, iupper + 1)
    @test_throws DimensionMismatch init(LinearProblem{true}(shifted_A, julia_b), alg)
    @test_throws DimensionMismatch init(LinearProblem{true}(julia_A, shifted_b), alg)
end

@testset "native HYPRE init accepts replicated RHS updates" begin
    r_lower, r_upper = rank == 0 ? (1, 2) : (3, 4)
    A_nat = HYPREMatrix(comm, r_lower, r_upper)
    b_nat = HYPREVector(comm, r_lower, r_upper)
    assembler = HYPRE.start_assemble!(A_nat, b_nat)
    for idx in r_lower:r_upper
        HYPRE.assemble!(assembler, [idx], fill(2.0, 1, 1), fill(4.0, 1))
    end
    HYPRE.finish_assemble!(assembler)

    alg_nat = HYPREAlgorithm(HYPRE.PCG; comm = comm)
    cache_nat = init(LinearProblem(A_nat, b_nat), alg_nat)
    sol0 = solve!(cache_nat)
    @test sol0.retcode == SciMLBase.ReturnCode.Success
    nat_local = Vector{Float64}(undef, 2)
    copy!(nat_local, sol0.u)
    @test nat_local ≈ fill(2.0, 2)

    cache_nat.b = fill(12.0, 4)
    sol1 = solve!(cache_nat)
    @test sol1.retcode == SciMLBase.ReturnCode.Success
    copy!(nat_local, sol1.u)
    @test nat_local ≈ fill(6.0, 2)

    SciMLBase.reinit!(cache_nat; b = fill(16.0, 4))
    sol2 = solve!(cache_nat)
    @test sol2.retcode == SciMLBase.ReturnCode.Success
    copy!(nat_local, sol2.u)
    @test nat_local ≈ fill(8.0, 2)

    for bad_b in (fill(12.0, 5), fill(12.0, 2))
        cache_nat.b = bad_b
        @test_throws DimensionMismatch solve!(cache_nat)
        SciMLBase.reinit!(cache_nat; b = bad_b)
        @test_throws DimensionMismatch solve!(cache_nat)
    end

    cache_nat.b = fill(16.0, 4)
    cache_nat.u = zeros(4)
    sol3 = solve!(cache_nat)
    @test sol3.retcode == SciMLBase.ReturnCode.Success
    copy!(nat_local, sol3.u)
    @test nat_local ≈ fill(8.0, 2)
end

A_julia, b_julia = get_julia_system(1.0)
alg = HYPREAlgorithm(HYPRE.PCG; comm = comm)
prob = LinearProblem(A_julia, b_julia)
sol = solve(prob, alg)
@test sol.resid < TOL
@test sol.iters > 0
@test sol.u isa HYPREVector
@test sol.u.comm == comm
@test sol.u.ilower == ilower
@test sol.u.iupper == iupper
copy!(local_sol, sol.u)
@test local_sol ≈ ones(local_size)

A_julia, b_julia = get_julia_system(2.0)
cache = init(LinearProblem(A_julia, b_julia), HYPREAlgorithm(HYPRE.PCG; comm = comm))
@test cache.A isa HYPREMatrix
@test cache.b isa HYPREVector
@test cache.u isa HYPREVector
@test cache.A.comm == cache.b.comm == cache.u.comm == comm
@test cache.A.ilower == cache.b.ilower == cache.u.ilower == ilower
@test cache.A.iupper == cache.b.iupper == cache.u.iupper == iupper
sol = solve!(cache)
@test sol.resid < TOL
@test sol.iters > 0
copy!(local_sol, sol.u)
@test local_sol ≈ fill(2.0, local_size)

# Local wrappers can be reassigned without confusing their local ranges with
# the global problem size tracked by the cache.
cache.A = cache.A
cache.b = cache.b
sol = solve!(cache)
@test sol.resid < TOL
copy!(local_sol, sol.u)
@test local_sol ≈ fill(2.0, local_size)

shifted_A = HYPREMatrix(comm, ilower + 1, iupper + 1)
shifted_b = HYPREVector(comm, ilower + 1, iupper + 1)
old_A, old_b = cache.A, cache.b
for (new_A, new_b) in ((shifted_A, old_b), (old_A, shifted_b))
    cache.A = new_A
    cache.b = new_b
    @test_throws DimensionMismatch solve!(cache)
    SciMLBase.reinit!(cache; A = new_A, b = new_b, u = cache.u)
    @test_throws DimensionMismatch solve!(cache)
end

SciMLBase.reinit!(cache; A = old_A, b = old_b, u = cache.u)
sol = solve!(cache)
@test sol.resid < TOL
copy!(local_sol, sol.u)
@test local_sol ≈ fill(2.0, local_size)

_, b_julia = get_julia_system(3.0)
cache.b = b_julia
sol = solve!(cache)
@test sol.resid < TOL
@test sol.iters > 0
copy!(local_sol, sol.u)
@test local_sol ≈ fill(3.0, local_size)

_, b_julia = get_julia_system(4.0)
SciMLBase.reinit!(cache; b = b_julia)
sol = solve!(cache)
@test sol.resid < TOL
copy!(local_sol, sol.u)
@test local_sol ≈ fill(4.0, local_size)

@testset "HYPRE cache updates on a congruent communicator" begin
    dup = MPI.Comm_dup(comm)
    A, b = get_julia_system(2.0)
    _, b_new = get_julia_system(10.0)
    bdup = HYPREVector(dup, b_new[ilower:iupper], ilower, iupper)
    Adup = HYPREMatrix(dup, 2 .* A[ilower:iupper, :], ilower, iupper)
    alg = HYPREAlgorithm(HYPRE.PCG; comm = comm)
    @testset "$update update" for update in (:rhs, :reinit, :matrix)
        cache = init(LinearProblem(A, b), alg)
        @test SciMLBase.successful_retcode(solve!(cache))
        if update === :rhs
            cache.b = bdup
        elseif update === :reinit
            SciMLBase.reinit!(cache; b = bdup)
        else
            cache.A = Adup
        end
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        copy!(local_sol, sol.u)
        @test local_sol ≈ fill(update === :matrix ? 1.0 : 10.0, local_size)
    end
end

function native_diagonal_system(lower, upper, offset)
    A = HYPREMatrix(comm, lower, upper)
    b = HYPREVector(comm, lower, upper)
    assembler = HYPRE.start_assemble!(A, b)
    for idx in lower:upper
        HYPRE.assemble!(assembler, [idx], fill(2.0, 1, 1), [2.0 * (idx + offset)])
    end
    HYPRE.finish_assemble!(assembler)
    return A, b
end

@testset "complete native HYPRE repartitioning" begin
    lower, upper = rank == 0 ? (1, 2) : (3, 4)
    A, b = native_diagonal_system(lower, upper, 0)
    alg = HYPREAlgorithm(HYPRE.PCG; comm)
    cache = init(LinearProblem(A, b), alg)
    @test SciMLBase.successful_retcode(solve!(cache))

    lower, upper = rank == 0 ? (1, 1) : (2, 4)
    new_A, new_b = native_diagonal_system(lower, upper, 2)
    reinit!(cache; A = new_A, b = new_b)
    @test_throws DimensionMismatch solve!(cache)

    reinit!(cache; A = new_A, b = new_b, u = zero(new_b))
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    local_u = Vector{Float64}(undef, upper - lower + 1)
    copy!(local_u, sol.u)
    @test local_u ≈ (lower:upper) .+ 2
end

@testset "native HYPRE reinit in rank-local order" begin
    alg = HYPREAlgorithm(HYPRE.PCG; comm)
    systems = map((4, 6)) do n
        lower, upper = rank == 0 ? (1, n ÷ 2) : (n ÷ 2 + 1, n)
        cache = init(LinearProblem(native_diagonal_system(lower, upper, 0)...), alg)
        @test SciMLBase.successful_retcode(solve!(cache))
        (; cache, n, lower, upper)
    end
    for (; cache) in (rank == 0 ? systems : reverse(systems))
        reinit!(cache; A = cache.A, b = cache.b, u = cache.u)
    end
    MPI.Barrier(comm)
    for (; cache, n, lower, upper) in systems
        cache.b = [2.0 * (i + 5) for i in 1:n]
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        local_u = Vector{Float64}(undef, upper - lower + 1)
        copy!(local_u, sol.u)
        @test local_u ≈ (lower:upper) .+ 5
    end
end

@testset "complete HYPRE replacement with replicated $replicated" for replicated in (:u, :A, :b)
    alg = HYPREAlgorithm(HYPRE.PCG; comm)
    old_lower, old_upper = rank == 0 ? (1, 2) : (3, 4)
    cache = init(LinearProblem(native_diagonal_system(old_lower, old_upper, 0)...), alg)
    @test SciMLBase.successful_retcode(solve!(cache))

    lower, upper = rank == 0 ? (1, 3) : (4, 6)
    new_A, new_b = native_diagonal_system(lower, upper, 2)
    reinit!(
        cache;
        A = replicated === :A ? spdiagm(fill(2.0, 6)) : new_A,
        b = replicated === :b ? [2.0 * (i + 2) for i in 1:6] : new_b,
        u = replicated === :u ? zeros(6) : zero(new_b),
    )
    local_u = Vector{Float64}(undef, upper - lower + 1)
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    copy!(local_u, sol.u)
    @test local_u ≈ (lower:upper) .+ 2

    reinit!(cache; b = [2.0 * (i + 3) for i in 1:6])
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    copy!(local_u, sol.u)
    @test local_u ≈ (lower:upper) .+ 3
end

# Automatic distributed construction failure retcode
n_fail = 200
# This SPD 1D Laplacian does not converge in a single PCG iteration, so with
# maxiters = 1 we should get a non-success retcode rather than an exception.
A_fail = spdiagm(
    -1 => -ones(n_fail - 1), 0 => 2.0 .* ones(n_fail), 1 => -ones(n_fail - 1)
)
b_fail = ones(n_fail)
cache_fail = init(
    LinearProblem(A_fail, b_fail), HYPREAlgorithm(HYPRE.PCG; comm = comm);
    abstol = 1.0e-12, reltol = 1.0e-12, maxiters = 1
)
sol = solve!(cache_fail)
@test sol.retcode == SciMLBase.ReturnCode.MaxIters
@test sol.iters == 1
@test sol.resid > cache_fail.reltol

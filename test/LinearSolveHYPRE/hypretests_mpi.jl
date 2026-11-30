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

@testset "Native vector ownership" begin
    native_b = HYPREVector(comm, b_julia[ilower:iupper], ilower, iupper)
    native_u = zero(native_b)
    bad_lower = ilower + (rank == 1)
    bad_upper = iupper + (rank == 0)
    bad = HYPREVector(comm, zeros(bad_upper - bad_lower + 1), bad_lower, bad_upper)
    @test_throws DimensionMismatch init(LinearProblem(A_julia, bad; u0 = native_u), alg)
    @test_throws DimensionMismatch init(LinearProblem(A_julia, native_b; u0 = bad), alg)
    @test_throws DimensionMismatch init(LinearProblem(A_julia, b_julia[1:(end - 1)]), alg)

    cache = init(LinearProblem(A_julia, native_b; u0 = native_u), alg)
    sol = solve!(cache)
    @test sol.resid < TOL
    copy!(local_sol, sol.u)
    @test local_sol ≈ ones(local_size)
end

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

_, b_julia = get_julia_system(3.0)
cache.b = b_julia
sol = solve!(cache)
@test sol.resid < TOL
@test sol.iters > 0
copy!(local_sol, sol.u)
@test local_sol ≈ fill(3.0, local_size)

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

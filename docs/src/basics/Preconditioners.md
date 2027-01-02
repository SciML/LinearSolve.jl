# [Preconditioners](@id prec)

Many linear solvers can be accelerated by using what is known as a **preconditioner**,
an approximation to the matrix inverse action which is cheap to evaluate. These
can improve the numerical conditioning of the solver process and in turn improve
the performance. LinearSolve.jl provides an interface for the definition of
preconditioners which works with the wrapped iterative solver packages.

## Using Preconditioners

### Mathematical Definition

A right preconditioner, ``P_r`` transforms the linear system ``Au = b`` into the form:

```math
AP_r^{-1}(P_r u) = AP_r^{-1}y = b
```

which is solved for ``y``, and then ``P_r u = y`` is solved for ``u``. The left
preconditioner, ``P_l``, transforms the linear system into the form:

```math
P_l^{-1}Au = P_l^{-1}b
```

A two-sided preconditioned system is of the form:

```math
P_l^{-1}A P_r^{-1} (P_r u) = P_l^{-1}b
```

### Specifying  Preconditioners

One way to specify preconditioners uses the `Pl` and `Pr`  keyword arguments to `init` or `solve`: `Pl` for left
and `Pr` for right preconditioner, respectively. By default, if no preconditioner is given, the preconditioner is assumed to be
the identity ``I``.

In the following, we will use a left sided diagonal (Jacobi) preconditioner.

```@example precon1
import LinearSolve as LS
import LinearAlgebra as LA
n = 4

A = rand(n, n)
b = rand(n)

Pl = LA.Diagonal(A)

prob = LS.LinearProblem(A, b)
sol = LS.solve(prob, LS.KrylovJL_GMRES(), Pl = Pl)
sol.u
```

Alternatively, preconditioners can be specified via the  `precs`  argument to the constructor of
an iterative solver specification. This argument shall deliver a factory method mapping `A` and a
parameter `p` to a tuple `(Pl,Pr)` consisting a left and a right preconditioner.

```@example precon2
import LinearSolve as LS
import LinearAlgebra as LA
n = 4

A = rand(n, n)
b = rand(n)

prob = LS.LinearProblem(A, b)
sol = LS.solve(prob, LS.KrylovJL_GMRES(precs = (A, p) -> (LA.Diagonal(A), LA.I)))
sol.u
```

This approach has the advantage that the specification of the preconditioner is possible without
the knowledge of a concrete matrix `A`. It also allows to specify the preconditioner via a callable object
and to  pass parameters to the constructor of the preconditioner instances. The example below also shows how
to reuse the preconditioner once constructed for the subsequent solution of a modified problem.

```@example precon3
import LinearSolve as LS
import LinearAlgebra as LA

Base.@kwdef struct WeightedDiagonalPreconBuilder
    w::Float64
end

(builder::WeightedDiagonalPreconBuilder)(A, p) = (builder.w * LA.Diagonal(A), LA.I)

n = 4
A = n * LA.I - rand(n, n)
b = rand(n)

prob = LS.LinearProblem(A, b)
cache = LS.init(prob, LS.KrylovJL_GMRES(precs = WeightedDiagonalPreconBuilder(w = 0.9)))
sol = LS.solve!(cache)
sol.u

B = A .+ 0.1
LS.reinit!(cache, A = B, reuse_precs = true)
sol = LS.solve!(cache, LS.KrylovJL_GMRES(precs = WeightedDiagonalPreconBuilder(w = 0.9)))
sol.u
```

## Preconditioner Interface

To define a new preconditioner you define a Julia type which satisfies the
following interface:

  - `Base.eltype(::Preconditioner)` (Required only for Krylov.jl)
  - `LinearAlgebra.ldiv!(::AbstractVector,::Preconditioner,::AbstractVector)` and
    `LinearAlgebra.ldiv!(::Preconditioner,::AbstractVector)`

## Curated List of Pre-Defined Preconditioners

The following preconditioners match the interface of LinearSolve.jl.

  - `LinearSolve.ComposePreconditioner(prec1,prec2)`: composes the preconditioners to apply
    `prec1` before `prec2`.

  - `LinearSolve.InvPreconditioner(prec)`: inverts `mul!` and `ldiv!` in a preconditioner
    definition as a lazy inverse.
  - `LinearSolve.ILU0Preconditioner` / `LinearSolve.ILU0Precs`: built-in,
    pure-Julia, zero-fill incomplete LU preconditioner with zero new runtime
    dependencies. Supports `SparseMatrixCSC` (including unsorted columns),
    `WOperator` (`UniformScaling` and `Diagonal` mass matrices with zero-allocation
    warm updates), `Adjoint`/`Transpose` of `SparseMatrixCSC`, and convertible
    `AbstractSciMLOperator`.
  - `LinearAlgera.Diagonal(s::Union{Number,AbstractVector})`: the lazy Diagonal
    matrix type of Base.LinearAlgebra. Used for efficient construction of a
    diagonal preconditioner.
  - Other `Base.LinearAlgera` types: all define the full Preconditioner interface.
  - [IncompleteLU.ilu](https://github.com/haampie/IncompleteLU.jl): an implementation
    of the incomplete LU-factorization preconditioner. This requires `A` as a
    `SparseMatrixCSC`.
  - [Preconditioners.CholeskyPreconditioner(A, i)](https://github.com/JuliaLinearAlgebra/Preconditioners.jl):
    An incomplete Cholesky preconditioner with cut-off level `i`. Requires `A` as
    a `AbstractMatrix` and positive semi-definite.
  - [AlgebraicMultigrid](https://github.com/JuliaLinearAlgebra/AlgebraicMultigrid.jl):
    Implementations of the algebraic multigrid method. Must be converted to a
    preconditioner via `AlgebraicMultigrid.aspreconditioner(AlgebraicMultigrid.precmethod(A))`.
    Requires `A` as a `AbstractMatrix`. Provides the following methods:
    
      + `AlgebraicMultigrid.ruge_stuben(A)`
      + `AlgebraicMultigrid.smoothed_aggregation(A)`
  - [AMGCLWrap.jl](https://github.com/j-fu/AMGCLWrap.jl): algebraic multigrid and
    relaxation (incomplete LU, SPAI, ...) preconditioners backed by the
    [AMGCL](https://github.com/ddemidov/amgcl) C++ library (CPU, multithreaded via
    OpenMP). Requires `A` as a `SparseMatrixCSC` or a `SparseMatrixCSR`.
    `AMGPreconBuilder()` and `RLXPreconBuilder()` plug directly into the `precs`
    interface, and `AMGPrecon(A)` / `RLXPrecon(A)` construct the preconditioners
    directly. On a 2-D finite-difference Laplacian with ten thousand unknowns,
    the AMG preconditioner takes `KrylovJL_CG` from 297 iterations to 10:

    ```julia
    using LinearSolve, AMGCLWrap
    sol = solve(prob, KrylovJL_CG(precs = AMGPreconBuilder()))
    ```
  - [PyAMG via LinearSolvePyAMG.jl](https://github.com/SciML/LinearSolve.jl/tree/main/lib/LinearSolvePyAMG):
    Implementations of the algebraic multigrid method backed by the Python
    [PyAMG](https://github.com/pyamg/pyamg) library via PythonCall.jl.
    The Python dependency is installed automatically via CondaPkg.jl.
    Provides the following solvers through the standard LinearSolve interface:

      + `PyAMG()` — Ruge–Stüben AMG (default)
      + `PyAMG(method = :SmoothedAggregation)` — smoothed-aggregation AMG
      + `PyAMG(accel = "cg")` — AMG preconditioned CG
      + `PyAMG_RugeStuben()` and `PyAMG_SmoothedAggregation()` shortcuts

    ```julia
    using LinearSolvePyAMG, LinearSolve, SparseArrays
    A = spdiagm(-1 => -ones(99), 0 => 2ones(100), 1 => -ones(99))
    b = rand(100)
    sol = solve(LinearProblem(A, b), PyAMG(accel = "cg"))
    ```
  - [ILUZero.ILU0Precon(A::SparseMatrixCSC{T,N}, b_type = T)](https://github.com/mcovalt/ILUZero.jl):
    An incomplete LU implementation. Requires `A` as a `SparseMatrixCSC`.
  - [LimitedLDLFactorizations.lldl](https://github.com/JuliaSmoothOptimizers/LimitedLDLFactorizations.jl):
    A limited-memory LDLᵀ factorization for symmetric matrices. Requires `A` as a
    `SparseMatrixCSC`. Applying `F = lldl(A); F.D .= abs.(F.D)` before usage as a preconditioner
    makes the preconditioner symmetric positive definite and thus is required for Krylov methods which
    are specialized for symmetric linear systems.
  - [RandomizedPreconditioners.NystromPreconditioner](https://github.com/tjdiamandis/RandomizedPreconditioners.jl)
    A randomized sketching method for positive semidefinite matrices `A`. Builds a preconditioner ``P ≈ A + μ*I``
    for the system ``(A + μ*I)x = b``.
  - [HYPRE.jl](https://github.com/fredrikekre/HYPRE.jl) A set of solvers with
    preconditioners which supports distributed computing via MPI. These can be
    written using the LinearSolve.jl interface choosing algorithms like `HYPRE.ILU`
    and `HYPRE.BoomerAMG`.
  - [KrylovPreconditioners.jl](https://github.com/JuliaSmoothOptimizers/KrylovPreconditioners.jl/): Provides GPU-ready
    preconditioners via KernelAbstractions.jl. At the time of writing the package provides the following methods:
    
      + Incomplete Cholesky decomposition `KrylovPreconditioners.kp_ic0(A)`
      + Incomplete LU decomposition `KrylovPreconditioners.kp_ilu0(A)`
      + Block Jacobi `KrylovPreconditioners.kp_block_jacobi(A)`
    
    Reach for these rather than CUSPARSE's `ilu02`/`ic02` directly. Those return the
    factors packed back into a `CuSparseMatrix`, which stores the factorization but has
    no `ldiv!` to apply it, so it cannot be used as a preconditioner as-is.

## GPU algebraic multigrid

[AMGX.jl](https://github.com/JuliaGPU/AMGX.jl) exposes NVIDIA's algebraic multigrid.
It is a solver in its own right, but on a GPU sparse matrix it is most useful as the
preconditioner of a Krylov method, which is what `precs` is for:

```julia
using LinearSolve, CUDA, AMGX
A = CuSparseMatrixCSR(A_cpu)
alg = KrylovJL_GMRES(precs = (A, p) -> (AMGXPreconditioner(A), I))
sol = solve(LinearProblem(A, b_gpu), alg)
```

On a 400x400 tridiagonal system that takes GMRES from 14 iterations to 6. `A` has to
be a `CuSparseMatrixCSR`. `config` takes a `Dict{String, String}` of AMGX
configuration entries if the default single V-cycle is not what you want.

AMGX.jl needs a system AMGX installation, and points at it with
`AMGX.set_libAMGX_path`.

```@docs
AMGXPreconditioner
```

## Built-in ILU(0) Preconditioner

LinearSolve.jl includes a pure-Julia, zero-fill incomplete LU preconditioner
(`ILU0Preconditioner`) with zero additional runtime dependencies. It stores
strictly lower and strictly upper factors in split CSC arrays together with
reciprocal diagonals (`inv_diag[j] = inv(U[j, j])`) and uses a precomputed
flat per-column update schedule (with a dense-accumulator fallback for graphs
with very dense hub columns) so repeated warm numeric refactorizations
(`ilu0!`) and triangular solves (`ldiv!`) allocate zero bytes.

### Direct Usage

```julia
using LinearSolve, LinearAlgebra, SparseArrays

A = spdiagm(-1 => fill(-1.0, 99), 0 => fill(4.0, 100), 1 => fill(-1.0, 99))
b = randn(100)

P = ilu0(A)
y = similar(b)
ldiv!(y, P, b)      # zero-allocation, aliasing-safe for y === b

# Warm numeric refactorization on the same sparsity pattern (zero allocations)
nonzeros(A) .*= 1.1
ilu0!(P, A)
```

### Use with Krylov Solvers

Pass `ILU0Precs()` (or the strictly type-stable `ILU0Precs{Tv, Ti}()`) as the
`precs` argument to `KrylovJL_GMRES`, `KrylovJL_BICGSTAB`, or
`KrylovJL_FGMRES`. The factory reuses its internal `ILU0Preconditioner` in
place when the sparsity pattern, size, and element types are unchanged, and
rebuilds cleanly when they change:

```julia
using LinearSolve, SparseArrays

sol = solve(
    LinearProblem(A, b),
    KrylovJL_GMRES(precs = ILU0Precs{Float64, Int}());
    reltol = 1.0e-10
)
```

For `SciMLOperators.WOperator` with a `SparseMatrixCSC` Jacobian (directly or
wrapped in a `MatrixOperator`) and a `UniformScaling` or `Diagonal` mass
matrix, missing structural diagonals are inserted once at symbolic build time
when shifted, and warm updates of `gamma` or in-place `J` entries fuse the
shift directly into the factor buffers with zero allocations.

### Robustness Options

`ILU0Precs` and `ilu0` expose two independent robustness controls:

  - `matching_fallback = true`: if the scalar factorization breaks down,
    retry once with MC64 row matching and row/column scaling. This is lazy: a
    matrix that already factors successfully does not pay the matching cost.
    The matching and scaling are reused across warm value-only updates, and
    are rebuilt if the matched factorization itself breaks down. Building or
    rebuilding that matching is a cold recovery step that may allocate;
    successful warm updates then reuse it without allocating. MC64 is most
    valuable for structurally nonzero but zero-looking diagonals in index-1
    DAE and saddle-point-like systems; it cannot repair a structurally
    singular matrix. The default `matching_fallback = false` keeps the strict
    unpermuted scalar behavior.
  - `pivot_eps` (for example `1.0e-8`): opt into static pivot perturbation.
    Pivots no larger than `pivot_eps` times the maximum absolute entry of
    the first matrix being factored are replaced by a same-sign (real) or
    same-phase (complex) pivot of that magnitude. For a time-stepping
    `WOperator`, the variable mass-matrix shift is excluded from that scale so a
    tiny initial step does
    not fix an enormous threshold for the rest of the solve. The cached
    threshold makes warm updates allocation-free, and a matrix whose pivots
    are all healthy produces bitwise-identical factors.
    This is aimed at isolated mid-elimination zero or tiny pivots, not at
    structurally singular systems. The perturbation changes only the
    preconditioner, but very small thresholds can make the modified factor
    ill-conditioned while large thresholds make it a poorer approximation;
    `pivot_eps` should therefore be tuned rather than treated as a universal
    accuracy parameter.

### Automatic Use in `DefaultLinearSolver`

For large or high-fill-in square CPU `SparseMatrixCSC` systems with `Float32`,
`Float64`, `ComplexF32`, or `ComplexF64` element types (with a full nonzero
diagonal, `avg_deg >= 3.5`, density `<= 0.02`, and either `n >= 1_024` with mean
bandwidth `>= sqrt(n)` or `n >= 15_000` with mean bandwidth `>= 0.4 * sqrt(n)`
and strong diagonal dominance (`|a_ii| > 1.02 * sum_{j != i} |a_ji|`) on at
least half the columns, or an all-zero prototype),
`DefaultLinearSolver` automatically uses `ILU0Precs` with right-preconditioned
GMRES (`gmres_restart = 30`, default `maxiters = 200`). It explicitly uses
`matching_fallback = false` there so its documented ILU(0)-breakdown to direct
LU safety fallback is unchanged; pass
`ILU0Precs(matching_fallback = true)` explicitly to opt into the MC64
fallback. Unconfigured direct `solve(prob)` calls tighten tolerances
automatically (`1e-12` for `Float64`, `5e-6` for `Float32`) while explicit
tolerances and `update_tolerances!` calls are honored directly. Updating `cache.A` refactors the preconditioner in place,
updating `cache.b` alone never refactorizes, and any ILU(0) breakdown, GMRES
non-convergence, non-finite entry, or residual-check failure falls back cleanly
to `SupernodalLUFactorization` (and sparse QR if singular), logging at the
`:default_lu_fallback` verbosity level (silent under `Standard` and `Minimal`).

### Breakdown Handling

If a matrix lacks a required diagonal entry (unshifted) or ILU(0) encounters a
zero pivot or non-finite value, `check = false` (the default) marks
`issuccess(P) == false` and makes `ldiv!` act as the identity operator so
Krylov iterations are not poisoned with `NaN`/`Inf`. Pass `check = true` to
throw `ZeroPivotException` or `ArgumentError` instead. When
`matching_fallback = true` is enabled, these outcomes apply only after the
MC64 recovery attempt also fails.

```@docs
ILU0Preconditioner
ilu0
ilu0!
ILU0Precs
```

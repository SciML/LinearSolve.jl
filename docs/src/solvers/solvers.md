# [Linear System Solvers](@id linearsystemsolvers)

`LS.solve(prob::LS.LinearProblem,alg;kwargs)`

Solves for ``Au=b`` in the problem defined by `prob` using the algorithm
`alg`. If no algorithm is given, a default algorithm will be chosen.

## Recommended Methods

### Dense Matrices

The default algorithm `nothing` is good for picking an algorithm that will work,
but one may need to change this to receive more performance or precision. If
more precision is necessary, `LS.QRFactorization()` and `LS.SVDFactorization()` are
the best choices, with SVD being the slowest but most precise.

For efficiency, `RFLUFactorization` is the fastest for dense LU-factorizations until around
150x150 matrices, though this can be dependent on the exact details of the hardware. After this
point, `MKLLUFactorization` is usually faster on most hardware. Note that on Mac computers
that `AppleAccelerateLUFactorization` is generally always the fastest. `OpenBLASLUFactorization` 
provides direct OpenBLAS calls without going through libblastrampoline and can be faster than 
`LUFactorization` in some configurations, and `BLISLUFactorization` does the same for
[BLIS](https://github.com/flame/blis), the library AMD's AOCL-BLAS is derived from. `LUFactorization` will use your base system BLAS which 
can be fast or slow depending on the hardware configuration. `SimpleLUFactorization` will be fast 
only on very small matrices but can cut down on compile times.

For very large dense factorizations, offloading to the GPU can be preferred. Metal.jl can be used
on Mac hardware to offload, and has a cutoff point of being faster at around size 20,000 x 20,000
matrices (and only supports Float32). `CudaOffloadLUFactorization` and `CudaOffloadQRFactorization` 
can be more efficient at a much smaller cutoff, possibly around size 1,000 x 1,000 matrices, though 
this is highly dependent on the chosen GPU hardware. These algorithms require a CUDA-compatible NVIDIA GPU.
CUDA offload supports Float64 but most consumer GPU hardware will be much faster on Float32
(many are >32x faster for Float32 operations than Float64 operations) and thus for most hardware
this is only recommended for Float32 matrices. Choose `CudaOffloadLUFactorization` for better 
performance on well-conditioned problems, or `CudaOffloadQRFactorization` for better numerical 
stability on ill-conditioned problems.

#### Non-Square and Least-Squares Systems

A non-square `A` is solved in the least-squares (tall `A`) or minimum-norm
(wide `A`) sense, matching `A \ b`. The default algorithm uses an unpivoted
`QRFactorization()` for the overdetermined case because it is up to ~3x cheaper
than a column-pivoted QR, and automatically re-solves with
`QRFactorization(ColumnNorm())` when the factorization shows that `A` is
rank-deficient — an unpivoted QR cannot solve a rank-deficient system, and would
otherwise return either all zeros with `ReturnCode.Singular` or an overflowing
solution. The wide case always uses the column-pivoted QR.

If you select an algorithm explicitly, pick one that can handle a rank-deficient
`A` when that is a possibility: `QRFactorization(ColumnNorm())` (rank-revealing,
the same rank truncation LAPACK's `xGELSY` and hence `A \ b` uses),
`SVDFactorization()` (slowest, most robust), or the least-squares Krylov methods
`KrylovJL_LSMR()` (tall) and `KrylovJL_CRAIGMR()` (wide). An explicitly requested
`QRFactorization()` reports `ReturnCode.Singular` on an exactly rank-deficient
matrix rather than falling back.

Use `SciMLBase.successful_retcode(sol)` to decide whether to try another solver.
Some algorithms now return the more specific `ReturnCode.Singular` for cases
that previously returned `ReturnCode.Failure`. For example, a failed unpivoted
QR solve can be retried with `QRFactorization(ColumnNorm())`.

#### Mixed Precision Methods

For large well-conditioned problems where memory bandwidth is the bottleneck, mixed precision 
methods can provide significant speedups (up to 2x) by performing the factorization in Float32 
while maintaining Float64 interfaces. These methods are particularly effective for:
- Large dense matrices (> 1000x1000)
- Well-conditioned problems (condition number < 10^4)
- Hardware with good Float32 performance

Available mixed precision solvers:
- `MKL32MixedLUFactorization` - CPUs with MKL
- `OpenBLAS32MixedLUFactorization` - CPUs with OpenBLAS
- `RF32MixedLUFactorization` - CPUs, using RecursiveFactorization.jl
- `AppleAccelerate32MixedLUFactorization` - Apple CPUs with Accelerate
- `CUDAOffload32MixedLUFactorization` - NVIDIA GPUs with CUDA
- `MetalOffload32MixedLUFactorization` - Apple GPUs with Metal

These methods automatically handle the precision conversion, making them easy drop-in replacements
when reduced precision is acceptable for the factorization step.

The CPU mixed-precision LU solvers return `ReturnCode.Failure` if the factorization
breaks down after conversion to a different precision. With pivoting and an input
already at the factorization precision, a zero pivot returns `ReturnCode.Singular`.

##### Iterative refinement

By default these solvers return the Float32 solution. The `refine = N` keyword adds up to
`N` steps of iterative refinement, which compute the residual in the precision of `A` and
reuse the `Float32` factorization.
`sol.iters` is the number of steps taken.

```julia
using LinearSolve, LinearAlgebra

A = rand(1000, 1000) + 10I
b = rand(1000)
prob = LinearProblem(A, b)

# Float32 accuracy
sol = solve(prob, OpenBLAS32MixedLUFactorization())
@show norm(A * sol.u - b) / norm(b)

# Refined towards Float64 accuracy; `sol.iters` is the number of steps taken
sol = solve(prob, OpenBLAS32MixedLUFactorization(refine = 10))
@show norm(A * sol.u - b) / norm(b) sol.iters
```

**When to use refinement:**
- `cond(A)` is below about `1e7`. On random test matrices with `cond(A)` from `1e4` to
  `1e7`, refinement brought the normwise backward error down to `Float64` roundoff in 3
  to 7 steps, more steps for larger `cond(A)`. For worse conditioned matrices, use a
  `Float64` factorization.
- The library factorizes faster in `Float32` than in `Float64`. Setting `refine` higher
  than needed costs little, since refinement stops once the residual reaches working
  precision or stops decreasing.
- Each factorization is used for few solves. Every refinement step adds a product with
  `A` and a `Float32` solve, so with many right-hand sides per factorization a cached
  Float64 solve can be faster.

The default `refine_update = :standard` is classical iterative refinement.
`refine_update = :linesearch` is stable iterative refinement, described under
[Iterative Refinement](@ref iterative_refinement). With either rule, a step that does not
lower the residual is rejected and ends refinement.

Like the other LU factorizations, the solve does not check whether refinement reached
working precision. To check the result, pass `residualsafety = true`, as for the other LU
factorizations: the solve then returns `ReturnCode.APosterioriSafetyFailure` when
`‖A*x - b‖` exceeds `abstol + reltol*‖b‖`.

!!! note
    
    Performance details for dense LU-factorizations can be highly dependent on the hardware configuration.
    For details see [this issue](https://github.com/SciML/LinearSolve.jl/issues/357).
    If one is looking to best optimize their system, we suggest running the performance
    tuning benchmark.

### Sparse Matrices

For sparse LU-factorizations, `PureKLUFactorization` (a pure-Julia KLU with no
SuiteSparse dependency, the default) if there is less structure to the sparsity
pattern and `SupernodalLUFactorization` (a pure-Julia supernodal
left–right-looking LU implementing the Schenk & Gärtner method, vendored in
`src/SupernodalLU`, no binary dependency) if there is more structure — so the
default sparse LU stack is entirely pure Julia and no longer depends on
`Base.USE_GPL_LIBS`. The SuiteSparse-backed `KLUFactorization` and
`UMFPACKFactorization` remain available as explicit alternatives.
For sparse QR-factorizations (used for non-square, rank-deficient, or least-squares
systems, and as the fallback when the sparse LU hits a (near-)singular matrix), the
same less-structure/more-structure split as the LU case applies:
`SparseColumnPivotedQRFactorization` (a pure-Julia, rank-revealing column-pivoted
sparse QR with no SuiteSparse dependency, the default) if there is less structure to
the sparsity pattern, and SPQR — the SuiteSparse-backed sparse QR, used by
`QRFactorization()` on a sparse matrix — if there is more structure. This mirrors the
`PureKLUFactorization`/`UMFPACKFactorization` choice for LU:
`SparseColumnPivotedQRFactorization` is the KLU-style default and SPQR
(`QRFactorization`) is the more-structured alternative.
`ParUFactorization` (from SuiteSparse's ParU library) provides a parallel
alternative to `UMFPACKFactorization` that exploits OpenMP task parallelism
for the numeric factorization phase, which can give speedups on multicore systems
for larger sparse problems.
`MUMPSFactorization` provides a sparse direct alternative through `MUMPS.jl`
for users who want MUMPS's distributed-memory-capable direct solver interface
through the standard LinearSolve caching API.
`STRUMPACKFactorization` provides a sparse direct alternative that can be tuned
with approximate low-rank compression options (for example HSS/HODLR modes,
compression tolerances, and rank/leaf-size controls) when supported by the
installed STRUMPACK build.
Pardiso.jl's methods are also known to be very efficient sparse linear solvers.

For GPU-accelerated sparse LU-factorizations, there are two high-performance options.
When using CuSparseMatrixCSR arrays with CUDSS.jl loaded, `LUFactorization()` will
automatically use NVIDIA's cuDSS library. Alternatively, `CUSOLVERRFFactorization`
provides access to NVIDIA's cusolverRF library. Both offer significant performance
improvements for sparse systems on CUDA-capable GPUs and are particularly effective
for large sparse matrices that can benefit from GPU parallelization. `CUDSS` is more
for `Float32` while `CUSOLVERRFFactorization` is for `Float64`. For single CSR systems,
cuDSS LU enables matching on mostly zero diagonals, checks the residual and
retries once with fresh matching if the result is nonfinite or inaccurate.

While these sparse factorizations are based on implementations in other languages,
and therefore constrained to standard number types (`Float64`,  `Float32` and
their complex counterparts),  `SparspakFactorization` is able to handle general
number types, e.g. defined by `ForwardDiff.jl`, `MultiFloats.jl`,
or `IntervalArithmetics.jl`.

As sparse matrices get larger, iterative solvers tend to get more efficient than
factorization methods if a lower tolerance of the solution is required.

Krylov.jl generally outperforms IterativeSolvers.jl and KrylovKit.jl, and is compatible
with CPUs and GPUs, and thus is the generally preferred form for Krylov methods. The
choice of Krylov method should be the one most constrained to the type of operator one
has, for example if positive definite then `KrylovJL_CG()`, but if no good properties then
use `KrylovJL_GMRES()`.

Finally, a user can pass a custom function for handling the linear solve using
`LS.LinearSolveFunction()` if existing solvers are not optimally suited for their application.
The interface is detailed [here](@ref custom).

### Lazy SciMLOperators

If the linear operator is given as a lazy non-concrete operator, such as a `FunctionOperator`,
then using a Krylov method is preferred in order to not concretize the matrix.
Krylov.jl generally outperforms IterativeSolvers.jl and KrylovKit.jl, and is compatible
with CPUs and GPUs, and thus is the generally preferred form for Krylov methods. The
choice of Krylov method should be the one most constrained to the type of operator one
has, for example if positive definite then `KrylovJL_CG()`, but if no good properties then
use `KrylovJL_GMRES()`.

!!! tip
    
    If your materialized operator is a uniform block diagonal matrix, then you can use
    `SimpleGMRES(; blocksize = <known block size>)` to further improve performance.
    This often shows up in Neural Networks where the Jacobian wrt the Inputs (almost always)
    is a Uniform Block Diagonal matrix of Block Size = size of the input divided by the
    batch size.

## Full List of Methods

### Polyalgorithms

```@docs
LinearSolve.DefaultLinearSolver
```

### RecursiveFactorization.jl

!!! note
    
    Using this solver requires adding the package RecursiveFactorization.jl, i.e. `using RecursiveFactorization`

```@docs
RFLUFactorization
ButterflyFactorization
RF32MixedLUFactorization
```

### SpecializingFactorizations.jl

!!! note
    
    Using this solver requires adding the package SpecializingFactorizations.jl, i.e. `using SpecializingFactorizations`

```@docs
SpecializedLUFactorization
SpecializedQRFactorization
```

### Base.LinearAlgebra

These overloads tend to work for many array types, such as `CuArrays` for GPU-accelerated
solving, using the overloads provided by the respective packages. Given that this can be
customized per-package, details given below describe a subset of important arrays
(`Matrix`, `SparseMatrixCSC`, `CuMatrix`, etc.)

```@docs
LUFactorization
GenericFactorization
GenericLUFactorization
GESVFactorization
QRFactorization
SVDFactorization
CholeskyFactorization
BunchKaufmanFactorization
CHOLMODFactorization
LDLtFactorization
NormalCholeskyFactorization
NormalBunchKaufmanFactorization
```

### LinearSolve.jl

LinearSolve.jl contains some linear solvers built in for specialized cases.

```@docs
SimpleLUFactorization
DiagonalFactorization
SimpleGMRES
DirectLdiv!
LinearSolveFunction
LinearSolveAdjoint
```

#### Unit-triangular solves with Reactant

Inside `Reactant.@jit`, an explicit `DirectLdiv!()` on a
`UnitLowerTriangular(A)` or `UnitUpperTriangular(A)` uses XLA's triangular solve.
Pass the matrix and the vector or matrix right-hand side as dense traced arrays
with matching `Float32` or `Float64` elements. Materialize transposes and views
with `copy` inside the compiled function, then wrap the matrix there. This route
supports the one-shot call with the default solve options and no initial guess.

With Reactant 0.2.289 on Julia 1.12, return the solution array `.u` from the
compiled function. Use Reactant 0.2.309 to return the full `LinearSolution` or to
differentiate in forward mode with respect to the right-hand side. The implicit
unit diagonal makes the matrix nonsingular, so the full solution reports
`ReturnCode.Success`.

Dense LU and QR requests use the selected LinearSolve implementation through
Reactant's Julia callback. The callback supports one device on CPU or CUDA and
requires CUDA.jl on CUDA. The same version guidance applies to the callback's
return value. With Reactant 0.2.309, the full `LinearSolution` reports
`ReturnCode.Success` even when the inner solve fails. Differentiation through
the callback is unsupported.

#### Low-rank updates of a factorized matrix

A rank-`k` change to a matrix does not need a fresh factorization of it.
`LowRankUpdatedMatrix(A, U, V; C = I)` carries `A + U C V'` unassembled, so the solve
factorizes `A` once and absorbs the update through the Woodbury identity at the cost of a
`k × k` factorization. It matters most when the update would destroy the structure of `A`:
a dense update to a sparse matrix otherwise assembles to a dense one.

See the [Low-Rank Updated System Solvers](@ref lowranksolvers) page for the supported
factorizations and the cost breakdown, and the
[Low-Rank Updates of a Factorized Matrix](@ref lowrankupdates) tutorial for a worked
example.

#### Repeated solves of `I - γJ` for varying `γ`

An implicit ODE/DAE solver factorizes `W = I - γJ` (or `J - M/(dt·γ)`) at every step, but
`γ` changes with the step size far more often than `J` does. [`LHLFactorization`](@ref)
reuses a dense reduction of `J` or the scaled or Schur-reduced matrix for `O(n²)` shifts.
The assembled fallback repeats the dense reduction at `O(n³)` per shift. A shift that
nearly cancels a Jacobian diagonal entry can trigger this fallback even for a constant
`Diagonal` mass matrix.

Hand it the system matrix unassembled, as the `SciMLOperators.WOperator` that holds `J` and
`γ` apart, and move the shift with [`update_gamma!`](@ref). The factorization itself lives
in [LHLFactorization.jl](https://github.com/SciML/LHLFactorization.jl).

See the [Repeated Solves of a Shifted System](@ref) tutorial for a worked example, the
accuracy tradeoff, complex shifts, and the limits.

```@docs
LHLFactorization
LinearSolve.lhl_for_newton
LinearSolve.supports_diagonal_mass_matrix
update_gamma!
```

### FastLapackInterface.jl

FastLapackInterface.jl is a package that allows for a lower-level interface to the LAPACK
calls to allow for preallocating workspaces to decrease the overhead of the wrappers.
LinearSolve.jl provides a wrapper to these routines in a way where an initialized solver
has a non-allocating LU factorization. In theory, this post-initialized solve should always
be faster than the Base.LinearAlgebra version. In practice, with the way we wrap the solvers,
we do not see a performance benefit and in fact benchmarks tend to show this inhibits
performance.

!!! note
    
    Using this solver requires adding the package FastLapackInterface.jl, i.e. `using FastLapackInterface`

```@docs
FastLUFactorization
FastQRFactorization
```

### SuiteSparse.jl

!!! note
    
    Using this solver requires adding the package SparseArrays.jl, i.e. `using SparseArrays`

```@docs
KLUFactorization
LinearSolve.KLU.klu
LinearSolve.KLU.klu!
PureKLUFactorization
PureUMFPACKFactorization
SupernodalLUFactorization
UMFPACKFactorization
SparseColumnPivotedQRFactorization
```

!!! note
    
    `PureKLUFactorization` is a pure-Julia KLU (from PureKLU.jl, no SuiteSparse
    dependency) and is the default sparse LU for "less structured" sparsity
    patterns, replacing the SuiteSparse-backed `KLUFactorization` in the default
    polyalgorithm.

!!! note
    
    `SupernodalLUFactorization` is a pure-Julia implementation of the supernodal
    left–right-looking sparse LU method of Schenk & Gärtner (vendored
    self-contained in `src/SupernodalLU`, no binary dependency). It is the
    strongest choice for "more structured" (PDE-mesh-like) sparse systems,
    where it outperforms both `UMFPACKFactorization` and `KLUFactorization`,
    and it is the default for such systems in the polyalgorithm (the
    `UMFPACKFactorization` slot resolves to it).

!!! note
    
    `SparseColumnPivotedQRFactorization` is a pure-Julia, rank-revealing
    column-pivoted sparse QR (from SparseColumnPivotedQR.jl, no SuiteSparse
    dependency). It is the default sparse QR: the polyalgorithm selects it for
    non-square sparse systems and falls back to it from the sparse LU
    (`PureKLUFactorization`/`UMFPACKFactorization`) when the matrix is
    (near-)singular — the sparse, KLU-style analog of using a column-pivoted QR
    for rank-deficient dense systems.

### ParU (SuiteSparse)

!!! note
    
    Using this solver requires loading `ParU_jll` (available on Julia ≥ 1.12):
    ```julia
    import ParU_jll
    using LinearSolve, SparseArrays
    ```

```@docs
ParUFactorization
```

### MUMPS.jl

!!! note

    Using this solver requires loading `MUMPS.jl`, `SparseArrays`, and `MPI`,
    and calling `MPI.Init()` before constructing the solver.

!!! warning

    Call `cleanup_mumps_cache!` explicitly through the extension before
    `MPI.Finalize()`, using the `LinearCache` from an `init`/`solve!` cycle:
    ```julia
    MUMPSExt = Base.get_extension(LinearSolve, :LinearSolveMUMPSExt)
    MUMPSExt.cleanup_mumps_cache!(cache)
    ```

```@docs
MUMPSFactorization
```

### SuperLUDIST.jl

!!! note

    Using this solver requires loading `SuperLUDIST.jl`, `SparseArrays`, and `MPI`,
    and calling `MPI.Init()` before constructing the solver.

```@docs
SuperLUDISTFactorization
```

### CKTSO.jl

!!! note

    Using this solver requires loading `CKTSO.jl` and `SparseArrays`. CKTSO ships as a
    prebuilt library with a license key file and is not redistributable, so `CKTSO.jl`
    does not bundle it: download it from
    [the CKTSO repository](https://github.com/chenxm1986/cktso) and point `CKTSO.jl` at
    your copy with `CKTSO_LIBRARY` or `CKTSO.set_library!`, keeping `cktso.lic` beside
    the library.

CKTSO is written for SPICE-style circuit simulation, where the same sparsity pattern is
refactorized many times with new values, so the cache keeps the symbolic analysis and
reuses it. Assigning a matrix with the same pattern to `cache.A` refactorizes; a different
pattern falls back to a fresh analysis.

```@docs
CKTSOFactorization
```

### HSL.jl

!!! note

    Using these solvers requires loading `HSL.jl` and `SparseArrays`.
    `HSL.jl` requires a manual installation of `HSL_jll.jl`.

```@docs
HSLMA57Factorization
HSLMA97Factorization
```

### Sparspak.jl

!!! note
    
    Using this solver requires adding the package Sparspak.jl, i.e. `using Sparspak`

```@docs
SparspakFactorization
```

### STRUMPACK

!!! note

    Using this solver requires `using SparseArrays` and loading `STRUMPACK_jll` (for example `import STRUMPACK_jll`).

The following convenience keywords map to STRUMPACK runtime options:

- `compression` -> `--sp_compression`
- `rel_tol` -> `--sp_rel_tol`
- `abs_tol` -> `--sp_abs_tol`
- `max_rank` -> `--sp_max_rank`
- `leaf_size` -> `--sp_leaf_size`
- `reordering` -> `--sp_reordering_method`
- `matching` -> `--sp_enable_matching`

You can also pass raw STRUMPACK flags via `options = ["--flag", "value", ...]`.

```@docs
STRUMPACKFactorization
```

### SLATE

`SLATEFactorization` wraps SLATE's LAPACK compatibility API for dense LU solves.

The simplest way to get the library is `using SLATE_jll`, which supplies it on the
platforms it builds for (Linux only, at the time of writing):

```julia
using LinearSolve, SLATE_jll
solve(LinearProblem(A, b), SLATEFactorization())
```

To use a local SLATE build instead, pass it explicitly with
`SLATEFactorization(libpath = "/path/to/libslate_lapack_api.so")` or set
`ENV["SLATE_LAPACK_LIB"]`. Either takes precedence over SLATE_jll, so loading the JLL
for something else will not redirect an explicit choice.

```@docs
SLATEFactorization
slate_isavailable
```

### CliqueTrees.jl

!!! note
    
    Using this solver requires adding the package CliqueTrees.jl, i.e. `using CliqueTrees`

```@docs
CliqueTreesFactorization
```

### [Iterative Refinement](@id iterative_refinement)

`IterativeRefinement` wraps another solver, direct or Krylov, and refines its solution
against the original matrix. With `inner_precision = Float32` the inner solver runs in
`Float32`, while the residual is always computed in the precision of `A`. The mixed
precision factorizations use the same refinement loop through their `refine` keyword.

The `update` keyword selects the refinement algorithm, following Wu, Squillante,
Kalantzis and Horesh ([journal article](https://doi.org/10.1016/j.cam.2025.116746),
[arXiv:2309.07865](https://arxiv.org/abs/2309.07865)):
- `:standard` (default) is classical iterative refinement (Algorithm 1), which adds each
  correction `d` to the solution.
- `:linesearch` is stable iterative refinement (Algorithm 2), which adds `α*d`, with `α`
  chosen to minimize the residual norm. In exact arithmetic it does not raise the
  residual, and it converges when the inner solver's relative error is below about
  `1/cond(A)` (Theorems 3 and 4 of the journal article). It costs one more product with
  `A` per step, and it helps when the inner solver is too inaccurate for classical
  refinement to converge.
- `:multidirection` is stable iterative refinement with multiple directions (Algorithm 3
  of the arXiv version). It keeps the last `directions` corrections (default 5) and
  adds the combination of them that minimizes the residual norm. It can help a Krylov
  inner solver with a capped iteration count, as in the example below.

All three compute the residual in the precision of `A` at every step and reject a step
that does not lower it.

**When to choose `IterativeRefinement`:**
- You want `Float64` accuracy from a `Float32` factorization that has no mixed precision
  version, such as `LUFactorization`.
- You want an iterative solver with a capped iteration count to keep improving the
  solution. Each refinement step restarts it on the current residual.

#### Mixed precision LU

The tolerances default to `√eps`. Lower both `abstol` and `reltol` to refine to full
accuracy.

```julia
using LinearSolve, LinearAlgebra

A = rand(1000, 1000) + 10I
b = rand(1000)
prob = LinearProblem(A, b)

# Factorize in Float32, refine in Float64, about 3e-15
alg = IterativeRefinement(LUFactorization(); inner_precision = Float32)
sol = solve(prob, alg; abstol = 1e-14, reltol = 1e-14)
@show norm(A * sol.u - b) / norm(b)
```

#### Capped Krylov solver

```julia
using LinearSolve, LinearAlgebra, SparseArrays

# 2D Laplacian
n = 100
T = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(2.0, n), 1 => fill(-1.0, n - 1))
A = kron(T, sparse(I, n, n)) + kron(sparse(I, n, n), T)
b = rand(n^2)
prob = LinearProblem(A, b)

# 50 GMRES iterations alone: MaxIters, residual about 0.3
sol = solve(prob, KrylovJL_GMRES(itmax = 50))
@show sol.retcode norm(A * sol.u - b) / norm(b)

# Refined, with the GMRES iterations in Float32: Success, residual about 1e-8
alg = IterativeRefinement(KrylovJL_GMRES(itmax = 50); inner_precision = Float32)
sol = solve(prob, alg)
@show sol.retcode norm(A * sol.u - b) / norm(b) sol.iters

# Combining the last 5 corrections: Success in about half the refinement steps
alg = IterativeRefinement(
    KrylovJL_GMRES(itmax = 50); inner_precision = Float32, update = :multidirection
)
sol = solve(prob, alg)
@show sol.retcode norm(A * sol.u - b) / norm(b) sol.iters
```

#### Inner solvers

`A` must be square and stored as a matrix: matrix-free operators are not supported. With
`inner_precision = Float32`, these inner solvers were checked on dense and sparse test
matrices with `cond(A)` up to `1e4`, and refined to a relative residual of about `1e-13`:

- Dense factorizations: `LUFactorization`, `GenericLUFactorization`,
  `SimpleLUFactorization`, `QRFactorization`, `SVDFactorization`,
  `CholeskyFactorization`, the default solver, `OpenBLASLUFactorization`,
  `AppleAccelerateLUFactorization` and `RFLUFactorization`.
- Sparse factorizations: `CHOLMODFactorization` and `SparspakFactorization`. On a sparse
  matrix, `LUFactorization`, `KLUFactorization`, `UMFPACKFactorization` and
  `QRFactorization` currently fail in `Float32`, with or without the wrapper; use them with
  `inner_precision = nothing`.
- Krylov methods: `KrylovJL_GMRES`, `KrylovJL_FGMRES`, `KrylovJL_BICGSTAB`,
  `KrylovJL_CG`, `KrylovJL_MINRES`, `SimpleGMRES`, and the IterativeSolvers.jl and
  KrylovKit.jl wrappers, on sparse matrices.

A dense symmetric positive definite matrix, with a Float32 Cholesky factorization:

```julia
using LinearSolve, LinearAlgebra

A = rand(500, 500)
A = A' * A + 500I
b = rand(500)

# Success, residual about 2e-15, in 2 refinement steps
alg = IterativeRefinement(CholeskyFactorization(); inner_precision = Float32)
sol = solve(LinearProblem(A, b), alg; abstol = 1e-14, reltol = 1e-14)
```

The 2D Laplacian `prob` of the capped Krylov example, with a sparse Cholesky
factorization and with a capped CG:

```julia
# Float32 CHOLMOD: Success, residual about 1e-13, in 2 refinement steps
alg = IterativeRefinement(CHOLMODFactorization(); inner_precision = Float32)
sol = solve(prob, alg; abstol = 1e-12, reltol = 1e-12)

# 50 CG iterations alone: MaxIters, residual about 1
sol = solve(prob, KrylovJL_CG(itmax = 50))

# Refined, with the CG iterations in Float32: Success, residual about 1e-8, in about 16
# refinement steps
alg = IterativeRefinement(KrylovJL_CG(itmax = 50); inner_precision = Float32)
sol = solve(prob, alg)

# To 1e-12, with more refinement steps allowed: Success in about 26 steps
alg = IterativeRefinement(KrylovJL_CG(itmax = 50); inner_precision = Float32, maxiters = 50)
sol = solve(prob, alg; abstol = 1e-12, reltol = 1e-12)
```

An inner solver keeps its own restrictions: `CholeskyFactorization`,
`CHOLMODFactorization` and the CG methods need a symmetric positive definite `A`.
`NormalCholeskyFactorization` squares `cond(A)`, which leaves too little accuracy in
Float32 to refine from: it stalled at `cond(A) = 1e4`.

A lower inner precision saves time only if the inner solver is much faster in it, which
is may not the case for sparse direct solvers.

```@docs
IterativeRefinement
AbstractIterativeRefinement
```

### Krylov.jl

```@docs
KrylovJL_CG
KrylovJL_MINRES
KrylovJL_GMRES
KrylovJL_FGMRES
KrylovJL_BICGSTAB
KrylovJL_LSMR
KrylovJL_CRAIGMR
KrylovJL_MINARES
KrylovJL
WarmStart
WarmStart.Auto
WarmStart.None
WarmStart.Previous
WarmStart.Hegedus
```

### MKL.jl

```@docs
MKLLUFactorization
MKL32MixedLUFactorization
```

### OpenBLAS

```@docs
OpenBLASLUFactorization
OpenBLAS32MixedLUFactorization
```

### BLIS

!!! note

    Using this solver requires both JLLs that back the extension, i.e.
    `using blis_jll, LAPACK_jll`

```@docs
BLISLUFactorization
```

### AppleAccelerate.jl

!!! note
    
    Using this solver requires a Mac with Apple Accelerate. This should come standard in most "modern" Mac computers.

```@docs
AppleAccelerateLUFactorization
AppleAccelerate32MixedLUFactorization
```

### Metal.jl

!!! note
    
    Using this solver requires adding the package Metal.jl, i.e. `using Metal`. This package is only compatible with Mac M-Series computers with a Metal-compatible GPU.

```@docs
MetalLUFactorization
MetalOffload32MixedLUFactorization
```

### Pardiso.jl

!!! note
    
    Using this solver requires adding the package Pardiso.jl, i.e. `using Pardiso`

```@docs
MKLPardisoFactorize
MKLPardisoIterate
PanuaPardisoFactorize
PanuaPardisoIterate
LinearSolve.PardisoJL
```

### CUDA.jl

Note that `CuArrays` are supported by `GenericFactorization` in the "normal" way.
The following are non-standard GPU factorization routines.

!!! note
    
    Using these solvers requires adding the package CUDA.jl, i.e. `using CUDA`

```@docs
CudaOffloadFactorization
CudaOffloadLUFactorization
CudaOffloadQRFactorization
CUDAOffload32MixedLUFactorization
```

### AMDGPU.jl

The following are GPU factorization routines for AMD GPUs using the ROCm stack.

!!! note
    
    Using these solvers requires adding the package AMDGPU.jl, i.e. `using AMDGPU`

```@docs
AMDGPUOffloadLUFactorization
AMDGPUOffloadQRFactorization
```

### CUSOLVERRF.jl

!!! note
    
    Using this solver requires adding the package CUSOLVERRF.jl, i.e. `using CUSOLVERRF`

```@docs
CUSOLVERRFFactorization
```

### AlgebraicMultigrid.jl

!!! note

    Using this solver requires adding the package AlgebraicMultigrid.jl, i.e.
    `using AlgebraicMultigrid`

```@docs
AlgebraicMultigridJL
```

### AMGCLWrap.jl

!!! note

    Using these solvers requires adding the package AMGCLWrap.jl, i.e.
    `using AMGCLWrap`

[AMGCLWrap.jl](https://github.com/j-fu/AMGCLWrap.jl) wraps
[AMGCL](https://github.com/ddemidov/amgcl), a header-only C++ algebraic multigrid
library, through a pre-instantiated C API shipped as a binary package. It runs on
the CPU (multithreaded via OpenMP) and requires `A` as a `SparseMatrixCSC` or a
`SparseMatrixCSR`. Loading AMGCLWrap provides two LinearSolve algorithms:

  - `AMGSolverAlgorithm(; blocksize = 1, param = nothing, coarsening, relax, solver)`:
    an algebraic-multigrid-preconditioned Krylov solver (BiCGStab by default).
  - `RLXSolverAlgorithm(; blocksize = 1, param = nothing, precond, solver)`: a
    single-level relaxation-preconditioned Krylov solver (incomplete LU by default).

Options are given either through typed keyword arguments (e.g.
`coarsening = AMGCLWrap.RugeStubenCoarsening()`) or as a JSON-style named tuple
via `param`; see the
[AMGCLWrap solver documentation](https://j-fu.github.io/AMGCLWrap.jl/stable/solvers/)
for the full parameter space.

```julia
using LinearSolve, AMGCLWrap, SparseArrays, LinearAlgebra

n = 100  # 2-D finite-difference Laplacian, N = n^2 unknowns
lap1d = spdiagm(-1 => -ones(n - 1), 0 => 2 * ones(n), 1 => -ones(n - 1))
A = kron(I(n), lap1d) + kron(lap1d, I(n))
b = rand(size(A, 1))
prob = LinearProblem(A, b)

sol = solve(prob, AMGSolverAlgorithm())

sol = solve(prob,
    RLXSolverAlgorithm(param = (solver = (type = "bicgstab", tol = 1.0e-10),
        precond = (type = "ilu0",))))
```

AMGCLWrap also provides AMG and relaxation preconditioners for LinearSolve's own
Krylov methods through the `precs` interface; see the
[Preconditioners](@ref prec) page.

### ConjugateGradients.jl

!!! note
    
    Using these solvers requires adding the package ConjugateGradients.jl, i.e. `using ConjugateGradients`

ConjugateGradients.jl solves for real element types in a plain `Vector` only. Use
the Krylov.jl or IterativeSolvers.jl wrappers for complex or other array types.

```@docs
ConjugateGradientsJL_CG
ConjugateGradientsJL_BICGSTAB
ConjugateGradientsJL
```

### IterativeSolvers.jl

!!! note
    
    Using these solvers requires adding the package IterativeSolvers.jl, i.e. `using IterativeSolvers`

```@docs
IterativeSolversJL_CG
IterativeSolversJL_GMRES
IterativeSolversJL_BICGSTAB
IterativeSolversJL_MINRES
IterativeSolversJL_IDRS
IterativeSolversJL
```

### KrylovKit.jl

!!! note
    
    Using these solvers requires adding the package KrylovKit.jl, i.e. `using KrylovKit`

```@docs
KrylovKitJL_CG
KrylovKitJL_GMRES
KrylovKitJL
```

### HYPRE.jl

!!! note
    
    Using HYPRE solvers requires Julia version 1.9 or higher, and that the package HYPRE.jl
    is installed.

!!! note

    Initialize HYPRE before solving:
    ```julia
    using HYPRE
    HYPRE.Init()
    ```

[HYPRE.jl](https://github.com/fredrikekre/HYPRE.jl) is the Julia interface to
[hypre](https://computing.llnl.gov/projects/hypre-scalable-linear-solvers-multigrid-methods).
It targets large sparse linear systems and is especially useful when the solve itself should
run across multiple MPI ranks.

`HYPREAlgorithm` supports two workflows:

- Serial auto-conversion: pass ordinary Julia sparse matrices and vectors and let
  LinearSolve construct `HYPREMatrix` / `HYPREVector` values automatically.
- MPI auto-construction: pass a communicator with `comm = MPI.COMM_WORLD` (or another MPI
  communicator), and LinearSolve will split a plain Julia matrix/vector into contiguous local
  row blocks before constructing distributed HYPRE objects.

For the MPI workflow, `sol.u` is a distributed `HYPREVector` holding the owned local rows on
each rank. Unlike the PETSc `SparseMatrixCSC` MPI path, the full Julia solution is not
replicated back onto every rank automatically.


```@docs
HYPREAlgorithm
```

### PartitionedSolvers.jl

!!! note

    Using this integration requires loading `LinearSolve.jl`, `PartitionedArrays.jl`, and the
    `PartitionedSolvers` subproject:
    ```julia
    using LinearSolve, PartitionedArrays, PartitionedSolvers
    ```

The `PartitionedSolversAlgorithm` extension is intended for
`PSparseMatrix` / `PVector` inputs from `PartitionedArrays.jl`. It delegates solves to the
local `PartitionedSolvers` solver constructors, supports repeated `solve!` reuse through the
cached solver object, and provides a typed `defaultalg` dispatch for square `PSparseMatrix`
problems.

The integration is solver-agnostic: it forwards only the convergence keywords that the chosen
solver constructor accepts, so different PartitionedSolvers solvers can be used directly. The
CG-backed Krylov path is the default,

```julia
using LinearSolve, PartitionedArrays, PartitionedSolvers

alg = PartitionedSolversAlgorithm(PartitionedSolvers.cg)
sol = solve(prob, alg; abstol = 1.0e-10, reltol = 1.0e-10)
```

but other distributed solvers such as the stationary Jacobi iteration work the same way:

```julia
alg = PartitionedSolversAlgorithm(PartitionedSolvers.jacobi)
sol = solve(prob, alg; maxiters = 50)
```

```@docs
PartitionedSolversAlgorithm
```

### Ginkgo.jl

!!! note
    
    Using these solvers requires adding the package Ginkgo.jl, i.e. `using Ginkgo`.
    Ginkgo.jl currently only supports `Float32` element types with `Int32` sparse indices.

```@docs
GinkgoJL
GinkgoJL_CG
GinkgoJL_GMRES
```

### Elemental.jl

!!! note

    Using this solver requires adding the package Elemental.jl, i.e.
    `using Elemental`

```@docs
ElementalJL
```

### PETSc.jl

!!! note

    Using this solver requires loading PETSc.jl, MPI.jl, and SparseMatricesCSR.jl,
    and initialising MPI:
    ```julia
    using PETSc, MPI, SparseMatricesCSR
    MPI.Init()
    ```

[PETSc](https://petsc.org) (Portable, Extensible Toolkit for Scientific Computation) is a
library for the parallel numerical solution of scientific applications.  Its KSP
component provides a comprehensive suite of Krylov iterative solvers paired with a large
selection of preconditioners.

`PETScAlgorithm` wraps PETSc's KSP solvers via [PETSc.jl](https://github.com/JuliaParallel/PETSc.jl)
and exposes the full preconditioner interface.  It works with **dense matrices**,
**`SparseMatrixCSC`**, and **`SparseMatrixCSR`** (from
[SparseMatricesCSR.jl](https://github.com/gridap/SparseMatricesCSR.jl)).

**When to choose PETSc over the pure-Julia Krylov solvers:**
- You want to test a wide variety of Krylov methods and preconditioners without needing to add multiple Julia packages.
- You want direct access to PETSc's Options Database to fine-tune solver behavior at runtime
  without recompiling.
- You want to solve large sparse systems in parallel using MPI, with PETSc handling the communication and load balancing.

#### Solver type

The first positional argument selects the KSP algorithm. Any string accepted by
[`KSPSetType`](https://petsc.org/release/manualpages/KSP/KSPSetType/) can be passed as a `Symbol`.
The most commonly used options are:

| Symbol | Method | Notes |
| :--- | :--- | :--- |
| `:gmres` (default) | GMRES | General non-symmetric systems |
| `:fgmres` | Flexible GMRES | Allows variable preconditioner |
| `:lgmres` | LGMRES | Augmented GMRES, better for restarting |
| `:cg` | Conjugate Gradient | SPD systems only |
| `:fcg` | Flexible CG | CG with variable preconditioner |
| `:minres` | MINRES | Symmetric indefinite systems |
| `:symmlq` | SYMMLQ | Symmetric indefinite systems |
| `:bcgs` | BiCGStab | Non-symmetric, more stable than BiCG |
| `:fbcgs` | Flexible BiCGStab | BiCGStab with variable preconditioner |
| `:bcgsl` | BiCGStab(ℓ) | Stabilised BiCGStab variant |
| `:bicg` | BiConjugate Gradient | Non-symmetric |
| `:cgs` | CGS | Non-symmetric, faster but less stable |
| `:tfqmr` | TFQMR | Transpose-free QMR |
| `:tcqmr` | TCQMR | Transpose-free QMR variant |
| `:cr` | Conjugate Residuals | Symmetric systems |
| `:gcr` | GCR | Generalized CR, flexible preconditioner |
| `:chebyshev` | Chebyshev iteration | Requires eigenvalue bounds; good for smoothing |
| `:richardson` | Richardson iteration | Stationary; mainly used as smoother |
| `:lsqr` | LSQR | Least-squares problems |
| `:cgls` | CGLS | Least-squares problems |
| `:preonly` | Preconditioner only | Use with `:lu` for a direct solve |
| `:none` | No solver | Identity; useful for debugging |

#### Preconditioners

Preconditioners are selected via the `pc_type` keyword. Any string accepted by
[`PCSetType`](https://petsc.org/release/manualpages/PC/PCSetType/) can be passed as a `Symbol`.
The most commonly used options are:

| Symbol | Preconditioner | Notes |
| :--- | :--- | :--- |
| `:none` (default) | No preconditioner | Useful for well-conditioned problems |
| `:jacobi` | Diagonal (Jacobi) scaling | Cheap; good for diagonally dominant systems |
| `:pbjacobi` | Point Block Jacobi | Fixed-size dense blocks along the diagonal |
| `:sor` | SOR / Gauss-Seidel | Successive over-relaxation |
| `:eisenstat` | Eisenstat SSOR | Symmetric SOR; cheaper than a full SSOR sweep |
| `:ilu` | Incomplete LU | General sparse systems |
| `:icc` | Incomplete Cholesky | SPD systems; symmetric analogue of ILU |
| `:lu` | Exact LU (direct) | Use with `:preonly` for a direct solve |
| `:cholesky` | Exact Cholesky (direct) | SPD systems; use with `:preonly` |
| `:bjacobi` | Block Jacobi | Applies an independent ILU/LU solve per block |
| `:asm` | Additive Schwarz | Overlapping domain decomposition |
| `:gasm` | Generalized Additive Schwarz | Multi-level ASM variant |
| `:gamg` | Algebraic Multigrid (GAMG) | No hierarchy needed; good for PDEs |
| `:hypre` | Hypre BoomerAMG | Excellent AMG for large ill-conditioned systems |
| `:kaczmarz` | Kaczmarz | Row-projection smoother |

A separate matrix for building the preconditioner can be supplied via `prec_matrix`:

```julia
PETScAlgorithm(:gmres; prec_matrix = P)
```

#### Matrix format recommendations

PETSc operates internally on 0-based CSR arrays. The recommended matrix format is
**`SparseMatrixCSR{0}`** (from SparseMatricesCSR.jl), which matches PETSc's native layout
exactly:

- **`SparseMatrixCSR{0}`** — *fastest*: zero-copy path on construction; direct `copyto!`
  on value-only updates.
- **`SparseMatrixCSR{1}`** — slightly slower than `{0}` on construction (index shift on
  cold start), same fast value-update path.
- **`SparseMatrixCSC`** — supported, but requires a CSC→CSR permutation and scatter on
  every value update.
- **Dense `Matrix`** — supported via `MatSeqDense`; works out of the box.

```julia
using SparseMatricesCSR, SparseArrays

A_csc = spdiagm(-1 => -ones(n-1), 0 => 2ones(n), 1 => -ones(n-1))

# Recommended: one-liner to build SparseMatrixCSR{0} from a CSC matrix.
# Note: this mutates A_csc's internal storage (colptr/rowvals are shifted in-place).
# Use a copy if you need to keep A_csc usable afterwards.
A = SparseMatrixCSR{0}(transpose(sparse(transpose(A_csc))))
```

#### Basic usage

```julia
using LinearSolve, PETSc, MPI, SparseArrays, LinearAlgebra
MPI.Init()

n = 200
A = sprand(n, n, 0.05); A = A + A' + 20I
b = rand(n)

# Simple one-shot solve with ILU preconditioner
sol = solve(LinearProblem(A, b), PETScAlgorithm(:gmres; pc_type = :ilu))
@show norm(A * sol.u - b) / norm(b)
```

#### Repeated solves (same sparsity pattern, values change)

When the sparsity pattern is fixed across calls,
the KSP is reused and only the matrix values are updated.

```julia
using LinearSolve, PETSc, MPI, SparseArrays, SparseMatricesCSR, LinearAlgebra
import SciMLBase
MPI.Init()

n = 200
A_csc = sprand(n, n, 0.05); A_csc = A_csc + A_csc' + 20I
b = rand(n)

# Convert to SparseMatrixCSR{0} once — getrowptr/getcolval require a CSR matrix
A = SparseMatrixCSR{0}(transpose(sparse(transpose(A_csc))))

cache = SciMLBase.init(LinearProblem(A, b), PETScAlgorithm(:gmres; pc_type = :ilu))
solve!(cache)

# Extract the fixed sparsity structure once (0-based row pointers and column indices)
rowptr0 = copy(SparseMatricesCSR.getrowptr(A))
colval0 = copy(SparseMatricesCSR.getcolval(A))

# Iterate: only nzval changes, sparsity pattern is fixed
for t in 1:10
    new_vals = A.nzval .* (1 + 0.1 * t)   # e.g. time-varying coefficients
    A_new = SparseMatrixCSR{0}(n, n, rowptr0, colval0, new_vals)
    SciMLBase.reinit!(cache; A = A_new, b = rand(n))
    solve!(cache)
end
```

#### Extra PETSc options

Any PETSc Options Database key can be forwarded via `ksp_options`:

```julia
PETScAlgorithm(:gmres;
    pc_type     = :ilu,
    ksp_options = (ksp_monitor = "", ksp_rtol = 1e-12, pc_factor_levels = 2))
```

#### Memory management

PETSc objects live in C-managed memory outside Julia's GC.  Call
`cleanup_petsc_cache!` explicitly when finished to release resources promptly:

```julia
PETScExt = Base.get_extension(LinearSolve, :LinearSolvePETScExt)

cache = SciMLBase.init(prob, PETScAlgorithm(:gmres))
sol = solve!(cache)
PETScExt.cleanup_petsc_cache!(cache) # after the init/solve! cycle
```

A GC finalizer is registered as a safety net, but explicit cleanup is strongly preferred.

#### MPI-parallel solves

`PETScAlgorithm` supports two MPI-parallel workflows:

- **Replicated Julia matrices/vectors**: pass a plain `SparseMatrixCSC` (or dense Julia
  matrix) together with `comm = MPI.COMM_WORLD` or another multi-rank communicator.
  Each rank assembles only its owned row interval into PETSc, PETSc solves the
  distributed system, and the full solution is gathered back into the ordinary Julia
  vector `sol.u` on every rank.
- **PartitionedArrays inputs**: use `PSparseMatrix` and `PVector` from
  [PartitionedArrays.jl](https://github.com/PartitionedArrays/PartitionedArrays.jl). Each MPI rank
  contributes its owned rows; PETSc assembles and solves the global system in parallel,
  and the owned portion of the `PVector` solution is updated on each rank.

For the replicated Julia-matrix/vector workflow, load:

```julia
using LinearSolve, PETSc, MPI, SparseMatricesCSR
MPI.Init()
```

For the PartitionedArrays workflow, load all four trigger packages:

```julia
using LinearSolve, PETSc, MPI
using PartitionedArrays, SparseArrays, SparseMatricesCSR
MPI.Init()
```

!!! note

    Run scripts with `mpiexecjl -n <P> julia --project script.jl`.
    For single-process testing without MPI, use `with_debug()` instead of `with_mpi()`;
    it runs the same code sequentially using `DebugArray` as the backend.

##### Replicated SparseMatrixCSC solve

```julia
using LinearSolve, PETSc, MPI, SparseArrays, SparseMatricesCSR, LinearAlgebra
MPI.Init()

n = 12
A = spdiagm(-1 => -ones(n - 1), 0 => 4.0 .* ones(n), 1 => -ones(n - 1))
b = ones(n)

sol = solve(
    LinearProblem(A, b),
    PETScAlgorithm(:gmres; comm = MPI.COMM_WORLD);
    abstol = 1e-10,
    reltol = 1e-10
)

# sol.u is the full replicated solution on every rank.
@show norm(A * sol.u - b) / norm(b)
```

##### Repeated replicated solves

```julia
using LinearSolve, PETSc, MPI, SparseArrays, SparseMatricesCSR, LinearAlgebra
import SciMLBase

MPI.Init()

n = 12
A = spdiagm(-1 => -ones(n - 1), 0 => 4.0 .* ones(n), 1 => -ones(n - 1))
b = ones(n)

cache = SciMLBase.init(
    LinearProblem(A, b),
    PETScAlgorithm(:gmres; comm = MPI.COMM_WORLD);
    abstol = 1e-10,
    reltol = 1e-10
)
solve!(cache)

for rhs_scale in (2.0, 3.0, 4.0)
    SciMLBase.reinit!(cache; b = rhs_scale .* b)
    solve!(cache)
end

PETScExt = Base.get_extension(LinearSolve, :LinearSolvePETScExt)
PETScExt.cleanup_petsc_cache!(cache)
```

##### Basic parallel solve with PartitionedArrays

```julia
using LinearSolve, PETSc, MPI
using PartitionedArrays, PartitionedArrays: PSparseMatrix, PVector,
    uniform_partition, partition, tuple_of_arrays
using SparseArrays, SparseMatricesCSR
MPI.Init()

# Build a simple diagonal system distributed across all ranks.
# A[i,i] = i,  b[i] = i  →  exact solution u[i] = 1 everywhere.
n = 100
with_mpi() do distribute
    parts = distribute(LinearIndices((MPI.Comm_size(MPI.COMM_WORLD),)))
    row_partition = uniform_partition(parts, n)

    I_v, J_v, V_v = map(row_partition) do rng
        collect(Int, rng), collect(Int, rng), Float64.(rng)
    end |> tuple_of_arrays
    A = psparse(I_v, J_v, V_v, row_partition, row_partition) |> fetch

    b = PVector(map(rng -> Float64.(collect(rng)), row_partition), row_partition)
    u = PVector(map(rng -> zeros(length(rng)), row_partition), row_partition)

    sol = solve(LinearProblem(A, b; u0 = u), PETScAlgorithm(:gmres); abstol = 1e-12)
    # sol.u is a PVector whose owned DOFs contain the solution on each rank.
    # Ghost values are stale after the solve; call consistent!(sol.u) if needed.
end
```

##### Repeated parallel solves (same sparsity pattern, values change)

For `SparseMatrixCSR{0}` local matrices, if the sparsity pattern
is unchanged between `reinit!` calls the KSP is reused and only the matrix values
are updated no reallocation of PETSc objects.

```julia
with_mpi() do distribute
    parts = distribute(LinearIndices((MPI.Comm_size(MPI.COMM_WORLD),)))
    row_partition = uniform_partition(parts, n)

    function build_csr_diag(row_partition, scale)
        csr_part = map(row_partition) do rng
            m = length(rng)
            sp = sparse(1:m, 1:m, scale .* Float64.(collect(rng)), m, m)
            convert(SparseMatrixCSR{0, Float64, Int64}, sp)
        end
        A = PSparseMatrix(csr_part, row_partition, row_partition, true)
        b = PVector(map(rng -> scale .* Float64.(collect(rng)), row_partition), row_partition)
        u = PVector(map(rng -> zeros(length(rng)), row_partition), row_partition)
        A, b, u
    end

    A1, b1, u1 = build_csr_diag(row_partition, 1.0)
    cache = SciMLBase.init(LinearProblem(A1, b1; u0 = u1), PETScAlgorithm(:gmres))
    solve!(cache)

    for scale in [2.0, 3.0, 4.0]
        A_new, b_new, _ = build_csr_diag(row_partition, scale)
        SciMLBase.reinit!(cache; A = A_new, b = b_new)
        solve!(cache)   # KSP reused; only values updated
    end

    PETScExt = Base.get_extension(LinearSolve, :LinearSolvePETScExt)
    PETScExt.cleanup_petsc_cache!(cache)
end
```

!!! note "Ghost synchronisation"

    After the solve, only the **owned** degrees of freedom in `sol.u` are updated.
    Ghost values remain stale.  If subsequent operations (e.g. the next matrix–vector
    product) need ghost values, call:
    ```julia
    PartitionedArrays.consistent!(sol.u)
    ```

#### MPI test coverage

The PETSc MPI suite is verified for both `mpiexecjl -n 2` and `mpiexecjl -n 4`.
Coverage includes:

- replicated `SparseMatrixCSC` ownership and MPI assembly
- replicated `SparseMatrixCSC` distributed solves and repeated `solve!` reuse
- `PSparseMatrix` / `PVector` solves on MPI and DebugArray backends
- explicit PETSc retcode and a posteriori safety-check coverage on the MPI paths

```@docs
PETScAlgorithm
```

### LinearSolvePyAMG.jl

!!! note

    `LinearSolvePyAMG` is a sub-library of LinearSolve.jl. Using these solvers
    requires adding it: `using LinearSolvePyAMG`. The Python
    [PyAMG](https://github.com/pyamg/pyamg) library is installed automatically via
    CondaPkg.jl; no manual Python setup is required.

`PyAMG(; method = :RugeStuben, accel = nothing, kwargs...)` — Algebraic Multigrid
solver. `method` can be `:RugeStuben` (default) or `:SmoothedAggregation`. The optional
`accel` keyword (`"cg"`, `"gmres"`, `"bicgstab"`, …) wraps the AMG cycle in a Krylov
solver. Convenience constructors `PyAMG_RugeStuben` and `PyAMG_SmoothedAggregation`
are also provided.

```@docs
LinearSolvePyAMG.LinearSolvePyAMG
LinearSolvePyAMG.PyAMG
LinearSolvePyAMG.PyAMG_RugeStuben
LinearSolvePyAMG.PyAMG_SmoothedAggregation
```

## Solver Metadata

With a SciMLBase version that provides `alg_spec` and `LinearAlgSpec`, use
`SciMLBase.alg_spec(LUFactorization)` for the LU descriptor. `SciMLBase.alg_spec(KrylovJL)`
returns a tuple of registered variants. Querying a Krylov instance returns its descriptor,
or `nothing` for an unregistered method.

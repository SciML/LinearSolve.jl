# [Iterative Refinement](@id iterative_refinement)

Iterative refinement improves an approximate solution of `A*x = b` by solving for a
correction from the residual `b - A*x`, which is computed in the precision of `A`. The
solver used for the corrections can work in a lower precision such as `Float32`, or be an
iterative solver with a capped iteration count. LinearSolve.jl offers it in two forms: the
`refine` keyword of the mixed precision LU factorizations, and the
[`IterativeRefinement`](@ref) wrapper around another solver.

## Mixed precision LU factorizations

`MKL32MixedLUFactorization`, `OpenBLAS32MixedLUFactorization`,
`AppleAccelerate32MixedLUFactorization`, `RF32MixedLUFactorization`,
`CUDAOffload32MixedLUFactorization` and `MetalOffload32MixedLUFactorization` factorize in
`Float32` and, without refinement, return a solution in the input element type with
`Float32`-level accuracy. The `refine = N` keyword adds up to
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
`refine_update = :linesearch` is stable iterative refinement, the `:linesearch` rule of
the wrapper below. With either rule, a step that does not lower the residual is rejected
and ends refinement.

Like the other LU factorizations, the solve does not check whether refinement reached
working precision. To check the result, pass `residualsafety = true`, as for the other LU
factorizations: the solve then returns `ReturnCode.APosterioriSafetyFailure` when
`‖A*x - b‖` exceeds `abstol + reltol*‖b‖`. Only a solve that computes a fresh
factorization checks the residual; a solve that reuses the factorization for a new `b`
skips the check.

## The `IterativeRefinement` wrapper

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

### Float32 LU inner solver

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

### Capped Krylov solver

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

### Inner solvers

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
may not be the case for sparse direct solvers.

### A new `b` of another size

A cache can solve with a new matrix `b` of another size. Setting `cache.b` gives
`cache.u` a new matrix, zeroed as the initial guess. A view given as `u0` is not
replaced, and `solve!` throws a `DimensionMismatch`; give a view of the new size instead:

```julia
using LinearSolve, LinearAlgebra

A = rand(100, 100) + 10I
alg = IterativeRefinement(LUFactorization())

cache = init(LinearProblem(A, rand(100, 2)), alg)
solve!(cache)
cache.b = rand(100, 3)  # `cache.u` becomes a new 100×3 matrix
sol = solve!(cache)  # size (100, 3), residual about 4e-16
@show size(sol.u) norm(A * sol.u - cache.b) / norm(cache.b)

buf = zeros(100, 5)
cache = init(LinearProblem(A, rand(100, 2); u0 = view(buf, :, 1:2)), alg)
solve!(cache)
cache.b = rand(100, 3)
cache.u = view(buf, :, 1:3)  # a view of the new size
sol = solve!(cache)  # size (100, 3), residual about 4e-16
@show size(sol.u) norm(A * sol.u - cache.b) / norm(cache.b)
```

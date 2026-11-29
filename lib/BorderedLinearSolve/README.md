# BorderedLinearSolve.jl

Solvers for bordered linear systems

```
┌      ┐┌   ┐   ┌   ┐
│ J  b ││ v │ = │ f │
│ c' d ││ σ │   │ g │
└      ┘└   ┘   └   ┘
```

where `J` is `n x n` and the border `b`, `c` is `n x m` with `m` small. Systems of this
shape come up in continuation and bifurcation work, where `J` is the Jacobian of a large
system and the border carries a few extra constraints such as an arclength condition.

Built on [LinearSolve.jl](https://github.com/SciML/LinearSolve.jl), so the inner solves
pick up its full set of algorithms, preconditioners, and GPU support.

## Why not just assemble the matrix

You can form the whole `(n+m) x (n+m)` matrix and solve it, and for a small dense `J`
that is the fastest thing to do (`DirectBLS` does exactly this). It stops being a good
idea when `J` is large:

  - a sparse `J` gains a dense row and column, which the factorization has to carry
  - if `J` is matrix-free there is no matrix to assemble in the first place
  - the assembled matrix changes every outer step, so nothing can be reused

Block elimination instead solves against `J` itself, twice for a width-1 border. Both
solves use the *same* `J`, so one `LinearSolve` cache serves them, and it survives
between continuation steps where `J` changes only slightly. That is what makes
factorization reuse and Krylov subspace reuse available.

## Use

```julia
using BorderedLinearSolve, LinearSolve

prob = BorderedLinearProblem(J, b, c, d, f, g)
sol = solve(prob, BorderingBLS())
sol.v, sol.σ
```

`f` is the state and may be any array. For a 2D problem keep it as a matrix; `b` and
`c` then have the same shape, and the solution comes back in that shape too. Nothing
here asks you to `vec` and `reshape` around the solver.

`J` is only applied and solved against, so it can be a matrix or a matrix-free
operator. For a vector state of length `n`, a matrix or `SciMLOperators` operator `J` must
be `n x n`. On a state of another shape, `J` acts on that shape. A part that does not match
the state or the border width throws a `DimensionMismatch`.

A border wider than 1 is given explicitly as a tuple of states, with `d` an `m x m`
matrix and `g` a vector or tuple of length `m`, or an `m x 1` matrix. Mixed numeric
tuple entries are promoted to a common type:

```julia
prob = BorderedLinearProblem(J, (b1, b2), (c1, c2), d, f, g)
```

The width is taken from that structure rather than inferred from an array's shape,
because a state can itself be a matrix and the two cannot otherwise be told apart.

Pick the inner algorithm the way you would for any `LinearSolve` problem:

```julia
solve(prob, BorderingBLS(KrylovJL_GMRES()))
solve(prob, BorderingBLS(LUFactorization()))
```

When the same `J` is solved against repeatedly, build the cache once and keep it. This
is the case the package is for:

```julia
cache = init(prob, BorderingBLS(LUFactorization()))
sol = solve!(cache)
# a new right-hand side reuses the factorization
reinit!(cache; f = f2, g = g2)
sol = solve!(cache)
# after updating J in place, pass it so the next solve! refactors
J .= J_next
reinit!(cache; J)
sol = solve!(cache)
```

For `BorderingBLS`, pass `J` to `reinit!` after each in-place change. `DirectBLS` reads
the current `J` and border on every solve by default. With
`DirectBLS(; reuse_factorization = true)`, pass changed coefficients (`J`, `b`, `c`,
or `d`) to `reinit!`, including after in-place changes. Assigning `cache.prob = prob`
replaces the whole problem. `BorderingBLS` keeps its factors when the replacement has
the identical `J` and state shape. Use `reinit!(cache; J)` to signal in-place changes
to `J` explicitly.

An update may change the size or shape of the state, but not the type of any part: the
cache is typed for its problem. A tuple border of another length, or a wide border for a
single one, throws an `ArgumentError` and leaves the cache as it was. Call `init` for such a
problem, or give a border whose width will change as a vector of states. With
`DirectBLS(; reuse_factorization = true)`, an update that changes the promoted element
type of the assembled matrix or right-hand side also throws an `ArgumentError` and
requires a new `init`.

A rejected update keeps the existing problem and cached factors. Caller-owned arrays
edited before the update keep their edits until the caller restores them or installs
the changed coefficients with a successful update.

## Algorithms

| | |
|---|---|
| `BorderingBLS(; inner, k, tol)` | block elimination, `k` correction sweeps |
| `DirectBLS(; inner, reuse_factorization)` | assemble `[J b; c' d]` and solve it |

`BorderingBLS` loses accuracy as `J` approaches singular, which is exactly where
continuation spends its time. The `k` correction sweeps recover it, at two extra inner
solves each. On a matrix with a `1e-11` singular value:

```
k = 0   relative error 6.8e-5
k = 3   relative error 1.9e-15
```

The default is `k = 0`; raise it if you are working near a fold.

## GPU

Runs under `CUDA.allowscalar(false)` with a `CuArray` or `CuSparseMatrixCSR` `J`. On a
T4, against a CPU reference, for `n = 200`:

| inner solver | relative error |
|---|---|
| default | 9.3e-16 |
| `LUFactorization` | 7.2e-16 |
| `KrylovJL_GMRES` | 7.0e-10 |
| `KrylovJL_GMRES`, sparse `J` | 1.6e-8 |

For a border wider than 1 the small `m x m` system is solved on the host, since `m` is
small by assumption and a device solve at that size would pivot scalar-wise.

Right-hand sides are copied before being handed to the inner cache. Some backends solve
in place, and on a GPU that was observed to overwrite the caller's `b`, which both
mutates the problem you passed in and corrupts the residual the correction sweeps
depend on.

## Reference

Govaerts, W. "Stable Solvers and Block Elimination for Bordered Systems." SIAM Journal
on Matrix Analysis and Applications 12, no. 3 (1991): 469-83.

## Status

Early. Written in response to
[SciML/LinearSolve.jl#560](https://github.com/SciML/LinearSolve.jl/issues/560). Feedback
on the interface is welcome.

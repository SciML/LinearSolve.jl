<!-- sciml-agents-repo v0.2.1 sha256:939bb938c019 generated, do not edit; see AGENTS.md -->
# Rules for LinearSolve.jl

_Rules for this repository alone, generated from what maintainers said in reviews of agent work here. The whole file is replaced at each update, so do not edit it: to change it, open an issue in this repository._

## Caches and workspaces

- In `init_cacheval` for a sparse factorization, return the shared empty placeholder (`PREALLOCATED_KLU`, `PREALLOCATED_UMFPACK`, `PREALLOCATED_PUREKLU`) instead of building a new factorization object. The default polyalgorithm initializes a cacheval for every candidate, so an algorithm that is not selected (matrix-free and dense cases) must not allocate; the real factorization is built, at the right size, on the first `solve!`.
- Do not read or repopulate `sol.cache`. Since LinearSolve 5.0, `solve` and `solve!` return a `LinearSolution` with `cache === nothing` so the warm path stays allocation-free; code that needs the cache after `solve!` keeps the `LinearCache` it got from `init` (see `test/Core/lightweight_solution.jl`).

## Algorithms and backends

- Keep `GenericLUFactorization` pure Julia and cheap to compile: its back-solve is `_generic_lu_ldiv!`, with no size cutoff and no TriangularSolve or LoopVectorization dependency. The size-aware back-solve (`_smart_lu_ldiv!`) belongs to `LUFactorization`, and TriangularSolve kernels belong to the opt-in RecursiveFactorization extension.
- `KLUFactorization` (SuiteSparse KLU) supports only `Float64` and `ComplexF64` values with `Int64` indices. Do not add `init_cacheval` or solve methods for other element types such as `ComplexF32`; route those to an algorithm that supports them.
- Call the wrapped backend's own solve function (for example `PureUMFPACK.solve(F, cache.b)`) on every supported Julia version. Do not substitute `F \ b` or another code path to quiet a public-API QA check on the LTS; handle the check in the QA configuration instead.
- After calling an external solver (PETSc `KSPSolve` and the like), read the backend's status (for PETSc, `KSPGetConvergedReason`) and map it to the `ReturnCode` passed to `SciMLBase.build_linear_solution`. Use `try`/`finally` only to release backend resources; never `catch` an error and return it as an ordinary solution.

## Failures and messages

- Never point users at another package's internal API in an error message, docstring or docs page (for example, never tell them to call `ForwardDiff.value`). If the only advice you can give is an internal call, leave the error as it is rather than adding a new user-facing check.
- Do not raise the level of an existing `LinearVerbosity` message in the `Standard` or `Minimal` presets. `default_lu_fallback` is `Silent()` there on purpose, because ODE and DAE solvers pass `Minimal` through; users who want it choose a louder preset or set the toggle.
- Test a new or changed message by asserting it is emitted at the intended level through the public call, for example `@test_logs (:warn, r"...") match_mode = :any solve(prob, alg; verbose = ...)`, not only by calling the helper that formats it.

## Tests and CI

- To test which kernel or branch runs, assert the dispatch or the selection predicate directly (`which(...)`, or a split-out predicate such as `_use_naive_lu_ldiv`), not a bitwise difference between floating-point results, which depends on the BLAS and the runner.
- Add tests for a new backend as a group in `test/test_groups.toml` (with its extra dependencies in `test/<Group>/Project.toml`), not as a new workflow file under `.github/workflows/`.
- Guard code and tests that need UMFPACK, CHOLMOD or SPQR with `@static if Base.USE_GPL_LIBS`, so builds without GPL libraries still load and pass.

## Documentation

- A backend that needs setup beyond `using` (MPI, distributed matrices) gets its own focused tutorial under `docs/src/tutorials/`, as `petsc_mpi.md` and `hypre_mpi.md` do, in addition to its solver docstring.

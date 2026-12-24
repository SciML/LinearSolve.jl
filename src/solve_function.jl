"""
    LinearSolveFunction{F} <: AbstractSolveFunction

A flexible wrapper that allows using custom functions as linear solver algorithms.
This provides a way to integrate user-defined solving strategies into the LinearSolve.jl
framework while maintaining compatibility with the caching and interface systems.

## Fields
- `solve_func::F`: A callable that implements the custom linear solving logic

## Function Signature

The wrapped function should have the signature:
```julia
solve_func(A, b, u, p, isfresh, Pl, Pr, cacheval; kwargs...)
```

## Arguments to wrapped function
- `A`: The matrix operator of the linear system  
- `b`: The right-hand side vector
- `u`: Pre-allocated solution vector (can be used as working space)
- `p`: Parameters passed to the solver
- `isfresh`: Boolean indicating if the matrix `A` has changed since last solve
- `Pl`: Left preconditioner operator
- `Pr`: Right preconditioner operator  
- `cacheval`: Algorithm-specific cache storage
- `kwargs...`: Additional keyword arguments

## Returns
The wrapped function should return a solution vector.

## Example

```julia
function my_custom_solver(A, b, u, p, isfresh, Pl, Pr, cacheval; kwargs...)
    # Custom solving logic here
    return A \\ b  # Simple example
end

alg = LinearSolveFunction(my_custom_solver)
sol = solve(prob, alg)
```
"""
struct LinearSolveFunction{F} <: AbstractSolveFunction
    solve_func::F
end

function SciMLBase.solve!(
        cache::LinearCache, alg::LinearSolveFunction,
        args...; kwargs...
    )
    (; A, b, u, p, isfresh, Pl, Pr, cacheval) = cache
    (; solve_func) = alg

    u = solve_func(A, b, u, p, isfresh, Pl, Pr, cacheval; kwargs...)
    return SciMLBase.build_linear_solution(
        alg, u, nothing, nothing;
        retcode = ReturnCode.Success
    )
end

"""
    DirectLdiv!(::Val{cache} = Val(true))

A simple linear solver that directly applies the left-division operator (`\\`)
to solve the linear system. This algorithm calls `ldiv!(u, A, b)` which computes
`u = A \\ b` in-place. It is the default algorithm for operators that already know how
to solve with themselves: `Factorization` objects, `SciMLOperators` with `has_ldiv!`,
and (on Julia 1.11 and later) square `Tridiagonal` and `Bidiagonal` matrices.

## Positional Arguments

  - `::Val{cache}`: `Val(true)` or `Val(false)`, stored as the type parameter
    `DirectLdiv!{cache}`. Defaults to `Val(true)` for every matrix type. With
    `Val(true)`, `init` stores a copy of `A` for the matrix types whose `ldiv!`
    mutates its input, currently `Tridiagonal` and `SymTridiagonal`, and each
    `solve!` refreshes that copy from `cache.A` and factorizes the copy, so `cache.A`
    is preserved. For every other `A`, `Val(true)` and `Val(false)` behave the same:
    `ldiv!(u, A, b)` is called on `cache.A` directly with no copy. With `Val(false)`,
    `Tridiagonal`/`SymTridiagonal` are also passed straight to `ldiv!`, which
    overwrites `cache.A` with its LU factors.

## Usage

```julia
# Default: copies A for the matrix types whose ldiv! mutates it
alg = DirectLdiv!()
sol = solve(prob, alg)

# Explicit control of the copy
alg = DirectLdiv!(Val(true))   # copy for Tridiagonal/SymTridiagonal
alg = DirectLdiv!(Val(false))  # never copy (ldiv! may mutate A)
```

## Notes

- This is essentially a direct wrapper around Julia's built-in `ldiv!` function
- Suitable for cases where the matrix `A` has a natural inverse or factorization
- Performance depends on the specific matrix type and its `ldiv!` implementation
- No preconditioners or advanced numerical techniques are applied
- Best used for small to medium problems or when `A` has special structure
- For `Tridiagonal` and `SymTridiagonal`, `ldiv!` performs in-place LU factorization
  which mutates the matrix. Keep the default `Val(true)` to preserve `cache.A`.
- When the `ldiv!` backend reports a singular matrix, the solve returns
  `ReturnCode.Singular`. A zero pivot of the unpivoted `SymTridiagonal` LDLt returns
  `ReturnCode.Failure`, as `A` can still be invertible.
  With `Val(false)` and a `Tridiagonal` matrix, assign a fresh matrix to `cache.A`
  before retrying, including after `ReturnCode.Singular`. A failed factorization can
  leave the matrix partially overwritten.
- The one-shot `SMatrix` fast path is unchecked. See
  [Solving with StaticArrays](@ref) for its singular-input behavior.
- `solve!(cache; adjoint = true)` solves with `adjoint(cache.A)` directly, as there is
  no factorization to reuse, and reports a failure with the same return codes.
- Only the `Val(...)` positional argument selects the mode; there is no `cache`
  keyword argument.
"""
struct DirectLdiv!{cache} <: AbstractSolveFunction
    function DirectLdiv!(::Val{cache} = Val(true)) where {cache}
        return new{cache}()
    end
end

# `ldiv!` reports a breakdown (e.g. a zero pivot of the `Tridiagonal` LU or the
# `SymTridiagonal` LDLt) by throwing. `_ldiv_status!(u, A, b)` solves `A u = b` and
# returns `nothing`, or the return code for the breakdown and the exception's `info`.
# As for the factorizations, a singular `A` is `ReturnCode.Singular`, while a zero pivot
# of the unpivoted LDLt is `ReturnCode.Failure`: `A` can still be invertible. The `info`
# can be `0` (UMFPACK reports no pivot index). A negative LAPACK status is an illegal
# argument, not a singular matrix, and propagates like any other exception.
function _ldiv_status!(u, A, b)
    try
        ldiv!(u, A, b)
    catch e
        # One test per type, so that `e.info` is read from a concrete type: the caught
        # value is untyped, and reading it through the combined test is a runtime dispatch.
        e isa LinearAlgebra.SingularException && return ReturnCode.Singular, Int(e.info)
        e isa LinearAlgebra.ZeroPivotException && return ReturnCode.Failure, Int(e.info)
        e isa LinearAlgebra.LAPACKException && e.info > 0 &&
            return ReturnCode.Singular, Int(e.info)
        rethrow()
    end
    return nothing
end

# Built-in triangular and small bidiagonal storage skips the handler, which costs about
# as much as a small solve, when the diagonal has no exact zero. A zero still goes through
# the handler, so the status and any `DimensionMismatch` are `ldiv!`'s own.
const _DiagCheckedLdiv{T} = Union{
    Bidiagonal{T, Vector{T}},
    UpperTriangular{T, Matrix{T}}, LowerTriangular{T, Matrix{T}},
    UnitUpperTriangular{T, Matrix{T}}, UnitLowerTriangular{T, Matrix{T}},
}
function _ldiv_status!(
        u::VecOrMat{T}, A::_DiagCheckedLdiv{T}, b::VecOrMat{T}
    ) where {T <: BLASELTYPES}
    # From Julia 1.10 on, LinearAlgebra's `ldiv!` here throws only on a zero diagonal entry.
    _skips_ldiv_handler(A) || return @invoke _ldiv_status!(u::Any, A::Any, b::Any)
    ldiv!(u, A, b)
    return nothing
end

# A bidiagonal solve is linear in the size of `A`, like the scan, which from about 16 rows
# on costs more than the handler.
_skips_ldiv_handler(A::Bidiagonal) = length(A.dv) <= 16 && !any(iszero, A.dv)
_skips_ldiv_handler(::Union{UnitUpperTriangular, UnitLowerTriangular}) = true
function _skips_ldiv_handler(A::Union{UpperTriangular, LowerTriangular})
    P = parent(A)
    @inbounds for i in axes(P, 1)
        iszero(P[i, i]) && return false
    end
    return true
end

function _direct_ldiv!(cache::LinearCache, alg::DirectLdiv!, u, A, b)
    status = _ldiv_status!(u, A, b)
    if status === nothing
        return SciMLBase.build_linear_solution(
            alg, u, nothing, nothing; retcode = ReturnCode.Success
        )
    end
    @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
    return SciMLBase.build_linear_solution(
        alg, u, nothing, nothing; retcode = first(status)
    )
end

# `DirectLdiv!`, chosen directly or through the default solver, solves with `adjoint(A)`.
_is_direct_ldiv(::Any) = false
_is_direct_ldiv(::DirectLdiv!) = true
_is_direct_ldiv(alg::DefaultLinearSolver) = alg.alg === DefaultAlgorithmChoice.DirectLdiv!

# Solve `adjoint(A) u = b`, returning `u` and the `_ldiv_status!` status. `init` copies
# `A` and `b` and allocates `u` as for any other solve, so an `ldiv!` that overwrites its
# matrix, or takes only some array types, works here as it does there.
function _direct_adjoint_solve(A, b)
    work = init(LinearProblem(adjoint(A), b), DirectLdiv!(Val(false)))
    return work.u, _ldiv_status!(work.u, work.A, work.b)
end

# Default solve! for non-caching or matrix types that don't need caching
function SciMLBase.solve!(cache::LinearCache, alg::DirectLdiv!{false}, args...; kwargs...)
    (; A, b, u) = cache
    return _direct_ldiv!(cache, alg, u, A, b)
end

# For caching DirectLdiv! with general matrices, just use regular ldiv!
# (caching is only needed for specific matrix types like Tridiagonal)
function SciMLBase.solve!(cache::LinearCache, alg::DirectLdiv!{true}, args...; kwargs...)
    (; A, b, u) = cache
    return _direct_ldiv!(cache, alg, u, A, b)
end

# Specialized handling for Tridiagonal matrices to avoid mutating cache.A
# ldiv! for Tridiagonal performs in-place LU factorization which would corrupt the cache.
# We cache a copy of the Tridiagonal matrix and use that for the factorization.
# See https://github.com/SciML/LinearSolve.jl/issues/825

function init_cacheval(
        alg::DirectLdiv!{true}, A::Tridiagonal, b, u, Pl, Pr, maxiters::Int,
        abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    # Allocate a copy of the Tridiagonal matrix to use as workspace for ldiv!
    return copy(A)
end

function init_cacheval(
        alg::DirectLdiv!{true}, A::SymTridiagonal, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    # SymTridiagonal also gets mutated by ldiv!, cache a copy
    return copy(A)
end

function SciMLBase.solve!(
        cache::LinearCache{<:Tridiagonal}, alg::DirectLdiv!{true},
        args...; kwargs...
    )
    (; A, b, u, cacheval) = cache
    # Copy current A values into the cached workspace (non-allocating)
    copyto!(cacheval.dl, A.dl)
    copyto!(cacheval.d, A.d)
    copyto!(cacheval.du, A.du)
    # Perform ldiv! on the copy, preserving the original A
    return _direct_ldiv!(cache, alg, u, cacheval, b)
end

function SciMLBase.solve!(
        cache::LinearCache{<:SymTridiagonal}, alg::DirectLdiv!{true},
        args...; kwargs...
    )
    (; A, b, u, cacheval) = cache
    # Copy current A values into the cached workspace (non-allocating)
    copyto!(cacheval.dv, A.dv)
    copyto!(cacheval.ev, A.ev)
    # Perform ldiv! on the copy, preserving the original A
    return _direct_ldiv!(cache, alg, u, cacheval, b)
end

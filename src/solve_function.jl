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

@inline function SciMLBase.solve!(
        cache::LinearCache, alg::LinearSolveFunction,
        args...; kwargs...
    )
    _check_solve_problem_sizes(cache, false)
    return _solve_checked!(cache, alg, args...; kwargs...)
end
_checks_solve_problem_sizes(::LinearSolveFunction) = true

function _solve_checked!(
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
- Only the `Val(...)` positional argument selects the mode; there is no `cache`
  keyword argument.
"""
struct DirectLdiv!{cache} <: AbstractSolveFunction
    function DirectLdiv!(::Val{cache} = Val(true)) where {cache}
        return new{cache}()
    end
end

_checks_solve_problem_sizes(::DirectLdiv!) = true

# Default solve! for non-caching or matrix types that don't need caching
@inline function SciMLBase.solve!(cache::LinearCache, alg::DirectLdiv!{false}, args...; kwargs...)
    _check_solve_problem_sizes(cache, false)
    return _solve_checked!(cache, alg, args...; kwargs...)
end

function _solve_checked!(cache::LinearCache, alg::DirectLdiv!{false}, args...; kwargs...)
    (; A, b, u) = cache
    ldiv!(u, A, b)
    return SciMLBase.build_linear_solution(
        alg, u, nothing, nothing;
        retcode = ReturnCode.Success
    )
end

# For caching DirectLdiv! with general matrices, just use regular ldiv!
# (caching is only needed for specific matrix types like Tridiagonal)
@inline function SciMLBase.solve!(cache::LinearCache, alg::DirectLdiv!{true}, args...; kwargs...)
    _check_solve_problem_sizes(cache, false)
    return _solve_checked!(cache, alg, args...; kwargs...)
end

function _solve_checked!(cache::LinearCache, alg::DirectLdiv!{true}, args...; kwargs...)
    (; A, b, u) = cache
    ldiv!(u, A, b)
    return SciMLBase.build_linear_solution(
        alg, u, nothing, nothing;
        retcode = ReturnCode.Success
    )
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

@inline function SciMLBase.solve!(
        cache::LinearCache{<:Tridiagonal}, alg::DirectLdiv!{true},
        args...; kwargs...
    )
    _check_solve_problem_sizes(cache, false)
    return _solve_checked!(cache, alg, args...; kwargs...)
end

function _solve_checked!(
        cache::LinearCache{<:Tridiagonal}, alg::DirectLdiv!{true},
        args...; kwargs...
    )
    (; A, b, u, cacheval) = cache
    # Copy current A values into the cached workspace (non-allocating)
    copyto!(cacheval.dl, A.dl)
    copyto!(cacheval.d, A.d)
    copyto!(cacheval.du, A.du)
    # Perform ldiv! on the copy, preserving the original A
    ldiv!(u, cacheval, b)
    return SciMLBase.build_linear_solution(
        alg, u, nothing, nothing;
        retcode = ReturnCode.Success
    )
end

@inline function SciMLBase.solve!(
        cache::LinearCache{<:SymTridiagonal}, alg::DirectLdiv!{true},
        args...; kwargs...
    )
    _check_solve_problem_sizes(cache, false)
    return _solve_checked!(cache, alg, args...; kwargs...)
end

function _solve_checked!(
        cache::LinearCache{<:SymTridiagonal}, alg::DirectLdiv!{true},
        args...; kwargs...
    )
    (; A, b, u, cacheval) = cache
    # Copy current A values into the cached workspace (non-allocating)
    copyto!(cacheval.dv, A.dv)
    copyto!(cacheval.ev, A.ev)
    # Perform ldiv! on the copy, preserving the original A
    ldiv!(u, cacheval, b)
    return SciMLBase.build_linear_solution(
        alg, u, nothing, nothing;
        retcode = ReturnCode.Success
    )
end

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
- A singular `A` (a zero pivot or a zero on the diagonal) returns `ReturnCode.Failure`.
  With `Val(false)` and a `Tridiagonal` matrix, assign a fresh matrix to `cache.A`
  before retrying, including after `ReturnCode.Failure`. A failed factorization can
  leave the matrix partially overwritten.
- `solve!(cache; adjoint = true)` solves with `adjoint(cache.A)` directly, as there is
  no factorization to reuse, and also returns `ReturnCode.Failure` when it is singular.
- Only the `Val(...)` positional argument selects the mode; there is no `cache`
  keyword argument.
"""
struct DirectLdiv!{cache} <: AbstractSolveFunction
    function DirectLdiv!(::Val{cache} = Val(true)) where {cache}
        return new{cache}()
    end
end

# `ldiv!` reports a singular `A` (e.g. a zero pivot of the `Tridiagonal` LU or the
# `SymTridiagonal` LDLt) by throwing. `_ldiv_status!(u, A, b)` solves `A u = b` and
# returns `0`, or the index of the zero pivot (the exception's `info`) when `A` is
# singular, so `DirectLdiv!` can return `ReturnCode.Failure` as the LU factorizations
# do. A negative LAPACK status is an illegal argument, not a singular matrix, and
# propagates like any other exception.
function _ldiv_status!(u, A, b)
    try
        ldiv!(u, A, b)
    catch e
        # One test per type, so that `e.info` is read from a concrete type: the caught
        # value is untyped, and reading it through the combined test is a runtime dispatch.
        e isa LinearAlgebra.SingularException && return Int(e.info)
        e isa LinearAlgebra.ZeroPivotException && return Int(e.info)
        e isa LinearAlgebra.LAPACKException && e.info > 0 && return Int(e.info)
        rethrow()
    end
    return 0
end

# `ldiv!(c, A::Bidiagonal, b)` from LinearAlgebra with `return i` in place of the
# `SingularException(i)` for a zero on the diagonal: the same scan and substitution,
# without the exception handler, which costs as much as the whole solve for small
# systems.
function _ldiv_status!(c::AbstractVecOrMat, A::Bidiagonal{<:Number}, b::AbstractVecOrMat)
    require_one_based_indexing(c, A, b)
    N = size(A, 1)
    mb, nb = size(b, 1), size(b, 2)
    if N != mb
        throw(
            DimensionMismatch(
                "the first dimension of the Bidiagonal matrix, $N, does not match the first dimension of the right-hand-side, $mb"
            )
        )
    end
    if size(c, 1) != mb || size(c, 2) != nb
        throw(
            DimensionMismatch("size of result, $(size(c)), does not match the size of b, $(size(b))")
        )
    end
    N == 0 && return 0
    zi = findfirst(iszero, A.dv)
    zi === nothing || return Int(zi)
    dv, ev = A.dv, A.ev
    @inbounds for j in 1:nb
        if A.uplo == 'L' # forward substitution
            c[1, j] = bi1 = dv[1] \ b[1, j]
            for i in 2:N
                c[i, j] = bi1 = dv[i] \ (b[i, j] - ev[i - 1] * bi1)
            end
        else # backward substitution
            c[N, j] = bi1 = dv[N] \ b[N, j]
            for i in (N - 1):-1:1
                c[i, j] = bi1 = dv[i] \ (b[i, j] - ev[i] * bi1)
            end
        end
    end
    return 0
end

@static if VERSION >= v"1.11"
    # `ldiv!(A::Tridiagonal, B)` from LinearAlgebra with `return i` in place of the
    # `SingularException(i)`: the same partial-pivoting elimination, overwriting `A` with
    # the same factors, without the exception handler on the default `Tridiagonal` path.
    function _ldiv_status!(
            u::AbstractVecOrMat, A::Tridiagonal{<:Number}, b::AbstractVecOrMat
        )
        require_one_based_indexing(u, b)
        n = size(A, 1)
        if n != size(b, 1)
            throw(
                DimensionMismatch(
                    "matrix has dimensions ($n,$n) but right hand side has $(size(b, 1)) rows"
                )
            )
        end
        if size(u) != size(b)
            throw(
                DimensionMismatch(
                    "size of result, $(size(u)), does not match the size of b, $(size(b))"
                )
            )
        end
        B = u === b ? u : copyto!(u, b)
        n == 0 && return 0
        nrhs = size(B, 2)
        dl = A.dl
        d = A.d
        du = A.du
        @inbounds begin
            for i in 1:(n - 1)
                # pivot or not?
                if abs(d[i]) >= abs(dl[i])
                    # No interchange
                    iszero(d[i]) && return i
                    fact = dl[i] / d[i]
                    d[i + 1] -= fact * du[i]
                    for j in 1:nrhs
                        B[i + 1, j] -= fact * B[i, j]
                    end
                    i < n - 1 && (dl[i] = 0)
                else
                    # Interchange
                    fact = d[i] / dl[i]
                    d[i] = dl[i]
                    tmp = d[i + 1]
                    d[i + 1] = du[i] - fact * tmp
                    du[i] = tmp
                    if i < n - 1
                        dl[i] = du[i + 1]
                        du[i + 1] = -fact * dl[i]
                    end
                    for j in 1:nrhs
                        temp = B[i, j]
                        B[i, j] = B[i + 1, j]
                        B[i + 1, j] = temp - fact * B[i + 1, j]
                    end
                end
            end
            iszero(d[n]) && return n
            # backward substitution
            for j in 1:nrhs
                B[n, j] /= d[n]
                if n > 1
                    B[n - 1, j] = (B[n - 1, j] - du[n - 1] * B[n, j]) / d[n - 1]
                end
                for i in (n - 2):-1:1
                    B[i, j] = (B[i, j] - du[i] * B[i + 1, j] - dl[i] * B[i + 2, j]) / d[i]
                end
            end
        end
        return 0
    end
end

function _direct_ldiv!(cache::LinearCache, alg::DirectLdiv!, u, A, b)
    if iszero(_ldiv_status!(u, A, b))
        return SciMLBase.build_linear_solution(
            alg, u, nothing, nothing; retcode = ReturnCode.Success
        )
    end
    @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
    return SciMLBase.build_linear_solution(
        alg, u, nothing, nothing; retcode = ReturnCode.Failure
    )
end

# `DirectLdiv!`, chosen directly or through the default solver, solves with `adjoint(A)`.
_is_direct_ldiv(::Any) = false
_is_direct_ldiv(::DirectLdiv!) = true
_is_direct_ldiv(alg::DefaultLinearSolver) = alg.alg === DefaultAlgorithmChoice.DirectLdiv!

# Solve `adjoint(A) u = b` into `u`, returning `_ldiv_status!`'s `0` or zero-pivot index.
_direct_adjoint_ldiv!(u, A, b) = _ldiv_status!(u, _direct_adjoint_operand(A), b)
_direct_adjoint_operand(A) = adjoint(A)
# The `Tridiagonal` solve overwrites its matrix, and the adjoint of a real one shares
# `A`'s vectors, so it gets a fresh copy.
_direct_adjoint_operand(A::Tridiagonal{<:Number}) =
    Tridiagonal(conj.(A.du), conj.(A.d), conj.(A.dl))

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

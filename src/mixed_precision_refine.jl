# Iterative refinement for the mixed-precision LU factorizations (`refine = N`).
#
# Each algorithm keeps its Float32 factorization in `cache.cacheval` and implements
# `_lowprec_solve!`, which solves for a correction with it. `_refine!` does the rest.

"""
    _lowprec_solve!(d, cache, alg, r)

Solve `A*d = r` with the lower-precision factorization stored in `cache.cacheval`,
converting `r` to the lower precision and `d` back. Implemented per algorithm. `d` and `r`
are vectors or matrices of the same shape.
"""
function _lowprec_solve!(d::AbstractVecOrMat, cache, alg, r::AbstractVecOrMat)
    throw(
        ArgumentError(
            "iterative refinement (`refine > 0`) is not implemented for $(typeof(alg))"
        )
    )
end

# Callable that adapts `_lowprec_solve!` to the `correct!(d, r)` form `_refine!` expects
struct LowPrecCorrection{C, A}
    cache::C
    alg::A
end

(c::LowPrecCorrection)(d, r) = _lowprec_solve!(d, c.cache, c.alg, r)

# Refinement work space stored in the cache: the arrays `(r, d, w)` for `_refine!` and
# `‖A‖`, which is computed on first use after each factorization. Empty, so that nothing
# is allocated, when refinement is off.
function _refine_buffers(alg, u)
    alg.refine > 0 || return ()
    return (similar(u), similar(u), similar(u), Ref(real(eltype(u))(NaN)))
end

# Mark the cached `‖A‖` as stale. Called whenever the matrix is refactorized.
_reset_refine_norm!(::Tuple{}) = nothing
_reset_refine_norm!(refine_buffers) = (refine_buffers[4][] = NaN; nothing)

# Frobenius norm for the stopping test. `norm(A)` rescales to avoid overflow, which makes
# it slower than the plain sum, so it is only the fallback for entries large or small
# enough to overflow or underflow that sum.
function _frobenius_norm(A)
    s = sqrt(sum(abs2, A))
    return isfinite(s) && !iszero(s) ? s : norm(A)
end

"""
    _mixed_refine!(u, cache, alg, A, b, refine_buffers) -> Int

Refine `u`, the solution of a mixed-precision LU solve, with up to `alg.refine` steps of
iterative refinement against the matrix `A` in the precision of `u`, and return the number
of steps taken. Does nothing when `alg.refine` is zero. The update rule is
`alg.refine_update`.

Refinement stops once the normwise backward error reaches the working precision,
`‖r‖ ≤ eps(T) * (‖A‖ * ‖u‖ + ‖b‖)`, or when it stops making progress. `‖A‖` (Frobenius) is
computed once per factorization.
"""
function _mixed_refine!(u, cache, alg, A, b, refine_buffers)
    alg.refine > 0 || return 0
    size(A, 1) == size(A, 2) ||
        throw(ArgumentError("iterative refinement requires a square matrix"))
    r, d, w, anorm = refine_buffers
    isnan(anorm[]) && (anorm[] = _frobenius_norm(A))
    tol = eps(real(eltype(u))) * (anorm[] * norm(u) + norm(b))
    info = _refine!(
        LowPrecCorrection(cache, alg), u, A, b, (r, d, w),
        _update_rule(alg.refine_update); maxiters = alg.refine, tol
    )
    return info.iters
end

# The right-hand side as supplied. Writing the solution overwrites `cache.b` when it shares
# storage with `cache.u`, so it is copied first if refinement or the residual check reads it
# afterwards.
function _refine_rhs(cache, alg, check_safety)
    b = cache.b
    (alg.refine > 0 || check_safety) && Base.mightalias(cache.u, b) && return copy(b)
    return b
end

# The solution of a mixed precision solve. With `check_safety`, the residual of the final
# (refined) `u` is checked first, as `residualsafety` does for the other LU factorizations.
# `retcode` is what the solve returns otherwise: the GPU offloads return `Default`, as on
# main.
function _mixed_solution(
        cache, alg, A, iters, check_safety; retcode = ReturnCode.Success, b = cache.b
    )
    if check_safety
        failed = _check_residual_safety(cache, alg, A, cache.u; iters, b)
        failed !== nothing && return failed
    end
    return SciMLBase.build_linear_solution(alg, cache.u, nothing, nothing; retcode, iters)
end

"""
    det_sign(cache)

The sign of the determinant of the bordered matrix at the last `solve!`: `1` or `-1` for
a real matrix, and `det / abs(det)` for a complex one. A zero pivot fails the solve, so
it leaves no sign.

Continuation uses it to keep its direction through a fold. There `det J` changes sign
but the bordered determinant does not. [`BorderingBLS`](@ref) multiplies the sign of
`det J` by that of the Schur complement `d - c'J⁻¹b`, which it already forms.
[`DirectBLS`](@ref) takes the sign of the assembled matrix.

The algorithm must be built with `det_sign = true` and `inner = LUFactorization()`. Each
successful `solve!` then reads the sign from the LU factors before they can change, with
`logabsdet`: one pass over the diagonal of a dense `U`, while a sparse LU copies its
factors out. A cache with no successful `solve!` since it was last built or updated
throws an `ArgumentError`, as does one whose algorithm keeps no sign.
"""
function det_sign(cache::Union{BorderedCache, DirectCache})
    cache.alg.det_sign || throw(
        ArgumentError(
            "det_sign needs an algorithm built with det_sign = true, " *
                "such as BorderingBLS(; inner = LUFactorization(), det_sign = true)"
        )
    )
    determinant_sign = cache.determinant_sign
    isnothing(determinant_sign) && throw(
        ArgumentError("det_sign needs a successful solve! since the cache was last built or updated")
    )
    return determinant_sign
end

# Only an LU factors the matrix itself. A normal-equation solver keeps factors of `A'A`,
# whose determinant is never negative.
function _check_signing(alg)
    !alg.det_sign || alg.inner isa LUFactorization || throw(
        ArgumentError(
            "det_sign = true needs inner = LUFactorization(), whose factors give the determinant, " *
                "but this algorithm has inner = $(alg.inner)"
        )
    )
    return nothing
end

_lu_sign(inner) = _factorization_sign(inner.cacheval)

function _factorization_sign(F)
    if hasproperty(F, :facts)
        facts = getproperty(F, :facts)
        if facts isa AbstractVector{<:LinearAlgebra.Factorization}
            return prod(_factorization_sign, facts)
        end
    end
    return last(logabsdet(F))
end

function _factorization_sign(F::LinearAlgebra.LU{T}) where {T}
    diagonal_sign = prod(sign, diag(F.factors))
    swaps = count(F.ipiv .!= eachindex(F.ipiv))
    return (isodd(swaps) ? -one(real(T)) : one(real(T))) * diagonal_sign
end

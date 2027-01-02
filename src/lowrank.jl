"""
    LowRankUpdatedMatrix(A, U, V; C = I)

The matrix ``A + U C V^{*}``, held in that form rather than assembled.

This is a problem-side type: pass it as the matrix of a `LinearProblem` and solve with a
factorization that suits `A`. The solve factorizes `A` once and applies the Woodbury
identity

```math
(A + U C V^{*})^{-1} = A^{-1} - A^{-1} U (C^{-1} + V^{*} A^{-1} U)^{-1} V^{*} A^{-1}
```

so a low-rank change costs a `k * k` factorization rather than a fresh one of the whole
matrix, where `k` is the rank of the update. It matters most when `A` factorizes cheaply
and the update does not preserve that structure: a dense rank-1 update to a sparse `A`
would otherwise assemble to a dense matrix.

`U` is `n * k` and `V` is `n * k`, with `C` a `k * k` middle factor defaulting to `I`,
which gives the Sherman-Morrison form ``A + U V^{*}``. A vector `U` or `V` is treated as a
rank-1 update.

```julia
A = spdiagm(-1 => -ones(n - 1), 0 => 4ones(n), 1 => -ones(n - 1))
u = rand(n)
v = rand(n)
sol = solve(LinearProblem(LowRankUpdatedMatrix(A, u, v), b))
```

!!! note

    The identity needs `A` and the capacitance matrix ``C^{-1} + V^{*} A^{-1} U`` to be
    nonsingular. An update that makes the whole matrix singular surfaces as a singular
    capacitance matrix, and the solve reports failure rather than returning a wrong answer.
"""
struct LowRankUpdatedMatrix{T, TA, TU, TV, TC} <: AbstractMatrix{T}
    A::TA
    U::TU
    V::TV
    C::TC
end

# `U` and `V` are kept as matrices so the capacitance system is always `k * k`.
_lowrank_factor(M::AbstractMatrix) = M
_lowrank_factor(v::AbstractVector) = reshape(v, length(v), 1)

function LowRankUpdatedMatrix(A, U, V; C = I)
    Um = _lowrank_factor(U)
    Vm = _lowrank_factor(V)
    size(Um, 1) == size(A, 1) ||
        throw(DimensionMismatch("`U` has $(size(Um, 1)) rows, `A` has $(size(A, 1))"))
    size(Vm, 1) == size(A, 2) ||
        throw(DimensionMismatch("`V` has $(size(Vm, 1)) rows, `A` has $(size(A, 2)) columns"))
    size(Um, 2) == size(Vm, 2) ||
        throw(DimensionMismatch("`U` and `V` disagree on the rank of the update"))
    T = promote_type(eltype(A), eltype(Um), eltype(Vm), C === I ? Bool : eltype(C))
    return LowRankUpdatedMatrix{T, typeof(A), typeof(Um), typeof(Vm), typeof(C)}(
        A, Um, Vm, C
    )
end

Base.size(M::LowRankUpdatedMatrix) = size(M.A)
Base.size(M::LowRankUpdatedMatrix, i::Integer) = size(M.A, i)

function Base.getindex(M::LowRankUpdatedMatrix, i::Integer, j::Integer)
    upd = M.C === I ? dot(view(M.U, i, :), view(M.V, j, :)) :
        dot(view(M.U, i, :), M.C * view(M.V, j, :))
    return M.A[i, j] + upd
end

# Without this, `copy` falls through to `Base.copymutable`, which materializes the wrapper
# elementwise through `getindex` into a dense `Matrix`. `__init` copies the matrix unless
# the caller aliases it, so the fallback would assemble the very sum this type exists to
# avoid, and the solve would never reach the Woodbury path.
function Base.copy(M::LowRankUpdatedMatrix)
    return LowRankUpdatedMatrix(copy(M.A), copy(M.U), copy(M.V); C = M.C)
end

function LinearAlgebra.mul!(y::AbstractVector, M::LowRankUpdatedMatrix, x::AbstractVector)
    mul!(y, M.A, x)
    Vx = M.V' * x
    return mul!(y, M.U, M.C === I ? Vx : M.C * Vx, true, true)
end

"""
    LowRankUpdatedCache

The factorization of the base matrix, `A \\ U`, and the factorized capacitance matrix
`C^{-1} + V^{*} A^{-1} U`.
"""
mutable struct LowRankUpdatedCache{F, TAiU, TCap}
    fact::F
    AiU::TAiU
    capfact::TCap
end

_lowrank_capacitance(C, VAiU) = lu((C === I ? VAiU + I : inv(C) + VAiU); check = false)

# Dispatching on the matrix with a general algorithm would be ambiguous against every
# `solve!` that dispatches on a specific algorithm with a general matrix, so the supported
# factorizations are enumerated instead. Each method is then strictly more specific.
#
# The correction reaches the base factorization through `do_factorization`, so only the
# algorithms that implement it can appear here. `GenericLUFactorization`,
# `UMFPACKFactorization` and `KLUFactorization` route through their own `solve!` instead and
# would throw a `MethodError`, so they are left out rather than advertised and broken. A
# sparse `A` is still covered: `LUFactorization` dispatches `lu` to UMFPACK for it.
const _LOWRANK_ALGS = (
    LUFactorization, QRFactorization, CholeskyFactorization,
    SVDFactorization, BunchKaufmanFactorization,
)

for Alg in _LOWRANK_ALGS
    @eval function init_cacheval(
            alg::$Alg, M::LowRankUpdatedMatrix, b, u, Pl, Pr, maxiters::Int,
            abstol, reltol, verbose::Union{LinearVerbosity, Bool},
            assumptions::OperatorAssumptions
        )
        # Instances rather than real work, so `cacheval` is typed as `solve!` stores it.
        inner = init_cacheval(
            alg, M.A, b, u, Pl, Pr, maxiters, abstol, reltol, verbose, assumptions
        )
        T = eltype(u)
        k = size(M.U, 2)
        return LowRankUpdatedCache(
            inner, similar(M.U, T, size(M.U, 1), k), lu(Matrix{T}(I, k, k); check = false)
        )
    end

    @eval function SciMLBase.solve!(
            cache::LinearCache{<:LowRankUpdatedMatrix}, alg::$Alg; kwargs...
        )
        return _lowrank_solve!(cache, alg)
    end
end

function _lowrank_solve!(cache::LinearCache{<:LowRankUpdatedMatrix}, alg)
    M = cache.A
    if cache.isfresh
        # `do_factorization` may consume its argument, and the correction needs `A` only
        # through the factorization, so hand it a copy unless the caller allows otherwise.
        A = cache.alias_A ? M.A : copy(M.A)
        fact = do_factorization(alg, A, cache.b, cache.u)
        if _notsuccessful(fact)
            # Woodbury needs an invertible base matrix even if the updated operator is invertible.
            @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
            return SciMLBase.build_linear_solution(
                alg, cache.u, nothing, cache; retcode = ReturnCode.Failure
            )
        end
        AiU = fact \ Matrix(M.U)
        cache.cacheval = LowRankUpdatedCache(
            fact, AiU, _lowrank_capacitance(M.C, M.V' * AiU)
        )
        cache.isfresh = false
    end

    cacheval = cache.cacheval
    if !issuccess(cacheval.capfact)
        # `A` factorized, so the update itself is what made the system singular.
        @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
        return SciMLBase.build_linear_solution(
            alg, cache.u, nothing, cache; retcode = ReturnCode.Singular
        )
    end

    y = cacheval.fact \ cache.b
    cache.u .= y .- cacheval.AiU * (cacheval.capfact \ (M.V' * y))
    return SciMLBase.build_linear_solution(
        alg, cache.u, nothing, cache; retcode = ReturnCode.Success
    )
end

function _lowrank_with_update(
        M::LowRankUpdatedMatrix{T, TA, TU, TV, TC}, U, V, C
    ) where {T, TA, TU, TV, TC}
    built = LowRankUpdatedMatrix(M.A, U, V; C = C)
    built isa LowRankUpdatedMatrix{T, TA, TU, TV, TC} && return built
    try
        Um = built.U isa TU ? built.U : convert(TU, built.U)
        Vm = built.V isa TV ? built.V : convert(TV, built.V)
        CC = built.C isa TC ? built.C : convert(TC, built.C)
        return LowRankUpdatedMatrix{T, TA, TU, TV, TC}(M.A, Um, Vm, CC)
    catch err
        err isa MethodError || err isa TypeError || err isa ArgumentError ||
            err isa InexactError || rethrow()
        throw(
            ArgumentError(
                lazy"`update_lowrank!` cannot store `U`, `V`, or `C` of type ($(typeof(built.U)), $(typeof(built.V)), $(typeof(built.C))) in a cache whose wrapper is $(typeof(M))"
            )
        )
    end
end

# `copy` of a view is a dense array, which the cached wrapper type cannot hold.
function _owned_copy(X)
    Y = copy(X)
    return typeof(Y) === typeof(X) ? Y : deepcopy(X)
end

"""
    update_lowrank!(cache::LinearCache, U, V; C = I) -> cache

Replace the update of a cache whose `A` is a [`LowRankUpdatedMatrix`](@ref) and
keep the factorization of the base matrix. Only `A \\ U` and the `k × k`
capacitance factorization are recomputed.

Assigning a new `LowRankUpdatedMatrix` to `cache.A` marks the cache fresh, so the
next `solve!` refactorizes the base matrix even when that matrix is the same
object. Call this function when only `U`, `V`, or `C` changed.

`U`, `V`, and `C` have to fit the wrapper type already stored on the cache. A
cache built with the default `C = I` cannot take a matrix `C` here; assign a new
`cache.A` in that case.

```julia
cache = init(LinearProblem(LowRankUpdatedMatrix(A, u, v), b), LUFactorization())
solve!(cache)
update_lowrank!(cache, u2, v2)
sol = solve!(cache)
```
"""
function update_lowrank!(cache::LinearCache, U, V; C = I)
    M = cache.A
    M isa LowRankUpdatedMatrix || throw(
        ArgumentError(
            lazy"`update_lowrank!` needs the cache's `A` to be a `LowRankUpdatedMatrix`, got $(typeof(M))"
        )
    )
    Mnew = _lowrank_with_update(M, U, V, C)
    if !cache.alias_A
        Ccopy = Mnew.C === I ? I : _owned_copy(Mnew.C)
        Mnew = _lowrank_with_update(M, _owned_copy(Mnew.U), _owned_copy(Mnew.V), Ccopy)
    end
    cv = cache.cacheval
    if cache.isfresh || !(cv isa LowRankUpdatedCache) || _notsuccessful(cv.fact)
        setfield!(cache, :A, Mnew)
        setfield!(cache, :isfresh, true)
        setfield!(cache, :precsisfresh, true)
        return cache
    end

    AiU = cv.fact \ Matrix(Mnew.U)
    cvnew = LowRankUpdatedCache(cv.fact, AiU, _lowrank_capacitance(Mnew.C, Mnew.V' * AiU))
    FT = fieldtype(typeof(cache), :cacheval)
    cvnew isa FT || (cvnew = convert(FT, cvnew))
    setfield!(cache, :A, Mnew)
    setfield!(cache, :cacheval, cvnew)
    return cache
end

# The update is dense even when `A` is not, so a factorization of `A` plus the identity
# beats anything that would assemble the sum.
defaultalg(::LowRankUpdatedMatrix, b, ::OperatorAssumptions{Bool}) = LUFactorization()

module LinearSolveMooncakeExt

using Mooncake: Mooncake, @from_chainrules, MinimalCtx, ReverseMode, NoRData,
    @is_primitive, primal, zero_fcodual, CoDual, rdata, fdata
using LinearSolve: LinearSolve, SciMLLinearSolveAlgorithm, init, solve!, LinearProblem,
    LinearCache, LinearSolveAdjoint,
    OperatorAssumptions, defaultalg, solve
using SciMLBase: SciMLBase
using LinearAlgebra: I, QRPivoted, UpperTriangular, ldiv!, qr

@from_chainrules MinimalCtx Tuple{typeof(SciMLBase.solve), LinearProblem, Nothing} true ReverseMode
@from_chainrules MinimalCtx Tuple{
    typeof(SciMLBase.solve), LinearProblem, SciMLLinearSolveAlgorithm,
} true ReverseMode
@from_chainrules MinimalCtx Tuple{
    Type{<:LinearProblem}, AbstractMatrix, AbstractVector, SciMLBase.NullParameters,
} true ReverseMode

function Mooncake.increment_and_get_rdata!(f, r::NoRData, t::LinearProblem)
    f.data.A .+= t.A
    f.data.b .+= t.b

    return NoRData()
end

function Mooncake.increment_and_get_rdata!(f, r::NoRData, t::LinearCache)
    f.fields.A .+= t.A
    f.fields.b .+= t.b
    f.fields.u .+= t.u

    return NoRData()
end

# rrules for LinearCache
@from_chainrules MinimalCtx Tuple{typeof(init), LinearProblem, SciMLLinearSolveAlgorithm} true ReverseMode
@from_chainrules MinimalCtx Tuple{typeof(init), LinearProblem, Nothing} true ReverseMode

# Use the forward factorization, including its pivot order and the rank used
# by ldiv!. The generic (non-BLAS) QR solve does not truncate.
_qr_snapshot(F) = nothing
function _qr_snapshot(F::QRPivoted{T, <:StridedMatrix}) where {T <: Union{Float32, Float64, ComplexF32, ComplexF64}}
    m, n = size(F)
    _, r = ldiv!(F, zeros(T, max(m, n), 1), min(m, n) * eps(real(T)))
    r == m == n && return nothing
    return deepcopy(F), r
end

_scale(x::Real, k) = ldexp(x, k)
_scale(x::Complex, k) = complex(ldexp(real(x), k), ldexp(imag(x), k))

"""
Pull back a column-pivoted QR solve with locally fixed rank and permutation.
In pivot order, write `A = Q R`, `U = Q[:, 1:r]`, and `B = U' A`. The output is
the minimum-norm solution of `B x = U' b`. Only the first r columns move U:
its normal variation is `(I - U U') dA[:, 1:r] / R₁₁`. Rotations within U
cancel between the two sides of the reduced solve.
"""
function _qr_pullback(snapshot, b, x, g)
    F, r = snapshot
    m, n = size(F)
    T = eltype(F)
    r == 0 && return zeros(T, m, n), zero(b)
    p = F.p
    # Normalize each input by a power of two. Forming two inverse factors
    # before multiplying by the residual can otherwise overflow or underflow.
    R = F.R
    ea = last(frexp(abs(R[1, 1])))
    eb = last(frexp(maximum(abs, b)))
    eg = last(frexp(maximum(abs, g)))
    R = _scale.(R, -ea)
    z = F.Q' * _scale.(b, -eb)
    # Keep one column per right-hand side. Matrix products below sum the
    # contributions to dA, while db retains each individual column.
    xp = _scale.(x[p, :], ea - eb)
    gp = _scale.(g[p, :], -eg)

    # B' = V C. Differentiate the full-row-rank minimum-norm solve.
    G = qr(R[1:r, :]')
    V = G.Q * Matrix{T}(I, n, r)
    C = UpperTriangular(G.R)
    y = C \ (V' * gp)
    dB = -y * xp'
    if r < n
        dB += (C \ (V' * xp)) * (gp - V * (V' * gp))'
    end

    # In Q coordinates the trailing rows of b*y' + A*dB' are the
    # cotangent of the retained basis. Scatter it only to the pivot columns.
    dR = zeros(T, m, n)
    dR[1:r, :] = dB
    tail = z[(r + 1):m, :] * y'
    k = size(R, 1)
    if k > r
        tail[1:(k - r), :] += R[(r + 1):k, :] * dB'
    end
    dR[(r + 1):m, 1:r] = tail / UpperTriangular(R[1:r, 1:r])'
    dA = similar(dR)
    dA[:, p] = _scale.(F.Q * dR, eb + eg - 2ea)
    db = F.Q * vcat(y, zeros(T, m - r, size(y, 2)))
    return dA, reshape(_scale.(db, eg - ea), size(b))
end

# rrules for solve!
@is_primitive MinimalCtx Tuple{typeof(SciMLBase.solve!), LinearCache, SciMLLinearSolveAlgorithm, Vararg}
@is_primitive MinimalCtx Tuple{typeof(SciMLBase.solve!), LinearCache, Nothing, Vararg}

function Mooncake.rrule!!(sig::CoDual{typeof(SciMLBase.solve!)}, _cache::CoDual{<:LinearSolve.LinearCache}, _alg::CoDual{Nothing}, args::Vararg{Any, N}; kwargs...) where {N}
    cache = primal(_cache)
    assump = OperatorAssumptions()
    _alg.x = defaultalg(cache.A, cache.b, assump)
    return Mooncake.rrule!!(sig, _cache, _alg, args...; kwargs...)
end

function Mooncake.rrule!!(
        ::CoDual{typeof(SciMLBase.solve!)}, _cache::CoDual{<:LinearSolve.LinearCache}, _alg::CoDual{<:SciMLLinearSolveAlgorithm}, args::Vararg{Any, N}; alias_A = zero_fcodual(
            LinearSolve.default_alias_A(
                _alg.x, _cache.x.A, _cache.x.b
            )
        ), kwargs...
    ) where {N}

    cache = primal(_cache)
    alg = primal(_alg)

    (; A, b, sensealg) = cache
    A_orig = copy(A)
    b_orig = copy(b)

    @assert sensealg isa LinearSolveAdjoint "Currently only `LinearSolveAdjoint` is supported for adjoint sensitivity analysis."

    A_ = nothing
    if sensealg.linsolve === missing
        can_reuse_factorization = LinearSolve._can_reuse_cache_factorization(
            alg, cache.cacheval
        )
        if !(
                can_reuse_factorization || alg isa LinearSolve.AbstractKrylovSubspaceMethod ||
                    alg isa LinearSolve.DefaultLinearSolver
            )
            A_ = alg isa LinearSolve.AbstractFactorization ? deepcopy(A) :
                alias_A ? deepcopy(A) : A
        end
    else
        A_ = deepcopy(A)
    end

    sol = zero_fcodual(solve!(cache))
    # A later right-hand side can trigger QR even if this solve used LU.
    fell_back = cache.cacheval isa LinearSolve.DefaultLinearSolverInit &&
        cache.cacheval.fell_back_to_qr && !cache.isfresh
    # The pivoted factors also describe the matrix when a previous solve
    # outside AD left factor storage in cache.A.
    snapshot = if fell_back && sensealg.linsolve === missing && A isa StridedMatrix
        _qr_snapshot(cache.cacheval.QRFactorizationPivoted)
    end
    # Keep the forward solution for the pullback, so it need not re-factorise and
    # re-solve the system to recover it (`cache.u` may be overwritten by later solves).
    u_fwd = copy(sol.x.u)
    # Restoring a copy is not a coefficient update. The public setter would
    # invalidate the factors and clear the QR fallback flag.
    setfield!(cache, :A, convert(fieldtype(typeof(cache), :A), A_orig))
    cache.b = b_orig

    function solve!_adjoint(::NoRData)
        ∂∅ = NoRData()
        ∂u = sol.dx.data.u
        # Only a direct read of `cache.u` puts a cotangent on it; `sol.u` has its own.
        if !iszero(fdata(_cache.dx).fields.u)
            error("Adjoint case currently not handled. Instead of using `solve!(cache); s1 = copy(cache.u) ...`, use `sol = solve!(cache); s1 = copy(sol.u)`.")
        end
        if iszero(∂u)
            return (∂∅, rdata(_cache.dx), ∂∅, ntuple(_ -> ∂∅, length(args))...)
        end

        if snapshot !== nothing
            dA, db = _qr_pullback(snapshot, b_orig, u_fwd, ∂u)
            fdata(_cache.dx).fields.A .+= dA
            fdata(_cache.dx).fields.b .+= db
            return (∂∅, rdata(_cache.dx), ∂∅, ntuple(_ -> ∂∅, length(args))...)
        end

        if sensealg.linsolve === missing
            # Same route as `solve!(cache; adjoint = true)`. `A_` is the copy preserved
            # above when the factorization may have overwritten `cache.A`.
            λ = LinearSolve._adjoint_solve(
                cache, ∂u, A_ === nothing ? cache.A : A_; fell_back_to_qr = fell_back
            )
        else
            adj_Pl, adj_Pr = LinearSolve._adjoint_precs(
                sensealg.linsolve, sensealg, cache.Pl, cache.Pr
            )
            invprob = LinearProblem(adjoint(A_), ∂u) # We cached `A`
            λ = solve(
                invprob, sensealg.linsolve; cache.abstol, cache.reltol, cache.verbose,
                Pl = adj_Pl, Pr = adj_Pr
            ).u
        end

        tu = adjoint(u_fwd)
        ∂A = .-(λ .* tu)
        ∂b = λ

        fdata(_cache.dx).fields.A .+= ∂A
        fdata(_cache.dx).fields.b .+= ∂b

        # rdata for cache is a struct with NoRdata field values
        return (∂∅, rdata(_cache.dx), ∂∅, ntuple(_ -> ∂∅, length(args))...)
    end

    return sol, solve!_adjoint
end

end

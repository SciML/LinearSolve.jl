"""
    LinearSolve.supports_diagonal_mass_matrix(alg::LHLFactorization)

Whether the solver can reuse a reduction for a `WOperator` with a `Diagonal`
mass matrix, including index-1 systems with algebraic rows.
"""
supports_diagonal_mass_matrix(::LHLFactorization) = true

struct LHLSchur{T, M}
    d::Vector{Int}
    a::Vector{Int}
    aa::Union{Diagonal{T, Vector{T}}, LU{T, Matrix{T}, Vector{BlasInt}}}
    da::M
    ad::M
    rhs_d::Vector{T}
    rhs_a::Vector{T}
end

mutable struct LHLDiagonalCache{WS, J, T, M}
    ws::WS
    jac::Union{Nothing, J}
    mass::Vector{T}
    schur::Union{Nothing, LHLSchur{T, M}}
    residual::Vector{T}
    scaled::Bool
    assembled::Bool
    gamma::T
    pattern::Tuple{Vector{Int}, Vector{Int}}
end

# The assembled fallback can be complex even for a real Jacobian.
function _lhl_matrix(J, T)
    if issparsematrixcsc(J)
        csc = make_SparseMatrixCSC(J)
        return convert(SparseArrays.SparseMatrixCSC{T, eltype(csc.rowval)}, csc)
    end
    return convert(Matrix{T}, J)
end

function _lhl_diagonal_cache(original, A, u, alg)
    T = promote_type(eltype(original), eltype(A), eltype(u))
    J = _lhl_matrix(original, T)
    ws = _lhl_workspace(J, T, alg)
    n = size(J, 1)
    pattern = issparsematrixcsc(J) ? (copy(J.colptr), copy(J.rowval)) : (Int[], Int[])
    return LHLDiagonalCache{typeof(ws), typeof(original), T, typeof(J)}(
        ws, nothing, zeros(T, n), nothing, zeros(T, n), false, false, zero(T), pattern
    )
end

# Eliminate Jaa once per Jacobian: xa = Jaa \ rhs_a - (Jaa \ Jad) * xd.
# The same factors act on every right-hand side and refinement correction.
function _lhl_schur(J, mass)
    T = eltype(J)
    a = findall(iszero, mass)
    d = findall(!iszero, mass)
    aa = J[a, a]
    da = J[d, a]
    ad = J[a, d]
    # Tiny algebraic pivots relative to either coupling cause cancellation
    # when recovering xa, even if the full shifted matrix is well-conditioned.
    tol = sqrt(eps(real(T))) * max(maximum(abs, aa), maximum(abs, da), maximum(abs, ad))
    if LinearAlgebra.isdiag(aa)
        F = Diagonal(Vector(LinearAlgebra.diag(aa)))
        minimum(abs, F.diag) > tol || return nothing
        ldiv!(F, ad)
    else
        # Unit pivots alone cannot exclude large inverse growth. Estimate
        # 1 / norm(inv(aa), Inf) using the existing factors.
        A = Matrix(aa)
        anorm = LinearAlgebra.opnorm(A, Inf)
        F = lu!(A; check = false)
        issuccess(F) || return nothing
        strength = if T <: LinearAlgebra.BlasFloat
            anorm * LAPACK.gecon!('I', F.factors, anorm)
        else
            inv(LinearAlgebra.opnorm(inv(F), Inf))
        end
        strength > tol || return nothing
        ad = convert(typeof(ad), F \ Matrix(ad))
    end
    S = J[d, d] - da * ad
    _lhl_safe_scaling(mass[d]) || return nothing
    ldiv!(Diagonal(mass[d]), S)
    plan = LHLSchur{T, typeof(da)}(
        d, a, F, da, ad, zeros(T, length(d)), zeros(T, length(a))
    )
    return S, plan
end

function _lhl_safe_scaling(m)
    lo, hi = extrema(abs, m)
    return lo > sqrt(eps(real(eltype(m)))) * hi && isfinite(inv(lo))
end

function _lhl_sync!(c::LHLDiagonalCache, A, alg, isfresh)
    original = _lhl_jacobian(A)
    m = A.mass_matrix.diag
    fresh = c.jac !== original || jacobian_stale(A)
    changed = fresh || c.mass != m
    nold = c.schur === nothing ? length(m) : length(c.schur.d)
    if changed
        J = _lhl_matrix(original, eltype(c.mass))
        # A scalar or zero diagonal needs only a shift. In particular a
        # changing scalar diagonal does not invalidate the reduction of J.
        scalar = isempty(m) || all(==(first(m)), m)
        fresh |= c.scaled || !scalar || c.assembled
        copyto!(c.mass, m)
        c.schur = nothing
        c.scaled = !scalar
        c.assembled = false
        if !scalar && any(iszero, m)
            result = _lhl_schur(J, c.mass)
            if result === nothing
                c.assembled = true
            else
                S, c.schur = result
            end
        elseif !scalar
            c.assembled = !_lhl_safe_scaling(c.mass)
            c.assembled || (S = ldiv!(Diagonal(c.mass), copy(J)))
        else
            S = J
        end
    end
    if c.assembled
        fresh |= c.gamma != A.gamma
        fresh && (S = _lhl_matrix(original, eltype(c.mass)) - Diagonal(c.mass) / A.gamma)
    end
    if fresh
        # Algebraic partitions and sparse Schur fill can change on refresh.
        if issparsematrixcsc(S) && (c.pattern[1] != S.colptr || c.pattern[2] != S.rowval)
            c.pattern = (copy(S.colptr), copy(S.rowval))
            c.ws = _lhl_workspace(S, eltype(c.residual), alg)
        else
            if size(S, 1) != nold
                c.ws = _lhl_workspace(S, eltype(c.residual), alg)
            end
            _lhl_do_reduce!(c.ws, S, alg)
        end
        c.jac = original
        _lhl_claim!(A)
    end
    c.gamma = A.gamma
    σ = c.assembled || isempty(m) ? zero(c.gamma) :
        (c.scaled ? -inv(c.gamma) : -first(m) / c.gamma)
    if fresh || c.ws.σ != σ
        _lhl_load_shift!(c.ws, σ, one(σ))
    end
    return c.ws
end

function _lhl_diagonal_ldiv!(x, c)
    s = c.schur
    if s === nothing
        c.scaled && !c.assembled && ldiv!(Diagonal(c.mass), x)
        return lhl_ldiv!(x, c.ws)
    end
    copyto!(s.rhs_a, view(x, s.a))
    ldiv!(s.aa, s.rhs_a)
    copyto!(s.rhs_d, view(x, s.d))
    mul!(s.rhs_d, s.da, s.rhs_a, -1, 1)
    @inbounds for (k, i) in enumerate(s.d)
        s.rhs_d[k] /= c.mass[i]
    end
    lhl_ldiv!(s.rhs_d, c.ws)
    mul!(s.rhs_a, s.ad, s.rhs_d, -1, 1)
    copyto!(view(x, s.d), s.rhs_d)
    copyto!(view(x, s.a), s.rhs_a)
    return x
end

function _lhl_solve!(Y::AbstractMatrix, c::LHLDiagonalCache, A, B, refine)
    for j in axes(Y, 2)
        _lhl_solve!(view(Y, :, j), c, A, view(B, :, j), refine)
    end
    return Y
end

function _lhl_solve!(y::AbstractVector, c::LHLDiagonalCache, A, b, refine)
    _lhl_diagonal_ldiv!(copyto!(y, b), c)
    r = c.residual
    for _ in 1:refine
        mul!(r, A, y)
        @. r = b - r
        _lhl_diagonal_ldiv!(r, c)
        y .+= r
    end
    return y
end

function _update_gamma!(cache::LinearCache, c::LHLDiagonalCache, A::WOperator)
    if cache.isfresh || jacobian_stale(A) || c.jac !== _lhl_jacobian(A) || c.mass != A.mass_matrix.diag
        cache.isfresh = true
    else
        _lhl_sync!(c, A, cache.alg, false)
    end
    return cache
end

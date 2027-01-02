abstract type _AdjointFactorizationReuse end
struct _DirectAdjointFactorizationReuse <: _AdjointFactorizationReuse end
struct _ExtractedAdjointFactorizationReuse <: _AdjointFactorizationReuse end
struct _NormalAdjointFactorizationReuse <: _AdjointFactorizationReuse end
struct _CustomAdjointFactorizationReuse <: _AdjointFactorizationReuse end
struct _NoAdjointFactorizationReuse <: _AdjointFactorizationReuse end
struct _UnspecifiedAdjointFactorizationReuse <: _AdjointFactorizationReuse end

_adjoint_factorization_reuse(::Type{<:SciMLLinearSolveAlgorithm}) =
    _NoAdjointFactorizationReuse()
_adjoint_factorization_reuse(::Type{<:AbstractFactorization}) =
    _UnspecifiedAdjointFactorizationReuse()

for Alg in (
        LUFactorization,
        GenericLUFactorization,
        GESVFactorization,
        QRFactorization,
        CholeskyFactorization,
        LDLtFactorization,
        SVDFactorization,
        BunchKaufmanFactorization,
        GenericFactorization,
        UMFPACKFactorization,
        KLUFactorization,
        PureKLUFactorization,
        CHOLMODFactorization,
        CliqueTreesFactorization,
        RFLUFactorization,
        MKLLUFactorization,
        MetalLUFactorization,
        MetalOffload32MixedLUFactorization,
        MKL32MixedLUFactorization,
        AppleAccelerate32MixedLUFactorization,
        OpenBLAS32MixedLUFactorization,
        RF32MixedLUFactorization,
    )
    @eval _adjoint_factorization_reuse(::Type{<:$Alg}) =
        _DirectAdjointFactorizationReuse()
end

for Alg in (
        AppleAccelerateLUFactorization,
        OpenBLASLUFactorization,
        BLISLUFactorization,
        FastLUFactorization,
        FastQRFactorization,
    )
    @eval _adjoint_factorization_reuse(::Type{<:$Alg}) =
        _ExtractedAdjointFactorizationReuse()
end

for Alg in (NormalCholeskyFactorization, NormalBunchKaufmanFactorization)
    @eval _adjoint_factorization_reuse(::Type{<:$Alg}) =
        _NormalAdjointFactorizationReuse()
end

for Alg in (
        SimpleLUFactorization,
        SparseColumnPivotedQRFactorization,
        ButterflyFactorization,
        PardisoJL,
        MUMPSFactorization,
        HSLMA57Factorization,
        HSLMA97Factorization,
    )
    @eval _adjoint_factorization_reuse(::Type{<:$Alg}) =
        _CustomAdjointFactorizationReuse()
end

# These integrations either do not cache a numeric factorization or their public
# backend API does not expose an adjoint solve using the cached factorization.
# Generic reverse paths preserve a copy of `A` and factorize `adjoint(A)`;
# AD backends without that fallback report the algorithm as unsupported.
for Alg in (
        DiagonalFactorization,
        PureUMFPACKFactorization,
        SupernodalLUFactorization,
        SparspakFactorization,
        STRUMPACKFactorization,
        CudaOffloadLUFactorization,
        CUDAOffload32MixedLUFactorization,
        CudaOffloadQRFactorization,
        CudaOffloadFactorization,
        AMDGPUOffloadLUFactorization,
        AMDGPUOffloadQRFactorization,
        CUSOLVERRFFactorization,
        ParUFactorization,
        SuperLUDISTFactorization,
        ElementalJL,
        # SLATE is driven through `gesv`, which factors and solves in one call. The
        # wrapper never calls `getrs`, so there is no retained factorization for the
        # adjoint to reuse and it refactorizes.
        SLATEFactorization,
        # CKTSO can solve the transposed system from the same factorization via its
        # `row0_column1` flag, but CKTSO.jl does not expose that, so the adjoint
        # refactorizes.
        CKTSOFactorization,
        SpecializedLUFactorization,
        SpecializedQRFactorization,
    )
    @eval _adjoint_factorization_reuse(::Type{<:$Alg}) =
        _NoAdjointFactorizationReuse()
end

function _standard_cache_factorization(cacheval)
    if cacheval isa Factorization
        return cacheval
    elseif cacheval isa _GenericLUFactorizationCache
        return cacheval.fact
    elseif cacheval isa Tuple && !isempty(cacheval) && first(cacheval) isa Factorization
        return first(cacheval)
    else
        return nothing
    end
end

_custom_cache_factorization(::AbstractFactorization, cacheval) = nothing

"""
    _cache_factorization(alg, cacheval)

Return the factorization exposed by an explicitly opted-in algorithm, or
`nothing`. The direct-cache fallback accepts a `LinearAlgebra.Factorization`
stored either directly or first in a tuple, but it is only used for algorithms
listed as `_DirectAdjointFactorizationReuse`. Custom cache layouts opt in with
`_custom_cache_factorization`.
"""
function _cache_factorization(alg::AbstractFactorization, cacheval)
    reuse = _adjoint_factorization_reuse(typeof(alg))
    return _cache_factorization(reuse, alg, cacheval)
end
_cache_factorization(::SciMLLinearSolveAlgorithm, cacheval) = nothing
_cache_factorization(::_DirectAdjointFactorizationReuse, alg, cacheval) =
    _standard_cache_factorization(cacheval)
_cache_factorization(::_ExtractedAdjointFactorizationReuse, alg, cacheval) =
    _custom_cache_factorization(alg, cacheval)
_cache_factorization(::_AdjointFactorizationReuse, alg, cacheval) = nothing

function _can_reuse_cache_factorization(alg::AbstractFactorization, cacheval)
    reuse = _adjoint_factorization_reuse(typeof(alg))
    return _can_reuse_cache_factorization(reuse, alg, cacheval)
end
_can_reuse_cache_factorization(::SciMLLinearSolveAlgorithm, cacheval) = false
_can_reuse_cache_factorization(::_DirectAdjointFactorizationReuse, alg, cacheval) =
    _standard_cache_factorization(cacheval) !== nothing
_can_reuse_cache_factorization(::_ExtractedAdjointFactorizationReuse, alg, cacheval) =
    _custom_cache_factorization(alg, cacheval) !== nothing
_can_reuse_cache_factorization(::_NormalAdjointFactorizationReuse, alg, cacheval) =
    _standard_cache_factorization(cacheval) !== nothing
_can_reuse_cache_factorization(::_CustomAdjointFactorizationReuse, alg, cacheval) =
    _custom_can_reuse_adjoint_factorization(alg, cacheval)
_can_reuse_cache_factorization(::_AdjointFactorizationReuse, alg, cacheval) = false

_custom_can_reuse_adjoint_factorization(::AbstractFactorization, cacheval) = false
_custom_adjoint_factorization_solve(::AbstractFactorization, cacheval, A, b) = nothing
_cached_factorization_adjoint_solve(factorization, b) = factorization' \ b
_is_basic_qr(factorization) = false
_basic_qr_active_cols(alg, cacheval) = nothing

function _qrpivoted_rank(
        F::LinearAlgebra.QRPivoted{T, <:StridedMatrix}
    ) where {T <: LinearAlgebra.BlasFloat}
    m, n = size(F)
    mn = min(m, n)
    mn == 0 && return 0
    R = F.factors
    smin = smax = abs(R[1, 1])
    smax == 0 && return 0
    rcond = mn * eps(real(T))
    tmp = Vector{T}(undef, 2 * mn)
    wmin = view(tmp, 1:mn)
    wmax = view(tmp, (mn + 1):(2 * mn))
    rnk = 1
    wmin[1] = 1
    wmax[1] = 1
    @inbounds while rnk < mn
        i = rnk + 1
        smin, s1, c1 = LinearAlgebra.LAPACK.laic1!(
            2, view(wmin, 1:rnk), smin, view(R, 1:rnk, i), R[i, i]
        )
        smax, s2, c2 = LinearAlgebra.LAPACK.laic1!(
            1, view(wmax, 1:rnk), smax, view(R, 1:rnk, i), R[i, i]
        )
        smax * rcond > smin && break
        for j in 1:rnk
            wmin[j] *= s1
            wmax[j] *= s2
        end
        wmin[i] = c1
        wmax[i] = c2
        rnk += 1
    end
    return rnk
end

_qrpivoted_rank(F::LinearAlgebra.QRPivoted) = min(size(F)...)

function _cached_factorization_adjoint_solve(
        F::LinearAlgebra.QRPivoted, b::AbstractVecOrMat
    )
    m, n = size(F)
    r = _qrpivoted_rank(F)
    r == n && return adjoint(F) \ b
    T = promote_type(eltype(F), eltype(b))
    v = b isa AbstractVector ? zeros(T, m) : zeros(T, m, size(b, 2))
    if r > 0
        bp = b isa AbstractVector ? b[F.p] : b[F.p, :]
        z = LinearAlgebra.qr!(Matrix(adjoint(LinearAlgebra.triu(@view F.factors[1:r, :])))) \ bp
        if b isa AbstractVector
            v[1:r] .= z
        else
            v[1:r, :] .= z
        end
        LinearAlgebra.lmul!(F.Q, v)
    end
    return v
end

"""
    _adjoint_factorization_solve(alg, cacheval, A, b)

Solve `adjoint(A) * x = b` using `alg`'s cached factorization, returning
`nothing` when that algorithm has not opted into reverse-pass reuse. Algorithms
whose cache does not directly represent `A` provide a solver-specific method.
"""
function _adjoint_factorization_solve(
        alg::AbstractFactorization, cacheval, A, b
    )
    reuse = _adjoint_factorization_reuse(typeof(alg))
    return _adjoint_factorization_solve(reuse, alg, cacheval, A, b)
end
_adjoint_factorization_solve(::SciMLLinearSolveAlgorithm, cacheval, A, b) = nothing

function _adjoint_factorization_solve(
        ::Union{_DirectAdjointFactorizationReuse, _ExtractedAdjointFactorizationReuse},
        alg, cacheval, A, b
    )
    factorization = _cache_factorization(alg, cacheval)
    return factorization === nothing ? nothing : _cached_factorization_adjoint_solve(factorization, b)
end

function _cached_factorization_adjoint_solve(factorization::LinearAlgebra.BunchKaufman{<:Complex}, b)
    LinearAlgebra.issymmetric(factorization) || return factorization' \ b
    # `Aᴴ = conj(A)` for a complex symmetric `A`, for which LinearAlgebra has no adjoint.
    return conj!(factorization \ conj.(b))
end

function _adjoint_factorization_solve(
        ::_NormalAdjointFactorizationReuse, alg, cacheval, A, b
    )
    factorization = _standard_cache_factorization(cacheval)
    return factorization === nothing ? nothing : A * (factorization \ b)
end

function _adjoint_factorization_solve(
        ::_CustomAdjointFactorizationReuse, alg, cacheval, A, b
    )
    return _custom_adjoint_factorization_solve(alg, cacheval, A, b)
end

_adjoint_factorization_solve(::_AdjointFactorizationReuse, alg, cacheval, A, b) =
    nothing

function _adjoint_krylov_solution(
        alg::AbstractKrylovSubspaceMethod, A, b; abstol, reltol, verbose,
        maxiters = length(b), Pl = nothing, Pr = nothing
    )
    invprob = LinearProblem(adjoint(A), b)
    invcache = init(invprob, alg; abstol, reltol, verbose, maxiters, Pl, Pr)
    return invcache isa LinearCache ? solve!(invcache, invcache.alg) : solve!(invcache)
end

_adjoint_krylov_solve(alg::AbstractKrylovSubspaceMethod, A, b; kwargs...) =
    _adjoint_krylov_solution(alg, A, b; kwargs...).u

_custom_can_reuse_adjoint_factorization(::SimpleLUFactorization, ::LUSolver) = true

function _custom_adjoint_factorization_solve(
        ::SimpleLUFactorization, factorization::LUSolver, A, b::AbstractVector
    )
    n = factorization.n
    T = promote_type(eltype(factorization.A), eltype(b))
    y = similar(b, T, n)
    z = similar(b, T, n)
    x = similar(b, T, n)

    @inbounds for i in 1:n
        value = b[i]
        for j in 1:(i - 1)
            value -= conj(factorization.A[j, i]) * y[j]
        end
        y[i] = value / conj(factorization.A[i, i])
    end

    @inbounds for i in n:-1:1
        value = y[i]
        for j in (i + 1):n
            value -= conj(factorization.A[j, i]) * z[j]
        end
        z[i] = value
    end

    @inbounds for i in 1:n
        x[factorization.perms[i]] = z[i]
    end
    return x
end

# `LHLFactorization` reuses its reduction on the reverse pass. The system is `σI + τJ` and
# the cache already holds `J = ZHZ⁻¹` and the LU of the shifted Hessenberg for the current
# shift, so `Aᴴ x = b` is `x = Z⁻ᴴ(σI+τH)⁻ᴴZᴴ b` — the same three `O(n²)` phases as the
# forward solve, no refactorization (`lhl_ldivH!`), with the forward's iterative refinement
# mirrored against `Aᴴ` (`lhl_refineH!`). Only the dense workspace has these adjoint
# kernels; the block-triangular sparse factorization has none, so its adjoint is solved
# against the assembled system with a fresh sparse LU rather than reused.
_adjoint_factorization_reuse(::Type{<:LHLFactorization}) =
    _CustomAdjointFactorizationReuse()

_custom_can_reuse_adjoint_factorization(::LHLFactorization, c::LHLCache) =
    c.ws isa LHLWorkspace
_custom_can_reuse_adjoint_factorization(::LHLFactorization, ::Any) = false

# `σI + τJ` assembled — the adjoint the reverse pass forms its residual against. A
# `WOperator`'s own `adjoint` does not track `update_gamma!` (its forward `mul!` does, but
# the adjoint keeps the γ it was built with), so refinement must not lean on `A'`; and the
# generic reverse fallback cannot factorize an `adjoint(WOperator)` at all, so the sparse
# branch assembles the matrix here too.
_lhl_system_matrix(σ, τ, J) = σ * I + τ * J

function _custom_adjoint_factorization_solve(alg::LHLFactorization, c::LHLCache, A, b)
    (A isa AbstractMatrix || A isa WOperator) || return nothing
    σ, τ = _lhl_shift_pair(A)
    J = _lhl_jacobian(A)
    if c.ws isa LHLWorkspace
        ws = _lhl_sync!(c, A, alg, false)              # match the reduction and shift to A
        ws.info == 0 || return nothing                 # singular shift: let the caller report it
        T = promote_type(eltype(b), typeof(ws.σ))      # complex when the shift or b is
        x = copyto!(similar(b, T), b)
        M = alg.refine > 0 ? _lhl_system_matrix(σ, τ, J) : nothing
        return _lhl_adjoint_reuse_solve!(x, M, b, ws, alg.refine)
    end
    # sparse LHL has no adjoint reduction: solve the adjoint of the assembled system.
    return adjoint(_lhl_system_matrix(σ, τ, J)) \ b
end

# Scaling and Schur elimination act on the right-hand side too. The
# untransformed adjoint is the correct fallback for both dense and sparse J.
function _custom_adjoint_factorization_solve(alg::LHLFactorization, c::LHLDiagonalCache, A, b)
    J = _lhl_matrix(_lhl_jacobian(A), eltype(c.residual))
    return adjoint(_lhl_assembled(J, A.mass_matrix.diag, A.gamma)) \ b
end

function _lhl_adjoint_reuse_solve!(x::AbstractVector, M, b, ws, refine::Int)
    lhl_ldivH!(x, ws)
    refine > 0 && lhl_refineH!(x, M, b, ws, refine)
    return x
end

# A batched (matrix) right-hand side solves column by column against the one reduction.
function _lhl_adjoint_reuse_solve!(x::AbstractMatrix, M, b, ws, refine::Int)
    for j in axes(x, 2)
        xj = view(x, :, j)
        lhl_ldivH!(xj, ws)
        refine > 0 && lhl_refineH!(xj, M, view(b, :, j), ws, refine)
    end
    return x
end

function _effective_alg_and_cacheval(cache, fell_back = nothing)
    alg, cacheval = cache.alg, cache.cacheval
    if alg isa DefaultLinearSolver
        did_fallback = fell_back === nothing ? cacheval.fell_back_to_qr : fell_back
        if did_fallback
            if _used_sparse_qr_fallback(alg)
                return cacheval.fell_back_to_spqr ?
                    (QRFactorization(), cacheval.QRFactorizationPivoted) :
                    (SparseColumnPivotedQRFactorization(), cacheval.SparseColumnPivotedQRFactorization)
            end
            pivot = _qr_fallback_pivot(cache.A)
            return QRFactorization(pivot),
                pivot isa LinearAlgebra.ColumnNorm ? cacheval.QRFactorizationPivoted : cacheval.QRFactorization
        end
        choice = Symbol(alg.alg)
        return algchoice_to_alg(choice), getproperty(cacheval, choice)
    end
    return alg, cacheval
end

const _SNAPSHOT_DEEPCOPY_ALGS = Union{
    SparseColumnPivotedQRFactorization,
    NormalCholeskyFactorization, NormalBunchKaufmanFactorization,
    LUFactorization, GenericLUFactorization, RFLUFactorization, MKLLUFactorization,
    AppleAccelerateLUFactorization, OpenBLASLUFactorization, BLISLUFactorization,
    FastLUFactorization,
}

const _SNAPSHOT_KEEP_ALGS = Union{QRFactorization, SVDFactorization}

const _PRESERVES_A_ALGS = Union{
    AbstractKrylovSubspaceMethod, AbstractSparseFactorization,
    NormalCholeskyFactorization, NormalBunchKaufmanFactorization,
}

function _snapshot_forward_solver(cache, fell_back = nothing)
    alg, cacheval = _effective_alg_and_cacheval(cache, fell_back)
    if alg isa _SNAPSHOT_DEEPCOPY_ALGS
        return (alg, deepcopy(cacheval))
    elseif alg isa _SNAPSHOT_KEEP_ALGS
        return (alg, cacheval)
    end
    return nothing
end

function _preserves_A(alg, A)
    return alg isa _PRESERVES_A_ALGS || (alg isa QRFactorization && !alg.inplace) ||
        !ArrayInterface.can_setindex(A) || issparsematrixcsc(A)
end

function _is_identity_weight(P)
    _drop_identity(P) === nothing && return true
    if P isa AbstractMatrix && ArrayInterface.fast_scalar_indexing(P) && issquare(P)
        return P == I
    end
    return false
end

function _is_unweighted_pinv_krylov(alg, cache)
    alg isa KrylovJL || return true
    opts = alg.kwargs
    if get(opts, :sqd, false) || !iszero(get(opts, :λ, 0)) || get(opts, :radius, 0) > 0
        return false
    end
    method = alg.KrylovAlg
    uses_right_weight = method in (Krylov.lsmr!, Krylov.lsqr!, Krylov.lslq!)
    uses_left_weight = uses_right_weight || method in (Krylov.cgls!, Krylov.crls!)
    M_opt = uses_left_weight ? get(opts, :M, cache.Pl) : get(opts, :M, nothing)
    N_opt = uses_right_weight ? get(opts, :N, cache.Pr) : get(opts, :N, nothing)
    return _is_identity_weight(M_opt) && _is_identity_weight(N_opt)
end

function _is_leastsquares_krylov(alg)
    return alg isa KrylovJL && alg.KrylovAlg in (
        Krylov.lsmr!, Krylov.lsqr!, Krylov.lslq!, Krylov.cgls!, Krylov.crls!,
    )
end

function _strip_krylov_metric(alg)
    alg isa KrylovJL || return alg
    kept = pairs(
        Base.structdiff(
            NamedTuple(alg.kwargs), NamedTuple{(:sqd, :λ, :radius, :M, :N)}
        )
    )
    return KrylovJL(
        alg.KrylovAlg, alg.gmres_restart, alg.window, alg.warm_start,
        nothing, alg.args, kept
    )
end

_unweighted_adjoint_krylov_alg(alg) =
    _is_leastsquares_krylov(alg) ? _strip_krylov_metric(alg) : KrylovJL_LSMR()

function _override_changes_metric(alg, Pl, Pr)
    (_drop_identity(Pl) !== nothing || _drop_identity(Pr) !== nothing) && return true
    _has_own_precs(alg) && return true
    if alg isa KrylovJL
        opts = alg.kwargs
        if get(opts, :sqd, false) || !iszero(get(opts, :λ, 0)) || get(opts, :radius, 0) > 0
            return true
        end
        if _drop_identity(get(opts, :M, nothing)) !== nothing ||
                _drop_identity(get(opts, :N, nothing)) !== nothing
            return true
        end
    end
    return false
end

function _factorization_rank(alg, F, sz)
    alg isa Union{NormalCholeskyFactorization, NormalBunchKaufmanFactorization} && return sz[2]
    if F isa LinearAlgebra.SVD
        return isempty(F.S) ? 0 :
            searchsortedlast(F.S, eps(real(float(one(eltype(F))))) * F.S[1], rev = true)
    elseif F isa LinearAlgebra.QRPivoted
        return _qrpivoted_rank(F)
    elseif F isa Union{LinearAlgebra.QR, LinearAlgebra.QRCompactWY}
        return sz[1] >= sz[2] ? sz[2] : nothing
    end
    return nothing
end

"""
    _nonsquare_pullback_factors(cache, A, b, x, lambda, dx; A_adj = A, use_override = false, fell_back = nothing, A_fwd = nothing)

The part of the reverse-mode cotangent of `A` that the square-system formula `-lambda xᴴ`
leaves out, as residual and null-space pairs `(u, v)` with outer products `u vᴴ`. An
absent pair is `nothing`. The caller accumulates each pair without allocating another
`m` by `n` matrix.

For a minimum-norm solve `x = A⁺b` with locally constant rank, its pullback carries two
more terms:

  - from the residual `r = b - A x`:  `r (A \\ lambda)ᴴ`
  - from the null space of `A`:  `(Aᴴ \\ x) (dx - Aᴴ lambda)ᴴ`

A full-rank `A` makes the first zero when `m < n` and the second when `m > n`, but a
rank-deficient one needs both. Sparse column-pivoted QR gives a basic solution on its
selected columns. For fixed pivots the active subproblem has full column rank, so only
the residual term applies and its solve uses the stored pivot columns.

Returns `nothing` for non-`AbstractMatrix` operands and for Krylov solves with damping,
a trust-region bound, or a nonidentity weight. See SciML/LinearSolve.jl#1309.
"""
_nonsquare_pullback_factors(cache, A, b, x, lambda, dx; kwargs...) = nothing

# With fixed rank and pivots, the truncated QR solves with Q₁R₁. Changes
# to the range of Q₁ come only from the leading pivot columns.
function _truncated_qr_pullback_factors(F, r, A, b, x, lambda, dx)
    iszero(r) && return nothing
    R = F.R
    leading = 1:r
    p = F.p
    pivots = p[leading]
    R11 = UpperTriangular(view(R, leading, leading))
    function pivot_solve(rhs, _)
        qrhs = F.Q' * rhs
        v = zero(x)
        selectdim(v, 1, pivots) .= R11 \ selectdim(qrhs, 1, leading)
        return v
    end

    residual = F.Q' * (b - A * x)
    selectdim(residual, 1, leading) .= 0
    residual_terms = _scaled_pullback_term(pivot_solve, F.Q * residual, lambda)

    nullspace = dx - A' * lambda
    nullspace_terms = _scaled_pullback_term(nullspace, x) do rhs, _
        _cached_factorization_adjoint_solve(F, rhs)
    end
    tail = (r + 1):size(R, 1)
    off_range = zero(b)
    selectdim(off_range, 1, tail) .= view(R, tail, :) * selectdim(nullspace, 1, p)
    range_terms = _scaled_pullback_term(F.Q * off_range, x) do rhs, scale
        pivot_solve(_cached_factorization_adjoint_solve(F, rhs), scale)
    end
    return (
        residual_terms...,
        map(pair -> pair === nothing ? nothing : reverse(pair), nullspace_terms)...,
        range_terms...,
    )
end

function _nonsquare_pullback_factors(
        cache, A::AbstractMatrix, b, x, lambda, dx;
        A_adj = A, use_override = false, fell_back = nothing, A_fwd = nothing, fwd = nothing
    )
    alg, cacheval = fwd === nothing ? _effective_alg_and_cacheval(cache, fell_back) : fwd
    _is_unweighted_pinv_krylov(alg, cache) || return nothing
    F = alg isa AbstractFactorization ? _cache_factorization(alg, cacheval) : nothing
    rnk = _factorization_rank(alg, F, size(A))
    if F isa LinearAlgebra.QRPivoted && rnk < min(size(A)...)
        return _truncated_qr_pullback_factors(F, rnk, A, b, x, lambda, dx)
    end
    active_cols = _basic_qr_active_cols(alg, cacheval)
    if issquare(A) && !(rnk !== nothing && rnk < size(A, 1)) &&
            !(active_cols !== nothing && length(active_cols) < size(A, 2))
        return nothing
    end
    basic_qr = alg isa SparseColumnPivotedQRFactorization ||
        (F !== nothing && _is_basic_qr(F))
    residual_terms = if rnk == size(A, 1)
        (nothing, nothing)
    else
        _scaled_pullback_term(b - A * x, lambda) do rhs, scale
            _pullback_forward_solve(cache, alg, cacheval, A, rhs, scale)
        end
    end
    nullspace_terms = if basic_qr || rnk == size(A, 2)
        (nothing, nothing)
    else
        terms = _scaled_pullback_term(dx - adjoint(A) * lambda, x) do rhs, scale
            _adjoint_solve(
                cache, rhs, A_adj; rhs_scale = scale, use_override, fell_back, A_fwd, fwd
            )
        end
        map(pair -> pair === nothing ? nothing : reverse(pair), terms)
    end
    return (residual_terms..., nullspace_terms...)
end

_maxpart(x::Real) = abs(x)
_maxpart(x::Complex) = max(abs(real(x)), abs(imag(x)))
_maxpart_norm(v) = isempty(v) ? zero(real(eltype(v))) : maximum(_maxpart, v)

_min_nonzero_part(x::Real, ::Type{T}) where {T} = iszero(x) ? typemax(T) : abs(x)
_min_nonzero_part(x::Complex, ::Type{T}) where {T} =
    min(_min_nonzero_part(real(x), T), _min_nonzero_part(imag(x), T))

_has_small_part(x::Real, fmin) = abs(x) < fmin
_has_small_part(x::Complex, fmin) = abs(real(x)) < fmin || abs(imag(x)) < fmin

_split_part(orig::Real, resc::Real, pred) =
    pred(orig) ? (zero(orig), resc) : (orig, zero(resc))
function _split_part(orig::Complex, resc::Complex, pred)
    ok_r, rs_r = _split_part(real(orig), real(resc), pred)
    ok_i, rs_i = _split_part(imag(orig), imag(resc), pred)
    return complex(ok_r, ok_i), complex(rs_r, rs_i)
end

function _split_factors(orig, resc, pred)
    pairs = _split_part.(orig, resc, Ref(pred))
    return first.(pairs), last.(pairs)
end

function _bisect_rescaled_solve(solve_factor, rhs, lo, hi, rescaled, ::Type{T}) where {T}
    s = lo
    for _ in 1:6
        mid = ldexp(one(T), (exponent(lo) + exponent(hi)) ÷ 2)
        (lo < mid < hi) || break
        scaled_rhs = mid * rhs
        if !iszero(scaled_rhs) && all(isfinite, scaled_rhs)
            cand = solve_factor(scaled_rhs, mid)
            if all(isfinite, cand)
                lo = mid
                s = mid
                rescaled = cand
                continue
            end
        end
        hi = mid
    end
    return s, rescaled
end

function _scaled_pullback_term(solve_factor, fixed_factor, rhs)
    (iszero(fixed_factor) || iszero(rhs)) && return (nothing, nothing)
    solved_factor = solve_factor(rhs, 1)
    scale = _maxpart_norm(fixed_factor)
    T = real(eltype(solved_factor))
    has_float_bounds = T <: AbstractFloat && isfinite(floatmax(T)) && isfinite(floatmin(T))
    step_exp = has_float_bounds ? clamp(exponent(floatmax(T)) ÷ 12, 8, 96) : 0
    if !all(isfinite, solved_factor) && 0 < scale < 1
        s = scale
        if has_float_bounds
            rhs_min = minimum(x -> _min_nonzero_part(x, T), rhs)
            if isfinite(rhs_min) && rhs_min > 0
                s = clamp(T(16) * floatmin(T) / rhs_min, scale, max(scale, T(0.5)))
            end
        end
        rescaled = nothing
        s_fail = nothing
        for _ in 1:10
            scaled_rhs = s * rhs
            if !iszero(scaled_rhs) && all(isfinite, scaled_rhs)
                cand = solve_factor(scaled_rhs, s)
                if all(isfinite, cand)
                    rescaled = cand
                    break
                end
            end
            s_fail = s
            (s == scale || step_exp == 0) && break
            s = max(scale, ldexp(s, -step_exp))
        end
        if rescaled === nothing && s != scale
            s_fail = s
            s = scale
            scaled_rhs = s * rhs
            if !iszero(scaled_rhs) && all(isfinite, scaled_rhs)
                cand = solve_factor(scaled_rhs, s)
                all(isfinite, cand) && (rescaled = cand)
            end
        end
        if rescaled !== nothing && s_fail !== nothing && has_float_bounds
            s, rescaled = _bisect_rescaled_solve(solve_factor, rhs, s, s_fail, rescaled, T)
        end
        if rescaled !== nothing
            v_ok, v_rescued = _split_factors(solved_factor, rescaled, !isfinite)
            primary = iszero(v_ok) ? nothing : (fixed_factor, v_ok)
            secondary = iszero(v_rescued) ? nothing : (fixed_factor ./ s, v_rescued)
            return (primary, secondary)
        end
        return ((fixed_factor, solved_factor), nothing)
    end
    if scale > 1 && isfinite(scale) && all(isfinite, solved_factor) &&
            has_float_bounds && any(x -> _has_small_part(x, floatmin(T)), solved_factor)
        limit = floatmax(T) / max(T(16), T(length(rhs)))
        rhs_norm = _maxpart_norm(rhs)
        s_bound = limit / rhs_norm
        v_norm = _maxpart_norm(solved_factor)
        if v_norm > 0
            s_bound = min(s_bound, limit / v_norm)
        end
        s = min(scale, s_bound)
        rescaled = nothing
        s_fail = nothing
        for _ in 1:8
            (s > 1 && isfinite(s)) || break
            scaled_rhs = s * rhs
            if !iszero(scaled_rhs) && all(isfinite, scaled_rhs)
                cand = solve_factor(scaled_rhs, s)
                if all(isfinite, cand)
                    rescaled = cand
                    break
                end
            end
            s_fail = s
            s = ldexp(s, -step_exp)
        end
        if rescaled !== nothing && s_fail !== nothing && has_float_bounds
            s, rescaled = _bisect_rescaled_solve(solve_factor, rhs, s, s_fail, rescaled, T)
        end
        if rescaled !== nothing
            if iszero(solved_factor)
                return ((fixed_factor ./ s, rescaled), nothing)
            end
            fmin = floatmin(T)
            v_normal, v_rescued = _split_factors(solved_factor, rescaled, x -> abs(x) < fmin)
            if !iszero(v_rescued)
                primary = iszero(v_normal) ? nothing : (fixed_factor, v_normal)
                return (primary, (fixed_factor ./ s, v_rescued))
            end
        end
    end
    return ((fixed_factor, solved_factor), nothing)
end

# `A⁺y` through the forward factorization, the counterpart of `_adjoint_factorization_solve`.
_pinv_factorization_solve(::_AdjointFactorizationReuse, alg, cacheval, A, y) = nothing
function _pinv_factorization_solve(
        ::Union{_DirectAdjointFactorizationReuse, _ExtractedAdjointFactorizationReuse},
        alg, cacheval, A, y
    )
    F = _cache_factorization(alg, cacheval)
    return F === nothing ? nothing : F \ y
end
function _pinv_factorization_solve(::_NormalAdjointFactorizationReuse, alg, cacheval, A, y)
    F = _standard_cache_factorization(cacheval)
    return F === nothing ? nothing : F \ (A' * y)
end

function _pullback_forward_solve(cache, alg, cacheval, A, y, rhs_scale = 1)
    if alg isa AbstractKrylovSubspaceMethod
        sol = solve(
            LinearProblem(A, y), _strip_krylov_metric(alg);
            abstol = rhs_scale * cache.abstol, cache.reltol, cache.maxiters, cache.verbose
        )
        _check_pullback_retcode(sol.retcode)
        return sol.u
    elseif alg isa SparseColumnPivotedQRFactorization
        return _ldiv!(similar(cache.u, promote_type(eltype(cache.u), eltype(y))), cacheval, y)
    end
    reused = alg isa AbstractFactorization ?
        _pinv_factorization_solve(
            _adjoint_factorization_reuse(typeof(alg)), alg, cacheval, A, y
        ) : nothing
    return reused === nothing ? A \ y : reused
end

# Original `A` for the non-square correction; rebuilds from the factorization if overwritten.
function _original_A(cache, prob_A = nothing, saved_A = nothing)
    A = cache.A
    alg, cacheval = _effective_alg_and_cacheval(cache)
    _preserves_A(alg, A) && return A
    saved_A !== nothing && return saved_A
    if cache.isfresh
        if prob_A !== nothing && A isa Matrix && A !== prob_A && eltype(A) == eltype(prob_A)
            return prob_A
        end
        return copy(A)
    end
    F = alg isa AbstractFactorization ? _cache_factorization(alg, cacheval) : nothing
    if F isa LinearAlgebra.SVD
        # A full rectangular SVD also stores singular vectors with no singular value.
        k = length(F.S)
        return @views F.U[:, 1:k] * Diagonal(F.S) * F.Vt[1:k, :]
    end
    return F === nothing ? copy(A) : Matrix(F)
end

_outer_add!(dA, u, v) = ArrayInterface.can_setindex(dA) ?
    mul!(dA, u, adjoint(v), true, true) : dA + u * adjoint(v)

"""
    _add_nonsquare_pullback!(dA, cache, A, b, x, lambda, dx; A_adj = A, use_override = false, fell_back = nothing, A_fwd = nothing)

Accumulate [`_nonsquare_pullback_factors`](@ref) into `dA` in place, returning a new array
when `dA` is immutable (e.g. `SMatrix`).
"""
function _add_nonsquare_pullback!(
        dA, cache, A, b, x, lambda, dx;
        A_adj = A, use_override = false, fell_back = nothing, A_fwd = nothing, fwd = nothing
    )
    factors = _nonsquare_pullback_factors(
        cache, A, b, x, lambda, dx; A_adj, use_override, fell_back, A_fwd, fwd
    )
    factors === nothing && return dA
    for pair in factors
        pair === nothing && continue
        u, v = pair
        dA = _outer_add!(dA, u, v)
    end
    return dA
end

_adjoint_maxiters(cache, A, b) = issquare(A) ? length(b) : cache.maxiters

"""
    _adjoint_solve(cache::LinearCache, b, A = cache.A; rhs_scale = 1, use_override = false, fell_back = nothing, A_fwd = nothing, fwd = nothing)

Solve `adjoint(A) x = b` for the cache's current `A`, reusing the factorization the
cache already holds when the algorithm has opted into that, and falling back to the
Krylov, default-solver and generic routes otherwise.
"""
function _adjoint_solve(
        cache::LinearCache, b, A = cache.A;
        rhs_scale = 1, use_override = false, fell_back = nothing, A_fwd = nothing,
        fwd = nothing
    )
    if use_override && cache.sensealg isa LinearSolveAdjoint &&
            cache.sensealg.linsolve !== missing
        sensealg = cache.sensealg
        alg = sensealg.linsolve
        Pl, Pr = _adjoint_precs(alg, sensealg, cache.Pl, cache.Pr)
        if A isa AbstractMatrix
            fwd_alg, fwd_cacheval = fwd === nothing ?
                _effective_alg_and_cacheval(cache, fell_back) : fwd
            F_fwd = fwd_alg isa AbstractFactorization ?
                _cache_factorization(fwd_alg, fwd_cacheval) : nothing
            rnk = _factorization_rank(fwd_alg, F_fwd, size(A))
            active_cols = _basic_qr_active_cols(fwd_alg, fwd_cacheval)
            restricted_basic = active_cols !== nothing && length(active_cols) < size(A, 2)
            metric_mismatch = (!issquare(A) || restricted_basic) &&
                _is_unweighted_pinv_krylov(fwd_alg, cache) &&
                _override_changes_metric(alg, Pl, Pr)
            rank_deficient = rnk !== nothing && rnk < min(size(A)...)
            if metric_mismatch || rank_deficient
                if !restricted_basic && !rank_deficient && _is_leastsquares_krylov(alg)
                    sol = _adjoint_krylov_solution(
                        _strip_krylov_metric(alg), A, b;
                        abstol = rhs_scale * cache.abstol, cache.reltol,
                        cache.verbose, maxiters = _adjoint_maxiters(cache, A, b)
                    )
                    _check_pullback_retcode(sol.retcode)
                    return sol.u
                end
                cached = _adjoint_factorization_solve(fwd_alg, fwd_cacheval, A, b)
                cached === nothing || return cached
                if fwd_alg isa AbstractKrylovSubspaceMethod
                    sol = _adjoint_krylov_solution(
                        _unweighted_adjoint_krylov_alg(fwd_alg), A, b;
                        abstol = rhs_scale * cache.abstol, cache.reltol,
                        cache.verbose, maxiters = _adjoint_maxiters(cache, A, b)
                    )
                    _check_pullback_retcode(sol.retcode)
                    return sol.u
                elseif !issquare(A)
                    return adjoint(A) \ b
                end
            end
            if restricted_basic
                T = promote_type(eltype(A), eltype(b))
                if isempty(active_cols)
                    return b isa AbstractVector ? zeros(T, size(A, 1)) :
                        zeros(T, size(A, 1), size(b, 2))
                end
                b_active = b isa AbstractVector ? b[active_cols] : b[active_cols, :]
                if iszero(b_active)
                    return b isa AbstractVector ? zeros(T, size(A, 1)) :
                        zeros(T, size(A, 1), size(b, 2))
                end
                A_active = A[:, active_cols]
                sol = solve(
                    LinearProblem(_adjoint_operand(alg, A_active), b_active), alg;
                    abstol = rhs_scale * cache.abstol, cache.reltol, cache.verbose,
                    maxiters = cache.maxiters
                )
                _check_pullback_retcode(sol.retcode)
                return sol.u
            end
        end
        sol = solve(
            LinearProblem(_adjoint_operand(alg, A), b, cache.p), alg;
            abstol = rhs_scale * cache.abstol, cache.reltol, cache.verbose,
            maxiters = _adjoint_maxiters(cache, A, b), Pl, Pr
        )
        A isa AbstractMatrix && !issquare(A) && _check_pullback_retcode(sol.retcode)
        return sol.u
    elseif fwd !== nothing
        fwd_alg, fwd_cacheval = fwd
        cached = _adjoint_factorization_solve(fwd_alg, fwd_cacheval, A, b)
        cached === nothing || return cached
    elseif A_fwd !== nothing
        return _qr_fallback_adjoint_eval(cache, b, A_fwd)
    elseif fell_back !== nothing && _default_adjoint_uses_forward_factors(cache.alg)
        return defaultalg_adjoint_eval(cache, b, fell_back)
    end
    u, retcode = _adjoint_solve_result(cache, b, A; rhs_scale)
    A isa AbstractMatrix && !issquare(A) && _check_pullback_retcode(retcode)
    return u
end

function _check_pullback_retcode(retcode)
    SciMLBase.successful_retcode(retcode) ||
        error("Non-square pullback solve failed with return code $(retcode).")
    return nothing
end

_default_adjoint_uses_forward_factors(::SciMLLinearSolveAlgorithm) = false
function _default_adjoint_uses_forward_factors(alg::DefaultLinearSolver)
    return alg.alg ∉ (
        DefaultAlgorithmChoice.KrylovJL_GMRES, DefaultAlgorithmChoice.KrylovJL_LSMR,
        DefaultAlgorithmChoice.KrylovJL_CRAIGMR, DefaultAlgorithmChoice.KrylovJL_GMRES_ILU0,
    )
end

_adjoint_operand(alg, A) = adjoint(A)
function _adjoint_operand(::SupernodalLUFactorization, A)
    # SupernodalLU accesses CSC storage directly, which a lazy adjoint lacks.
    mat = convert(AbstractMatrix, A)
    return issparsematrixcsc(mat) ? copy(adjoint(mat)) : adjoint(A)
end

function _adjoint_operand(alg::DefaultLinearSolver, A)
    if alg.alg === DefaultAlgorithmChoice.KrylovJL_GMRES_ILU0 && issparsematrixcsc(A)
        return copy(adjoint(A))
    end
    return adjoint(A)
end

function _adjoint_solve_result(cache::LinearCache, b, A = cache.A; rhs_scale = 1)
    alg = cache.alg
    cached = _adjoint_factorization_solve(alg, cache.cacheval, A, b)
    cached === nothing || return cached, ReturnCode.Success

    sol = if alg isa AbstractKrylovSubspaceMethod
        if A isa AbstractMatrix && !issquare(A) && _is_unweighted_pinv_krylov(alg, cache)
            if _is_leastsquares_krylov(alg)
                _adjoint_krylov_solution(
                    _strip_krylov_metric(alg), A, b;
                    abstol = rhs_scale * cache.abstol, cache.reltol, cache.verbose,
                    maxiters = _adjoint_maxiters(cache, A, b)
                )
            else
                _adjoint_krylov_solution(
                    KrylovJL_LSMR(), A, b;
                    abstol = rhs_scale * cache.abstol, cache.reltol, cache.verbose,
                    maxiters = _adjoint_maxiters(cache, A, b)
                )
            end
        else
            Pl, Pr = _adjoint_precs(alg, cache.sensealg, cache.Pl, cache.Pr)
            _adjoint_krylov_solution(
                alg, A, b; abstol = rhs_scale * cache.abstol, cache.reltol, cache.verbose,
                maxiters = _adjoint_maxiters(cache, A, b), Pl, Pr
            )
        end
    elseif _default_adjoint_uses_forward_factors(alg)
        return defaultalg_adjoint_eval(cache, b), ReturnCode.Success
    elseif alg isa DefaultLinearSolver &&
            alg.alg == DefaultAlgorithmChoice.KrylovJL_CRAIGMR &&
            A isa AbstractMatrix && !issquare(A)
        _adjoint_krylov_solution(
            KrylovJL_LSMR(), A, b; abstol = rhs_scale * cache.abstol, cache.reltol,
            cache.verbose, maxiters = _adjoint_maxiters(cache, A, b)
        )
    else
        # A may be the copy preserved by the reverse rules before an in-place factorization.
        invprob = LinearProblem(_adjoint_operand(alg, A), b)
        solve(
            invprob, alg; abstol = rhs_scale * cache.abstol, cache.reltol, cache.verbose,
            maxiters = _adjoint_maxiters(cache, A, b)
        )
    end
    return sol.u, sol.retcode
end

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

function _qrpivoted_rank(F::LinearAlgebra.QRPivoted)
    R = F.factors
    k = min(size(R)...)
    k == 0 && return 0
    tol = k * eps(real(float(one(eltype(R))))) * abs(R[1, 1])
    return something(findfirst(i -> abs(R[i, i]) <= tol, 1:k), k + 1) - 1
end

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
    return solve(invprob, alg; abstol, reltol, verbose, maxiters, Pl, Pr)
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

function _preserves_A(alg, A)
    return alg isa Union{
            AbstractKrylovSubspaceMethod, AbstractSparseFactorization,
            NormalCholeskyFactorization, NormalBunchKaufmanFactorization,
        } || (alg isa QRFactorization && !alg.inplace) ||
        !ArrayInterface.can_setindex(A) || issparsematrixcsc(A)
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
    return !(
        (uses_left_weight && _drop_identity(get(opts, :M, cache.Pl)) !== nothing) ||
            (uses_right_weight && _drop_identity(get(opts, :N, cache.Pr)) !== nothing)
    )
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

function _nonsquare_pullback_factors(
        cache, A::AbstractMatrix, b, x, lambda, dx;
        A_adj = A, use_override = false, fell_back = nothing, A_fwd = nothing
    )
    size(A, 1) == size(A, 2) && return nothing
    alg, cacheval = _effective_alg_and_cacheval(cache, fell_back)
    _is_unweighted_pinv_krylov(alg, cache) || return nothing
    F = alg isa AbstractFactorization ? _cache_factorization(alg, cacheval) : nothing
    rnk = _factorization_rank(alg, F, size(A))
    basic_qr = alg isa SparseColumnPivotedQRFactorization ||
        (F !== nothing && _is_basic_qr(F))
    residual_term = rnk == size(A, 1) ? nothing :
        _scaled_pullback_term(b - A * x, lambda) do rhs, scale
            _pullback_forward_solve(cache, alg, cacheval, A, rhs, scale)
        end
    nullspace_term = if basic_qr || rnk == size(A, 2)
        nothing
    else
        term = _scaled_pullback_term(dx - adjoint(A) * lambda, x) do rhs, scale
            _adjoint_solve(
                cache, rhs, A_adj; rhs_scale = scale, use_override, fell_back, A_fwd
            )
        end
        term === nothing ? nothing : reverse(term)
    end
    return residual_term, nullspace_term
end

function _scaled_pullback_term(solve_factor, fixed_factor, rhs)
    (iszero(fixed_factor) || iszero(rhs)) && return nothing
    solved_factor = solve_factor(rhs, 1)
    if !all(isfinite, solved_factor)
        # Move the fixed factor's scale to the RHS if the unscaled solve overflowed.
        scale = norm(fixed_factor, Inf)
        if 0 < scale < 1
            return fixed_factor ./ scale, solve_factor(scale * rhs, scale)
        end
    end
    return fixed_factor, solved_factor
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
            LinearProblem(A, y), alg;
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
        A_adj = A, use_override = false, fell_back = nothing, A_fwd = nothing
    )
    factors = _nonsquare_pullback_factors(
        cache, A, b, x, lambda, dx; A_adj, use_override, fell_back, A_fwd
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
    _adjoint_solve(cache::LinearCache, b, A = cache.A; rhs_scale = 1, use_override = false, fell_back = nothing, A_fwd = nothing)

Solve `adjoint(A) x = b` for the cache's current `A`, reusing the factorization the
cache already holds when the algorithm has opted into that, and falling back to the
Krylov, default-solver and generic routes otherwise.
"""
function _adjoint_solve(
        cache::LinearCache, b, A = cache.A;
        rhs_scale = 1, use_override = false, fell_back = nothing, A_fwd = nothing
    )
    if use_override && cache.sensealg isa LinearSolveAdjoint &&
            cache.sensealg.linsolve !== missing
        sensealg = cache.sensealg
        alg = sensealg.linsolve
        Pl, Pr = _adjoint_precs(alg, sensealg, cache.Pl, cache.Pr)
        sol = solve(
            LinearProblem(_adjoint_operand(alg, A), b), alg;
            abstol = rhs_scale * cache.abstol, cache.reltol, cache.verbose,
            maxiters = _adjoint_maxiters(cache, A, b), Pl, Pr
        )
        A isa AbstractMatrix && !issquare(A) && _check_pullback_retcode(sol.retcode)
        return sol.u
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
        DefaultAlgorithmChoice.KrylovJL_CRAIGMR,
    )
end

_adjoint_operand(alg, A) = adjoint(A)
function _adjoint_operand(::SupernodalLUFactorization, A)
    # SupernodalLU accesses CSC storage directly, which a lazy adjoint lacks.
    mat = convert(AbstractMatrix, A)
    return issparsematrixcsc(mat) ? copy(adjoint(mat)) : adjoint(A)
end

function _adjoint_solve_result(cache::LinearCache, b, A = cache.A; rhs_scale = 1)
    alg = cache.alg
    cached = _adjoint_factorization_solve(alg, cache.cacheval, A, b)
    cached === nothing || return cached, ReturnCode.Success

    sol = if alg isa AbstractKrylovSubspaceMethod
        Pl, Pr = _adjoint_precs(alg, cache.sensealg, cache.Pl, cache.Pr)
        _adjoint_krylov_solution(
            alg, A, b; abstol = rhs_scale * cache.abstol, cache.reltol, cache.verbose,
            maxiters = _adjoint_maxiters(cache, A, b), Pl, Pr
        )
    elseif _default_adjoint_uses_forward_factors(alg)
        return defaultalg_adjoint_eval(cache, b), ReturnCode.Success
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

# ILU(0)-preconditioned GMRES path for DefaultLinearSolver on large / high-fill
# square CPU SparseMatrixCSC systems with Float32, Float64, ComplexF32, or
# ComplexF64 element types. Falls back cleanly to SupernodalLUFactorization
# (and from there to sparse QR) on ILU(0) breakdown, GMRES non-convergence,
# non-finite values, or residual-check failure.

const _DEFAULT_ILU0_GMRES_RESTART = 30
const _DEFAULT_ILU0_GMRES_MAXITERS = 200

mutable struct _SparseILU0GMRESCache{Tv, Ti <: Integer, Tr, Tb, S}
    precs::ILU0Precs{Tv, Ti, Union{Nothing, ILU0Preconditioner{Tv, Ti}}}
    ws::Union{Nothing, Krylov.GmresWorkspace{Tr, Tb, S}}
    fell_back_to_lu::Bool
    tolerances_updated::Bool

    function _SparseILU0GMRESCache{Tv, Ti, Tr, Tb, S}(
            precs, ws, fell_back_to_lu, tolerances_updated
        ) where {Tv, Ti <: Integer, Tr, Tb, S}
        return new(precs, ws, fell_back_to_lu, tolerances_updated)
    end
end

function _SparseILU0GMRESCache(
        precs::ILU0Precs{Tv, Ti, Union{Nothing, ILU0Preconditioner{Tv, Ti}}},
        ws::Krylov.GmresWorkspace{Tr, Tb, S}, fell_back_to_lu::Bool, tolerances_updated::Bool
    ) where {Tv, Ti <: Integer, Tr, Tb, S}
    return _SparseILU0GMRESCache{Tv, Ti, Tr, Tb, S}(precs, ws, fell_back_to_lu, tolerances_updated)
end

function _make_sparse_ilu0_gmres_placeholder(::Type{Tv}) where {Tv}
    return _SparseILU0GMRESCache{Tv, Int, real(Tv), Tv, Vector{Tv}}(
        ILU0Precs{Tv, Int}(), nothing, false, false
    )
end

const PREALLOCATED_SPARSE_ILU0_GMRES_F64 = _make_sparse_ilu0_gmres_placeholder(Float64)
const PREALLOCATED_SPARSE_ILU0_GMRES_F32 = _make_sparse_ilu0_gmres_placeholder(Float32)
const PREALLOCATED_SPARSE_ILU0_GMRES_C64 = _make_sparse_ilu0_gmres_placeholder(ComplexF64)
const PREALLOCATED_SPARSE_ILU0_GMRES_C32 = _make_sparse_ilu0_gmres_placeholder(ComplexF32)

@inline function _is_shared_sparse_ilu0_gmres_placeholder(sc::_SparseILU0GMRESCache)
    return sc === PREALLOCATED_SPARSE_ILU0_GMRES_F64 ||
        sc === PREALLOCATED_SPARSE_ILU0_GMRES_F32 ||
        sc === PREALLOCATED_SPARSE_ILU0_GMRES_C64 ||
        sc === PREALLOCATED_SPARSE_ILU0_GMRES_C32
end

@inline function _shared_sparse_ilu0_gmres_placeholder(::Type{Float64})
    return PREALLOCATED_SPARSE_ILU0_GMRES_F64
end
@inline function _shared_sparse_ilu0_gmres_placeholder(::Type{Float32})
    return PREALLOCATED_SPARSE_ILU0_GMRES_F32
end
@inline function _shared_sparse_ilu0_gmres_placeholder(::Type{ComplexF64})
    return PREALLOCATED_SPARSE_ILU0_GMRES_C64
end
@inline function _shared_sparse_ilu0_gmres_placeholder(::Type{ComplexF32})
    return PREALLOCATED_SPARSE_ILU0_GMRES_C32
end

function _fresh_sparse_ilu0_gmres_cache(
        ::_SparseILU0GMRESCache{Tv, Ti, Tr, Tb, S}
    ) where {Tv, Ti, Tr, Tb, S}
    return _SparseILU0GMRESCache{Tv, Ti, Tr, Tb, S}(
        ILU0Precs{Tv, Ti}(), nothing, false, false
    )
end

function _init_sparse_ilu0_gmres_cacheval(
        alg::DefaultLinearSolver, A::SparseMatrixCSC{Tv, Ti}, b::StridedVector{Tb}
    ) where {Tv <: BLASELTYPES, Ti <: Integer, Tb <: BLASELTYPES}
    S = Krylov.ktypeof(b)
    if alg.alg !== DefaultAlgorithmChoice.KrylovJL_GMRES_ILU0 &&
            Ti === Int && Tb === Tv && S === Vector{Tv}
        return _shared_sparse_ilu0_gmres_placeholder(Tv)
    end
    return _SparseILU0GMRESCache{Tv, Ti, real(Tb), Tb, S}(
        ILU0Precs{Tv, Ti}(), nothing, false, false
    )
end

function _reset_sparse_ilu0_gmres!(sc::_SparseILU0GMRESCache)
    _is_shared_sparse_ilu0_gmres_placeholder(sc) || (sc.fell_back_to_lu = false)
    return nothing
end

function _mark_sparse_ilu0_gmres_tol_updated!(sc::_SparseILU0GMRESCache)
    _is_shared_sparse_ilu0_gmres_placeholder(sc) || (sc.tolerances_updated = true)
    return nothing
end

function _resize_sparse_ilu0_gmres!(sc::_SparseILU0GMRESCache)
    if !_is_shared_sparse_ilu0_gmres_placeholder(sc)
        sc.ws = nothing
        sc.precs.precon = nothing
        sc.fell_back_to_lu = false
    end
    return nothing
end

@inline _default_sparse_gmres_tol(::Type{Float64}) = 1.0e-12
@inline _default_sparse_gmres_tol(::Type{Float32}) = 5.0f-6
@inline _default_sparse_gmres_tol(::Type{T}) where {T} = min(default_tol(T), eps(T)^(3 / 4))

@inline function _sparse_ilu0_gmres_tolerances(
        cache::LinearCache, sc::_SparseILU0GMRESCache
    )
    Ttol = typeof(cache.reltol)
    dtol = default_tol(Ttol)
    if !sc.tolerances_updated && cache.reltol == dtol && cache.abstol == dtol
        t = _default_sparse_gmres_tol(Ttol)
        return t, t
    end
    return float(cache.abstol), float(cache.reltol)
end

function _run_supernodal_lu_subsolve!(cache::LinearCache, alg::DefaultLinearSolver)
    snlu_alg = DefaultLinearSolver(
        DefaultAlgorithmChoice.SupernodalLUFactorization;
        safetyfallback = alg.safetyfallback,
        residualsafety = alg.residualsafety
    )
    setfield!(cache, :alg, snlu_alg)
    sol = try
        SciMLBase.solve!(cache, SupernodalLUFactorization())
    finally
        setfield!(cache, :alg, alg)
    end
    return _default_sparse_lu_solve_with_fallback(cache, alg, sol)
end

function _do_sparse_ilu0_lu_fallback(
        cache::LinearCache, alg::DefaultLinearSolver, sc::_SparseILU0GMRESCache
    )
    cache.isfresh = true
    sc.fell_back_to_lu = true
    return _run_supernodal_lu_subsolve!(cache, alg)
end

function _ensure_gmres_workspace!(
        sc::_SparseILU0GMRESCache{Tv, Ti, Tr, Tb, S}, A, b, memory::Int
    ) where {Tv, Ti, Tr, Tb, S}
    ws = sc.ws
    m, n = size(A)
    if ws === nothing || ws.m != m || ws.n != n || length(ws.V) != memory
        ws = Krylov.GmresWorkspace(A, b; memory)
        sc.ws = ws
    end
    return ws
end

function _solve_default_sparse_ilu0_gmres!(cache::LinearCache, alg::DefaultLinearSolver)
    sc = getfield(cache.cacheval, :KrylovJL_GMRES_ILU0)
    if sc === nothing
        if alg.safetyfallback
            @SciMLMessage(
                "ILU(0)-GMRES workspace unavailable for this matrix/RHS type, falling back to SupernodalLUFactorization.",
                cache.verbose, :default_lu_fallback
            )
            cache.isfresh = true
            return _run_supernodal_lu_subsolve!(cache, alg)
        else
            return SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing;
                retcode = ReturnCode.Failure, iters = 0, stats = nothing
            )
        end
    end

    if _is_shared_sparse_ilu0_gmres_placeholder(sc)
        sc = _fresh_sparse_ilu0_gmres_cache(sc)
        setfield!(cache.cacheval, :KrylovJL_GMRES_ILU0, sc)
    end

    if sc.fell_back_to_lu && !cache.isfresh
        return _run_supernodal_lu_subsolve!(cache, alg)
    end

    if cache.isfresh
        sc.fell_back_to_lu = false
    end

    A = convert(AbstractMatrix, cache.A)
    P = if sc.precs.precon === nothing || cache.isfresh || cache.precsisfresh
        Pnew, _ = sc.precs(A, cache.p)
        Pnew
    else
        sc.precs.precon
    end

    if P === nothing || !issuccess(P)
        if alg.safetyfallback
            @SciMLMessage(
                "ILU(0) preconditioner factorization failed, falling back to SupernodalLUFactorization.",
                cache.verbose, :default_lu_fallback
            )
            return _do_sparse_ilu0_lu_fallback(cache, alg, sc)
        else
            cache.precsisfresh = false
            cache.isfresh = false
            return SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing;
                retcode = ReturnCode.Failure, iters = 0, stats = nothing
            )
        end
    end

    memory = min(_DEFAULT_ILU0_GMRES_RESTART, size(A, 1))
    ws = _ensure_gmres_workspace!(sc, A, cache.b, memory)
    cache.precsisfresh = false
    cache.isfresh = false

    atol, rtol = _sparse_ilu0_gmres_tolerances(cache, sc)
    itmax = cache.maxiters == length(cache.b) ?
        min(cache.maxiters, _DEFAULT_ILU0_GMRES_MAXITERS) : cache.maxiters
    krylov_verbose = verbosity_to_int(cache.verbose.KrylovJL_verbosity)

    Krylov.gmres!(
        ws, A, cache.b;
        N = P, ldiv = true,
        atol = atol, rtol = rtol, itmax = itmax,
        restart = true, verbose = krylov_verbose
    )

    xsol = ws.x
    stats = ws.stats
    converged = stats.solved
    finite_ok = converged && all(isfinite, xsol)

    resid_ok = false
    if finite_ok
        r = cache.cacheval.residual_buf
        if length(r) != length(cache.b)
            r = similar(cache.b)
            setfield!(cache.cacheval, :residual_buf, r)
        end
        mul!(r, A, xsol)
        r .-= cache.b
        rnorm = norm(r)
        bnorm = norm(cache.b)
        tol_limit = 10 * (atol + rtol * bnorm)
        resid_ok = isfinite(rnorm) && rnorm <= tol_limit
    end

    if resid_ok
        copyto!(cache.u, xsol)
        return SciMLBase.build_linear_solution(
            alg, cache.u, nothing, nothing;
            retcode = ReturnCode.Success, iters = stats.niter, stats = nothing
        )
    end

    if alg.safetyfallback
        if !converged
            @SciMLMessage(
                "ILU(0)-GMRES failed to converge within maxiters, falling back to SupernodalLUFactorization.",
                cache.verbose, :default_lu_fallback
            )
        elseif !finite_ok
            @SciMLMessage(
                "ILU(0)-GMRES produced non-finite values, falling back to SupernodalLUFactorization.",
                cache.verbose, :default_lu_fallback
            )
        else
            @SciMLMessage(
                "ILU(0)-GMRES residual check failed, falling back to SupernodalLUFactorization.",
                cache.verbose, :default_lu_fallback
            )
        end
        return _do_sparse_ilu0_lu_fallback(cache, alg, sc)
    end

    all(isfinite, xsol) && copyto!(cache.u, xsol)
    retcode = if !converged
        if stats.status == "maximum number of iterations exceeded"
            ReturnCode.MaxIters
        else
            ReturnCode.ConvergenceFailure
        end
    elseif !finite_ok
        ReturnCode.Failure
    else
        ReturnCode.APosterioriSafetyFailure
    end
    return SciMLBase.build_linear_solution(
        alg, cache.u, nothing, nothing;
        retcode, iters = stats.niter, stats = nothing
    )
end

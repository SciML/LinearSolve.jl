"""
    LinearSolve.supports_diagonal_mass_matrix(alg::SciMLLinearSolveAlgorithm)

Whether the solver can reuse a reduction for a `WOperator` with a `Diagonal`
mass matrix, including index-1 systems with algebraic rows. Defaults to `false`.
"""
supports_diagonal_mass_matrix(::SciMLLinearSolveAlgorithm) = false
supports_diagonal_mass_matrix(::LHLFactorization) = true

struct LHLSchur{T, M}
    d::Vector{Int}
    a::Vector{Int}
    # Factors of Diagonal(row) * Jaa * Diagonal(col)
    aa::Union{Diagonal{T, Vector{T}}, LU{T, Matrix{T}, Vector{BlasInt}}}
    row::Vector{T}
    col::Vector{T}
    da::M
    ad::M
    # Row scales of the full system, for a residual check independent of units
    weight::Vector{T}
    rhs_d::Vector{T}
    rhs_a::Vector{T}
end

include("lhl_product.jl")

mutable struct LHLDiagonalCache{WS, J, T, M, D, G}
    ws::WS
    jac::Union{Nothing, J}
    mass::D
    gamma::G
    effective::M
    schur::Union{Nothing, LHLSchur{T, M}}
    scale::Vector{T}
    μ::T
    assembled::Bool
    # The algebraic block of this Jacobian cannot be eliminated at any shift.
    rejected::Bool
    residual::Vector{T}
    solution::Vector{T}
    product::Union{Nothing, LHLProduct{T}}
end

function _lhl_matrix(J, T)
    if issparsematrixcsc(J)
        csc = make_SparseMatrixCSC(J)
        Ti = eltype(rowvals(csc))
        # Retaining stored and cancelled zeros during Schur fill or diagonal
        # insertion can exceed narrow CSC index types even when the input fits.
        m, n = size(csc)
        if isbitstype(Ti) && typemax(Ti) < typemax(Int) && Int128(m) * Int128(n) + 1 > typemax(Ti)
            Ti = Int
        end
        return convert(SparseArrays.SparseMatrixCSC{T, Ti}, csc)
    end
    return convert(Matrix{T}, J)
end

function _lhl_reduction(S, alg)
    ws = _lhl_workspace(S, eltype(S), alg)
    # Sparse analysis already performs the numeric reduction.
    issparsematrixcsc(S) || _lhl_do_reduce!(ws, S, alg)
    return ws
end

function _lhl_diagonal_cache(original, A, u, alg)
    m = collect(A.mass_matrix.diag)
    T = promote_type(eltype(original), eltype(A), eltype(u), eltype(m), typeof(A.gamma))
    J = _lhl_matrix(original, T)
    S, plan, scale, μ, assembled, rejected = _lhl_plan(J, m, A.gamma, alg)
    ws = _lhl_reduction(S, alg)
    _lhl_load_shift!(ws, -(μ / A.gamma), one(T))
    c = LHLDiagonalCache{typeof(ws), typeof(original), T, typeof(J), typeof(m), typeof(A.gamma)}(
        ws, original, m, A.gamma, S, plan, scale, μ, assembled, rejected,
        zeros(T, length(m)), eltype(u) === T ? T[] : zeros(T, length(m)), nothing
    )
    _lhl_refresh_product!(c, A, alg, true)
    _lhl_claim!(A)
    return c
end

function _lhl_foreach(f, J)
    if issparsematrixcsc(J)
        rows, values, colptr = rowvals(J), nonzeros(J), getcolptr(J)
        @inbounds for j in axes(J, 2), k in colptr[j]:(colptr[j + 1] - 1)
            f(Int(rows[k]), j, values[k])
        end
    else
        @inbounds for j in axes(J, 2), i in axes(J, 1)
            f(i, j, J[i, j])
        end
    end
    return nothing
end

# Powers of two that bring the largest entry of every row and column near one.
# Algebraic rows and columns scale freely. A differential variable scales by a
# similarity, which leaves the mass matrix and therefore the shift unchanged.
function _lhl_scales(J, mass; sweeps = 4)
    R = real(eltype(J))
    n = length(mass)
    row, col = ones(R, n), ones(R, n)
    rowmax, colmax = zeros(R, n), zeros(R, n)
    pow2(x) = exp2(round(log2(x)))
    usable(x) = isfinite(x) && x > 0
    # Dense Jacobians are often mostly zero, so list the entries once.
    entries = Tuple{Int, Int, R}[]
    _lhl_foreach(J) do i, j, v
        # A similarity does not change the diagonal.
        iszero(v) || (i == j && !iszero(mass[i])) || push!(entries, (i, j, abs(v)))
        return
    end
    for _ in 1:sweeps
        fill!(rowmax, 0)
        fill!(colmax, 0)
        for (i, j, v) in entries
            a = row[i] * v * col[j]
            rowmax[i] = max(rowmax[i], a)
            colmax[j] = max(colmax[j], a)
        end
        for i in 1:n
            if iszero(mass[i])
                usable(rowmax[i]) && (row[i] /= pow2(sqrt(rowmax[i])))
                usable(colmax[i]) && (col[i] /= pow2(sqrt(colmax[i])))
            elseif usable(rowmax[i]) && usable(colmax[i])
                # Half a step: both ends of an entry move in the same sweep.
                col[i] *= pow2(sqrt(sqrt(rowmax[i] / colmax[i])))
                row[i] = inv(col[i])
            end
        end
    end
    usable_all = all(usable, row) && all(usable, col)
    return usable_all ? (row, col) : (ones(R, n), ones(R, n))
end

# Eliminate Jaa once per Jacobian: xa = Jaa \ rhs_a - (Jaa \ Jad) * xd.
# The same factors act on every right-hand side and refinement correction.
function _lhl_schur(J, mass, alg)
    T = eltype(J)
    R = real(T)
    a = findall(iszero, mass)
    d = findall(!iszero, mass)
    row, col = _lhl_scales(J, mass)
    ra, ca = row[a], col[a]
    aa = J[a, a]
    da = J[d, a]
    ad = J[a, d]
    # Tiny algebraic pivots relative to either coupling cause cancellation
    # when recovering xa, even if the full shifted matrix is well-conditioned.
    # Compare them in scaled variables, because the units of J are arbitrary.
    largest = zero(R)
    _lhl_foreach(J) do i, j, v
        if iszero(mass[i]) || iszero(mass[j])
            largest = max(largest, row[i] * abs(v) * col[j])
        end
        return
    end
    # A relative error e of the elimination leaves about e^2 after one
    # refinement step, and every solve checks its residual.
    tol = eps(R)^(alg.refine > 0 ? R(3 // 4) : R(1 // 2)) * largest
    if LinearAlgebra.isdiag(aa)
        F = Diagonal(Vector(LinearAlgebra.diag(aa)) .* ra .* ca)
        minimum(abs, F.diag) > tol || return nothing
    else
        F = lu!(ra .* Matrix(aa) .* transpose(ca); check = false)
        issuccess(F) || return nothing
        # Even unit pivots can hide exponential inverse growth. Check once
        # per reduction and retain the factors for all solves.
        LinearAlgebra.opnorm(inv(F), Inf) * tol < 1 || return nothing
    end
    if F isa Diagonal
        LinearAlgebra.lmul!(Diagonal(ra), ad)
        ldiv!(F, ad)
        LinearAlgebra.lmul!(Diagonal(ca), ad)
    else
        ad = convert(typeof(ad), ca .* (F \ (ra .* Matrix(ad))))
    end
    S = _lhl_sparse_sub(J[d, d], da * ad)
    plan = LHLSchur{T, typeof(da)}(
        d, a, F, ra, ca, da, ad, row, zeros(T, length(d)), zeros(T, length(a))
    )
    return S, plan
end

_lhl_scalar(m) = isempty(m) || all(==(first(m)), m)

_lhl_cancellation(J, m, γ) = _lhl_cancellation(J, m, γ, eltype(J))

function _lhl_cancellation(J, m, γ, ::Type{T}) where {T}
    tol = sqrt(eps(real(T)))
    for i in eachindex(m)
        iszero(m[i]) && continue
        shift = convert(T, m[i]) / γ
        abs(J[i, i] - shift) <= tol * abs(shift) && return true
    end
    return false
end

# SparseArrays subtraction drops stored and cancelled zeros, which breaks CSC
# pattern reuse across numeric refreshes in diagonal-mass LHL solves.
# The SparseMatrixCSC methods live in src/sparsearrays.jl.
_lhl_sparse_sub(A, B) = A - B

function _lhl_assembled(J, m, γ)
    return convert(typeof(J), J - Diagonal(convert.(eltype(J), m) ./ γ))
end

function _lhl_same_pattern(S, old)
    S === old && return true
    return issparsematrixcsc(S) ? _same_structure(S, old) : size(S) == size(old)
end

function _lhl_plan(J, m, γ, alg, old = nothing; eliminate = true)
    length(m) == size(J, 1) || throw(DimensionMismatch("mass and Jacobian sizes differ"))
    T = eltype(J)
    # Even a constant shift can make J*x and M*x/γ cancel to a spurious
    # zero residual. Subtract the coefficients before multiplying instead.
    if _lhl_cancellation(J, m, γ)
        return _lhl_assembled(J, m, γ), nothing, T[], zero(T), true, false
    end
    if _lhl_scalar(m)
        # Sparse LHL retains its input. Own its structure across dropzeros!(J).
        S = J
        if issparsematrixcsc(J)
            if old !== nothing && _lhl_same_pattern(J, old)
                copyto!(nonzeros(old), nonzeros(J))
                S = old
            else
                S = copy(J)
            end
        end
        return S, nothing, T[], isempty(m) ? zero(T) : T(first(m)), false, false
    end
    d = filter(!iszero, convert.(T, m))
    lo, hi = extrema(abs, d)
    rejected = false
    if lo > sqrt(eps(real(T))) * hi
        result = length(d) == length(m) ? (copy(J), nothing) :
            eliminate ? _lhl_schur(J, m, alg) : nothing
        rejected = result === nothing
        if result !== nothing
            S, plan = result
            # Bound every row multiplier by one, including on subsequent RHSs.
            scale = lo ./ d
            LinearAlgebra.lmul!(Diagonal(scale), S)
            values = issparsematrixcsc(S) ? nonzeros(S) : S
            if all(isfinite, values)
                return convert(typeof(J), S), plan, scale, T(lo), false, false
            end
        end
    end
    return _lhl_assembled(J, m, γ), nothing, T[], zero(T), true, rejected
end

@inline _lhl_same_mass(a, b) = a == b
function _lhl_same_mass(a::Vector{T}, b::Vector{T}) where {T <: Union{Float32, Float64}}
    length(a) == length(b) || return false
    same = true
    @inbounds @simd for i in eachindex(a, b)
        same &= a[i] == b[i]
    end
    return same
end

function _lhl_sync!(c::LHLDiagonalCache, A, alg, isfresh)
    original = _lhl_jacobian(A)
    m, γ = A.mass_matrix.diag, A.gamma
    fresh = c.jac !== original || jacobian_stale(A)
    changed = !_lhl_same_mass(c.mass, m)
    fresh || changed || c.gamma != γ || return c.ws
    T = eltype(c.residual)
    rebuild = fresh || c.assembled || (changed && (!isempty(c.scale) || length(m) != length(c.mass) || !_lhl_scalar(m)))
    rebuild = rebuild || _lhl_cancellation(original, m, γ, T)
    # A failed reduction or shift must force fresh analysis on the next solve.
    invalid = c.jac === nothing
    c.jac = nothing
    if rebuild
        if !invalid && !c.assembled && c.schur === nothing && isempty(c.scale) &&
                issparsematrixcsc(original) && _lhl_scalar(m) &&
                eltype(original) === T && length(m) == size(c.effective, 1) &&
                _lhl_same_pattern(make_SparseMatrixCSC(original), c.effective) &&
                !_lhl_cancellation(original, m, γ, T)
            copyto!(nonzeros(c.effective), nonzeros(make_SparseMatrixCSC(original)))
            _lhl_do_reduce!(c.ws, c.effective, alg)
            c.μ = isempty(m) ? zero(T) : T(first(m))
            _lhl_refresh_product!(c, A, alg, false)
        else
            J = _lhl_matrix(original, T)
            # Only a new Jacobian or mass matrix can lift a rejection.
            eliminate = fresh || changed || invalid || !c.rejected
            S, plan, scale, μ, assembled, rejected = _lhl_plan(J, m, γ, alg, c.effective; eliminate)
            c.rejected = rejected
            new_pattern = !_lhl_same_pattern(S, c.effective)
            if invalid || new_pattern
                c.ws = _lhl_reduction(S, alg)
            else
                _lhl_do_reduce!(c.ws, S, alg)
            end
            analyze = invalid || new_pattern || c.assembled || c.schur !== nothing
            c.effective, c.schur, c.scale, c.μ, c.assembled = S, plan, scale, μ, assembled
            _lhl_refresh_product!(c, A, alg, analyze)
        end
    elseif changed
        c.μ = first(m)
    end
    _lhl_load_shift!(c.ws, -(c.μ / γ), one(T))
    changed && copyto!(c.mass, m)
    c.gamma = γ
    c.jac = original
    _lhl_claim!(A)
    return c.ws
end

function _lhl_diagonal_ldiv!(x, c)
    s = c.schur
    if s === nothing
        isempty(c.scale) || (x .*= c.scale)
        return lhl_ldiv!(x, c.ws)
    end
    copyto!(s.rhs_a, view(x, s.a))
    s.rhs_a .*= s.row
    ldiv!(s.aa, s.rhs_a)
    s.rhs_a .*= s.col
    copyto!(s.rhs_d, view(x, s.d))
    mul!(s.rhs_d, s.da, s.rhs_a, -1, 1)
    s.rhs_d .*= c.scale
    lhl_ldiv!(s.rhs_d, c.ws)
    mul!(s.rhs_a, s.ad, s.rhs_d, -1, 1)
    copyto!(view(x, s.d), s.rhs_d)
    copyto!(view(x, s.a), s.rhs_a)
    return x
end

function _lhl_solve!(Y::AbstractMatrix, c::LHLDiagonalCache, A, B, alg)
    for j in axes(B, 2)
        rc = _lhl_solve!(view(Y, :, j), c, A, view(B, :, j), alg)
        rc == ReturnCode.Success || return rc
    end
    return ReturnCode.Success
end

function _lhl_residual!(r, c, A, x, b)
    if !c.assembled && !isnothing(A.jacvec)
        # Preserve the callback's output prototype, including for a view
        # or range as mass storage. Verify its correction separately below.
        mul!(r, A, x)
        @. r = b - r
        return r
    end
    return _lhl_matrix_residual!(r, c, A, x, b)
end

function _lhl_matrix_residual!(r, c, A, x, b)
    if c.assembled
        mul!(r, c.effective, x, one(eltype(r)), zero(eltype(r)))
        @. r = b - r
        return r
    else
        p = c.product
        if p !== nothing && x isa Vector{eltype(r)} && b isa Vector{eltype(r)}
            _lhl_product_mul!(r, p, rowvals(c.effective), x)
        else
            mul!(r, _lhl_jacobian(A), x, one(eltype(r)), zero(eltype(r)))
        end
    end
    if isempty(c.scale)
        shift = c.μ / c.gamma
        @. r = b - (r - shift * x)
    else
        T = eltype(r)
        @. r = b - (r - (T(c.mass) / c.gamma) * x)
    end
    return r
end

function _lhl_retry!(x, c, b, alg)
    K = _lhl_assembled(_lhl_matrix(c.jac, eltype(x)), c.mass, c.gamma)
    rhs = convert(Vector{eltype(x)}, b)
    s = solve(LinearProblem(K, rhs), alg)
    SciMLBase.successful_retcode(s) || return s.retcode
    copyto!(x, s.u)
    mul!(c.residual, K, x)
    c.residual .-= b
    return _lhl_accurate(c, c.residual, b) ? ReturnCode.Success : ReturnCode.Failure
end

function _lhl_accurate(c, r, b)
    if c.schur === nothing
        err, size = LinearAlgebra.norm(r, Inf), LinearAlgebra.norm(b, Inf)
    else
        w = c.schur.weight
        err = mapreduce((w, r) -> abs(w * r), max, w, r)
        size = mapreduce((w, b) -> abs(w * b), max, w, b)
    end
    return isfinite(err) && err <= sqrt(eps(real(eltype(r)))) * size
end

function _lhl_solve!(y::AbstractVector, c::LHLDiagonalCache, A, b, alg)
    x = eltype(y) === eltype(c.residual) ? y : c.solution
    _lhl_diagonal_ldiv!(copyto!(x, b), c)
    r = c.residual
    # A chain in a reduced subsystem does not validate the full DAE.
    steps = c.assembled || c.schur !== nothing ? alg.refine : _lhl_refinement(alg, c.ws)
    for _ in 1:steps
        _lhl_residual!(r, c, A, x, b)
        _lhl_diagonal_ldiv!(r, c)
        x .+= r
    end
    # Roundoff in the Schur complement can hide an exactly singular shift.
    accurate = isempty(c.scale) || _lhl_accurate(c, _lhl_residual!(r, c, A, x, b), b)
    # A callback may round either J*x or inv(gamma). Check its correction
    # against the matrix, including for constant diagonals. A failed
    # callback check alone is not evidence that the reduction is unsafe.
    if !c.assembled && !isnothing(A.jacvec) && (steps > 0 || !accurate)
        accurate = _lhl_accurate(c, _lhl_matrix_residual!(r, c, A, x, b), b)
        if !accurate && steps > 0
            _lhl_diagonal_ldiv!(r, c)
            x .+= r
            accurate = _lhl_accurate(c, _lhl_matrix_residual!(r, c, A, x, b), b)
        end
    end
    if !accurate
        rc = _lhl_retry!(x, c, b, alg)
        rc == ReturnCode.Success || return rc
    end
    x === y || copyto!(y, x)
    return ReturnCode.Success
end

function _update_gamma!(cache::LinearCache, c::LHLDiagonalCache, A::WOperator)
    if cache.isfresh || jacobian_stale(A) || c.jac !== _lhl_jacobian(A) || !_lhl_same_mass(c.mass, A.mass_matrix.diag)
        cache.isfresh = true
    else
        _lhl_sync!(c, A, cache.alg, false)
    end
    return cache
end

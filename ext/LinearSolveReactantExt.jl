module LinearSolveReactantExt

using LinearAlgebra: LinearAlgebra, UnitLowerTriangular, UnitUpperTriangular, ldiv!
using LinearSolve: LinearSolve, DirectLdiv!, LUFactorization, OperatorAssumptions,
    SVDFactorization
using Reactant: Reactant
using SciMLBase: SciMLBase, LinearProblem, LinearSolution, ReturnCode

Reactant._parent_type(::Type{T}) where {T <: LinearSolution} = T

const NATIVE_LU_SVD_SUPPORTED = Base.pkgversion(Reactant) >= v"0.2.323"

algorithm_name(alg) = isnothing(alg) ? "the default algorithm" : nameof(typeof(alg))

function _supports_native_lu_svd(prob, args, kwargs)
    NATIVE_LU_SVD_SUPPORTED || return false
    length(args) <= 1 && isempty(kwargs) && isempty(prob.kwargs) &&
        prob.u0 === nothing && !isempty(prob.b) || return false
    prob.A isa Reactant.TracedRArray{<:Any, 2} &&
        prob.b isa Reactant.TracedRArray && ndims(prob.b) <= 2 || return false
    T = eltype(prob.A)
    T === eltype(prob.b) && T === promote_type(real(T), Float32) || return false
    alg = isempty(args) ? nothing : first(args)
    return alg === nothing ||
        (
        alg isa LUFactorization && size(prob.A, 1) == size(prob.A, 2) &&
            alg.pivot isa LinearAlgebra.RowMaximum && !alg.residualsafety
    ) ||
        (alg isa SVDFactorization && !alg.full && alg.alg === nothing)
end

function solve_route(prob, inputs, args, kwargs)
    alg = isempty(args) ? nothing : first(args)
    if prob.A isa Union{UnitLowerTriangular, UnitUpperTriangular}
        # Promotion checks for real, at-least-single precision without unwrapping a traced scalar.
        T = eltype(prob.A)
        if alg isa DirectLdiv! && length(args) == 1 && isempty(kwargs) &&
                isempty(prob.kwargs) && prob.u0 === nothing &&
                parent(prob.A) isa DenseMatrix && prob.b isa DenseVecOrMat &&
                T === eltype(prob.b) && T === promote_type(real(T), Float32)
            return :triangular
        end
        throw(
            ArgumentError(
                "Reactant cannot lower $(algorithm_name(alg)) for a unit-triangular matrix with these operands or options. " *
                    "Use DirectLdiv!() with matching Float32 or Float64 dense traced arrays, " *
                    "a vector or matrix right-hand side, and default solve options."
            )
        )
    end
    _supports_native_lu_svd(prob, args, kwargs) && return :lu_svd
    if !applicable(Reactant.Ops.julia_callback, identity, (), inputs...)
        throw(
            ArgumentError(
                "Reactant cannot lower $(algorithm_name(alg)) with A::$(typeof(prob.A)) and b::$(typeof(prob.b)). " *
                    "The Julia callback requires dense traced buffers for A, b, and any initial guess."
            )
        )
    end
    return :callback
end

function _svd_solve(A, b)
    F = LinearAlgebra.svd(A)
    S = F.S
    tol = eps(real(eltype(S))) * maximum(S)
    keep = S .> tol
    safe_S = ifelse.(keep, S, one(eltype(S)))
    invS = ifelse.(keep, inv.(safe_S), zero(eltype(S)))
    return F.Vt' * (invS .* (F.U' * b))
end

function _zero_rhs(A, b)
    return fill!(similar(b, (size(A, 2), Base.tail(size(b))...)), zero(eltype(b)))
end

function _lu_backward_ok(A, b, u)
    T = real(eltype(b))
    tol = T(64) * T(max(size(A)...)) * eps(T)
    normA = maximum(abs, A)
    safe_normA = ifelse(iszero(normA), one(T), normA)
    A_scaled = A ./ safe_normA
    b_scaled = b ./ safe_normA
    if ndims(b) == 1
        scale = max(maximum(abs, u), maximum(abs, b_scaled))
        safe_scale = ifelse(iszero(scale), one(T), scale)
        r_scaled = A_scaled * (u ./ safe_scale) .- b_scaled ./ safe_scale
        return all(isfinite, u) & (maximum(abs, r_scaled) <= tol)
    else
        scale = max.(maximum(abs, u; dims = 1), maximum(abs, b_scaled; dims = 1))
        safe_scale = ifelse.(iszero.(scale), one(T), scale)
        r_scaled = A_scaled * (u ./ safe_scale) .- b_scaled ./ safe_scale
        return all(isfinite, u) & all(maximum(abs, r_scaled; dims = 1) .<= tol)
    end
end

function _square_solve(A, b, alg)
    F = LinearAlgebra.lu(A; check = false)
    ok = LinearAlgebra.issuccess(F)
    u_lu = F \ b
    good_lu = ok & _lu_backward_ok(A, b, u_lu)
    if alg isa LUFactorization
        u = ifelse.(ok, u_lu, _zero_rhs(A, b))
        # Guard against XLA triangular_solve losing backward accuracy on tiny pivots when info == 0.
        Reactant.@trace track_numbers = false if ok & !good_lu
            u = _svd_solve(A, b)
        end
        return u
    end
    u = u_lu
    Reactant.@trace track_numbers = false if !good_lu
        u = _svd_solve(A, b)
    end
    return u
end

function _native_lu_svd(A, b, alg)
    finite_A = all(isfinite, A)
    u = _zero_rhs(A, b)
    Reactant.@trace track_numbers = false if finite_A
        if alg isa SVDFactorization || size(A, 1) != size(A, 2)
            u = _svd_solve(A, b)
        else
            u = _square_solve(A, b, alg)
        end
    end
    return u
end

function reactant_solve(prob::LinearProblem, args...; kwargs...)
    inputs = prob.u0 === nothing ? (prob.A, prob.b) : (prob.A, prob.b, prob.u0)
    route = solve_route(prob, inputs, args, kwargs)
    if route === :triangular
        u = if isempty(prob.b)
            order = size(prob.A, 2)
            rhs_rows = size(prob.b, 1)
            rhs_rows == order || throw(
                DimensionMismatch("right-hand side has $rhs_rows rows, but the matrix has order $order")
            )
            copy(prob.b)
        else
            ldiv!(similar(prob.b), prob.A, prob.b)
        end
        return SciMLBase.build_linear_solution(
            only(args), u, nothing, nothing; retcode = ReturnCode.Success
        )
    elseif route === :lu_svd
        alg = isempty(args) ? nothing : first(args)
        # `LinearAlgebra.lu`/`svd` are Reactant overlays (not `TracedRArray` methods), so
        # invoking them from inside `@reactant_overlay` requires `call_with_reactant`.
        # Maintainer-approved (2026-12-26) use of unexported `Reactant.TracedRArray` and
        # `Reactant.call_with_reactant`, gated on `NATIVE_LU_SVD_SUPPORTED` (`Reactant >= 0.2.323`),
        # so dense solves lower natively without `julia_callback` for GPU/AD/batching.
        u = Reactant.call_with_reactant(_native_lu_svd, prob.A, prob.b, alg)
        resolved_alg = alg === nothing ?
            LinearSolve.defaultalg(prob.A, prob.b, OperatorAssumptions(size(prob.A, 1) == size(prob.A, 2))) :
            alg
        # `SciMLBase.LinearSolution.retcode` is strictly typed as `ReturnCode.T`, so it
        # cannot carry a `Reactant.TracedEnum{ReturnCode.T}` yet; matches `:callback`.
        return SciMLBase.build_linear_solution(
            resolved_alg, u, nothing, nothing; retcode = ReturnCode.Success
        )
    end
    output_size = prob.u0 === nothing ? (size(prob.A, 2), Base.tail(size(prob.b))...) :
        size(prob.u0)
    output_eltype = prob.u0 === nothing ? eltype(prob.b) : eltype(prob.u0)
    callback = let prob = prob, args = args, kwargs = kwargs
        function (output, A, b, u0...)
            runtime_prob = isempty(u0) ? SciMLBase.remake(prob; A, b) :
                SciMLBase.remake(prob; A, b, u0 = only(u0))
            sol = SciMLBase.solve(runtime_prob, args...; kwargs...)
            copyto!(output, sol.u)
            return nothing
        end
    end
    u = Reactant.Ops.julia_callback(
        callback, ((output_eltype, output_size),), inputs...
    )
    alg = if isempty(args) || first(args) === nothing
        assump = get(
            kwargs, :assump,
            OperatorAssumptions(size(prob.A, 1) == size(prob.A, 2))
        )
        LinearSolve.defaultalg(prob.A, prob.b, assump)
    else
        first(args)
    end
    return SciMLBase.build_linear_solution(
        alg, u, nothing, nothing; retcode = ReturnCode.Success
    )
end

Reactant.@reactant_overlay function SciMLBase.solve(
        prob::LinearProblem, args...; kwargs...
    )
    return reactant_solve(prob, args...; kwargs...)
end

end

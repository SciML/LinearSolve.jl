module LinearSolveFastLapackInterfaceExt

using LinearSolve: LinearSolve, FastLUFactorization, FastQRFactorization,
    LinearVerbosity, OperatorAssumptions
using SciMLBase: SciMLBase, ReturnCode
using LinearAlgebra: LinearAlgebra, ColumnNorm, LAPACK, NoPivot, ldiv!
using ArrayInterface: ArrayInterface
using Accessors: @set
using FastLapackInterface: FastLapackInterface, LUWs, QRPivotedWs, QRWYWs

struct WorkspaceAndFactors{W, F}
    workspace::W
    factors::F
end

LinearSolve._custom_cache_factorization(
    ::Union{FastLUFactorization, FastQRFactorization}, cacheval::WorkspaceAndFactors
) = cacheval.factors

function LinearSolve.init_cacheval(
        ::FastLUFactorization, A, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    ws = LUWs(A)
    return WorkspaceAndFactors(
        ws, ArrayInterface.lu_instance(convert(AbstractMatrix, A))
    )
end

function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::FastLUFactorization; kwargs...
    )
    A = cache.A
    A = convert(AbstractMatrix, A)
    ws_and_fact = LinearSolve.@get_cacheval(cache, :FastLUFactorization)
    if cache.isfresh
        # we will fail here if A is a different *size* than in a previous version of the same cache.
        # it may instead be desirable to resize the workspace.
        ws_and_fact = @set ws_and_fact.factors = LinearAlgebra.LU(
            LAPACK.getrf!(
                ws_and_fact.workspace,
                A
            )...
        )
        cache.cacheval = ws_and_fact
        if !LinearAlgebra.issuccess(ws_and_fact.factors)
            retcode = ws_and_fact.factors.info > 0 ? ReturnCode.Singular : ReturnCode.Failure
            return SciMLBase.build_linear_solution(alg, cache.u, nothing, nothing; retcode)
        end
        cache.isfresh = false
    end
    y = ldiv!(cache.u, cache.cacheval.factors, cache.b)
    return SciMLBase.build_linear_solution(alg, y, nothing, nothing; retcode = ReturnCode.Success)
end

function _check_fastqr_layout(A)
    if !(A isa StridedMatrix) || stride(A, 1) != 1 ||
            (!isempty(A) && stride(A, 2) < size(A, 1))
        throw(ArgumentError("FastQRFactorization requires column-major storage with contiguous columns"))
    end
    Base.require_one_based_indexing(A)
    return nothing
end

function LinearSolve.init_cacheval(
        alg::FastQRFactorization{NoPivot}, A::AbstractMatrix, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    _check_fastqr_layout(A)
    ws = QRWYWs(A; blocksize = alg.blocksize)
    return WorkspaceAndFactors(
        ws,
        ArrayInterface.qr_instance(convert(AbstractMatrix, A))
    )
end
function LinearSolve.init_cacheval(
        ::FastQRFactorization{ColumnNorm}, A::AbstractMatrix, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    A = convert(AbstractMatrix, A)
    _check_fastqr_layout(A)
    ws = QRPivotedWs(A)
    return WorkspaceAndFactors(ws, LinearAlgebra.QRPivoted(A, ws.τ, ws.jpvt))
end

function _prepare_geqp3_workspace!(ws::QRPivotedWs, A::AbstractMatrix)
    m, n = size(A)
    if length(ws.jpvt) != n || length(ws.τ) != min(m, n)
        resize!(ws, A)
    end
    # geqp3 treats nonzero jpvt entries as fixed-column input flags.
    fill!(ws.jpvt, zero(eltype(ws.jpvt)))
    return ws
end

function LinearSolve.init_cacheval(
        alg::FastQRFactorization, A, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    return init_cacheval(
        alg, convert(AbstractMatrix, A), b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
end

function SciMLBase.solve!(
        cache::LinearSolve.LinearCache, alg::FastQRFactorization{P};
        kwargs...
    ) where {P}
    A = convert(AbstractMatrix, cache.A)
    m, n = size(A)
    b, u = cache.b, cache.u
    if P === ColumnNorm
        size(b, 1) == m ||
            throw(DimensionMismatch("right-hand side has $(size(b, 1)) rows, expected $m"))
        expected_size = (n, Base.tail(size(b))...)
        size(u) == expected_size ||
            throw(DimensionMismatch("solution has size $(size(u)), expected $expected_size"))
    end
    zero_rows = P === ColumnNorm && iszero(m)
    ws_and_fact = LinearSolve.@get_cacheval(cache, :FastQRFactorization)
    if cache.isfresh
        _check_fastqr_layout(A)
        if P === NoPivot
            ws_and_fact = @set ws_and_fact.factors = LinearAlgebra.QRCompactWY(
                LAPACK.geqrt!(
                    ws_and_fact.workspace,
                    A
                )...
            )
        else
            ws = _prepare_geqp3_workspace!(ws_and_fact.workspace, A)
            if zero_rows
                ws.jpvt .= 1:n
            else
                LAPACK.geqp3!(ws, A; resize = false)
            end
            ws_and_fact = @set ws_and_fact.factors = LinearAlgebra.QRPivoted(A, ws.τ, ws.jpvt)
        end
        cache.cacheval = ws_and_fact
        cache.isfresh = false
    end
    y = if zero_rows
        fill!(u, zero(eltype(u)))
    else
        ldiv!(u, cache.cacheval.factors, b)
    end
    return SciMLBase.build_linear_solution(alg, y, nothing, nothing)
end

end

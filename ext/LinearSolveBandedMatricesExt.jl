module LinearSolveBandedMatricesExt

using ArrayInterface: ArrayInterface
using BandedMatrices: BandedMatrices, BandedMatrix
using LinearAlgebra: LinearAlgebra, ColumnNorm, NoPivot, Symmetric, lu, qr, qr!
# The `@eval` loops below generate `init_cacheval` methods for every algorithm type,
# which ExplicitImports cannot see, so they are all imported explicitly here.
using LinearSolve: LinearSolve, LUFactorization, OperatorAssumptions, QRFactorization,
    AppleAccelerateLUFactorization, BunchKaufmanFactorization, CHOLMODFactorization,
    CholeskyFactorization, DiagonalFactorization, GenericLUFactorization,
    KLUFactorization, LDLtFactorization, MKLLUFactorization,
    NormalCholeskyFactorization, RFLUFactorization, SVDFactorization,
    SparspakFactorization, UMFPACKFactorization
import LinearSolve: defaultalg,
    do_factorization, init_cacheval, DefaultLinearSolver,
    DefaultAlgorithmChoice, LinearVerbosity

# Defaults for BandedMatrices
function defaultalg(A::BandedMatrix, b, oa::OperatorAssumptions{Bool})
    if oa.issq
        return DefaultLinearSolver(DefaultAlgorithmChoice.LUFactorization)
    end
    # Both non-square cases go to QR. The underdetermined one is solved through
    # the QR of `Aᵀ`; see `MinNormQR`.
    return DefaultLinearSolver(DefaultAlgorithmChoice.QRFactorization)
end

function defaultalg(
        A::BandedMatrix{T}, b, oa::OperatorAssumptions{Bool}
    ) where {T <: BigFloat}
    return DefaultLinearSolver(DefaultAlgorithmChoice.QRFactorization)
end

function defaultalg(A::Symmetric{<:Number, <:BandedMatrix}, b, ::OperatorAssumptions{Bool})
    return DefaultLinearSolver(DefaultAlgorithmChoice.CholeskyFactorization)
end

# BandedMatrices `qr` doesn't support column pivoting, so convert to dense when
# pivoting is requested (e.g. ColumnNorm fallback from singular LU).
function do_factorization(alg::QRFactorization, A::BandedMatrix, b, u)
    if !(alg.pivot isa NoPivot)
        return qr!(Matrix(A), alg.pivot)
    elseif LinearSolve.is_underdetermined(A)
        # `A \ b` on a wide banded factorization throws "Not implemented", so the
        # solve goes through `Aᵀ`, which is banded too since the bandwidths swap.
        # `alg.inplace` does not apply: `A` itself is not what gets factored.
        return LinearSolve.MinNormQR(qr(BandedMatrix(transpose(A))))
    end
    # `alg.inplace` is deliberately not honoured here. The R of a banded QR has
    # upper bandwidth `l + u`, so factoring into `A`'s own `(l, u)` storage has
    # nowhere to put the fill and drops it, silently returning a wrong answer for
    # square systems and a non-least-squares one for overdetermined ones. `qr`
    # allocates storage of the right bandwidth, so the copy is what makes the
    # result correct rather than an avoidable overhead. See
    # SciML/LinearSolve.jl#1202.
    return qr(A)
end

function do_factorization(alg::LUFactorization, A::BandedMatrix, b, u)
    # Not `lu!`: pivoting fills `l` superdiagonals beyond the ones `A` stores, which
    # `lu` allocates. `alg.pivot` is not forwarded, as in the `solve!` path: a pivot
    # argument makes `lu` return a dense factorization.
    return lu(A; check = false)
end

# For BandedMatrix
for alg in (
        :SVDFactorization, :MKLLUFactorization, :DiagonalFactorization,
        :SparspakFactorization, :KLUFactorization, :UMFPACKFactorization,
        :GenericLUFactorization, :RFLUFactorization, :BunchKaufmanFactorization,
        :CHOLMODFactorization, :NormalCholeskyFactorization, :LDLtFactorization,
        :AppleAccelerateLUFactorization, :CholeskyFactorization,
    )
    @eval begin
        function init_cacheval(
                ::$(alg), ::BandedMatrix, b, u, Pl, Pr, maxiters::Int,
                abstol, reltol, verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
            )
            return nothing
        end
    end
end

function init_cacheval(
        ::LUFactorization, A::BandedMatrix{T}, b, u, Pl, Pr, maxiters::Int,
        abstol, reltol, verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    ) where {T}
    (T <: BigFloat) && return qr(similar(A, 0, 0))
    return lu(similar(A, 0, 0))
end

# `cache.cacheval` is typed from this, and the underdetermined path stores a
# `MinNormQR` rather than a plain `QR`, so the placeholder has to be
# that same wrapper. Square and overdetermined `A` keep the generic instance.
function init_cacheval(
        alg::QRFactorization{NoPivot}, A::BandedMatrix, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    LinearSolve.is_underdetermined(A) ||
        return ArrayInterface.qr_instance(A, alg.pivot)
    return LinearSolve.MinNormQR(qr(BandedMatrix(transpose(similar(A, 0, 0)))))
end

# Column-pivoted QR on BandedMatrix converts to dense, so cache a dense QRPivoted
function init_cacheval(
        ::QRFactorization{ColumnNorm}, A::BandedMatrix, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    return LinearAlgebra.qr(Matrix{eltype(A)}(undef, 0, 0), ColumnNorm())
end

# For Symmetric BandedMatrix
for alg in (
        :SVDFactorization, :MKLLUFactorization, :DiagonalFactorization,
        :SparspakFactorization, :KLUFactorization, :UMFPACKFactorization,
        :GenericLUFactorization, :RFLUFactorization, :BunchKaufmanFactorization,
        :CHOLMODFactorization, :NormalCholeskyFactorization,
        :AppleAccelerateLUFactorization, :QRFactorization, :LUFactorization,
    )
    @eval begin
        function init_cacheval(
                ::$(alg), ::Symmetric{<:Number, <:BandedMatrix}, b, u, Pl,
                Pr, maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
                assumptions::OperatorAssumptions
            )
            return nothing
        end
    end
end

end

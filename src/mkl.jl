"""
    MKLLUFactorization(; residualsafety::Bool = false)

A wrapper over Intel's Math Kernel Library (MKL). Direct calls to MKL's LU routines
(`getrf!` and `getrs!`) in a way that pre-allocates workspace to avoid allocations and does
not require libblastrampoline. Supports `Float32`, `Float64`, `ComplexF32`, and `ComplexF64`
element types.

Use this to guarantee MKL's LU is used regardless of the system BLAS configuration (no
`using MKL` needed), or when benchmarking shows it beats `LUFactorization` on your hardware.
Where MKL is loaded, the default algorithm choice already selects this method for larger
dense BLAS-eltype matrices.

## Keyword Arguments

  - `residualsafety`: If `true`, every solve that (re)factorizes `A` is followed by a
    residual check against a copy of the original matrix. If `‖A*x - b‖` exceeds
    `abstol + reltol * ‖b‖` (the tolerances of the solve), the returned solution has
    `retcode = ReturnCode.APosterioriSafetyFailure`. Defaults to `false`.

!!! note

    MKL is only loaded on x86_64/i686 hosts when the `LoadMKL_JLL` preference is `true`
    (the default, except on AMD EPYC CPUs where it defaults to `false`) and MKL_jll is at
    least version 2022.2. Otherwise `solve!` with this algorithm errors that the MKL binary
    is missing.
"""
struct MKLLUFactorization <: AbstractDenseFactorization
    residualsafety::Bool
end

MKLLUFactorization(; residualsafety::Bool = false) = MKLLUFactorization(residualsafety)

# Check if MKL is available
# MKL_jll < 2022.2 doesn't support the mixed LP64 and ILP64 interfaces that we make use of in LinearSolve
# In particular, the `_64` APIs do not exist
# https://www.intel.com/content/www/us/en/developer/articles/release-notes/onemkl-release-notes-2022.html
@static if !@isdefined(MKL_jll) || !MKL_jll.is_available() ||
        pkgversion(MKL_jll) < v"2022.2"
    __mkl_isavailable() = false
else
    __mkl_isavailable() = true
end

function getrf!(
        A::AbstractMatrix{<:ComplexF64};
        ipiv = similar(A, BlasInt, min(size(A, 1), size(A, 2))),
        info = Ref{BlasInt}(),
        check = false
    )
    __mkl_isavailable() ||
        error("Error, MKL binary is missing but solve is being called. Report this issue")
    require_one_based_indexing(A)
    check && chkfinite(A)
    chkstride1(A)
    m, n = size(A)
    lda = max(1, stride(A, 2))
    if isempty(ipiv)
        ipiv = similar(A, BlasInt, min(size(A, 1), size(A, 2)))
    end
    ccall(
        (@blasfunc(zgetrf_), libmkl_rt), Cvoid,
        (
            Ref{BlasInt}, Ref{BlasInt}, Ptr{ComplexF64},
            Ref{BlasInt}, Ptr{BlasInt}, Ptr{BlasInt},
        ),
        m, n, A, lda, ipiv, info
    )
    chkargsok(info[])
    return A, ipiv, info[], info #Error code is stored in LU factorization type
end

function getrf!(
        A::AbstractMatrix{<:ComplexF32};
        ipiv = similar(A, BlasInt, min(size(A, 1), size(A, 2))),
        info = Ref{BlasInt}(),
        check = false
    )
    __mkl_isavailable() ||
        error("Error, MKL binary is missing but solve is being called. Report this issue")
    require_one_based_indexing(A)
    check && chkfinite(A)
    chkstride1(A)
    m, n = size(A)
    lda = max(1, stride(A, 2))
    if isempty(ipiv)
        ipiv = similar(A, BlasInt, min(size(A, 1), size(A, 2)))
    end
    ccall(
        (@blasfunc(cgetrf_), libmkl_rt), Cvoid,
        (
            Ref{BlasInt}, Ref{BlasInt}, Ptr{ComplexF32},
            Ref{BlasInt}, Ptr{BlasInt}, Ptr{BlasInt},
        ),
        m, n, A, lda, ipiv, info
    )
    chkargsok(info[])
    return A, ipiv, info[], info #Error code is stored in LU factorization type
end

function getrf!(
        A::AbstractMatrix{<:Float64};
        ipiv = similar(A, BlasInt, min(size(A, 1), size(A, 2))),
        info = Ref{BlasInt}(),
        check = false
    )
    __mkl_isavailable() ||
        error("Error, MKL binary is missing but solve is being called. Report this issue")
    require_one_based_indexing(A)
    check && chkfinite(A)
    chkstride1(A)
    m, n = size(A)
    lda = max(1, stride(A, 2))
    if isempty(ipiv)
        ipiv = similar(A, BlasInt, min(size(A, 1), size(A, 2)))
    end
    ccall(
        (@blasfunc(dgetrf_), libmkl_rt), Cvoid,
        (
            Ref{BlasInt}, Ref{BlasInt}, Ptr{Float64},
            Ref{BlasInt}, Ptr{BlasInt}, Ptr{BlasInt},
        ),
        m, n, A, lda, ipiv, info
    )
    chkargsok(info[])
    return A, ipiv, info[], info #Error code is stored in LU factorization type
end

function getrf!(
        A::AbstractMatrix{<:Float32};
        ipiv = similar(A, BlasInt, min(size(A, 1), size(A, 2))),
        info = Ref{BlasInt}(),
        check = false
    )
    __mkl_isavailable() ||
        error("Error, MKL binary is missing but solve is being called. Report this issue")
    require_one_based_indexing(A)
    check && chkfinite(A)
    chkstride1(A)
    m, n = size(A)
    lda = max(1, stride(A, 2))
    if isempty(ipiv)
        ipiv = similar(A, BlasInt, min(size(A, 1), size(A, 2)))
    end
    ccall(
        (@blasfunc(sgetrf_), libmkl_rt), Cvoid,
        (
            Ref{BlasInt}, Ref{BlasInt}, Ptr{Float32},
            Ref{BlasInt}, Ptr{BlasInt}, Ptr{BlasInt},
        ),
        m, n, A, lda, ipiv, info
    )
    chkargsok(info[])
    return A, ipiv, info[], info #Error code is stored in LU factorization type
end

function getrs!(
        trans::AbstractChar,
        A::AbstractMatrix{<:ComplexF64},
        ipiv::AbstractVector{BlasInt},
        B::AbstractVecOrMat{<:ComplexF64};
        info = Ref{BlasInt}()
    )
    __mkl_isavailable() ||
        error("Error, MKL binary is missing but solve is being called. Report this issue")
    require_one_based_indexing(A, ipiv, B)
    LinearAlgebra.LAPACK.chktrans(trans)
    chkstride1(A, B, ipiv)
    n = LinearAlgebra.checksquare(A)
    if n != size(B, 1)
        throw(DimensionMismatch("B has leading dimension $(size(B, 1)), but needs $n"))
    end
    if n != length(ipiv)
        throw(DimensionMismatch("ipiv has length $(length(ipiv)), but needs to be $n"))
    end
    nrhs = size(B, 2)
    ccall(
        (@blasfunc(zgetrs_), libmkl_rt), Cvoid,
        (
            Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt}, Ptr{ComplexF64}, Ref{BlasInt},
            Ptr{BlasInt}, Ptr{ComplexF64}, Ref{BlasInt}, Ptr{BlasInt}, Clong,
        ),
        trans, n, size(B, 2), A, max(1, stride(A, 2)), ipiv, B, max(1, stride(B, 2)), info,
        1
    )
    LinearAlgebra.LAPACK.chklapackerror(BlasInt(info[]))
    return B
end

function getrs!(
        trans::AbstractChar,
        A::AbstractMatrix{<:ComplexF32},
        ipiv::AbstractVector{BlasInt},
        B::AbstractVecOrMat{<:ComplexF32};
        info = Ref{BlasInt}()
    )
    __mkl_isavailable() ||
        error("Error, MKL binary is missing but solve is being called. Report this issue")
    require_one_based_indexing(A, ipiv, B)
    LinearAlgebra.LAPACK.chktrans(trans)
    chkstride1(A, B, ipiv)
    n = LinearAlgebra.checksquare(A)
    if n != size(B, 1)
        throw(DimensionMismatch("B has leading dimension $(size(B, 1)), but needs $n"))
    end
    if n != length(ipiv)
        throw(DimensionMismatch("ipiv has length $(length(ipiv)), but needs to be $n"))
    end
    nrhs = size(B, 2)
    ccall(
        (@blasfunc(cgetrs_), libmkl_rt), Cvoid,
        (
            Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt}, Ptr{ComplexF32}, Ref{BlasInt},
            Ptr{BlasInt}, Ptr{ComplexF32}, Ref{BlasInt}, Ptr{BlasInt}, Clong,
        ),
        trans, n, size(B, 2), A, max(1, stride(A, 2)), ipiv, B, max(1, stride(B, 2)), info,
        1
    )
    LinearAlgebra.LAPACK.chklapackerror(BlasInt(info[]))
    return B
end

function getrs!(
        trans::AbstractChar,
        A::AbstractMatrix{<:Float64},
        ipiv::AbstractVector{BlasInt},
        B::AbstractVecOrMat{<:Float64};
        info = Ref{BlasInt}()
    )
    __mkl_isavailable() ||
        error("Error, MKL binary is missing but solve is being called. Report this issue")
    require_one_based_indexing(A, ipiv, B)
    LinearAlgebra.LAPACK.chktrans(trans)
    chkstride1(A, B, ipiv)
    n = LinearAlgebra.checksquare(A)
    if n != size(B, 1)
        throw(DimensionMismatch("B has leading dimension $(size(B, 1)), but needs $n"))
    end
    if n != length(ipiv)
        throw(DimensionMismatch("ipiv has length $(length(ipiv)), but needs to be $n"))
    end
    nrhs = size(B, 2)
    ccall(
        (@blasfunc(dgetrs_), libmkl_rt), Cvoid,
        (
            Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt},
            Ptr{BlasInt}, Ptr{Float64}, Ref{BlasInt}, Ptr{BlasInt}, Clong,
        ),
        trans, n, size(B, 2), A, max(1, stride(A, 2)), ipiv, B, max(1, stride(B, 2)), info,
        1
    )
    LinearAlgebra.LAPACK.chklapackerror(BlasInt(info[]))
    return B
end

function getrs!(
        trans::AbstractChar,
        A::AbstractMatrix{<:Float32},
        ipiv::AbstractVector{BlasInt},
        B::AbstractVecOrMat{<:Float32};
        info = Ref{BlasInt}()
    )
    __mkl_isavailable() ||
        error("Error, MKL binary is missing but solve is being called. Report this issue")
    require_one_based_indexing(A, ipiv, B)
    LinearAlgebra.LAPACK.chktrans(trans)
    chkstride1(A, B, ipiv)
    n = LinearAlgebra.checksquare(A)
    if n != size(B, 1)
        throw(DimensionMismatch("B has leading dimension $(size(B, 1)), but needs $n"))
    end
    if n != length(ipiv)
        throw(DimensionMismatch("ipiv has length $(length(ipiv)), but needs to be $n"))
    end
    nrhs = size(B, 2)
    ccall(
        (@blasfunc(sgetrs_), libmkl_rt), Cvoid,
        (
            Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt}, Ptr{Float32}, Ref{BlasInt},
            Ptr{BlasInt}, Ptr{Float32}, Ref{BlasInt}, Ptr{BlasInt}, Clong,
        ),
        trans, n, size(B, 2), A, max(1, stride(A, 2)), ipiv, B, max(1, stride(B, 2)), info,
        1
    )
    LinearAlgebra.LAPACK.chklapackerror(BlasInt(info[]))
    return B
end

_get_residualsafety(alg::MKLLUFactorization) = alg.residualsafety

default_alias_A(::MKLLUFactorization, ::Any, ::Any) = false
default_alias_b(::MKLLUFactorization, ::Any, ::Any) = false

const PREALLOCATED_MKL_LU = let
    A = rand(0, 0)
    luinst = ArrayInterface.lu_instance(A), Ref{BlasInt}()
end

function LinearSolve.init_cacheval(
        alg::MKLLUFactorization, A, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    return PREALLOCATED_MKL_LU
end

function LinearSolve.init_cacheval(
        alg::MKLLUFactorization,
        A::DenseMatrix{<:BLASELTYPES}, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    # Ask `lu_instance` about `A` itself so wrapper-specific dispatch can choose
    # the factorization container that `solve!` will store.
    return ArrayInterface.lu_instance(A), Ref{BlasInt}()
end

function SciMLBase.solve!(
        cache::LinearCache, alg::MKLLUFactorization;
        kwargs...
    )
    __mkl_isavailable() ||
        error("Error, MKL binary is missing but solve is being called. Report this issue")
    A = cache.A
    A = convert(AbstractMatrix, A)
    check_safety = alg.residualsafety && cache.isfresh
    needs_backup = check_safety ||
        (cache.alg isa DefaultLinearSolver && cache.alg.safetyfallback && cache.isfresh)
    A_original = needs_backup ? _copy_A_for_safety(cache) : A
    verbose = cache.verbose
    if cache.isfresh
        cacheval = @get_cacheval(cache, :MKLLUFactorization)
        res = getrf!(A; ipiv = cacheval[1].ipiv, info = cacheval[2])
        fact = LU(res[1:3]...), res[4]
        cache.cacheval = fact

        info_value = res[3]

        if info_value != 0
            if verbose.blas_info != SciMLLogging.Silent() ||
                    verbose.blas_errors != SciMLLogging.Silent() ||
                    verbose.blas_invalid_args != SciMLLogging.Silent()
                op_info = get_blas_operation_info(
                    :dgetrf, A, cache.b,
                    condition = verbose.condition_number != SciMLLogging.Silent()
                )
                if cache.verbose.condition_number != Silent()
                    if isinf(op_info.condition_number)
                        @SciMLMessage(
                            "Matrix condition number calculation failed.",
                            cache.verbose, :condition_number
                        )
                    else
                        @SciMLMessage(
                            "Matrix condition number: $(round(op_info.condition_number, sigdigits = 4)) for $(size(A, 1))×$(size(A, 2)) matrix in dgetrf",
                            cache.verbose, :condition_number
                        )
                    end
                end
                verb_option,
                    message = blas_info_msg(
                    :dgetrf, info_value; extra_context = op_info
                )
                @SciMLMessage(message, verbose, verb_option)
            end
        else
            if cache.verbose.blas_success != Silent()
                op_info = get_blas_operation_info(
                    :dgetrf, A, cache.b,
                    condition = verbose.condition_number != SciMLLogging.Silent()
                )
                if cache.verbose.condition_number != Silent()
                    if isinf(op_info.condition_number)
                        @SciMLMessage(
                            "Matrix condition number calculation failed.",
                            cache.verbose, :condition_number
                        )
                    else
                        @SciMLMessage(
                            "Matrix condition number: $(round(op_info.condition_number, sigdigits = 4)) for $(size(A, 1))×$(size(A, 2)) matrix in dgetrf",
                            cache.verbose, :condition_number
                        )
                    end
                end
                @SciMLMessage(
                    "BLAS LU factorization (dgetrf) completed successfully for $(op_info.matrix_size) matrix",
                    cache.verbose, :blas_success
                )
            end
        end

        if !LinearAlgebra.issuccess(fact[1])
            @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
            singular = fact[1].info > 0 && _matrix_allfinite(fact[1].factors)
            retcode = singular ? ReturnCode.Singular : ReturnCode.Failure
            return SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode
            )
        end
        cache.isfresh = false
    end

    A, info = @get_cacheval(cache, :MKLLUFactorization)
    require_one_based_indexing(cache.u, cache.b)
    m, n = size(A, 1), size(A, 2)
    if m > n
        Bc = copy(cache.b)
        getrs!('N', A.factors, A.ipiv, Bc; info)
        if cache.b isa AbstractMatrix
            copyto!(cache.u, @view(Bc[1:n, :]))
        else
            copyto!(cache.u, 1, Bc, 1, n)
        end
    else
        copyto!(cache.u, cache.b)
        getrs!('N', A.factors, A.ipiv, cache.u; info)
    end

    if check_safety
        failed = _check_residual_safety(cache, alg, A_original, cache.u)
        failed !== nothing && return failed
    end

    return SciMLBase.build_linear_solution(
        alg, cache.u, nothing, nothing; retcode = ReturnCode.Success
    )
end

# Mixed precision MKL implementation
default_alias_A(::MKL32MixedLUFactorization, ::Any, ::Any) = false
default_alias_b(::MKL32MixedLUFactorization, ::Any, ::Any) = false

const PREALLOCATED_MKL32_LU = let
    A = rand(Float32, 0, 0)
    luinst = ArrayInterface.lu_instance(A), Ref{BlasInt}()
end

function LinearSolve.init_cacheval(
        alg::MKL32MixedLUFactorization, A, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    # Pre-allocate appropriate 32-bit arrays based on input type
    m, n = size(A)
    T32 = eltype(A) <: Complex ? ComplexF32 : Float32
    A_32 = similar(A, T32)
    b_32 = similar(b, T32)
    u_32 = similar(u, T32)
    luinst = ArrayInterface.lu_instance(rand(T32, 0, 0))
    refine_buffers = _refine_buffers(alg, u)

    # Return tuple with pre-allocated arrays
    return (luinst, Ref{BlasInt}(), A_32, b_32, u_32, refine_buffers)
end

function SciMLBase.solve!(
        cache::LinearCache, alg::MKL32MixedLUFactorization;
        kwargs...
    )
    __mkl_isavailable() ||
        error("Error, MKL binary is missing but solve is being called. Report this issue")
    A = cache.A
    A = convert(AbstractMatrix, A)

    # As for the other LU factorizations, the residual check runs on fresh factorizations
    check_safety = alg.residualsafety && cache.isfresh
    b = _refine_rhs(cache, alg, check_safety)
    if cache.isfresh
        # Get pre-allocated arrays from cacheval
        luinst, info, A_32, b_32, u_32, refine_buffers =
            @get_cacheval(cache, :MKL32MixedLUFactorization)
        # Compute 32-bit type on demand and copy A
        T32 = eltype(A) <: Complex ? ComplexF32 : Float32
        A_32 .= T32.(A)
        res = getrf!(A_32; ipiv = luinst.ipiv, info = info)
        fact = (LU(res[1:3]...), res[4], A_32, b_32, u_32, refine_buffers)
        cache.cacheval = fact

        if !LinearAlgebra.issuccess(fact[1])
            @SciMLMessage("Solver failed", cache.verbose, :solver_failure)
            singular = fact[1].info > 0 && eltype(A) === T32 && _matrix_allfinite(A_32)
            retcode = singular ? ReturnCode.Singular : ReturnCode.Failure
            return SciMLBase.build_linear_solution(
                alg, cache.u, nothing, nothing; retcode
            )
        end
        _reset_refine_norm!(refine_buffers)
        cache.isfresh = false
    end

    A_lu, info, A_32, b_32, u_32, refine_buffers =
        @get_cacheval(cache, :MKL32MixedLUFactorization)
    require_one_based_indexing(cache.u, cache.b)
    m, n = size(A_lu, 1), size(A_lu, 2)

    # Compute types on demand for conversions
    T32 = eltype(A) <: Complex ? ComplexF32 : Float32
    Torig = eltype(cache.u)

    # Copy b to pre-allocated 32-bit array
    b_32 .= T32.(cache.b)

    if m > n
        getrs!('N', A_lu.factors, A_lu.ipiv, b_32; info)
        # Convert back to original precision
        if cache.b isa AbstractMatrix
            cache.u .= Torig.(@view(b_32[1:n, :]))
        else
            cache.u[1:n] .= Torig.(@view(b_32[1:n]))
        end
    else
        copyto!(u_32, b_32)
        getrs!('N', A_lu.factors, A_lu.ipiv, u_32; info)
        # Convert back to original precision
        cache.u .= Torig.(u_32)
    end

    iters = _mixed_refine!(cache.u, cache, alg, A, b, refine_buffers)
    return _mixed_solution(cache, alg, A, iters, check_safety; b)
end

# Lower-precision correction solve for iterative refinement. `b_32` has the shape of `r`
# and is free once the main solve is done, so it serves as scratch space.
function _lowprec_solve!(
        d::AbstractVecOrMat, cache, ::MKL32MixedLUFactorization,
        r::AbstractVecOrMat
    )
    A_lu, info, _, b_32 = @get_cacheval(cache, :MKL32MixedLUFactorization)
    b_32 .= r
    getrs!('N', A_lu.factors, A_lu.ipiv, b_32; info)
    d .= b_32
    return d
end

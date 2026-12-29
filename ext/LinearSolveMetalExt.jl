module LinearSolveMetalExt

using Metal: Metal, MtlArray, MtlVector
using LinearAlgebra: LinearAlgebra, LU, ldiv!, lu
using SciMLBase: SciMLBase
using LinearSolve: LinearSolve, ArrayInterface, MetalLUFactorization,
    MetalOffload32MixedLUFactorization, @get_cacheval, LinearCache, OperatorAssumptions,
    LinearVerbosity

@static if Sys.isapple()

    LinearSolve.usemetal(x::Nothing) = true

end


function LinearSolve.init_cacheval(
        alg::MetalLUFactorization, A::AbstractArray, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    return ArrayInterface.lu_instance(convert(AbstractMatrix, A))
end

function SciMLBase.solve!(
        cache::LinearCache, alg::MetalLUFactorization;
        kwargs...
    )
    A = cache.A
    A = convert(AbstractMatrix, A)
    if cache.isfresh
        cacheval = @get_cacheval(cache, :MetalLUFactorization)
        res = lu(MtlArray(A))
        cache.cacheval = LU(Array(res.factors), Array{Int}(res.ipiv), res.info)
        cache.isfresh = false
    end
    y = ldiv!(cache.u, @get_cacheval(cache, :MetalLUFactorization), cache.b)
    return SciMLBase.build_linear_solution(alg, y, nothing, nothing)
end

# Mixed precision Metal LU implementation

function LinearSolve.init_cacheval(
        alg::MetalOffload32MixedLUFactorization, A, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearVerbosity, Bool},
        assumptions::OperatorAssumptions
    )
    # Pre-allocate with Float32 arrays
    m, n = size(A)
    T32 = eltype(A) <: Complex ? ComplexF32 : Float32
    A_f32 = similar(A, T32)
    b_f32 = similar(b, T32)
    u_f32 = similar(u, T32)
    luinst = ArrayInterface.lu_instance(rand(T32, 0, 0))
    # Pre-allocate Metal arrays
    A_mtl = MtlArray{T32}(undef, m, n)
    b_mtl = MtlVector{T32}(undef, size(b, 1))
    u_mtl = MtlVector{T32}(undef, size(u, 1))
    refine_buffers = LinearSolve._refine_buffers(alg, u)
    return (luinst, A_f32, b_f32, u_f32, A_mtl, b_mtl, u_mtl, refine_buffers)
end

function SciMLBase.solve!(
        cache::LinearCache, alg::MetalOffload32MixedLUFactorization;
        kwargs...
    )
    A = cache.A
    A = convert(AbstractMatrix, A)
    # As for the other LU factorizations, the residual check runs on fresh factorizations
    check_safety = alg.residualsafety && cache.isfresh
    b = LinearSolve._refine_rhs(cache, alg, check_safety)
    if cache.isfresh
        luinst, A_f32, b_f32, u_f32, A_mtl, b_mtl, u_mtl, refine_buffers =
            @get_cacheval(cache, :MetalOffload32MixedLUFactorization)
        # Compute 32-bit type on demand and convert
        T32 = eltype(A) <: Complex ? ComplexF32 : Float32
        A_f32 .= T32.(A)
        copyto!(A_mtl, A_f32)
        res = lu(A_mtl)
        # Store factorization and pre-allocated arrays
        fact = LU(Array(res.factors), Array{Int}(res.ipiv), res.info)
        cache.cacheval = (fact, A_f32, b_f32, u_f32, A_mtl, b_mtl, u_mtl, refine_buffers)
        LinearSolve._reset_refine_norm!(refine_buffers)
        cache.isfresh = false
    end

    fact, A_f32, b_f32, u_f32, A_mtl, b_mtl, u_mtl, refine_buffers =
        @get_cacheval(cache, :MetalOffload32MixedLUFactorization)

    # Compute types on demand for conversions
    T32 = eltype(cache.A) <: Complex ? ComplexF32 : Float32
    Torig = eltype(cache.u)

    # Convert b to 32-bit for solving
    b_f32 .= T32.(cache.b)

    # Create a temporary Float32 LU factorization for solving
    fact_f32 = LU(T32.(fact.factors), fact.ipiv, fact.info)
    ldiv!(u_f32, fact_f32, b_f32)

    # Convert back to original precision
    cache.u .= Torig.(u_f32)

    iters = LinearSolve._mixed_refine!(cache.u, cache, alg, A, b, refine_buffers)
    return LinearSolve._mixed_solution(
        cache, alg, A, iters, check_safety; b, retcode = LinearSolve.ReturnCode.Default
    )
end

# Lower-precision correction solve for iterative refinement. The Float32 LU is stored on
# the host, so this is a host `ldiv!`. `b_f32` has the shape of `r` and is free once the
# main solve is done, so it serves as scratch space.
function LinearSolve._lowprec_solve!(
        d::AbstractVecOrMat, cache, ::MetalOffload32MixedLUFactorization,
        r::AbstractVecOrMat
    )
    fact, _, b_f32 = @get_cacheval(cache, :MetalOffload32MixedLUFactorization)
    b_f32 .= r
    ldiv!(fact, b_f32)
    d .= b_f32
    return d
end

end

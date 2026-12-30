using LinearAlgebra, LinearSolve, Metal, Test

function check_metal_mixed_cached_lu(::Type{T}, n) where {T}
    A = rand(T, n, n) / n
    A[1, 1] = zero(T)
    A[2, 1] = one(T)
    for i in 2:n
        A[i, i] += 2 * one(T)
    end
    b = rand(T, n)
    cache = init(LinearProblem(A, b), MetalOffload32MixedLUFactorization())

    sol = solve!(cache)
    @test sol.u ≈ A \ b rtol = 1.0e-4 atol = 1.0e-4

    fact = cache.cacheval[1]
    factors = copy(fact.factors)
    ipiv = copy(fact.ipiv)
    b2 = rand(T, n)
    cache.b = b2
    sol2 = solve!(cache)
    @test sol2.u ≈ A \ b2 rtol = 1.0e-4 atol = 1.0e-4
    @test cache.cacheval[1] === fact
    @test fact.factors == factors
    @test fact.ipiv == ipiv

    if T === Float64
        allocations = metal_mixed_warm_allocations(cache)
        @test allocations < sizeof(fact.factors)
    end

    A2 = copy(A)
    A2[1, 1] += one(T)
    cache.A = A2
    sol3 = solve!(cache)
    @test sol3.u ≈ A2 \ b2 rtol = 1.0e-4 atol = 1.0e-4
    @test cache.cacheval[1] !== fact
    return nothing
end

function metal_mixed_warm_allocations(cache)
    solve!(cache)
    solve!(cache)
    return @allocated solve!(cache)
end

@testset "Metal mixed-precision cached LU reuse" begin
    if Sys.isapple() && Metal.functional()
        check_metal_mixed_cached_lu(Float64, 256)
        check_metal_mixed_cached_lu(ComplexF64, 64)
    end
end

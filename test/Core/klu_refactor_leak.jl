using LinearSolve, LinearAlgebra, SparseArrays, Test
using Random: Xoshiro

const KLU = LinearSolve.KLU

# `common.memusage` is KLU's own running total of live symbolic + numeric memory, so it is
# deterministic and platform independent, unlike RSS.
@testset "KLU factor! frees the previous numeric factorization" begin
    A = sparse([4.0 1 0; 1 4 1; 0 1 4])
    K = KLU.klu(A)
    baseline = K.common.memusage
    for _ in 1:20
        KLU.klu_factor!(K)
    end
    @test K.common.memusage == baseline
end

@testset "KLUFactorization refactor fallback does not leak numerics" begin
    m = 12
    lap1d = spdiagm(-1 => fill(-1.0, m - 1), 0 => fill(2.0, m), 1 => fill(-1.0, m - 1))
    L = kron(sparse(I, m, m), lap1d) + kron(lap1d, sparse(I, m, m))
    A_good = L + 10.0I
    A_bad = copy(L)
    nonzeros(A_bad) .= 1 .+ rand(Xoshiro(1), nnz(L))
    A_bad[diagind(A_bad)] .= 1.0e-9
    b = ones(size(L, 1))

    # Refactoring the bad values on the good pivots must trip the fallback condition.
    probe = KLU.klu(A_good)
    KLU.klu!(probe, copy(nonzeros(A_bad)), check = false)
    @test probe.common.status == KLU.KLU_SINGULAR || KLU.rgrowth(probe) < sqrt(eps())

    cache = init(LinearProblem(copy(A_good), b), KLUFactorization())
    solve!(cache)
    A = copy(A_good)
    usage = Int[]
    for k in 1:30
        nonzeros(A) .= nonzeros(isodd(k) ? A_good : A_bad)
        cache.A = A
        sol = solve!(cache)
        isodd(k) && @test norm(A_good * sol.u - b) < 1.0e-8
        push!(usage, Int(cache.cacheval.common.memusage))
    end
    # The factored values alternate between two states; once both have been seen the
    # live KLU memory repeats exactly. A leaked numeric per fallback makes it grow.
    @test usage[(end - 1):end] == usage[3:4]
end

@testset "KLU factor! keeps the previous numeric when a checked factorization throws" begin
    A = sparse([4.0 1; 1 4])
    K = KLU.klu(A)
    saved = copy(K.nzval)
    fill!(K.nzval, 0.0)
    @test_throws LinearAlgebra.SingularException KLU.klu_factor!(K)
    KLU.klu!(K, saved)
    @test K \ [5.0, 5.0] ≈ [1.0, 1.0]
end

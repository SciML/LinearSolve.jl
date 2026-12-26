using Zygote, ForwardDiff
using LinearSolve, LinearAlgebra, Test
using FiniteDiff, RecursiveFactorization
using InteractiveUtils, Random, SparseArrays
import CliqueTrees

struct UnregisteredFactorization <: LinearSolve.AbstractFactorization end

struct UpperTriangularOnlySolver <: LinearSolve.SciMLLinearSolveAlgorithm end

LinearSolve.needs_concrete_A(::UpperTriangularOnlySolver) = true

function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::UpperTriangularOnlySolver; kwargs...)
    retcode = if istriu(cache.A)
        ldiv!(cache.u, UpperTriangular(cache.A), cache.b)
        ReturnCode.Success
    else
        ReturnCode.Failure
    end
    return SciMLBase.build_linear_solution(alg, cache.u, nothing, cache; retcode)
end

struct UpperTriangularOnlyFactors{T}
    A::T
end

LinearAlgebra.issuccess(F::UpperTriangularOnlyFactors) = istriu(F.A)
LinearAlgebra.ldiv!(u, F::UpperTriangularOnlyFactors, b) = ldiv!(u, UpperTriangular(F.A), b)

function factorization_leaf_types(T)
    children = subtypes(T)
    isempty(children) && return Any[T]
    return reduce(vcat, factorization_leaf_types.(children); init = Any[])
end

if Sys.islinux()
    import LAPACK_jll, blis_jll
end

Random.seed!(1234)
n = 4
A = rand(n, n);
b1 = rand(n);

@testset "SupernodalLU sparse adjoint" begin
    mat = spdiagm(0 => fill(4.0, 12))
    mat[4, 10] = 0.5
    mat[10, 4] = -0.25
    rhs = collect(1.0:12.0)
    for ordering in (:natural, :block_tridiagonal)
        alg = SupernodalLUFactorization(; ordering)
        cache = init(LinearProblem(mat, rhs), alg)
        @test solve!(cache).u ≈ Matrix(mat) \ rhs
        @test solve!(cache; adjoint = true).u ≈ adjoint(Matrix(mat)) \ rhs
        db, = Zygote.gradient(b -> sum(solve(LinearProblem(mat, b), alg).u), rhs)
        @test db ≈ adjoint(Matrix(mat)) \ ones(12)
        shared = copy(rhs)
        aliased = init(
            LinearProblem(mat, shared; u0 = shared), alg;
            alias = LinearAliasSpecifier(; alias_b = true)
        )
        @test aliased.u === aliased.b
        @test solve!(aliased; adjoint = true).u ≈ adjoint(Matrix(mat)) \ rhs
        wrapped = init(LinearProblem(LinearSolve.MatrixOperator(mat), rhs), alg)
        @test solve!(wrapped; adjoint = true).u ≈ adjoint(Matrix(mat)) \ rhs
        sensealg = LinearSolveAdjoint(; linsolve = alg)
        @test only(
            Zygote.gradient(
                b -> sum(solve(LinearProblem(mat, b), alg; sensealg).u), rhs
            )
        ) ≈ adjoint(Matrix(mat)) \ ones(12)
    end
end

@testset "Adjoint setup failure and recovery" begin
    for (alg, bad) in (
            (GenericFactorization(lu), ones(2, 2)),
            (LUFactorization(), [NaN 1.0; 1.0 3.0]),
            (
                LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization),
                [NaN 1.0; 1.0 3.0],
            ),
        )
        cache = init(LinearProblem([2.0 1.0; 1.0 3.0], [1.0, 2.0]), alg)
        @test solve!(cache).retcode == ReturnCode.Success
        cache.A = bad
        @test solve!(cache; adjoint = true).retcode == ReturnCode.Failure
        cache.A = [4.0 2.0; 1.0 3.0]
        sol = solve!(cache; adjoint = true)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [0.1, 0.6]
    end
end

@testset "Explicit adjoint solve return codes" begin
    A = [2.0 0.0; 1.0 3.0]
    b = [4.0, 3.0]
    @testset "$alg" for alg in (
            UpperTriangularOnlySolver(), GenericFactorization(UpperTriangularOnlyFactors),
        )
        cache = init(LinearProblem(A, b), alg)
        @test solve!(cache).retcode == ReturnCode.Failure
        sol = solve!(cache; adjoint = true)
        @test sol.retcode == ReturnCode.Success
        @test A' * sol.u ≈ b

        cache.A = Matrix(A')
        @test solve!(cache; adjoint = true).retcode == ReturnCode.Failure
    end
end

@testset "Adjoint factorization cache dispatch follows the solver" begin
    factorization = lu(copy(A))
    @test LinearSolve._cache_factorization(LUFactorization(), factorization) ===
        factorization
    @test LinearSolve._cache_factorization(
        GenericLUFactorization(), (factorization, factorization.ipiv)
    ) === factorization
    @test LinearSolve._can_reuse_cache_factorization(
        LUFactorization(), factorization
    )

    krylov = KrylovJL_GMRES()
    @test isnothing(LinearSolve._cache_factorization(krylov, factorization))
    @test !LinearSolve._can_reuse_cache_factorization(krylov, factorization)

    default = LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.LUFactorization
    )
    @test isnothing(LinearSolve._cache_factorization(default, factorization))
    @test !LinearSolve._can_reuse_cache_factorization(default, factorization)

    unregistered = UnregisteredFactorization()
    @test isnothing(LinearSolve._cache_factorization(unregistered, factorization))
    @test !LinearSolve._can_reuse_cache_factorization(unregistered, factorization)
end

@testset "Complex Krylov adjoint solve" begin
    A_complex = ComplexF64[3 + 1im 1 - 2im; 2 + 0.5im 4 - 1im]
    rhs_complex = ComplexF64[0.7 + 0.2im, -0.3 + 0.4im]
    adjoint_solution = LinearSolve._adjoint_krylov_solve(
        KrylovJL_GMRES(), A_complex, rhs_complex;
        abstol = 1.0e-12, reltol = 1.0e-12, verbose = false
    )
    @test adjoint(A_complex) * adjoint_solution ≈ rhs_complex
end

@testset "Every factorization algorithm declares its adjoint reuse policy" begin
    for T in factorization_leaf_types(LinearSolve.AbstractFactorization)
        parentmodule(T) === LinearSolve || continue
        reuse = LinearSolve._adjoint_factorization_reuse(T)
        @test !(reuse isa LinearSolve._UnspecifiedAdjointFactorizationReuse)
    end
end

@testset "Solver-specific cached adjoint solves" begin
    A_local = [4.0 1.0; 2.0 3.0]
    b_local = [1.0, 2.0]
    adjoint_rhs = [0.7, -0.3]

    for alg in (
            NormalCholeskyFactorization(),
            NormalBunchKaufmanFactorization(),
            SimpleLUFactorization(),
        )
        cache = init(LinearProblem(copy(A_local), copy(b_local)), alg)
        @test LinearSolve._can_reuse_cache_factorization(alg, cache.cacheval)
        solve!(cache)
        adjoint_solution = LinearSolve._adjoint_factorization_solve(
            alg, cache.cacheval, cache.A, adjoint_rhs
        )
        @test adjoint(A_local) * adjoint_solution ≈ adjoint_rhs
    end

    tall_A = [4.0 1.0; 2.0 3.0; 1.0 -1.0]
    tall_b = [1.0, 2.0, -0.5]
    tall_adjoint_rhs = [0.7, -0.3]
    for alg in (NormalCholeskyFactorization(), NormalBunchKaufmanFactorization())
        cache = init(LinearProblem(copy(tall_A), copy(tall_b)), alg)
        solve!(cache)
        adjoint_solution = LinearSolve._adjoint_factorization_solve(
            alg, cache.cacheval, cache.A, tall_adjoint_rhs
        )
        @test adjoint_solution ≈ tall_A * ((adjoint(tall_A) * tall_A) \ tall_adjoint_rhs)
        @test adjoint(tall_A) * adjoint_solution ≈ tall_adjoint_rhs
    end

    sparse_A = sparse(A_local)
    sparse_alg = SparseColumnPivotedQRFactorization()
    sparse_cache = init(LinearProblem(copy(sparse_A), copy(b_local)), sparse_alg)
    @test LinearSolve._can_reuse_cache_factorization(
        sparse_alg, sparse_cache.cacheval
    )
    solve!(sparse_cache)
    sparse_adjoint_solution = LinearSolve._adjoint_factorization_solve(
        sparse_alg, sparse_cache.cacheval, sparse_cache.A, adjoint_rhs
    )
    @test adjoint(sparse_A) * sparse_adjoint_solution ≈ adjoint_rhs

    clique_A = sparse([4.0 1.0; 1.0 3.0])
    clique_alg = CliqueTreesFactorization()
    clique_cache = init(LinearProblem(copy(clique_A), copy(b_local)), clique_alg)
    @test LinearSolve._can_reuse_cache_factorization(
        clique_alg, clique_cache.cacheval
    )
    solve!(clique_cache)
    clique_adjoint_solution = LinearSolve._adjoint_factorization_solve(
        clique_alg, clique_cache.cacheval, clique_cache.A, adjoint_rhs
    )
    @test adjoint(clique_A) * clique_adjoint_solution ≈ adjoint_rhs

    for alg in (NormalCholeskyFactorization(), SimpleLUFactorization(), sparse_alg)
        A_alg = alg isa SparseColumnPivotedQRFactorization ? sparse_A : A_local
        db, = Zygote.gradient(b -> sum(solve(LinearProblem(A_alg, b), alg).u), b_local)
        @test db ≈ adjoint(A_local) \ ones(2)
    end
end

@testset "Uncached factorization adjoint fallback" begin
    diagonal = rand(n) .+ 1
    A_diagonal = Diagonal(diagonal)
    f_diagonal(b) = sum(
        solve(LinearProblem(A_diagonal, b), DiagonalFactorization()).u
    )
    db, = Zygote.gradient(f_diagonal, b1)
    @test db ≈ inv.(diagonal)
end

function f(A, b1; alg = LUFactorization())
    prob = LinearProblem(A, b1)

    sol1 = solve(prob, alg)

    s1 = sol1.u
    return norm(s1)
end

f(A, b1) # Uses BLAS

dA, db1 = Zygote.gradient(f, A, b1)
@test dA isa AbstractMatrix

dA2 = ForwardDiff.gradient(x -> f(x, eltype(x).(b1)), copy(A))
db12 = ForwardDiff.gradient(x -> f(eltype(x).(A), x), copy(b1))

@test dA ≈ dA2
@test db1 ≈ db12

A = rand(n, n);
b1 = rand(n);

_ff = (
    x,
    y,
) -> f(
    x,
    y;
    alg = LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization)
)
_ff(copy(A), copy(b1))

dA, db1 = Zygote.gradient(_ff, copy(A), copy(b1))
@test dA isa AbstractMatrix

dA2 = ForwardDiff.gradient(x -> f(x, eltype(x).(b1)), copy(A))
db12 = ForwardDiff.gradient(x -> f(eltype(x).(A), x), copy(b1))

@test dA ≈ dA2
@test db1 ≈ db12

# Test complex numbers
A = rand(n, n) + 1im * rand(n, n);
b1 = rand(n) + 1im * rand(n);

function f3(A, b1, b2; alg = KrylovJL_GMRES())
    prob = LinearProblem(A, b1)
    sol1 = solve(prob, alg)
    prob = LinearProblem(A, b2)
    sol2 = solve(prob, alg)
    return norm(sol1.u .+ sol2.u)
end

dA, db1, db2 = Zygote.gradient(f3, A, b1, b1)
@test dA isa AbstractMatrix

dA2 = FiniteDiff.finite_difference_gradient(
    x -> f3(x, eltype(x).(b1), eltype(x).(b1)), copy(A)
)
db12 = FiniteDiff.finite_difference_gradient(
    x -> f3(eltype(x).(A), x, eltype(x).(b1)), copy(b1)
)
db22 = FiniteDiff.finite_difference_gradient(
    x -> f3(eltype(x).(A), eltype(x).(b1), x), copy(b1)
)

@test dA ≈ dA2 rtol = 1.0e-3
@test db1 ≈ db12
@test db2 ≈ db22

A = rand(n, n);
b1 = rand(n);

function f4(A, b1, b2; alg = LUFactorization())
    prob = LinearProblem(A, b1)
    sol1 = solve(prob, alg; sensealg = LinearSolveAdjoint(; linsolve = KrylovJL_LSMR()))
    prob = LinearProblem(A, b2)
    sol2 = solve(prob, alg; sensealg = LinearSolveAdjoint(; linsolve = KrylovJL_GMRES()))
    return norm(sol1.u .+ sol2.u)
end

dA, db1, db2 = Zygote.gradient(f4, A, b1, b1)
@test dA isa AbstractMatrix

dA2 = ForwardDiff.gradient(x -> f4(x, eltype(x).(b1), eltype(x).(b1)), copy(A))
db12 = ForwardDiff.gradient(x -> f4(eltype(x).(A), x, eltype(x).(b1)), copy(b1))
db22 = ForwardDiff.gradient(x -> f4(eltype(x).(A), eltype(x).(b1), x), copy(b1))

@test dA ≈ dA2 atol = 5.0e-5
@test db1 ≈ db12
@test db2 ≈ db22

A = rand(n, n);
b1 = rand(n);
adjoint_algs = Any[
    LUFactorization(),
    RFLUFactorization(),
    KrylovJL_GMRES(),
]
LinearSolve.useopenblas && push!(adjoint_algs, OpenBLASLUFactorization())
if Base.get_extension(LinearSolve, :LinearSolveBLISExt) !== nothing
    push!(adjoint_algs, LinearSolve.BLISLUFactorization())
end
for alg in adjoint_algs
    @show alg
    function fb(b)
        prob = LinearProblem(A, b)

        sol1 = solve(prob, alg)

        return sum(sol1.u)
    end
    fb(b1)

    fd_jac = FiniteDiff.finite_difference_jacobian(fb, b1) |> vec
    @show fd_jac

    zyg_jac = Zygote.jacobian(fb, b1) |> first |> vec
    @show zyg_jac

    @test zyg_jac ≈ fd_jac rtol = 5.0e-4

    function fA(A)
        prob = LinearProblem(A, b1)

        sol1 = solve(prob, alg)

        return sum(sol1.u)
    end
    fA(A)

    fd_jac = FiniteDiff.finite_difference_jacobian(fA, A) |> vec
    @show fd_jac

    zyg_jac = Zygote.jacobian(fA, A) |> first |> vec
    @show zyg_jac

    @test zyg_jac ≈ fd_jac rtol = 5.0e-4
end

@testset "Direct solution indexing without .u" begin
    N = 2
    Random.seed!(1234)
    function test_func(x::AbstractVector{T}) where {T <: Real}
        A = reshape(x[1:(N * N)], (N, N))
        b = x[(N * N + 1):end]
        prob = LinearProblem(A, b)
        sol = solve(prob)
        return sum(sol)
    end

    x0 = rand(N * N + N)

    grad_zygote = Zygote.gradient(test_func, x0)
    grad_forwarddiff = ForwardDiff.gradient(test_func, x0)
    @test grad_zygote[1] ≈ grad_forwarddiff rtol = 1.0e-5
end

struct System end
function update_A!(A, p::Vector{T}) where {T}
    A[1, 1] = sum(p)
    A[1, 2] = one(T)
    A[2, 1] = 2one(T)
    return A[2, 2] = 3one(T)
end
function update_b!(b, p::Vector{T}) where {T}
    b[1] = p[1]
    return b[2] = 2one(T)
end

function SciMLBase.get_new_A_b(::System, f, p, A, b; kw...)
    if eltype(A) != eltype(p)
        A = similar(A, eltype(p))
        b = similar(b, eltype(p))
    end
    f.update_A!(A, p)
    f.update_b!(b, p)
    return A, b
end


@testset "Avoid stackoverflow with `SciMLBase.get_new_A_b` hook" begin
    # See https://github.com/SciML/LinearSolve.jl/pull/868#issuecomment-3723338914
    p = [1.0, 2.0, 3.0]
    A = [6.0 1.0; 2.0 3.0]
    b = [1.0, 2.0]
    linfun = SciMLBase.SymbolicLinearInterface(update_A!, update_b!, System(), nothing, nothing)

    prob = LinearProblem(A, b; f = linfun)
    sol = solve(prob)

    newp = [2.0, 3.0, 4.0]
    @test_nowarn ForwardDiff.gradient(newp) do p
        prob2 = remake(prob; p)
        sum(solve(prob2).u)
    end
end

@testset "Preconditioners carry over to the adjoint solve (#476)" begin
    # An adjoint solve that drops the forward preconditioner runs unpreconditioned, so on
    # a system that needs preconditioning it stops at `maxiters` and the gradient is
    # silently wrong rather than merely slow.
    Random.seed!(476)
    alg = KrylovJL_GMRES()

    for m in (64, 256)
        A = Diagonal(10.0 .^ range(-8, 8, m)) * (rand(m, m) + m * I)
        bvec = rand(m)
        Pl = Diagonal(diag(A))

        uex = A \ bvec
        λ = adjoint(A) \ (2 .* uex)
        gA_ex = -(λ .* adjoint(uex))

        gA, gb = Zygote.gradient(
            (A, bvec) -> sum(abs2, solve(LinearProblem(A, bvec), alg; Pl = Pl).u),
            A, bvec
        )

        @test norm(gb - λ) / norm(λ) < 1.0e-5
        @test norm(gA - gA_ex) / norm(gA_ex) < 1.0e-5
    end

    # `Pl`/`Pr` on the sensealg override the derived pair, which is what a preconditioner
    # with no usable `adjoint` needs.
    m = 128
    A = Diagonal(10.0 .^ range(-8, 8, m)) * (rand(m, m) + m * I)
    bvec = rand(m)
    Pl = Diagonal(diag(A))
    λ = adjoint(A) \ (2 .* (A \ bvec))

    gb = Zygote.gradient(
        bvec -> sum(
            abs2,
            solve(
                LinearProblem(A, bvec), alg;
                Pl = Pl, sensealg = LinearSolveAdjoint(; Pr = adjoint(Pl))
            ).u
        ),
        bvec
    )[1]
    @test norm(gb - λ) / norm(λ) < 1.0e-5

    # A symmetric system solved by a method with no right slot keeps the preconditioner on
    # the left instead of swapping it into a slot that would discard it.
    S = rand(m, m)
    S = S'S + m * I
    bvec = rand(m)
    Pl = Diagonal(diag(S))
    λ = adjoint(S) \ (2 .* (S \ bvec))
    gb = Zygote.gradient(
        bvec -> sum(abs2, solve(LinearProblem(S, bvec), KrylovJL_CG(); Pl = Pl).u), bvec
    )[1]
    @test norm(gb - λ) / norm(λ) < 1.0e-5
end

@testset "An algorithm with its own precs is left alone (#476)" begin
    # `precs` rebuilds the pair against `A'` when the adjoint problem is initialized, so
    # deriving a second pair here would apply two preconditioners.
    Random.seed!(4760)
    m = 128
    A = Diagonal(10.0 .^ range(-8, 8, m)) * (rand(m, m) + m * I)
    bvec = rand(m)
    λ = adjoint(A) \ (2 .* (A \ bvec))

    alg = KrylovJL_GMRES(precs = (A, p) -> (Diagonal(diag(A)), I))
    gb = Zygote.gradient(bvec -> sum(abs2, solve(LinearProblem(A, bvec), alg).u), bvec)[1]
    @test norm(gb - λ) / norm(λ) < 1.0e-5
end

@testset "Adjoint preconditioner pairing (#476)" begin
    m = 8
    Pl = Diagonal(rand(m) .+ 1)
    Pr = Diagonal(rand(m) .+ 1)
    sensealg = LinearSolveAdjoint()

    # Left preconditioning the forward system gives `Pl \ A`, whose adjoint is right
    # preconditioned by `Pl'`, so the two sides swap.
    aPl, aPr = LinearSolve._adjoint_precs(KrylovJL_GMRES(), sensealg, Pl, Pr)
    @test aPl == adjoint(Pr)
    @test aPr == adjoint(Pl)

    # An identity side is dropped rather than passed along.
    idPl, idPr = LinearSolve._adjoint_precs(
        KrylovJL_GMRES(), sensealg, Pl, LinearSolve.IdentityOperator(m)
    )
    @test idPl === nothing
    @test idPr == adjoint(Pl)

    # Methods restricted to centered preconditioning keep the left preconditioner.
    cgPl, cgPr = LinearSolve._adjoint_precs(
        KrylovJL_CG(), sensealg, Pl, LinearSolve.IdentityOperator(m)
    )
    @test cgPl == adjoint(Pl)
    @test cgPr === nothing

    # Explicit overrides win over the derived pair.
    ovPl, ovPr = LinearSolve._adjoint_precs(
        KrylovJL_GMRES(), LinearSolveAdjoint(; Pl = Pl, Pr = Pr), Pl, Pr
    )
    @test ovPl === Pl
    @test ovPr === Pr
end

@testset "solve! with adjoint = true reuses the factorization (#92)" begin
    # `adjoint = true` solves `adjoint(A) x = b` from the factorization the cache already
    # holds, which is what a hand-written rrule previously had no public way to reach.
    Random.seed!(92)
    m = 60

    @testset "matches a fresh adjoint solve" begin
        for alg in (
                LUFactorization(), QRFactorization(), RFLUFactorization(),
                KrylovJL_GMRES(), nothing,
            )
            A = rand(m, m) + m * I
            bvec = rand(m)
            cvec = rand(m)
            cache = alg === nothing ? init(LinearProblem(A, bvec)) :
                init(LinearProblem(A, bvec), alg)

            @test solve!(cache).u ≈ A \ bvec rtol = 1.0e-6
            cache.b = cvec
            @test solve!(cache; adjoint = true).u ≈ adjoint(A) \ cvec rtol = 1.0e-6
        end
    end

    @testset "the same cache answers both directions" begin
        A = rand(m, m) + m * I
        bvec = rand(m)
        cache = init(LinearProblem(A, bvec), LUFactorization())
        @test solve!(cache).u ≈ A \ bvec
        @test solve!(cache; adjoint = true).u ≈ adjoint(A) \ bvec
        # and back again, without the keyword
        @test solve!(cache).u ≈ A \ bvec
    end

    @testset "a fresh cache factorizes first" begin
        A = rand(m, m) + m * I
        bvec = rand(m)
        cache = init(LinearProblem(A, bvec), LUFactorization())
        # no primal solve first, so the adjoint has to build the factorization
        @test solve!(cache; adjoint = true).u ≈ adjoint(A) \ bvec
    end

    @testset "complex matrices take the conjugate transpose" begin
        A = rand(ComplexF64, m, m) + m * I
        bvec = rand(ComplexF64, m)
        cache = init(LinearProblem(A, bvec), LUFactorization())
        solve!(cache)
        @test solve!(cache; adjoint = true).u ≈ adjoint(A) \ bvec
    end

    # https://github.com/SciML/LinearSolve.jl/issues/1302
    @testset "the default solver leaves the right-hand side alone" begin
        for T in (Float64, Float32, ComplexF64, ComplexF32), n in (6, m)
            rtol = real(T) === Float32 ? 1.0f-2 : 1.0e-8
            A = rand(T, n, n) + n * I
            bvec = rand(T, n)
            cvec = rand(T, n)
            cvec_original = copy(cvec)
            cache = init(LinearProblem(A, bvec))
            solve!(cache)
            cache.b = cvec
            @test solve!(cache; adjoint = true).u ≈ adjoint(A) \ cvec_original rtol = rtol
            @test cvec == cvec_original
            @test solve!(cache).u ≈ A \ cvec_original rtol = rtol
        end
    end
end

@testset "adjoint after the default's LU-to-QR fallback (#1367)" begin
    # On a singular `A` the default falls back to column-pivoted QR and returns
    # `pinv(A) * b`; the adjoint solve cannot go through the failed LU slot —
    # its factors no longer match `A` — so the gradient must be `pinv(A)' * ∂u`.
    rng = MersenneTwister(4)
    A = randn(rng, 6, 6)
    A[:, 3] .= 0
    b = A * randn(rng, 6)

    cache = init(LinearProblem(copy(A), copy(b)))
    sol = solve!(cache)
    @test cache.cacheval.fell_back_to_qr
    @test sol.u ≈ pinv(A) * b

    db, = Zygote.gradient(y -> sum(solve(LinearProblem(copy(A), y)).u), b)
    @test all(isfinite, db)
    @test db ≈ pinv(A)' * ones(6)

    # `solve!(cache; adjoint = true)` and the reverse-mode rules share `_adjoint_solve`.
    @test solve!(cache; adjoint = true).u ≈ pinv(A)' * b

    # The sparse LU -> column-pivoted sparse QR fallback returns a basic
    # solution, whose consistent adjoint is `adjoint(F) \ dy` on the stored
    # factorization.
    As = sparse(A)
    cache_sp = init(LinearProblem(copy(As), copy(b)))
    sol_sp = solve!(cache_sp)
    @test cache_sp.cacheval.fell_back_to_qr
    F_sp = getfield(cache_sp.cacheval, :SparseColumnPivotedQRFactorization)
    @test sol_sp.u ≈ F_sp \ b
    @test LinearSolve._adjoint_solve(cache_sp, ones(6)) ≈ adjoint(F_sp) \ ones(6)

    λ_batched = LinearSolve._adjoint_solve(cache_sp, ones(6, 2))
    @test λ_batched[:, 1] ≈ adjoint(F_sp) \ ones(6)

    db_sp, = Zygote.gradient(y -> sum(solve(LinearProblem(As, y)).u), b)
    @test all(isfinite, db_sp)
    @test db_sp ≈ adjoint(F_sp) \ ones(6)

    # Stored-SPQR map whose basic variables differ from a fresh pivoted QR;
    # the adjoint is checked against finite differences of the forward solve.
    Abig = spdiagm(0 => ones(1001))
    Abig[1:6, 1:6] = sparse(
        [
            -2 0 0 0 0 -2; 0 -1 0 -2 2 -2; -2 1 0 0 0 0;
            -1 0 0 -2 0 -1; 0 0 2 -2 0 0; -2 -1 -2 2 1 -4
        ]
    )
    Abig[end, end] = 0
    bbig = ones(1001)
    cache_spqr = init(LinearProblem(copy(Abig), copy(bbig)))
    solve!(cache_spqr)
    @test cache_spqr.cacheval.fell_back_to_qr

    for (k, idx) in ((2, (1, 3, 6)), (5, (1, 2, 3)))
        fk(y) = solve(LinearProblem(Abig, y)).u[k]
        dbk, = Zygote.gradient(fk, bbig)
        for i in idx
            ei = zeros(1001)
            ei[i] = 1
            fd = (fk(bbig .+ 1.0e-4 .* ei) - fk(bbig .- 1.0e-4 .* ei)) / 2.0e-4
            @test dbk[i] ≈ fd atol = 1.0e-6
        end
        if Base.USE_GPL_LIBS
            F = cache_spqr.cacheval.QRFactorizationPivoted
            @test F isa SparseArrays.SPQR.QRSparse
            for i in 1:6
                ei = zeros(1001)
                ei[i] = 1
                @test dbk[i] ≈ (F \ ei)[k]
            end
            @test iszero(dbk[7:end])
        end
    end
end

@testset "A direct adjoint solve reports a singular matrix as Singular (#1443)" begin
    rhs = [1.0, 2.0, 3.0]
    # In each `adjoint(A)` row 2 is the sum of rows 1 and 3 (or equal to row 1), so
    # `adjoint(A) * u = rhs` has no solution.
    singular = Any[
        Bidiagonal([1.0, 0.0, 1.0], [1.0, 1.0], :U),
        Bidiagonal([1.0, 0.0, 1.0], [1.0, 1.0], :L),
    ]
    nonsingular = Any[
        Bidiagonal([2.0, 3.0, 4.0], [1.0, -1.0], :U),
        Bidiagonal([2.0, 3.0, 4.0], [1.0, -1.0], :L),
    ]
    # `DirectLdiv!` handles a `Tridiagonal` from Julia 1.11 on, where it is also the
    # default for `Tridiagonal` and `Bidiagonal`
    @static if VERSION >= v"1.11"
        push!(singular, Tridiagonal([1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 0.0]))
        push!(nonsingular, Tridiagonal([1.0, -1.0], [4.0, 5.0, 6.0], [2.0, 1.0]))
        algs = (nothing, DirectLdiv!(), DirectLdiv!(Val(false)))
    else
        algs = (DirectLdiv!(), DirectLdiv!(Val(false)))
    end
    for A in singular, alg in algs
        cache = init(LinearProblem(copy(A), copy(rhs)), alg)
        sol = solve!(cache; adjoint = true)
        @test sol.retcode == ReturnCode.Singular
        # the vector-returning path the reverse-mode rules use throws instead of
        # handing a wrong vector to the pullback
        cache = init(LinearProblem(copy(A), copy(rhs)), alg)
        @test_throws LinearAlgebra.SingularException LinearSolve._adjoint_solve(
            cache, copy(rhs)
        )
    end
    x = [1.0, -2.0, 3.0]
    for A in nonsingular, alg in algs
        cache = init(LinearProblem(copy(A), adjoint(A) * x), alg)
        sol = solve!(cache; adjoint = true)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x
        @test cache.A == A
        # the forward solve on the same cache is unaffected
        cache.b = A * x
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x
    end

    # Triangular matrices reach `DirectLdiv!` through the `DefaultLinearSolver` wrapper.
    U = UpperTriangular([1.0 1.0 1.0; 0.0 0.0 1.0; 0.0 0.0 1.0])
    @test LinearSolve.defaultalg(U, rhs, LinearSolve.OperatorAssumptions(true)).alg ===
        LinearSolve.DefaultAlgorithmChoice.DirectLdiv!
    for alg in (nothing, DirectLdiv!())
        cache = init(LinearProblem(copy(U), copy(rhs)), alg)
        @test solve!(cache; adjoint = true).retcode == ReturnCode.Singular
        cache = init(LinearProblem(copy(U), copy(rhs)), alg)
        @test_throws LinearAlgebra.SingularException LinearSolve._adjoint_solve(
            cache, copy(rhs)
        )
    end
    triangular = (
        UpperTriangular([2.0 1.0 1.0; 0.0 3.0 1.0; 0.0 0.0 4.0]),
        LowerTriangular([2.0 0.0 0.0; 1.0 3.0 0.0; 1.0 1.0 4.0]),
    )
    for M in triangular, alg in (nothing, DirectLdiv!())
        cache = init(LinearProblem(copy(M), adjoint(M) * x), alg)
        sol = solve!(cache; adjoint = true)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x
    end
end

@testset "A direct adjoint solve with overlapping b and u (#1443)" begin
    x = [2.0, 3.0]
    mats = Any[Bidiagonal([2.0, 3.0], [1.0], :U), Bidiagonal([2.0, 3.0], [1.0], :L)]
    @static if VERSION >= v"1.11"
        push!(mats, Tridiagonal([1.0], [2.0, 3.0], [-1.0]))
        algs = (nothing, DirectLdiv!(), DirectLdiv!(Val(false)))
    else
        algs = (DirectLdiv!(), DirectLdiv!(Val(false)))
    end
    # `u` one entry after `b`, one entry before it, and the same entries
    for A in mats, alg in algs, (ib, iu) in ((1:2, 2:3), (2:3, 1:2), (1:2, 1:2))
        rhs = adjoint(A) * x
        buffer = zeros(3)
        b = view(buffer, ib)
        b .= rhs
        cache = init(
            LinearProblem(copy(A), b; u0 = view(buffer, iu)), alg;
            alias = SciMLBase.LinearAliasSpecifier(alias_b = true)
        )
        @test Base.mightalias(cache.u, cache.b)
        sol = solve!(cache; adjoint = true)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x
        @test adjoint(A) * sol.u ≈ rhs
        @test cache.A == A
    end
end

@static if VERSION >= v"1.11"
    @testset "A direct adjoint solve on a complex Tridiagonal keeps cache.A (#1443)" begin
        A = Tridiagonal([1.0 + 2im, -1.0im], [4.0 + 1im, 5.0 - 2im, 6.0 + 0im], [2.0 - 1im, 1.0 + 1im])
        for alg in (nothing, DirectLdiv!(), DirectLdiv!(Val(false)))
            x = [1.0 + 1im, -2.0, 3.0im]
            cache = init(LinearProblem(copy(A), adjoint(A) * x), alg)
            for y in (x, [2.0im, 1.0 - 1im, -1.0])
                cache.b = adjoint(A) * y
                sol = solve!(cache; adjoint = true)
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ y
                @test cache.A == A
            end
        end
    end
end

@testset "A direct adjoint solve reports a zero LDLt pivot as Failure (#1443)" begin
    # invertible, but the unpivoted LDLt of a `SymTridiagonal` meets a zero pivot
    A = SymTridiagonal([0.0, 1.0], [1.0])
    for alg in (DirectLdiv!(), DirectLdiv!(Val(false)))
        cache = init(LinearProblem(copy(A), [1.0, 2.0]), alg)
        @test solve!(cache; adjoint = true).retcode == ReturnCode.Failure
        cache = init(LinearProblem(copy(A), [1.0, 2.0]), alg)
        @test_throws LinearAlgebra.ZeroPivotException LinearSolve._adjoint_solve(
            cache, [1.0, 2.0]
        )
    end
end

# A user-defined operator whose `ldiv!` goes through a sparse LU, for `A` and its
# adjoint. UMFPACK reports a singular matrix as `SingularException(0)`, without a pivot
# index.
struct SparseLUOperator{M, F} <: AbstractMatrix{Float64}
    A::M
    F::F
end
SparseLUOperator(A) = SparseLUOperator(A, lu(A; check = false))
Base.size(A::SparseLUOperator) = size(A.A)
Base.getindex(A::SparseLUOperator, i::Int, j::Int) = A.A[i, j]
Base.copy(A::SparseLUOperator) = A
function LinearAlgebra.ldiv!(u::AbstractVector, A::SparseLUOperator, b::AbstractVector)
    return ldiv!(u, A.F, b)
end
function LinearAlgebra.ldiv!(
        u::AbstractVector, A::Adjoint{<:Any, <:SparseLUOperator}, b::AbstractVector
    )
    return ldiv!(u, adjoint(parent(A).F), b)
end

@testset "A direct adjoint solve reports SingularException(0) as Singular (#1443)" begin
    # rows 1 and 2 of `adjoint(S)` are equal, so `adjoint(S) * u = rhs` has no solution
    S = SparseLUOperator(sparse([1.0 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 1.0]))
    rhs = [1.0, 2.0, 3.0]
    @test_throws LinearAlgebra.SingularException(0) ldiv!(zeros(3), adjoint(S), rhs)
    A = SparseLUOperator(sparse([4.0 1.0 0.0; 2.0 4.0 1.0; 0.0 1.0 4.0]))
    x = [1.0, -2.0, 3.0]
    for alg in (DirectLdiv!(), DirectLdiv!(Val(false)))
        cache = init(LinearProblem(S, copy(rhs)), alg)
        @test solve!(cache; adjoint = true).retcode == ReturnCode.Singular
        # the vector-returning path the reverse-mode rules use throws
        cache = init(LinearProblem(S, copy(rhs)), alg)
        @test_throws LinearAlgebra.SingularException LinearSolve._adjoint_solve(
            cache, copy(rhs)
        )
        cache = init(LinearProblem(A, adjoint(A.A) * x), alg)
        sol = solve!(cache; adjoint = true)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x
        @test LinearSolve._adjoint_solve(cache, adjoint(A.A) * x) ≈ x
    end
end

@testset "The DirectLdiv! pullback takes sparse and strided cotangents (#1443)" begin
    A = SparseLUOperator(sparse([4.0 1.0 0.0; 2.0 4.0 1.0; 0.0 1.0 4.0]))
    b = [1.0, 2.0, 3.0]
    # UMFPACK takes neither a sparse nor a strided vector
    strided = view([0.0, 9.0, 1.0, 9.0, 0.0], 1:2:5)
    for alg in (DirectLdiv!(), DirectLdiv!(Val(false))),
            ∂u in ([0.0, 1.0, 0.0], sparsevec([2], [1.0], 3), strided)

        sol, pullback = Zygote.ChainRulesCore.rrule(solve, LinearProblem(A, copy(b)), alg)
        @test sol.u ≈ Matrix(A) \ b
        ∂prob = pullback((; u = ∂u))[2]
        λ = adjoint(Matrix(A)) \ Array(∂u)
        @test ∂prob.b ≈ λ
        @test ∂prob.A ≈ -λ * adjoint(sol.u)
    end
    @test parent(strided) == [0.0, 9.0, 1.0, 9.0, 0.0]
end

# An operator whose adjoint `ldiv!` takes only a `Vector`.
struct VectorAdjointSolve{M} <: AbstractMatrix{Float64}
    A::M
end
Base.size(A::VectorAdjointSolve) = size(A.A)
Base.getindex(A::VectorAdjointSolve, i::Int, j::Int) = A.A[i, j]
Base.copy(A::VectorAdjointSolve) = A
function LinearAlgebra.ldiv!(u::AbstractVector, A::VectorAdjointSolve, b::AbstractVector)
    return copyto!(u, A.A \ b)
end
function LinearAlgebra.ldiv!(
        u::Vector{Float64}, A::Adjoint{<:Any, <:VectorAdjointSolve}, b::Vector{Float64}
    )
    return copyto!(u, adjoint(parent(A).A) \ b)
end

@testset "A direct adjoint solve with an aliased view for b (#1443)" begin
    A = VectorAdjointSolve([2.0 1.0; 0.0 4.0])
    x = [1.0, 2.0]
    for alg in (DirectLdiv!(), DirectLdiv!(Val(false)))
        buffer = [2.0, 7.0, 9.0, 7.0]
        cache = init(
            LinearProblem(A, view(buffer, 1:2:3)), alg;
            alias = SciMLBase.LinearAliasSpecifier(alias_b = true)
        )
        @test cache.b isa SubArray
        sol = solve!(cache; adjoint = true)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x
        @test sol.u === cache.u
        @test buffer == [2.0, 7.0, 9.0, 7.0]
    end
end

# An operator whose adjoint `ldiv!` overwrites the matrix it wraps.
@static if VERSION >= v"1.11"
    struct TridiagonalOperator{M} <: AbstractMatrix{Float64}
        A::M
    end
    Base.size(A::TridiagonalOperator) = size(A.A)
    Base.getindex(A::TridiagonalOperator, i::Int, j::Int) = A.A[i, j]
    Base.copy(A::TridiagonalOperator) = TridiagonalOperator(copy(A.A))
    function LinearAlgebra.ldiv!(
            u::AbstractVector, A::TridiagonalOperator, b::AbstractVector
        )
        return ldiv!(u, copy(A.A), b)
    end
    function LinearAlgebra.ldiv!(
            u::AbstractVector, A::Adjoint{<:Any, <:TridiagonalOperator}, b::AbstractVector
        )
        return ldiv!(u, adjoint(parent(A).A), b)
    end

    @testset "A direct adjoint solve keeps a wrapped matrix (#1443)" begin
        T = Tridiagonal([1.0, -1.0], [4.0, 5.0, 6.0], [2.0, 1.0])
        x = [1.0, -2.0, 3.0]
        rhs = adjoint(T) * x
        # the backend does overwrite its matrix
        W = TridiagonalOperator(copy(T))
        ldiv!(zeros(3), adjoint(W), rhs)
        @test W.A != T
        for alg in (DirectLdiv!(), DirectLdiv!(Val(false)))
            cache = init(LinearProblem(TridiagonalOperator(copy(T)), copy(rhs)), alg)
            for _ in 1:2
                sol = solve!(cache; adjoint = true)
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ x
                @test adjoint(T) * sol.u ≈ rhs
                @test LinearSolve._adjoint_solve(cache, rhs) ≈ x
                @test cache.A.A == T
            end
        end
    end
end

# A `Float64` operator that solves only for `Float32` vectors, as a mixed-precision
# backend would.
struct Float32Solve{M} <: AbstractMatrix{Float64}
    A::M
end
Base.size(A::Float32Solve) = size(A.A)
Base.getindex(A::Float32Solve, i::Int, j::Int) = A.A[i, j]
Base.copy(A::Float32Solve) = A
for M in (:Float32Solve, :(Adjoint{<:Any, <:Float32Solve}))
    @eval function LinearAlgebra.ldiv!(u::Vector{Float32}, A::$M, b::Vector{Float32})
        return copyto!(u, Matrix(A) \ b)
    end
    @eval function LinearAlgebra.ldiv!(::AbstractVector, ::$M, ::AbstractVector)
        error("this backend solves only for Float32 vectors")
    end
end

@testset "The DirectLdiv! pullback keeps the cotangent's element type (#1443)" begin
    A = Float32Solve([2.0 1.0; 0.0 4.0])
    b = Float32[4, 8]
    ∂u = Float32[2, 9]
    for alg in (DirectLdiv!(), DirectLdiv!(Val(false)))
        sol, pullback = Zygote.ChainRulesCore.rrule(solve, LinearProblem(A, copy(b)), alg)
        @test sol.u ≈ Float32[1, 2]
        ∂prob = pullback((; u = ∂u))[2]
        @test ∂prob.b isa Vector{Float32}
        @test ∂prob.b ≈ Float32[1, 2]
        @test ∂prob.A ≈ -Float32[1, 2] * adjoint(sol.u)
    end
end

@static if VERSION < v"1.11"
    @testset "adjoint after the default's QR fallback on a Tridiagonal" begin
        # On Julia 1.10 the default factors a `Tridiagonal` with LU; on this singular
        # system it fails and the default falls back to dense column-pivoted QR.
        A = Tridiagonal([1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 0.0])
        cache = init(LinearProblem(copy(A), [1.0, 1.0, 1.0]))
        @test solve!(cache).retcode == ReturnCode.Success
        @test cache.cacheval.fell_back_to_qr
        dy = [1.0, -2.0, 0.5]
        cache.b = dy
        sol = solve!(cache; adjoint = true)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ pinv(Matrix(A))' * dy
    end
end

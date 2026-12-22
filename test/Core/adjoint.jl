using Zygote, ForwardDiff
using LinearSolve, LinearAlgebra, Test
using FiniteDiff, RecursiveFactorization
using InteractiveUtils, Random, SparseArrays, StaticArrays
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

    cache = init(
        LinearProblem(copy(tall_A), copy(tall_b)),
        LinearSolve.DefaultLinearSolver(
            LinearSolve.DefaultAlgorithmChoice.NormalCholeskyFactorization
        )
    )
    solve!(cache)
    @test LinearSolve._adjoint_solve(cache, tall_adjoint_rhs) ≈
        tall_A * ((adjoint(tall_A) * tall_A) \ tall_adjoint_rhs)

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

    # https://github.com/SciML/LinearSolve.jl/issues/1309
    # Reverse mode used the square-system formula `-lambda x'` for every shape, dropping
    # the term a pseudoinverse solve carries, so it disagreed with forward mode.
    @testset "reverse-mode gradients for a non-square A" begin
        Random.seed!(1309)
        for (rows, cols) in ((9, 4), (4, 9))
            A = randn(rows, cols)
            bvec = randn(rows)
            reference = ForwardDiff.gradient(
                Av -> sum(reshape(Av, rows, cols) \ bvec), vec(A)
            )
            algs = rows > cols ?
                (
                    SVDFactorization(), QRFactorization(), NormalCholeskyFactorization(),
                    KrylovJL_LSMR(), nothing,
                ) :
                (SVDFactorization(), QRFactorization(ColumnNorm()), KrylovJL_LSMR(), nothing)
            for alg in algs
                g(Av) = sum(
                    (
                        alg === nothing ?
                            solve(LinearProblem(reshape(Av, rows, cols), bvec)) :
                            solve(LinearProblem(reshape(Av, rows, cols), bvec), alg)
                    ).u
                )
                @test Zygote.gradient(g, vec(A))[1] ≈ reference rtol = 1.0e-6
            end
        end

        # a static `A` has an immutable cotangent; varying A[3, 1] to t gives
        # sum(x) = (1 + 3t) / (1 + t^2) + 2, whose derivative at t = 0.5 is 4/5
        As = @SMatrix [1.0 0.0; 0.0 1.0; 0.5 0.0]
        bs = @SVector [1.0, 2.0, 3.0]
        for alg in (NormalCholeskyFactorization(), KrylovJL_LSMR())
            @test Zygote.gradient(X -> sum(solve(LinearProblem(X, bs), alg).u), As)[1][3, 1] ≈ 0.8 rtol = 1.0e-6
        end

        # the correction solves with the adjoint override too, so a wide QR works with it
        Aw = [1.0 0.0 0.0; 0.0 1.0 0.5]
        bw = [1.0, 2.0]
        sensealg = LinearSolveAdjoint(linsolve = KrylovJL_LSMR())
        for alg in (QRFactorization(ColumnNorm()), nothing)
            dA, db = Zygote.gradient(Aw, bw) do A, b
                prob = LinearProblem(A, b)
                sum((alg === nothing ? solve(prob; sensealg) : solve(prob, alg; sensealg)).u)
            end
            @test db ≈ [1, 6 / 5]
            @test dA[1, 3] ≈ -2 / 5
        end

        # The trust-region solution is locally constant at 1 as A[2, 1] varies.
        A_bounded = reshape([2.0, 0.0], 2, 1)
        bounded_loss(A) = sum(solve(LinearProblem(A, [6.0, 2.0]), KrylovJL_LSMR(; radius = 1.0)).u)
        @test Zygote.gradient(bounded_loss, A_bounded)[1][2, 1] ≈ 0.0 atol = 1.0e-8

        # Scaling the weighted problem's A by 1 + t gives x(t) = 0.8 / (1 + t).
        A_weighted = ones(2, 1)
        weighted_loss(A) = sum(
            solve(
                LinearProblem(A, [1.0, 0.0]), KrylovJL_LSMR(); Pl = Diagonal([1.0, 4.0])
            ).u
        )
        @test sum(Zygote.gradient(weighted_loss, A_weighted)[1]) ≈ -0.8

        @testset "Sparse QR basic solution" begin
            algs = (nothing, SparseColumnPivotedQRFactorization())
            if Base.USE_GPL_LIBS
                algs = (algs..., QRFactorization())
            end
            for alg in algs
                A = sparse([2.0 0.3])
                dA, = Zygote.gradient(A) do matrix
                    sum(solve(LinearProblem(matrix, [1.0]), alg).u)
                end
                @test dA ≈ [-0.25 0.0]

                A = sparse(reshape([2.0, 0.5], 2, 1))
                dA, = Zygote.gradient(A) do matrix
                    sum(solve(LinearProblem(matrix, [1.0, 2.0]), alg).u)
                end
                @test vec(dA) ≈ [-124, 88] / 289
            end
            if Base.USE_GPL_LIBS
                A = sparse([2.0 0.3])
                sensealg = LinearSolveAdjoint(linsolve = KrylovJL_LSMR())
                dA, = Zygote.gradient(A) do matrix
                    dot(
                        [2.0, 0.3],
                        solve(LinearProblem(matrix, [1.0]), QRFactorization(); sensealg).u
                    )
                end
                @test dA ≈ [-0.5 0.0]

                A_sp = sparse([1.0 0.0; 0.0 1.0; 0.5 0.0; 0.0 0.5])
                b_sp = [1.0, 2.0, 3.0, 4.0]
                spqr_alg = LinearSolve.DefaultLinearSolver(
                    LinearSolve.DefaultAlgorithmChoice.QRFactorization
                )
                c_sp = init(LinearProblem(copy(A_sp), copy(b_sp)), spqr_alg)
                solve!(c_sp)
                @test LinearSolve._adjoint_solve(c_sp, ones(2)) ≈
                    adjoint(Matrix(A_sp)) \ ones(2)
                dA_sp, = Zygote.gradient(A_sp) do matrix
                    sum(solve(LinearProblem(matrix, b_sp), spqr_alg).u)
                end
                @test dA_sp[3, 1] ≈ 0.8
            end
        end

        @testset "Krylov correction iteration budget" begin
            A = [diagm(10.0 .^ range(0, -4; length = 6)); zeros(1, 6)]
            bvec = A[:, end]
            bvec[end] = 1.0
            stopping = (axtol = 1.0e-14, btol = 1.0e-14, etol = 1.0e-14)
            alg = KrylovJL_LSMR(; stopping...)
            sensealg = LinearSolveAdjoint(linsolve = KrylovJL_LSMR(; stopping..., itmax = 200))
            loss(A, maxiters) = sum(
                solve(
                    LinearProblem(A, bvec), alg;
                    abstol = 1.0e-12, reltol = 1.0e-12, maxiters, sensealg
                ).u
            )
            dA, = Zygote.gradient(A -> loss(A, 200), A)
            @test dA[6, 6] ≈ -1.0e4 rtol = 1.0e-6
            @test dA[7, 6] ≈ 1.0e8 rtol = 1.0e-6
            @test loss(A, 1) ≈ 1.0
            @test_throws ErrorException Zygote.gradient(A -> loss(A, 1), A)

            Aw = [A[1:6, :] zeros(6)]
            bw = Aw * ones(7)
            for mode in (LinearSolveAdjoint(), LinearSolveAdjoint(linsolve = alg))
                dAw, = Zygote.gradient(Aw) do matrix
                    solve(
                        LinearProblem(matrix, bw), alg;
                        abstol = 1.0e-12, reltol = 1.0e-12, maxiters = 200, sensealg = mode
                    ).u[end]
                end
                @test dAw[6, 7] ≈ 1.0e4 rtol = 1.0e-6
                @test dAw[1, 7] - 1.0e-4 * dAw[6, 7] ≈ 0.0 atol = 1.0e-6
            end
        end

        @testset "Small Float32 least-squares residual" begin
            A = reshape(Float32[1.0e-20, 0], 2, 1)
            for alg in (SVDFactorization(), QRFactorization()), b2 in (0.0f0, 1.0f-20)
                bvec = Float32[1.0e-20, b2]
                dA, = Zygote.gradient(A) do matrix
                    sum(solve(LinearProblem(matrix, bvec), alg).u)
                end
                expected = Float32[-1.0e20, iszero(b2) ? 0 : 1.0e20]
                @test vec(dA) ≈ expected rtol = 1.0f-6
            end

            A = reshape(Float32[1.0e-10, 0], 2, 1)
            for alg in (SVDFactorization(), QRFactorization())
                dA, = Zygote.gradient(A) do matrix
                    1.0f-20 * sum(solve(LinearProblem(matrix, Float32[0, 1.0e-38]), alg).u)
                end
                @test dA[2, 1] ≈ 1.0f-38 rtol = 1.0f-5
            end

            for alg in (SVDFactorization(), QRFactorization()),
                    (a, b1) in ((1.0f-20, 1.0f0), (1.0f20, 1.0f20))
                A = reshape(Float32[a, 0], 2, 1)
                dA, = Zygote.gradient(A) do matrix
                    a * solve(LinearProblem(matrix, Float32[b1, 0]), alg).u[1]
                end
                @test vec(dA) ≈ Float32[-b1 / a, 0] rtol = 1.0f-6
            end

            Aw = Float32[1.0e-20 0]
            dAw, = Zygote.gradient(Aw) do matrix
                1.0f-20 * solve(LinearProblem(matrix, Float32[1]), SVDFactorization()).u[2]
            end
            @test dAw ≈ Float32[0 1.0e20] rtol = 1.0f-6
        end

        # rank one along a direction that keeps it so: x[2] = t / (1 + t^2) for the tall
        # [1 t; 0 0; 0 0] and x[1] = t / (1 + t^2) for the wide [1 0 0; t 0 0], both with
        # derivative 1 at t = 0
        At = [1.0 0.0; 0.0 0.0; 0.0 0.0]
        Aw = [1.0 0.0 0.0; 0.0 0.0 0.0]
        for alg in (SVDFactorization(), QRFactorization(ColumnNorm()), nothing)
            solve_u(A, b) = (alg === nothing ? solve(LinearProblem(A, b)) : solve(LinearProblem(A, b), alg)).u
            @test Zygote.gradient(A -> solve_u(A, [1.0, 1.0, 0.0])[2], At)[1][1, 2] ≈ 1
            @test Zygote.gradient(A -> solve_u(A, [0.0, 1.0])[1], Aw)[1][2, 1] ≈ 1
        end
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

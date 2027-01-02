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

        # A preconditioned adjoint override must not change the dense minimum-norm metric.
        sa_pre = LinearSolveAdjoint(linsolve = KrylovJL_LSMR(), Pl = Diagonal([1.0, 2.0]))
        for alg in (nothing, QRFactorization(ColumnNorm()), SVDFactorization())
            dA_p, db_p = Zygote.gradient([1.0 1.0], [2.0]) do A, b
                prob = LinearProblem(A, b)
                sol = alg === nothing ?
                    solve(prob; sensealg = sa_pre, verbose = false) :
                    solve(prob, alg; sensealg = sa_pre, verbose = false)
                sol.u[1]
            end
            @test db_p ≈ [0.5] rtol = 1.0e-12
            @test dA_p ≈ [0.0 -1.0] rtol = 1.0e-12 atol = 1.0e-12
        end

        for sa_k in (
                LinearSolveAdjoint(linsolve = KrylovJL_LSMR(λ = 1.0)),
                LinearSolveAdjoint(linsolve = KrylovJL_LSMR(), Pl = Diagonal([1.0, 2.0])),
                LinearSolveAdjoint(Pl = Diagonal([1.0, 2.0])),
            )
            dA_k, db_k = Zygote.gradient([1.0 1.0], [2.0]) do matrix, rhs
                solve(LinearProblem(matrix, rhs), KrylovJL_LSMR(); sensealg = sa_k, verbose = false).u[1]
            end
            @test db_k ≈ [0.5] rtol = 1.0e-12
            @test dA_k ≈ [0.0 -1.0] rtol = 1.0e-12 atol = 1.0e-12
        end

        db_tall_p, = Zygote.gradient([2.0, 3.0]) do rhs
            solve(
                LinearProblem(reshape([1.0, 1.0], 2, 1), rhs), KrylovJL_LSMR();
                sensealg = LinearSolveAdjoint(Pr = Diagonal([1.0, 2.0])), verbose = false
            ).u[1]
        end
        @test db_tall_p ≈ [0.5, 0.5] rtol = 1.0e-12

        for sa_c in (
                LinearSolveAdjoint(),
                LinearSolveAdjoint(linsolve = KrylovJL_LSMR(precs = (A, p) -> (I, I))),
            )
            dA_c, db_c = Zygote.gradient([1.0 1.0], [2.0]) do matrix, rhs
                dot(
                    [1.0, 0.0],
                    solve(
                        LinearProblem(matrix, rhs), KrylovJL_CRAIGMR();
                        sensealg = sa_c, maxiters = 200, verbose = false
                    ).u
                )
            end
            @test db_c ≈ [0.5] rtol = 1.0e-12
            @test dA_c ≈ [0.0 -1.0] rtol = 1.0e-12 atol = 1.0e-12
        end

        A_tol = [1.0 0.0; 0.0 1.0e-8; 0.0 0.0]
        alg_id_precs = KrylovJL_LSMR(;
            precs = (A, p) -> (I, I), axtol = 1.0e-14, btol = 1.0e-14,
            etol = 1.0e-14, conlim = 1.0e15
        )
        dA_tol, db_tol = Zygote.gradient(A_tol, [1.0, 0.0, 0.0]) do matrix, rhs
            sum(
                solve(
                    LinearProblem(matrix, rhs), alg_id_precs;
                    abstol = 1.0e-14, reltol = 1.0e-14, maxiters = 200, verbose = false
                ).u
            )
        end
        @test db_tol[2] ≈ 1.0e8 rtol = 1.0e-6
        @test dA_tol[2, 1] ≈ -1.0e8 rtol = 1.0e-6
        @test dA_tol[1, 2] ≈ 0.0 atol = 1.0e-8

        sa_id_precs = LinearSolveAdjoint(linsolve = alg_id_precs)
        dA_tov, db_tov = Zygote.gradient(A_tol, [1.0, 0.0, 0.0]) do matrix, rhs
            sum(
                solve(
                    LinearProblem(matrix, rhs), KrylovJL_LSMR();
                    sensealg = sa_id_precs, abstol = 1.0e-14, reltol = 1.0e-14,
                    maxiters = 200, verbose = false
                ).u
            )
        end
        @test db_tov[2] ≈ 1.0e8 rtol = 1.0e-6
        @test dA_tov[2, 1] ≈ -1.0e8 rtol = 1.0e-6
        @test dA_tov[1, 2] ≈ 0.0 atol = 1.0e-8

        for P_ov in (I, Diagonal(ones(2)), Diagonal([2.0, 1.0]), Matrix(1.0 * I, 2, 2))
            adj_ov = KrylovJL_LSMR(;
                precs = (A, p) -> (p.left, I), axtol = 1.0e-14, btol = 1.0e-14,
                etol = 1.0e-14, conlim = 1.0e15
            )
            dA_ov, db_ov = Zygote.gradient(A_tol, [1.0, 0.0, 0.0]) do matrix, rhs
                sum(
                    solve(
                        LinearProblem(matrix, rhs, (left = P_ov,)), KrylovJL_LSMR();
                        sensealg = LinearSolveAdjoint(linsolve = adj_ov),
                        abstol = 1.0e-14, reltol = 1.0e-14, maxiters = 200, verbose = false
                    ).u
                )
            end
            @test db_ov[2] ≈ 1.0e8 rtol = 1.0e-6
            @test dA_ov[2, 1] ≈ -1.0e8 rtol = 1.0e-6
            @test dA_ov[1, 2] ≈ 0.0 atol = 1.0e-8
        end

        alg_param_precs = KrylovJL_LSMR(precs = (A, p) -> (p.left, I))
        dA_pp, db_pp = Zygote.gradient(reshape([1.0, 0.0], 2, 1), [1.0, 2.0]) do matrix, rhs
            sum(
                solve(
                    LinearProblem(matrix, rhs, (left = I,)), alg_param_precs;
                    sensealg = LinearSolveAdjoint(linsolve = KrylovJL_LSMR()),
                    maxiters = 200, verbose = false
                ).u
            )
        end
        @test dA_pp ≈ reshape([-1.0, 2.0], 2, 1) rtol = 1.0e-12
        @test db_pp ≈ [1.0, 0.0] rtol = 1.0e-12

        for alg_id_w in (
                KrylovJL_CRAIGMR(M = Diagonal(ones(1))),
                KrylovJL_CRAIGMR(N = Diagonal(ones(2))),
            )
            dA_iw, = Zygote.gradient([1.0 1.0]) do matrix
                solve(
                    LinearProblem(matrix, [2.0]), alg_id_w;
                    sensealg = LinearSolveAdjoint(linsolve = KrylovJL_LSMR()),
                    maxiters = 200, verbose = false
                ).u[1]
            end
            @test dA_iw ≈ [0.0 -1.0] rtol = 1.0e-12 atol = 1.0e-12
        end

        dA_lsmr_id, = Zygote.gradient(reshape([1.0, 0.0], 2, 1)) do matrix
            sum(
                solve(
                    LinearProblem(matrix, [1.0, 2.0]), KrylovJL_LSMR();
                    Pl = Diagonal(ones(2)), maxiters = 200, verbose = false
                ).u
            )
        end
        @test dA_lsmr_id ≈ reshape([-1.0, 2.0], 2, 1) rtol = 1.0e-12

        A_s = @SMatrix [1.0; 0.0;;]
        b_s = @SVector [1.0, 2.0]
        sa_s = LinearSolveAdjoint(linsolve = KrylovJL_LSMR(precs = (A, p) -> (I, I)))
        dA_s, = Zygote.gradient(A_s) do matrix
            only(
                solve(
                    LinearProblem(matrix, b_s), SVDFactorization();
                    sensealg = sa_s, maxiters = 200, verbose = false
                ).u
            )
        end
        @test dA_s ≈ (@SMatrix [-1.0; 2.0;;]) rtol = 1.0e-12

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

            # Inactive-column cotangents must stay zero under an adjoint override.
            A_basic = sparse([2.0 0.25; 2.0 0.25; 2.0 0.25])
            b_basic = [1.0, -1.0, 0.0]
            H_basic = Diagonal(b_basic) * A_basic
            sensealg = LinearSolveAdjoint(linsolve = KrylovJL_LSMR())
            basic_algs = Base.USE_GPL_LIBS ?
                (QRFactorization(), SparseColumnPivotedQRFactorization(), nothing) :
                (SparseColumnPivotedQRFactorization(), nothing)
            for alg in basic_algs
                dA_b, db_b = Zygote.gradient(A_basic, b_basic) do matrix, rhs
                    prob = LinearProblem(matrix, rhs)
                    sol = alg === nothing ? solve(prob; sensealg) : solve(prob, alg; sensealg)
                    sol.u[2]
                end
                @test dot(dA_b, H_basic) ≈ 0.0 atol = 1.0e-12
                @test db_b ≈ zeros(3) atol = 1.0e-12

                _, db_w = Zygote.gradient(sparse([2.0 0.3]), [1.0]) do matrix, rhs
                    prob = LinearProblem(matrix, rhs)
                    sol = alg === nothing ? solve(prob; sensealg) : solve(prob, alg; sensealg)
                    sol.u[2]
                end
                @test db_w ≈ [0.0] atol = 1.0e-12
            end

            # Active-column restriction preserves the original problem's `maxiters`.
            A_wide_sp = sparse([diagm(10.0 .^ range(0, -4; length = 6)) zeros(6)])
            b_wide_sp = ones(6)
            lsmr_tight = KrylovJL_LSMR(axtol = 1.0e-14, btol = 1.0e-14, etol = 1.0e-14)
            sensealg_tight = LinearSolveAdjoint(linsolve = lsmr_tight)
            for alg in basic_algs
                db_iter, = Zygote.gradient(b_wide_sp) do rhs
                    prob = LinearProblem(A_wide_sp, rhs)
                    sol = alg === nothing ?
                        solve(
                            prob; sensealg = sensealg_tight,
                            maxiters = 200, abstol = 1.0e-12, reltol = 1.0e-12
                        ) :
                        solve(
                            prob, alg; sensealg = sensealg_tight,
                            maxiters = 200, abstol = 1.0e-12, reltol = 1.0e-12
                        )
                    sum(sol.u)
                end
                @test db_iter[end] ≈ 1.0e4 rtol = 1.0e-6
            end

            # Square rank-deficient sparse QR active-column restriction preserves `maxiters`
            # and checks the restricted solve's return code.
            if Base.USE_GPL_LIBS
                r = 10
                v = 10.0 .^ range(0, -5; length = r)
                A_sq_sp = [spdiagm(v) spdiagm(sqrt.(1 .- v .^ 2)); spzeros(r, 2r)]
                b_sq_sp = ones(2r)
                d_sq_sp = A_sq_sp' * b_sq_sp
                sa_sq_sp = LinearSolveAdjoint(
                    linsolve = KrylovJL_LSMR(axtol = 1.0e-14, btol = 1.0e-14, etol = 1.0e-14)
                )
                sq_opts = (; abstol = 1.0e-14, reltol = 1.0e-14, verbose = false)
                sq_loss(rhs, maxiters) = dot(
                    d_sq_sp,
                    solve(
                        LinearProblem(A_sq_sp, rhs), QRFactorization();
                        sensealg = sa_sq_sp, maxiters, sq_opts...
                    ).u
                )
                db_sq_ok, = Zygote.gradient(rhs -> sq_loss(rhs, 200), b_sq_sp)
                @test db_sq_ok[r] ≈ 1.0 rtol = 1.0e-6
                @test_throws ErrorException Zygote.gradient(rhs -> sq_loss(rhs, 20), b_sq_sp)
            end

            # Forward `Pl` becomes an adjoint right preconditioner; keep basic-QR adjoint.
            A_pl = sparse([1.0 2.0; 2.0 4.0; 3.0 6.0])
            b_pl = [2.0, -1.0, 0.0]
            P_pl = Diagonal([1.0, 2.0, 3.0])
            for alg in basic_algs
                _, db_pl = Zygote.gradient(A_pl, b_pl) do matrix, rhs
                    prob = LinearProblem(matrix, rhs)
                    sol = alg === nothing ?
                        solve(prob; Pl = P_pl, sensealg) :
                        solve(prob, alg; Pl = P_pl, sensealg)
                    sol.u[1]
                end
                @test db_pl ≈ [1, 2, 3] / 14 rtol = 1.0e-12
            end

            for ls in (
                    KrylovJL_LSMR(precs = (A, p) -> (I, P_pl)),
                    KrylovJL_LSMR(N = P_pl),
                    KrylovJL_LSMR(M = Diagonal([2.0, 3.0])),
                )
                sa_own = LinearSolveAdjoint(linsolve = ls)
                for alg in basic_algs
                    db_own, = Zygote.gradient([1.0, 2.0, 3.0]) do rhs
                        prob = LinearProblem(A_pl, rhs)
                        sol = alg === nothing ?
                            solve(prob; sensealg = sa_own) :
                            solve(prob, alg; sensealg = sa_own)
                        sol.u[1]
                    end
                    @test db_own ≈ [1, 2, 3] / 14 rtol = 1.0e-12
                end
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

            A_uf = reshape(Float32[1.0e20, 0], 2, 1)
            b_uf = Float32[0, 1.0e20]
            A_mix = Float32[1.0e20 0.0; 0.0 1.0e20; 0.0 0.0]
            b_mix = Float32[0.0, 0.0, 1.0e20]
            for alg in (SVDFactorization(), QRFactorization())
                dA_uf, = Zygote.gradient(A_uf) do matrix
                    1.0f-10 * sum(solve(LinearProblem(matrix, b_uf), alg).u)
                end
                @test dA_uf[2, 1] ≈ 1.0f-30 rtol = 1.0f-5

                dA_sub, = Zygote.gradient(A_uf) do matrix
                    1.0f-5 * sum(solve(LinearProblem(matrix, b_uf), alg).u)
                end
                @test dA_sub[2, 1] ≈ 1.0f-25 rtol = 1.0f-5

                for (w1, expected) in ((1.0f-5, 1.0f-25), (1.0f-10, 1.0f-30))
                    dA_mix, = Zygote.gradient(A_mix) do matrix
                        dot(Float32[w1, 1.0f5], solve(LinearProblem(matrix, b_mix), alg).u)
                    end
                    @test dA_mix[3, 1] ≈ expected rtol = 1.0f-5
                end

                dA_mix_small, = Zygote.gradient(A_mix) do matrix
                    dot(
                        Float32[1.0f-10, 1.0f5],
                        solve(LinearProblem(matrix, Float32[0.0, 0.0, 1.0e15]), alg).u
                    )
                end
                @test dA_mix_small[3, 1] ≈ 1.0f-35 rtol = 1.0f-5

                A_retry = Float32[1.0e10 0; 1.0e10 0; 1.0e10 0; 0 1.0e10; 0 0]
                b_retry = Float32[0, 0, 0, 0, 1.0e30]
                dx_retry = Float32[6.0e18, 0]
                dA_retry, = Zygote.gradient(A_retry) do matrix
                    dot(dx_retry, solve(LinearProblem(matrix, b_retry), alg).u)
                end
                expected_retry = zeros(Float32, 5, 2)
                expected_retry[5, 1] = 2.0f28
                @test all(isfinite, dA_retry)
                @test dA_retry ≈ expected_retry rtol = 1.0f-5 atol = 1.0f-5

                A_fix = Float32[1 0; 0 1; 0 0; 0 0]
                b_fix = Float32[0, 0, 1.0e30, 1.0e-20]
                dA_fix, = Zygote.gradient(A_fix) do matrix
                    dot(Float32[1.0e6, 0], solve(LinearProblem(matrix, b_fix), alg).u)
                end
                @test dA_fix[3, 1] ≈ 1.0f36 rtol = 1.0f-5
                @test dA_fix[4, 1] ≈ 1.0f-14 rtol = 1.0f-5

                A_both_svd = Float32[1.0e10 0; 0 1.0e15; 0 0; 0 0]
                dA_both_svd, = Zygote.gradient(A_both_svd) do matrix
                    dot(Float32[1.0e16, 1.0e-15], solve(LinearProblem(matrix, b_fix), alg).u)
                end
                @test dA_both_svd[3, 1] ≈ 1.0f26 rtol = 1.0f-5
                @test dA_both_svd[4, 1] ≈ 1.0f-24 rtol = 1.0f-5
                @test dA_both_svd[3, 2] ≈ 1.0f-15 rtol = 1.0f-5

                if alg isa QRFactorization
                    # Condition number 1e20 exceeds 1 / eps(Float32), so SVD truncates rank to 1.
                    A_both = Float32[1 0; 0 1.0e20; 0 0; 0 0]
                    dA_both, = Zygote.gradient(A_both) do matrix
                        dot(Float32[1.0e6, 1.0e-10], solve(LinearProblem(matrix, b_fix), alg).u)
                    end
                    @test dA_both[3, 1] ≈ 1.0f36 rtol = 1.0f-5
                    @test dA_both[4, 1] ≈ 1.0f-14 rtol = 1.0f-5
                    @test dA_both[3, 2] ≈ 1.0f-20 rtol = 1.0f-5
                end

                for (a, r_val, d_ext) in (
                        (1.0f15, 1.0f35, Float32[1.0e33, 1.0e-20]),
                        (1.0f-20, 1.0f-30, Float32[1.0, 1.0e-36]),
                        (1.0e160, 1.0e250, [1.0e308, 1.0e-20]),
                        (1.0e-160, 1.0e-250, [1.0, 1.0e-290]),
                        (1.0e-160, 1.0e-210, [1.0e-307, 1.0e148]),
                    )
                    T_ext = eltype(d_ext)
                    A_ext = T_ext[a 0; 0 a; 0 0]
                    b_ext = T_ext[0, 0, r_val]
                    dA_ext, = Zygote.gradient(A_ext) do matrix
                        dot(d_ext, solve(LinearProblem(matrix, b_ext), alg).u)
                    end
                    rtol_ext = T_ext === Float32 ? 1.0f-5 : 1.0e-12
                    @test dA_ext[3, 1] ≈ T_ext(big(r_val) * big(d_ext[1]) / big(a)^2) rtol = rtol_ext
                    @test dA_ext[3, 2] ≈ T_ext(big(r_val) * big(d_ext[2]) / big(a)^2) rtol = rtol_ext
                end

                A_c32 = reshape(ComplexF32[1.0f20, 0], 2, 1)
                H_c32 = reshape(ComplexF32[0, 1.0f20im], 2, 1)
                b_c32 = ComplexF32[0, 1.0f30]
                w_c32 = ComplexF32[1.0f10 + 1.0f-10im]
                f_c32(t) = real(dot(w_c32, solve(LinearProblem(A_c32 + t * H_c32, b_c32), alg).u))
                @test Zygote.gradient(f_c32, 0.0f0)[1] ≈ -1.0f0 rtol = 1.0f-5

                B_c32 = ComplexF32[1.0f-20 0; 0 1.0f-20; 0 0]
                v_c32 = ComplexF32[1 + 1.0f-36im, 0]
                y_c32 = ComplexF32[0, 0, 1.0f-30]
                G_c32, = Zygote.gradient(B_c32) do matrix
                    real(dot(v_c32, solve(LinearProblem(matrix, y_c32), alg).u))
                end
                @test real(G_c32[3, 1]) ≈ 1.0f10 rtol = 1.0f-5
                @test imag(G_c32[3, 1]) ≈ -1.0f-26 rtol = 1.0f-5

                A_c64 = reshape(ComplexF64[1.0e160, 0], 2, 1)
                H_c64 = reshape(ComplexF64[0, 1.0e160im], 2, 1)
                b_c64 = ComplexF64[0, 1.0e180]
                w_c64 = ComplexF64[1.0e80 + 1.0e-20im]
                f_c64(t) = real(dot(w_c64, solve(LinearProblem(A_c64 + t * H_c64, b_c64), alg).u))
                @test Zygote.gradient(f_c64, 0.0)[1] ≈ -1.0 rtol = 1.0e-12

                A_cm64 = reshape(ComplexF64[1.0e160, 0], 2, 1)
                b_cm64 = ComplexF64[0, complex(1.4e308, 1.4e308)]
                dA_cm64, = Zygote.gradient(A_cm64) do matrix
                    1.0e-20 * real(only(solve(LinearProblem(matrix, b_cm64), alg).u))
                end
                @test real(dA_cm64[2, 1]) ≈ 1.4e-32 rtol = 1.0e-12
                @test imag(dA_cm64[2, 1]) ≈ 1.4e-32 rtol = 1.0e-12

                A_cm32 = reshape(ComplexF32[1.0f20, 0], 2, 1)
                b_cm32 = ComplexF32[0, complex(3.0f38, 3.0f38)]
                dA_cm32, = Zygote.gradient(A_cm32) do matrix
                    1.0f-10 * real(only(solve(LinearProblem(matrix, b_cm32), alg).u))
                end
                @test real(dA_cm32[2, 1]) ≈ 3.0f-12 rtol = 1.0f-5
                @test imag(dA_cm32[2, 1]) ≈ 3.0f-12 rtol = 1.0f-5
            end
        end

        @testset "Pivoted QR numerical rank boundaries" begin
            for A in (
                    [1.0 0.0; 0.0 2 * eps()],
                    [1.0 1.0; 0.0 3 * eps(); 0.0 0.0],
                    [1.0 1.0 0.0; 0.0 3 * eps() 0.0],
                )
                m_r, n_r = size(A)
                F = qr(copy(A), ColumnNorm())
                d = [0.0; 1.0; zeros(n_r - 2)]
                expected = (F \ Matrix{Float64}(I, m_r, m_r))' * d
                _, db = Zygote.gradient(A, ones(m_r)) do matrix, rhs
                    dot(d, solve(LinearProblem(matrix, rhs), QRFactorization(ColumnNorm())).u)
                end
                @test db ≈ expected rtol = 1.0e-12 atol = 1.0e-12
            end

            A_fb = [1.0 0.0; 1.0 0.0; 0.0 2 * eps()]
            b_fb = [1.0, 1.0, 0.0]
            H_fb = [0.0 1.0; 0.0 1.0; 0.0 0.0]
            for alg in (nothing, QRFactorization(ColumnNorm())),
                    sa in (LinearSolveAdjoint(), LinearSolveAdjoint(linsolve = KrylovJL_LSMR()))
                dA_fb, db_fb = Zygote.gradient(A_fb, b_fb) do matrix, rhs
                    prob = LinearProblem(matrix, rhs)
                    sol = alg === nothing ?
                        solve(prob; sensealg = sa, verbose = false) :
                        solve(prob, alg; sensealg = sa, verbose = false)
                    sol.u[2]
                end
                @test db_fb ≈ zeros(3) atol = 1.0e-12
                @test dot(H_fb, dA_fb) ≈ 1.0 rtol = 1.0e-12
            end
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

@testset "adjoint of the default solve for structured matrices (#1550)" begin
    A0 = [4 0.1 0.2; 0.3 5 0.4; 0.5 0.6 6]
    A1 = [0.5 1.0 0.3; 0.2 -0.7 0.9; 0.8 0.4 0.6]
    b0 = [1.0, 2.0, 3.0]
    b1 = [2.0, -1.0, 1.0]
    wrappers = (
        Symmetric, UpperTriangular, LowerTriangular, UnitUpperTriangular,
        UnitLowerTriangular, Diagonal,
    )

    @testset for T in (Float64, ComplexF64), wrapper in wrappers
        A = wrapper(T <: Complex ? complex.(A0, A1) : copy(A0))
        b = T <: Complex ? complex.(b0, b1) : copy(b0)
        dy = reverse(b)
        algs = wrapper === Symmetric ? (nothing, BunchKaufmanFactorization()) : (nothing,)
        for alg in algs
            cache = init(LinearProblem(A, copy(b)), alg)
            @test solve!(cache).u ≈ Matrix(A) \ b
            cache.b = copy(dy)
            @test solve!(cache; adjoint = true).u ≈ Matrix(A)' \ dy
        end
    end
end

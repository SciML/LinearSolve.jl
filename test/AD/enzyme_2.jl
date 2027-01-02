using Enzyme, ForwardDiff
using LinearSolve, LinearAlgebra, Test
using FiniteDiff, RecursiveFactorization, SparseArrays

# https://github.com/SciML/LinearSolve.jl/issues/929
@testset "Symmetric BunchKaufman reverse" begin

    function bk_solve(b)
        A = Symmetric(Float64[4 1 0.5; 1 3 0.2; 0.5 0.2 2])
        prob = LinearProblem(A, copy(b))
        sol = solve(prob, BunchKaufmanFactorization())
        return sum(sol.u)
    end

    b = Float64[1.0, 2.0, 3.0]
    db = zero(b)

    Enzyme.autodiff(Reverse, Const(bk_solve), Active, Duplicated(copy(b), db))

    A = Symmetric(Float64[4 1 0.5; 1 3 0.2; 0.5 0.2 2])
    expected = A \ ones(3)
    @test db ≈ expected rtol = 1.0e-12 atol = 1.0e-12
end

# https://github.com/SciML/LinearSolve.jl/pull/935 — cover all of LinearAlgebra.jl
# Each test confirms Enzyme reverse-mode runs on the wrapper type and returns
# a finite, nontrivial gradient w.r.t. `b`.
#
# Use `set_runtime_activity(Reverse)` + `LUFactorization()` consistently for these
# wrapper-coverage tests to avoid algorithm-specific Enzyme limitations and keep
# the focus on wrapper-aware adjoint accumulation.

@testset "Hermitian reverse" begin
    n = 4
    _A = rand(n, n)
    _A = _A + _A'  # make symmetric
    A_herm = Hermitian(_A)
    b = rand(n)

    function f_herm(b)
        prob = LinearProblem(Hermitian(_A), copy(b))
        sol = solve(prob, LUFactorization())
        return sum(sol.u)
    end

    db_en = zero(b)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), Const(f_herm), Active,
        Duplicated(copy(b), db_en)
    )
    @test all(isfinite, db_en)
    @test !iszero(db_en)
end

@testset "UpperTriangular reverse" begin
    n = 4
    _A = triu(rand(n, n) + n * I)  # well-conditioned upper triangular
    A_ut = UpperTriangular(_A)
    b = rand(n)

    function f_ut(b)
        prob = LinearProblem(UpperTriangular(_A), copy(b))
        sol = solve(prob, LUFactorization())
        return sum(sol.u)
    end

    db_en = zero(b)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), Const(f_ut), Active,
        Duplicated(copy(b), db_en)
    )
    @test all(isfinite, db_en)
    @test !iszero(db_en)
end

@testset "LowerTriangular reverse" begin
    n = 4
    _A = tril(rand(n, n) + n * I)
    b = rand(n)

    function f_lt(b)
        prob = LinearProblem(LowerTriangular(_A), copy(b))
        sol = solve(prob, LUFactorization())
        return sum(sol.u)
    end

    db_en = zero(b)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), Const(f_lt), Active,
        Duplicated(copy(b), db_en)
    )
    @test all(isfinite, db_en)
    @test !iszero(db_en)
end

@testset "UnitUpperTriangular reverse" begin
    n = 4
    _A = triu(rand(n, n))
    for i in 1:n
        _A[i, i] = 1.0
    end
    b = rand(n)

    function f_uut(b)
        prob = LinearProblem(UnitUpperTriangular(_A), copy(b))
        sol = solve(prob, LUFactorization())
        return sum(sol.u)
    end

    db_en = zero(b)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), Const(f_uut), Active,
        Duplicated(copy(b), db_en)
    )
    @test all(isfinite, db_en)
    @test !iszero(db_en)
end

@testset "UnitLowerTriangular reverse" begin
    n = 4
    _A = tril(rand(n, n))
    for i in 1:n
        _A[i, i] = 1.0
    end
    b = rand(n)

    function f_ult(b)
        prob = LinearProblem(UnitLowerTriangular(_A), copy(b))
        sol = solve(prob, LUFactorization())
        return sum(sol.u)
    end

    db_en = zero(b)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), Const(f_ult), Active,
        Duplicated(copy(b), db_en)
    )
    @test all(isfinite, db_en)
    @test !iszero(db_en)
end

@testset "Diagonal reverse" begin
    n = 4
    d = rand(n) .+ 1.0  # avoid near-zero diagonal
    b = rand(n)

    function f_diag(b)
        prob = LinearProblem(Diagonal(d), copy(b))
        sol = solve(prob, LUFactorization())
        return sum(sol.u)
    end

    db_en = zero(b)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), Const(f_diag), Active,
        Duplicated(copy(b), db_en)
    )
    @test all(isfinite, db_en)
    @test !iszero(db_en)
end

@testset "Bidiagonal reverse" begin
    n = 4
    dv = rand(n) .+ 1.0
    ev = rand(n - 1) .* 0.1
    b = rand(n)

    function f_bidiag(b)
        prob = LinearProblem(Bidiagonal(dv, ev, :U), copy(b))
        sol = solve(prob, LUFactorization())
        return sum(sol.u)
    end

    db_en = zero(b)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), Const(f_bidiag), Active,
        Duplicated(copy(b), db_en)
    )
    @test all(isfinite, db_en)
    @test !iszero(db_en)
end

@testset "Tridiagonal reverse" begin
    n = 4
    dl = rand(n - 1) .* 0.1
    d = rand(n) .+ 2.0
    du = rand(n - 1) .* 0.1
    b = rand(n)

    function f_tridiag(b)
        prob = LinearProblem(Tridiagonal(dl, d, du), copy(b))
        sol = solve(prob, LUFactorization())
        return sum(sol.u)
    end

    db_en = zero(b)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), Const(f_tridiag), Active,
        Duplicated(copy(b), db_en)
    )
    @test all(isfinite, db_en)
    @test !iszero(db_en)
end

@testset "SymTridiagonal reverse" begin
    n = 4
    dv = rand(n) .+ 2.0
    ev = rand(n - 1) .* 0.1
    b = rand(n)

    function f_symtridiag(b)
        prob = LinearProblem(SymTridiagonal(dv, ev), copy(b))
        sol = solve(prob, LUFactorization())
        return sum(sol.u)
    end

    db_en = zero(b)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), Const(f_symtridiag), Active,
        Duplicated(copy(b), db_en)
    )
    @test all(isfinite, db_en)
    @test !iszero(db_en)
end

@testset "Cache mutation between solves rewinds in reverse (#380)" begin
    # The `solve!` rule keeps the live cache rather than a defensive `deepcopy`, so the
    # `setproperty!` rules have to restore what each assignment overwrote. Replacing `A`
    # is the case that matters: it invalidates the factorization that the next `solve!`
    # builds over, so the earlier solve's reverse needs the factorization it ran against.
    n = 12

    single(A, b) = sum(abs2, solve!(init(LinearProblem(A, b), LUFactorization())).u)

    function new_b(A, b)
        cache = init(LinearProblem(A, b), LUFactorization())
        s = sum(abs2, solve!(cache).u)
        cache.b = 2 .* b
        return s + sum(abs2, solve!(cache).u)
    end

    function new_A(A, b)
        cache = init(LinearProblem(A, b), LUFactorization())
        s = sum(abs2, solve!(cache).u)
        cache.A = 2 .* A
        return s + sum(abs2, solve!(cache).u)
    end

    function both(A, b)
        cache = init(LinearProblem(A, b), LUFactorization())
        s = sum(abs2, solve!(cache).u)
        cache.b = 2 .* b
        s += sum(abs2, solve!(cache).u)
        cache.A = 3 .* A
        return s + sum(abs2, solve!(cache).u)
    end

    for f in (single, new_b, new_A, both)
        A = rand(n, n) + n * I
        b = rand(n)
        dA = zeros(n, n)
        db = zeros(n)
        Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse), f,
            Duplicated(copy(A), dA), Duplicated(copy(b), db)
        )
        @test dA ≈ ForwardDiff.gradient(X -> f(X, b), copy(A)) rtol = 1.0e-8
        @test db ≈ ForwardDiff.gradient(y -> f(A, y), copy(b)) rtol = 1.0e-8
    end
end

# A `LinearProblem` holds `A` and `b` in one struct, so building one from an active `A`
# and a constant `b` used to make Enzyme store constant memory into a differentiable
# object and demand runtime activity. The rule on the constructor gives it a zero for the
# constant field instead. See SciML/LinearSolve.jl#766.
@testset "mixed activity differentiates under plain Reverse (#766)" begin
    n = 8
    A0 = rand(n, n) + n * I
    b0 = rand(n)
    f(A, b) = sum(solve(LinearProblem(A, b), LUFactorization()).u)

    # d/dA sum(A \ b) = -(A' \ 1) * (A \ b)',  d/db sum(A \ b) = A' \ 1
    grad_A = -(A0' \ ones(n)) * (A0 \ b0)'
    grad_b = A0' \ ones(n)

    dA = zeros(n, n)
    bconst = copy(b0)
    Enzyme.autodiff(
        Enzyme.Reverse, f, Active, Duplicated(copy(A0), dA), Const(bconst)
    )
    @test dA ≈ grad_A rtol = 1.0e-8
    # The constant must come back untouched: its shadow is a throwaway zero, not itself.
    @test bconst == b0

    db = zeros(n)
    Enzyme.autodiff(
        Enzyme.Reverse, f, Active, Const(copy(A0)), Duplicated(copy(b0), db)
    )
    @test db ≈ grad_b rtol = 1.0e-8

    # Both active is the case that already worked, and has to keep working.
    dA2 = zeros(n, n)
    db2 = zeros(n)
    Enzyme.autodiff(
        Enzyme.Reverse, f, Active,
        Duplicated(copy(A0), dA2), Duplicated(copy(b0), db2)
    )
    @test dA2 ≈ grad_A rtol = 1.0e-8
    @test db2 ≈ grad_b rtol = 1.0e-8
end

@testset "the returned solution is the differentiable one (#766)" begin
    function via_sol(lambda)
        A = zeros(100, 100)
        b = ones(100)
        for i in 1:size(A, 1)
            A[i, i] += lambda
        end
        return sum(solve!(init(LinearProblem(A, b), KrylovJL_CG())).u)
    end

    function via_cache(lambda)
        A = zeros(100, 100)
        b = ones(100)
        for i in 1:size(A, 1)
            A[i, i] += lambda
        end
        cache = init(LinearProblem(A, b), KrylovJL_CG())
        solve!(cache)
        return sum(cache.u)
    end

    # sum(x) where (lambda * I) x = 1 is 100 / lambda, so the derivative is -100 / lambda^2.
    @test Enzyme.gradient(Enzyme.Reverse, via_sol, 0.3)[1] ≈ -100 / 0.3^2 rtol = 1.0e-6
    @test_throws ErrorException Enzyme.gradient(Enzyme.Reverse, via_cache, 0.3)
end

@testset "Enzyme reverse through the default solve for structured A (#1550)" begin
    default_loss(A, b) = sum(abs2, solve(LinearProblem(A, b)).u)
    bk_loss(A, b) = sum(abs2, solve(LinearProblem(A, b), BunchKaufmanFactorization()).u)
    cache_loss(cache) = sum(abs2, solve!(cache).u)

    A0 = [4 0.1 0.2; 0.3 5 0.4; 0.5 0.6 6]
    A1 = [0.5 1.0 0.3; 0.2 -0.7 0.9; 0.8 0.4 0.6]
    b0 = [1.0, 2.0, 3.0]
    b1 = [2.0, -1.0, 1.0]

    # Each case pairs a wrapper with the map from the dense gradient `G` to the gradient
    # of the wrapper's free parent entries.
    free_symmetric(G, part) = part(G + transpose(G)) - Diagonal(diag(G))
    cases = (
        (A -> Symmetric(A, :U), G -> free_symmetric(G, triu)),
        (A -> Symmetric(A, :L), G -> free_symmetric(G, tril)),
        (UpperTriangular, triu),
        (LowerTriangular, tril),
        (UnitUpperTriangular, G -> triu(G, 1)),
        (UnitLowerTriangular, G -> tril(G, -1)),
        (Diagonal, diag),
    )
    free_entries(dA::Diagonal) = dA.diag
    free_entries(dA) = parent(dA)

    @testset "$T $(nameof(typeof(wrapper(A0))))" for T in (Float64, ComplexF64),
            (wrapper, free_gradient) in cases

        M = T <: Complex ? complex.(A0, A1) : copy(A0)
        b = T <: Complex ? complex.(b0, b1) : copy(b0)
        x = Matrix(wrapper(M)) \ b
        λ = Matrix(wrapper(M))' \ 2x
        G = -λ * x'
        symmetric = wrapper(M) isa Symmetric

        for alg in (symmetric ? (nothing, BunchKaufmanFactorization()) : (nothing,))
            cache = init(LinearProblem(wrapper(copy(M)), copy(b)), alg)
            dcache = deepcopy(cache)
            foreach(x -> fill!(x, 0), (free_entries(dcache.A), dcache.b, dcache.u))
            Enzyme.autodiff(Reverse, cache_loss, Active, Duplicated(cache, dcache))
            @test dcache.b ≈ λ
            @test free_entries(dcache.A) ≈ free_gradient(G)
        end

        # On Julia 1.10 the default `init` of a complex problem infers a `Union`, which
        # Enzyme cannot compile, for a plain `Matrix` too.
        (VERSION >= v"1.11" || T <: Real) || continue
        for loss in (symmetric ? (default_loss, bk_loss) : (default_loss,))
            A = wrapper(copy(M))
            dA = Enzyme.make_zero(A)
            db = zero(b)
            Enzyme.autodiff(Reverse, loss, Active, Duplicated(A, dA), Duplicated(copy(b), db))
            @test db ≈ λ
            @test free_entries(dA) ≈ free_gradient(G)
        end
    end
end

@testset "shadow accumulation skips unstored entries (#1488)" begin
    ext = Base.get_extension(LinearSolve, :LinearSolveEnzymeExt)
    full = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0]
    cases = (
        (A -> Symmetric(A, :U), triu(full)),
        (A -> Symmetric(A, :L), tril(full)),
        (UpperTriangular, triu(full)),
        (LowerTriangular, tril(full)),
        (UnitUpperTriangular, triu(full, 1)),
        (UnitLowerTriangular, tril(full, -1)),
    )
    for (wrapper, stored) in cases
        src = wrapper(ifelse.(iszero.(stored), NaN, full))
        dst = wrapper(zeros(3, 3))
        ext._safe_add!(dst, src)
        @test parent(dst) == stored
    end
end

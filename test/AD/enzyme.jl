using Enzyme, ForwardDiff
using LinearSolve, LinearAlgebra, Test
using FiniteDiff, RecursiveFactorization
using SparseArrays, StableRNGs

@testset "One-shot default solve reverse gradients" begin
    A = [3.0 1.0; 2.0 4.0]
    b = [1.0, 2.0]
    x = A \ b
    z = A' \ ones(length(b))
    automatic_loss(A, b) = sum(solve(LinearProblem(A, b)).u)
    function explicit_default_loss(A, b)
        alg = LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization)
        return sum(solve(LinearProblem(A, b), alg).u)
    end

    for loss in (automatic_loss, explicit_default_loss)
        dA = zeros(size(A))
        db = zeros(size(b))
        Enzyme.autodiff(Reverse, loss, Duplicated(copy(A), dA), Duplicated(copy(b), db))
        @test dA ≈ -z * x'
        @test db ≈ z
    end
end

n = 4
A = rand(n, n);
dA = zeros(n, n);
b1 = rand(n);
db1 = zeros(n);

function f(A, b1; alg = LUFactorization())
    prob = LinearProblem(A, b1)

    sol1 = solve(prob, alg)

    s1 = sol1.u
    return norm(s1)
end

f(A, b1) # Uses BLAS

Enzyme.autodiff(Reverse, f, Duplicated(copy(A), dA), Duplicated(copy(b1), db1))

dA2 = ForwardDiff.gradient(x -> f(x, eltype(x).(b1)), copy(A))
db12 = ForwardDiff.gradient(x -> f(eltype(x).(A), x), copy(b1))

@test dA ≈ dA2
@test db1 ≈ db12

@testset "OpenBLAS solve! reverse rule" begin
    A = [3.0 1.0; 1.0 2.0]
    b = [1.0, 2.0]
    dA = zeros(size(A))
    db = zeros(size(b))

    function openblas_solve!(A, b)
        cache = init(LinearProblem(A, b), OpenBLASLUFactorization())
        return sum(solve!(cache).u)
    end

    Enzyme.autodiff(
        Reverse, openblas_solve!, Duplicated(copy(A), dA), Duplicated(copy(b), db)
    )
    expected_dA = FiniteDiff.finite_difference_gradient(
        A -> openblas_solve!(A, b), A
    )
    expected_db = FiniteDiff.finite_difference_gradient(
        b -> openblas_solve!(A, b), b
    )

    @test dA ≈ expected_dA
    @test db ≈ expected_db
end

A = rand(n, n);
dA = zeros(n, n);
b1 = rand(n);
db1 = zeros(n);

_ff = (
    x,
    y,
) -> f(
    x,
    y;
    alg = LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization)
)
_ff(copy(A), copy(b1))

Enzyme.autodiff(
    Reverse,
    (
        x,
        y,
    ) -> f(
        x,
        y;
        alg = LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization)
    ),
    Duplicated(copy(A), dA),
    Duplicated(copy(b1), db1)
)

dA2 = ForwardDiff.gradient(x -> f(x, eltype(x).(b1)), copy(A))
db12 = ForwardDiff.gradient(x -> f(eltype(x).(A), x), copy(b1))

@test dA ≈ dA2
@test db1 ≈ db12

A = rand(n, n);
dA = zeros(n, n);
dA2 = zeros(n, n);
b1 = rand(n);
db1 = zeros(n);
db12 = zeros(n);

# Batch test
n = 4
A = rand(n, n);
dA = zeros(n, n);
dA2 = zeros(n, n);
b1 = rand(n);
db1 = zeros(n);
db12 = zeros(n);

function f(A, b1; alg = LUFactorization())
    prob = LinearProblem(A, b1)
    sol1 = solve(prob, alg)
    s1 = sol1.u
    return norm(s1)
end

function fbatch(y, A, b1; alg = LUFactorization())
    prob = LinearProblem(A, b1)
    sol1 = solve(prob, alg)
    s1 = sol1.u
    y[1] = norm(s1)
    return nothing
end

y = [0.0]
dy1 = [1.0]
dy2 = [1.0]
Enzyme.autodiff(
    Reverse, fbatch, Duplicated(y, dy1), Duplicated(copy(A), dA), Duplicated(copy(b1), db1)
)

@test y[1] ≈ f(copy(A), b1)
dA_2 = ForwardDiff.gradient(x -> f(x, eltype(x).(b1)), copy(A))
db1_2 = ForwardDiff.gradient(x -> f(eltype(x).(A), x), copy(b1))

@test dA ≈ dA_2
@test db1 ≈ db1_2

y .= 0
dy1 .= 1
dy2 .= 1
dA .= 0
dA2 .= 0
db1 .= 0
db12 .= 0
Enzyme.autodiff(
    Reverse, fbatch, BatchDuplicated(y, (dy1, dy2)),
    BatchDuplicated(copy(A), (dA, dA2)), BatchDuplicated(copy(b1), (db1, db12))
)

@test dA ≈ dA_2
@test db1 ≈ db1_2
@test dA2 ≈ dA_2
@test db12 ≈ db1_2

function f(A, b1, b2; alg = LUFactorization())
    prob = LinearProblem(A, b1)
    cache = init(prob, alg)
    s1 = copy(solve!(cache).u)
    cache.b = b2
    s2 = solve!(cache).u
    return norm(s1 + s2)
end

A = rand(n, n);
dA = zeros(n, n);
b1 = rand(n);
db1 = zeros(n);
b2 = rand(n);
db2 = zeros(n);

f(A, b1, b2)
Enzyme.autodiff(
    Reverse, f, Duplicated(copy(A), dA),
    Duplicated(copy(b1), db1), Duplicated(copy(b2), db2)
)

dA2 = ForwardDiff.gradient(x -> f(x, eltype(x).(b1), eltype(x).(b2)), copy(A))
db12 = ForwardDiff.gradient(x -> f(eltype(x).(A), x, eltype(x).(b2)), copy(b1))
db22 = ForwardDiff.gradient(x -> f(eltype(x).(A), eltype(x).(b1), x), copy(b2))

@test dA ≈ dA2
@test db1 ≈ db12
@test db2 ≈ db22

function f2(A, b1, b2; alg = RFLUFactorization())
    prob = LinearProblem(A, b1)
    cache = init(prob, alg)
    s1 = copy(solve!(cache).u)
    cache.b = b2
    s2 = solve!(cache).u
    return norm(s1 + s2)
end

f2(A, b1, b2)
dA = zeros(n, n);
db1 = zeros(n);
db2 = zeros(n);
Enzyme.autodiff(
    Reverse, f2, Duplicated(copy(A), dA),
    Duplicated(copy(b1), db1), Duplicated(copy(b2), db2)
)

@test dA ≈ dA2
@test db1 ≈ db12
@test db2 ≈ db22

function f3(A, b1, b2; alg = KrylovJL_GMRES())
    prob = LinearProblem(A, b1)
    cache = init(prob, alg)
    s1 = copy(solve!(cache).u)
    cache.b = b2
    s2 = solve!(cache).u
    return norm(s1 + s2)
end

dA = zeros(n, n);
db1 = zeros(n);
db2 = zeros(n);
Enzyme.autodiff(
    set_runtime_activity(Reverse), f3, Duplicated(copy(A), dA),
    Duplicated(copy(b1), db1), Duplicated(copy(b2), db2)
)

@test dA ≈ dA2 atol = 5.0e-5
@test db1 ≈ db12
@test db2 ≈ db22

function f4(A, b1, b2; alg = LUFactorization())
    prob = LinearProblem(A, b1)
    cache = init(prob, alg)
    solve!(cache)
    s1 = copy(cache.u)
    cache.b = b2
    solve!(cache)
    s2 = copy(cache.u)
    return norm(s1 + s2)
end

A = rand(n, n);
dA = zeros(n, n);
b1 = rand(n);
db1 = zeros(n);
b2 = rand(n);
db2 = zeros(n);

f4(A, b1, b2)
@test_throws "Adjoint case currently not handled" Enzyme.autodiff(
    Reverse, f4, Duplicated(copy(A), dA),
    Duplicated(copy(b1), db1), Duplicated(copy(b2), db2)
)

#=
dA2 = ForwardDiff.gradient(x -> f4(x, eltype(x).(b1), eltype(x).(b2)), copy(A))
db12 = ForwardDiff.gradient(x -> f4(eltype(x).(A), x, eltype(x).(b2)), copy(b1))
db22 = ForwardDiff.gradient(x -> f4(eltype(x).(A), eltype(x).(b1), x), copy(b2))

@test dA ≈ dA2
@test db1 ≈ db12
@test db2 ≈ db22
=#

A = rand(n, n);
dA = zeros(n, n);
b1 = rand(n);

function fnice(A, b, alg)
    prob = LinearProblem(A, b)
    sol1 = solve(prob, alg)
    return sum(sol1.u)
end

@testset for alg in (
        LUFactorization(),
        RFLUFactorization(),    # KrylovJL_GMRES(), fails
    )
    fb_closure = b -> fnice(A, b, alg)

    fd_jac = FiniteDiff.finite_difference_jacobian(fb_closure, b1) |> vec
    @show fd_jac

    en_jac = map(onehot(b1)) do db1
        return only(
            Enzyme.autodiff(
                set_runtime_activity(Forward), fnice,
                Const(A), Duplicated(b1, db1), Const(alg)
            )
        )
    end |> collect
    @show en_jac

    @test en_jac ≈ fd_jac rtol = 1.0e-4

    fA_closure = A -> fnice(A, b1, alg)

    fd_jac = FiniteDiff.finite_difference_jacobian(fA_closure, A) |> vec
    @show fd_jac

    en_jac = map(onehot(A)) do dA
        return only(
            Enzyme.autodiff(
                set_runtime_activity(Forward), fnice,
                Duplicated(A, dA), Const(b1), Const(alg)
            )
        )
    end |> collect
    @show en_jac

    @test en_jac ≈ fd_jac rtol = 1.0e-4
end

# https://github.com/SciML/LinearSolve.jl/issues/479
function testls(A, b, u)
    oa = OperatorAssumptions(
        true, condition = LinearSolve.OperatorCondition.WellConditioned
    )
    prob = LinearProblem(A, b)
    linsolve = init(prob, LUFactorization(), assumptions = oa)
    cache = solve!(linsolve)
    return sum(cache.u)
end

A = [1.0 2.0; 3.0 4.0]
b = [1.0, 2.0]
u = zero(b)
dA = copy(A)
db = copy(b)
du = copy(u)
Enzyme.autodiff(Reverse, testls, Duplicated(A, dA), Duplicated(b, db), Duplicated(u, du))

function testls(A, b, u)
    oa = OperatorAssumptions(
        true, condition = LinearSolve.OperatorCondition.WellConditioned
    )
    prob = LinearProblem(A, b)
    linsolve = init(prob, LUFactorization(), assumptions = oa)
    solve!(linsolve)
    return sum(linsolve.u)
end
A = [1.0 2.0; 3.0 4.0]
b = [1.0, 2.0]
u = zero(b)
dA2 = copy(A)
db2 = copy(b)
du2 = copy(u)
Enzyme.autodiff(Reverse, testls, Duplicated(A, dA2), Duplicated(b, db2), Duplicated(u, du2))

@test dA == dA2
@test db == db2
@test du == du2

# https://github.com/SciML/LinearSolve.jl/issues/1533
function matrix_rhs_solve(A, B, W, alg)
    return real(sum(conj.(W) .* solve(LinearProblem(A, B), alg).u))
end
function matrix_rhs_solve!(A, B, W, alg)
    cache = init(LinearProblem(A, B), alg)
    return real(sum(conj.(W) .* solve!(cache).u))
end

@testset "matrix right-hand side gradients, $T with $k columns" for T in (
            Float64, ComplexF64,
        ), k in (1, 2, 4)
    rng = StableRNG(1533)
    M = rand(rng, T, 4, 4) + 4I
    B = rand(rng, T, 4, k)
    W = rand(rng, T, 4, k)
    @testset "$(nameof(typeof(alg)))" for (alg, A) in (
            (LUFactorization(), M), (QRFactorization(), M),
            (CholeskyFactorization(), Matrix(Hermitian(M' * M))), (nothing, M),
            (KLUFactorization(), sparse(Tridiagonal(M))),
        )
        dB = Matrix(A)' \ W
        dA = -dB * (Matrix(A) \ B)'
        # With Julia 1.10, Enzyme cannot compile the default solver for a complex system
        # (`IllegalTypeAnalysisException`), for a vector right-hand side too.
        alg === nothing && T <: Complex && VERSION < v"1.11" && continue
        # A sparse shadow holds the gradient on the sparsity pattern only.
        A isa SparseMatrixCSC && (dA = dA .* (Matrix(A) .!= 0))
        @testset "$f" for f in (matrix_rhs_solve, matrix_rhs_solve!)
            gA = Enzyme.make_zero(A)
            gB = zero(B)
            Enzyme.autodiff(
                set_runtime_activity(Reverse), f, Active, Duplicated(copy(A), gA),
                Duplicated(copy(B), gB), Const(W), Const(alg)
            )
            @test gA ≈ dA
            @test gB ≈ dB
        end
    end
end

@testset "matrix right-hand side gradients, real A and complex B" begin
    rng = StableRNG(1533)
    M = rand(rng, 4, 4) + 4I
    B = rand(rng, ComplexF64, 4, 2)
    W = rand(rng, ComplexF64, 4, 2)
    @testset "$(nameof(typeof(alg))), $f" for alg in (LUFactorization(), nothing),
            f in (matrix_rhs_solve, matrix_rhs_solve!)
        dB = M' \ W
        gA = zero(M)
        gB = zero(B)
        Enzyme.autodiff(
            set_runtime_activity(Reverse), f, Active, Duplicated(copy(M), gA),
            Duplicated(copy(B), gB), Const(W), Const(alg)
        )
        @test gA ≈ real(-dB * (M \ B)')
        @test gB ≈ dB
    end
end

@testset "matrix right-hand side cotangent of a structured matrix, $T A and $S B" for (T, S) in (
        (Float64, Float64), (Float64, ComplexF64), (ComplexF64, ComplexF64),
    )
    outer_sub! = Base.get_extension(LinearSolve, :LinearSolveEnzymeExt)._outer_sub!
    rng = StableRNG(1533)
    Z = rand(rng, S, 4, 3)
    Y = rand(rng, S, 4, 3)
    # The cotangent of a real `A` is the real part.
    G = T <: Real ? real(-Z * Y') : -Z * Y'
    cotangent(dA) = outer_sub!(dA, Z, Y)
    O = zeros(T, 4, 4)
    d, dl, du = zeros(T, 4), zeros(T, 3), zeros(T, 3)

    @test cotangent(copy(O)) ≈ G
    @test cotangent(view(copy(O), :, :)) ≈ G
    @test cotangent(Diagonal(copy(d))) ≈ Diagonal(diag(G))
    @test cotangent(UpperTriangular(copy(O))) ≈ UpperTriangular(G)
    @test cotangent(LowerTriangular(copy(O))) ≈ LowerTriangular(G)
    @test cotangent(UnitUpperTriangular(copy(O))) - I ≈ triu(G, 1)
    @test cotangent(UnitLowerTriangular(copy(O))) - I ≈ tril(G, -1)
    @test cotangent(Tridiagonal(copy(dl), copy(d), copy(du))) ≈
        Tridiagonal(diag(G, -1), diag(G), diag(G, 1))
    @test cotangent(SymTridiagonal(copy(d), copy(dl))) ≈
        SymTridiagonal(diag(G), diag(G, 1) + diag(G, -1))
    @test cotangent(Bidiagonal(copy(d), copy(dl), :L)) ≈
        Bidiagonal(diag(G), diag(G, -1), :L)
    @test parent(cotangent(Symmetric(copy(O), :L))) ≈
        tril(G + transpose(G)) - Diagonal(G)
    @test parent(cotangent(Hermitian(copy(O), :L))) ≈
        tril(G + G', -1) + Diagonal(real(diag(G)))
    pattern = sparse(Tridiagonal(ones(3), ones(4), ones(3)))
    S = SparseMatrixCSC(4, 4, pattern.colptr, pattern.rowval, zeros(T, nnz(pattern)))
    @test cotangent(S) ≈ G .* (pattern .!= 0)

    @test cotangent(Bidiagonal(copy(d), copy(du), :U)) ≈
        Bidiagonal(diag(G), diag(G, 1), :U)
    @test parent(cotangent(Symmetric(copy(O), :U))) ≈
        triu(G + transpose(G)) - Diagonal(G)
    @test parent(cotangent(Hermitian(copy(O), :U))) ≈
        triu(G + G', 1) + Diagonal(real(diag(G)))
end

# Through the reverse rule, so that the matrix method and the vector methods it calls
# conjugate the solution exactly once between them.
# `stored` picks the entries the shadow of `p` holds a gradient in; the rest of it can hold
# uninitialized values. The wrappers are closures for the reason given in the #1535 test.
@testset "complex matrix right-hand side gradient, $name A" for (name, wrap, alg, stored, project) in (
        ("dense", identity, LUFactorization(), identity, identity),
        (
            "sparse CSC", identity, KLUFactorization(), identity,
            G -> G .* .!iszero.(Tridiagonal(G)),
        ),
        (
            "lower Symmetric", p -> Symmetric(p, :L), LUFactorization(), tril,
            G -> tril(G + transpose(G)) - Diagonal(G),
        ),
        (
            "upper Symmetric", p -> Symmetric(p, :U), LUFactorization(), triu,
            G -> triu(G + transpose(G)) - Diagonal(G),
        ),
        (
            "lower Hermitian", p -> Hermitian(p, :L), LUFactorization(), tril,
            G -> tril(G + G', -1) + Diagonal(real(diag(G))),
        ),
        (
            "upper Hermitian", p -> Hermitian(p, :U), LUFactorization(), triu,
            G -> triu(G + G', 1) + Diagonal(real(diag(G))),
        ),
        ("LowerTriangular", p -> LowerTriangular(p), LUFactorization(), tril, tril),
        (
            "upper Bidiagonal", p -> Bidiagonal(p, :U), LUFactorization(), identity,
            G -> Matrix(Bidiagonal(G, :U)),
        ),
    )
    rng = StableRNG(1535)
    M = rand(rng, ComplexF64, 4, 4) + 4I
    name == "sparse CSC" && (M = sparse(Tridiagonal(M)))
    B = rand(rng, ComplexF64, 4, 2)
    W = rand(rng, ComplexF64, 4, 2)
    loss(p, B) = matrix_rhs_solve(wrap(p), B, W, alg)
    gA = Enzyme.make_zero(M)
    gB = zero(B)
    Enzyme.autodiff(
        set_runtime_activity(Reverse), Const(loss), Active, Duplicated(copy(M), gA),
        Duplicated(copy(B), gB)
    )
    A = Matrix(wrap(M))
    λ = A' \ W
    @test stored(gA) ≈ project(-λ * (A \ B)')
    @test gB ≈ λ
end

# The shadow of a sparse `B` shares its structure with `B`, so it can only be updated at the
# stored entries.
@testset "matrix right-hand side that is sparse" begin
    A = [2.0 0.0; 0.0 2.0]
    B = sparse([1.0 0.0; 0.0 1.0])
    dB = Enzyme.make_zero(B)
    structure = (copy(B.colptr), copy(B.rowval), copy(B.nzval))
    loss(A, B) = sum(solve(LinearProblem(A, B), LUFactorization()).u)
    Enzyme.autodiff(
        set_runtime_activity(Reverse), loss, Active, Duplicated(copy(A), zero(A)),
        Duplicated(B, dB)
    )
    @test (B.colptr, B.rowval, B.nzval) == structure
    @test (dB.colptr, dB.rowval) == (B.colptr, B.rowval)
    @test dB.nzval ≈ [0.5, 0.5]
end

# `SVDFactorization` and a pivoted `QRFactorization` solve a singular system with a
# pseudoinverse, whose derivative has more terms than the rule has.
@testset "matrix right-hand side with a rank-deficient A, $(nameof(typeof(alg)))" for alg in (
        SVDFactorization(), QRFactorization(ColumnNorm()),
    )
    A = [1.0 0.0; 0.0 0.0]
    B = [0.0 0.0 0.0; 1.0 0.0 0.0]
    W = [1.0 0.0 0.0; 0.0 0.0 0.0]
    @test_throws ArgumentError Enzyme.autodiff(
        set_runtime_activity(Reverse), matrix_rhs_solve, Active,
        Duplicated(copy(A), zero(A)), Duplicated(copy(B), zero(B)), Const(W), Const(alg)
    )
end

@testset "matrix right-hand side with a non-square A $(size_A), $k columns" for size_A in (
            (5, 3), (3, 5),
        ), k in (1, 2)
    rng = StableRNG(1533)
    A = rand(rng, size_A...)
    B = rand(rng, size_A[1], k)
    W = rand(rng, size_A[2], k)
    # Explicit QR does not solve a wide system.
    algs = size_A[1] > size_A[2] ? (QRFactorization(), SVDFactorization()) :
        (SVDFactorization(),)
    @testset "$(nameof(typeof(alg)))" for alg in algs
        @test_throws ArgumentError Enzyme.autodiff(
            set_runtime_activity(Reverse), matrix_rhs_solve, Active,
            Duplicated(copy(A), zero(A)), Duplicated(copy(B), zero(B)), Const(W), Const(alg)
        )
    end
end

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

# https://github.com/SciML/LinearSolve.jl/issues/1535
@testset "complex gradient of A (#1535)" begin
    A = ComplexF64[4 + 1im 1 - 2im 0 + 0.5im; 2 + 0im 5 - 1im 1 + 1im; 1 - 1im 0 + 2im 6 + 2im]
    b = ComplexF64[1 + 2im, 3 - 1im, -2 + 1im]
    w = ComplexF64[1 - 1im, 2 + 1im, 1 + 3im]
    d, dl, du = diag(A), diag(A, -1), diag(A, 1)

    # Central differences, as ∂L/∂Re(p[I]) + im * ∂L/∂Im(p[I])
    function central_gradient(f, p; h = 1.0e-6)
        return map(CartesianIndices(p)) do I
            E = zero(p)
            E[I] = 1
            dre = (f(p + h * E) - f(p - h * E)) / 2h
            eltype(p) <: Real && return dre
            dre + im * (f(p + im * h * E) - f(p - im * h * E)) / 2h
        end
    end

    # The wrappers are closures: a bare `Diagonal` makes `loss` type unstable, and Enzyme then
    # fails on `sol.u` with Julia 1.10 (#1573). `stored` picks the entries a matrix parameter
    # holds a gradient in; the rest of its shadow can hold uninitialized values.
    @testset "$name, $T A and $S b" for (T, S) in (
                (Float64, Float64), (ComplexF64, ComplexF64), (Float64, ComplexF64),
            ),
            (name, wrap, stored, fullparams) in (
                ("Matrix", identity, identity, (A,)),
                ("Symmetric U", p -> Symmetric(p, :U), triu, (A,)),
                ("Symmetric L", p -> Symmetric(p, :L), tril, (A,)),
                ("Hermitian U", p -> Hermitian(p, :U), triu, (A,)),
                ("Hermitian L", p -> Hermitian(p, :L), tril, (A,)),
                ("UpperTriangular", p -> UpperTriangular(p), triu, (A,)),
                ("LowerTriangular", p -> LowerTriangular(p), tril, (A,)),
                ("UnitUpperTriangular", p -> UnitUpperTriangular(p), p -> triu(p, 1), (A,)),
                ("UnitLowerTriangular", p -> UnitLowerTriangular(p), p -> tril(p, -1), (A,)),
                ("Diagonal", p -> Diagonal(p), identity, (d,)),
                ("Bidiagonal U", (d, e) -> Bidiagonal(d, e, :U), identity, (d, du)),
                ("Bidiagonal L", (d, e) -> Bidiagonal(d, e, :L), identity, (d, dl)),
                ("Tridiagonal", (l, d, u) -> Tridiagonal(l, d, u), identity, (dl, d, du)),
                ("SymTridiagonal", (d, e) -> SymTridiagonal(d, e), identity, (d, dl)),
            )

        totype(::Type{R}, v) where {R} = R <: Real ? real(v) : v
        params = map(v -> totype(T, v), fullparams)
        rhs, weights = totype(S, b), totype(S, w)
        loss(b, ps...) = real(dot(weights, solve(LinearProblem(wrap(ps...), b), LUFactorization()).u))
        grads = map(zero, params)
        grad_rhs = zero(rhs)
        Enzyme.autodiff(
            set_runtime_activity(Reverse), Const(loss), Active, Duplicated(copy(rhs), grad_rhs),
            map((p, g) -> Duplicated(copy(p), g), params, grads)...
        )
        @test grad_rhs ≈ central_gradient(b -> loss(b, params...), rhs) rtol = 1.0e-7
        for k in eachindex(params)
            expected = central_gradient(params[k]) do p
                loss(rhs, Base.setindex(params, p, k)...)
            end
            @test stored(grads[k]) ≈ expected rtol = 1.0e-7
        end
    end

    # A constant real `A` still has a real shadow, which cannot hold the complex cotangent.
    @testset "constant real A and complex b" begin
        A_const = [2.0;;]
        b_const, w_const = ComplexF64[2 + 2im], ComplexF64[2 - 2im]
        loss(b) = real(dot(w_const, solve(LinearProblem(A_const, b), LUFactorization()).u))
        grad_b = zero(b_const)
        Enzyme.autodiff(
            set_runtime_activity(Reverse), Const(loss), Active, Duplicated(copy(b_const), grad_b)
        )
        @test grad_b ≈ central_gradient(loss, b_const) rtol = 1.0e-7
        @test grad_b ≈ w_const ./ 2
    end

    pattern = sparse(Tridiagonal(A))
    x = Matrix(pattern) \ b
    λ = Matrix(pattern)' \ w
    expected = -λ * x' .* (Matrix(pattern) .!= 0)

    @testset "sparse" begin
        loss(A, b) = real(dot(w, solve(LinearProblem(A, b), KLUFactorization()).u))
        dA = Enzyme.make_zero(pattern)
        Enzyme.autodiff(
            set_runtime_activity(Reverse), Const(loss), Active,
            Duplicated(copy(pattern), dA), Duplicated(copy(b), zero(b))
        )
        @test dA ≈ expected
    end

    # The method for non-CPU sparse matrices, which a `SparseMatrixCSC` does not reach.
    @testset "generic sparse CSC" begin
        outer_sub! = Base.get_extension(LinearSolve, :LinearSolveEnzymeExt)._sparse_outer_sub!
        dA = copy(pattern)
        fill!(SparseArrays.nonzeros(dA), 0)
        invoke(
            outer_sub!,
            Tuple{SparseArrays.AbstractSparseMatrixCSC, AbstractVector, AbstractVector},
            dA, λ, x
        )
        @test dA ≈ expected
    end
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

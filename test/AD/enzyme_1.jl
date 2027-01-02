using Enzyme, ForwardDiff
using LinearSolve, LinearAlgebra, Test
using FiniteDiff, RecursiveFactorization, SparseArrays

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

function fresolve(A, b, b2, alg)
    cache = init(LinearProblem(A, b), alg)
    s = sum(solve!(cache).u)
    cache.b = b2
    return s + sum(solve!(cache).u)
end

# https://github.com/SciML/LinearSolve.jl/issues/1309
@testset "non-square reverse" begin
    for (rows, cols) in ((9, 4), (4, 9))
        A = randn(rows, cols)
        b = randn(rows)
        grad_A = ForwardDiff.gradient(X -> sum(X \ b), A)
        algs = rows > cols ?
            (
                SVDFactorization(), QRFactorization(), NormalCholeskyFactorization(),
                KrylovJL_LSMR(), nothing,
            ) :
            (SVDFactorization(), QRFactorization(ColumnNorm()), KrylovJL_LSMR(), nothing)
        for alg in algs
            dA = zeros(rows, cols)
            Enzyme.autodiff(
                set_runtime_activity(Reverse), fnice, Active,
                Duplicated(copy(A), dA), Const(b), Const(alg)
            )
            @test dA ≈ grad_A rtol = 1.0e-8
        end
    end

    # a reused cache rebuilds `A` from the factorization that overwrote it
    for (rows, cols) in ((9, 4), (4, 9))
        A, b, b2 = randn(rows, cols), randn(rows), randn(rows)
        grad_A = ForwardDiff.gradient(X -> sum(X \ b) + sum(X \ b2), A)
        svd_algs = (SVDFactorization(), SVDFactorization(true, nothing))
        algs = rows > cols ?
            (QRFactorization(), svd_algs..., nothing) :
            (QRFactorization(ColumnNorm()), svd_algs..., nothing)
        for alg in algs
            dA = zeros(rows, cols)
            Enzyme.autodiff(
                set_runtime_activity(Reverse), fresolve, Active, Duplicated(copy(A), dA),
                Duplicated(copy(b), zero(b)), Duplicated(copy(b2), zero(b2)), Const(alg)
            )
            @test dA ≈ grad_A rtol = 1.0e-8
        end
    end

    # rank one along a direction that keeps it so, with derivative 1
    f_tall(A) = solve(LinearProblem(A, [1.0, 1.0, 0.0]), SVDFactorization()).u[2]
    f_wide(A) = solve(LinearProblem(A, [0.0, 1.0]), SVDFactorization()).u[1]
    for (f, A, i, j) in (
            (f_tall, [1.0 0.0; 0.0 0.0; 0.0 0.0], 1, 2),
            (f_wide, [1.0 0.0 0.0; 0.0 0.0 0.0], 2, 1),
        )
        dA = zero(A)
        Enzyme.autodiff(set_runtime_activity(Reverse), f, Active, Duplicated(copy(A), dA))
        @test dA[i, j] ≈ 1
    end

    A_sp = sparse([1.0 0.0; 0.0 1.0; 0.5 0.0; 0.0 0.5])
    b_sp = [1.0, 2.0, 3.0, 4.0]
    for alg in (KrylovJL_LSMR(), SparseColumnPivotedQRFactorization(), nothing)
        dA_sp = SparseMatrixCSC(
            A_sp.m, A_sp.n, copy(A_sp.colptr), copy(A_sp.rowval), zeros(nnz(A_sp))
        )
        Enzyme.autodiff(
            set_runtime_activity(Reverse), fnice, Active,
            Duplicated(copy(A_sp), dA_sp), Const(b_sp), Const(alg)
        )
        @test dA_sp[3, 1] ≈ 0.8
        @test dA_sp.rowval == A_sp.rowval && dA_sp.colptr == A_sp.colptr
    end

    f_cplx(X) = real(sum(solve(LinearProblem(X, ComplexF64[im, 0]), QRFactorization()).u))
    mats = Base.USE_GPL_LIBS ?
        (ones(ComplexF64, 2, 1), sparse(ones(ComplexF64, 2, 1))) :
        (ones(ComplexF64, 2, 1),)
    for A_c in mats
        dA_c = copy(A_c)
        fill!(issparse(dA_c) ? nonzeros(dA_c) : dA_c, 0)
        Enzyme.autodiff(
            set_runtime_activity(Reverse), f_cplx, Active, Duplicated(copy(A_c), dA_c)
        )
        @test dA_c ≈ ComplexF64[0.5im; 0.0im;;] rtol = 1.0e-8
    end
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

using LinearSolve, LinearAlgebra, RecursiveFactorization, SparseArrays, StaticArrays, Test

alglist = (
    LUFactorization,
    QRFactorization,
    KrylovJL_GMRES,
    GenericLUFactorization,
    RFLUFactorization,
    SVDFactorization,
    NormalCholeskyFactorization,
    KrylovJL_CRAIGMR,
    KrylovJL_LSMR,
)

@testset "Success" begin
    for alg in alglist
        A = [2.0 1.0; -1.0 1.0]
        b = [-1.0, 1.0]
        prob = LinearProblem(A, b)
        linsolve = init(prob, alg())
        sol = solve!(linsolve)
        @test SciMLBase.successful_retcode(sol.retcode)
    end
end

lualgs = (
    LUFactorization(),
    QRFactorization(),
    GenericLUFactorization(),
    LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.LUFactorization; safetyfallback = false
    ),
    RFLUFactorization(),
    NormalCholeskyFactorization(),
)
@testset "Failure" begin
    for alg in lualgs
        @show alg
        A = [1.0 1.0; 1.0 1.0]
        b = [-1.0, 1.0]
        prob = LinearProblem(A, b)
        linsolve = init(prob, alg)
        sol = solve!(linsolve)
        if alg isa NormalCholeskyFactorization
            # This is a known and documented incorrectness in NormalCholeskyFactorization
            # due to numerical instability in its method that is fundamental.
            @test SciMLBase.successful_retcode(sol.retcode)
        else
            @test !SciMLBase.successful_retcode(sol.retcode)
        end
    end
end

rankdeficientalgs = (
    QRFactorization(LinearAlgebra.ColumnNorm()),
    KrylovJL_GMRES(),
    SVDFactorization(),
    KrylovJL_CRAIGMR(),
    KrylovJL_LSMR(),
    LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization),
)

@testset "Rank Deficient Success" begin
    for alg in rankdeficientalgs
        @show alg
        A = [1.0 1.0; 1.0 1.0]
        b = [-1.0, 1.0]
        prob = LinearProblem(A, b)
        linsolve = init(prob, alg)
        sol = solve!(linsolve)
        @test SciMLBase.successful_retcode(sol.retcode)
    end
end

staticarrayalgs = (
    DirectLdiv!(),
    LUFactorization(),
    CholeskyFactorization(),
    NormalCholeskyFactorization(),
    SVDFactorization(),
)
@testset "StaticArray Success" begin
    A = Float64[1 2 3; 4 3.5 1.7; 5.2 1.8 9.7]
    A = A * A'
    b = Float64[2, 5, 8]
    prob1 = LinearProblem(SMatrix{3, 3}(A), SVector{3}(b))
    sol = solve(prob1)
    @test SciMLBase.successful_retcode(sol.retcode)

    for alg in staticarrayalgs
        sol = solve(prob1, alg)
        @test SciMLBase.successful_retcode(sol.retcode)
    end

    @test_broken sol = solve(prob1, QRFactorization()) # Needs StaticArrays `qr` fix
end

@testset "StaticArray Singular" begin
    A2 = SA[0.0 0.0; 1.0 -1.0]
    A4 = SMatrix{4, 4}(
        [
            1.0 2.0 3.0 4.0
            2.0 4.0 6.0 8.0
            0.0 1.0 0.0 1.0
            1.0 0.0 1.0 0.0
        ]
    )
    for (A, b, B) in (
            (A2, SA[1.0, 2.0], SMatrix{2, 2}(1.0I)),
            (A4, SA[1.0, 2.0, 3.0, 4.0], SMatrix{4, 4}(1.0I)),
        )
        for rhs in (b, B)
            # Default alg rescues singular LU with an SVD least-squares solve,
            # returning the finite min-norm pseudo-solution (like the dense
            # default's pivoted-QR rescue).
            sol = solve(LinearProblem(A, rhs))
            @test SciMLBase.successful_retcode(sol.retcode)
            @test all(isfinite, sol.u)
            @test sol.u isa (rhs isa SVector ? SVector : SMatrix)
            @test sol.u ≈ pinv(Matrix(A)) * (rhs isa SVector ? Vector(rhs) : Matrix(rhs))

            # Explicit LUFactorization reports Failure without throwing,
            # matching the dense LUFactorization behavior on singular input.
            sole = solve(LinearProblem(A, rhs), LUFactorization())
            @test sole.retcode == ReturnCode.Failure
            @test all(isfinite, sole.u)
        end
    end

    # Nonsingular static solves match `\` (up to FMA contraction differences
    # in StaticArrays' inlined small-size formulas, per review the check is
    # allowed to inline rather than preserving bit-identity)
    A2n = SA[2.0 1.0; 1.0 3.0]
    A4n = SMatrix{4, 4}(
        [
            4.0 1.0 0.0 2.0
            1.0 5.0 1.0 0.0
            0.0 1.0 6.0 1.0
            2.0 0.0 1.0 7.0
        ]
    )
    for (A, b, B) in (
            (A2n, SA[1.0, 2.0], SA[1.0 0.5; 2.0 1.5]),
            (
                A4n, SA[1.0, 2.0, 3.0, 4.0],
                SMatrix{4, 2}([1.0 0.5; 2.0 1.5; 3.0 2.5; 4.0 3.5]),
            ),
        )
        for rhs in (b, B)
            @test solve(LinearProblem(A, rhs)).u ≈ A \ rhs rtol = 4 * eps()
            @test solve(LinearProblem(A, rhs), LUFactorization()).u === lu(A) \ rhs
        end
    end

    # GESVFactorization on static problems: the static analog of the dense
    # gesv driver — one-shot solve, Failure through the retcode on singular,
    # no SVD rescue.
    for (A, b) in ((A2n, SA[1.0, 2.0]), (A4n, SVector{4}(1.0:4.0)))
        sol = solve(LinearProblem(A, b), GESVFactorization())
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ A \ b rtol = 4 * eps()
    end
    B2 = SMatrix{2, 2}(1.0I)
    @test solve(LinearProblem(A2n, B2), GESVFactorization()).u ≈ A2n \ B2
    As2 = SA[0.0 0.0; 1.0 -1.0]
    As4 = SMatrix{4, 4}([1.0 2.0 3.0 4.0; 2.0 4.0 6.0 8.0; 0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0])
    for (As, b) in ((As2, SA[1.0, 2.0]), (As4, SVector{4}(1.0:4.0)))
        sol = solve(LinearProblem(As, b), GESVFactorization())
        @test sol.retcode == ReturnCode.Failure
        @test all(iszero, sol.u)
    end
    @test_throws ArgumentError solve(
        LinearProblem(SMatrix{3, 2}(ones(3, 2)), SA[1.0, 2.0, 3.0]), GESVFactorization()
    )

    # Non-square static problems are unchanged by the singular handling
    Ans = SMatrix{3, 2}([1.0 2.0; 3.0 4.0; 5.0 6.0])
    bns = SA[1.0, 2.0, 3.0]
    solns = solve(LinearProblem(Ans, bns))
    @test SciMLBase.successful_retcode(solns.retcode)
    @test solns.u ≈ Matrix(Ans) \ Vector(bns)
end

@testset "DirectLdiv! reports a singular matrix as Failure (#1443)" begin
    # rows 1 and 2 are equal
    T = Tridiagonal([1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 0.0])
    b = [1.0, 1.0, 1.0]
    mats = Any[
        SymTridiagonal([1.0, 0.0, 1.0], [0.0, 0.0]),
        Bidiagonal([1.0, 0.0, 1.0], [1.0, 1.0], :U),
        UpperTriangular([1.0 1.0 1.0; 0.0 0.0 1.0; 0.0 0.0 1.0]),
    ]
    # `ldiv!(::Tridiagonal, b)` exists from Julia 1.11 on
    VERSION >= v"1.11" && push!(mats, T)
    for A in mats
        for alg in (DirectLdiv!(), DirectLdiv!(Val(false)))
            sol = solve(LinearProblem(copy(A), copy(b)), alg)
            @test sol.retcode == ReturnCode.Failure
        end
    end
    # `DirectLdiv!` is the default for a square `Tridiagonal` on Julia 1.11 and later
    @static if VERSION >= v"1.11"
        @test solve(LinearProblem(copy(T), copy(b))).retcode == ReturnCode.Failure
        @test solve!(init(LinearProblem(copy(T), copy(b)))).retcode == ReturnCode.Failure
        # a nonsingular matrix still solves
        A = Tridiagonal([1.0, 1.0], [4.0, 4.0, 4.0], [1.0, 1.0])
        sol = solve(LinearProblem(copy(A), copy(b)), DirectLdiv!())
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ Matrix(A) \ b
    end
end

@testset "DirectLdiv! on a Bidiagonal with a zero diagonal entry (#1443)" begin
    x = [1.0, -2.0, 3.0]
    for uplo in (:U, :L)
        S = Bidiagonal([1.0, 0.0, 1.0], [1.0, 1.0], uplo)
        A = Bidiagonal([2.0, 3.0, 4.0], [1.0, -1.0], uplo)
        # `DirectLdiv!` is the default for a `Bidiagonal` on Julia 1.11 and later
        algs = VERSION >= v"1.11" ? (nothing, DirectLdiv!(), DirectLdiv!(Val(false))) :
            (DirectLdiv!(), DirectLdiv!(Val(false)))
        for alg in algs
            @test solve(LinearProblem(copy(S), [1.0, 2.0, 3.0]), alg).retcode ==
                ReturnCode.Failure
            cache = init(LinearProblem(copy(S), [1.0, 2.0, 3.0]), alg)
            @test solve!(cache).retcode == ReturnCode.Failure
            # the same cache recovers once given a nonsingular matrix
            cache.A = copy(A)
            cache.b = A * x
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ x
            sol = solve(LinearProblem(copy(A), A * x), alg)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ x
            # a matrix right-hand side
            X = [x 2x]
            sol = solve(LinearProblem(copy(S), [1.0 1.0; 2.0 2.0; 3.0 3.0]), alg)
            @test sol.retcode == ReturnCode.Failure
            sol = solve(LinearProblem(copy(A), A * X), alg)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ X
            # a larger system
            L = Bidiagonal([ones(20); 0.0; ones(19)], ones(39), uplo)
            @test solve(LinearProblem(L, ones(40)), alg).retcode == ReturnCode.Failure
            L = Bidiagonal(fill(4.0, 40), ones(39), uplo)
            sol = solve(LinearProblem(L, L * (1:40)), alg)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ 1:40
        end
    end
end

@static if VERSION >= v"1.11"
    @testset "DirectLdiv!(Val(false)) on a Tridiagonal retries with a fresh matrix (#1443)" begin
        x = [1.0, -2.0, 3.0]
        # rows 1 and 2 are equal
        S = Tridiagonal([1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 0.0])
        A = Tridiagonal([1.0, -1.0], [4.0, 5.0, 6.0], [2.0, 1.0])
        cache = init(LinearProblem(copy(S), [1.0, 1.0, 1.0]), DirectLdiv!(Val(false)))
        @test solve!(cache).retcode == ReturnCode.Failure
        cache.A = copy(A)
        cache.b = A * x
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x
        # the copying default keeps `cache.A`, so it solves the same system again
        for alg in (nothing, DirectLdiv!())
            cache = init(LinearProblem(copy(S), [1.0, 1.0, 1.0]), alg)
            @test solve!(cache).retcode == ReturnCode.Failure
            @test cache.A == S
            @test solve!(cache).retcode == ReturnCode.Failure
            cache.A = copy(A)
            cache.b = A * x
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ x
            @test cache.A == A
            # a matrix right-hand side
            X = [x 2x]
            sol = solve(LinearProblem(copy(A), A * X), alg)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ X
            # pivoting: a zero leading diagonal entry is not a zero pivot
            P = Tridiagonal([1.0, 1.0], [0.0, 1.0, 1.0], [1.0, 2.0])
            sol = solve(LinearProblem(copy(P), P * x), alg)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ x
        end
    end
end

# `ldiv!` raising a LAPACK status: a positive one reports a singular factor, a negative
# one an illegal argument, which is a bug to surface rather than a solver failure.
struct LAPACKStatusMatrix <: AbstractMatrix{Float64}
    info::Int
end
Base.size(::LAPACKStatusMatrix) = (2, 2)
Base.getindex(::LAPACKStatusMatrix, i::Int, j::Int) = Float64(i == j)
Base.copy(A::LAPACKStatusMatrix) = A
function LinearAlgebra.ldiv!(u::AbstractVector, A::LAPACKStatusMatrix, b::AbstractVector)
    throw(LinearAlgebra.LAPACKException(A.info))
end

@testset "DirectLdiv! lets an illegal-argument LAPACK status propagate (#1443)" begin
    for alg in (DirectLdiv!(), DirectLdiv!(Val(false)))
        @test solve(LinearProblem(LAPACKStatusMatrix(2), [1.0, 1.0]), alg).retcode ==
            ReturnCode.Failure
        @test_throws LinearAlgebra.LAPACKException solve(
            LinearProblem(LAPACKStatusMatrix(-3), [1.0, 1.0]), alg
        )
    end
end

# A user-defined operator whose `ldiv!` goes through a sparse LU. UMFPACK reports a
# singular matrix as `SingularException(0)`, without a pivot index.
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

@testset "DirectLdiv! reports SingularException(0) as Failure (#1443)" begin
    # rows 1 and 2 are equal, so `S * u = rhs` has no solution
    S = SparseLUOperator(sparse([1.0 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 1.0]))
    rhs = [1.0, 2.0, 3.0]
    @test_throws LinearAlgebra.SingularException(0) ldiv!(zeros(3), S, rhs)
    A = SparseLUOperator(sparse([4.0 1.0 0.0; 2.0 4.0 1.0; 0.0 1.0 4.0]))
    x = [1.0, -2.0, 3.0]
    for alg in (DirectLdiv!(), DirectLdiv!(Val(false)))
        @test solve(LinearProblem(S, copy(rhs)), alg).retcode == ReturnCode.Failure
        cache = init(LinearProblem(S, copy(rhs)), alg)
        @test solve!(cache).retcode == ReturnCode.Failure
        sol = solve(LinearProblem(A, A.A * x), alg)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ x
    end
end

# A right-hand side that forbids scalar indexing and solves through its storage, as an
# accelerator array would. `DirectLdiv!` must leave the solve to its `ldiv!` method.
struct NoScalarVector <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(v::NoScalarVector) = size(v.data)
Base.getindex(::NoScalarVector, ::Int) = error("this backend forbids scalar reads")
Base.setindex!(::NoScalarVector, _, ::Int) = error("this backend forbids scalar writes")
function Base.similar(v::NoScalarVector, ::Type{Float64}, dims::Tuple{Int})
    return NoScalarVector(similar(v.data, dims))
end
Base.copy(v::NoScalarVector) = NoScalarVector(copy(v.data))
Base.copyto!(dest::NoScalarVector, src::NoScalarVector) = (copyto!(dest.data, src.data); dest)
Base.fill!(v::NoScalarVector, x) = (fill!(v.data, x); v)
function LinearAlgebra.ldiv!(u::NoScalarVector, A::Bidiagonal, b::NoScalarVector)
    ldiv!(u.data, A, b.data)
    return u
end
function LinearAlgebra.ldiv!(u::NoScalarVector, A::Tridiagonal, b::NoScalarVector)
    ldiv!(u.data, A, b.data)
    return u
end

@testset "DirectLdiv! dispatches to a custom ldiv! for structured matrices (#1443)" begin
    x = [2.0, 3.0]
    mats = Any[Bidiagonal([2.0, 3.0], [1.0], :U)]
    # `ldiv!(u, ::Tridiagonal, b)` exists from Julia 1.11 on, where `DirectLdiv!` is
    # also the default for both matrix types
    @static if VERSION >= v"1.11"
        push!(mats, Tridiagonal([1.0], [2.0, 3.0], [1.0]))
        algs = (nothing, DirectLdiv!(), DirectLdiv!(Val(false)))
    else
        algs = (DirectLdiv!(), DirectLdiv!(Val(false)))
    end
    for A in mats, alg in algs
        sol = solve(LinearProblem(copy(A), NoScalarVector(A * x)), alg)
        @test sol.retcode == ReturnCode.Success
        @test sol.u isa NoScalarVector
        @test sol.u.data ≈ x
    end
end

@testset "DirectLdiv! on bidiagonal and triangular storage (#1443)" begin
    # Plain `Bidiagonal` and triangular storage skip the exception handler unless the
    # diagonal has a zero, which then goes through `ldiv!` and its handler as before.
    algs = VERSION >= v"1.11" ? (nothing, DirectLdiv!(), DirectLdiv!(Val(false))) :
        (DirectLdiv!(), DirectLdiv!(Val(false)))
    for T in (Float64, Float32, ComplexF64)
        x = T[1, -2, 3]
        nonsingular = (
            Bidiagonal(T[2, 3, 4], T[1, -1], :U), Bidiagonal(T[2, 3, 4], T[1, -1], :L),
            UpperTriangular(T[2 1 1; 0 3 1; 0 0 4]), LowerTriangular(T[2 0 0; 1 3 0; 1 1 4]),
            UnitUpperTriangular(T[1 1 1; 0 1 1; 0 0 1]),
            UnitLowerTriangular(T[1 0 0; 1 1 0; 1 1 1]),
        )
        for A in nonsingular, alg in algs
            sol = solve(LinearProblem(copy(A), A * x), alg)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ x
            sol = solve(LinearProblem(copy(A), A * [x 2x]), alg)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ [x 2x]
        end
        singular = (
            (Bidiagonal(T[2, 3, 0], T[1, -1], :L), 3),
            (UpperTriangular(T[2 1 1; 0 0 1; 0 0 4]), 2),
            (LowerTriangular(T[0 0 0; 1 3 0; 1 1 4]), 1),
        )
        for (A, i) in singular
            # the status is the index `ldiv!` reports, and a size mismatch still throws
            @test LinearSolve._ldiv_status!(zeros(T, 3), copy(A), ones(T, 3)) == i
            @test_throws DimensionMismatch LinearSolve._ldiv_status!(
                zeros(T, 2), copy(A), ones(T, 2)
            )
            for alg in algs
                @test solve(LinearProblem(copy(A), ones(T, 3)), alg).retcode ==
                    ReturnCode.Failure
            end
        end
    end
end

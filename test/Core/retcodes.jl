using LinearSolve, LinearAlgebra, RecursiveFactorization, StaticArrays, Test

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

@testset "MMatrix/MVector" begin
    A0 = [
        4.0 1.0 0.0 2.0
        1.0 5.0 1.0 0.0
        0.0 1.0 6.0 1.0
        2.0 0.0 1.0 7.0
    ]
    MA = MMatrix{4, 4}(A0)
    mb = MVector{4}([1.0, 2.0, 3.0, 4.0])
    mb2 = MVector{4}([4.0, 3.0, 2.0, 1.0])
    prob = LinearProblem(MA, mb)

    @test LinearSolve.defaultalg(MA, mb, LinearSolve.OperatorAssumptions(true)) isa
        LinearSolve.StaticLUWithSVDFallback
    @test LinearSolve.defaultalg(
        MMatrix{3, 2}(ones(3, 2)), MVector{3}(ones(3)),
        LinearSolve.OperatorAssumptions(false)
    ) isa SVDFactorization

    for alg in (DirectLdiv!(), GESVFactorization())
        s = solve(prob, alg)
        @test s.u isa MVector{4, Float64}
        @test s.retcode == ReturnCode.Success
        @test s.u ≈ A0 \ Vector(mb)
    end

    for alg in (
            nothing,
            LUFactorization(),
            LUFactorization(; pivot = NoPivot()),
            LUFactorization(; residualsafety = true),
            GenericLUFactorization(),
            GenericLUFactorization(NoPivot()),
            QRFactorization(),
            QRFactorization(ColumnNorm()),
            CholeskyFactorization(),
            NormalCholeskyFactorization(),
            SVDFactorization(),
            KrylovJL_GMRES(),
        )
        s = solve(prob, alg)
        @test s.u isa MVector{4, Float64}
        @test SciMLBase.successful_retcode(s.retcode)
        @test norm(A0 * Vector(s.u) - Vector(mb)) < 1.0e-10

        cache = init(LinearProblem(copy(MA), copy(mb)), alg)
        sc = solve!(cache)
        if alg === nothing
            @test cache.cacheval.lu isa typeof(lu(MA; check = false))
            @test cache.cacheval.svd === nothing
        end
        @test sc.u isa MVector{4, Float64}
        @test SciMLBase.successful_retcode(sc.retcode)
        @test norm(A0 * Vector(sc.u) - Vector(mb)) < 1.0e-10

        cache.b = copy(mb2)
        sc2 = solve!(cache)
        @test sc2.u isa MVector{4, Float64}
        @test norm(A0 * Vector(sc2.u) - Vector(mb2)) < 1.0e-10
    end

    # Batched MMatrix RHS
    MB = MMatrix{4, 2}([1.0 0.5; 2.0 1.5; 3.0 2.5; 4.0 3.5])
    for alg in (
            nothing, LUFactorization(), GenericLUFactorization(),
            QRFactorization(), SVDFactorization(),
        )
        sb = solve(LinearProblem(MA, MB), alg)
        @test sb.u isa MMatrix{4, 2, Float64}
        @test norm(A0 * Matrix(sb.u) - Matrix(MB)) < 1.0e-10

        cb = init(LinearProblem(copy(MA), copy(MB)), alg)
        sb2 = solve!(cb)
        @test sb2.u isa MMatrix{4, 2, Float64}
        @test norm(A0 * Matrix(sb2.u) - Matrix(MB)) < 1.0e-10
    end

    # Singular MMatrix: default rescues via SVD; LU/GenericLU/GESV report Failure
    Asing4 = MMatrix{4, 4}(
        [1.0 2.0 3.0 4.0; 2.0 4.0 6.0 8.0; 0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0]
    )
    sol_sing = solve(LinearProblem(Asing4, mb))
    @test SciMLBase.successful_retcode(sol_sing.retcode)
    @test sol_sing.u isa MVector{4, Float64}
    @test all(isfinite, sol_sing.u)
    @test sol_sing.u ≈ pinv(Matrix(Asing4)) * Vector(mb)

    for alg in (LUFactorization(), GenericLUFactorization(), GESVFactorization())
        sole = solve(LinearProblem(Asing4, mb), alg)
        @test sole.retcode == ReturnCode.Failure
        @test sole.u isa MVector{4, Float64}
        @test all(isfinite, sole.u)
    end

    # Non-square MMatrix
    for (m, n) in ((3, 2), (2, 3))
        Ans_m = MMatrix{m, n}(reshape(Float64.(1:(m * n)), m, n))
        bns_m = MVector{m}(Float64.(1:m))
        solns_m = solve(LinearProblem(Ans_m, bns_m))
        @test SciMLBase.successful_retcode(solns_m.retcode)
        @test solns_m.u isa MVector{n, Float64}
        @test solns_m.u ≈ pinv(Matrix(Ans_m)) * Vector(bns_m)

        cns_m = init(LinearProblem(copy(Ans_m), copy(bns_m)))
        solns_mc = solve!(cns_m)
        @test solns_mc.u isa MVector{n, Float64}
        @test solns_mc.u ≈ pinv(Matrix(Ans_m)) * Vector(bns_m)
    end

    # Integer, Float32, and ComplexF64 MMatrix/MVector
    MAi = MMatrix{2, 2}([2 1; 1 3])
    mbi = MVector{2}([1, 2])
    for alg in (nothing, LUFactorization(), GenericLUFactorization())
        si = solve(LinearProblem(MAi, mbi), alg)
        @test si.u isa MVector{2, Float64}
        @test si.u ≈ [0.2, 0.6]
    end
    for T in (Float32, ComplexF64)
        MAT = MMatrix{4, 4, T}(A0)
        mbT = MVector{4, T}(mb)
        for alg in (nothing, LUFactorization(), GenericLUFactorization())
            sT = solve(LinearProblem(MAT, mbT), alg)
            @test sT.u isa MVector{4, T}
            @test norm(MAT * sT.u - mbT) < (T === Float32 ? 1.0f-5 : 1.0e-11)
        end
    end

    # alias_A = false preserves MA; alias_A = true solves in place; SMatrix + GenericLU works
    for alg in (LUFactorization(), GenericLUFactorization())
        MA_keep = copy(MA)
        ck = init(LinearProblem(MA_keep, copy(mb)), alg)
        @test solve!(ck).u ≈ A0 \ Vector(mb)
        @test MA_keep == MA

        MA_mut = copy(MA)
        cm = init(
            LinearProblem(MA_mut, copy(mb)), alg;
            alias = LinearAliasSpecifier(alias_A = true)
        )
        @test solve!(cm).u ≈ A0 \ Vector(mb)
    end
    SA = SMatrix{4, 4}(A0)
    sb_s = SVector{4}(mb)
    sg = solve(LinearProblem(SA, sb_s), GenericLUFactorization())
    @test sg.u isa SVector{4, Float64}
    @test sg.u ≈ SA \ sb_s
end

@testset "Static factorization regressions" begin
    @testset "Scaled static solves" begin
        for scale in (1.0e200, 1.0e-200)
            A = MMatrix{2, 2}(scale, 0.0, 0.0, scale)
            prob = LinearProblem(A, MVector(scale, 2scale))
            for alg in (nothing, GESVFactorization())
                sol = solve(prob, alg)
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ [1, 2]
            end
        end

        for (T, scale) in ((Float16, Float16(300)), (Float64, 1.0e155))
            A = MMatrix{2, 2, T}(scale, zero(T), zero(T), scale)
            for rhs in (
                    MVector(T(1), T(2)),
                    MMatrix{2, 2, T}(T(1), T(2), T(3), T(4)),
                    SMatrix{2, 2, T}(T(1), T(2), T(3), T(4)),
                )
                prob = LinearProblem(A, rhs)
                for alg in (nothing, GESVFactorization())
                    sol = solve(prob, alg)
                    @test sol.retcode == ReturnCode.Success
                    @test all(isfinite, sol.u)
                    @test norm(A * sol.u - rhs, Inf) <= 8 * eps(T) * norm(rhs, Inf)
                end
            end
        end

        Asing2 = MMatrix{2, 2}([1.0 2.0; 2.0 4.0])
        bsing2 = MVector(1.0, 2.0)
        sol_default = solve(LinearProblem(Asing2, bsing2))
        @test sol_default.retcode == ReturnCode.Success
        @test sol_default.u ≈ pinv(Matrix(Asing2)) * Vector(bsing2)
        @test solve(LinearProblem(Asing2, bsing2), GESVFactorization()).retcode == ReturnCode.Failure
    end

    @testset "Rectangular pivoted QR with static output" begin
        for (A, b, expected) in (
                    ([1.0 0; 0 2; 0 0], [3.0, 8, 5], SVector(3.0, 4.0)),
                    ([1.0 0 0; 0 2 0], [3.0, 8], SVector(3.0, 4.0, 0.0)),
                ), rhs in (b, SVector{length(b)}(b))
            prob = LinearProblem(A, rhs; u0 = zero(expected))
            sol = solve!(init(prob, QRFactorization(ColumnNorm())))
            @test sol.retcode == ReturnCode.Success
            @test length(sol.u) == length(expected)
            @test sol.u ≈ expected
        end
    end

    @testset "GenericLU singular retries" begin
        for alias_A in (false, true)
            A = MMatrix{2, 2}([1.0 1; 2 2])
            prob = LinearProblem(A, MVector(1.0, 3.0))
            cache = init(prob, GenericLUFactorization(); alias = LinearAliasSpecifier(; alias_A))
            @test solve!(cache).retcode == ReturnCode.Failure
            @test solve!(cache).retcode == ReturnCode.Failure
            cache.b = MVector(3.0, 8.0)
            @test solve!(cache).retcode == ReturnCode.Failure
            replacement = MMatrix{2, 2}([1.0 0; 4 2])
            cache.A = replacement
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ [3, -2]
            if !alias_A
                @test replacement == [1 0; 4 2]
            end
        end
    end

    @testset "Non-aliased replacement matrices" begin
        for (make_A, alg) in (
                (identity, GenericLUFactorization()),
                (MMatrix{2, 2}, GenericLUFactorization()),
                (MMatrix{2, 2}, QRFactorization()),
            )
            A = make_A([1.0 0; 0 2])
            prob = LinearProblem(A, MVector(3.0, 8.0))
            cache = init(prob, alg; alias = LinearAliasSpecifier(alias_A = false))
            @test solve!(cache).u ≈ [3, 4]
            replacement = make_A([1.0 0; 4 2])
            cache.A = replacement
            @test solve!(cache).u ≈ [3, -2]
            @test replacement == [1 0; 4 2]
        end
    end

    @testset "Rectangular SVD with ordinary RHS" begin
        for (A, B, expected) in (
                    (MMatrix{3, 2}([1.0 0; 0 2; 0 0]), [3.0 6; 8 10; 5 7], [3.0 6; 4 5]),
                    (MMatrix{2, 3}([1.0 0 0; 0 2 0]), [3.0 6; 8 10], [3.0 6; 4 5; 0 0]),
                ), (rhs, x) in ((B[:, 1], expected[:, 1]), (B, expected)),
                alg in (nothing, SVDFactorization(true, LinearAlgebra.QRIteration()))
            prob = LinearProblem(A, rhs)
            for sol in (solve(prob, alg), solve!(init(prob, alg)))
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ x
            end
        end
    end

    @testset "Immutable batched RHS" begin
        A = MMatrix{2, 2}([1.0 0; 0 2])
        B = SMatrix{2, 2}([6.0 7; 8 10])
        for alg in (
                nothing, LUFactorization(), GenericLUFactorization(),
                QRFactorization(), SVDFactorization(),
            )
            cache = init(LinearProblem(A, B), alg)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u isa MMatrix{2, 2, Float64}
            @test sol.u ≈ [6 7; 4 5]
            cache.b = -B
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ [-6 -7; -4 -5]
        end
    end

    @testset "Explicit static LU and QR options" begin
        A = MMatrix{3, 2}([1.0 0; 0 2; 0 0])
        prob = LinearProblem(A, MVector(3.0, 8.0, 5.0))
        @test_throws ArgumentError solve(prob, LUFactorization())
        @test_throws ArgumentError init(prob, LUFactorization())

        Aq = MMatrix{2, 2}([1.0 0; 4 2])
        probq = LinearProblem(Aq, MVector(3.0, 8.0))
        for pivot in (NoPivot(), ColumnNorm()), inplace in (true, false)
            alg = QRFactorization(pivot, inplace)
            for sol in (solve(probq, alg), solve!(init(probq, alg)))
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ [3, -2]
            end
        end
    end

    @testset "Singular static defaults and refresh" begin
        for (A, b, expected) in (
                (MMatrix{2, 2}([1.0 0; 0 0]), MVector(3.0, 4.0), [3, 0]),
                (MMatrix{2, 2}(ComplexF64[1 im; 0 0]), MVector(4.0 + 2im, 5.0im), [2 + im, 1 - 2im]),
            )
            prob = LinearProblem(A, b)
            cache = init(prob)
            for sol in (solve(prob), solve!(cache))
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ expected
            end
            cache.b = -b
            @test solve!(cache).u ≈ -expected
            @test solve(prob, LUFactorization()).retcode == ReturnCode.Failure
            @test solve!(init(prob, LUFactorization())).retcode == ReturnCode.Failure

            cache.A = typeof(A)(I)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ -b
        end
    end

    @testset "Static RHS dimension validation" begin
        A0 = [
            4.0 1.0 0.0 2.0
            1.0 5.0 1.0 0.0
            0.0 1.0 6.0 1.0
            2.0 0.0 1.0 7.0
        ]
        for A in (MMatrix{4, 4}(A0), SMatrix{4, 4}(A0))
            for rhs in (
                    MVector{3}(ones(3)),
                    MVector{5}(ones(5)),
                    SVector{3}(ones(3)),
                    SVector{5}(ones(5)),
                    MMatrix{3, 2}(ones(3, 2)),
                    MMatrix{5, 2}(ones(5, 2)),
                    SMatrix{3, 2}(ones(3, 2)),
                    SMatrix{5, 2}(ones(5, 2)),
                )
                prob = LinearProblem(A, rhs)
                for alg in (nothing, LUFactorization(), GenericLUFactorization())
                    @test_throws DimensionMismatch solve(prob, alg)
                    @test_throws DimensionMismatch init(prob, alg)
                end
                @test_throws DimensionMismatch solve(prob, GESVFactorization())
            end
        end
    end

    @testset "Batched RHS refresh dimensions" begin
        A0 = [2.0 0.0; 0.0 4.0]
        for A in (MMatrix{2, 2}(A0), SMatrix{2, 2}(A0)),
                alg in (nothing, LUFactorization(), GenericLUFactorization())

            cache = init(LinearProblem(A, [2.0 6.0; 4.0 8.0]), alg)
            @test solve!(cache).u ≈ [1 3; 1 2]
            for bad in ([10.0; 12.0;;], [1.0 2.0; 3.0 4.0; 5.0 6.0])
                cache.b = bad
                @test_throws DimensionMismatch solve!(cache)
            end
            cache.b = [10.0 14.0; 12.0 20.0]
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ [5 7; 3 5]
        end
    end

    @testset "Rectangular minimum-norm defaults" begin
        for (A, b, expected) in (
                (MMatrix{3, 2, Float16}([1 2; 2 4; 3 6]), [1, 2, 3], [1, 2] / 5),
                (MMatrix{2, 3, Float16}([1 2 3; 2 4 6]), [1, 2], [1, 2, 3] / 14),
            )
            m, n = size(A)
            for VecT in (SVector, MVector)
                prob = LinearProblem(A, VecT{m, Float16}(b))
                for sol in (solve(prob), solve!(init(prob)))
                    @test sol.retcode == ReturnCode.Success
                    @test sol.u isa VecT{n, Float16}
                    @test norm(Float64.(sol.u) - expected, Inf) <= eps(Float16)
                end
            end
        end
    end

    @testset "Rank-deficient rectangular solves" begin
        for (A, b, expected) in (
                    (MMatrix{3, 2}([0.0 0.0; 8.0 -9.0; 72.0 -81.0]), SVector(-9.0, -9.0, 2.0), [72, -81] / 11890),
                    (MMatrix{2, 3}([-9.0 -45.0 -81.0; -5.0 -25.0 -45.0]), SVector(2.0, -1.0), [-13, -65, -117] / 11342),
                ), rhs in (b, MVector(b), Vector(b)), alg in (nothing, SVDFactorization())
            prob = LinearProblem(A, rhs)
            cache = init(prob, alg)
            for sol in (solve(prob, alg), solve!(cache))
                @test sol.retcode == ReturnCode.Success
                @test size(sol.u) == size(expected)
                @test (sol.u isa StaticArray) == (rhs isa StaticArray)
                @test norm(sol.u - expected, Inf) < 1.0e-14
            end
            cache.b = -rhs
            @test norm(solve!(cache).u + expected, Inf) < 1.0e-14
        end
    end

    @testset "Vector solution buffer dimensions" begin
        cache = init(LinearProblem(MMatrix{2, 2}(2.0, 0.0, 0.0, 4.0), [10.0, 12.0]))
        @test solve!(cache).u ≈ [5, 3]
        cache.u = [0.0, 0.0, 99.0]
        @test_throws DimensionMismatch solve!(cache)
        cache.u = zeros(2)
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [5, 3]
    end

    @testset "Empty rectangular defaults" begin
        for (A, b) in (
                (MMatrix{0, 2, Float64}(), SVector{0, Float64}()),
                (MMatrix{2, 0, Float64}(), SVector(1.0, 2.0)),
            )
            prob = LinearProblem(A, b)
            for sol in (solve(prob), solve!(init(prob)))
                @test sol.retcode == ReturnCode.Success
                @test sol.u === zeros(SVector{size(A, 2), Float64})
            end
        end
    end

    @testset "Deferred SVD with ordinary RHS" begin
        A = MMatrix{3, 2}([1.0 0.0; 0.0 2.0; 0.0 0.0])
        placeholder = copy(A)
        placeholder[1, 1] = NaN
        for alg in (nothing, SVDFactorization(), SVDFactorization(true, LinearAlgebra.QRIteration()))
            cache = init(LinearProblem(placeholder, [3.0, 8.0, 5.0]), alg)
            @test isempty(cache.cacheval.S)
            cache.A = copy(A)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ [3, 4]
            F = cache.cacheval
            cache.b = [6.0, 10.0, 7.0]
            @test solve!(cache).u ≈ [6, 5]
            @test cache.cacheval === F
        end

        prob = LinearProblem(MMatrix{8, 6}([Float64(i == j) for i in 1:8, j in 1:6]), ones(8))
        init_and_solve(prob) = solve!(init(prob))
        factor(prob) = svd(Matrix(prob.A))
        init_and_solve(prob), factor(prob)
        @test @allocated(init_and_solve(prob)) < 2 * @allocated(factor(prob))
    end

    @testset "Singular Float16 default with ordinary RHS" begin
        prob = LinearProblem(MMatrix{2, 2, Float16}(1, 0, 2, 0), [1.0, 2.0])
        cache = init(prob)
        for sol in (solve(prob), solve!(cache))
            @test sol.retcode == ReturnCode.Success
            @test norm(sol.u - [0.2, 0.4], Inf) <= eps(Float16)
        end
        cache.b = [-2.0, 7.0]
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test norm(sol.u - [-0.4, -0.8], Inf) <= eps(Float16)
    end

    @testset "Cached SMatrix with MVector RHS" begin
        A0 = [
            4.0 1.0 0.0 2.0
            1.0 5.0 1.0 0.0
            0.0 1.0 6.0 1.0
            2.0 0.0 1.0 7.0
        ]
        SA4 = SMatrix{4, 4}(A0)
        x_true = [1.0, -2.0, 3.0, -4.0]
        mb4 = MVector{4}(A0 * x_true)
        for alg in (
                nothing,
                LUFactorization(),
                LUFactorization(; residualsafety = true),
                GenericLUFactorization(),
            )
            cache = init(LinearProblem(SA4, copy(mb4)), alg)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u isa MVector{4, Float64}
            @test sol.u ≈ x_true

            cache.b = -mb4
            sol2 = solve!(cache)
            @test sol2.retcode == ReturnCode.Success
            @test sol2.u isa MVector{4, Float64}
            @test sol2.u ≈ -x_true
        end
    end

    @testset "Static promoted and non-isbits solution buffers" begin
        Ac = SMatrix{2, 2}(ComplexF64[im 0; 0 2])
        expected_c = ComplexF64[-im, 1.0]
        for b in (SVector(1.0, 2.0), MVector(1.0, 2.0))
            ExpectedT = b isa SVector ? SVector{2, ComplexF64} : MVector{2, ComplexF64}
            sol_os = solve(LinearProblem(Ac, copy(b)))
            @test sol_os.retcode == ReturnCode.Success
            @test eltype(sol_os.u) == ComplexF64
            @test sol_os.u isa ExpectedT
            @test sol_os.u ≈ expected_c

            cache = init(LinearProblem(Ac, copy(b)))
            sol1 = solve!(cache)
            @test sol1.retcode == ReturnCode.Success
            @test eltype(sol1.u) == ComplexF64
            @test sol1.u isa ExpectedT
            @test sol1.u ≈ expected_c

            cache.b = -b
            sol2 = solve!(cache)
            @test sol2.retcode == ReturnCode.Success
            @test eltype(sol2.u) == ComplexF64
            @test sol2.u isa ExpectedT
            @test sol2.u ≈ -expected_c
        end

        Abig = MMatrix{2, 2, BigFloat}(2, 0, 0, 4)
        expected_big = BigFloat[0.5, 0.5]
        for b in (MVector{2, BigFloat}(1, 2), BigFloat[1, 2])
            sol_os = solve(LinearProblem(Abig, copy(b)))
            @test sol_os.retcode == ReturnCode.Success
            @test eltype(sol_os.u) == BigFloat
            @test sol_os.u ≈ expected_big
            @test norm(Matrix(Abig) * Vector(sol_os.u) - Vector(b), Inf) <=
                16 * eps(BigFloat) * norm(b, Inf)

            cache = init(LinearProblem(Abig, copy(b)))
            sol1 = solve!(cache)
            @test sol1.retcode == ReturnCode.Success
            @test eltype(sol1.u) == BigFloat
            @test sol1.u ≈ expected_big
            @test norm(Matrix(Abig) * Vector(sol1.u) - Vector(b), Inf) <=
                16 * eps(BigFloat) * norm(b, Inf)

            b_neg = -b
            cache.b = b_neg
            sol2 = solve!(cache)
            @test sol2.retcode == ReturnCode.Success
            @test eltype(sol2.u) == BigFloat
            @test sol2.u ≈ -expected_big
            @test norm(Matrix(Abig) * Vector(sol2.u) - Vector(b_neg), Inf) <=
                16 * eps(BigFloat) * norm(b_neg, Inf)
        end
    end

    @testset "Static SVD options and storage" begin
        tall_A = [1.0 2.0; 2.0 4.0; 3.0 6.0]
        tall_b = [1.0, 2.0, 3.0]
        tall_expected = [0.2, 0.4]
        wide_A = [1.0 2.0 3.0; 2.0 4.0 6.0]
        wide_b = [1.0, 2.0]
        wide_expected = [1 / 14, 2 / 14, 3 / 14]
        for (A_raw, b_raw, expected) in (
                    (tall_A, tall_b, tall_expected),
                    (wide_A, wide_b, wide_expected),
                ), (MatT, VecT) in ((SMatrix, SVector), (MMatrix, MVector)),
                (T, tol) in ((Float64, 1.0e-13), (Float16, eps(Float16)))

            m, n = size(A_raw)
            A = MatT{m, n, T}(A_raw)
            b = VecT{m, T}(b_raw)
            ExpectedVecT = VecT{n, T}
            prob = LinearProblem(A, b)
            for alg in (
                    SVDFactorization(),
                    SVDFactorization(true, nothing),
                    SVDFactorization(false, LinearAlgebra.QRIteration()),
                    SVDFactorization(true, LinearAlgebra.DivideAndConquer()),
                )
                sol = solve(prob, alg)
                @test sol.retcode == ReturnCode.Success
                @test sol.u isa ExpectedVecT
                @test norm(Float64.(sol.u) - expected, Inf) < tol

                cache = init(prob, alg)
                solc = solve!(cache)
                @test solc.retcode == ReturnCode.Success
                @test solc.u isa ExpectedVecT
                @test norm(Float64.(solc.u) - expected, Inf) < tol
                @test size(cache.cacheval.U) == (alg.full ? (m, m) : (m, min(m, n)))
                @test size(cache.cacheval.Vt) == (alg.full ? (n, n) : (min(m, n), n))
            end
        end
    end
end

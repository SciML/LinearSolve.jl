using LinearSolve, LinearAlgebra, SparseArrays, SciMLOperators, Random, Test, Krylov, RecursiveArrayTools

function krylov_a_update_solve_allocations(cache, Awork, A)
    copyto!(Awork, A)
    cache.A = Awork
    solve!(cache)
    copyto!(Awork, A)
    cache.A = Awork
    return @allocated solve!(cache)
end

function krylov_solve_with_allocations(cache)
    bytes = @allocated sol = solve!(cache)
    return sol, bytes
end

@testset "KrylovJL reuses workspace on same-size A update" begin
    for (alg, bound) in ((KrylovJL_GMRES(), 256), (KrylovJL_CG(), 256))
        n = 80
        R = sprand(n, n, 0.1)
        A = R' * R + 10.0 * I
        b = rand(n)
        cache = init(LinearProblem(copy(A), copy(b)), alg)
        sol0 = solve!(cache)
        u0 = copy(sol0.u)
        iters0 = sol0.iters
        ws = cache.cacheval

        Awork = cache.A
        cache.u .= 0
        alloc = krylov_a_update_solve_allocations(cache, Awork, A)
        @test cache.cacheval === ws
        @test alloc <= bound

        cache.u .= 0
        copyto!(Awork, A)
        cache.A = Awork
        sol1 = solve!(cache)
        @test cache.cacheval === ws
        @test sol1.iters == iters0
        @test sol1.u ≈ u0

        R2 = sprand(n, n, 0.1)
        A2 = R2' * R2 + 10.0 * I
        cache.u .= 0
        copyto!(Awork, A2)
        cache.A = Awork
        sol2 = solve!(cache)
        @test cache.cacheval === ws
        @test sol2.u ≈ A2 \ b rtol = 1.0e-6 atol = 1.0e-6
    end

    begin
        n = 40
        R = sprand(n, n, 0.1)
        A = R' * R + 10.0 * I
        b = rand(n)
        cache = init(LinearProblem(copy(A), copy(b)), KrylovJL_GMRES())
        solve!(cache)
        ws = cache.cacheval
        n2 = 55
        R2 = sprand(n2, n2, 0.1)
        A2 = R2' * R2 + 10.0 * I
        b2 = rand(n2)
        resize!(cache, n2)
        cache.A = A2
        cache.b = b2
        cache.u = zeros(n2)
        solve!(cache)
        @test cache.cacheval !== ws
        @test cache.cacheval.m == n2 && cache.cacheval.n == n2
        @test cache.u ≈ A2 \ b2 rtol = 1.0e-6 atol = 1.0e-6
    end

    begin
        R = sprand(30, 30, 0.1)
        A = R' * R + 10.0 * I
        b = rand(30)
        alg = KrylovJL_GMRES()
        cache = init(LinearProblem(copy(A), copy(b)), alg)
        solve!(cache)
        @test !LinearSolve._krylov_can_reuse_workspace(
            cache.cacheval, alg, Float32.(A), Float32.(b), Float32.(cache.u)
        )
    end

end

@testset "KrylovJL reuses workspace with RHS views" begin
    n = 80
    A = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(4.0, n), 1 => fill(-1.0, n - 1))
    A2 = A + I
    rhs = sin.(1:n)
    expected = A2 \ rhs

    for (name, alg) in (("CG", KrylovJL_CG()), ("GMRES", KrylovJL_GMRES()))
        @testset "$name, overlap = $overlap" for overlap in (false, true)
            b, u = if overlap
                buf = zeros(n + 3)
                view(buf, 1:n), view(buf, 4:(n + 3))
            else
                view(copy(rhs), :), zeros(n)
            end
            b .= rhs
            cache = init(LinearProblem(A, b; u0 = u), alg; abstol = 1.0e-10, reltol = 1.0e-10)
            @test cache.b === b
            solve!(cache)
            ws = cache.cacheval

            b .= rhs
            cache.A = A2
            sol, bytes = krylov_solve_with_allocations(cache)
            @test cache.cacheval === ws
            @test bytes <= 256
            @test sol.retcode == ReturnCode.Success
            @test sol.u === u
            @test sol.u ≈ expected rtol = 1.0e-8
            @test norm(A2 * sol.u - rhs) <= 1.0e-8 * norm(rhs)
        end
    end
end

@testset "KrylovJL non-Matrix A honors gmres_restart and MINRES window" begin
    Random.seed!(42)
    n = 200
    A = Tridiagonal(fill(-1.0, n - 1), fill(2.0, n), fill(-0.5, n - 1))
    b = rand(n)
    restart = 10
    alg = KrylovJL_GMRES(gmres_restart = restart)

    sol_ref = solve(LinearProblem(Matrix(A), copy(b)), alg)
    @test sol_ref.retcode == ReturnCode.Success
    for Awrap in (A, MatrixOperator(Matrix(A)))
        cache = init(LinearProblem(Awrap, copy(b)), alg)
        sol = solve!(cache)
        @test length(cache.cacheval.V) == restart
        @test sol.iters == sol_ref.iters
        @test sol.retcode == sol_ref.retcode
        @test sol.u ≈ sol_ref.u rtol = 1.0e-10 atol = 1.0e-10
    end

    As = Symmetric(Tridiagonal(fill(-1.0, n - 1), fill(4.0, n), fill(-1.0, n - 1)))
    bs = rand(n)
    window = 2
    cache_m = init(LinearProblem(As, copy(bs)), KrylovJL_MINRES(window = window))
    sol_m = solve!(cache_m)
    @test length(cache_m.cacheval.err_vec) == window
    @test sol_m.retcode == ReturnCode.Success
end

@testset "KrylovJL block output overlapping RHS" begin
    rng = MersenneTwister(1378)
    for alg in (KrylovJL_GMRES(), KrylovJL_MINRES()), overlap in (:same, :view)
        R = randn(rng, 12, 12)
        A = R' * R + 10I
        b = randn(rng, 12, 2)
        u = overlap === :same ? b : view(b, :, :)
        rhs = copy(b)
        cache = init(LinearProblem(A, b; u0 = u), alg; abstol = 1.0e-10, reltol = 1.0e-10)
        for _ in 1:2
            b .= rhs
            cache.A = copy(A)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ A \ rhs rtol = 1.0e-6
        end
    end
end

@testset "KrylovJL vector output overlapping RHS" begin
    rng = MersenneTwister(1393)
    n = 12
    R = randn(rng, n, n)
    A = R' * R + n * I
    S = A' * A
    rhs = randn(rng, n) .+ 1.0

    cases = (
        ("GMRES", KrylovJL_GMRES(), A),
        ("MINRES", KrylovJL_MINRES(), S),
        ("CG", KrylovJL_CG(), S),
        ("FGMRES", KrylovJL_FGMRES(), A),
        ("BICGSTAB", KrylovJL_BICGSTAB(), A),
        ("LSMR", KrylovJL_LSMR(), A),
        ("CRAIGMR", KrylovJL_CRAIGMR(), A),
        ("MINARES", KrylovJL_MINARES(), S),
        ("GMRES WarmStart.Previous", KrylovJL_GMRES(warm_start = LinearSolve.WarmStart.Previous), A),
        ("GMRES WarmStart.Hegedus", KrylovJL_GMRES(warm_start = LinearSolve.WarmStart.Hegedus), A),
    )

    solve_kwargs = (; abstol = 1.0e-10, reltol = 1.0e-10, maxiters = 4n)

    for (name, alg, M) in cases
        expected = M \ rhs
        M_updated = M + I
        expected_updated = M_updated \ rhs
        @testset "$name" begin
            bb = copy(rhs)
            sol = solve(LinearProblem(M, bb; u0 = bb), alg; solve_kwargs...)
            @test sol.retcode == ReturnCode.Success
            @test sol.u === bb
            @test sol.u ≈ expected rtol = 1.0e-6

            for overlap in (:same, :view, :disjoint, :partial, :column)
                buf = zeros(2n)
                b = if overlap === :column
                    view(reshape(buf, n, 2), :, 1)
                elseif overlap in (:disjoint, :partial)
                    view(buf, 1:n)
                else
                    copy(rhs)
                end
                u = if overlap === :same
                    b
                elseif overlap === :view
                    view(b, :)
                elseif overlap in (:disjoint, :column)
                    view(buf, (n + 1):2n)
                else
                    view(buf, 4:(n + 3))
                end
                b .= rhs
                cache = init(LinearProblem(M, b; u0 = u), alg; solve_kwargs...)
                sol_c = solve!(cache)
                @test sol_c.retcode == ReturnCode.Success
                @test sol_c.u ≈ expected rtol = 1.0e-6
                ws = cache.cacheval

                b .= rhs
                cache.A = M_updated
                sol_updated = solve!(cache)
                @test sol_updated.retcode == ReturnCode.Success
                @test sol_updated.u ≈ expected_updated rtol = 1.0e-6
                @test cache.cacheval === ws
            end
        end
    end

    @testset "Post-init aliasing without isfresh" begin
        for alg in (KrylovJL_GMRES(), KrylovJL_CG())
            M = alg.KrylovAlg === Krylov.cg! ? S : A
            expected = M \ rhs
            cache = init(LinearProblem(M, copy(rhs); u0 = zeros(n)), alg; solve_kwargs...)
            @test solve!(cache).u ≈ expected rtol = 1.0e-6

            cache.u .= rhs
            cache.b = cache.u
            @test !cache.isfresh
            sol1 = solve!(cache)
            @test sol1.retcode == ReturnCode.Success
            @test sol1.u ≈ expected rtol = 1.0e-6

            cache.u .= rhs
            reinit!(cache; b = cache.u)
            @test !cache.isfresh
            sol2 = solve!(cache)
            @test sol2.retcode == ReturnCode.Success
            @test sol2.u ≈ expected rtol = 1.0e-6
        end
    end

    @testset "ArrayPartition and operator default" begin
        bp = ArrayPartition(copy(rhs[1:6]), copy(rhs[7:12]))
        sol_ap = solve(LinearProblem(A, bp; u0 = bp), KrylovJL_GMRES(); solve_kwargs...)
        @test sol_ap.retcode == ReturnCode.Success
        @test sol_ap.u === bp
        @test Vector(sol_ap.u) ≈ A \ rhs rtol = 1.0e-6

        bb = copy(rhs)
        op = FunctionOperator((w, v, u, p, t) -> mul!(w, A, v), zeros(n); isinplace = true)
        sol_op = solve(
            LinearProblem(op, bb; u0 = bb);
            alias = LinearAliasSpecifier(alias_b = true), solve_kwargs...
        )
        @test sol_op.retcode == ReturnCode.Success
        @test sol_op.u === bb
        @test sol_op.u ≈ A \ rhs rtol = 1.0e-6
    end
end

@testset "KrylovJL decreased subspace memory" begin
    rng = MersenneTwister(1378)
    n = 80
    A = Tridiagonal(fill(-1.0, n - 1), fill(2.0, n), fill(-0.5, n - 1))
    b = randn(rng, n)
    for algs in (
            (KrylovJL_GMRES(gmres_restart = 20), KrylovJL_GMRES(gmres_restart = 5)),
            (KrylovJL(; KrylovAlg = Krylov.fgmres!, memory = 20, restart = true), KrylovJL(; KrylovAlg = Krylov.fgmres!, memory = 5, restart = true)),
            (KrylovJL(; KrylovAlg = Krylov.fom!, memory = 20, restart = true), KrylovJL(; KrylovAlg = Krylov.fom!, memory = 5, restart = true)),
            (KrylovJL(; KrylovAlg = Krylov.diom!, memory = 20), KrylovJL(; KrylovAlg = Krylov.diom!, memory = 5)),
            (KrylovJL(; KrylovAlg = Krylov.dqgmres!, memory = 20), KrylovJL(; KrylovAlg = Krylov.dqgmres!, memory = 5)),
        )
        cache = init(LinearProblem(A, b), algs[1]; reltol = 1.0e-10, abstol = 1.0e-10, maxiters = 80)
        solve!(cache)
        cache.alg = algs[2]
        cache.A = copy(A)
        sol = solve!(cache)
        fresh = solve(LinearProblem(A, b), algs[2]; reltol = 1.0e-10, abstol = 1.0e-10, maxiters = 80)
        @test length(cache.cacheval.V) == 5
        @test sol.iters == fresh.iters
        @test sol.retcode == fresh.retcode
        @test sol.u ≈ fresh.u rtol = 1.0e-10 atol = 1.0e-10
    end
    alg = KrylovJL(; KrylovAlg = Krylov.gpmr!, memory = 5, restart = true)
    ws = Krylov.GpmrWorkspace(A, b; memory = 20)
    @test !LinearSolve._krylov_can_reuse_workspace(ws, alg, A, b, ws.x)

    cache = init(LinearProblem(A, hcat(b, reverse(b))), KrylovJL_GMRES(); reltol = 1.0e-10)
    solve!(cache)
    cache.alg = KrylovJL_GMRES(gmres_restart = 5)
    cache.A = copy(A)
    sol = solve!(cache)
    fresh = solve(LinearProblem(A, cache.b), cache.alg; reltol = 1.0e-10)
    @test length(cache.cacheval.V) == 5
    @test sol.iters == fresh.iters
    @test sol.u ≈ fresh.u rtol = 1.0e-10 atol = 1.0e-10

end


@testset "KrylovJL diom! on dense and sparse A" begin
    A = Matrix(Tridiagonal(fill(-1.0, 29), fill(4.0, 30), fill(-1.5, 29)))
    b = collect(1.0:30)
    for M in (A, sparse(A))
        cache = init(LinearProblem(M, b), KrylovJL(KrylovAlg = Krylov.diom!); reltol = 1.0e-10)
        @test solve!(cache).u ≈ A \ b
        cache.A = 2M
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ (2A) \ b
    end
end

@testset "KrylovJL rectangular partitioned storage" begin
    rng = MersenneTwister(1378)
    A = randn(rng, 6, 3)
    b = ArrayPartition(randn(rng, 2), randn(rng, 4))
    for method in (Krylov.lsmr!, Krylov.lsqr!, Krylov.cgls!), partitioned_u in (false, true)
        @testset "$method, partitioned output $partitioned_u" begin
            prob = partitioned_u ? LinearProblem(A, b; u0 = ArrayPartition(zeros(3))) : LinearProblem(A, b)
            cache = init(prob, KrylovJL(; KrylovAlg = method); abstol = 1.0e-12, reltol = 1.0e-12)
            for scale in (1.0, 2.0)
                cache.A = scale * A
                sol = solve!(cache)
                @test sol.retcode == ReturnCode.Success
                @test Vector(sol.u) ≈ (scale * A) \ Vector(b) rtol = 1.0e-8
            end
        end
    end
end

struct KrylovPartitionOperator <: AbstractMatrix{Float64}
    blocks::Tuple{Matrix{Float64}, Matrix{Float64}}
end
Base.size(A::KrylovPartitionOperator) = (sum(size(B, 1) for B in A.blocks), sum(size(B, 2) for B in A.blocks))
function LinearAlgebra.mul!(y::ArrayPartition, A::KrylovPartitionOperator, x::ArrayPartition)
    for (yi, Ai, xi) in zip(y.x, A.blocks, x.x)
        mul!(yi, Ai, xi)
    end
    return y
end

@testset "KrylovJL changed partition layout" begin
    for alg in (KrylovJL_GMRES(), KrylovJL_CG(), KrylovJL_MINRES())
        @testset "$(alg.KrylovAlg)" begin
            operator(parts) = KrylovPartitionOperator((2.0 * Matrix(I, parts[1], parts[1]), 3.0 * Matrix(I, parts[2], parts[2])))
            rhs(parts) = ArrayPartition(ones(parts[1]), ones(parts[2]))
            cache = init(LinearProblem(operator((2, 3)), rhs((2, 3))), alg; abstol = 1.0e-12, reltol = 1.0e-12)
            for parts in ((2, 3), (3, 2))
                cache.A = operator(parts)
                cache.b = rhs(parts)
                cache.u = zero(cache.b)
                sol = solve!(cache)
                @test sol.retcode == ReturnCode.Success
                @test Vector(sol.u) ≈ vcat(fill(1 / 2, parts[1]), fill(1 / 3, parts[2])) rtol = 1.0e-8
            end
        end
    end
end

@testset "KrylovJL retry after callback exception" begin
    for constructor in (KrylovJL_GMRES, KrylovJL_FGMRES), update_A in (false, true)
        @testset "$constructor, update A $update_A" begin
            throw_once = Ref(true)
            callback = _ -> begin
                if throw_once[]
                    throw_once[] = false
                    error("callback interrupted solve")
                end
                return false
            end
            A = Diagonal(collect(1.0:60.0))
            b = ones(60)
            alg = constructor(; warm_start = LinearSolve.WarmStart.Previous, callback)
            cache = init(LinearProblem(A, b; u0 = fill(1.0e6, 60)), alg; abstol = 1.0e-12, reltol = 1.0e-12)
            @test_throws ErrorException solve!(cache)
            fill!(cache.u, 0)
            A2 = update_A ? Diagonal(collect(2.0:61.0)) : A
            b2 = collect(1.0:60.0)
            if update_A
                cache.A = A2
            end
            cache.b = b2
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test norm(A2 * sol.u - b2) / norm(b2) < 1.0e-8
            @test sol.u ≈ b2 ./ diag(A2) rtol = 1.0e-8
        end
    end
end

# Rectangular diagonal operator, so the default picks GMRES, LSMR or CRAIGMR by shape.
function matrix_free_diagonal(d, m, n)
    k = min(m, n)
    mul(w, v, u, p, t) = (fill!(w, 0); @views w[1:k] .= d .* v[1:k]; w)
    return FunctionOperator(mul, zeros(n), zeros(m); op_adjoint = mul, isinplace = true, islinear = true)
end

@testset "Default Krylov choice reuses its workspace on A update" begin
    for (slot, alg, m, n) in (
            (:KrylovJL_GMRES, KrylovJL_GMRES(), 200, 200),
            (:KrylovJL_LSMR, KrylovJL_LSMR(), 200, 150),
            (:KrylovJL_CRAIGMR, KrylovJL_CRAIGMR(), 150, 200),
        )
        @testset "$slot" begin
            op(shift, m, n) = matrix_free_diagonal(collect(range(1.0, 2.0; length = min(m, n))) .+ shift, m, n)
            # In the range of `A`, so the least-squares system is consistent too.
            rhs(m, n) = [i <= n ? 1.0 : 0.0 for i in 1:m]

            cache = init(LinearProblem(op(0.0, m, n), rhs(m, n)))
            explicit = init(LinearProblem(op(0.0, m, n), rhs(m, n)), alg)
            @test cache.alg.alg === getproperty(LinearSolve.DefaultAlgorithmChoice, slot)
            solve!(cache)
            solve!(explicit)
            workspace = getfield(cache.cacheval, slot)
            explicit_workspace = explicit.cacheval

            for shift in (0.5, 1.0, 1.5)
                A = op(shift, m, n)
                cache.A = A
                explicit.A = A
                sol, bytes = krylov_solve_with_allocations(cache)
                sol_explicit, explicit_bytes = krylov_solve_with_allocations(explicit)
                @test getfield(cache.cacheval, slot) === workspace
                @test explicit.cacheval === explicit_workspace
                @test bytes <= explicit_bytes + 256
                @test sol.retcode == sol_explicit.retcode == ReturnCode.Success
                @test sol.iters == sol_explicit.iters
                @test sol.u == sol_explicit.u
            end

            # A size change must rebuild the workspace, and the new one is then reused.
            m2, n2 = m + 30, n + 30
            for c in (cache, explicit)
                c.A = op(0.0, m2, n2)
                c.b = rhs(m2, n2)
                c.u = zeros(n2)
            end
            sol, sol_explicit = solve!(cache), solve!(explicit)
            resized = getfield(cache.cacheval, slot)
            @test resized !== workspace
            @test (resized.m, resized.n) == (m2, n2)
            @test sol.retcode == sol_explicit.retcode == ReturnCode.Success
            @test sol.iters == sol_explicit.iters
            @test sol.u == sol_explicit.u
            cache.A = op(0.5, m2, n2)
            solve!(cache)
            @test getfield(cache.cacheval, slot) === resized
        end
    end
end

@testset "Default Krylov workspaces after the algorithm choice changes" begin
    n = 100
    b = ones(n)
    op(shift) = matrix_free_diagonal(collect(range(1.0, 2.0; length = n)) .+ shift, n, n)
    cache = init(LinearProblem(op(0.0), b))
    solve!(cache)
    gmres_workspace = cache.cacheval.KrylovJL_GMRES

    for (choice, alg) in (
            (:KrylovJL_LSMR, KrylovJL_LSMR()), (:KrylovJL_CRAIGMR, KrylovJL_CRAIGMR()),
            (:KrylovJL_GMRES, KrylovJL_GMRES()),
        )
        cache.alg = LinearSolve.DefaultLinearSolver(getproperty(LinearSolve.DefaultAlgorithmChoice, choice))
        workspace = nothing
        for shift in (0.5, 1.0)
            cache.A = op(shift)
            cache.u = zeros(n)
            sol = solve!(cache)
            expected = solve(LinearProblem(op(shift), b), alg)
            @test sol.retcode == expected.retcode == ReturnCode.Success
            @test sol.iters == expected.iters
            @test sol.u == expected.u
            isnothing(workspace) || @test getfield(cache.cacheval, choice) === workspace
            workspace = getfield(cache.cacheval, choice)
        end
    end
    @test cache.cacheval.KrylovJL_GMRES === gmres_workspace
end

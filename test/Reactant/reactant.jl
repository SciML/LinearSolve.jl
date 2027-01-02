using Enzyme: Enzyme, Const, Duplicated, Forward
using LinearAlgebra: Diagonal, NoPivot, UnitLowerTriangular, UnitUpperTriangular,
    issuccess, lu, norm
using LinearSolve
using Reactant
using Test

# XLA hands julia_callbacks device buffers on CUDA-capable backends, which
# Reactant only wraps when its CUDA extension is loaded; this env has no CUDA.jl.
Reactant.set_default_backend("cpu")

include("triangular_solution.jl")

function solve_once(A, b)
    return solve(LinearProblem(A, b)).u
end

A = Float32[4 1; 2 3]
b = Float32[1, 2]
expected = A \ b
A_reactant = Reactant.to_rarray(A)
b_reactant = Reactant.to_rarray(b)

sol = @jit solve(LinearProblem(A_reactant, b_reactant))
@test Array(sol.u) ≈ expected
@test Array(@jit solve_once(A_reactant, b_reactant)) ≈ expected
@testset "native LU/SVD and callback fallback" begin
    @test !occursin(
        "reactant_julia_callback", repr(@code_hlo solve_once(A_reactant, b_reactant))
    )
    lu_hlo = repr(@code_hlo solve(LinearProblem(A_reactant, b_reactant), LUFactorization()))
    @test !occursin("reactant_julia_callback", lu_hlo)
    lu_sol = @jit solve(LinearProblem(A_reactant, b_reactant), LUFactorization())
    @test lu_sol.alg isa LUFactorization
    @test lu_sol.retcode == ReturnCode.Success
    @test Array(lu_sol.u) ≈ expected

    for rhs in (b, Float64.(hcat(b, -b)))
        A_r = Reactant.to_rarray(eltype(rhs).(A))
        b_r = Reactant.to_rarray(rhs)
        svd_hlo = repr(@code_hlo solve(LinearProblem(A_r, b_r), SVDFactorization()))
        @test !occursin("reactant_julia_callback", svd_hlo)
        svd_sol = @jit solve(LinearProblem(A_r, b_r), SVDFactorization())
        @test svd_sol.alg isa SVDFactorization
        @test svd_sol.retcode == ReturnCode.Success
        @test Array(svd_sol.u) ≈ eltype(rhs).(A) \ rhs
    end

    qr_hlo = repr(@code_hlo solve(LinearProblem(A_reactant, b_reactant), QRFactorization()))
    @test occursin("reactant_julia_callback", qr_hlo)
    qr_sol = @jit solve(LinearProblem(A_reactant, b_reactant), QRFactorization())
    @test qr_sol.alg isa QRFactorization
    @test Array(qr_sol.u) ≈ expected
end

@testset "default LU preserves QR safety fallback" begin
    A_singular = Float32[1 1; 1 1]
    b_singular = Float32[1, 2]
    expected_singular = Float32[0.75, 0.75]

    lu_sol = solve(LinearProblem(A_singular, b_singular), LUFactorization())
    @test lu_sol.retcode == ReturnCode.Singular
    @test solve(LinearProblem(A_singular, b_singular)).u ≈ expected_singular

    A_singular_reactant = Reactant.to_rarray(A_singular)
    b_singular_reactant = Reactant.to_rarray(b_singular)
    lu_sol_reactant = @jit solve(
        LinearProblem(A_singular_reactant, b_singular_reactant), LUFactorization()
    )
    @test Array(lu_sol_reactant.u) == lu_sol.u

    sol_singular = @jit solve(
        LinearProblem(A_singular_reactant, b_singular_reactant)
    )
    @test Array(sol_singular.u) ≈ expected_singular
end

@testset "native rank-deficient least squares via SVD" begin
    A_tall = Reactant.to_rarray(ones(Float32, 3, 2))
    b_tall = Reactant.to_rarray(Float32[1, 2, 3])
    @test !occursin("reactant_julia_callback", repr(@code_hlo solve_once(A_tall, b_tall)))
    @test Array(@jit solve_once(A_tall, b_tall)) ≈ Float32[1, 1]
end

@testset "native unit-triangular division" begin
    # The stored diagonal and unused triangle must not enter the solve.
    for wrap in (UnitLowerTriangular, UnitUpperTriangular), rhs in (b, Float64.(hcat(b, -b)))
        data = eltype(rhs)[0 2; 3 0]
        xla_solve(A, b) = solve(LinearProblem(wrap(A), b), DirectLdiv!())
        inputs = (Reactant.to_rarray(data), Reactant.to_rarray(rhs))
        sol = @jit xla_solve(inputs...)
        @test sol.alg isa DirectLdiv!
        @test sol.retcode == ReturnCode.Success
        @test Array(sol.u) ≈ wrap(data) \ rhs
        hlo = repr(@code_hlo optimize = false xla_solve(inputs...))
        @test occursin("stablehlo.triangular_solve", hlo)
        @test !occursin("reactant_julia_callback", hlo)
    end
end

@testset "forward derivative with respect to the right-hand side" begin
    derivative(A, b, db) = only(
        Enzyme.autodiff(Forward, triangular_solution, Duplicated, Const(A), Duplicated(b, db))
    )
    db = Float32[1, 0]
    result = Array(@jit derivative(A_reactant, b_reactant, Reactant.to_rarray(db)))
    @test result ≈ UnitLowerTriangular(A) \ db
    @test result == Float32[1, -2]
end

@testset "unsupported unit-triangular request" begin
    other_alg(A, b) = solve(LinearProblem(UnitUpperTriangular(A), b), QRFactorization())
    @test_throws "Reactant cannot lower QRFactorization" @jit other_alg(A_reactant, b_reactant)
    with_guess(A, b) = solve(LinearProblem(UnitLowerTriangular(A), b; u0 = b), DirectLdiv!())
    @test_throws "default solve options" @jit with_guess(A_reactant, b_reactant)
    with_literal_matrix(b) = triangular_solution(Float32[0 2; 3 0], b)
    @test_throws "dense traced arrays" @jit with_literal_matrix(b_reactant)
    for T in (Int32, ComplexF32)
        operands = (Reactant.to_rarray(T.(A)), Reactant.to_rarray(T.(b)))
        @test_throws "matching Float32 or Float64" @jit triangular_solution(operands...)
    end
end

@testset "unsupported callback representation" begin
    wrapped(A, b) = solve(LinearProblem(Diagonal(A), b), LUFactorization())
    @test_throws "Julia callback requires dense traced buffers" @jit wrapped(b_reactant, b_reactant)
end

@testset "native SVD matches host LinearAlgebra.SVD rank cutoff" begin
    A_ill = Matrix(Diagonal(Float32[1, 2.0f0 * eps(Float32), 0.5f0]))
    b_ill = Float32[0, 1, 0]
    B_ill = hcat(b_ill, 2.0f0 .* b_ill)
    A_ill_r = Reactant.to_rarray(A_ill)
    b_ill_r = Reactant.to_rarray(b_ill)
    B_ill_r = Reactant.to_rarray(B_ill)
    host_ill = solve(LinearProblem(A_ill, b_ill), SVDFactorization()).u
    host_ill_B = solve(LinearProblem(A_ill, B_ill), SVDFactorization()).u
    for alg in (nothing, SVDFactorization())
        fn = alg === nothing ? solve_once : (A, b) -> solve(LinearProblem(A, b), alg).u
        u = Array(@jit fn(A_ill_r, b_ill_r))
        @test u ≈ host_ill
        @test norm(A_ill * u - b_ill) < 1.0f-5
        U = Array(@jit fn(A_ill_r, B_ill_r))
        @test U ≈ host_ill_B
        @test norm(A_ill * U - B_ill) < 1.0f-5
    end

    A_sub = Matrix(Diagonal(Float32[1, 0.5f0 * eps(Float32), 0.5f0]))
    b_sub = Float32[0, 1, 0]
    A_sub_r = Reactant.to_rarray(A_sub)
    b_sub_r = Reactant.to_rarray(b_sub)
    svd_fn(A, b) = solve(LinearProblem(A, b), SVDFactorization()).u
    @test Array(@jit svd_fn(A_sub_r, b_sub_r)) ≈ zeros(Float32, 3) atol = 1.0f-6
    @test Array(@jit solve_once(A_sub_r, b_sub_r)) ≈ solve(LinearProblem(A_sub, b_sub)).u

    A_ill64 = Matrix(Diagonal(Float64[1, 2 * eps(Float64), 0.5]))
    b_ill64 = Float64[0, 1, 0]
    A_ill64_r = Reactant.to_rarray(A_ill64)
    b_ill64_r = Reactant.to_rarray(b_ill64)
    host_ill64 = solve(LinearProblem(A_ill64, b_ill64), SVDFactorization()).u
    for alg in (nothing, SVDFactorization())
        fn = alg === nothing ? solve_once : (A, b) -> solve(LinearProblem(A, b), alg).u
        u64 = Array(@jit fn(A_ill64_r, b_ill64_r))
        @test u64 ≈ host_ill64
        @test norm(A_ill64 * u64 - b_ill64) < 1.0e-12
    end
end

@testset "unsupported LU/SVD options and shapes stay on callback or error" begin
    A_np = Reactant.to_rarray(Float32[0 1; 1 0])
    b_np = Reactant.to_rarray(Float32[1, 2])
    np_fn(A, b) = solve(LinearProblem(A, b), LUFactorization(; pivot = NoPivot())).u
    @test occursin("reactant_julia_callback", repr(@code_hlo np_fn(A_np, b_np)))
    @test Array(@jit np_fn(A_np, b_np)) == Float32[0, 0]

    rs_fn(A, b) = solve(LinearProblem(A, b), LUFactorization(; residualsafety = true)).u
    @test occursin("reactant_julia_callback", repr(@code_hlo rs_fn(A_reactant, b_reactant)))

    A_empty = Reactant.to_rarray(Float32[4 1 0; 2 3 0; 0 0 1])
    b_empty = Reactant.to_rarray(zeros(Float32, 3, 0))
    for fn in (solve_once, (A, b) -> solve(LinearProblem(A, b), SVDFactorization()).u)
        @test occursin("reactant_julia_callback", repr(@code_hlo fn(A_empty, b_empty)))
        res = Array(@jit fn(A_empty, b_empty))
        @test size(res) == (3, 0)
    end

    A_tall = Reactant.to_rarray(ones(Float32, 3, 2))
    b_tall = Reactant.to_rarray(Float32[1, 2, 3])
    rect_lu(A, b) = solve(LinearProblem(A, b), LUFactorization()).u
    @test_throws Exception @jit rect_lu(A_tall, b_tall)
end

@testset "nonfinite input returns zero failure vector" begin
    A_nf = Reactant.to_rarray(Float32[1 NaN; 2 3])
    b_nf = Reactant.to_rarray(Float32[1, 2])
    for alg in (nothing, LUFactorization(), SVDFactorization())
        fn = alg === nothing ? solve_once : (A, b) -> solve(LinearProblem(A, b), alg).u
        @test Array(@jit fn(A_nf, b_nf)) == Float32[0, 0]
    end
end

@testset "default square solve lazily guards SVD fallback" begin
    hlo = repr(@code_hlo optimize = false solve_once(A_reactant, b_reactant))
    @test occursin("stablehlo.if", hlo)
    @test !occursin("reactant_julia_callback", hlo)
end

@testset "forward derivative w.r.t. b for native LU/SVD" begin
    db = Float32[1, 0]
    dbr = Reactant.to_rarray(db)
    for fn in (
            solve_once,
            (A, b) -> solve(LinearProblem(A, b), LUFactorization()).u,
            (A, b) -> solve(LinearProblem(A, b), SVDFactorization()).u,
        )
        deriv(A, b, db) = only(
            Enzyme.autodiff(Forward, fn, Duplicated, Const(A), Duplicated(b, db))
        )
        @test Array(@jit deriv(A_reactant, b_reactant, dbr)) ≈ A \ db
    end
end


@testset "tiny-pivot and rank-deficient square solves match backward accuracy" begin
    A_tiny = Float32[-12 18 -3; 0 0 -9; -8 prevfloat(12.0f0) -5]
    b_tiny = Float32[18, -18, 6]
    B_tiny = hcat(b_tiny, 2.0f0 .* b_tiny)
    A_tiny_r = Reactant.to_rarray(A_tiny)
    b_tiny_r = Reactant.to_rarray(b_tiny)
    B_tiny_r = Reactant.to_rarray(B_tiny)
    for fn in (solve_once, (A, b) -> solve(LinearProblem(A, b), LUFactorization()).u)
        u = Array(@jit fn(A_tiny_r, b_tiny_r))
        @test all(isfinite, u)
        @test norm(A_tiny * u - b_tiny) < 1.0f-4
        U = Array(@jit fn(A_tiny_r, B_tiny_r))
        @test all(isfinite, U)
        @test norm(A_tiny * U - B_tiny) < 1.0f-4
    end

    A_exact = Float32[-12 18 -3; 0 0 -9; -8 12 -5]
    A_exact_r = Reactant.to_rarray(A_exact)
    u_def = Array(@jit solve_once(A_exact_r, b_tiny_r))
    @test all(isfinite, u_def)
    @test norm(A_exact * u_def - b_tiny) < 1.0f-4
    lu_fn(A, b) = solve(LinearProblem(A, b), LUFactorization()).u
    u_lu = Array(@jit lu_fn(A_exact_r, b_tiny_r))
    if issuccess(lu(A_exact; check = false))
        @test all(isfinite, u_lu)
        @test norm(A_exact * u_lu - b_tiny) < 1.0f-4
    else
        @test u_lu == zeros(Float32, 3)
    end

    for scale in (1.0f-20, 1.0f20)
        A_sc_r = Reactant.to_rarray(scale .* A_tiny)
        b_sc_r = Reactant.to_rarray(scale .* b_tiny)
        B_sc_r = Reactant.to_rarray(scale .* B_tiny)
        for fn in (solve_once, lu_fn)
            u_sc = Array(@jit fn(A_sc_r, b_sc_r))
            @test all(isfinite, u_sc)
            @test maximum(abs, A_tiny * u_sc - b_tiny) < 1.0f-4
            U_sc = Array(@jit fn(A_sc_r, B_sc_r))
            @test all(isfinite, U_sc)
            @test maximum(abs, A_tiny * U_sc - B_tiny) < 1.0f-4
        end
    end
end

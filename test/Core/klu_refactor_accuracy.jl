using LinearSolve, LinearAlgebra, SparseArrays, Test
using SciMLOperators: MatrixOperator

@testset "KLU refactorization refreshes unstable pivots" begin
    for T in (Float64, ComplexF64), Ti in unique((Int32, Int))
        A = SparseMatrixCSC{T, Ti}(sparse(T[1 1; 1 2]))
        expected = T[1, 2]
        cache = init(LinearProblem(A, A * expected), KLUFactorization())
        @test solve!(cache).u ≈ expected
        for pivot in (1.0e-10, 1.0e-16, 1.0e-20, 0.0, 1.0)
            A = SparseMatrixCSC{T, Ti}(sparse(T[1 1; 1 2]))
            A[1, 1] = pivot
            cache.A = A
            cache.b = A * expected
            solution = solve!(cache)
            @test SciMLBase.successful_retcode(solution)
            @test solution.u ≈ expected rtol = 1.0e-12 atol = 1.0e-12
            @test A * solution.u ≈ cache.b rtol = 1.0e-12 atol = 1.0e-12
        end
    end
end

struct NonCSCMatrix{T} <: SparseArrays.AbstractSparseMatrix{T, Int}
    data::SparseMatrixCSC{T, Int}
end

Base.size(A::NonCSCMatrix) = size(A.data)
Base.getindex(A::NonCSCMatrix, i::Int, j::Int) = A.data[i, j]
SparseArrays.nonzeros(A::NonCSCMatrix) = nonzeros(A.data)

struct ForwardingCSCMatrix{T, Ti, A <: SparseArrays.AbstractSparseMatrixCSC{T, Ti}} <: SparseArrays.AbstractSparseMatrix{T, Ti}
    data::A
end

Base.size(A::ForwardingCSCMatrix) = size(A.data)
Base.getindex(A::ForwardingCSCMatrix, i::Int, j::Int) = A.data[i, j]
SparseArrays.getcolptr(A::ForwardingCSCMatrix) = SparseArrays.getcolptr(A.data)
SparseArrays.rowvals(A::ForwardingCSCMatrix) = SparseArrays.rowvals(A.data)
SparseArrays.nonzeros(A::ForwardingCSCMatrix) = SparseArrays.nonzeros(A.data)

function _klu_warm_solve_allocs(cache)
    solve!(cache)
    return @allocated solve!(cache)
end

@testset "KLU solve inputs and outputs" begin
    @testset "KLU solves into padded matrix views" begin
        expected = [2.0 4.0; -1.0 -2.0]
        for T in (Float32, Float64)
            A = sparse(T[3 1; 2 5])
            B = T[5 10; -1 -2]
            parent = fill(-99.0, 3, 2)
            u0 = view(parent, 1:2, :)
            sol = solve(LinearProblem(A, B; u0), KLUFactorization())
            @test SciMLBase.successful_retcode(sol)
            @test sol.u === u0
            @test sol.u ≈ expected
            @test parent[3, :] == [-99.0, -99.0]
        end
    end

    @testset "KLU solves into a strided vector view" begin
        A = sparse([3.0 1.0; 2.0 5.0])
        b = [5.0, -1.0]
        expected = [2.0, -1.0]
        storage = fill(-99.0, 4)
        u0 = view(storage, 1:2:3)
        sol = solve(LinearProblem(A, b; u0), KLUFactorization())
        @test SciMLBase.successful_retcode(sol)
        @test sol.u === u0
        @test sol.u ≈ expected
        @test storage[2:2:4] == [-99.0, -99.0]
    end

    @testset "KLU requires CSC storage" begin
        for T in (Float32, Float64, ComplexF32)
            A = sparse(T[3 1; 2 5])
            b = T[5, -1]
            @test_throws ArgumentError init(LinearProblem(NonCSCMatrix(A), b), KLUFactorization())
            sol = solve(LinearProblem(MatrixOperator(A), b), KLUFactorization())
            @test SciMLBase.successful_retcode(sol)
            @test sol.u ≈ T[2, -1]
        end

        @test_throws ArgumentError init(
            LinearProblem(ForwardingCSCMatrix(sparse(Float32[2 0; 0 4])), Float32[6, 12]),
            KLUFactorization()
        )

        for storage in (identity, SparseArrays.fixed)
            @testset "$storage, $T, reuse_symbolic=$reuse_symbolic" for T in (Float64, ComplexF64), reuse_symbolic in (true, false)
                A = ForwardingCSCMatrix(storage(sparse(T[2 0; 0 4])))
                b = T[6, 12]
                expected = T[3, 3]
                for operator in (A, MatrixOperator(A))
                    sol = solve(LinearProblem(operator, b), KLUFactorization(; reuse_symbolic))
                    @test SciMLBase.successful_retcode(sol)
                    @test sol.u ≈ expected
                end
            end
        end

        cache = init(
            LinearProblem(ForwardingCSCMatrix(sparse([2.0 0.0; 0.0 4.0])), [6.0, 12.0]),
            KLUFactorization(; reuse_symbolic = true)
        )
        @test SciMLBase.successful_retcode(solve!(cache))
        cache.A = ForwardingCSCMatrix(sparse([4.0 0.0; 0.0 8.0]))
        sol_refactor = solve!(cache)
        @test SciMLBase.successful_retcode(sol_refactor)
        @test sol_refactor.u ≈ [1.5, 1.5]
    end

    @testset "KLU rejects mismatched RHS and destination dimensions" begin
        A = sparse([2.0 0.0; 0.0 4.0])
        b = [6.0, 12.0]
        storage = fill(-99.0, 6)
        u0 = view(storage, 1:2:5)
        @test_throws DimensionMismatch solve(LinearProblem(A, b; u0), KLUFactorization())
        @test storage == fill(-99.0, 6)

        for T in (Float32, Float64)
            AT = sparse(T[2 0; 0 4])
            bT = ones(T, 2, 1)
            u_extra = fill(T(-99), 2, 2)
            @test_throws DimensionMismatch solve(
                LinearProblem(AT, bT; u0 = u_extra), KLUFactorization()
            )
            @test u_extra == fill(T(-99), 2, 2)
        end

        A32 = sparse(Float32[2 0; 0 4])
        cache = init(LinearProblem(A32, Float32[6 20; 12 24]), KLUFactorization())
        sol1 = solve!(cache)
        @test SciMLBase.successful_retcode(sol1)
        @test sol1.u ≈ Float32[3 10; 3 6]

        prev_u = copy(cache.u)
        cache.b = ones(Float32, 2, 1)
        @test_throws DimensionMismatch solve!(cache)
        @test cache.u == prev_u

        cache.u = zeros(Float32, 2, 1)
        sol2 = solve!(cache)
        @test SciMLBase.successful_retcode(sol2)
        @test size(sol2.u) == (2, 1)
        @test sol2.u ≈ Float32[0.5; 0.25;;]

        cache.b = ones(Float32, 3, 1)
        cache.u = fill(Float32(-99), 3, 1)
        @test_throws DimensionMismatch solve!(cache)
        @test cache.u == fill(Float32(-99), 3, 1)
    end

    @testset "KLU warm solve allocations" begin
        A = sparse([2.0 0.0; 0.0 4.0])
        cache_vec = init(LinearProblem(A, [6.0, 12.0]), KLUFactorization())
        @test _klu_warm_solve_allocs(cache_vec) == 0
        @test cache_vec.u ≈ [3.0, 3.0]

        cache_mat = init(LinearProblem(A, [6.0 20.0; 12.0 24.0]), KLUFactorization())
        @test _klu_warm_solve_allocs(cache_mat) == 0
        @test cache_mat.u ≈ [3.0 10.0; 3.0 6.0]

        parent_u = fill(-99.0, 3, 1)
        u0 = view(parent_u, 1:2, :)
        cache_pad = init(LinearProblem(A, [6.0; 12.0;;]; u0), KLUFactorization())
        @test _klu_warm_solve_allocs(cache_pad) == 0
        @test cache_pad.u === u0
        @test cache_pad.u ≈ [3.0; 3.0;;]
        @test parent_u[3, 1] == -99.0

        n_t = 512
        k_t = 16
        A_t = spdiagm(0 => fill(2.0, n_t))
        B_t = transpose(fill(4.0, k_t, n_t))
        cache_t = init(
            LinearProblem(A_t, B_t), KLUFactorization();
            alias = LinearAliasSpecifier(alias_b = true)
        )
        @test cache_t.b === B_t
        @test _klu_warm_solve_allocs(cache_t) == 0
        @test SciMLBase.successful_retcode(solve!(cache_t))
        @test all(==(2.0), cache_t.u)

        n_g = 512
        k_g = 8
        A_g = spdiagm(0 => fill(2.0, n_g))
        parent_g = reshape(Float64.(1:(n_g * k_g)), n_g, k_g)
        perm_g = collect(n_g:-1:1)
        B_g = view(parent_g, perm_g, :)
        expected_g = Matrix(B_g) ./ 2
        cache_g = init(
            LinearProblem(A_g, B_g), KLUFactorization();
            alias = LinearAliasSpecifier(alias_b = true)
        )
        @test cache_g.b === B_g
        alloc_g = _klu_warm_solve_allocs(cache_g)
        @test alloc_g < (n_g * k_g * sizeof(Float64)) ÷ 2
        @test cache_g.u == expected_g

        parent_v = Float64.(1:n_g)
        B_v = view(parent_v, perm_g)
        cache_v = init(
            LinearProblem(A_g, B_v), KLUFactorization();
            alias = LinearAliasSpecifier(alias_b = true)
        )
        alloc_v = _klu_warm_solve_allocs(cache_v)
        @test alloc_v < (n_g * sizeof(Float64)) ÷ 2
        @test cache_v.u == B_v ./ 2
    end

    @testset "KLU solves complex systems with real right-hand sides" begin
        A = sparse(ComplexF32[im 0; 0 1])
        b = Float32[1, 2]
        expected = ComplexF32[-im, 2]
        for operator in (A, MatrixOperator(A))
            sol = solve(LinearProblem(operator, b), KLUFactorization())
            @test SciMLBase.successful_retcode(sol)
            @test eltype(sol.u) === ComplexF32
            @test sol.u ≈ expected
        end

        batched = solve(LinearProblem(A, hcat(b, 2b)), KLUFactorization())
        @test SciMLBase.successful_retcode(batched)
        @test eltype(batched.u) === ComplexF32
        @test batched.u ≈ hcat(expected, 2expected)

        u0 = zeros(ComplexF64, 2)
        explicit = solve(LinearProblem(A, b; u0), KLUFactorization())
        @test SciMLBase.successful_retcode(explicit)
        @test explicit.u === u0
        @test explicit.u ≈ expected
    end
end

@testset "KLU refactorization detects a zero pivot with a stored zero" begin
    for T in (Float64, ComplexF64), Ti in unique((Int32, Int))
        A = SparseMatrixCSC{T, Ti}(spdiagm(0 => T[1, 2]))
        b = T[4, 6]
        cache = init(LinearProblem(A, b), KLUFactorization())
        @test solve!(cache).retcode === ReturnCode.Success

        singular = copy(A)
        nonzeros(singular)[2] = zero(T)
        cache.A = singular
        @test solve!(cache).retcode === ReturnCode.Singular
        @test solve!(cache).retcode === ReturnCode.Singular

        cache.A = copy(A)
        @test solve!(cache).retcode === ReturnCode.Success
        @test solve!(cache).u ≈ T[4, 3]
    end
end

@testset "KLU diagnoses a singular multi-row block" begin
    for T in (Float64, ComplexF64), Ti in unique((Int32, Int))
        A = SparseMatrixCSC{T, Ti}(sparse(T[2 1; 1 4]))
        singular = SparseMatrixCSC{T, Ti}(sparse(ones(T, 2, 2)))
        b = T[3, 5]
        alg = KLUFactorization()
        @test solve(LinearProblem(copy(singular), copy(b)), alg).retcode === ReturnCode.Singular

        cache = init(LinearProblem(copy(A), copy(b)), alg)
        @test solve!(cache).retcode === ReturnCode.Success
        cache.A = singular
        @test solve!(cache).retcode === ReturnCode.Singular
        @test solve!(cache).retcode === ReturnCode.Singular

        cache.A = copy(A)
        sol = solve!(cache)
        @test sol.retcode === ReturnCode.Success
        @test sol.u ≈ ones(T, 2)
        cache.b = T[NaN, 5]
        @test solve!(cache).retcode === ReturnCode.Failure
    end
end

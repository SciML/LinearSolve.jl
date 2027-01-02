using LinearSolve
using LinearAlgebra
using SparseArrays
using SciMLOperators: MatrixOperator, FunctionOperator, WOperator
using Random
using ForwardDiff
using Test

# Independent dense reference ILU(0) computing exact L (unit lower) and U (upper)
# restricted to pattern(A) so expected values never come from LinearSolve.ilu0.
function dense_ilu0_ref(A::SparseMatrixCSC{T}) where {T}
    n = size(A, 1)
    M = Matrix{float(T)}(A)
    in_pat = falses(n, n)
    for j in 1:n
        for p in nzrange(A, j)
            in_pat[rowvals(A)[p], j] = true
        end
    end
    for j in 1:n
        for k in 1:(j - 1)
            in_pat[k, j] || continue
            ukj = M[k, j]
            for i in (k + 1):n
                if in_pat[i, j] && in_pat[i, k]
                    M[i, j] -= M[i, k] * ukj
                end
            end
        end
        ujj = M[j, j]
        for i in (j + 1):n
            in_pat[i, j] || continue
            M[i, j] /= ujj
        end
    end
    L = Matrix{float(T)}(I, n, n)
    U = zeros(float(T), n, n)
    for j in 1:n, i in 1:n
        in_pat[i, j] || continue
        if i > j
            L[i, j] = M[i, j]
        else
            U[i, j] = M[i, j]
        end
    end
    return L, U, in_pat
end

function extract_lu(P::ILU0Preconditioner{Tv}) where {Tv}
    n = P.n
    L = Matrix{Tv}(I, n, n)
    U = zeros(Tv, n, n)
    for j in 1:n
        for p in P.l_colptr[j]:(P.l_colptr[j + 1] - 1)
            L[P.l_rowval[p], j] = P.l_nzval[p]
        end
        U[j, j] = inv(P.inv_diag[j])
        for p in P.u_colptr[j]:(P.u_colptr[j + 1] - 1)
            U[P.u_rowval[p], j] = P.u_nzval[p]
        end
    end
    return L, U
end

function test_2d_5pt(nx::Int, ny::Int = nx; T = Float64)
    n = nx * ny
    Is = Int[]
    Js = Int[]
    Vs = T[]
    idx(i, j) = (j - 1) * nx + i
    for j in 1:ny, i in 1:nx
        c = idx(i, j)
        push!(Is, c); push!(Js, c); push!(Vs, T(4))
        i > 1 && (push!(Is, c); push!(Js, idx(i - 1, j)); push!(Vs, T(-1)))
        i < nx && (push!(Is, c); push!(Js, idx(i + 1, j)); push!(Vs, T(-1)))
        j > 1 && (push!(Is, c); push!(Js, idx(i, j - 1)); push!(Vs, T(-1)))
        j < ny && (push!(Is, c); push!(Js, idx(i, j + 1)); push!(Vs, T(-1)))
    end
    return sparse(Is, Js, Vs, n, n)
end

function test_2d_9pt(nx::Int, ny::Int = nx; T = Float64)
    n = nx * ny
    Is = Int[]
    Js = Int[]
    Vs = T[]
    idx(i, j) = (j - 1) * nx + i
    for j in 1:ny, i in 1:nx
        c = idx(i, j)
        push!(Is, c); push!(Js, c); push!(Vs, T(20))
        for dj in -1:1, di in -1:1
            (di == 0 && dj == 0) && continue
            ii, jj = i + di, j + dj
            if 1 <= ii <= nx && 1 <= jj <= ny
                val = (di == 0 || dj == 0) ? T(-4) : T(-1)
                push!(Is, c); push!(Js, idx(ii, jj)); push!(Vs, val)
            end
        end
    end
    return sparse(Is, Js, Vs, n, n)
end

function test_3d_7pt(nx::Int; T = Float64)
    n = nx^3
    Is = Int[]
    Js = Int[]
    Vs = T[]
    idx(i, j, k) = (k - 1) * nx * nx + (j - 1) * nx + i
    for k in 1:nx, j in 1:nx, i in 1:nx
        c = idx(i, j, k)
        push!(Is, c); push!(Js, c); push!(Vs, T(6))
        i > 1 && (push!(Is, c); push!(Js, idx(i - 1, j, k)); push!(Vs, T(-1)))
        i < nx && (push!(Is, c); push!(Js, idx(i + 1, j, k)); push!(Vs, T(-1)))
        j > 1 && (push!(Is, c); push!(Js, idx(i, j - 1, k)); push!(Vs, T(-1)))
        j < nx && (push!(Is, c); push!(Js, idx(i, j + 1, k)); push!(Vs, T(-1)))
        k > 1 && (push!(Is, c); push!(Js, idx(i, j, k - 1)); push!(Vs, T(-1)))
        k < nx && (push!(Is, c); push!(Js, idx(i, j, k + 1)); push!(Vs, T(-1)))
    end
    return sparse(Is, Js, Vs, n, n)
end

function test_advdiff_2d(nx::Int; peclet = 10.0)
    n = nx * nx
    h = 1.0 / (nx + 1)
    α = peclet * h
    Is = Int[]
    Js = Int[]
    Vs = Float64[]
    idx(i, j) = (j - 1) * nx + i
    for j in 1:nx, i in 1:nx
        c = idx(i, j)
        push!(Is, c); push!(Js, c); push!(Vs, 4.0 + 2.0 * α)
        i > 1 && (push!(Is, c); push!(Js, idx(i - 1, j)); push!(Vs, -1.0 - α))
        i < nx && (push!(Is, c); push!(Js, idx(i + 1, j)); push!(Vs, -1.0))
        j > 1 && (push!(Is, c); push!(Js, idx(i, j - 1)); push!(Vs, -1.0 - α))
        j < nx && (push!(Is, c); push!(Js, idx(i, j + 1)); push!(Vs, -1.0))
    end
    return sparse(Is, Js, Vs, n, n)
end

function test_bcr_like(n::Int; nhubs::Int = 5, seed::Int = 7)
    rng = MersenneTwister(seed)
    Is = Int[]
    Js = Int[]
    Vs = Float64[]
    for i in 1:n
        push!(Is, i); push!(Js, i); push!(Vs, -100.0 - 10.0^(rand(rng) * 4 - 2))
        i < n && (push!(Is, i + 1); push!(Js, i); push!(Vs, 10.0^(rand(rng) * 2 - 1)))
        i > 1 && rand(rng) < 0.7 && (push!(Is, i - 1); push!(Js, i); push!(Vs, 10.0^(rand(rng) * 2 - 1)))
        for _ in 1:2
            j = rand(rng, 1:n)
            j != i && (push!(Is, j); push!(Js, i); push!(Vs, rand(rng)))
        end
    end
    for h in randperm(rng, n)[1:nhubs]
        for k in randperm(rng, n)[1:min(25, n)]
            k == h && continue
            push!(Is, h); push!(Js, k); push!(Vs, rand(rng))
            push!(Is, k); push!(Js, h); push!(Vs, rand(rng))
        end
    end
    return sparse(Is, Js, Vs, n, n)
end

function make_unsorted_copy(A::SparseMatrixCSC, rng)
    n = size(A, 1)
    colptr = copy(A.colptr)
    rowval = copy(rowvals(A))
    nzval = copy(nonzeros(A))
    for j in 1:n
        r = nzrange(A, j)
        if length(r) > 1
            perm = randperm(rng, length(r))
            rowval[r] = rowval[r][perm]
            nzval[r] = nzval[r][perm]
        end
    end
    return SparseMatrixCSC(n, n, colptr, rowval, nzval)
end

function sparse_with_stored_zeros(M::AbstractMatrix)
    Is = Int[]
    Js = Int[]
    Vs = eltype(M)[]
    for j in axes(M, 2), i in axes(M, 1)
        push!(Is, i)
        push!(Js, j)
        push!(Vs, M[i, j])
    end
    return sparse(Is, Js, Vs, size(M, 1), size(M, 2))
end

mutable struct NestedApplyVector{T, F} <: AbstractVector{T}
    data::Vector{T}
    armed::Bool
    trigger::F
end
Base.size(v::NestedApplyVector) = (length(v.data),)
Base.getindex(v::NestedApplyVector, i::Integer) = v.data[i]
function Base.setindex!(v::NestedApplyVector, x, i::Integer)
    if v.armed
        v.armed = false
        v.trigger()
    end
    v.data[i] = x
    return x
end

function alloc_ilu0!(P, A)
    ilu0!(P, A)
    return @allocated ilu0!(P, A)
end

function alloc_ldiv!(y, P, x)
    ldiv!(y, P, x)
    return @allocated ldiv!(y, P, x)
end

function alloc_precs!(precs, A)
    precs(A, nothing)
    return @allocated precs(A, nothing)
end

@testset "ILU(0) Preconditioner" begin
    @testset "Exactness vs independent dense reference" begin
        cases = [
            ("1D tridiag", spdiagm(-1 => fill(-1.0, 29), 0 => fill(4.0, 30), 1 => fill(-1.0, 29))),
            ("2D 5-pt", test_2d_5pt(8)),
            ("2D 9-pt", test_2d_9pt(8)),
            ("3D 7-pt", test_3d_7pt(4)),
            ("AdvDiff 2D", test_advdiff_2d(8; peclet = 15.0)),
            ("BCR-like", test_bcr_like(80; nhubs = 5, seed = 11)),
        ]
        rng = MersenneTwister(1234)
        for (name, A) in cases
            @testset "$name" begin
                P = ilu0(A)
                @test issuccess(P)
                @test size(P) == size(A)
                @test size(P, 1) == size(A, 1)
                @test size(P, 2) == size(A, 2)
                @test size(P, 3) == 1
                @test_throws BoundsError size(P, 0)
                @test eltype(P) === Float64
                @test eltype(typeof(P)) === Float64
                @test nnz(P) == nnz(A)

                Lref, Uref, in_pat = dense_ilu0_ref(A)
                L, U = extract_lu(P)
                @test L ≈ Lref rtol = 1.0e-12 atol = 1.0e-12
                @test U ≈ Uref rtol = 1.0e-12 atol = 1.0e-12

                # (L * U)[i, j] == A[i, j] on pattern(A)
                LU = L * U
                Ad = Matrix(A)
                for j in axes(A, 2), i in axes(A, 1)
                    if in_pat[i, j]
                        @test LU[i, j] ≈ Ad[i, j] rtol = 1.0e-12 atol = 1.0e-12
                    end
                end

                # ldiv! matches independent dense triangular solves
                b = randn(rng, size(A, 1))
                y_ref = UpperTriangular(Uref) \ (UnitLowerTriangular(Lref) \ b)
                y = similar(b)
                @test ldiv!(y, P, b) === y
                @test y ≈ y_ref rtol = 1.0e-12 atol = 1.0e-12
                @test alloc_ldiv!(y, P, b) == 0

                # Aliasing safety (y === x) and 2-arg ldiv! / backslash
                y_alias = copy(b)
                @test ldiv!(y_alias, P, y_alias) === y_alias
                @test y_alias ≈ y_ref rtol = 1.0e-12 atol = 1.0e-12
                @test alloc_ldiv!(y_alias, P, y_alias) == 0

                y2 = copy(b)
                @test ldiv!(P, y2) === y2
                @test y2 ≈ y_ref rtol = 1.0e-12 atol = 1.0e-12
                @test (P \ b) ≈ y_ref rtol = 1.0e-12 atol = 1.0e-12

                # Batched RHS
                B = randn(rng, size(A, 1), 3)
                Y_ref = UpperTriangular(Uref) \ (UnitLowerTriangular(Lref) \ B)
                Y = similar(B)
                @test ldiv!(Y, P, B) === Y
                @test Y ≈ Y_ref rtol = 1.0e-12 atol = 1.0e-12
                Y2 = copy(B)
                @test ldiv!(P, Y2) === Y2
                @test Y2 ≈ Y_ref rtol = 1.0e-12 atol = 1.0e-12
                @test (P \ B) ≈ Y_ref rtol = 1.0e-12 atol = 1.0e-12
            end
        end
    end

    @testset "Element and index types" begin
        rng = MersenneTwister(42)
        for T in (Float32, Float64, ComplexF32, ComplexF64, BigFloat, Complex{BigFloat})
            A = if T <: Complex
                spdiagm(
                    -1 => fill(T(-1 + 0.2im), 11),
                    0 => fill(T(4 - 0.5im), 12),
                    1 => fill(T(-1 - 0.1im), 11),
                )
            else
                test_2d_5pt(4; T)
            end
            P = ilu0(A)
            @test issuccess(P)
            @test eltype(P) === T
            Lref, Uref, _ = dense_ilu0_ref(A)
            b = T <: Complex ? T.(randn(rng, size(A, 1)) .+ im .* randn(rng, size(A, 1))) :
                T.(randn(rng, size(A, 1)))
            y_ref = UpperTriangular(Uref) \ (UnitLowerTriangular(Lref) \ b)
            tol = real(T) === Float32 ? 1.0f-5 : real(T) === Float64 ? 1.0e-12 : BigFloat(1.0e-60)
            @test (P \ b) ≈ y_ref rtol = tol atol = tol
        end

        # Integer values promote via float; Int32 indices are preserved
        A_int = spdiagm(-1 => fill(-1, 5), 0 => fill(4, 6), 1 => fill(-1, 5))
        P_int = ilu0(A_int)
        @test eltype(P_int) === Float64
        @test issuccess(P_int)

        A_i32 = SparseMatrixCSC{Float64, Int32}(test_2d_5pt(5))
        P_i32 = ilu0(A_i32)
        @test P_i32 isa ILU0Preconditioner{Float64, Int32}
        @test issuccess(P_i32)
        @test alloc_ilu0!(P_i32, A_i32) == 0
        b = ones(size(A_i32, 1))
        @test (P_i32 \ b) ≈ (ilu0(test_2d_5pt(5)) \ b)
    end

    @testset "Unsorted CSC columns" begin
        rng = MersenneTwister(99)
        A = test_2d_9pt(6)
        Au = make_unsorted_copy(A, rng)
        Au_orig_row = copy(rowvals(Au))
        Au_orig_val = copy(nonzeros(Au))

        P_sorted = ilu0(A)
        P_unsorted = ilu0(Au)
        @test issuccess(P_unsorted)
        @test !P_unsorted.src_sorted
        @test rowvals(Au) == Au_orig_row
        @test nonzeros(Au) == Au_orig_val

        b = randn(rng, size(A, 1))
        @test (P_unsorted \ b) ≈ (P_sorted \ b) rtol = 1.0e-12 atol = 1.0e-12

        # Warm unsorted refactorization is zero-allocation and tracks new values
        Au2 = SparseMatrixCSC(Au.m, Au.n, copy(Au.colptr), copy(rowvals(Au)), 2.5 .* nonzeros(Au))
        @test alloc_ilu0!(P_unsorted, Au2) == 0
        @test (P_unsorted \ b) ≈ (ilu0(Au2) \ b) rtol = 1.0e-12 atol = 1.0e-12

        # Matching preserves every stored entry for unsorted columns on the
        # breakdown and recovery path.
        A_match_unsorted = SparseMatrixCSC(
            2, 2, [1, 3, 5], [2, 1, 2, 1], [1.0, 2.0, 2.0, 1.0]
        )
        P_match_unsorted = ilu0(A_match_unsorted; matching_fallback = true)
        @test issuccess(P_match_unsorted)
        nz_unsorted = nonzeros(A_match_unsorted)
        healthy_unsorted = copy(nz_unsorted)
        nz_unsorted .= [1.0, 0.0, 2.0, 1.0]
        ilu0!(P_match_unsorted, A_match_unsorted; check = false)
        @test issuccess(P_match_unsorted)
        @test P_match_unsorted.match.active
        @test (P_match_unsorted \ [3.0, 4.0]) ≈ [-2.0, 3.0] rtol = 1.0e-12 atol = 1.0e-12
        nz_unsorted .= healthy_unsorted
        ilu0!(P_match_unsorted, A_match_unsorted)
        @test issuccess(P_match_unsorted)
        fresh_unsorted = ilu0(A_match_unsorted; matching_fallback = true)
        @test (P_match_unsorted \ b[1:2]) ≈ (fresh_unsorted \ b[1:2]) rtol = 1.0e-12 atol = 1.0e-12
        @test alloc_ilu0!(P_match_unsorted, A_match_unsorted) == 0
    end

    @testset "Edge cases and schedule-cap fallback" begin
        # 0x0 and 1x1
        A0 = spzeros(0, 0)
        P0 = ilu0(A0)
        @test issuccess(P0)
        @test size(P0) == (0, 0)
        @test nnz(P0) == 0
        @test ldiv!(Float64[], P0, Float64[]) == Float64[]

        A1 = sparse([1], [1], [4.0], 1, 1)
        P1 = ilu0(A1)
        @test issuccess(P1)
        @test (P1 \ [8.0]) ≈ [2.0]
        @test alloc_ilu0!(P1, A1) == 0

        # Non-square error
        @test_throws DimensionMismatch ilu0(sprand(4, 5, 0.5))
        # ldiv! dimension mismatch
        @test_throws DimensionMismatch ldiv!(zeros(3), P1, zeros(1))
        @test_throws DimensionMismatch ldiv!(zeros(1), P1, zeros(3))

        # Pattern mismatch on ilu0! throws instead of silently reusing stale analysis
        A_pat1 = test_2d_5pt(4)
        A_pat2 = test_2d_9pt(4)
        P_pat = ilu0(A_pat1)
        @test_throws ArgumentError ilu0!(P_pat, A_pat2)

        # Dense hub triggering schedule-cap fallback to dense accumulator `w`
        n = 60
        A_dense = sparse(Matrix{Float64}(100.0 * I, n, n) .+ 0.1)
        P_hub = ilu0(A_dense)
        @test !P_hub.use_schedule
        @test issuccess(P_hub)
        Lref, Uref, _ = dense_ilu0_ref(A_dense)
        b = ones(n)
        @test (P_hub \ b) ≈ (UpperTriangular(Uref) \ (UnitLowerTriangular(Lref) \ b)) rtol = 1.0e-12
        @test alloc_ilu0!(P_hub, A_dense) == 0
        @test alloc_ldiv!(similar(b), P_hub, b) == 0
    end

    @testset "Warm refactorization and recovery after breakdown" begin
        rng = MersenneTwister(314)
        A1 = test_2d_5pt(10)
        A2 = copy(A1)
        nonzeros(A2) .*= (1.0 .+ 0.2 .* rand(rng, nnz(A1)))
        b = randn(rng, size(A1, 1))

        P = ilu0(A1)
        @test alloc_ilu0!(P, A2) == 0
        @test (P \ b) ≈ (ilu0(A2) \ b) rtol = 1.0e-12 atol = 1.0e-12

        # Missing diagonal (unshifted): strict scalar breakdown remains the default
        A_nodiag = sparse([1, 2, 1], [2, 1, 1], [1.0, 1.0, 2.0], 2, 2)
        P_nd_default = ilu0(A_nodiag)
        @test !issuccess(P_nd_default)
        @test (P_nd_default \ [3.0, 4.0]) == [3.0, 4.0]
        @test_throws ZeroPivotException ilu0(A_nodiag; check = true)
        P_nd = ilu0(A_nodiag; matching_fallback = true)
        @test issuccess(P_nd)
        @test P_nd.match.active
        @test (P_nd \ [3.0, 4.0]) ≈ [4.0, -5.0] rtol = 1.0e-12
        @test issuccess(ilu0(A_nodiag; check = true, matching_fallback = true))
        P_nd_off = ilu0(A_nodiag; matching_fallback = false)
        @test !issuccess(P_nd_off)
        @test (P_nd_off \ [3.0, 4.0]) == [3.0, 4.0]
        @test_throws ZeroPivotException ilu0(A_nodiag; check = true, matching_fallback = false)

        # Direct zero pivot and elimination-induced zero pivot
        A_z1 = sparse([1, 2, 1, 2], [1, 1, 2, 2], [0.0, 1.0, 1.0, 2.0], 2, 2)
        P_z1_default = ilu0(A_z1)
        @test !issuccess(P_z1_default)
        @test (P_z1_default \ [1.0, 2.0]) == [1.0, 2.0]
        @test_throws ZeroPivotException ilu0(A_z1; check = true)
        P_z1 = ilu0(A_z1; matching_fallback = true)
        @test issuccess(P_z1)
        @test P_z1.match.active
        @test (P_z1 \ [1.0, 2.0]) ≈ [0.0, 1.0] rtol = 1.0e-12
        @test issuccess(ilu0(A_z1; check = true, matching_fallback = true))
        P_z1_off = ilu0(A_z1; matching_fallback = false)
        @test !issuccess(P_z1_off)
        @test (P_z1_off \ [1.0, 2.0]) == [1.0, 2.0]
        @test_throws ZeroPivotException ilu0(A_z1; check = true, matching_fallback = false)

        A_z2 = sparse([1, 2, 1, 2], [1, 1, 2, 2], [2.0, 2.0, 2.0, 2.0], 2, 2)
        P_z2 = ilu0(A_z2)
        @test !issuccess(P_z2)
        @test_throws ZeroPivotException ilu0(A_z2; check = true)

        # Recovery on same pattern after breakdown
        A_good = sparse([1, 2, 1, 2], [1, 1, 2, 2], [3.0, 1.0, 1.0, 3.0], 2, 2)
        ilu0!(P_z2, A_good)
        @test issuccess(P_z2)
        @test (P_z2 \ [4.0, 4.0]) ≈ [1.0, 1.0] rtol = 1.0e-12

        # Non-finite values and reciprocal overflow (subnormal pivot)
        A_nan = sparse([1, 2], [1, 2], [NaN, 1.0], 2, 2)
        @test !issuccess(ilu0(A_nan))
        @test_throws ArgumentError ilu0(A_nan; check = true)

        A_nan_off = sparse([1, 2, 1, 2], [1, 1, 2, 2], [2.0, NaN, 1.0, 2.0], 2, 2)
        @test !issuccess(ilu0(A_nan_off))
        @test_throws ArgumentError ilu0(A_nan_off; check = true)

        A_sub = sparse([1, 2], [1, 2], [1.0e-315, 1.0], 2, 2)
        P_sub_default = ilu0(A_sub)
        @test !issuccess(P_sub_default)
        @test_throws ArgumentError ilu0(A_sub; check = true)
        P_sub = ilu0(A_sub; matching_fallback = true)
        @test issuccess(P_sub)
        @test P_sub.match.active
        @test issuccess(ilu0(A_sub; check = true, matching_fallback = true))
        @test !issuccess(ilu0(A_sub; matching_fallback = false))
        @test_throws ArgumentError ilu0(A_sub; check = true, matching_fallback = false)
    end

    @testset "Static pivot perturbation" begin
        # Full rank in exact arithmetic is not required here: ILU(0) without
        # pivoting breaks down on the elimination-induced zero pivot at column 2.
        A_zero = sparse([1, 2, 1, 2], [1, 1, 2, 2], [2.0, 2.0, 2.0, 2.0], 2, 2)
        P_plain = ilu0(A_zero)
        @test !issuccess(P_plain)
        P = ilu0(A_zero; pivot_eps = 1.0e-8)
        @test issuccess(P)
        @test P.nperturbed == 1
        L, U = extract_lu(P)
        @test U[2, 2] == 2.0e-8
        @test P \ [4.0, 4.0] isa Vector{Float64}

        # Tiny negative real pivots keep their sign; complex pivots keep their phase.
        A_tiny = sparse([1, 2, 1, 2], [1, 1, 2, 2], [1.0, 1.0, 1.0, 1.0 - 1.0e-12], 2, 2)
        P_tiny = ilu0(A_tiny; pivot_eps = 1.0e-8)
        @test issuccess(P_tiny)
        @test P_tiny.nperturbed == 1
        _, U_tiny = extract_lu(P_tiny)
        @test U_tiny[2, 2] == -1.0e-8

        A_complex = sparse(
            [1, 2, 1, 2], [1, 1, 2, 2],
            ComplexF64[1.0, 1.0, 1.0, 1.0 - 1.0e-12im], 2, 2
        )
        P_complex = ilu0(A_complex; pivot_eps = 1.0e-8)
        @test issuccess(P_complex)
        _, U_complex = extract_lu(P_complex)
        @test abs(abs(U_complex[2, 2]) - 1.0e-8) < 1.0e-15

        # Healthy matrices are bitwise identical and warm paths remain allocation-free.
        A = test_2d_5pt(12)
        P0 = ilu0(A)
        P1 = ilu0(A; pivot_eps = 1.0e-8)
        @test P1.nperturbed == 0
        @test P1.l_nzval == P0.l_nzval
        @test P1.u_nzval == P0.u_nzval
        @test P1.inv_diag == P0.inv_diag
        nonzeros(A) .*= 1.01
        @test alloc_ilu0!(P1, A) == 0
        b = ones(size(A, 1))
        y = copy(b)
        @test alloc_ldiv!(y, P1, b) == 0

        precs = ILU0Precs{Float64, Int}(pivot_eps = 1.0e-8)
        P_precs, _ = precs(A_zero, nothing)
        @test issuccess(P_precs)
        @test P_precs.nperturbed == 1
        @test_throws ArgumentError ilu0(A; pivot_eps = -1.0)
        @test_throws ArgumentError ILU0Precs(pivot_eps = -1.0)

        # A tiny initial time step makes the mass shift enormous. That shift
        # must not inflate the cached pivot threshold for later, larger steps.
        J = sparse([1, 2], [1, 2], [2.0, 1.0], 2, 2)
        W_small = WOperator{true}(I, 1.0e-12, J, zeros(2))
        P_small = ilu0(W_small; pivot_eps = 1.0e-8)
        @test P_small.pivot_threshold == 2.0e-8
        W_small.gamma = 0.5
        @test issuccess(ilu0!(P_small, W_small))
        @test P_small.pivot_threshold == 2.0e-8

        @testset "General sparse mass pivot scale" begin
            M = sparse(ones(2, 2))
            for factory in (
                    nothing, ILU0Precs(pivot_eps = 1.0e-8), ILU0Precs{Float64, Int}(pivot_eps = 1.0e-8),
                )
                J_mass = sparse([2.0 1.0; 1.0 2.0])
                W = WOperator{true}(M, 1.0e-12, J_mass, zeros(2))
                P_mass = if factory === nothing
                    ilu0(W; pivot_eps = 1.0e-8)
                else
                    first(factory(W, nothing))
                end
                @test issuccess(P_mass)
                @test P_mass.pivot_threshold == 2.0e-8
                @test P_mass.nperturbed == 0

                W.gamma = 0.25
                J_mass[1, 1] = 3.0
                P_updated = if factory === nothing
                    ilu0!(P_mass, W)
                else
                    first(factory(W, nothing))
                end
                @test P_updated === P_mass
                @test issuccess(P_updated)
                @test P_updated.pivot_threshold == 2.0e-8
                @test P_updated.nperturbed == 0
                rhs = [1.0, 2.0]
                @test (J_mass - M / W.gamma) * (P_updated \ rhs) ≈ rhs
            end

            J_matched = sparse([0.0 1.0e12; 1.0e12 0.0])
            M_matched = sparse([0.0 0.25; 0.25 0.0])
            W = WOperator{true}(M_matched, 1.0e-12, J_matched, zeros(2))
            P_matched = ilu0(W; pivot_eps = 1.0e-8, matching_fallback = true)
            @test P_matched.match.active
            for gamma in (1.0e-12, 0.25)
                W.gamma = gamma
                ilu0!(P_matched, W)
                @test P_matched.pivot_threshold == 1.0e4
                @test P_matched.nperturbed == 0
                @test (J_matched - M_matched / gamma) * (P_matched \ [1.0, 2.0]) ≈ [1.0, 2.0]
            end
        end

        # The modified factor is only a preconditioner: GMRES still converges
        # to the solution of the unmodified stable mid-pivot system.
        A_hard = sparse([0.5 -4.0 0.0; 4.0 -32.0 -4.0; 0.0 -3.0 -4.0])
        x_hard = A_hard \ [1.0, 2.0, 3.0]
        b_hard = A_hard * x_hard
        pivot_precs = ILU0Precs{Float64, Int}(matching_fallback = false, pivot_eps = 1.0e-8)
        sol_hard = solve(
            LinearProblem(A_hard, b_hard),
            KrylovJL_GMRES(gmres_restart = 50, precs = pivot_precs); reltol = 1.0e-10
        )
        @test sol_hard.u ≈ x_hard rtol = 1.0e-8
    end

    @testset "MC64 matching/scaling fallback" begin
        # Healthy matrices never pay the lazy fallback path or change factors.
        A_healthy = test_2d_5pt(8)
        P_lazy = ilu0(A_healthy; matching_fallback = true)
        P_strict = ilu0(A_healthy; matching_fallback = false)
        @test issuccess(P_lazy)
        @test !P_lazy.match.active
        @test P_lazy.l_nzval == P_strict.l_nzval
        @test P_lazy.u_nzval == P_strict.u_nzval
        @test P_lazy.inv_diag == P_strict.inv_diag

        # The scalar factorization cannot pivot around the missing diagonal.  MC64
        # swaps the rows, making the zero-fill factorization exact on this triangular pattern.
        A = sparse([1, 2, 1], [2, 1, 1], [1.0, 1.0, 2.0], 2, 2)
        P = ilu0(A; matching_fallback = true)
        @test issuccess(P)
        @test P.match.active
        b = [3.0, 4.0]
        x = A \ b
        y = copy(b)
        @test ldiv!(y, P, b) ≈ x rtol = 1.0e-12 atol = 1.0e-12
        @test alloc_ldiv!(y, P, b) == 0

        A2 = copy(A)
        nonzeros(A2) .*= 3.0
        @test alloc_ilu0!(P, A2) == 0
        @test (P \ b) ≈ (A2 \ b) rtol = 1.0e-12 atol = 1.0e-12

        B = repeat(b, 1, 2)
        Y = copy(B)
        @test ldiv!(Y, P, B) ≈ A2 \ B rtol = 1.0e-12 atol = 1.0e-12

        # Heterogeneous value drift keeps the initial matching allocation-free.
        # Zeroing the matched first pivot forces a breakdown and a one-time
        # re-match to the structurally slower but numerically valid identity matching.
        I3 = [2, 3, 3, 1, 1, 2]
        J3 = [1, 1, 2, 2, 3, 3]
        V3 = [100.0, 1.0, 100.0, 1.0, 100.0, 1.0]
        A_drift = sparse(I3, J3, V3, 3, 3)
        P_drift = ilu0(A_drift; matching_fallback = true)
        @test issuccess(P_drift)
        @test P_drift.match.active
        initial_perm = copy(P_drift.match.rowperm)
        A_drift2 = copy(A_drift)
        nonzeros(A_drift2) .*= [1.2, 0.9, 1.1, 0.85, 1.15, 0.95]
        @test alloc_ilu0!(P_drift, A_drift2) == 0
        @test P_drift.match.rowperm == initial_perm

        A_break = copy(A_drift)
        A_break[2, 1] = 0.0
        ilu0!(P_drift, A_break)
        @test issuccess(P_drift)
        @test P_drift.match.rowperm != initial_perm
        P_break_fresh = ilu0(A_break; matching_fallback = true)
        @test (P_drift \ ones(3)) ≈ (P_break_fresh \ ones(3)) rtol = 1.0e-12 atol = 1.0e-12

        # Matching uses the shifted sparse operator for diagonal mass matrices and
        # remains valid and allocation-free across WOperator gamma changes.
        J = sparse([1, 2], [2, 1], [1.0, 1.0], 2, 2)
        mdiag = [1.0, 0.0]
        W = WOperator{true}(Diagonal(mdiag), 0.5, J, zeros(2))
        PW = ilu0(W; matching_fallback = true)
        @test issuccess(PW)
        @test PW.match.active
        @test (PW \ ones(2)) ≈ ((J - Diagonal(mdiag) / 0.5) \ ones(2)) rtol = 1.0e-12
        W.gamma = 0.25
        @test alloc_ilu0!(PW, W) == 0
        @test (PW \ ones(2)) ≈ ((J - Diagonal(mdiag) / 0.25) \ ones(2)) rtol = 1.0e-12

        precs = ILU0Precs{Float64, Int}(matching_fallback = true)
        Pw, _ = precs(W, nothing)
        @test issuccess(Pw)
        @test Pw.match.active
        @test alloc_precs!(precs, W) == 0
    end

    @testset "MC64 representation transitions and scalar recovery" begin
        b2 = [3.0, 4.0]
        expected_shifted = [4.0, 11.0]
        Jshift = sparse_with_stored_zeros([0.0 1.0; 1.0 2.0])
        for mass in (I, Diagonal(ones(2)))
            W = WOperator{true}(mass, 0.5, Jshift, zeros(2))
            fresh = ilu0(W; matching_fallback = true)
            P = ilu0(Jshift; matching_fallback = true)
            @test P.match.active
            ilu0!(P, W)
            x = P \ b2
            @test issuccess(P)
            @test x ≈ expected_shifted rtol = 1.0e-12 atol = 1.0e-12
            @test x ≈ (fresh \ b2) rtol = 1.0e-12 atol = 1.0e-12
            @test (Jshift - mass / 0.5) * x ≈ b2 rtol = 1.0e-12 atol = 1.0e-12
            @test alloc_ilu0!(P, W) == 0

            for precs in (
                    ILU0Precs(matching_fallback = true),
                    ILU0Precs{Float64, Int}(matching_fallback = true),
                )
                P0, _ = precs(Jshift, nothing)
                @test P0.match.active
                P1, _ = precs(W, nothing)
                @test (P1 \ b2) ≈ expected_shifted rtol = 1.0e-12 atol = 1.0e-12
                precs isa ILU0Precs{Float64, Int} && @test alloc_precs!(precs, W) == 0
            end
        end

        # Returning to an unshifted CSC rebuilds without diagonals inserted for
        # the shifted representation.
        Jmiss = sparse([1, 2, 1], [1, 1, 2], [2.0, 1.0, 1.0], 2, 2)
        Wmiss = WOperator{true}(I, 0.5, Jmiss, zeros(2))
        Prev = ilu0(Wmiss; matching_fallback = true)
        @test Prev.match.active
        ilu0!(Prev, Jmiss)
        freshraw = ilu0(Jmiss; matching_fallback = true)
        @test issuccess(Prev)
        @test Prev.match.active
        @test !Prev.match.use_base
        @test nnz(Prev) == nnz(freshraw)
        @test (Prev \ b2) ≈ (freshraw \ b2) rtol = 1.0e-12 atol = 1.0e-12
        @test alloc_ilu0!(Prev, Jmiss) == 0

        @testset "Removing a mass-only diagonal" begin
            J = sparse([2.0 1.0 0.0; 1.0 0.0 1.0; 0.0 1.0 1.0])
            rhs = [1.0, 2.0, 3.0]
            expected = [-0.25, 1.5, 1.5]
            for (mass, zero_mass) in ((I, 0.0I), (Diagonal(ones(3)), Diagonal(zeros(3))))
                W = WOperator{true}(mass, 0.5, J, zeros(3))
                W_zero = WOperator{true}(zero_mass, 0.5, J, zeros(3))
                fresh = ilu0(W_zero; matching_fallback = true)
                @test fresh \ rhs ≈ expected

                P = ilu0(W; matching_fallback = true)
                @test P.match.active
                @test nnz(P) == nnz(J) + 1
                ilu0!(P, W_zero)
                @test issuccess(P)
                @test nnz(P) == nnz(J)
                @test P \ rhs ≈ expected
                @test alloc_ilu0!(P, W_zero) == 0

                for factory in (
                        ILU0Precs(matching_fallback = true),
                        ILU0Precs{Float64, Int}(matching_fallback = true),
                    )
                    P_shifted, _ = factory(W, nothing)
                    @test P_shifted.match.active
                    @test nnz(P_shifted) == nnz(J) + 1
                    P_zero, _ = factory(W_zero, nothing)
                    @test issuccess(P_zero)
                    @test nnz(P_zero) == nnz(J)
                    @test P_zero \ rhs ≈ expected
                    factory isa ILU0Precs{Float64, Int} && @test alloc_precs!(factory, W_zero) == 0
                end
            end
        end

        # When both the cached and a fresh matching break down but the original
        # scalar order is healthy, recovery returns to the scalar factorization.
        A0 = sparse_with_stored_zeros([0.0 0.0 16.0; 4.0 0.0 1.0; 0.0 2.0 2.0])
        A1 = sparse_with_stored_zeros([2.0 1.0 16.0; 1.0 1.0 1.0; 1.0 1.0 2.0])
        b3 = [1.0, 2.0, 3.0]
        expected3 = [-16.0, 17.0, 1.0]
        Pscalar = ilu0(A0; matching_fallback = true)
        @test Pscalar.match.active
        ilu0!(Pscalar, A1)
        x3 = Pscalar \ b3
        @test issuccess(Pscalar)
        @test !Pscalar.match.active
        @test x3 ≈ expected3 rtol = 1.0e-12 atol = 1.0e-12
        @test A1 * x3 ≈ b3 rtol = 1.0e-12 atol = 1.0e-12
        @test alloc_ilu0!(Pscalar, A1) == 0

        Pcheck = ilu0(A0; matching_fallback = true)
        ilu0!(Pcheck, A1; check = true)
        @test issuccess(Pcheck)
        for precs in (
                ILU0Precs(matching_fallback = true),
                ILU0Precs{Float64, Int}(matching_fallback = true),
            )
            P0, _ = precs(A0, nothing)
            @test P0.match.active
            P1, _ = precs(A1, nothing)
            @test issuccess(P1)
            @test (P1 \ b3) ≈ expected3 rtol = 1.0e-12 atol = 1.0e-12
            precs isa ILU0Precs{Float64, Int} && @test alloc_precs!(precs, A1) == 0
        end
    end

    @testset "Matched applications use independent RHS state" begin
        A = sparse_with_stored_zeros([2.0 1.0; 1.0 2.0])
        nz = nonzeros(A)
        healthy = copy(nz)
        P = ilu0(A; matching_fallback = true)
        nz[1] = 0.0
        ilu0!(P, A)
        @test P.match.active
        nz .= healthy
        ilu0!(P, A)
        @test issuccess(P)

        outer_x = [1.0, 3.0]
        inner_x = [2.0, 1.0]
        outer_exact = A \ outer_x
        inner_exact = A \ inner_x
        inner_y = zeros(2)
        trigger = () -> ldiv!(inner_y, P, inner_x)
        outer_y = NestedApplyVector(copy(outer_x), true, trigger)
        ldiv!(P, outer_y)
        @test outer_y.data ≈ outer_exact rtol = 1.0e-12 atol = 1.0e-12
        @test inner_y ≈ inner_exact rtol = 1.0e-12 atol = 1.0e-12

        yalias = copy(outer_x)
        ldiv!(P, yalias)
        @test yalias ≈ outer_exact rtol = 1.0e-12 atol = 1.0e-12
        X = hcat(outer_x, inner_x)
        Xexact = hcat(outer_exact, inner_exact)
        Y = copy(X)
        ldiv!(Y, P, X)
        @test Y ≈ Xexact rtol = 1.0e-12 atol = 1.0e-12
        copyto!(Y, X)
        ldiv!(P, Y)
        @test Y ≈ Xexact rtol = 1.0e-12 atol = 1.0e-12
        @test alloc_ldiv!(yalias, P, outer_x) == 0

        A_overlap = sparse_with_stored_zeros([2.0 0.0 2.0; 3.0 4.0 0.0; 0.0 5.0 6.0])
        P_overlap = ilu0(A_overlap; matching_fallback = true)
        A_overlap[1, 1] = 0.0
        ilu0!(P_overlap, A_overlap)
        A_overlap[1, 1] = 2.0
        ilu0!(P_overlap, A_overlap)
        @test P_overlap.match.rowperm == [2, 3, 1]
        rhs = [8.0, 7.0, 22.0]

        shared = copy(rhs)
        wrapped = NestedApplyVector(shared, false, () -> nothing)
        ldiv!(wrapped, P_overlap, shared)
        @test A_overlap * shared ≈ rhs

        storage = [rhs; 0.0]
        GC.@preserve storage begin
            xview = unsafe_wrap(Vector{Float64}, pointer(storage), 3)
            yview = unsafe_wrap(Vector{Float64}, pointer(storage, 2), 3)
            ldiv!(yview, P_overlap, xview)
            @test A_overlap * yview ≈ rhs
        end

        if Threads.nthreads() > 1
            start = Threads.Atomic{Int}(0)
            errors = Threads.Atomic{Int}(0)
            function runapplications(rhs, expected)
                x = copy(rhs)
                while start[] == 0
                    yield()
                end
                for _ in 1:10_000
                    copyto!(x, rhs)
                    ldiv!(P, x)
                    x ≈ expected || Threads.atomic_add!(errors, 1)
                end
                return nothing
            end
            t1 = Threads.@spawn runapplications(outer_x, outer_exact)
            t2 = Threads.@spawn runapplications(inner_x, inner_exact)
            start[] = 1
            wait(t1)
            wait(t2)
            @test errors[] == 0
        end
    end

    @testset "MC64 matching accepts complex ForwardDiff entries" begin
        function complex_dual_x2(t, a11)
            d = ForwardDiff.Dual(t, 1.0)
            z = d + im
            A = sparse(
                [1, 1, 2, 2], [1, 2, 1, 2],
                [a11 * one(z), z, one(z), 2 * one(z)], 2, 2
            )
            P = ilu0(A; matching_fallback = true)
            x = P \ [3.0, 4.0]
            return real(x[2]), P
        end
        for a11 in (0.0, 3.0)
            out, Pdual = complex_dual_x2(2.0, a11)
            zref = 2.0 + im
            x2ref = (4 * a11 - 3) / (2 * a11 - zref)
            dx2ref = (4 * a11 - 3) / (2 * a11 - zref)^2
            @test ForwardDiff.value(out) ≈ real(x2ref) rtol = 1.0e-12 atol = 1.0e-12
            @test ForwardDiff.partials(out)[1] ≈ real(dx2ref) rtol = 1.0e-12 atol = 1.0e-12
            if iszero(a11)
                @test Pdual.match.active
                @test ForwardDiff.value(out) ≈ 6 / 5 rtol = 1.0e-12 atol = 1.0e-12
                @test ForwardDiff.partials(out)[1] ≈ -9 / 25 rtol = 1.0e-12 atol = 1.0e-12
            end
        end
    end

    @testset "WOperator support (UniformScaling, Diagonal, MatrixOperator, general)" begin
        rng = MersenneTwister(2025)
        n = 16
        # Negative-definite Jacobian with missing diagonal entries in columns 3 and 7
        # (matches implicit ODE convention W = J - M/γ so all γ > 0 are strictly dominant)
        J = -test_2d_5pt(4)
        for j in (3, 7)
            J[j, j] = 0.0
        end
        dropzeros!(J)
        @test J[3, 3] == 0.0 && J[7, 7] == 0.0

        # UniformScaling shift inserts missing diagonals once at build time
        γ1 = 0.25
        W = WOperator{true}(I, γ1, J, zeros(n))
        P = ilu0(W)
        @test issuccess(P)
        @test P.inserted_diag
        @test nnz(P) == nnz(J) + 2
        W_mat1 = J - I / γ1
        b = randn(rng, n)
        @test (P \ b) ≈ (ilu0(W_mat1) \ b) rtol = 1.0e-12 atol = 1.0e-12

        # Warm gamma change and in-place J mutation are zero-allocation
        W.gamma = 0.5
        nonzeros(J) .*= 1.3
        @test alloc_ilu0!(P, W) == 0
        @test (P \ b) ≈ (ilu0(J - I / 0.5) \ b) rtol = 1.0e-12 atol = 1.0e-12

        # MatrixOperator-wrapped J
        W_mop = WOperator{true}(I, 0.2, MatrixOperator(J), zeros(n))
        P_mop = ilu0(W_mop)
        @test issuccess(P_mop)
        @test (P_mop \ b) ≈ (ilu0(J - I / 0.2) \ b) rtol = 1.0e-12 atol = 1.0e-12
        W_mop.gamma = 0.1
        @test alloc_ilu0!(P_mop, W_mop) == 0
        @test (P_mop \ b) ≈ (ilu0(J - I / 0.1) \ b) rtol = 1.0e-12 atol = 1.0e-12

        # Diagonal mass matrix (all missing diagonals have nonzero mass entry)
        mdiag = fill(2.0, n)
        mdiag[1] = 0.0 # column 1 has a diagonal in J, so algebraic row is fine
        W_diag = WOperator{true}(Diagonal(mdiag), 0.4, J, zeros(n))
        P_diag = ilu0(W_diag)
        @test issuccess(P_diag)
        @test (P_diag \ b) ≈ (ilu0(J - Diagonal(mdiag) / 0.4) \ b) rtol = 1.0e-12 atol = 1.0e-12
        W_diag.gamma = 0.8
        @test alloc_ilu0!(P_diag, W_diag) == 0
        @test (P_diag \ b) ≈ (ilu0(J - Diagonal(mdiag) / 0.8) \ b) rtol = 1.0e-12 atol = 1.0e-12

        # Diagonal mass matrix with zero on a column MISSING a diagonal in J -> invalid
        mdiag_bad = copy(mdiag)
        mdiag_bad[3] = 0.0
        W_diag_bad = WOperator{true}(Diagonal(mdiag_bad), 0.4, J, zeros(n))
        P_diag_bad = ilu0(W_diag_bad; matching_fallback = true)
        @test issuccess(P_diag_bad)
        @test P_diag_bad.match.active
        @test (P_diag_bad \ b) ≈ (ilu0(J - Diagonal(mdiag_bad) / 0.4; matching_fallback = true) \ b) rtol = 1.0e-12 atol = 1.0e-12
        P_diag_bad_off = ilu0(W_diag_bad; matching_fallback = false)
        @test !issuccess(P_diag_bad_off)
        @test (P_diag_bad_off \ b) == b

        # ILU0Precs rebuilds cleanly when a missing-diagonal column switches
        # between zero and nonzero Diagonal mass-matrix entries
        precs_diag = ILU0Precs{Float64, Int}(matching_fallback = true)
        P_d1, _ = precs_diag(W_diag_bad, nothing)
        @test issuccess(P_d1)
        P_d2, _ = precs_diag(W_diag, nothing)
        @test issuccess(P_d2)
        @test (P_d2 \ b) ≈ (ilu0(J - Diagonal(mdiag) / 0.8) \ b) rtol = 1.0e-12 atol = 1.0e-12
        P_d3, _ = precs_diag(W_diag_bad, nothing)
        @test issuccess(P_d3)

        # Complex gamma on real J
        γc = 0.3 + 0.1im
        Wc = WOperator{true}(I, γc, J, zeros(ComplexF64, n))
        Pc = ilu0(Wc)
        @test eltype(Pc) === ComplexF64
        @test issuccess(Pc)
        bc = complex.(b, reverse(b))
        @test (Pc \ bc) ≈ (ilu0(J - I / γc) \ bc) rtol = 1.0e-12 atol = 1.0e-12

        # General sparse mass matrix WOperator
        M_sp = spdiagm(-1 => fill(0.1, n - 1), 0 => fill(1.0, n), 1 => fill(0.1, n - 1))
        W_sp = WOperator{true}(M_sp, 0.5, J, zeros(n))
        P_sp = ilu0(W_sp)
        @test issuccess(P_sp)
        @test (P_sp \ b) ≈ (ilu0(J - M_sp / 0.5) \ b) rtol = 1.0e-12 atol = 1.0e-12

        # Zero shift (UniformScaling(0.0)) on missing-diagonal J does not insert
        W_zero = WOperator{true}(0.0I, 0.5, J, zeros(n))
        P_zero = ilu0(W_zero; matching_fallback = true)
        @test issuccess(P_zero)
        @test P_zero.match.active
        P_zero_off = ilu0(W_zero; matching_fallback = false)
        @test !issuccess(P_zero_off)
        @test !P_zero_off.inserted_diag
    end

    @testset "Adjoint, Transpose, and convertible AbstractSciMLOperator" begin
        rng = MersenneTwister(55)
        A = test_advdiff_2d(5; peclet = 12.0)
        b = randn(rng, size(A, 1))
        @test (ilu0(adjoint(A)) \ b) ≈ (ilu0(SparseMatrixCSC(adjoint(A))) \ b) rtol = 1.0e-12
        @test (ilu0(transpose(A)) \ b) ≈ (ilu0(SparseMatrixCSC(transpose(A))) \ b) rtol = 1.0e-12

        Ac = A .+ (0.5im .* spdiagm(0 => ones(size(A, 1))))
        bc = complex.(b, -b)
        @test (ilu0(adjoint(Ac)) \ bc) ≈ (ilu0(SparseMatrixCSC(adjoint(Ac))) \ bc) rtol = 1.0e-12
        @test (ilu0(transpose(Ac)) \ bc) ≈ (ilu0(SparseMatrixCSC(transpose(Ac))) \ bc) rtol = 1.0e-12

        op = MatrixOperator(A)
        P_op = ilu0(op)
        @test issuccess(P_op)
        @test (P_op \ b) ≈ (ilu0(A) \ b) rtol = 1.0e-12
        ilu0!(P_op, op)
        @test (P_op \ b) ≈ (ilu0(A) \ b) rtol = 1.0e-12

        # Non-convertible operator throws for ilu0, returns invalid for ILU0Precs
        fop = FunctionOperator((du, u, p, t) -> (du .= 2 .* u), zeros(4); isinplace = true)
        @test_throws ArgumentError ilu0(fop)
        precs = ILU0Precs()
        P_fop, _ = precs(fop, nothing)
        @test !issuccess(P_fop)
        @test (P_fop \ ones(4)) == ones(4)
    end

    @testset "ILU0Precs with KrylovJL solvers and warm cache loops" begin
        rng = MersenneTwister(2026)
        A = test_2d_5pt(16)
        n = size(A, 1)
        x_true = randn(rng, n)
        b = A * x_true

        # Unpreconditioned vs preconditioned GMRES iteration reduction
        sol_no_prec = solve(LinearProblem(A, b), KrylovJL_GMRES(gmres_restart = 50); reltol = 1.0e-10)
        sol_ilu0 = solve(
            LinearProblem(A, b), KrylovJL_GMRES(gmres_restart = 50, precs = ILU0Precs());
            reltol = 1.0e-10
        )
        @test sol_ilu0.u ≈ x_true rtol = 1.0e-8
        @test sol_ilu0.iters < sol_no_prec.iters

        # BiCGSTAB and FGMRES
        for alg in (
                KrylovJL_BICGSTAB(precs = ILU0Precs()),
                KrylovJL_FGMRES(gmres_restart = 30, precs = ILU0Precs{Float64, Int}()),
            )
            sol = solve(LinearProblem(A, b), alg; reltol = 1.0e-10)
            @test sol.u ≈ x_true rtol = 1.0e-8
        end

        # Warm LinearCache loop with typed ILU0Precs{Float64, Int}()
        precs_t = ILU0Precs{Float64, Int}()
        cache = init(
            LinearProblem(copy(A), copy(b)),
            KrylovJL_GMRES(gmres_restart = 30, precs = precs_t);
            reltol = 1.0e-10
        )
        @test solve!(cache).u ≈ x_true rtol = 1.0e-8
        P_first = cache.Pl
        @test P_first isa ILU0Preconditioner{Float64, Int}

        # Setting cache.b alone does not refactorize
        b2 = A * (2.0 .* x_true)
        cache.b = b2
        @test solve!(cache).u ≈ 2.0 .* x_true rtol = 1.0e-8
        @test cache.Pl === P_first

        # Updating cache.A with same pattern reuses exact ILU0Preconditioner instance
        A2 = copy(A)
        nonzeros(A2) .*= 2.0
        cache.A = A2
        cache.b = A2 * x_true
        @test solve!(cache).u ≈ x_true rtol = 1.0e-8
        @test cache.Pl === P_first
        @test alloc_precs!(precs_t, A2) == 0

        # Changing sparsity pattern rebuilds cleanly
        A9 = test_2d_9pt(16)
        cache.A = A9
        cache.b = A9 * x_true
        @test solve!(cache).u ≈ x_true rtol = 1.0e-8
        @test cache.Pl !== P_first
        @test nnz(cache.Pl) == nnz(A9)

        # Changing size rebuilds cleanly
        A_small = test_2d_5pt(6)
        P_small, _ = precs_t(A_small, nothing)
        @test size(P_small) == size(A_small)
        @test issuccess(P_small)

        # Untyped ILU0Precs() rebuilds cleanly on eltype change
        precs_u = ILU0Precs()
        P_f64, _ = precs_u(A_small, nothing)
        @test P_f64 isa ILU0Preconditioner{Float64, Int}
        P_f32, _ = precs_u(test_2d_5pt(6; T = Float32), nothing)
        @test P_f32 isa ILU0Preconditioner{Float32, Int}

        # Typed ILU0Precs{Float64, Int}() converts Float32 input cleanly
        P_conv, _ = precs_t(test_2d_5pt(6; T = Float32), nothing)
        @test P_conv isa ILU0Preconditioner{Float64, Int}
        @test issuccess(P_conv)

        # WOperator warm Krylov loop via ILU0Precs
        J = -test_2d_5pt(10)
        W = WOperator{true}(I, 0.2, J, zeros(100))
        precs_w = ILU0Precs{Float64, Int}()
        bw = (J - I / 0.2) * ones(100)
        wcache = init(
            LinearProblem(W, bw), KrylovJL_GMRES(gmres_restart = 30, precs = precs_w);
            reltol = 1.0e-10
        )
        @test solve!(wcache).u ≈ ones(100) rtol = 1.0e-8
        Pw1 = wcache.Pl
        W.gamma = 0.5
        wcache.A = W
        wcache.b = (J - I / 0.5) * ones(100)
        @test solve!(wcache).u ≈ ones(100) rtol = 1.0e-8
        @test wcache.Pl === Pw1
        @test alloc_precs!(precs_w, W) == 0

        # Non-square input returns invalid preconditioner for ILU0Precs
        P_ns, _ = precs_u(sprand(4, 5, 0.5), nothing)
        @test !issuccess(P_ns)
    end
end

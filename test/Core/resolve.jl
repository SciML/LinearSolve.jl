using LinearSolve, LinearAlgebra, SparseArrays, InteractiveUtils, Test
using SpecializingFactorizations
using PureUMFPACK: PureUMFPACK
using LinearSolve: AbstractDenseFactorization, AbstractSparseFactorization,
    BLISLUFactorization, CliqueTreesFactorization,
    AMDGPUOffloadLUFactorization, AMDGPUOffloadQRFactorization,
    SparspakFactorization

const STRUMPACKExt = Base.get_extension(LinearSolve, :LinearSolveSTRUMPACKExt)
const HAS_STRUMPACK = STRUMPACKExt !== nothing && STRUMPACKExt.strumpack_isavailable()
const HAS_MUMPS = Base.get_extension(LinearSolve, :LinearSolveMUMPSExt) !== nothing

# Function to check if an algorithm is mixed precision
function is_mixed_precision_alg(alg)
    alg_name = string(alg)
    return contains(alg_name, "32Mixed") || contains(alg_name, "Mixed32")
end

for alg in vcat(
        InteractiveUtils.subtypes(AbstractDenseFactorization),
        InteractiveUtils.subtypes(AbstractSparseFactorization)
    )
    if alg in [PardisoJL]
        ## Pardiso has extra tests in test/pardiso/pardiso.jl
        continue
    end
    @show alg
    if !(
            alg in [
                DiagonalFactorization,
                CudaOffloadFactorization,
                CudaOffloadLUFactorization,
                CudaOffloadQRFactorization,
                CUSOLVERRFFactorization,
                AppleAccelerateLUFactorization,
                MetalLUFactorization,
                FastLUFactorization,
                FastQRFactorization,
                CliqueTreesFactorization,
                BLISLUFactorization,
                AMDGPUOffloadLUFactorization,
                AMDGPUOffloadQRFactorization,
                SuperLUDISTFactorization,
            ]
        ) &&
            (
            !(alg == AppleAccelerateLUFactorization) ||
                LinearSolve.appleaccelerate_isavailable()
        ) &&
            (!(alg == MKLLUFactorization) || LinearSolve.usemkl) &&
            (!(alg == OpenBLASLUFactorization) || LinearSolve.useopenblas) &&
            (!(alg == RFLUFactorization) || LinearSolve.userecursivefactorization(nothing)) &&
            (!(alg == RF32MixedLUFactorization) || LinearSolve.userecursivefactorization(nothing)) &&
            (!(alg == MKL32MixedLUFactorization) || LinearSolve.usemkl) &&
            (!(alg == AppleAccelerate32MixedLUFactorization) || Sys.isapple()) &&
            (!(alg == OpenBLAS32MixedLUFactorization) || LinearSolve.useopenblas) &&
            (!(alg == SparspakFactorization) || false) &&
            (!(alg == SLATEFactorization) || LinearSolve.slate_isavailable()) &&
            (!(alg == STRUMPACKFactorization) || HAS_STRUMPACK) &&
            (
            !(alg == ParUFactorization) ||
                Base.get_extension(LinearSolve, :LinearSolveParUExt) !== nothing
        ) &&
            (
            !(alg == ElementalJL) ||
                Base.get_extension(LinearSolve, :LinearSolveElementalExt) !== nothing
        ) &&
            (
            !(alg == MUMPSFactorization) || HAS_MUMPS
        ) &&
            (
            !(alg == HSLMA57Factorization) ||
                Base.get_extension(LinearSolve, :LinearSolveHSLExt) !== nothing
        ) &&
            (
            !(alg == HSLMA97Factorization) ||
                Base.get_extension(LinearSolve, :LinearSolveHSLExt) !== nothing
        ) &&
            (
            !(alg == CKTSOFactorization) ||
                Base.get_extension(LinearSolve, :LinearSolveCKTSOExt) !== nothing
        )
        A = [1.0 2.0; 3.0 4.0]
        alg in [
            KLUFactorization, PureKLUFactorization, UMFPACKFactorization,
            PureUMFPACKFactorization, SparspakFactorization, ParUFactorization,
            STRUMPACKFactorization, SparseColumnPivotedQRFactorization,
            SupernodalLUFactorization,
        ] &&
            (A = sparse(A))
        A = A' * A
        @show A
        alg in [CHOLMODFactorization] && (A = sparse(Symmetric(A, :L)))
        alg in [BunchKaufmanFactorization] && (A = Symmetric(A, :L))
        alg in [LDLtFactorization] && (A = SymTridiagonal(A))
        b = [1.0, 2.0]
        prob = LinearProblem(A, b)
        linsolve = init(
            prob, alg(), alias = LinearAliasSpecifier(alias_A = false, alias_b = false)
        )

        # Use higher tolerance for mixed precision algorithms
        expected = [-2.0, 1.5]
        if is_mixed_precision_alg(alg)
            @test solve!(linsolve).u ≈ expected atol = 1.0e-4 rtol = 1.0e-4
            @test !linsolve.isfresh
            @test solve!(linsolve).u ≈ expected atol = 1.0e-4 rtol = 1.0e-4
        else
            @test solve!(linsolve).u ≈ expected
            @test !linsolve.isfresh
            @test solve!(linsolve).u ≈ expected
        end

        A = [1.0 2.0; 3.0 4.0]
        alg in [
            KLUFactorization, PureKLUFactorization, UMFPACKFactorization,
            PureUMFPACKFactorization, SparspakFactorization, ParUFactorization,
            STRUMPACKFactorization, SparseColumnPivotedQRFactorization,
            SupernodalLUFactorization,
        ] &&
            (A = sparse(A))
        A = A' * A
        alg in [CHOLMODFactorization] && (A = sparse(Symmetric(A, :L)))
        alg in [BunchKaufmanFactorization] && (A = Symmetric(A, :L))
        alg in [LDLtFactorization] && (A = SymTridiagonal(A))
        A_given = copy(A)
        linsolve.A = A
        @test linsolve.isfresh

        # Use higher tolerance for mixed precision algorithms
        if is_mixed_precision_alg(alg)
            @test solve!(linsolve).u ≈ expected atol = 1.0e-4 rtol = 1.0e-4
        else
            @test solve!(linsolve).u ≈ expected
        end
        # With `alias_A = false` the assigned matrix is not overwritten (#1313).
        @test A == A_given
    end
end

A = Diagonal([1.0, 4.0])
b = [1.0, 2.0]
prob = LinearProblem(A, b)
linsolve = init(
    prob, DiagonalFactorization(),
    alias = LinearAliasSpecifier(alias_A = false, alias_b = false)
)
sol = solve!(linsolve)
@test sol.u ≈ [1.0, 0.5]
@test sol.retcode == ReturnCode.Success
sol = solve!(linsolve)
@test sol.u ≈ [1.0, 0.5]
@test sol.retcode == ReturnCode.Success
A = Diagonal([1.0, 4.0])
linsolve.A = A
@test solve!(linsolve).u ≈ [1.0, 0.5]

# Test retcode for default algorithm with Diagonal
prob_diag = LinearProblem(Diagonal(ones(2)), ones(2))
sol_diag = solve(prob_diag)
@test sol_diag.u ≈ ones(2)
@test sol_diag.retcode == ReturnCode.Success

A = Symmetric(
    [
        1.0 2.0
        2.0 1.0
    ]
)
b = [1.0, 2.0]
prob = LinearProblem(A, b)
linsolve = init(
    prob, BunchKaufmanFactorization(),
    alias = LinearAliasSpecifier(alias_A = false, alias_b = false)
)
@test solve!(linsolve).u ≈ [1.0, 0.0]
@test solve!(linsolve).u ≈ [1.0, 0.0]
A = Symmetric(
    [
        1.0 2.0
        2.0 1.0
    ]
)
linsolve.A = A
@test solve!(linsolve).u ≈ [1.0, 0.0]

A = [
    1.0 2.0
    2.0 1.0
]
A = Symmetric(A * A')
b = [1.0, 2.0]
prob = LinearProblem(A, b)
linsolve = init(prob, CholeskyFactorization(), alias = LinearAliasSpecifier(alias_A = false, alias_b = false))
@test solve!(linsolve).u ≈ [-1 / 3, 2 / 3]
@test solve!(linsolve).u ≈ [-1 / 3, 2 / 3]
A = [
    1.0 2.0
    2.0 1.0
]
A = Symmetric(A * A')
b = [1.0, 2.0]
@test solve!(linsolve).u ≈ [-1 / 3, 2 / 3]

# The initial cacheval for a `Float64` or `ComplexF64` sparse matrix is a module-level 1×1
# factorization, which a 1×1 system matches in size. See SciML/LinearSolve.jl#1530.
@testset "1×1 sparse QR leaves the shared placeholder factorization alone" begin
    for (T, placeholder) in (
            (Float64, LinearSolve.PREALLOCATED_SCPQR_F64),
            (ComplexF64, LinearSolve.PREALLOCATED_SCPQR_C64),
        )
        # With a non-square assumption the default algorithm selects the same sparse QR.
        for (alg, assumptions) in (
                (SparseColumnPivotedQRFactorization(), OperatorAssumptions(true)),
                (nothing, OperatorAssumptions(false)),
            )
            cache1 = init(LinearProblem(sparse(fill(T(5), 1, 1)), T[1]), alg; assumptions)
            cache2 = init(LinearProblem(sparse(fill(T(2), 1, 1)), T[1]), alg; assumptions)
            @test solve!(cache1).u ≈ T[1 / 5]
            @test solve!(cache2).u ≈ T[1 / 2]
            cache1.b = T[10]
            @test solve!(cache1).u ≈ T[2]
            @test placeholder \ T[1] ≈ T[1]
        end
    end
end

if Base.USE_GPL_LIBS
    @testset "sparse QR and Cholesky caches start from shared placeholders" begin
        algs = (QRFactorization(), CholeskyFactorization(), NormalCholeskyFactorization())
        for T in (Float64, ComplexF64), alg in algs
            A1 = sparse(T[4 1; 1 3])
            A2 = sparse(T[2 1; 1 5])
            b = T[1, 2]
            cache1 = init(LinearProblem(A1, b), alg)
            cache2 = init(LinearProblem(A2, b), alg)
            placeholder = cache1.cacheval
            @test cache2.cacheval === placeholder
            @test sprint(show, MIME"text/plain"(), placeholder) isa String
            @test solve!(cache1).u ≈ Matrix(A1) \ b
            @test solve!(cache2).u ≈ Matrix(A2) \ b
            cache1.b = 2b
            @test solve!(cache1).u ≈ Matrix(A1) \ 2b
            @test size(placeholder) == (1, 1)
            @test placeholder \ T[1] ≈ T[1]
        end

        for T in (Float64, ComplexF64)
            prob = LinearProblem(sparse(T[4 1; 1 3]), T[1, 2])
            cacheval1 = init(prob).cacheval
            cacheval2 = init(prob).cacheval
            for slot in (
                    :QRFactorization, :QRFactorizationPivoted,
                    :CholeskyFactorization, :NormalCholeskyFactorization,
                )
                @test getfield(cacheval1, slot) === getfield(cacheval2, slot)
            end
        end
    end
end

# `check_pattern = false` goes straight to `lu!`, which must not be handed the module-level
# UMFPACK placeholder that every `Float64` cache starts with.
if Base.USE_GPL_LIBS
    @testset "sparse LU leaves the shared UMFPACK placeholder alone" begin
        A1 = sparse([4.0 1.0; 1.0 3.0])
        A2 = sparse([2.0 1.0; 1.0 5.0])
        b = [1.0, 2.0]
        alg = LUFactorization(check_pattern = false)
        cache1 = init(LinearProblem(A1, b), alg)
        cache2 = init(LinearProblem(A2, b), alg)
        @test solve!(cache1).u ≈ Matrix(A1) \ b
        @test solve!(cache2).u ≈ Matrix(A2) \ b
        cache1.b = 2b
        @test solve!(cache1).u ≈ Matrix(A1) \ 2b
        @test size(LinearSolve.PREALLOCATED_UMFPACK) == (0, 0)
    end
end

# `cache.A = A2` follows the aliasing choice: without `alias_A` the cache factorizes a
# copy and `A2` is left alone, and with `alias_A = true` it stores `A2` itself (#1428).
@testset "cache.A = A2 follows alias_A ($(nameof(typeof(alg))))" for alg in (
        nothing, LUFactorization(), GenericLUFactorization(), QRFactorization(),
        CholeskyFactorization(),
    )
    n = 20
    spd = alg isa CholeskyFactorization
    newA() = (M = rand(n, n); spd ? M * M' + n * I : M + n * I)
    b = rand(n)
    initcache(A; kw...) = alg === nothing ? init(LinearProblem(A, b); kw...) :
        init(LinearProblem(A, b), alg; kw...)

    cache = initcache(newA())
    solve!(cache)
    A2 = newA()
    A2_given = copy(A2)
    cache.A = A2
    @test solve!(cache).u ≈ A2_given \ b
    @test A2 == A2_given
    # Changing `A2` afterwards does not reach the cache.
    A2 .= newA()
    cache.b = b
    @test solve!(cache).u ≈ A2_given \ b

    # Refilling the cache's own matrix still refactorizes without a copy.
    Aown = cache.A
    A3 = newA()
    copyto!(Aown, A3)
    cache.A = Aown
    @test cache.A === Aown
    @test solve!(cache).u ≈ A3 \ b

    cache = initcache(newA(); alias = LinearAliasSpecifier(alias_A = true))
    solve!(cache)
    A2 = newA()
    A2_given = copy(A2)
    cache.A = A2
    @test cache.A === A2
    @test solve!(cache).u ≈ A2_given \ b
end

# The copy of this matrix has another type than the matrix itself.
@testset "cache.A = A2 for a triangular wrapper of an adjoint" begin
    A = ones(4, 4) + 4I
    cache = init(LinearProblem(Adjoint(UpperTriangular(A)), ones(4)), LUFactorization())
    solve!(cache)
    A2 = 2A
    cache.A = adjoint(UpperTriangular(A2))
    @test parent(parent(cache.A)) !== A2
    @test solve!(cache).u ≈ adjoint(UpperTriangular(A2)) \ ones(4)
end

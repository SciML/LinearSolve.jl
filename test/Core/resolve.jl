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

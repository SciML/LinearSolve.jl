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
        linsolve.A = A
        @test linsolve.isfresh

        # Use higher tolerance for mixed precision algorithms
        if is_mixed_precision_alg(alg)
            @test solve!(linsolve).u ≈ expected atol = 1.0e-4 rtol = 1.0e-4
        else
            @test solve!(linsolve).u ≈ expected
        end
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

@testset "BunchKaufmanFactorization accepts a dense Matrix" begin
    A = [1.0 2.0 0.0; 2.0 -3.0 1.0; 0.0 1.0 1.0]
    b = [1.0, 2.0, 3.0]
    expected = Symmetric(A) \ b
    sol = solve(LinearProblem(copy(A), copy(b)), BunchKaufmanFactorization())
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ expected
    cache = init(LinearProblem(copy(A), copy(b)), BunchKaufmanFactorization())
    @test solve!(cache).u ≈ expected
    cache.b = 2 .* b
    @test solve!(cache).u ≈ 2 .* expected
    default_cache = init(LinearProblem(copy(A), copy(b)))
    @test default_cache.cacheval.BunchKaufmanFactorization === nothing
    for T in (Float64, Float32)
        wrapped = LinearSolve.MatrixOperator(T.(A))
        wrapped_cache = init(LinearProblem(wrapped, T.(b)))
        @test wrapped_cache.cacheval.BunchKaufmanFactorization === nothing
    end

    alg = LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.BunchKaufmanFactorization)
    @testset "Explicit default Bunch-Kaufman via $wrap" for wrap in (identity, LinearSolve.MatrixOperator)
        cache = init(LinearProblem(wrap(copy(A)), copy(b)), alg)
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ expected
        cache.b = 2 .* b
        @test solve!(cache).u ≈ 2 .* expected
    end
end

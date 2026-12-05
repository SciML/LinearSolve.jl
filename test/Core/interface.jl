using LinearSolve, LinearAlgebra, SparseArrays, Test
using SciMLBase: SciMLBase
using ForwardDiff: ForwardDiff
using SciMLOperators: MatrixOperator
# Loading the backends of the extension-provided algorithms brings their
# `solve!` methods into scope so they are covered by the sweep below.
using AlgebraicMultigrid, IterativeSolvers, KrylovKit, RecursiveFactorization

# `solve!` for these lives in a package extension whose backend is not a test
# dependency of the Core group. Their traits must still resolve without the
# backend -- that is what the trait sweep checks -- and their `solve!` is
# covered by their own test group.
const SOLVE_NEEDS_UNLOADED_BACKEND = Set(
    Any[GinkgoJL, HYPREAlgorithm, PETScAlgorithm, PartitionedSolversAlgorithm]
)

# A minimal compliant algorithm: implements the two required methods and takes
# the default for everything else.
struct OnlyRequiredAlg <: LinearSolve.SciMLLinearSolveAlgorithm end
LinearSolve.needs_concrete_A(::OnlyRequiredAlg) = true
function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::OnlyRequiredAlg; kwargs...)
    ldiv!(cache.u, lu(cache.A), cache.b)
    return SciMLBase.build_linear_solution(
        alg, cache.u, nothing, cache; retcode = SciMLBase.ReturnCode.Success
    )
end

struct NoTraitAlg <: LinearSolve.SciMLLinearSolveAlgorithm end

struct NoSolveAlg <: LinearSolve.SciMLLinearSolveAlgorithm end
LinearSolve.needs_concrete_A(::NoSolveAlg) = true

# An algorithm whose backend keeps Float64 tolerances whatever the problem's eltype.
mutable struct Float64Tolerances
    abstol::Union{Float64, Nothing}
    reltol::Union{Float64, Nothing}
end
struct Float64TolAlg <: LinearSolve.SciMLLinearSolveAlgorithm end
LinearSolve.needs_concrete_A(::Float64TolAlg) = true
LinearSolve.init_cacheval(::Float64TolAlg, args...) = Float64Tolerances(nothing, nothing)
function LinearSolve.update_tolerances_internal!(
        cache, ::Float64TolAlg, abstol::Union{Float64, Nothing}, reltol::Union{Float64, Nothing}
    )
    cache.cacheval.abstol = abstol
    cache.cacheval.reltol = reltol
    return nothing
end

# A number wrapper that `SciMLBase.value` would reduce to `value`, dropping `payload`.
struct TaggedTol <: Real
    value::Float64
    payload::Symbol
end
SciMLBase.value(x::TaggedTol) = x.value
Base.Float32(x::TaggedTol) = Float32(x.value)

# An algorithm whose backend records the tolerances its hook receives.
struct TaggedTolAlg <: LinearSolve.SciMLLinearSolveAlgorithm end
LinearSolve.needs_concrete_A(::TaggedTolAlg) = true
LinearSolve.init_cacheval(::TaggedTolAlg, args...) = Any[]
function LinearSolve.update_tolerances_internal!(
        cache, ::TaggedTolAlg, abstol::Nothing, reltol::TaggedTol
    )
    push!(cache.cacheval, (abstol, reltol))
    return nothing
end

# A matrix-free algorithm whose backend takes Float32 Dual tolerances.
struct DualTolAlg <: LinearSolve.SciMLLinearSolveAlgorithm end
LinearSolve.needs_concrete_A(::DualTolAlg) = false
LinearSolve.init_cacheval(::DualTolAlg, args...) = Any[]
function LinearSolve.update_tolerances_internal!(
        cache, ::DualTolAlg, abstol::Nothing, reltol::ForwardDiff.Dual{:test, Float32, 1}
    )
    push!(cache.cacheval, (abstol, reltol))
    return nothing
end

# A number wrapper whose conversion keeps a Dual's partials.
struct DualKeepingTol{T <: Real} <: Real
    value::T
end
Base.convert(::Type{DualKeepingTol{T}}, x::Real) where {T} = DualKeepingTol{T}(convert(T, x))

struct IdentityOperator{T} <: AbstractMatrix{T}
    n::Int
end

Base.size(A::IdentityOperator) = (A.n, A.n)
Base.getindex(A::IdentityOperator{T}, i::Int, j::Int) where {T} = i == j ? one(T) : zero(T)

function LinearAlgebra.mul!(y::AbstractVector, ::IdentityOperator, x::AbstractVector)
    copyto!(y, x)
    return y
end

struct GenericMatVecAlg <: LinearSolve.AbstractKrylovSubspaceMethod end

function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::GenericMatVecAlg; kwargs...)
    LinearAlgebra.mul!(cache.u, cache.A, cache.b)
    return SciMLBase.build_linear_solution(
        alg, cache.u, nothing, cache; retcode = SciMLBase.ReturnCode.Success
    )
end

@testset "Every algorithm satisfies the SciMLLinearSolveAlgorithm interface" begin
    # The deliberately non-compliant fixtures above live in this module.
    algorithm_types = filter(
        T -> parentmodule(T) !== @__MODULE__, LinearSolve.concrete_algorithm_types()
    )
    # A sanity floor: if `subtypes` ever stops seeing the algorithms, the sweep
    # below would pass vacuously.
    @test length(algorithm_types) > 40

    for T in algorithm_types
        check_solve = !(T in SOLVE_NEEDS_UNLOADED_BACKEND)
        # Compared as a pair so a failure names the offending algorithm.
        @test (T, LinearSolve.algorithm_interface_issues(T; check_solve)) == (T, String[])
    end

    # An algorithm may only be excluded from the `solve!` check while it really
    # is missing one; an entry that has become loadable must not stay excluded.
    missing_solve = Set(
        Any[
            T for T in algorithm_types
                if !isempty(LinearSolve.algorithm_interface_issues(T))
        ]
    )
    @test issubset(missing_solve, SOLVE_NEEDS_UNLOADED_BACKEND)
end

@testset "Traits resolve for algorithms whose backend is not loaded" begin
    # #277/#1115: downstream solvers query the traits of a `linsolve` before the
    # backend package is loaded, so trait definitions must not live in an
    # extension. These types are constructible only with their backend, so the
    # trait methods are checked at the type level.
    for T in (
            HYPREAlgorithm, PETScAlgorithm, PartitionedSolversAlgorithm, GinkgoJL,
            AlgebraicMultigridJL,
        )
        @test which(LinearSolve.needs_concrete_A, Tuple{T}) !==
            which(LinearSolve.needs_concrete_A, Tuple{LinearSolve.SciMLLinearSolveAlgorithm})
        @test Base.return_types(LinearSolve.needs_concrete_A, Tuple{T}) == [Bool]
    end

    # Ginkgo copies `A` into its own sparse format, so it is the one Krylov
    # wrapper that overrides the `AbstractKrylovSubspaceMethod` default.
    @test LinearSolve.needs_concrete_A(GinkgoJL(nothing, :omp, (), (;)))
    @test !LinearSolve.needs_concrete_A(KrylovJL_GMRES())
end

@testset "Traits defined in an extension are reported" begin
    amg_ext = Base.get_extension(LinearSolve, :LinearSolveAlgebraicMultigridExt)
    @test amg_ext !== nothing
    @test LinearSolve._is_extension_of(amg_ext, LinearSolve)
    @test !LinearSolve._is_extension_of(LinearSolve, LinearSolve)
    @test !LinearSolve._is_extension_of(amg_ext, Base)

    # `_extension_defining_trait` is what turns "the trait lives in the
    # extension" into an interface violation; it returns the offending module.
    for (trait, sig) in (
            (LinearSolve.needs_concrete_A, Tuple{AlgebraicMultigridJL}),
            (LinearSolve.needs_square_A, Tuple{AlgebraicMultigridJL}),
            (LinearSolve.default_alias_A, Tuple{AlgebraicMultigridJL, Any, Any}),
            (LinearSolve.default_alias_b, Tuple{AlgebraicMultigridJL, Any, Any}),
        )
        @test LinearSolve._extension_defining_trait(trait, sig, AlgebraicMultigridJL) ===
            nothing
        @test which(trait, sig).module === LinearSolve
    end

    # `init_cacheval` and `solve!` legitimately live in the extension.
    @test which(
        LinearSolve.init_cacheval,
        Tuple{
            AlgebraicMultigridJL, Any, Any, Any, Any, Any, Int, Any, Any,
            LinearSolve.LinearVerbosity, LinearSolve.OperatorAssumptions,
        }
    ).module === amg_ext
    @test which(
        SciMLBase.solve!, Tuple{LinearSolve.LinearCache, AlgebraicMultigridJL}
    ).module === amg_ext

    # The detector fires on a method that really is extension-defined.
    # `update_tolerances_internal!` is allowed to live there (it pokes at the
    # backend's iterable), so it is not one of the traits checked above.
    is_ext = Base.get_extension(LinearSolve, :LinearSolveIterativeSolversExt)
    @test LinearSolve._extension_defining_trait(
        LinearSolve.update_tolerances_internal!,
        Tuple{Any, IterativeSolversJL, Any, Any}, IterativeSolversJL
    ) === is_ext
end

@testset "Trait values" begin
    @test LinearSolve.needs_concrete_A(LUFactorization())
    @test LinearSolve.needs_concrete_A(UMFPACKFactorization())
    @test !LinearSolve.needs_concrete_A(KrylovJL_CG())
    @test !LinearSolve.needs_concrete_A(LinearSolve.DirectLdiv!())
    @test LinearSolve.needs_concrete_A(
        LinearSolve.DefaultLinearSolver(LinearSolve.DefaultAlgorithmChoice.LUFactorization)
    )

    @test LinearSolve.needs_square_A(LUFactorization())
    @test !LinearSolve.needs_square_A(QRFactorization())
    @test !LinearSolve.needs_square_A(nothing)

    A = rand(4, 4)
    b = rand(4)
    @test !LinearSolve.default_alias_A(LUFactorization(), A, b)
    @test !LinearSolve.default_alias_b(LUFactorization(), A, b)
    @test LinearSolve.default_alias_A(KrylovJL_GMRES(), A, b)
    @test LinearSolve.default_alias_b(KrylovJL_GMRES(), A, b)
    @test LinearSolve.default_alias_A(UMFPACKFactorization(), sparse(A), b)
    @test LinearSolve.default_alias_b(UMFPACKFactorization(), sparse(A), b)
end

@testset "Optional methods have the documented defaults" begin
    alg = OnlyRequiredAlg()
    @test isempty(LinearSolve.algorithm_interface_issues(alg))
    @test isempty(LinearSolve.algorithm_interface_issues(OnlyRequiredAlg))

    A = rand(4, 4)
    b = rand(4)
    @test LinearSolve.needs_square_A(alg)
    @test !LinearSolve.default_alias_A(alg, A, b)
    @test !LinearSolve.default_alias_b(alg, A, b)

    prob = LinearProblem(A, b)
    cache = init(prob, alg)
    @test cache.cacheval === nothing            # init_cacheval default
    @test solve!(cache).u ≈ A \ b

    # An algorithm with no tolerances to update says so rather than silently
    # ignoring the request.
    @test_throws ArgumentError LinearSolve.update_tolerances!(cache; abstol = 1.0e-10)
end

@testset "A custom matrix-vector algorithm uses only the generic interface" begin
    A = IdentityOperator{Float64}(3)
    b = [1.0, 2.0, 3.0]
    alg = GenericMatVecAlg()

    @test LinearSolve.needs_concrete_A(alg) === false
    @test isempty(LinearSolve.algorithm_interface_issues(alg))

    cache = SciMLBase.init(LinearProblem(A, b), alg)
    solution = SciMLBase.solve!(cache)
    @test solution.u == b
end

@testset "update_tolerances! reaches every in-tree algorithm class" begin
    prob = LinearProblem(rand(4, 4), rand(4))
    # Krylov methods read the tolerances from the cache at solve time, and the
    # default algorithm dispatches only to algorithms that do that or ignore
    # tolerances entirely.
    for alg in (nothing, KrylovJL_GMRES(), LinearSolve.DirectLdiv!())
        cache = init(prob, alg)
        @test LinearSolve.update_tolerances!(cache; abstol = 1.0e-10, reltol = 1.0e-9) ===
            nothing
        @test cache.abstol == 1.0e-10
        @test cache.reltol == 1.0e-9
    end
    # Factorizations have no tolerance to update and say so.
    @test_throws ErrorException LinearSolve.update_tolerances!(
        init(prob, LUFactorization()); abstol = 1.0e-10
    )
end

@testset "update_tolerances! passes the caller's precision to the hook" begin
    prob = LinearProblem(rand(Float32, 4, 4), rand(Float32, 4))
    cache = init(prob, Float64TolAlg())
    LinearSolve.update_tolerances!(cache; abstol = 1.0e-8, reltol = 1.0e-5)
    @test cache.cacheval.abstol === 1.0e-8
    @test cache.cacheval.reltol === 1.0e-5
    @test cache.abstol === 1.0f-8
    @test cache.reltol === 1.0f-5

    LinearSolve.update_tolerances!(cache; abstol = 1.0e-9)
    @test cache.cacheval.abstol === 1.0e-9
    @test cache.cacheval.reltol === nothing
    @test cache.reltol === 1.0f-5
end

@testset "update_tolerances! passes non-AD number wrappers to the hook unchanged" begin
    prob = LinearProblem(rand(Float32, 4, 4), rand(Float32, 4))
    cache = init(prob, TaggedTolAlg(); abstol = 1.0f-7)
    reltol = TaggedTol(1.0e-5, :payload)
    LinearSolve.update_tolerances!(cache; reltol)
    @test only(cache.cacheval) === (nothing, reltol)
    @test cache.reltol === 1.0f-5
    @test cache.abstol === 1.0f-7
end

@testset "update_tolerances! keeps Dual tolerances in a Dual cache" begin
    A = MatrixOperator(Diagonal([2.0, 3.0, 4.0]))
    b = [ForwardDiff.Dual{:test}(Float64(i), 1.0) for i in 1:3]
    cache = init(LinearProblem(A, b), DualTolAlg())
    abstol = cache.abstol
    reltol = ForwardDiff.Dual{:test}(1.0f-5, 2.0f0)
    LinearSolve.update_tolerances!(cache; reltol)
    @test only(cache.cacheval) === (nothing, reltol)
    @test cache.reltol === ForwardDiff.Dual{:test}(Float64(1.0f-5), 2.0)
    @test cache.abstol === abstol
end

@testset "update_tolerances! keeps Dual tolerances a wrapper cache can store" begin
    A = MatrixOperator(Diagonal([2.0, 3.0, 4.0]))
    b = [DualKeepingTol(ForwardDiff.Dual{:test}(Float64(i), 1.0)) for i in 1:3]
    cache = init(LinearProblem(A, b), DualTolAlg(); abstol = 1.0e-8, reltol = 1.0e-6)
    reltol = ForwardDiff.Dual{:test}(1.0f-5, 2.0f0)
    LinearSolve.update_tolerances!(cache; reltol)
    @test only(cache.cacheval) === (nothing, reltol)
    @test cache.reltol === DualKeepingTol(ForwardDiff.Dual{:test}(Float64(1.0f-5), 2.0))
    @test cache.abstol === DualKeepingTol(ForwardDiff.Dual{:test}(1.0e-8, 0.0))
end

@testset "Missing required methods give actionable errors" begin
    @test LinearSolve.algorithm_interface_issues(NoTraitAlg) ==
        LinearSolve.algorithm_interface_issues(NoTraitAlg())
    @test length(LinearSolve.algorithm_interface_issues(NoTraitAlg())) == 2
    @test only(LinearSolve.algorithm_interface_issues(NoSolveAlg())) ==
        "$(NoSolveAlg) does not implement `SciMLBase.solve!(::LinearCache, ::$(NoSolveAlg))`."
    @test isempty(LinearSolve.algorithm_interface_issues(NoSolveAlg; check_solve = false))

    err = try
        LinearSolve.needs_concrete_A(NoTraitAlg())
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("needs_concrete_A", err.msg)
    @test occursin("package extension", err.msg)

    # Without the `solve!` fallback this dispatches to
    # `solve!(cache::LinearCache, args...)`, which forwards to itself forever.
    prob = LinearProblem(rand(4, 4), rand(4))
    @test_throws ArgumentError solve(prob, NoSolveAlg())

    @test_throws ArgumentError LinearSolve.algorithm_interface_issues(Matrix{Float64})
end

@testset "no stray globals leak out of the preallocated-factorization `let` blocks" begin
    # `const PREALLOCATED_*_LU = begin ... end` used to leak its internal `A`/`luinst`
    # names as non-const module globals, since a top-level `begin` opens no scope.
    @test !isdefined(LinearSolve, :luinst)
    @test !isdefined(LinearSolve, :A)
    @test isconst(LinearSolve, :ALREADY_WARNED_CUDSS)

    rf_ext = Base.get_extension(LinearSolve, :LinearSolveRecursiveFactorizationExt)
    @test rf_ext !== nothing
    @test !isdefined(rf_ext, :luinst)
    @test !isdefined(rf_ext, :A)
end

module LinearSolveHYPREExt

using LinearAlgebra
using HYPRE.LibHYPRE: HYPRE_Complex, HYPREError, HYPRE_ERROR_CONV
using HYPRE: HYPRE, HYPREMatrix, HYPRESolver, HYPREVector
using LinearSolve: HYPREAlgorithm, LinearCache, LinearProblem, LinearSolve,
    OperatorAssumptions, default_tol, init_cacheval, __issquare,
    __conditioning, LinearSolveAdjoint, LinearVerbosity
using SciMLLogging: SciMLLogging, verbosity_to_int, @SciMLMessage
using SciMLBase: LinearProblem, LinearAliasSpecifier, SciMLBase
using Setfield: @set!

const MPI = HYPRE.MPI

mutable struct HYPRECache
    solver::Union{HYPRE.HYPRESolver, Nothing}
    A::Union{HYPREMatrix, Nothing}
    b::Union{HYPREVector, Nothing}
    u::Union{HYPREVector, Nothing}
    isfresh_A::Bool
    isfresh_b::Bool
    isfresh_u::Bool
    # Caller/global dimensions; the HYPRE wrappers themselves may hold local ranges.
    problem_size::Tuple{Int, Int}
end

function LinearSolve.update_tolerances_internal!(cache, alg::HYPREAlgorithm, abstol, reltol)
    # The HYPRE solver is created lazily in solve!, so any tolerance change is
    # naturally picked up from cache.abstol/cache.reltol the next time the
    # solver is instantiated. Mark the cached solver as stale so it gets
    # recreated with the updated tolerances.
    if cache.cacheval isa HYPRECache && cache.cacheval.solver !== nothing
        cache.cacheval.solver = nothing
    end
    return nothing
end

function LinearSolve.init_cacheval(
        alg::HYPREAlgorithm, A, b, u, Pl, Pr, maxiters::Int,
        abstol, reltol,
        verbose::Union{LinearVerbosity, Bool}, assumptions::OperatorAssumptions
    )
    return HYPRECache(nothing, nothing, nothing, nothing, true, true, true, (0, 0))
end

function local_row_partition(nrows::Integer, comm::MPI.Comm)
    nranks = MPI.Comm_size(comm)
    rank = MPI.Comm_rank(comm)
    q, r = divrem(nrows, nranks)
    nlocal = q + (rank < r ? 1 : 0)
    ilower = rank * q + min(rank, r) + 1
    iupper = ilower + nlocal - 1
    return ilower, iupper
end

is_distributed_comm(comm) = !(comm === nothing) && comm != MPI.COMM_NULL && MPI.Comm_size(comm) > 1

auto_hypre_matrix(::HYPREAlgorithm, A::HYPREMatrix) = A
auto_hypre_vector(::HYPREAlgorithm, b::HYPREVector) = b

function ensure_hypre_initialized(A, b, u0)
    if A isa HYPREMatrix && b isa HYPREVector && (u0 === nothing || u0 isa HYPREVector)
        return nothing
    end
    HYPRE.Init()
    return nothing
end

function auto_hypre_matrix(alg::HYPREAlgorithm, A)
    if !is_distributed_comm(alg.comm)
        return A isa HYPREMatrix ? A : HYPREMatrix(A)
    end
    if !(A isa AbstractMatrix)
        throw(ArgumentError("distributed HYPRE auto-construction requires an AbstractMatrix input"))
    end
    ilower, iupper = local_row_partition(size(A, 1), alg.comm)
    Alocal = A[ilower:iupper, :]
    return HYPREMatrix(alg.comm, Alocal, ilower, iupper)
end

function auto_hypre_vector(alg::HYPREAlgorithm, b)
    if !is_distributed_comm(alg.comm)
        return b isa HYPREVector ? b : HYPREVector(b)
    end
    if !(b isa AbstractVector)
        throw(ArgumentError("distributed HYPRE auto-construction requires an AbstractVector input"))
    end
    ilower, iupper = local_row_partition(length(b), alg.comm)
    blocal = b[ilower:iupper]
    return HYPREVector(alg.comm, blocal, ilower, iupper)
end

# HYPRE's array-like wrappers expose index ranges rather than `size`.
LinearSolve._problem_size(A::HYPREMatrix) = (
    Int(A.iupper - A.ilower + 1), Int(A.jupper - A.jlower + 1),
)
LinearSolve._problem_rows(A::HYPREMatrix) = first(LinearSolve._problem_size(A))
LinearSolve._problem_rows(b::HYPREVector) = Int(b.iupper - b.ilower + 1)

# Overload set_(A|b|u) in order to keep track of "isfresh" for all of them
const LinearCacheHYPRE = LinearCache{<:Any, <:Any, <:Any, <:Any, <:Any, HYPRECache}

LinearSolve._cache_problem_size(cache::LinearCacheHYPRE) =
    getfield(getfield(cache, :cacheval), :problem_size)
function LinearSolve._set_cache_problem_size!(cache::LinearCacheHYPRE, size)
    return setfield!(getfield(cache, :cacheval), :problem_size, size)
end

_compatible_hypre_comms(a, b) = a == b || MPI.Comm_compare(a, b) == MPI.CONGRUENT

function _compatible_hypre_matrix_layout(A::HYPREMatrix, B::HYPREMatrix)
    return (A.ilower, A.iupper, A.jlower, A.jupper) ==
        (B.ilower, B.iupper, B.jlower, B.jupper) && _compatible_hypre_comms(A.comm, B.comm)
end

function _check_hypre_problem_layout(A, b, u; collective::Bool = false)
    matches = (A.ilower, A.iupper) == (b.ilower, b.iupper) &&
        (A.jlower, A.jupper) == (u.ilower, u.iupper) &&
        _compatible_hypre_comms(A.comm, b.comm) && _compatible_hypre_comms(A.comm, u.comm)
    if collective
        matches = MPI.Allreduce(matches, &, A.comm)
    end
    matches || throw(DimensionMismatch("HYPRE inputs must share a communicator and compatible owned ranges."))
    return nothing
end

function _hypre_global_size(A::HYPREMatrix)
    local_rows = max(0, Int(A.iupper - A.ilower + 1))
    local_cols = max(0, Int(A.jupper - A.jlower + 1))
    if is_distributed_comm(A.comm)
        return (
            MPI.Allreduce(local_rows, +, A.comm),
            MPI.Allreduce(local_cols, +, A.comm),
        )
    end
    return (local_rows, local_cols)
end

function LinearSolve._check_solve_problem_sizes(cache::LinearCacheHYPRE, ::Bool)
    _check_hypre_problem_layout(cache.A, cache.b, cache.u)
    resize_state = getfield(cache, :resize_state)
    if resize_state != 0 &&
            LinearSolve._resize_rows(resize_state) == first(LinearSolve._cache_problem_size(cache))
        setfield!(cache, :resize_state, 0)
    end
    return nothing
end

function _check_hypre_cache_assignment_size(cache::LinearCacheHYPRE, name::Symbol, x)
    # A distributed HYPRE wrapper only knows its local range. Reassigning the
    # existing wrapper (or another with the same local layout) is valid, but it
    # must not overwrite the caller/global problem size tracked in the cacheval.
    if name === :A && x isa HYPREMatrix
        old_A = getfield(cache, :A)
        _compatible_hypre_matrix_layout(x, old_A) || throw(
            DimensionMismatch("`cache.A` must keep the current HYPRE matrix layout.")
        )
        resize_rows = LinearSolve._resize_rows(getfield(cache, :resize_state))
        if resize_rows !== nothing
            rows = first(LinearSolve._cache_problem_size(cache))
            rows == resize_rows || throw(
                DimensionMismatch("`cache.A` must have $resize_rows rows after resize!, got $rows.")
            )
        end
        return nothing
    elseif name === :b && x isa HYPREVector
        old_b = getfield(cache, :b)
        (
            (x.ilower, x.iupper) == (old_b.ilower, old_b.iupper) &&
                _compatible_hypre_comms(x.comm, old_b.comm)
        ) || throw(
            DimensionMismatch("`cache.b` must keep the current HYPRE vector layout.")
        )
        resize_rows = LinearSolve._resize_rows(getfield(cache, :resize_state))
        if resize_rows !== nothing
            rows = first(LinearSolve._cache_problem_size(cache))
            rows == resize_rows || throw(
                DimensionMismatch("`cache.b` must have $resize_rows rows after resize!, got $rows.")
            )
        end
        return nothing
    end
    if getfield(cache, :resize_state) == 0
        if name === :A
            expected = LinearSolve._cache_problem_size(cache)
            actual = LinearSolve._problem_size(x)
            actual == expected || throw(DimensionMismatch("`cache.A` must have size $expected, got $actual."))
        elseif name === :b
            expected = first(LinearSolve._cache_problem_size(cache))
            actual = LinearSolve._problem_rows(x)
            actual == expected || throw(DimensionMismatch("`cache.b` must have $expected global rows, got $actual."))
        end
        return nothing
    end
    return LinearSolve._check_cache_assignment_size(cache, name, x)
end

function LinearSolve._reinit_problem_size(cache::LinearCacheHYPRE, A, b, u, full_replacement::Bool)
    if A isa HYPREMatrix
        if full_replacement && b isa HYPREVector && u isa HYPREVector
            _compatible_hypre_comms(A.comm, cache.A.comm) || throw(
                DimensionMismatch("`cache.A` must keep a compatible HYPRE communicator.")
            )
            _check_hypre_problem_layout(A, b, u; collective = true)
            return _hypre_global_size(A)
        end
        _check_hypre_cache_assignment_size(cache, :A, A)
        expected_size = LinearSolve._cache_problem_size(cache)
        if b isa HYPREVector
            _check_hypre_cache_assignment_size(cache, :b, b)
        else
            expected = first(expected_size)
            actual = LinearSolve._problem_rows(b)
            actual == expected || throw(
                DimensionMismatch("`b` must have $expected global rows, got $actual.")
            )
        end
        return expected_size
    elseif b isa HYPREVector
        expected_size = LinearSolve._cache_problem_size(cache)
        actual_size = LinearSolve._problem_size(A)
        actual_size == expected_size || throw(
            DimensionMismatch("`A` must have size $expected_size, got $actual_size.")
        )
        _check_hypre_cache_assignment_size(cache, :b, b)
    else
        LinearSolve._check_linear_problem_sizes(A, b)
    end
    return LinearSolve._problem_size(A)
end

function LinearSolve._check_reinit_b_size(cache::LinearCacheHYPRE, b)
    resize_rows = LinearSolve._resize_rows(getfield(cache, :resize_state))
    actual_rows = first(LinearSolve._cache_problem_size(cache))
    if resize_rows !== nothing && resize_rows != actual_rows
        throw(DimensionMismatch("`cache.A` has $actual_rows rows, but resize! requires $resize_rows."))
    end
    return _check_hypre_cache_assignment_size(cache, :b, b)
end

function LinearSolve._prepare_cache_assignment(
        cache::LinearCacheHYPRE, name::Symbol, x
    )
    if name === :A
        return auto_hypre_matrix(cache.alg, x)
    elseif name === :b || name === :u
        return auto_hypre_vector(cache.alg, x)
    end
    return LinearSolve._convert_cache_field(cache, name, x)
end

function LinearSolve._setproperty!(
        cache::LinearCacheHYPRE, name::Symbol, x, original_x, check_size::Bool
    )
    check_size && _check_hypre_cache_assignment_size(cache, name, original_x)
    x = LinearSolve._prepare_cache_assignment(cache, name, x)
    if name === :A
        if getfield(cache, :resize_state) == 0
            old_A = getfield(cache, :A)
            _compatible_hypre_matrix_layout(x, old_A) || throw(
                DimensionMismatch("`cache.A` must keep the current HYPRE matrix layout.")
            )
        end
        cache.cacheval.isfresh_A = true
        setfield!(cache, :isfresh, true)
        result = setfield!(cache, name, x)
        new_problem_size = original_x isa HYPREMatrix ?
            LinearSolve._cache_problem_size(cache) : LinearSolve._problem_size(original_x)
        LinearSolve._complete_cache_resize!(cache, name, original_x, new_problem_size)
        return result
    elseif name === :b
        if getfield(cache, :resize_state) == 0
            old_A = getfield(cache, :A)
            (
                (old_A.ilower, old_A.iupper) == (x.ilower, x.iupper) &&
                    _compatible_hypre_comms(old_A.comm, x.comm)
            ) || throw(
                DimensionMismatch("HYPRE inputs must share a communicator and compatible owned ranges.")
            )
        end
        cache.cacheval.isfresh_b = true
        setfield!(cache, :isfresh, true)
        result = setfield!(cache, name, x)
        LinearSolve._complete_cache_resize!(cache, name, original_x, nothing)
        return result
    elseif name === :u
        if getfield(cache, :resize_state) == 0
            old_A = getfield(cache, :A)
            (
                (old_A.jlower, old_A.jupper) == (x.ilower, x.iupper) &&
                    _compatible_hypre_comms(old_A.comm, x.comm)
            ) || throw(
                DimensionMismatch("HYPRE inputs must share a communicator and compatible owned ranges.")
            )
        end
        cache.cacheval.isfresh_u = true
        setfield!(cache, :isfresh, true)
        return setfield!(cache, name, x)
    end
    return setfield!(cache, name, x)
end

Base.setproperty!(cache::LinearCacheHYPRE, name::Symbol, x) =
    LinearSolve._setproperty!(cache, name, x, x, true)

# Note:
# SciMLBase.init is overloaded here instead of just LinearSolve.init_cacheval for two
# reasons:
# - HYPREArrays can't really be `deepcopy`d, so that is turned off by default
# - The solution vector/initial guess u0 can't be created with
#   fill!(similar(b, size(A, 2)), false) since HYPREArrays are not AbstractArrays.

function SciMLBase.init(
        prob::LinearProblem, alg::HYPREAlgorithm,
        args...;
        alias = LinearAliasSpecifier(),
        # TODO: Implement eltype for HYPREMatrix in HYPRE.jl? Looks useful
        #       even if it is not AbstractArray.
        abstol = default_tol(
            prob.A isa HYPREMatrix ? HYPRE_Complex :
                eltype(prob.A)
        ),
        reltol = default_tol(
            prob.A isa HYPREMatrix ? HYPRE_Complex :
                eltype(prob.A)
        ),
        # TODO: Implement length() for HYPREVector in HYPRE.jl?
        maxiters::Int = prob.b isa HYPREVector ? 1000 : length(prob.b),
        verbose = LinearVerbosity(SciMLLogging.None()),
        Pl = LinearAlgebra.I,
        Pr = LinearAlgebra.I,
        assumptions = OperatorAssumptions(),
        sensealg = LinearSolveAdjoint(),
        kwargs...
    )
    (; A, b, u0, p) = prob
    if A isa HYPREMatrix
        problem_size = _hypre_global_size(A)
        if !(b isa HYPREVector)
            actual_rows = LinearSolve._problem_rows(b)
            actual_rows == first(problem_size) || throw(
                DimensionMismatch("`A` has $(first(problem_size)) rows, but `b` has $actual_rows rows.")
            )
        end
    else
        b isa HYPREVector || LinearSolve._check_linear_problem_sizes(A, b)
        problem_size = LinearSolve._problem_size(A)
    end

    if haskey(kwargs, :alias_A) || haskey(kwargs, :alias_b)
        aliases = LinearAliasSpecifier()

        if haskey(kwargs, :alias_A)
            message = "`alias_A` keyword argument is deprecated, to set `alias_A`,
            please use an LinearAliasSpecifier, e.g. `solve(prob, alias = LinearAliasSpecifier(alias_A = true))"
            Base.depwarn(message, :init)
            Base.depwarn(message, :solve)
            aliases = LinearAliasSpecifier(alias_A = values(kwargs).alias_A)
        end

        if haskey(kwargs, :alias_b)
            message = "`alias_b` keyword argument is deprecated, to set `alias_b`,
            please use an LinearAliasSpecifier, e.g. `solve(prob, alias = LinearAliasSpecifier(alias_b = true))"
            Base.depwarn(message, :init)
            Base.depwarn(message, :solve)
            aliases = LinearAliasSpecifier(
                alias_A = aliases.alias_A, alias_b = values(kwargs).alias_b
            )
        end
    else
        if alias isa Bool
            aliases = LinearAliasSpecifier(alias = alias)
        else
            aliases = alias
        end
    end

    if isnothing(aliases.alias_A)
        alias_A = false
    else
        alias_A = aliases.alias_A
    end

    if isnothing(aliases.alias_b)
        alias_b = false
    else
        alias_b = aliases.alias_b
    end

    if verbose isa Bool
        #@warn "Using `true` or `false` for `verbose` is being deprecated. Please use a `LinearVerbosity` type to specify verbosity settings.
        # For details see the verbosity section of the common solver options documentation page."
        init_cache_verb = verbose
        if verbose
            verb_spec = LinearVerbosity()
        else
            verb_spec = LinearVerbosity(SciMLLogging.None())
        end
    elseif verbose isa SciMLLogging.AbstractVerbosityPreset
        verb_spec = LinearVerbosity(verbose)
        init_cache_verb = verb_spec
    else
        verb_spec = verbose
        init_cache_verb = verb_spec
    end

    # Auto-construction of HYPREMatrix/HYPREVector touches MPI inside HYPRE.jl.
    ensure_hypre_initialized(A, b, u0)
    A = auto_hypre_matrix(alg, A)
    b = auto_hypre_vector(alg, b)
    u0 = u0 === nothing ? nothing : auto_hypre_vector(alg, u0)
    _check_hypre_problem_layout(A, b, u0 === nothing ? b : u0; collective = true)

    # Create solution vector/initial guess
    if u0 === nothing
        u0 = zero(b)
    end

    # Initialize internal alg cache
    cacheval = init_cacheval(
        alg, A, b, u0, Pl, Pr, maxiters, abstol, reltol, init_cache_verb,
        assumptions
    )
    setfield!(cacheval, :problem_size, problem_size)
    Tc = typeof(cacheval)
    isfresh = true
    precsisfresh = false
    cache = LinearCache{
        typeof(A), typeof(b), typeof(u0), typeof(p), typeof(alg), Tc,
        typeof(Pl), typeof(Pr), typeof(reltol), typeof(verb_spec),
        typeof(__issquare(assumptions)), typeof(sensealg), Nothing,
    }(
        A, b, u0, p, alg, cacheval, isfresh, precsisfresh, Pl, Pr, abstol, reltol,
        maxiters, verb_spec, assumptions, sensealg, nothing, alias_A, 0
    )
    return cache
end

# Solvers whose constructor requires passing the MPI communicator
const COMM_SOLVERS = Union{
    HYPRE.BiCGSTAB, HYPRE.FlexGMRES, HYPRE.GMRES, HYPRE.ParaSails,
    HYPRE.PCG,
}
create_solver(::Type{S}, comm) where {S <: COMM_SOLVERS} = S(comm)

# Solvers whose constructor should not be passed the MPI communicator
const NO_COMM_SOLVERS = Union{HYPRE.BoomerAMG, HYPRE.Hybrid, HYPRE.ILU}
create_solver(::Type{S}, comm) where {S <: NO_COMM_SOLVERS} = S()

function hypre_retcode(
        cache::LinearCache, resid, iters::Integer; convergence_error::Bool = false
    )
    if !isfinite(resid)
        return SciMLBase.ReturnCode.Failure
    end

    tol = max(abs(float(cache.abstol)), abs(float(cache.reltol)))
    if !convergence_error && resid <= tol
        return SciMLBase.ReturnCode.Success
    elseif iters >= cache.maxiters
        return SciMLBase.ReturnCode.MaxIters
    else
        return SciMLBase.ReturnCode.ConvergenceFailure
    end
end

function create_solver(alg::HYPREAlgorithm, cache::LinearCache)
    # If the solver is already instantiated, return it directly
    if alg.solver isa HYPRE.HYPRESolver
        return alg.solver
    end

    # Otherwise instantiate
    if !(alg.solver <: Union{COMM_SOLVERS, NO_COMM_SOLVERS})
        throw(ArgumentError("unknown or unsupported HYPRE solver: $(alg.solver)"))
    end
    comm = cache.cacheval.A.comm # communicator from the matrix
    solver = create_solver(alg.solver, comm)

    # Construct solver options
    verbose = verbosity_to_int(cache.verbose.HYPRE_verbosity)
    solver_options = (;
        AbsoluteTol = cache.abstol,
        MaxIter = cache.maxiters,
        PrintLevel = verbose,
        Tol = cache.reltol,
    )

    # Preconditioner (uses Pl even though it might not be a *left* preconditioner just *a*
    # preconditioner)
    if !(cache.Pl isa LinearAlgebra.UniformScaling)
        precond = if cache.Pl isa HYPRESolver
            cache.Pl
        elseif cache.Pl isa DataType && cache.Pl <: HYPRESolver
            create_solver(cache.Pl, comm)
        else
            throw(ArgumentError("unknown HYPRE preconditioner $(cache.Pl)"))
        end
        solver_options = merge(solver_options, (; Precond = precond))
    end

    # Filter out some options that are not supported for some solvers
    if solver isa HYPRE.Hybrid
        # Rename MaxIter to PCGMaxIter
        MaxIter = solver_options.MaxIter
        ks = filter(x -> x !== :MaxIter, keys(solver_options))
        solver_options = NamedTuple{ks}(solver_options)
        solver_options = merge(solver_options, (; PCGMaxIter = MaxIter))
    elseif solver isa HYPRE.BoomerAMG || solver isa HYPRE.ILU
        # Remove AbsoluteTol, Precond
        ks = filter(x -> !in(x, (:AbsoluteTol, :Precond)), keys(solver_options))
        solver_options = NamedTuple{ks}(solver_options)
    end

    # Set the options
    HYPRE.Internals.set_options(solver, pairs(solver_options))

    return solver
end

# TODO: How are args... and kwargs... supposed to be used here?
@inline function SciMLBase.solve!(cache::LinearCache, alg::HYPREAlgorithm, args...; kwargs...)
    LinearSolve._check_solve_problem_sizes(cache, false)
    return LinearSolve._solve_checked!(cache, alg, args...; kwargs...)
end
LinearSolve._checks_solve_problem_sizes(::HYPREAlgorithm) = true

function LinearSolve._solve_checked!(cache::LinearCache, alg::HYPREAlgorithm, args...; kwargs...)
    # It is possible to reach here without HYPRE.Init() being called if HYPRE structures are
    # only to be created here internally (i.e. when cache.A::SparseMatrixCSC and not a
    # ::HYPREMatrix created externally by the user). Be nice to the user and call it :)
    if !(
            cache.A isa HYPREMatrix || cache.b isa HYPREVector || cache.u isa HYPREVector ||
                alg.solver isa HYPRESolver
        )
        HYPRE.Init()
    end

    # Move matrix and vectors to HYPRE, if not already provided as HYPREArrays
    hcache = cache.cacheval
    if hcache.isfresh_A || hcache.A === nothing
        hcache.A = cache.A isa HYPREMatrix ? cache.A : HYPREMatrix(cache.A)
        hcache.isfresh_A = false
    end
    if hcache.isfresh_b || hcache.b === nothing
        hcache.b = cache.b isa HYPREVector ? cache.b : HYPREVector(cache.b)
        hcache.isfresh_b = false
    end
    if hcache.isfresh_u || hcache.u === nothing
        hcache.u = cache.u isa HYPREVector ? cache.u : HYPREVector(cache.u)
        hcache.isfresh_u = false
    end

    # Create the solver.
    if hcache.solver === nothing
        hcache.solver = create_solver(alg, cache)
    end

    # Done with cache updates; set it
    cache.cacheval = hcache
    cache.isfresh = false

    # Solve!
    convergence_error = false
    try
        HYPRE.solve!(hcache.solver, hcache.u, hcache.A, hcache.b)
    catch err
        if err isa HYPREError && (err.ierr & HYPRE_ERROR_CONV) != 0
            convergence_error = true
        else
            rethrow()
        end
    end

    # Copy back if the output is not HYPREVector
    if cache.u !== hcache.u
        @assert !(cache.u isa HYPREVector)
        copy!(cache.u, hcache.u)
    end

    # Note: Inlining SciMLBase.build_linear_solution(alg, u, resid, nothing; retcode, iters)
    # since some of the functions used in there does not play well with HYPREVector.

    T = cache.u isa HYPREVector ? HYPRE_Complex : eltype(cache.u) # eltype(u)
    N = 1 # length((size(u)...,))
    resid = HYPRE.GetFinalRelativeResidualNorm(hcache.solver)
    iters = Int(HYPRE.GetNumIterations(hcache.solver))
    retc = hypre_retcode(cache, resid, iters; convergence_error)
    stats = nothing

    ret = SciMLBase.LinearSolution{
        T, N, typeof(cache.u), typeof(resid), typeof(alg),
        Nothing, typeof(stats),
    }(
        cache.u, resid, alg, retc,
        iters, nothing, stats
    )

    return ret
end

# HYPREArrays are not AbstractArrays so perform some type-piracy
function SciMLBase.LinearProblem(
        A::HYPREMatrix, b::HYPREVector,
        p = SciMLBase.NullParameters();
        u0::Union{HYPREVector, Nothing} = nothing, kwargs...
    )
    return LinearProblem{true}(A, b, p; u0 = u0, kwargs)
end

end # module LinearSolveHYPRE

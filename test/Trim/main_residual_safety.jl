using LinearSolve
using SciMLLogging: WarnLevel

const A = [4.0 1.0; 1.0 3.0]
const alg = LUFactorization(; residualsafety = true)
const cache = init(
    LinearProblem(A, [6.0, 7.0]), alg;
    abstol = 0.25, reltol = 0.0, verbose = LinearVerbosity(residual_safety = WarnLevel())
)

# The candidates depend on `argv` so the residual check can't be constant folded.
function (@main)(argv::Vector{String})::Cint
    x = parse(Float64, argv[1])
    check(y) = LinearSolve._check_residual_safety(cache, alg, A, y; iters = 7, resid = 1.25)

    isnothing(check([x, 2x])) || return 1

    failed = check([2x, 2x])
    isnothing(failed) && return 2
    failed.retcode === ReturnCode.APosterioriSafetyFailure || return 3
    failed.iters == 7 && failed.resid == 1.25 || return 4
    return 0
end

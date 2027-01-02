using LinearSolve, SparseArrays, Sparspak, Test
using IntervalArithmetic: bounds, emptyinterval, interval, nai

@testset "Sparspak interval solution return code" begin
    A = spdiagm(0 => [interval(2.0)])
    alg = SparspakFactorization()
    for upper in (Inf, 4.0)
        b = [interval(2.0, upper)]
        sol = solve(LinearProblem(A, b), alg)
        @test sol.retcode == ReturnCode.Success
        @test bounds(only(sol.u)) == (1.0, upper / 2)
    end
    sol = solve(LinearProblem(A, [emptyinterval(Float64)]), alg)
    @test sol.retcode == ReturnCode.Failure
end

@testset "Sparspak complex interval output validation" begin
    ext = Base.get_extension(LinearSolve, :LinearSolveSparspakIntervalArithmeticExt)
    valid = interval(1.0, Inf)
    @test ext.is_valid(complex(valid, interval(2.0)))
    for invalid in (nai(), emptyinterval(Float64))
        @test !ext.is_valid(complex(valid, invalid))
        @test !ext.is_valid(complex(invalid, valid))
    end
end

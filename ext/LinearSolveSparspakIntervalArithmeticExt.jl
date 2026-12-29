module LinearSolveSparspakIntervalArithmeticExt

using IntervalArithmetic: Interval, isempty_interval, isnai

is_valid(x) = isfinite(x)
is_valid(x::Union{Interval, Complex{<:Interval}}) = !isnai(x) && !isempty_interval(x)

end

module LinearSolveSparspakIntervalArithmeticExt

using IntervalArithmetic: Interval, isempty_interval, isnai

is_valid(x) = isfinite(x)
is_valid(x::Interval) = !isnai(x) && !isempty_interval(x)
is_valid(x::Complex{<:Interval}) = is_valid(real(x)) && is_valid(imag(x))

end

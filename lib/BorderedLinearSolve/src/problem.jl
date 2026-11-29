"""
    BorderedLinearProblem(J, b, c, d, f, g)

The bordered system

```
┌      ┐┌   ┐   ┌   ┐
│ J  b ││ v │ = │ f │
│ c' d ││ σ │   │ g │
└      ┘└   ┘   └   ┘
```

`f` is the state, and may be any array. For a 2D problem it is natural to keep the
state as a matrix, and nothing here requires it to be flattened into a vector.

`b` and `c` live in the same space as the state, so for a width-1 border they have the
same shape as `f`, and `d` and `g` are scalars.

For a border of width `m > 1`, pass `b` and `c` as a tuple (or vector) of `m` states,
`d` as an `m x m` matrix and `g` as a length-`m` vector or tuple, or an `m x 1` matrix.
Tuple entries are promoted to a common numeric type. The width is taken from the
structure of `b` and `c`, since a state can itself be a matrix.

`J` is only ever applied and solved against, so it can be a matrix or a matrix-free
operator. For a vector state of length `n`, a matrix or `SciMLOperators` operator `J` must
be `n x n`. On a state of another shape, `J` acts on that shape, and its size is left to
the algorithm.

Every part is checked against the state and the border width, and a mismatch throws a
`DimensionMismatch`.
"""
struct BorderedLinearProblem{TJ, Tb, Tc, Td, Tf, Tg}
    J::TJ
    b::Tb
    c::Tc
    d::Td
    f::Tf
    g::Tg

    function BorderedLinearProblem(J, b, c, d, f, g)
        if _border_width(b) > 1 && !(d isa AbstractArray) && applicable(Array, d)
            d = Array(d)
        end
        rhs = _check_problem_sizes(J, b, c, d, f, g)
        # Retain the public array and tuple representations. Materialize other sized
        # iterables once so they can also be used with repeated solves.
        stored_g = g isa Union{Number, AbstractArray, Tuple} ? g : rhs
        return new{
            typeof(J), typeof(b), typeof(c), typeof(d), typeof(f), typeof(stored_g),
        }(J, b, c, d, f, stored_g)
    end
end

_check_problem_sizes(prob::BorderedLinearProblem) =
    _check_problem_sizes(prob.J, prob.b, prob.c, prob.d, prob.f, prob.g)

function _check_problem_sizes(J, b, c, d, f, g)
    mb, mc = _border_width(b), _border_width(c)
    mb == mc || throw(DimensionMismatch("b has border width $mb but c has $mc"))
    # A vector state goes to `LinearSolve` with `J` as it is, so there `J` must be n x n.
    if f isa AbstractVector && J isa Union{AbstractMatrix, AbstractSciMLOperator}
        _check_jacobian_size(J, length(f))
    end
    for (name, x) in (("b", b), ("c", c)), (i, xi) in enumerate(_border_parts(x))
        size(xi) == size(f) || throw(
            DimensionMismatch(
                "$name[$i] has size $(size(xi)), expected $(size(f)) to match the state"
            )
        )
    end
    if mb == 1
        d isa Number || throw(
            DimensionMismatch("d is a $(summary(d)), expected a scalar for a width-1 border")
        )
    else
        d isa AbstractMatrix && size(d) == (mb, mb) || throw(
            DimensionMismatch("d is a $(summary(d)), expected a matrix of size ($mb, $mb) to match the border width")
        )
    end
    return _normalize_border_rhs(g, mb)
end

function _check_jacobian_size(J, n)
    size(J) == (n, n) || throw(
        DimensionMismatch("J has size $(size(J)), expected ($n, $n) to match the state")
    )
    return nothing
end

# A single state of any shape is a width-1 border. A tuple, or a vector whose elements
# are themselves arrays, is an explicit wide border.
_border_width(b) = 1
_border_width(b::Tuple) = length(b)
_border_width(b::AbstractVector{<:AbstractArray}) = length(b)

_border_parts(b) = (b,)
_border_parts(b::Tuple) = b
_border_parts(b::AbstractVector{<:AbstractArray}) = b

function _normalize_border_rhs(g, m)
    if m == 1
        g isa Number || throw(
            DimensionMismatch("g is a $(summary(g)), expected a scalar for a width-1 border")
        )
        return g
    end
    rhs = g
    if !(g isa AbstractArray) && applicable(length, g) && applicable(iterate, g) && length(g) == m
        rhs = collect(g)
    end
    if rhs isa AbstractMatrix && size(rhs) == (m, 1)
        rhs = vec(rhs)
    end
    rhs isa AbstractVector && length(rhs) == m || throw(
        DimensionMismatch("g is a $(summary(g)), expected a length-$m vector or tuple, or a ($m, 1) matrix")
    )
    return isconcretetype(eltype(rhs)) ? rhs : collect(promote(rhs...))
end

"""
    BorderedLinearSolution(v, σ, retcode)

`v` solves the state block and has the same shape as the state. `σ` solves the border
block, a scalar for a width-1 border. `retcode` is the `ReturnCode` of the underlying
`LinearSolve` solve, so a failure in the inner solver is visible rather than absorbed.
"""
struct BorderedLinearSolution{Tv, Tσ}
    v::Tv
    σ::Tσ
    retcode::SciMLBase.ReturnCode.T
end

SciMLBase.successful_retcode(sol::BorderedLinearSolution) =
    SciMLBase.successful_retcode(sol.retcode)

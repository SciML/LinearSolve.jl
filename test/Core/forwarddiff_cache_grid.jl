using LinearSolve, ForwardDiff, LinearAlgebra, Test
using StaticArrays: SMatrix

const grid_algorithms = (
    :lu => LUFactorization, :generic_lu => GenericLUFactorization,
    :qr => QRFactorization, :gmres => KrylovJL_GMRES,
)
const grid_operands = (:dense_dual, :dense_primal, :static_primal, :static_dual)
const grid_sequences = (
    :initial, :caller_before_first, :caller_after_first, :assign_A,
    :assign_then_cache_edit, :assign_then_caller_edit, :edit_old_after_replacement,
    :cache_edit_fresh, :fresh_again, :assign_B, :assign_A_clear_fresh,
    :assign_partials_clear_fresh, :reinit_B, :reinit_A, :reinit_A_reuse,
    :reinit_p, :reinit_p_reuse, :reinit_Abp_reuse,
)
const grid_initial = [2.0 1.0; 1.0 3.0]
const grid_replacement = [5.0 1.0; 1.0 4.0]
const grid_initial_partials = [1.0 0.0; 0.0 0.0]
const grid_replacement_partials = [2.0 0.0; 0.0 0.0]

function grid_matrix(kind, values, derivatives)
    A = kind in (:dense_dual, :static_dual) ? ForwardDiff.Dual.(values, derivatives) : copy(values)
    return kind in (:static_primal, :static_dual) ? SMatrix{2, 2}(A) : A
end

function grid_case(make_alg, kind, alias_A, operation)
    if kind in (:static_primal, :static_dual) && operation in (
            :caller_before_first, :caller_after_first, :assign_then_cache_edit,
            :assign_then_caller_edit, :edit_old_after_replacement, :cache_edit_fresh,
        )
        return nothing
    end
    A = grid_matrix(kind, grid_initial, grid_initial_partials)
    A2 = grid_matrix(kind, grid_replacement, grid_replacement_partials)
    b = ForwardDiff.Dual.([1.0, 2.0], [1.0, 0.0])
    b2 = ForwardDiff.Dual.([2.0, 1.0], [0.0, 1.0])
    calls = Ref(0)
    precs = (A, p) -> begin
        calls[] += 1
        (I, I)
    end
    alg = make_alg === KrylovJL_GMRES ? make_alg(; precs, ldiv = false) : make_alg()
    cache = init(LinearProblem(A, b, 1.0; u0 = zeros(eltype(b), 2)), alg; alias = LinearAliasSpecifier(; alias_A))
    if operation === :caller_before_first
        A[1, 1] = 7.0
    elseif operation !== :initial
        solve!(cache)
    end
    if operation === :caller_after_first
        A[1, 1] = 7.0
    elseif operation === :assign_A
        cache.A = A2
    elseif operation === :assign_then_cache_edit
        cache.A = A2
        cache.A[1, 1] = convert(eltype(A2), 6.0)
    elseif operation === :assign_then_caller_edit
        cache.A = A2
        A2[1, 1] = 88.0
    elseif operation === :edit_old_after_replacement
        cache.A = A2
        solve!(cache)
        A[1, 1] = 88.0
    elseif operation === :cache_edit_fresh
        copyto!(cache.A, A2)
        cache.isfresh = true
    elseif operation === :fresh_again
        cache.isfresh = true
    elseif operation === :assign_B
        cache.b = b2
    elseif operation === :assign_A_clear_fresh
        cache.A = A2
        cache.isfresh = false
    elseif operation === :assign_partials_clear_fresh
        cache.A = grid_matrix(kind, grid_initial, zeros(2, 2))
        cache.isfresh = false
    elseif operation === :reinit_B
        reinit!(cache; b = b2, reuse_precs = true)
    elseif operation === :reinit_A
        reinit!(cache; A = A2)
    elseif operation === :reinit_A_reuse
        reinit!(cache; A = A2, reuse_precs = true)
    elseif operation === :reinit_p
        reinit!(cache; p = 2.0)
    elseif operation === :reinit_p_reuse
        reinit!(cache; p = 2.0, reuse_precs = true)
    elseif operation === :reinit_Abp_reuse
        reinit!(cache; A = A2, b = b2, p = 2.0, reuse_precs = true)
    end
    result = solve!(cache)
    return (
        values = ForwardDiff.value.(result.u),
        derivatives = [ForwardDiff.partials(y, 1) for y in result.u],
        calls = calls[], retcode = result.retcode,
    )
end

# Solve the two-by-two system and its sensitivity with the closed-form inverse.
function grid_expected(kind, A, dA, b = [1.0, 2.0], db = [1.0, 0.0])
    inverse = [A[2, 2] -A[1, 2]; -A[2, 1] A[1, 1]] /
        (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
    u = inverse * b
    du = kind in (:dense_dual, :static_dual) ? inverse * (db - dA * u) : inverse * db
    return u, du
end

function test_grid_case(alg, kind, alias_A, operation, expected; calls = nothing)
    return @testset "$operation" begin
        result = grid_case(alg, kind, alias_A, operation)
        @test SciMLBase.successful_retcode(result.retcode)
        @test result.values ≈ expected[1]
        @test result.derivatives ≈ expected[2]
        if calls !== nothing
            @test result.calls == calls
        end
    end
end

@testset "ForwardDiff cache sequence grid" begin
    @testset "$name / $kind / alias_A=$alias_A" for (name, alg) in grid_algorithms,
            kind in grid_operands, alias_A in (false, true)
        initial = grid_expected(kind, grid_initial, grid_initial_partials)
        replacement = grid_expected(kind, grid_replacement, grid_replacement_partials)
        new_b = [2.0, 1.0]
        new_db = [0.0, 1.0]
        rhs = grid_expected(kind, grid_initial, grid_initial_partials, new_b, new_db)
        combined = grid_expected(kind, grid_replacement, grid_replacement_partials, new_b, new_db)
        gmres = name === :gmres
        for (operation, expected, count) in (
                (:initial, initial, 1), (:assign_A, replacement, 2),
                (:assign_B, rhs, 1), (:reinit_B, rhs, 1),
                (:reinit_p, initial, 2), (:reinit_p_reuse, initial, 1),
                (:reinit_A, replacement, 2), (:reinit_A_reuse, replacement, 1),
                (:reinit_Abp_reuse, combined, 1),
            )
            test_grid_case(alg, kind, alias_A, operation, expected; calls = gmres ? count : nothing)
        end

        if kind in (:static_primal, :static_dual) || kind === :dense_dual || !alias_A || gmres
            test_grid_case(alg, kind, alias_A, :fresh_again, initial)
        end
        if gmres
            test_grid_case(alg, kind, alias_A, :assign_A_clear_fresh, replacement)
        end
        if name !== :generic_lu || kind in (:dense_primal, :static_primal)
            test_grid_case(
                alg, kind, alias_A, :assign_partials_clear_fresh,
                grid_expected(kind, grid_initial, zeros(2, 2))
            )
        end
        if kind in (:dense_primal, :dense_dual)
            test_grid_case(alg, kind, alias_A, :cache_edit_fresh, replacement)
            edited = copy(grid_replacement)
            edited[1, 1] = 6.0
            test_grid_case(
                alg, kind, alias_A, :assign_then_cache_edit,
                grid_expected(kind, edited, zeros(2, 2))
            )

            edited[1, 1] = 88.0
            caller_edit = alias_A ? grid_expected(kind, edited, zeros(2, 2)) : replacement
            test_grid_case(alg, kind, alias_A, :assign_then_caller_edit, caller_edit)
            if !alias_A
                test_grid_case(alg, kind, alias_A, :caller_before_first, initial)
            end
            if gmres
                test_grid_case(alg, kind, alias_A, :edit_old_after_replacement, replacement)
            end
        end
    end
end

@testset "Structured Dual matrices refresh their derivatives" begin
    M = [2.0 1.0; 1.0 3.0]
    dA = [1.0 0.0; 0.0 0.0]
    b = [ForwardDiff.Dual(1.0, 1.0), ForwardDiff.Dual(2.0, 0.0)]
    @testset "$wrapper" for wrapper in (Symmetric, Hermitian, Diagonal, Tridiagonal)
        A = wrapper(ForwardDiff.Dual.(M, dA))
        cache = init(LinearProblem(A, b), KrylovJL_GMRES())
        u, du = grid_expected(:dense_dual, Matrix(wrapper(M)), dA)
        for fresh in (false, true)
            fresh && (cache.isfresh = true)
            result = solve!(cache)
            @test ForwardDiff.value.(result.u) ≈ u
            @test [ForwardDiff.partials(y, 1) for y in result.u] ≈ du
        end
    end
end

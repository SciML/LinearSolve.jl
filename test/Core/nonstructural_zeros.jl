using LinearSolve, SparseArrays, LinearAlgebra, Sparspak, Test

# A family of sparse matrices sharing a FIXED stored sparsity pattern, where many
# stored entries are zero in every step (persistently dead) and a few "wobble"
# (zero in some steps, nonzero in others) -- the regime the
# `nonstructural_zeros` operator assumption targets.
function pz_pattern(n)
    I = Int[]
    J = Int[]
    for j in 1:n
        for i in max(1, j - 1):min(n, j + 1)
            push!(I, i)
            push!(J, j)
        end
        j <= n - 2 && (push!(I, j + 2); push!(J, j))
    end
    return sparse(I, J, ones(length(I)), n, n)
end

function pz_step(P, n, step; wobble_cols = (2, 5), singular = false)
    cp = SparseArrays.getcolptr(P)
    rv = rowvals(P)
    nz = zeros(length(rv))
    @inbounds for j in 1:n
        for p in cp[j]:(cp[j + 1] - 1)
            i = rv[p]
            if singular && j == 1
                nz[p] = 0.0   # zero the whole first column => structurally singular
            elseif i == j
                nz[p] = 4.0
            elseif abs(i - j) == 1
                nz[p] = -1.0
            elseif i == j + 2
                nz[p] = (j in wobble_cols) ? (isodd(step + j) ? 0.0 : 0.3) : 0.0
            end
        end
    end
    return SparseMatrixCSC(n, n, copy(cp), copy(rv), nz)
end

reduction(cache) = cache.cacheval.sparse_reduction

@testset "nonstructural_zeros (sparse reduction)" begin
    n = 12
    P = pz_pattern(n)
    nsteps = 8
    mats = [pz_step(P, n, s) for s in 1:nsteps]
    b = collect(1.0:n)
    refs = [Matrix(A) \ b for A in mats]

    @test count(iszero, nonzeros(mats[1])) > 0
    @test all(A -> SparseArrays.getcolptr(A) == SparseArrays.getcolptr(mats[1]), mats)

    @testset "force on: correctness + caching" begin
        cache = init(
            LinearProblem(copy(mats[1]), copy(b));
            assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Persistent)
        )
        for (i, A) in enumerate(mats)
            cache.A = copy(A)
            cache.b = copy(b)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ refs[i] rtol = 1.0e-8
        end
        red = reduction(cache)
        @test red.active
        @test length(red.keep) < length(red.mask)          # dropped persistent zeros
        @test red.nanalyze <= 4                              # bounded widenings, not per-step
        @test red.nrefactor >= nsteps - red.nanalyze
        a0 = red.nanalyze                                    # converged: no further widening
        for A in mats
            cache.A = copy(A)
            cache.b = copy(b)
            solve!(cache)
        end
        @test red.nanalyze == a0
    end

    @testset "force off: inactive, matches plain solve" begin
        cache = init(
            LinearProblem(copy(mats[1]), copy(b));
            assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.None)
        )
        for (i, A) in enumerate(mats)
            cache.A = copy(A)
            cache.b = copy(b)
            @test solve!(cache).u ≈ refs[i] rtol = 1.0e-8
        end
        @test !reduction(cache).active
    end

    @testset "auto-detect from the starting matrix" begin
        # many stored zeros => activates
        on = init(LinearProblem(copy(mats[1]), copy(b)))            # default assumptions = auto
        solve!(on)
        @test reduction(on).active
        # tight matrix (no stored zeros) => stays inactive (no overhead, bit-identical)
        tight = dropzeros(copy(mats[1]))
        off = init(LinearProblem(tight, copy(b)))
        solve!(off)
        @test !reduction(off).active
    end

    @testset "reduced operand reaches the singular QR fallback" begin
        sing = [pz_step(P, n, s; singular = true) for s in 1:3]
        cache = init(
            LinearProblem(copy(sing[1]), copy(b));
            assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Persistent)
        )
        for A in sing
            cache.A = copy(A)
            cache.b = copy(b)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success          # QR fallback, not an error
            @test cache.cacheval.fell_back_to_qr             # the LU→QR fallback fired
            @test reduction(cache).active
            # the reduced pattern is smaller than the full stored pattern, and that
            # is the operand the swap hands to the LU attempt AND the QR fallback
            @test length(reduction(cache).keep) < length(reduction(cache).mask)
        end
    end

    @testset "reduced-operand swap is restored when the sub-solve throws" begin
        @testset "sparse LU" begin
            cache = init(
                LinearProblem(copy(mats[1]), copy(b));
                assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Persistent)
            )
            @test solve!(cache).u ≈ refs[1] rtol = 1.0e-8
            @test reduction(cache).active
            @test cache.A !== reduction(cache).reduced

            cache.A = copy(mats[2])
            origA = cache.A
            cache.b = ones(n + 1)
            @test_throws BoundsError solve!(cache)
            @test cache.A === origA
            @test nnz(cache.A) == nnz(mats[2])

            cache.b = copy(b)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ refs[2] rtol = 1.0e-8
        end

        @testset "sparse LU -> QR fallback" begin
            sing = [pz_step(P, n, s; singular = true) for s in 1:2]
            cache = init(
                LinearProblem(copy(sing[1]), copy(b));
                assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Persistent)
            )
            @test solve!(cache).retcode == ReturnCode.Success
            @test cache.cacheval.fell_back_to_qr

            cache.A = copy(sing[2])
            origA = cache.A
            cache.b = ones(n + 1)
            @test_throws DimensionMismatch solve!(cache)
            @test cache.A === origA
            @test nnz(cache.A) == nnz(sing[2])

            cache.b = copy(b)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            fresh = solve(
                LinearProblem(copy(sing[2]), copy(b));
                assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Persistent)
            )
            @test sol.u ≈ fresh.u rtol = 1.0e-8
        end
    end

    @testset "Present forces per-solve dropzeros from the start" begin
        cache = init(
            LinearProblem(copy(mats[1]), copy(b));
            assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Present)
        )
        for (i, A) in enumerate(mats)
            cache.A = copy(A)
            cache.b = copy(b)
            @test solve!(cache).u ≈ refs[i] rtol = 1.0e-8
        end
        red = reduction(cache)
        @test red.active
        @test !red.cache_union          # per-solve from the first solve, no union caching
    end

    @testset "inconsistent zeros: auto deactivates, Present drops per solve" begin
        # Fixed stored pattern = diagonal + 5 super-diagonal bands, but each step
        # only ONE band is nonzero (rotating). Under Auto the union grows past
        # NONPERSISTENT_ZERO_FRACTION, so Auto deactivates to preserve symbolic reuse
        # on the full pattern. Under Present, per-solve dropzeros stays active.
        m = 16
        bands = 1:5
        I = Int[]
        J = Int[]
        for j in 1:m
            push!(I, j); push!(J, j)
            for d in bands
                j + d <= m && (push!(I, j + d); push!(J, j))
            end
        end
        Pin = sparse(I, J, ones(length(I)), m, m)
        function inc_step(P, m, step)
            cp = SparseArrays.getcolptr(P)
            rv = rowvals(P)
            nz = zeros(length(rv))
            active_band = (step % 5) + 1
            @inbounds for j in 1:m
                for p in cp[j]:(cp[j + 1] - 1)
                    i = rv[p]
                    nz[p] = i == j ? 10.0 : (i - j == active_band ? -1.0 : 0.0)
                end
            end
            return SparseMatrixCSC(m, m, copy(cp), copy(rv), nz)
        end
        steps = [inc_step(Pin, m, s) for s in 0:11]
        bin = collect(1.0:m)
        cache = init(LinearProblem(copy(steps[1]), copy(bin)))   # auto
        nanalyze_at_deactivate = nothing
        for A in steps
            cache.A = copy(A)
            cache.b = copy(bin)
            sol = solve!(cache)
            @test sol.u ≈ Matrix(A) \ bin rtol = 1.0e-8
            red = reduction(cache)
            if !red.active && nanalyze_at_deactivate === nothing
                nanalyze_at_deactivate = red.nanalyze
            end
        end
        red = reduction(cache)
        @test !red.active
        @test nanalyze_at_deactivate !== nothing
        @test red.nanalyze == nanalyze_at_deactivate

        cpresent = init(
            LinearProblem(copy(steps[1]), copy(bin));
            assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Present)
        )
        for A in steps
            cpresent.A = copy(A)
            cpresent.b = copy(bin)
            @test solve!(cpresent).u ≈ Matrix(A) \ bin rtol = 1.0e-8
        end
        rpresent = reduction(cpresent)
        @test rpresent.active
        @test !rpresent.cache_union
        @test rpresent.nanalyze == length(steps)
    end

    @testset "standalone sparse solvers apply the reduction" begin
        algs = Any[PureKLUFactorization(), KLUFactorization()]
        Base.USE_GPL_LIBS && push!(algs, UMFPACKFactorization())
        @testset "$(nameof(typeof(alg)))" for alg in algs
            cache = init(
                LinearProblem(copy(mats[1]), copy(b)), alg;
                assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Persistent)
            )
            @test cache.sparse_reduction !== nothing
            for (i, A) in enumerate(mats)
                cache.A = copy(A)
                cache.b = copy(b)
                @test solve!(cache).u ≈ refs[i] rtol = 1.0e-8
            end
            red = cache.sparse_reduction
            @test red.active
            @test length(red.keep) < length(red.mask)   # reduction really happened
        end
        # force off => standalone reduction inactive, plain solve
        coff = init(
            LinearProblem(copy(mats[1]), copy(b)), PureKLUFactorization();
            assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.None)
        )
        solve!(coff)
        @test !coff.sparse_reduction.active
    end

    @testset "reduced operand owns its buffers ($nz)" for nz in (
            NonstructuralZeros.Persistent, NonstructuralZeros.Present,
        )
        cache = init(
            LinearProblem(copy(mats[1]), copy(b)), PureKLUFactorization();
            assumptions = OperatorAssumptions(true; nonstructural_zeros = nz)
        )
        @test solve!(cache).u ≈ refs[1] rtol = 1.0e-8
        A = cache.A
        red = cache.sparse_reduction
        @test red.active
        reduced = red.reduced
        @test nonzeros(reduced) !== nonzeros(A)
        @test rowvals(reduced) !== rowvals(A)
        @test SparseArrays.getcolptr(reduced) !== SparseArrays.getcolptr(A)
        before = copy(nonzeros(reduced))
        fill!(nonzeros(A), 0.0)
        @test nonzeros(reduced) == before
    end

    @testset "non-square least-squares (default sparse QR) drops zeros" begin
        m, k = 14, 9
        rows = Int[]
        cols = Int[]
        for j in 1:k, i in (j, j + 1, j + 5)
            i <= m && (push!(rows, i); push!(cols, j))
        end
        Pr = sparse(rows, cols, ones(length(rows)), m, k)
        function ls_step(P, s)
            cp = SparseArrays.getcolptr(P)
            rv = rowvals(P)
            nz = zeros(length(rv))
            for j in 1:size(P, 2), p in cp[j]:(cp[j + 1] - 1)
                i = rv[p]
                nz[p] = i == j ? 3.0 : (i == j + 1 ? 1.0 : (j == 2 && isodd(s) ? 0.5 : 0.0))
            end
            return SparseMatrixCSC(size(P, 1), size(P, 2), copy(cp), copy(rv), nz)
        end
        lsmats = [ls_step(Pr, s) for s in 1:6]
        bls = ones(m)
        cache = init(
            LinearProblem(copy(lsmats[1]), copy(bls));
            assumptions = OperatorAssumptions(false; nonstructural_zeros = NonstructuralZeros.Persistent)
        )
        for A in lsmats
            cache.A = copy(A)
            cache.b = copy(bls)
            @test solve!(cache).u ≈ Matrix(A) \ bls rtol = 1.0e-8   # vs dense least squares
        end
        red = cache.cacheval.sparse_reduction
        @test red.active
        @test size(red.reduced) == (m, k)                # reduced keeps the rectangular shape
        @test length(red.keep) < length(red.mask)        # zeros really dropped

        # a throwing sub-solve still restores the original matrix
        cache.A = copy(lsmats[1])
        origA = cache.A
        cache.b = ones(m + 1)
        @test_throws DimensionMismatch solve!(cache)
        @test cache.A === origA
        @test nnz(cache.A) == nnz(lsmats[1])
        cache.b = copy(bls)
        @test solve!(cache).u ≈ Matrix(lsmats[1]) \ bls rtol = 1.0e-8
    end

    @testset "constant-pattern contract is enforced" begin
        cache = init(
            LinearProblem(copy(mats[1]), copy(b));
            assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Persistent)
        )
        solve!(cache)
        cache.A = sparse(2.0I, n, n)   # different stored pattern
        @test_throws ArgumentError solve!(cache)
    end

    @testset "auto falls back to per-solve on a structural pattern change" begin
        base = copy(mats[1])
        # rebuild base's full stored triple (explicit zeros included) so we can add
        # one entry without going through findnz, which would drop the stored zeros.
        cp = SparseArrays.getcolptr(base)
        rv = rowvals(base)
        nzv = nonzeros(base)
        Ir = collect(rv)
        Jr = reduce(vcat, [fill(j, cp[j + 1] - cp[j]) for j in 1:n])
        Vr = collect(nzv)
        A_new = sparse(vcat(Ir, n), vcat(Jr, 1), vcat(Vr, 0.7), n, n)   # one added stored entry
        @test nnz(A_new) == nnz(base) + 1

        cache = init(LinearProblem(copy(base), copy(b)))   # auto
        solve!(cache)
        @test reduction(cache).active && reduction(cache).cache_union
        # a stored-nnz change under auto drops the cached union and switches to
        # per-solve dropzeros rather than throwing; the result stays correct.
        cache.A = copy(A_new)
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ Matrix(A_new) \ b rtol = 1.0e-8
        @test !reduction(cache).cache_union                 # no longer union caching
        # it stays in per-solve mode and keeps solving correctly across the new pattern
        A_new2 = sparse(vcat(Ir, n), vcat(Jr, 1), vcat(Vr, 1.3), n, n)
        cache.A = copy(A_new2)
        sol2 = solve!(cache)
        @test sol2.retcode == ReturnCode.Success
        @test sol2.u ≈ Matrix(A_new2) \ b rtol = 1.0e-8
        @test !reduction(cache).cache_union
    end

    @testset "auto defers detection on a prototype filled with $value" for value in (0.0, 1.0)
        proto = copy(mats[1])
        nonzeros(proto) .= value

        cache = init(LinearProblem(copy(proto), copy(b)))   # auto
        @test !reduction(cache).active
        @test reduction(cache).pending

        # filled with a matrix that genuinely carries nonstructural zeros: activate
        filled = copy(mats[1])
        cache.A = copy(filled)
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ Matrix(filled) \ b rtol = 1.0e-8
        @test !reduction(cache).pending
        @test reduction(cache).active && reduction(cache).cache_union
        @test nnz(reduction(cache).reduced) < nnz(filled)

        # filled with a matrix that has no droppable zeros: stay inactive
        dense_valued = copy(mats[1])
        nonzeros(dense_valued) .= 1.5
        c2 = init(LinearProblem(copy(proto), copy(b)))
        @test c2.cacheval.sparse_reduction.pending
        c2.A = copy(dense_valued)
        sol2 = solve!(c2)
        @test sol2.retcode == ReturnCode.Success
        @test sol2.u ≈ Matrix(dense_valued) \ b rtol = 1.0e-8
        @test !reduction(c2).pending
        @test !reduction(c2).active
    end

    @testset "an all-ones prototype stays pending on warm solves" for alg in (
            nothing, PureKLUFactorization(),
        )
        cache = init(LinearProblem(copy(P), P * b), alg)
        red = alg === nothing ? reduction(cache) : cache.sparse_reduction
        @test solve!(cache).u ≈ b
        @test red.pending

        # An in-place edit exposes a rescan before the matrix is marked fresh.
        nonzeros(cache.A) .= nonzeros(mats[1])
        cache.b = 2 .* (P * b)
        @test solve!(cache).u ≈ 2b
        @test red.pending

        cache.A = copy(mats[1])
        cache.b = copy(b)
        @test solve!(cache).u ≈ refs[1]
        @test !red.pending && red.active && red.cache_union
        @test red.nstart_zeros == count(iszero, nonzeros(mats[1]))
    end

    @testset "auto deactivates once the union covers every stored entry" begin
        # The union only grows, so when it covers the whole stored pattern nothing can
        # ever be dropped again: the reduction is dead weight and must switch off rather
        # than fall back to allocating a per-solve dropzeros copy that drops nothing.
        start = copy(mats[1])                      # has stored zeros -> auto activates
        cache = init(LinearProblem(copy(start), copy(b)))
        @test reduction(cache).active
        full = copy(mats[1])
        nonzeros(full) .= 2.0                      # every stored entry becomes nonzero
        cache.A = copy(full)
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ Matrix(full) \ b rtol = 1.0e-8
        @test !reduction(cache).active
        # and it keeps solving correctly afterwards, with no reduction overhead
        full2 = copy(full)
        nonzeros(full2) .= 3.0
        cache.A = copy(full2)
        sol2 = solve!(cache)
        @test sol2.retcode == ReturnCode.Success
        @test sol2.u ≈ Matrix(full2) \ b rtol = 1.0e-8
        @test !reduction(cache).active
    end

    # https://github.com/SciML/LinearSolve.jl/issues/1308
    @testset "a same-nnz pattern change is caught" begin
        n = 8
        build(offrow) = begin
            I = Int[]
            J = Int[]
            V = Float64[]
            for j in 1:n
                push!(I, j)
                push!(J, j)
                push!(V, 10.0 + j)
            end
            push!(I, offrow)
            push!(J, 1)
            push!(V, 4.0)
            push!(I, 5)
            push!(J, 6)
            push!(V, 0.0)
            push!(I, 6)
            push!(J, 7)
            push!(V, 0.0)
            return sparse(I, J, V, n, n)
        end
        A1 = build(3)
        A2 = build(4)
        b = collect(1.0:n)
        @test nnz(A1) == nnz(A2)
        @test rowvals(A1) != rowvals(A2)

        for nz in (
                LinearSolve.NonstructuralZeros.Auto,
                LinearSolve.NonstructuralZeros.None,
                LinearSolve.NonstructuralZeros.Present,
            )
            cache = init(
                LinearProblem(copy(A1), copy(b));
                assumptions = OperatorAssumptions(true; nonstructural_zeros = nz)
            )
            solve!(cache)
            cache.A = copy(A2)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ Matrix(A2) \ b rtol = 1.0e-8
        end

        # `Persistent` promised a constant pattern, so the break is reported
        cache = init(
            LinearProblem(copy(A1), copy(b));
            assumptions = OperatorAssumptions(
                true; nonstructural_zeros = LinearSolve.NonstructuralZeros.Persistent
            )
        )
        solve!(cache)
        cache.A = copy(A2)
        @test_throws ArgumentError solve!(cache)
    end

    # https://github.com/SciML/LinearSolve.jl/issues/1354
    @testset "sparse LU symbolic reuse survives a reduction pattern change" begin
        function dense4(zero_positions)
            A = sparse(Float64[4 1 1 1; 1 4 1 1; 1 1 4 1; 1 1 1 4])
            for (i, j) in zero_positions
                A[i, j] = 0.0
            end
            return A
        end
        # 4 stored zeros activates the reduction, 3 of them filling in switches it to
        # per-solve dropzeros, and the last matrix moves a zero at equal nnz.
        As = [
            dense4([(1, 2), (2, 1), (3, 4), (4, 3)]),
            dense4([(1, 2)]),
            dense4([(2, 1)]),
        ]
        # the switch to per-solve dropzeros can itself shift the pattern at equal nnz
        As_switch = [
            dense4([(1, 2), (2, 1), (3, 4), (4, 3)]),
            dense4([(1, 2), (1, 3), (1, 4), (2, 3)]),
        ]
        b = ones(4)
        algs = Any[
            KLUFactorization, PureKLUFactorization, SupernodalLUFactorization,
        ]
        Base.USE_GPL_LIBS && push!(algs, UMFPACKFactorization)
        seqs = ["fill-in" => As, "switch" => As_switch]
        for Alg in algs, check_pattern in (true, false), (seqname, seq) in seqs,
                nz in (NonstructuralZeros.Auto, NonstructuralZeros.Present)
            @testset "$(nameof(Alg)) $seqname check_pattern = $check_pattern $nz" begin
                assumptions = OperatorAssumptions(true; nonstructural_zeros = nz)
                cache = init(LinearProblem(copy(seq[1]), b), Alg(; check_pattern); assumptions)
                for A in seq
                    cache.A = copy(A)
                    sol = solve!(cache)
                    @test sol.retcode == ReturnCode.Success
                    @test norm(A * sol.u - b) < 1.0e-10
                end
            end
        end

        @testset "Auto compares the effective pattern after union growth" begin
            initial = dense4([(2, 1), (3, 1), (1, 2), (4, 3), (1, 4)])
            grown = copy(initial)
            grown[2, 1] = 1.0
            stripped = dropzeros(grown)
            stripped[4, 4] = 6.0
            moved = copy(stripped)
            moved[2, 1] = 0.0
            moved[3, 1] = 1.0
            dropzeros!(moved)
            @test nnz(grown) - nnz(stripped) == 4
            @test nnz(stripped) == nnz(moved)
            @test all(j -> nzrange(stripped, j) == nzrange(moved, j), axes(moved, 2))
            @test rowvals(stripped) != rowvals(moved)
            x = [1.0, 2.0, 3.0, 4.0]

            for Alg in algs, check_pattern in (true, false), (updated, reuse) in ((stripped, true), (moved, false))
                @testset "$(nameof(Alg)) check_pattern = $check_pattern reuse = $reuse" begin
                    cache = init(LinearProblem(copy(initial), initial * x), Alg(; check_pattern))
                    @test solve!(cache).u ≈ x
                    red = cache.sparse_reduction
                    @test red.active && red.cache_union

                    cache.A = copy(grown)
                    cache.b = grown * x
                    @test solve!(cache).u ≈ x
                    @test red.active && red.cache_union
                    @test nnz(red.reduced) == nnz(stripped)
                    factor = cache.cacheval

                    cache.A = copy(updated)
                    cache.b = updated * x
                    sol = solve!(cache)
                    @test sol.retcode == ReturnCode.Success
                    @test sol.u ≈ x
                    @test red.active && !red.cache_union
                    @test (cache.cacheval === factor) == reuse
                end
            end
        end
    end

    # https://github.com/SciML/LinearSolve.jl/issues/1602
    @testset "Sparspak factor reuse across stored-zero changes ($nz)" for nz in (
            NonstructuralZeros.Present, NonstructuralZeros.Auto,
        )
        # 5 stored zeros, so `Auto` activates the reduction
        initial = sparse(Float64[4 1 1 1; 1 4 1 1; 1 1 4 1; 1 1 1 4])
        for (i, j) in ((2, 1), (3, 1), (1, 2), (4, 3), (1, 4))
            initial[i, j] = 0.0
        end
        # One zero fills in: `Auto` is still caching the union here
        grown = copy(initial)
        grown[2, 1] = 1.0
        # Dead stored zeros removed, same effective pattern
        stripped = dropzeros(grown)
        value_only = copy(stripped)
        value_only[4, 4] = 7.0
        # A nonzero moves at equal nnz
        moved = copy(value_only)
        moved[2, 1] = 0.0
        moved[3, 1] = 1.0
        dropzeros!(moved)
        @test nnz(stripped) == nnz(moved)
        @test rowvals(stripped) != rowvals(moved)

        x = [1.0, 2.0, 3.0, 4.0]
        alg = LinearSolve.DefaultLinearSolver(
            LinearSolve.DefaultAlgorithmChoice.SparspakFactorization
        )
        assumptions = OperatorAssumptions(true; nonstructural_zeros = nz)
        cache = init(LinearProblem(copy(initial), initial * x), alg; assumptions)
        @test solve!(cache).u ≈ x

        function resolve!(A)
            cache.A = copy(A)
            cache.b = A * x
            @test solve!(cache).u ≈ x
            return cache.cacheval.SparspakFactorization
        end

        factor = resolve!(grown)
        @test resolve!(stripped) === factor       # dead zeros removed: reuse
        @test resolve!(value_only) === factor     # values only: reuse
        rebuilt = resolve!(moved)
        @test rebuilt !== factor                  # equal-nnz move: rebuild
        @test resolve!(2 * moved) === rebuilt
    end

    @testset "dropping stored zeros keeps the symbolic factorization" begin
        full16(diag_value, zero_positions) = sparse(
            [i for j in 1:4 for i in 1:4], [j for j in 1:4 for i in 1:4],
            [
                (i, j) in zero_positions ? 0.0 : (i == j ? diag_value : 1.0)
                    for j in 1:4 for i in 1:4
            ], 4, 4
        )
        stored(diag_value, skipped) = sparse(
            [i for j in 1:4 for i in 1:4 if !((i, j) in skipped)],
            [j for j in 1:4 for i in 1:4 if !((i, j) in skipped)],
            [
                i == j ? diag_value : 1.0
                    for j in 1:4 for i in 1:4 if !((i, j) in skipped)
            ], 4, 4
        )
        dead = [(2, 1), (3, 4), (4, 3)]
        seq = [
            full16(4.0, vcat([(1, 2)], dead)),   # four stored zeros: the reduction activates
            full16(4.0, dead),                   # one fills in: the union grows, still cached
            stored(5.0, dead),                   # the dead three go away, same effective pattern
        ]
        x = [1.0, -2.0, 3.0, -0.5]
        algs = Any[
            KLUFactorization, PureKLUFactorization, SupernodalLUFactorization,
        ]
        Base.USE_GPL_LIBS && push!(algs, UMFPACKFactorization)
        for Alg in algs
            @testset "$(nameof(Alg))" begin
                cache = init(LinearProblem(copy(seq[1]), seq[1] * x), Alg(check_pattern = false))
                for A in seq
                    cache.A = copy(A)
                    cache.b = A * x
                    sol = solve!(cache)
                    @test sol.retcode == ReturnCode.Success
                    @test sol.u ≈ x rtol = 1.0e-8
                end
                @test !cache.sparse_reduction.cache_union
                @test !cache.sparse_reduction.structure_changed
            end
        end
    end

    @testset "a warm solve reuses the per-solve reduced operand ($(nameof(typeof(alg))))" for alg in (
            nothing, PureKLUFactorization(), KLUFactorization(), SupernodalLUFactorization(),
            SparseColumnPivotedQRFactorization(),
            (Base.USE_GPL_LIBS ? (UMFPACKFactorization(),) : ())...,
        )
        n = 500
        A = spdiagm(-1 => zeros(n - 1), 0 => fill(2.0, n), 1 => zeros(n - 1))
        b = ones(n)
        assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Present)
        cache = init(LinearProblem(A, copy(b)), alg; assumptions)
        solve!(cache)
        red = alg === nothing ? reduction(cache) : cache.sparse_reduction
        reduced = red.reduced
        @test nnz(reduced) == n

        cache.b = 4b
        @test solve!(cache).u ≈ 2b
        @test red.reduced === reduced
        # a reduction copies `A`, which takes more than 40 kB at this size
        warm_bytes(cache) = @allocated solve!(cache)
        warm_bytes(cache)
        @test warm_bytes(cache) < 10_000

        # a new matrix is reduced again, including after an in-place edit
        A[1, 2] = 1.0
        cache.A = A
        @test solve!(cache).u ≈ Matrix(A) \ cache.b
        @test red.reduced !== reduced
        @test nnz(red.reduced) == n + 1
        updated = red.reduced
        reinit!(cache; A = 2A)
        @test solve!(cache).u ≈ Matrix(2A) \ cache.b
        @test red.reduced === updated
        @test !red.structure_changed
    end

    # The reduction pattern check compares against the operand that was last factorized.
    @testset "a warm solve preserves the union until the matrix is fresh ($initial)" for initial in (1.0, 0.0)
        A = sparse(triu(ones(5, 5)))
        A[diagind(A)] .= 4.0
        A[1, 2:5] .= 0
        B = copy(A)
        B[1, 3:5] .= 1
        B[2, 3:5] .= 0
        @test nnz(A) == nnz(B) == 15
        prototype = copy(A)
        nonzeros(prototype) .= initial
        x = collect(1.0:5.0)
        cache = init(LinearProblem(prototype, A * x), PureKLUFactorization(check_pattern = false))
        cache.A = copy(A)
        @test solve!(cache).u ≈ x
        red = cache.sparse_reduction
        @test red.active && red.cache_union
        # Only reassigning A makes the edited values visible to the factorization.
        copyto!(nonzeros(cache.A), nonzeros(B))
        cache.b = 2 .* (A * x)
        @test solve!(cache).u ≈ 2x
        @test red.cache_union
        cache.A = cache.A
        cache.b = B * x
        @test solve!(cache).u ≈ x
        @test !red.active && red.structure_changed
        cache.A = copy(B)
        cache.b = B * x
        @test solve!(cache).u ≈ x
        @test !red.active && !red.structure_changed
    end

    @testset "a warm solve leaves the reduction pattern check intact" begin
        A = sparse(Float64[4 1 1 1; 1 4 1 1; 1 1 4 1; 1 1 1 4])
        A[1, 2] = 0.0
        b = ones(4)
        assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Present)
        cache = init(
            LinearProblem(A, b), KLUFactorization(check_pattern = false); assumptions
        )
        solve!(cache)
        # move the stored zero in place, solve without reassigning, then reassign
        A[1, 2] = 1.0
        A[2, 1] = 0.0
        solve!(cache)
        cache.A = A
        @test solve!(cache).u ≈ Matrix(A) \ b
    end

    @testset "a warm rectangular default solve reuses the per-solve reduced operand" begin
        n = 50
        A = [
            spdiagm(-1 => zeros(n - 1), 0 => fill(2.0, n), 1 => zeros(n - 1))
            spdiagm(0 => ones(n))
        ]
        assumptions = OperatorAssumptions(false; nonstructural_zeros = NonstructuralZeros.Present)
        cache = init(LinearProblem(A, ones(2n)); assumptions)
        @test cache.alg.alg ==
            LinearSolve.DefaultAlgorithmChoice.SparseColumnPivotedQRFactorization
        @test solve!(cache).u ≈ fill(0.6, n)
        reduced = reduction(cache).reduced
        @test nnz(reduced) == 2n

        cache.b = fill(4.0, 2n)
        @test solve!(cache).u ≈ fill(2.4, n)
        @test reduction(cache).reduced === reduced
    end

    # Dropping the stored zeros moves this matrix across the size/density threshold that
    # picks the sparse QR backend of the singular fallback.
    @testset "the sparse QR fallback is reused by the backend that built it ($nz)" for nz in (
            NonstructuralZeros.Present, NonstructuralZeros.Persistent,
        )
        n = 1001
        A = spdiagm(0 => [1.0; zeros(n - 1)])
        b = [1.0; zeros(n - 1)]
        b[2] = 1.0   # outside the range of `A`, so the LU solve cannot succeed
        assumptions = OperatorAssumptions(true; nonstructural_zeros = nz)
        cache = init(LinearProblem(A, b); assumptions)
        first_u = copy(solve!(cache).u)
        @test cache.cacheval.fell_back_to_qr
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u == first_u
        @test LinearSolve.defaultalg_adjoint_eval(cache, copy(b)) ≈ [1.0; zeros(n - 1)]
    end

    @testset "a QR fallback on a warm solve factorizes the current values" begin
        n = 8
        A = spdiagm(-1 => zeros(n - 1), 0 => fill(2.0, n))
        assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Present)
        cache = init(LinearProblem(A, ones(n)); assumptions)
        solve!(cache)
        # edited in place and not reassigned: the LU factorization is still the old one
        nonzeros(A) .*= 2
        @test solve!(cache).u ≈ fill(0.5, n)
        # a non-finite solve falls back to a QR factorization of `A` as it now is
        cache.b = fill(Inf, n)
        solve!(cache)
        @test cache.cacheval.fell_back_to_qr
        @test reduction(cache).reduced == Diagonal(fill(4.0, n))
        @test nnz(reduction(cache).reduced) == n
        @test cache.A === A
        cache.b = ones(n)
        @test solve!(cache).u ≈ fill(0.25, n)
    end
end

@testset "Union growth allocates for the kept CSC entries" begin
    function grow!(red, A)
        return @allocated LinearSolve.reduce_operand!(red, A)
    end
    for Ti in (Int32, Int64)
        n = 8192
        A = SparseMatrixCSC{Float64, Ti}(
            spdiagm(0 => ones(n), 1 => zeros(n - 1), -1 => zeros(n - 1), 2 => zeros(n - 2))
        )
        assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Persistent)
        red = LinearSolve.init_sparse_reduction(A, assumptions)
        A[1, 2] = 2.0
        grow!(red, A)
        previous = red.reduced
        A[n, n - 1] = -1.0
        bytes = grow!(red, A)
        # One more coupling needs a new, independent factor input. The reduced
        # operand plus its index map is smaller than the full rows and values.
        @test bytes < sizeof(rowvals(A)) + sizeof(nonzeros(A))
        @test nnz(previous) == n + 1 && iszero(previous[n, n - 1])
        @test red.reduced isa SparseMatrixCSC{Float64, Ti}
        @test red.reduced == A && nnz(red.reduced) == n + 2
        @test nonzeros(A)[red.keep] == nonzeros(red.reduced)
        @test !Base.mightalias(nonzeros(red.reduced), nonzeros(previous))
        @test !Base.mightalias(rowvals(red.reduced), rowvals(previous))
        @test !Base.mightalias(SparseArrays.getcolptr(red.reduced), SparseArrays.getcolptr(previous))
    end
end

@testset "CSC buffers shared across fields" begin
    indices = [1, 3]
    A = SparseMatrixCSC(3, 1, indices, indices, [2.0, 0.0])
    assumptions = OperatorAssumptions(false; nonstructural_zeros = NonstructuralZeros.Persistent)
    @test SparseArrays.getcolptr(A) === rowvals(A)
    red = @inferred LinearSolve.init_sparse_reduction(A, assumptions)
    @test red.reduced == A && nnz(red.reduced) == 1
    @test SparseArrays.getcolptr(red.reduced) == [1, 2]
    @test rowvals(red.reduced) == [1]
    @test indices == [1, 3]
    @test !Base.mightalias(SparseArrays.getcolptr(red.reduced), rowvals(red.reduced))
    @test !Base.mightalias(rowvals(red.reduced), indices)
end

@testset "CSC wrapper with Int32 dimensions" begin
    struct Int32SizeCSC{Tv} <: SparseArrays.AbstractSparseMatrixCSC{Tv, Int32}
        csc::SparseMatrixCSC{Tv, Int32}
    end
    Base.size(A::Int32SizeCSC) = Int32.(size(A.csc))
    SparseArrays.getcolptr(A::Int32SizeCSC) = SparseArrays.getcolptr(A.csc)
    SparseArrays.rowvals(A::Int32SizeCSC) = rowvals(A.csc)
    SparseArrays.nonzeros(A::Int32SizeCSC) = nonzeros(A.csc)

    # The stored zero activates Auto without changing the diagonal system.
    A = Int32SizeCSC(SparseMatrixCSC(2, 2, Int32[1, 3, 4], Int32[1, 2, 2], [2.0, 0.0, 4.0]))
    for alg in (KLUFactorization(), PureKLUFactorization())
        @test solve(LinearProblem(A, [4.0, 12.0]), alg).u ≈ [2.0, 3.0]
    end
end

# https://github.com/SciML/LinearSolve.jl/issues/1596
@testset "Auto deactivates on non-persistent zeros with flickering leftovers" begin
    m = 24
    I_idx = Int[]
    J_idx = Int[]
    for j in 1:m
        push!(I_idx, j); push!(J_idx, j)
        for d in (-1, 1, -2, 2)
            i = j + d
            1 <= i <= m && (push!(I_idx, i); push!(J_idx, j))
        end
    end
    P = sparse(I_idx, J_idx, ones(length(I_idx)), m, m)
    cp = SparseArrays.getcolptr(P)
    rv = rowvals(P)
    offdiag = [p for j in 1:m for p in cp[j]:(cp[j + 1] - 1) if rv[p] != j]
    # ~45% of stored entries start at zero (indices in `offdiag[1:start_zeros]`).
    start_zeros = length(offdiag) ÷ 2
    zero_set = Set(offdiag[1:start_zeros])
    flicker_pool = offdiag[1:4]

    function make_step(step)
        nz = Vector{Float64}(undef, length(rv))
        active_zeros = if step == 1
            zero_set
        elseif step == 2
            # Activate >50% of starting zeros while leaving the flickering entries zero.
            Set(flicker_pool)
        else
            # Keep 2 moving entries zero so dropzeros(A) changes pattern every step.
            k = ((step - 3) % (length(flicker_pool) - 1)) + 1
            Set((flicker_pool[k], flicker_pool[k + 1]))
        end
        @inbounds for j in 1:m, p in cp[j]:(cp[j + 1] - 1)
            if rv[p] == j
                nz[p] = 10.0 + 0.01 * step
            elseif p in active_zeros
                nz[p] = 0.0
            else
                nz[p] = 0.25 + 0.01 * (step % 7)
            end
        end
        return SparseMatrixCSC(m, m, copy(cp), copy(rv), nz)
    end

    mats = [make_step(s) for s in 1:8]
    b = collect(1.0:m)
    refs = [Matrix(A) \ b for A in mats]

    for (name, alg, get_red, get_fact) in (
            (
                "default", nothing,
                c -> c.cacheval.sparse_reduction,
                c -> c.cacheval.KLUFactorization,
            ),
            (
                "KLU", KLUFactorization(),
                c -> c.sparse_reduction,
                c -> c.cacheval,
            ),
            (
                "PureKLU", PureKLUFactorization(),
                c -> c.sparse_reduction,
                c -> c.cacheval,
            ),
            (
                "SupernodalLU", SupernodalLUFactorization(),
                c -> c.sparse_reduction,
                c -> c.cacheval,
            ),
        )
        @testset "$name" begin
            cache = init(LinearProblem(copy(mats[1]), copy(b)), alg)
            @test solve!(cache).u ≈ refs[1] rtol = 1.0e-8
            red = get_red(cache)
            @test red.active && red.cache_union

            cache.A = copy(mats[2])
            @test solve!(cache).u ≈ refs[2] rtol = 1.0e-8
            @test !red.active

            # First solve on the full pattern establishes the cached factorization.
            cache.A = copy(mats[3])
            @test solve!(cache).u ≈ refs[3] rtol = 1.0e-8
            fact = get_fact(cache)
            nanalyze0 = red.nanalyze
            for s in 4:length(mats)
                cache.A = copy(mats[s])
                sol = solve!(cache)
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ refs[s] rtol = 1.0e-8
                @test !red.active
                @test get_fact(cache) === fact
                @test red.nanalyze == nanalyze0
            end
        end
    end
end

@testset "Present counts nanalyze on pattern changes and nrefactor on value updates" begin
    A1 = sparse(Float64[4 0 1 0; 1 4 0 1; 0 1 4 0; 0 0 1 4])
    A1[1, 2] = 0.0
    A1[2, 3] = 0.0
    A2 = copy(A1)
    A2[1, 2] = 0.5
    A3 = copy(A2)
    A3[1, 2] = 0.75
    A4 = copy(A3)
    A4[2, 3] = 0.5
    A5 = copy(A4)
    A5[1, 2] = 0.0
    b = ones(4)
    assumptions = OperatorAssumptions(true; nonstructural_zeros = NonstructuralZeros.Present)
    cache = init(LinearProblem(copy(A1), copy(b)), PureKLUFactorization(); assumptions)
    red = cache.sparse_reduction
    @test solve!(cache).u ≈ Matrix(A1) \ b
    @test red.nanalyze == 1
    @test red.nrefactor == 1

    cache.A = copy(A2)
    @test solve!(cache).u ≈ Matrix(A2) \ b
    @test red.nanalyze == 2 && red.nrefactor == 1

    cache.A = copy(A3)
    @test solve!(cache).u ≈ Matrix(A3) \ b
    @test red.nanalyze == 2 && red.nrefactor == 2

    cache.A = copy(A4)
    @test solve!(cache).u ≈ Matrix(A4) \ b
    @test red.nanalyze == 3 && red.nrefactor == 2

    cache.A = copy(A5)
    @test solve!(cache).u ≈ Matrix(A5) \ b
    @test red.nanalyze == 4 && red.nrefactor == 2
end

@testset "Sparspak rebuilds when Auto deactivates ($case)" for (case, activate!) in (
        ("partial", A -> (A[1, 2] = 1.0; A[2, 1] = 1.0; A[3, 4] = 1.0)),
        ("full", A -> (nonzeros(A) .= ifelse.(iszero.(nonzeros(A)), 1.0, nonzeros(A)))),
    )
    initial = sparse(Float64[4 1 1 1; 1 4 1 1; 1 1 4 1; 1 1 1 4])
    for (i, j) in ((1, 2), (2, 1), (3, 4), (4, 3), (1, 4))
        initial[i, j] = 0.0
    end
    grown = copy(initial)
    activate!(grown)
    updated = copy(grown)
    updated[1, 1] = 6.0
    x = [1.0, 2.0, 3.0, 4.0]

    alg = LinearSolve.DefaultLinearSolver(
        LinearSolve.DefaultAlgorithmChoice.SparspakFactorization
    )
    cache = init(LinearProblem(copy(initial), initial * x), alg)
    @test solve!(cache).u ≈ x
    red = cache.cacheval.sparse_reduction
    @test red.active && red.cache_union
    old_fact = cache.cacheval.SparspakFactorization

    cache.A = copy(grown)
    cache.b = grown * x
    @test solve!(cache).u ≈ x
    @test !red.active
    @test red.structure_changed
    new_fact = cache.cacheval.SparspakFactorization
    @test new_fact !== old_fact

    cache.A = copy(updated)
    cache.b = updated * x
    @test solve!(cache).u ≈ x
    @test !red.active
    @test !red.structure_changed
    @test cache.cacheval.SparspakFactorization === new_fact
end

@testset "Auto deactivation invalidates symbolic reuse on stored pattern changes" begin
    I1 = [1, 2, 3, 1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5]
    J1 = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5]
    V1 = [5.0, 0.0, 0.0, 1.0, 5.0, 0.0, 1.0, 5.0, 0.0, 1.0, 5.0, 1.0, 1.0, 5.0]
    A1 = sparse(I1, J1, V1, 5, 5)
    A2_partial = copy(A1)
    A2_partial[2, 1] = 1.0
    A2_partial[3, 1] = 1.0
    A2_partial[3, 2] = 1.0
    A2_full = copy(A2_partial)
    A2_full[4, 3] = 1.0

    make_moved(A2) = (
        A3 = sparse(
            [1, 2, 5, 1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5],
            J1,
            [5.0, 1.0, 1.5, 1.0, 5.0, 1.0, 1.0, 5.0, A2[4, 3], 1.0, 5.0, 1.0, 1.0, 5.0],
            5, 5
        );
        A4 = copy(A3);
        A4[1, 1] = 6.5;
        A4[5, 1] = 0.75;
        A5 = sparse(
            [1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5, 1, 4, 5],
            [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
            [6.5, 1.0, 1.0, 5.0, 1.0, 1.0, 5.0, A2[4, 3], 1.0, 5.0, 1.0, 1.25, 1.0, 5.0],
            5, 5
        );
        (A3, A4, A5)
    )

    x = [1.0, -2.0, 3.0, -4.0, 5.0]
    algs = Any[PureKLUFactorization, KLUFactorization, SupernodalLUFactorization]
    @static if Base.USE_GPL_LIBS
        push!(algs, UMFPACKFactorization)
    end

    for (case, A2) in (("partial", A2_partial), ("full", A2_full))
        A3, A4, A5 = make_moved(A2)
        @test nnz(A3) == nnz(A2)
        @test SparseArrays.getcolptr(A3) == SparseArrays.getcolptr(A2)
        @test rowvals(A3) != rowvals(A2)
        @test nnz(A5) == nnz(A4)
        @test SparseArrays.getcolptr(A5) != SparseArrays.getcolptr(A4)

        for Alg in algs, check_pattern in (false, true)
            @testset "$(nameof(Alg)) $case check_pattern = $check_pattern" begin
                b1 = A1 * x
                cache = init(LinearProblem(copy(A1), b1), Alg(; check_pattern))
                sol1 = solve!(cache)
                @test sol1.retcode == ReturnCode.Success
                @test sol1.u ≈ x rtol = 1.0e-8
                @test norm(A1 * sol1.u - b1) < 1.0e-10
                red = cache.sparse_reduction
                @test red.active && red.cache_union

                b2 = A2 * x
                cache.A = copy(A2)
                cache.b = b2
                sol2 = solve!(cache)
                @test sol2.retcode == ReturnCode.Success
                @test sol2.u ≈ x rtol = 1.0e-8
                @test norm(A2 * sol2.u - b2) < 1.0e-10
                @test !red.active && red.structure_changed
                fact2 = cache.cacheval

                b3 = A3 * x
                cache.A = copy(A3)
                cache.b = b3
                sol3 = solve!(cache)
                @test sol3.retcode == ReturnCode.Success
                @test sol3.u ≈ x rtol = 1.0e-8
                @test norm(A3 * sol3.u - b3) < 1.0e-10
                @test !red.active && red.structure_changed
                fact3 = cache.cacheval
                @test fact3 !== fact2

                b3_warm = 2 * b3
                cache.b = b3_warm
                sol3_warm = solve!(cache)
                @test sol3_warm.retcode == ReturnCode.Success
                @test sol3_warm.u ≈ 2x rtol = 1.0e-8
                @test norm(A3 * sol3_warm.u - b3_warm) < 1.0e-10
                @test cache.cacheval === fact3

                b4 = A4 * x
                cache.A = copy(A4)
                cache.b = b4
                sol4 = solve!(cache)
                @test sol4.retcode == ReturnCode.Success
                @test sol4.u ≈ x rtol = 1.0e-8
                @test norm(A4 * sol4.u - b4) < 1.0e-10
                @test !red.active && !red.structure_changed
                @test cache.cacheval === fact3

                b5 = A5 * x
                cache.A = copy(A5)
                cache.b = b5
                sol5 = solve!(cache)
                @test sol5.retcode == ReturnCode.Success
                @test sol5.u ≈ x rtol = 1.0e-8
                @test norm(A5 * sol5.u - b5) < 1.0e-10
                @test !red.active && red.structure_changed
                @test cache.cacheval !== fact3
            end
        end
    end

    @testset "Sparspak partial" begin
        A3, A4, A5 = make_moved(A2_partial)
        alg = LinearSolve.DefaultLinearSolver(
            LinearSolve.DefaultAlgorithmChoice.SparspakFactorization
        )
        b1 = A1 * x
        cache = init(LinearProblem(copy(A1), b1), alg)
        sol1 = solve!(cache)
        @test sol1.retcode == ReturnCode.Success
        @test sol1.u ≈ x rtol = 1.0e-8
        @test norm(A1 * sol1.u - b1) < 1.0e-10
        red = cache.cacheval.sparse_reduction
        @test red.active && red.cache_union
        fact1 = cache.cacheval.SparspakFactorization

        b2 = A2_partial * x
        cache.A = copy(A2_partial)
        cache.b = b2
        sol2 = solve!(cache)
        @test sol2.retcode == ReturnCode.Success
        @test sol2.u ≈ x rtol = 1.0e-8
        @test norm(A2_partial * sol2.u - b2) < 1.0e-10
        @test !red.active && red.structure_changed
        fact2 = cache.cacheval.SparspakFactorization
        @test fact2 !== fact1

        b3 = A3 * x
        cache.A = copy(A3)
        cache.b = b3
        sol3 = solve!(cache)
        @test sol3.retcode == ReturnCode.Success
        @test sol3.u ≈ x rtol = 1.0e-8
        @test norm(A3 * sol3.u - b3) < 1.0e-10
        @test !red.active && red.structure_changed
        fact3 = cache.cacheval.SparspakFactorization
        @test fact3 !== fact2

        b4 = A4 * x
        cache.A = copy(A4)
        cache.b = b4
        sol4 = solve!(cache)
        @test sol4.retcode == ReturnCode.Success
        @test sol4.u ≈ x rtol = 1.0e-8
        @test norm(A4 * sol4.u - b4) < 1.0e-10
        @test !red.active && !red.structure_changed
        @test cache.cacheval.SparspakFactorization === fact3

        b5 = A5 * x
        cache.A = copy(A5)
        cache.b = b5
        sol5 = solve!(cache)
        @test sol5.retcode == ReturnCode.Success
        @test sol5.u ≈ x rtol = 1.0e-8
        @test norm(A5 * sol5.u - b5) < 1.0e-10
        @test !red.active && red.structure_changed
        @test cache.cacheval.SparspakFactorization !== fact3
    end
end

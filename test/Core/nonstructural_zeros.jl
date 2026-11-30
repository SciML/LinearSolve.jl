using LinearSolve, SparseArrays, LinearAlgebra, Test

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

    @testset "inconsistent zeros: auto switches to per-solve dropzeros" begin
        # Fixed stored pattern = diagonal + 5 super-diagonal bands, but each step
        # only ONE band is nonzero (rotating). The union of ever-nonzero positions
        # grows to the full pattern, so the cached-union reduction bloats; auto must
        # switch to dropping each matrix's own zeros per solve.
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
        for A in steps
            cache.A = copy(A)
            cache.b = copy(bin)
            sol = solve!(cache)
            @test sol.u ≈ Matrix(A) \ bin rtol = 1.0e-8
        end
        red = reduction(cache)
        @test red.active
        @test !red.cache_union          # bloated union => switched to per-solve dropzeros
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

    @testset "auto defers the decision on an all-zero starting matrix" begin
        # A cache is often initialized from a *prototype*: the intended sparsity pattern
        # with values not filled in yet. Its zero fraction says nothing about
        # nonstructural zeros, so `auto` must not decide from it -- taking it at face
        # value activates on an all-zero mask, and the first filled solve then bloats the
        # union and latches per-solve dropzeros while dropping nothing.
        proto = copy(mats[1])
        nonzeros(proto) .= 0.0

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
        @test reduction(cache).reduced_nnz < nnz(filled)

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

    @testset "auto defers the decision on an all-ones starting matrix" begin
        # OrdinaryDiffEq fills its J/W prototypes with ones before `init` (build_J_W,
        # OrdinaryDiffEq.jl#3833). Like an all-zero prototype, an all-ones one says nothing
        # about nonstructural zeros: deciding on it sees 0 % zeros and never activates.
        proto = copy(mats[1])
        nonzeros(proto) .= 1.0

        for alg in (nothing, PureKLUFactorization())
            red(c) = alg === nothing ? reduction(c) : c.sparse_reduction
            cache = alg === nothing ? init(LinearProblem(copy(proto), copy(b))) :
                init(LinearProblem(copy(proto), copy(b)), alg)
            @test !red(cache).active
            @test red(cache).pending

            # a solve on the unfilled prototype itself keeps the decision deferred
            solve!(cache)
            @test red(cache).pending
            @test !red(cache).active

            # the first filled matrix decides
            filled = copy(mats[1])
            cache.A = copy(filled)
            sol = solve!(cache)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ Matrix(filled) \ b rtol = 1.0e-8
            @test !red(cache).pending
            @test red(cache).active && red(cache).cache_union
            @test red(cache).nstart_zeros == count(iszero, nonzeros(filled))
            @test red(cache).reduced_nnz < nnz(filled)

            # a first filled matrix with no zeros also decides: it clears `pending` and
            # leaves the reduction off
            no_zeros = copy(mats[1])
            nonzeros(no_zeros) .= 1.5
            c2 = alg === nothing ? init(LinearProblem(copy(proto), copy(b))) :
                init(LinearProblem(copy(proto), copy(b)), alg)
            @test red(c2).pending
            c2.A = copy(no_zeros)
            sol2 = solve!(c2)
            @test sol2.retcode == ReturnCode.Success
            @test sol2.u ≈ Matrix(no_zeros) \ b rtol = 1.0e-8
            @test !red(c2).pending
            @test !red(c2).active

            # RHS-only solves reuse the factorization and must not rescan the pending
            # matrix: that scan is O(nnz) on every solve. To observe the scan, write filled
            # values into the cached matrix in place, which leaves `isfresh` unset: a scan
            # would see them and decide, so the decision must stay pending.
            c3 = alg === nothing ? init(LinearProblem(copy(proto), copy(b))) :
                init(LinearProblem(copy(proto), copy(b)), alg)
            solve!(c3)                                    # factorizes the prototype
            @test red(c3).pending
            nonzeros(c3.A) .= nonzeros(filled)            # not seen without `isfresh`
            for _ in 1:3
                c3.b = 2 .* b                             # RHS-only solve
                solve!(c3)
                @test red(c3).pending
                @test !red(c3).active
            end
            # assigning the filled matrix makes it fresh: now the decision is made
            x_true = collect(1.0:size(filled, 2))
            c3.A = copy(filled)
            c3.b = filled * x_true
            sol3 = solve!(c3)
            @test sol3.retcode == ReturnCode.Success
            @test sol3.u ≈ x_true rtol = 1.0e-8
            @test !red(c3).pending
            @test red(c3).active
        end
    end

    @testset "per-solve dropzeros re-analyzes a moved zero with check_pattern = false" begin
        # `check_pattern = false` promises that the *caller's* stored pattern is fixed. The
        # per-solve reduction can still move a zero to another stored position at equal
        # nnz, so the reduced operand's pattern changes. The solver must redo the symbolic
        # analysis for that change, or it factorizes the new values on the old pattern and
        # returns a wrong answer with `Success`.
        n = 5
        I_ut = Int[]
        J_ut = Int[]
        for j in 1:n, i in 1:j
            push!(I_ut, i)
            push!(J_ut, j)
        end
        P = sparse(I_ut, J_ut, ones(length(I_ut)), n, n)   # all-one prototype
        m1 = copy(P)                                       # diagonal only
        nonzeros(m1) .= 0.0
        for i in 1:n
            m1[i, i] = 4.0
        end
        m2 = copy(m1)                                      # 7 off-diagonals come back
        for (i, j) in ((1, 2), (1, 3), (2, 3), (1, 4), (2, 4), (1, 5), (2, 5))
            m2[i, j] = 1.0
        end
        m3 = copy(m2)                                      # move a one: (2,4) -> (3,4)
        m3[2, 4] = 0.0
        m3[3, 4] = 1.0
        m4 = copy(m3)                                      # same zeros, new values
        nonzeros(m4) .*= 2.0
        seq = (m1, m2, m3, m4)
        for M in seq
            @test SparseArrays.getcolptr(M) == SparseArrays.getcolptr(P)
            @test rowvals(M) == rowvals(P)
        end
        x = collect(1.0:n)

        algs = Any[
            PureKLUFactorization(check_pattern = false),
            KLUFactorization(check_pattern = false),
            SupernodalLUFactorization(check_pattern = false),
        ]
        Base.USE_GPL_LIBS && push!(algs, UMFPACKFactorization(check_pattern = false))
        for alg in algs
            cache = init(LinearProblem(copy(P), P * x), alg)
            red = cache.sparse_reduction
            reduced_rows = Vector{Int}[]
            for M in seq
                cache.A = copy(M)
                cache.b = M * x
                sol = solve!(cache)
                @test sol.retcode == ReturnCode.Success
                @test norm(M * sol.u - M * x, Inf) / norm(M * x, Inf) <= 128eps(Float64)
                push!(reduced_rows, copy(rowvals(red.reduced)))
            end
            @test red.active && !red.cache_union
            # m2 -> m3: equal nnz, different reduced rows -> a structure change
            @test length(reduced_rows[3]) == length(reduced_rows[2])
            @test reduced_rows[3] != reduced_rows[2]
            # m3 -> m4: same zeros -> no structure change, so the analysis is reused
            @test reduced_rows[4] == reduced_rows[3]
            @test !red.structure_changed
        end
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
end

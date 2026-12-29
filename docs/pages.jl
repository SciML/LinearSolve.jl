# Put in a separate page so it can be used by SciMLDocs.jl

pages = [
    "index.md",
    "tutorials/linear.md",
    "Tutorials" => Any[
        "tutorials/caching_interface.md",
        "tutorials/hypre_mpi.md",
        "tutorials/partitionedsolvers.md",
        "tutorials/petsc_mpi.md",
        "tutorials/accelerating_choices.md",
        "tutorials/static_arrays.md",
        "tutorials/block_diagonal.md",
        "tutorials/gpu.md",
        "tutorials/autotune.md",
        "tutorials/eigenvalue.md",
        "tutorials/shifted_systems.md",
        "tutorials/low_rank_updates.md",
        "tutorials/iterative_refinement.md",
    ],
    "Basics" => Any[
        "basics/LinearProblem.md",
        "basics/EigenvalueProblem.md",
        "basics/algorithm_selection.md",
        "basics/common_solver_opts.md",
        "basics/OperatorAssumptions.md",
        "basics/Preconditioners.md",
        "basics/FAQ.md",
    ],
    "Solvers" => Any[
        "solvers/solvers.md", "solvers/eigenvalue_solvers.md",
        "solvers/low_rank_solvers.md", "solvers/bordered_solvers.md",
    ],
    "Advanced" => Any[
        "advanced/algorithm_interface.md",
        "advanced/developing.md",
        "advanced/custom.md",
        "advanced/internal_api.md",
    ],
    "Release Notes" => "release_notes.md",
]

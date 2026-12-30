function __init__()
    _init_openblas_symbols!()
    @static if Base.USE_GPL_LIBS
        PREALLOCATED_CHOLMOD_SLOT_F64[] = nothing
        PREALLOCATED_CHOLMOD_SLOT_C64[] = nothing
    end
    IS_OPENBLAS[] = occursin("openblas", BLAS.get_config().loaded_libs[1].libname)

    return HAS_APPLE_ACCELERATE[] = __appleaccelerate_isavailable()
end

using Pkg
using Test

function min_compat_version(toml, name)
    spec = Pkg.Types.semver_spec(toml["compat"][name])
    lb = minimum(r.lower for r in spec.ranges)
    return VersionNumber(lb.t[1], lb.t[2], lb.t[3])
end

function resolve_with_pins(root_dir, pins::Dict{String, VersionNumber})
    root_toml = Pkg.TOML.parsefile(joinpath(root_dir, "Project.toml"))
    auto_dir = joinpath(root_dir, "lib", "LinearSolveAutotune")
    auto_toml = Pkg.TOML.parsefile(joinpath(auto_dir, "Project.toml"))
    root_uuid = Base.UUID(root_toml["uuid"])
    auto_uuid = Base.UUID(auto_toml["uuid"])

    function dep_uuid(name)
        for toml in (root_toml, auto_toml)
            for section in ("deps", "weakdeps")
                if haskey(toml, section) && haskey(toml[section], name)
                    return Base.UUID(toml[section][name])
                end
            end
        end
        error("UUID not found for $name")
    end

    function make_entry(toml, path, uuid)
        deps = Dict{String, Base.UUID}(
            k => Base.UUID(v) for (k, v) in get(toml, "deps", Dict())
        )
        weakdeps = Dict{String, Base.UUID}(
            k => Base.UUID(v) for (k, v) in get(toml, "weakdeps", Dict())
        )
        return Pkg.Types.PackageEntry(;
            name = toml["name"],
            version = VersionNumber(toml["version"]),
            path = path,
            deps = deps,
            weakdeps = weakdeps,
            uuid = uuid,
        )
    end

    return mktempdir() do dir
        proj = Dict{String, Any}(
            "deps" => Dict{String, Any}(
                "LinearSolve" => string(root_uuid),
                "LinearSolveAutotune" => string(auto_uuid),
            ),
            "compat" => Dict{String, Any}(),
        )
        pkgs = Pkg.Types.PackageSpec[
            Pkg.Types.PackageSpec(;
                name = "LinearSolve",
                uuid = root_uuid,
                path = root_dir,
                version = VersionNumber(root_toml["version"]),
            ),
            Pkg.Types.PackageSpec(;
                name = "LinearSolveAutotune",
                uuid = auto_uuid,
                path = auto_dir,
                version = VersionNumber(auto_toml["version"]),
            ),
        ]
        for (name, ver) in pins
            u = dep_uuid(name)
            proj["deps"][name] = string(u)
            proj["compat"][name] = "=$ver"
            push!(
                pkgs,
                Pkg.Types.PackageSpec(;
                    name = name, uuid = u, version = Pkg.Types.VersionSpec(ver)
                ),
            )
        end
        proj_path = joinpath(dir, "Project.toml")
        open(proj_path, "w") do io
            Pkg.TOML.print(io, proj)
        end
        env = Pkg.Types.EnvCache(proj_path)
        env.manifest.deps[root_uuid] = make_entry(root_toml, root_dir, root_uuid)
        env.manifest.deps[auto_uuid] = make_entry(auto_toml, auto_dir, auto_uuid)
        regs = Pkg.Registry.reachable_registries()
        general = filter(r -> r.name == "General", regs)
        isempty(general) || (regs = general)
        Pkg.Operations.resolve_versions!(env, regs, pkgs, VERSION, false)
        return Dict(p.name => p.version for p in pkgs)
    end
end

@testset "Compat Lower Bound Resolution" begin
    root_dir = dirname(dirname(@__DIR__))
    root_toml = Pkg.TOML.parsefile(joinpath(root_dir, "Project.toml"))
    auto_toml = Pkg.TOML.parsefile(
        joinpath(root_dir, "lib", "LinearSolveAutotune", "Project.toml")
    )

    root_gpu_floors = Dict(
        name => min_compat_version(root_toml, name) for
            name in ("CUDA", "cuSOLVER", "Metal")
    )
    auto_metal_floor = min_compat_version(auto_toml, "Metal")
    auto_cusolver_floor = min_compat_version(auto_toml, "cuSOLVER")
    arrayinterface_floor = min_compat_version(root_toml, "ArrayInterface")

    for pins in (
            root_gpu_floors,
            Dict("CUDA" => root_gpu_floors["CUDA"]),
            Dict("cuSOLVER" => root_gpu_floors["cuSOLVER"]),
            Dict("Metal" => root_gpu_floors["Metal"]),
            Dict("cuSOLVER" => auto_cusolver_floor, "Metal" => auto_metal_floor),
            Dict("Metal" => auto_metal_floor),
            Dict("ArrayInterface" => arrayinterface_floor),
            merge(root_gpu_floors, Dict("ArrayInterface" => arrayinterface_floor)),
        )
        resolved = resolve_with_pins(root_dir, pins)
        for (name, ver) in pins
            @test resolved[name] == ver
        end
    end
end

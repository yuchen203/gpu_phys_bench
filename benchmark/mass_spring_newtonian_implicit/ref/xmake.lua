-- Build the single-file pybind11 + CUDA example into `mass_spring_newtonian_implicit_ref.so`.
--
--   xmake            -- configure + build; leaves only mass_spring_newtonian_implicit_ref.so behind
--
-- All intermediate artifacts (build/) are removed after a successful build;
-- xmake's .xmake/ config cache is kept for fast rebuilds.

add_rules("mode.release")

target("mass_spring_newtonian_implicit_ref")
    set_kind("shared")
    set_languages("c++17")

    -- Emit the Python extension module directly into the project dir. The
    -- explicit filename bypasses xmake's default `libmass_spring_newtonian_implicit_gen.so` naming,
    -- which CPython would not recognize as an importable module.
    set_filename("mass_spring_newtonian_implicit_ref.so")
    set_targetdir("$(projectdir)")

    add_files("mass_spring_newtonian_implicit_ref.cu")
    add_cugencodes("native")          -- target the GPU in this machine

    -- Discover Python + pybind11 include paths from the active interpreter.
    -- The extension deliberately does not link libpython: on Linux the CPython
    -- symbols are left undefined in the .so and resolved from the already
    -- loaded interpreter at import time.
    on_load(function (target)
        local function probe(expr)
            return os.iorun("python -c \"" .. expr .. "\""):trim()
        end
        local pyinc = probe("import sysconfig;print(sysconfig.get_path('include'))")
        local pbinc = probe("import pybind11;print(pybind11.get_include())")

        target:add("includedirs", pyinc, pbinc)
    end)

    -- Leave only the .so (and xmake's .xmake/ config cache) in the project dir.
    after_build(function (target)
        os.tryrm("$(projectdir)/build")
    end)

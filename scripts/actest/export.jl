#!/usr/bin/env julia
#
# Export the fermionic tests of the ACT100 set of ACTest as imaginary-time
# data in plain text files.
#
# Usage:
#
#     julia --project=scripts/actest scripts/actest/export.jl [options]
#
# Options (defaults in brackets):
#
#     --out DIR      output directory [out/actest/data]
#     --seed N       seed of the noise [1981]
#     --beta B       inverse temperature [20.0]
#     --ngrid N      number of tau points, tau = 0 ... beta inclusive [501]
#     --noise D      noise level, absolute standard deviation of G [1.0e-6]
#     --tcorr BOOL   noise correlated in tau instead of white [false]
#     --lcorr X      correlation length of the correlated noise [0.5]
#     --fpbc BOOL    force G(0) + G(beta) = 1 before the noise is added [false]
#
# ACT100 is defined in ACTest (src/dataset.jl) as 100 fixed spectra, 50 of
# them fermionic: 20 with Gaussian peaks (STD_FG), 20 with delta-like peaks
# (STD_FD) and 10 with rise-and-decay peaks of both signs (STD_FRD). Every
# one of them is declared on the Matsubara grid ("ffreq"), so ACTest's own
# driver make_data_std() never writes G(tau) for them. This script keeps the
# spectra and the settings of the ACT100 configuration of the package
# (test/A07/act.toml: linear mesh of 801 points on [-8, 8], beta = 20,
# noise = 1e-6, white noise, no boundary correction) and changes only the
# grid, to "ftime" with 501 points as in the imaginary-time tests of the
# package (test/A09, A10, A12). Every number is computed by ACTest's own
# functions, called in the order of make_data_std():
#
#     make_grid, make_mesh, make_kernel, make_spectrum, make_green
#
# One random number generator runs through the tests in ACT100 order, as in
# make_data_std(), so the noise of test i depends on the seed and on i.
#
# Output, per test, in DIR/act100_XXX/:
#
#     green.txt     columns: tau, G (with noise), error bar, G without noise
#     spectrum.txt  columns: omega, A(omega)
#     poles.txt     columns: position, weight   (delta-like tests only)
#
# and DIR/index.json with the settings and one entry per test.
#

using ACTest
using LinearAlgebra
using Printf
using Random

# Commit of ACTest pinned in Manifest.toml.
const ACTEST_COMMIT = "2bae6a55749272a14022f3f1a6498c441ec41b71"

const REPO = normpath(joinpath(@__DIR__, "..", ".."))

function parse_options(args)
    opt = Dict{String,Any}(
        "out"   => joinpath(REPO, "out", "actest", "data"),
        "seed"  => 1981,
        "beta"  => 20.0,
        "ngrid" => 501,
        "noise" => 1.0e-6,
        "tcorr" => false,
        "lcorr" => 0.5,
        "fpbc"  => false,
    )
    length(args) % 2 == 0 || error("options come in pairs: --key value")
    for i in 1:2:length(args)
        key = replace(args[i], r"^--" => "")
        haskey(opt, key) || error("unknown option: $(args[i])")
        val = args[i+1]
        if opt[key] isa Bool
            opt[key] = parse(Bool, val)
        elseif opt[key] isa Int
            opt[key] = parse(Int, val)
        elseif opt[key] isa Float64
            opt[key] = parse(Float64, val)
        else
            opt[key] = val
        end
    end
    return opt
end

# Minimal JSON writer. Objects are vectors of pairs, to keep the key order.
json(x::AbstractString) = "\"" * escape_string(x) * "\""
json(x::Bool) = x ? "true" : "false"
json(x::Integer) = string(x)
json(x::AbstractFloat) = isfinite(x) ? repr(Float64(x)) : "null"
json(::Nothing) = "null"
function json(x::AbstractVector{<:Pair}, indent = 0)
    pad = " "^(indent + 2)
    items = [pad * json(string(k)) * ": " * json_value(v, indent + 2) for (k, v) in x]
    return "{\n" * join(items, ",\n") * "\n" * " "^indent * "}"
end
function json(x::AbstractVector, indent = 0)
    if all(v -> v isa Union{Number,AbstractString,Nothing}, x)
        return "[" * join(json.(x), ", ") * "]"
    end
    pad = " "^(indent + 2)
    items = [pad * json_value(v, indent + 2) for v in x]
    return "[\n" * join(items, ",\n") * "\n" * " "^indent * "]"
end
json_value(v::AbstractVector, indent) = json(v, indent)
json_value(v, indent) = json(v)

function write_columns(path, header, columns...)
    n = length(first(columns))
    @assert all(c -> length(c) == n, columns)
    open(path, "w") do io
        for line in header
            println(io, "# ", line)
        end
        for i in 1:n
            println(io, join((@sprintf("%24.16e", c[i]) for c in columns), " "))
        end
    end
end

peak_entry(p::GaussianPeak, s) = Pair{String,Any}[
    "type" => "gauss", "sign" => s, "A" => p.A, "Gamma" => p.Γ, "eps" => p.ϵ]
peak_entry(p::DeltaPeak, s) = Pair{String,Any}[
    "type" => "delta", "sign" => s, "A" => p.A, "Gamma" => p.Γ, "eps" => p.ϵ]
peak_entry(p::RiseDecayPeak, s) = Pair{String,Any}[
    "type" => "risedecay", "sign" => s, "c" => p.c, "gamma" => p.γ, "h" => p.h]

function main()
    opt = parse_options(ARGS)
    BLAS.set_num_threads(1)

    # The [Test] block of test/A07/act.toml, with the grid changed.
    setup_param(Dict{String,Any}(
        "solver" => "MaxEnt",
        "ptype"  => "gauss",
        "ktype"  => "fermi",
        "grid"   => "ftime",
        "mesh"   => "linear",
        "ngrid"  => opt["ngrid"],
        "nmesh"  => 801,
        "ntest"  => 100,
        "nbins"  => 1,
        "wmax"   => 8.0,
        "wmin"   => -8.0,
        "pmax"   => 4.0,
        "pmin"   => -4.0,
        "beta"   => opt["beta"],
        "noise"  => opt["noise"],
        "lcorr"  => opt["lcorr"],
        "tcorr"  => opt["tcorr"],
        "fnpd"   => false,
        "fpbc"   => opt["fpbc"],
        "lpeak"  => [1, 2, 3, 4, 5, 6],
    ))

    # The fermionic half of ACT100, in the order of make_data_std().
    classes = [("FG", STD_FG), ("FD", STD_FD), ("FRD", STD_FRD)]
    tests = [(c, k, d) for (c, set) in classes for (k, d) in enumerate(set)]
    @assert length(tests) == 50
    @assert all(t -> t[3]["ktype"] == "fermi" && t[3]["grid"] == "ffreq", tests)

    outdir = opt["out"]
    mkpath(outdir)
    rng = MersenneTwister(opt["seed"])
    entries = Any[]

    for (i, (class, k, dict)) in enumerate(tests)
        peaks = dict["peaks"]
        signs = dict["signs"]

        local grid, mesh, sf, green, exact
        redirect_stdout(devnull) do
            grid = make_grid("ftime")
            mesh = make_mesh(dict["ktype"], dict["mesh"])
            kernel = make_kernel(mesh, grid)
            sf = make_spectrum(mesh, peaks, signs)
            exact = reprod(mesh, kernel, sf.image)
            green = make_green(rng, sf, kernel, grid)
        end

        tau = grid.τ
        omega = mesh.mesh
        positive = all(>(0.0), signs)
        raw = sum(s * p(mesh) for (s, p) in zip(signs, peaks))
        norm = positive ? trapz(mesh, raw) : 1.0
        is_poles = class == "FD"

        name = @sprintf("act100_%03d", i)
        dir = joinpath(outdir, name)
        mkpath(dir)

        write_columns(joinpath(dir, "green.txt"),
            ["$name ($class $k), beta = $(opt["beta"]), noise = $(opt["noise"])",
             "tau  G_noisy  error_bar  G_exact"],
            tau, green.green, green.error, exact)
        write_columns(joinpath(dir, "spectrum.txt"),
            ["$name ($class $k)", "omega  A"],
            omega, sf.image)

        files = Pair{String,Any}["green" => "$name/green.txt",
                                 "spectrum" => "$name/spectrum.txt"]
        if is_poles
            # Weight of a line = integral of its peak on the mesh, after the
            # normalisation of the whole spectrum.
            pos = [p.ϵ for p in peaks]
            wgt = [trapz(mesh, s * p(mesh)) / norm for (s, p) in zip(signs, peaks)]
            order = sortperm(pos)
            write_columns(joinpath(dir, "poles.txt"),
                ["$name ($class $k)", "position  weight"],
                pos[order], wgt[order])
            push!(files, "poles" => "$name/poles.txt")
        end

        push!(entries, Pair{String,Any}[
            "name" => name,
            "act100_index" => i,
            "class" => class,
            "class_index" => k,
            "spectrum_type" => is_poles ? "poles" : "continuum",
            "positive" => positive,
            "normalized" => positive,
            "beta" => opt["beta"],
            "n_tau" => length(tau),
            "noise" => opt["noise"],
            "n_omega" => length(omega),
            "n_peaks" => length(peaks),
            "norm_factor" => norm,
            "integral_A" => trapz(mesh, sf.image),
            "sum_rule_exact" => exact[1] + exact[end],
            "peaks" => [peak_entry(p, s) for (s, p) in zip(signs, peaks)],
            "files" => files,
        ])
    end

    index = Pair{String,Any}[
        "source" => "ACTest, ACT100 fermionic subset on the imaginary-time grid",
        "actest_version" => string(ACTest.__VERSION__),
        "actest_commit" => ACTEST_COMMIT,
        "julia_version" => string(VERSION),
        "seed" => opt["seed"],
        "rng" => "MersenneTwister(seed), one stream through the tests in order",
        "kernel" => "K(tau, omega) = exp(-tau*omega) / (1 + exp(-beta*omega))",
        "quadrature" => "trapezoid on the omega mesh",
        "tau_grid" => "LinRange(0, beta, n_tau), both ends included",
        "settings" => Pair{String,Any}[
            "ktype" => "fermi", "grid" => "ftime", "mesh" => "linear",
            "ngrid" => opt["ngrid"], "nmesh" => 801,
            "wmin" => -8.0, "wmax" => 8.0, "beta" => opt["beta"],
            "noise" => opt["noise"], "tcorr" => opt["tcorr"],
            "lcorr" => opt["lcorr"], "fpbc" => opt["fpbc"], "nbins" => 1,
        ],
        "columns" => Pair{String,Any}[
            "green" => ["tau", "G_noisy", "error_bar", "G_exact"],
            "spectrum" => ["omega", "A"],
            "poles" => ["position", "weight"],
        ],
        "peak_formulas" => Pair{String,Any}[
            "gauss" => "A * exp(-(omega - eps)^2 / (2 * Gamma^2))",
            "delta" => "A * exp(-(omega - eps)^2 / (2 * Gamma^2))",
            "risedecay" => "h * exp(-abs(omega - c)^gamma)",
            "spectrum" => "A(omega) = sum_i sign_i * peak_i(omega) / norm_factor",
        ],
        "tests" => entries,
    ]
    open(joinpath(outdir, "index.json"), "w") do io
        println(io, json(index))
    end

    println("wrote $(length(entries)) tests to $outdir")
end

main()

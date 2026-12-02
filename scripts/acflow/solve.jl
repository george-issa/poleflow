#!/usr/bin/env julia
#
# Run one solver of ACFlow (L. Huang) on imaginary-time data in plain text.
#
# Usage:
#
#     julia --project=scripts/acflow scripts/acflow/solve.jl --data DIR --out DIR --solver NAME [options]
#
# DIR/<test>/green.txt has the columns tau, G, error bar (the layout of
# scripts/actest/export.jl). Every test is solved with the settings below
# and written to OUT/<solver>/<test>/spectrum.txt (omega, A) with the
# seconds it took in time.txt.
#
# Options (defaults in brackets):
#
#     --solver NAME   MaxEnt, StochAC, StochSK or StochOM [MaxEnt]
#     --beta B        inverse temperature [20.0]
#     --wmin X        left end of the frequency mesh [-8.0]
#     --wmax X        right end of the frequency mesh [8.0]
#     --nmesh N       points of the frequency mesh [801]
#     --noise D       error bar given to the solver; 0 takes the third column [0.0]
#     --shard I       solve the tests with index % nshards == shard [0]
#     --nshards N     [1]
#
# The solver blocks are the defaults of the package (src/types.jl), which
# are also the settings of its own imaginary-time test (test/basic/A09)
# apart from the MaxEnt block, which is the one ACTest uses for
# imaginary-time data (test/A09). BarRat, NevanAC and StochPX take
# Matsubara-frequency data only and are not run here.
#

using ACFlow
using DelimitedFiles
using Printf

const BLOCKS = Dict{String,Dict{String,Any}}(
    "MaxEnt" => Dict{String,Any}("method" => "chi2kink", "stype" => "sj", "nalph" => 12,
                                 "alpha" => 1e12, "ratio" => 10.0, "blur" => -1.0),
    "StochAC" => Dict{String,Any}("nfine" => 10000, "ngamm" => 512, "nwarm" => 4000, "nstep" => 4000000,
                                  "ndump" => 40000, "nalph" => 20, "alpha" => 1.0, "ratio" => 1.2),
    "StochSK" => Dict{String,Any}("method" => "chi2min", "nfine" => 100000, "ngamm" => 1000, "nwarm" => 1000,
                                  "nstep" => 20000, "ndump" => 200, "retry" => 10, "theta" => 1e6, "ratio" => 0.9),
    "StochOM" => Dict{String,Any}("ntry" => 2000, "nstep" => 1000, "nbox" => 100, "sbox" => 0.005,
                                  "wbox" => 0.02, "norm" => -1.0),
)

function parse_options(args)
    opt = Dict{String,Any}("data" => "", "out" => "", "solver" => "MaxEnt", "beta" => 20.0, "wmin" => -8.0,
                           "wmax" => 8.0, "nmesh" => 801, "noise" => 0.0, "shard" => 0, "nshards" => 1)
    length(args) % 2 == 0 || error("options come in pairs: --key value")
    for i in 1:2:length(args)
        key = replace(args[i], r"^--" => "")
        haskey(opt, key) || error("unknown option: $(args[i])")
        v = args[i+1]
        opt[key] = opt[key] isa Int ? parse(Int, v) : opt[key] isa Float64 ? parse(Float64, v) : v
    end
    return opt
end

function main()
    opt = parse_options(ARGS)
    data, out, solver = abspath(opt["data"]), abspath(opt["out"]), opt["solver"]
    tests = sort(filter(d -> isfile(joinpath(data, d, "green.txt")), readdir(data)))
    for (i, t) in enumerate(tests)
        (i - 1) % opt["nshards"] == opt["shard"] || continue
        dest = joinpath(out, solver, t)
        isfile(joinpath(dest, "time.txt")) && continue
        mkpath(dest)
        d = readdlm(joinpath(data, t, "green.txt"); comments = true)
        tau, G = d[:, 1], d[:, 2]
        err = opt["noise"] > 0 ? fill(opt["noise"], length(tau)) : d[:, 3]
        B = Dict{String,Any}("solver" => solver, "ktype" => "fermi", "mtype" => "flat", "grid" => "ftime",
                             "mesh" => "linear", "ngrid" => length(tau), "nmesh" => opt["nmesh"],
                             "wmax" => opt["wmax"], "wmin" => opt["wmin"], "beta" => opt["beta"])
        cd(dest) do
            t0 = time()
            status = "ok"
            try
                setup_param(B, BLOCKS[solver])
                mesh, A, _ = redirect_stdout(devnull) do
                    solve(tau, G, err)
                end
                open("spectrum.txt", "w") do f
                    for k in eachindex(mesh)
                        @printf(f, "%20.12e %20.12e\n", mesh[k], A[k])
                    end
                end
            catch e
                status = "failed: " * first(sprint(showerror, e), 300)
            end
            open("time.txt", "w") do f
                @printf(f, "%.2f\n%s\n", time() - t0, status)
            end
            @printf("%s %s %.1f s %s\n", solver, t, time() - t0, status)
            flush(stdout)
        end
    end
end

main()

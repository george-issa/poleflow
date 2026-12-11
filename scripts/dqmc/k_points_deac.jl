# SmoQyDEAC on G(k, tau) bins, one momentum at a time.
#
# DATA is a .jld2 file holding "G_k" of shape (bins, tau, k) on tau = 0 ... beta,
# as in the Holstein run of scripts/dqmc/k_points.py, or a folder of text files
# G_k<k>.txt with one bin per line (scripts/dqmc/judge_ring_k.py export).  The
# settings are those of the script that came with the Holstein data (100 bins,
# 100 runs per bin, 5000 generations, target fitness 1.5, covariance of the
# bins); only the list of momenta is new.
#
#   julia --threads=8 --project=@deac scripts/dqmc/k_points_deac.jl DATA OUTDIR BETA [k ...]
#
# Writes OUTDIR/DEAC_spec_<k>.jld2 ("A", "ωs", "σ", "runtime", ...).  A momentum
# whose file is there is skipped, so a stopped run goes on where it was.

using SmoQyDEAC
using JLD2

function main()
    data, out, beta = ARGS[1], ARGS[2], parse(Float64, ARGS[3])
    mkpath(out)
    local bins, n_k
    if isdir(data)
        files = filter(f -> occursin(r"^G_k\d+\.txt$", f), readdir(data))
        n_k = length(files)
        bins = k -> permutedims(reduce(hcat, [parse.(Float64, split(l)) for l in eachline(joinpath(data, "G_k$(k).txt"))]))
    else
        G_k = load(data)["G_k"]
        n_k = size(G_k, 3)
        bins = k -> G_k[:, :, k]
    end
    ks = length(ARGS) > 3 ? parse.(Int, ARGS[4:end]) : collect(1:n_k)
    ws = collect(LinRange(-15.0, 15.0, 1001))
    for k in ks
        file = joinpath(out, "DEAC_spec_$(k).jld2")
        if isfile(file)
            println("k = $k: $file is there")
            continue
        end
        println("k = $k")
        flush(stdout)
        G = bins(k)
        taus = collect(LinRange(0.0, beta, size(G, 2)))
        DEAC_Binned(G, beta, taus, ws, "time_fermionic", 100, 100,
                    file, joinpath(out, "chk_$(k).jld2");
                    find_fitness_floor = false, number_of_generations = 5_000,
                    keep_bin_data = false, verbose = true, fitness = 1.5)
        flush(stdout)
    end
end

main()

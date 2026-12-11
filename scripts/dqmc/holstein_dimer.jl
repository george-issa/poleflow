# Known-answer DQMC data with phonons: a Holstein dimer.
#
# Two sites joined by a hopping t = 1, one phonon of frequency Omega on each site,
# coupled to the density of its site in the particle-hole symmetric form,
#
#   H = -t sum_s (c+_1s c_2s + h.c.) + sum_i [ P_i^2 / 2 + Omega^2 X_i^2 / 2 + alpha X_i (n_i - 1) ] - mu N .
#
# With b = (Omega X + i P) / sqrt(2 Omega) this is the Hamiltonian of
# `poleflow.data.exact_models.holstein_cluster` with g = alpha / sqrt(2 Omega), whose
# spectrum is exact up to the truncation of the phonons.  There is no sign problem at
# any mu.  The two momenta of the dimer are the bonding and the antibonding orbital:
# G(k, tau) = [G_11 + G_22] / 2 +- G_12, read from the position bins by
# `judge_dimer_k.py`.
#
#   julia --project=scripts/dqmc scripts/dqmc/holstein_dimer.jl <Omega> <alpha> <mu> <beta> <dtau> <N_bins> <bin_size> <outdir> [seed]
#
# Updates as in the Holstein tutorial of SmoQyDQMC 2.0.11: reflection and hybrid Monte
# Carlo with exact Fourier acceleration (its swap update needs two unit cells).  The
# package requires periodic lattices, so the dimer is one unit cell holding two
# orbitals (as in hubbard_dimer.jl).

using SmoQyDQMC
import SmoQyDQMC.LatticeUtilities as lu
import SmoQyDQMC.JDQMCFramework as dqmcf
using Random
using Printf

function run_dimer(; Ω, α, μ, β, Δτ, N_bins, bin_size, filepath, seed, N_therm = 5_000, Nt = 8,
                   n_stab = 10, δG_max = 1e-6, symmetric = true)

    N_measurements = N_bins * bin_size
    datafolder_prefix = @sprintf "holstein_dimer_w%.2f_a%.4f_mu%.2f_b%.2f_dt%.3f" Ω α μ β Δτ
    simulation_info = SimulationInfo(filepath = filepath, datafolder_prefix = datafolder_prefix,
                                     write_bins_concurrent = false, sID = 1)
    initialize_datafolder(simulation_info)
    rng = Xoshiro(seed)

    r1, r2 = [0.0], [0.5]
    unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [r1, r2])
    lattice = lu.Lattice(L = [1], periodic = [true])
    model_geometry = ModelGeometry(unit_cell, lattice)
    bond = lu.Bond(orbitals = (1, 2), displacement = [0])
    bond_id = add_bond!(model_geometry, bond)

    tight_binding_model = TightBindingModel(
        model_geometry = model_geometry, t_bonds = [bond], t_mean = [1.0], t_std = [0.0],
        ϵ_mean = [0.0, 0.0], ϵ_std = [0.0, 0.0], μ = μ)
    electron_phonon_model = ElectronPhononModel(
        model_geometry = model_geometry, tight_binding_model = tight_binding_model)
    for (orbital, r) in enumerate((r1, r2))
        phonon_id = add_phonon_mode!(electron_phonon_model = electron_phonon_model,
                                     phonon_mode = PhononMode(basis_vec = r, Ω_mean = Ω))
        add_holstein_coupling!(
            electron_phonon_model = electron_phonon_model, model_geometry = model_geometry,
            holstein_coupling = HolsteinCoupling(
                model_geometry = model_geometry, phonon_id = phonon_id, orbital_id = orbital,
                displacement = [0], α_mean = α, ph_sym_form = true))
    end
    model_summary(simulation_info = simulation_info, β = β, Δτ = Δτ, model_geometry = model_geometry,
                  tight_binding_model = tight_binding_model, interactions = (electron_phonon_model,))

    tight_binding_parameters = TightBindingParameters(
        tight_binding_model = tight_binding_model, model_geometry = model_geometry, rng = rng)
    electron_phonon_parameters = ElectronPhononParameters(
        β = β, Δτ = Δτ, electron_phonon_model = electron_phonon_model,
        tight_binding_parameters = tight_binding_parameters, model_geometry = model_geometry, rng = rng)

    measurement_container = initialize_measurement_container(model_geometry, β, Δτ)
    initialize_measurements!(measurement_container, tight_binding_model)
    initialize_measurements!(measurement_container, electron_phonon_model)
    initialize_correlation_measurements!(
        measurement_container = measurement_container, model_geometry = model_geometry,
        correlation = "greens", time_displaced = true, pairs = [(1, 1), (2, 2), (1, 2)])

    fpi = FermionPathIntegral(tight_binding_parameters = tight_binding_parameters, β = β, Δτ = Δτ)
    initialize!(fpi, electron_phonon_parameters)
    B = initialize_propagators(fpi, symmetric = symmetric, checkerboard = false)
    fgc = dqmcf.FermionGreensCalculator(B, β, Δτ, n_stab)
    fgc_alt = dqmcf.FermionGreensCalculator(fgc)
    G = zeros(eltype(B[1]), size(B[1]))
    logdetG, sgndetG = dqmcf.calculate_equaltime_greens!(G, fgc)
    G_ττ = similar(G); G_τ0 = similar(G); G_0τ = similar(G)
    δG = zero(logdetG)
    δθ = zero(logdetG)
    hmc_updater = EFAHMCUpdater(electron_phonon_parameters = electron_phonon_parameters,
                                G = G, Nt = Nt, Δt = π / (2 * Nt))
    acc = Dict("reflection" => 0.0, "hmc" => 0.0)

    function sweep!()
        (a, logdetG, sgndetG) = reflection_update!(
            G, logdetG, sgndetG, electron_phonon_parameters, fermion_path_integral = fpi,
            fermion_greens_calculator = fgc, fermion_greens_calculator_alt = fgc_alt, B = B, rng = rng)
        acc["reflection"] += a
        (a, logdetG, sgndetG, δG, δθ) = hmc_update!(
            G, logdetG, sgndetG, electron_phonon_parameters, hmc_updater, fermion_path_integral = fpi,
            fermion_greens_calculator = fgc, fermion_greens_calculator_alt = fgc_alt, B = B,
            δG_max = δG_max, δG = δG, δθ = δθ, rng = rng)
        acc["hmc"] += a
        return nothing
    end

    for n in 1:N_therm
        sweep!()
    end
    δG = zero(logdetG)
    δθ = zero(logdetG)
    for measurement in 1:N_measurements
        sweep!()
        (logdetG, sgndetG, δG, δθ) = make_measurements!(
            measurement_container, logdetG, sgndetG, G, G_ττ, G_τ0, G_0τ,
            fermion_path_integral = fpi, fermion_greens_calculator = fgc, B = B,
            δG_max = δG_max, δG = δG, δθ = δθ, model_geometry = model_geometry,
            tight_binding_parameters = tight_binding_parameters,
            coupling_parameters = (electron_phonon_parameters,))
        write_measurements!(measurement_container = measurement_container,
                            simulation_info = simulation_info, model_geometry = model_geometry,
                            measurement = measurement, bin_size = bin_size, Δτ = Δτ)
    end
    merge_bins(simulation_info)
    n_sweeps = N_measurements + N_therm
    metadata = Dict("Omega" => Ω, "alpha" => α, "mu" => μ, "beta" => β, "dtau" => Δτ, "N_bins" => N_bins,
                    "bin_size" => bin_size, "N_therm" => N_therm, "Nt" => Nt, "seed" => seed,
                    "symmetric" => symmetric, "dG" => δG,
                    "reflection_acceptance_rate" => acc["reflection"] / n_sweeps,
                    "hmc_acceptance_rate" => acc["hmc"] / n_sweeps)
    save_simulation_info(simulation_info, metadata)
    process_measurements(datafolder = simulation_info.datafolder, n_bins = N_bins, export_to_csv = false)
    println("datafolder: ", simulation_info.datafolder)
    return simulation_info.datafolder
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_dimer(Ω = parse(Float64, ARGS[1]), α = parse(Float64, ARGS[2]), μ = parse(Float64, ARGS[3]),
              β = parse(Float64, ARGS[4]), Δτ = parse(Float64, ARGS[5]), N_bins = parse(Int, ARGS[6]),
              bin_size = parse(Int, ARGS[7]), filepath = ARGS[8],
              seed = length(ARGS) > 8 ? parse(Int, ARGS[9]) : 1234)
end

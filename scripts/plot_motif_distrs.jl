# ==============================================================================
# This code is used in the manuscript: 
# 'Heterogeneous plasticity rules generate diverse structures in recurrent networks'
# authors: Claudia Cusseddu, Dylan Festa, Christoph Miehl, Julijana Gjorgjieva
# affiliation: Technical University of Munich, Germany 
# contact: claudia.cusseddu@tum.de
# biorxiv preprint: https://doi.org/10.64898/2026.10.26.760407 (2026)
# =============================================================================
using DrWatson
@quickactivate
using JLD2
using LinearAlgebra, Statistics
using Plots
using Printf

# ==============================================================================
# MOTIF FREQUENCY HISTOGRAMS FOR THE 75E/25I NETWORK (sim_networks.jl)
# ==============================================================================
# For a given plasticity rule ('H', 'A', or 'S'), this script:
#   1. loads all simulation results saved by sim_networks.jl under
#      datadir("sims_networks", "rule_<RULE>") and extracts the final E->E
#      weight matrix (75 x 75) of every trial. These matrices are cached in a
#      small file (datadir("analysis")) so that the heavy result files are read
#      only once.
#   2. counts the 16 canonical 3-node motifs (Itzkovitz et al., 2003) in the
#      thresholded E->E network of every trial and normalises the counts to
#      frequencies. Motif 16 (all-to-all) is further split into
#         - "at max":  all 6 links >= wmax - tol
#         - "inbounds": at least one link below wmax - tol
#   3. plots, for every (theta, gamma) pair, the histogram of motif
#      frequencies (mean +- std across trials, or a single trial).
# ==============================================================================

# ------------------------------------------------------------------------------
# USER SETTINGS
# ------------------------------------------------------------------------------
const RULE = 'H'                  # 'H' - Hebbian, 'A' - anti-Hebbian, or 'S' - symmetric (must match sim_networks.jl)
const TARGET_TRIAL = nothing      # an integer (1, 2, ...) for a single trial, or `nothing` for mean +- std across trials
const FORCE_RELOAD = false        # true = ignore the cache and re-read all simulation files

const NE = 75                     # number of excitatory neurons (must match sim_networks.jl)
const WMAX = 1.0                  # E->E upper bound (must match `w_max_ee` in sim_networks.jl)
const W_THRESH = 0.12             # threshold above which a synapse is connected
const TOL = 0.05                  # tolerance below WMAX for a link to count as "at max"
const N_MOTIFS = 16

# ==============================================================================
# MOTIF COUNTING
# ==============================================================================
"""
    motif_distribution_updated(W, wmax, w_thresh; tol=TOL) -> Vector{Int}

Count the 16 canonical 3-node motifs in the thresholded connectivity matrix
`W` (entries > `w_thresh` are connected). Returns a vector of 18 counts:

- entries 1:15 : motifs 1-15
- entry  16    : motif 16 (all-to-all), total
- entry  17    : motif 16 with all 6 links >= `wmax - tol` ("at max")
- entry  18    : motif 16 with at least one link below `wmax - tol` ("inbounds"),
                 i.e. entry 16 - entry 17

Works for any network size N (counts are over all node triplets).
Based on the method of S. Itzkovitz, R. Milo, N. Kashtan, G. Ziv, and U. Alon,
"Subgraphs in random networks", Phys Review E 68, 026127 (2003).
"""
function motif_distribution(W::AbstractMatrix{<:Real}, wmax::Real, w_thresh::Real; tol::Real=TOL)
    N = size(W, 1)

    M = Float64.(W .> w_thresh)
    M[diagind(M)] .= 0.0
    M = Matrix(M')
    S = M .* (M .== M')
    A = M - S
    Mtilde = ones(N, N) - M
    Stilde = Mtilde .* (Mtilde .== Mtilde')
    Stilde[diagind(Stilde)] .= 0.0

    S_full = S .* (W' .>= wmax - tol) .* (W .>= wmax - tol)

    m1  = sum((Stilde * Stilde) .* Stilde) / 6
    m2  = sum((Stilde * Stilde) .* A)
    m3  = sum((Stilde * Stilde) .* S) / 2
    m4  = (sum((A' * A) .* Mtilde .* Mtilde') - tr(A' * A)) / 2
    m5  = (sum((A * A') .* Mtilde .* Mtilde') - tr(A * A')) / 2
    m6  = sum((A * A) .* Mtilde .* Mtilde')
    m7  = sum((S * A') .* Mtilde .* Mtilde')
    m8  = sum((S * A) .* Mtilde .* Mtilde')
    m9  = (sum((S * S) .* Mtilde .* Mtilde') - tr(S * S)) / 2
    m10 = sum((A * A) .* A)
    m11 = sum((A' * A') .* A) / 3
    m12 = sum((A' * A) .* S) / 2
    m13 = sum((A * A) .* S)
    m14 = sum((A * A') .* S) / 2
    m15 = sum((S * S) .* A)
    m16_tot  = sum((S * S) .* S) / 6
    m16_full = sum((S_full * S_full) .* S_full) / 6
    m16_inb  = m16_tot - m16_full

    return round.(Int, [m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15,
                        m16_tot, m16_full, m16_inb])
end

# ==============================================================================
# LOADING RESULTS
# ==============================================================================
"""
    load_final_weights(rule; sims_dir, cache_file, force=false)

Return a NamedTuple of vectors `(theta, gamma, trial, final_weights)` with one
entry per simulation, where `final_weights` is the NE x NE E->E block of the
final weight matrix.
"""
function load_final_weights(rule::Char;
        sims_dir::String = datadir("sims_networks", "rule_$rule"),
        cache_file::String = datadir("analysis", "final_weights_networks_$rule.jld2"),
        force::Bool = false)

    if isfile(cache_file) && !force
        @info "Loading cached final weights from $cache_file"
        c = load(cache_file)
        return (theta = c["theta"], gamma = c["gamma"], trial = c["trial"],
                final_weights = c["final_weights"])
    end

    isdir(sims_dir) || error("Directory not found: $sims_dir")
    files = sort(filter(f -> endswith(f, ".jld2"), readdir(sims_dir; join=true)))
    isempty(files) && error("No .jld2 files found in $sims_dir")
    println("Found $(length(files)) simulation files.")

    theta = Float64[]; gamma = Float64[]; trial = Int[]
    final_weights = Matrix{Float64}[]
    for (k, f) in enumerate(files)
        th, ga, tr = load(f, "theta_nominal", "gamma_nominal", "trial")
        result = load(f, "result")
        Wfull = result["sim_wfin"]
        push!(theta, th); push!(gamma, ga); push!(trial, tr)
        push!(final_weights, Matrix(Wfull[1:NE, 1:NE]))
        result = nothing   # free the result dict before the next file
        k % 10 == 0 && println("  read $k / $(length(files))")
    end

    mkpath(dirname(cache_file))
    jldsave(cache_file; theta, gamma, trial, final_weights)
    @info "Saved cache: $cache_file"
    return (; theta, gamma, trial, final_weights)
end

# ==============================================================================
# MOTIF CUBE: frequencies for every (theta, gamma, trial)
# ==============================================================================
"""
    compute_motif_cube(data; wmax=WMAX, w_thresh=W_THRESH, tol=TOL)

Compute the normalised motif frequencies of every simulation. Returns a
NamedTuple `(thetas, gammas, cube)` where `cube` has size
(n_theta, n_gamma, max_trial, 18) and is filled with NaN where no simulation
exists. Frequencies are normalised by the sum of motifs 1-16; 
entries 17 and 18 are the "at max"/"inbounds" parts
of motif 16 and are normalised by the same quantity.
"""
function compute_motif_cube(data; wmax::Real=WMAX, w_thresh::Real=W_THRESH, tol::Real=TOL)
    thetas = sort(unique(data.theta))
    gammas = sort(unique(data.gamma))
    max_trial = maximum(data.trial)
    cube = fill(NaN, length(thetas), length(gammas), max_trial, N_MOTIFS + 2)

    println("Computing motif distribution for every simulation...")
    for i in eachindex(data.theta)
        it = findfirst(==(data.theta[i]), thetas)
        ig = findfirst(==(data.gamma[i]), gammas)
        tr = data.trial[i]
        mot = motif_distribution(data.final_weights[i], wmax, w_thresh; tol=tol)
        tot = sum(mot[1:N_MOTIFS])
        tot > 0 && (cube[it, ig, tr, :] .= mot ./ tot)
    end
    return (; thetas, gammas, cube)
end

# NaN-aware mean/std along the trial dimension of a (n_trials x n_vals) matrix
function _nanmean_std(X::AbstractMatrix)
    nv = size(X, 2)
    m = fill(NaN, nv); s = fill(NaN, nv)
    for j in 1:nv
        v = filter(!isnan, X[:, j])
        isempty(v) && continue
        m[j] = mean(v)
        s[j] = length(v) > 1 ? std(v) : 0.0
    end
    return m, s
end

# ==============================================================================
# PLOTTING
# ==============================================================================
const COL_BASE = RGB(0.2, 0.4, 0.6)   # motifs 1-16 with weights at bounds
const COL_FULL = RGB(0.8, 0.4, 0.1)   # motif 16 with weights within bounds

"""
    plot_motif_distributions(res; target_trial=nothing)

One small histogram per (theta, gamma) pair (theta = rows, gamma = columns).
Bars show the mean motif frequency across trials, with std error bars, or the
single trial `target_trial` (no error bars). Motif 16 is drawn as a stacked bar:
blue = at least one link within bounds, orange = all six links at max.
"""
function plot_motif_distributions(res; target_trial=nothing)
    n_th, n_ga = length(res.thetas), length(res.gammas)
    plots = Plots.Plot[]

    for it in 1:n_th, ig in 1:n_ga
        title_str = @sprintf("θ=%g γ=%g", res.thetas[it], res.gammas[ig])
        data_trials = res.cube[it, ig, :, :]          # (max_trial x 18)

        if isnothing(target_trial)
            m_avg, m_std = _nanmean_std(data_trials)
        else
            target_trial <= size(data_trials, 1) || error("target_trial=$target_trial not available")
            m_avg = vec(data_trials[target_trial, :])
            m_std = zeros(length(m_avg))
        end

        is_bottom = it == n_th
        is_left   = ig == 1
        kw = (legend = false, framestyle = :box, grid = false,
              titlefontsize = 7, tickfontsize = 5, ylims = (0, 1),
              xticks = is_bottom ? (1:N_MOTIFS, string.(1:N_MOTIFS)) : false,
              yformatter = is_left ? :auto : (_ -> ""),
              bar_width = 0.8, linecolor = :match)

        if all(isnan, m_avg)
            push!(plots, plot(; title = title_str, kw...))
            continue
        end

        tot16, full16 = m_avg[16], m_avg[17]
        p = bar(1:15, m_avg[1:15]; yerror = m_std[1:15], color = COL_BASE,
                title = title_str, kw...)
        # motif 16: orange = total, blue overlay = part with at least one link in bounds
        bar!(p, [16], [tot16]; yerror = [m_std[16]], color = COL_FULL, kw...)
        bar!(p, [16], [max(0.0, tot16 - full16)]; color = COL_BASE, kw...)
        push!(plots, p)
    end

    fig = plot(plots...; layout = (n_th, n_ga), size = (260 * n_ga, 200 * n_th),
               left_margin = 2Plots.mm, bottom_margin = 2Plots.mm)
    return fig
end

# ==============================================================================
# RUN
# ==============================================================================
mkpath(plotsdir())
println("Loading simulation results...")
data = load_final_weights(RULE; force = FORCE_RELOAD)
res  = compute_motif_cube(data)

fig = plot_motif_distributions(res; target_trial = TARGET_TRIAL)
suffix = isnothing(TARGET_TRIAL) ? "avg" : "trial$(TARGET_TRIAL)"
out = plotsdir("motif_hist_networks_$(RULE)_$suffix.png")
savefig(fig, out)
println("Saved: $out")
println("Colors: blue = motifs 1-15 and motif 16 with >=1 link in bounds; orange = motif 16 with all links >= wmax - tol")
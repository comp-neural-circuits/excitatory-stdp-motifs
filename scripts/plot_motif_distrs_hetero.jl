using DrWatson
@quickactivate
using JLD2
using LinearAlgebra, Statistics
using Plots
using Printf

# ==============================================================================
# MOTIF FREQUENCY HISTOGRAMS FOR THE 3-SUBPOPULATION NETWORK
# (output of the script with RULES = "HHH", "HAS", ...)
# ==============================================================================
# For a given combination of rules (e.g. "HAS") this script:
#   1. loads all simulation files in datadir("sims_networks", "rules_<RULES>")
#      and extracts the final E->E weight matrix (75 x 75) of every trial,
#      together with the (theta, gamma) of each subpopulation. Cached in
#      datadir("analysis").
#   2. counts the 16 canonical 3-node motifs (Itzkovitz et al., 2003) in
#         - the whole E->E network (75 neurons)
#         - each within-subpopulation block E1->E1, E2->E2, E3->E3 (25 neurons each)
#      Motif 16 is split into "at max" / "inbounds" as in the original script.
#   3. plots one histogram per group (whole network, E1, E2, E3): mean +- std
#      across trials, or a single trial.
#
# ==============================================================================

# ------------------------------------------------------------------------------
# USER SETTINGS
# ------------------------------------------------------------------------------
const RULES = "HAS"               # must match RULES in the simulation script ("HHH", "HAS", ...)
const TARGET_TRIAL = nothing      # integer for a single trial, or `nothing` for mean +- std across trials
const FORCE_RELOAD = false        # true = ignore the cache and re-read all simulation files

const NE = 75                     # number of excitatory neurons
const NSUB = 3                    # number of subpopulations
const WMAX = 1.0                  # E->E upper bound (`w_max_ee` in the simulation)
const W_THRESH = 0.12             # threshold above which a synapse is connected
const TOL = 0.05                  # tolerance below WMAX for a link to count as "at max"
const N_MOTIFS = 16

@assert length(RULES) == NSUB && all(c -> c in ('H', 'A', 'S'), RULES)

const NSUBSIZE = NE ÷ NSUB
const SUB_IDX = [(k-1)*NSUBSIZE+1 : k*NSUBSIZE for k in 1:NSUB]
# groups: 1 = whole E->E network, 2..4 = E1, E2, E3 (within-block)
const GROUP_IDX = vcat([1:NE], SUB_IDX)
const N_GROUPS = length(GROUP_IDX)

# ==============================================================================
# MOTIF COUNTING, based on Itzkovitz et al. (2003) 
# ==============================================================================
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
    load_final_weights(rules; sims_dir, cache_file, force=false)

Returns a NamedTuple `(trial, theta, gamma, final_weights)` with one entry per
trial. `theta` and `gamma` are vectors of length 3 (E1, E2, E3), and
`final_weights` is the NE x NE E->E block of the final weight matrix.
"""
function load_final_weights(rules::String;
        sims_dir::String = datadir("sims_networks", "rules_$rules"),
        cache_file::String = datadir("analysis", "final_weights_subpops_$rules.jld2"),
        force::Bool = false)

    if isfile(cache_file) && !force
        @info "Loading cached final weights from $cache_file"
        c = load(cache_file)
        return (trial = c["trial"], theta = c["theta"], gamma = c["gamma"],
                final_weights = c["final_weights"])
    end

    isdir(sims_dir) || error("Directory not found: $sims_dir")
    files = sort(filter(f -> endswith(f, ".jld2"), readdir(sims_dir; join=true)))
    isempty(files) && error("No .jld2 files found in $sims_dir")
    println("Found $(length(files)) simulation files.")

    trial = Int[]
    theta = Vector{Float64}[]; gamma = Vector{Float64}[]
    final_weights = Matrix{Float64}[]
    for (k, f) in enumerate(files)
        tr = load(f, "trial")
        result = load(f, "result")
        result["rules"] == rules || @warn "File $f has rules=$(result["rules"]), expected $rules"
        push!(trial, tr)
        push!(theta, [result["theta1"], result["theta2"], result["theta3"]])
        push!(gamma, [result["gamma1"], result["gamma2"], result["gamma3"]])
        push!(final_weights, Matrix(result["sim_wfin"][1:NE, 1:NE]))
        result = nothing   # free memory before the next file
        println("  read $k / $(length(files))")
    end

    mkpath(dirname(cache_file))
    jldsave(cache_file; trial, theta, gamma, final_weights)
    @info "Saved cache: $cache_file"
    return (; trial, theta, gamma, final_weights)
end

# ==============================================================================
# MOTIF CUBE: frequencies for every (trial, group)
# ==============================================================================
"""
    compute_motif_cube(data)

Returns `(trials, cube)` with `cube` of size (n_trials, N_GROUPS, 18), NaN where
no motifs were found. Frequencies are normalised by the sum of motifs 1-16
within each group.
"""
function compute_motif_cube(data; wmax::Real=WMAX, w_thresh::Real=W_THRESH, tol::Real=TOL)
    trials = sort(unique(data.trial))
    cube = fill(NaN, length(trials), N_GROUPS, N_MOTIFS + 2)

    println("Computing motif distributions...")
    for i in eachindex(data.trial)
        it = findfirst(==(data.trial[i]), trials)
        for (g, idx) in enumerate(GROUP_IDX)
            mot = motif_distribution(data.final_weights[i][idx, idx], wmax, w_thresh; tol=tol)
            tot = sum(mot[1:N_MOTIFS])
            tot > 0 && (cube[it, g, :] .= mot ./ tot)
        end
    end
    return (; trials, cube)
end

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
const COL_BASE = RGB(0.2, 0.4, 0.6)   # motifs 1-15, and motif 16 with >=1 link in bounds
const COL_FULL = RGB(0.8, 0.4, 0.1)   # motif 16 with all links at max

function group_title(g, data, res, target_trial)
    if g == 1
        base = "E→E (all), rules $RULES"
        return isnothing(target_trial) ? base : base
    end
    k = g - 1
    base = "E$k (rule $(RULES[k]))"
    if !isnothing(target_trial)
        i = findfirst(==(res.trials[target_trial]), data.trial)
        base *= @sprintf(" θ=%.2f γ=%.2f", data.theta[i][k], data.gamma[i][k])
    end
    return base
end

"""
    plot_motif_distributions(data, res; target_trial=nothing)

One histogram per group (whole E->E network, E1, E2, E3). Mean +- std across
trials, or the single trial at position `target_trial` in the sorted trial list
(then θ, γ of each subpopulation are shown in the titles).
"""
function plot_motif_distributions(data, res; target_trial=nothing)
    plots = Plots.Plot[]

    for g in 1:N_GROUPS
        trials_g = res.cube[:, g, :]          # (n_trials x 18)
        if isnothing(target_trial)
            m_avg, m_std = _nanmean_std(trials_g)
        else
            target_trial <= size(trials_g, 1) || error("target_trial=$target_trial not available")
            m_avg = vec(trials_g[target_trial, :])
            m_std = zeros(length(m_avg))
        end

        kw = (legend = false, framestyle = :box, grid = false,
              titlefontsize = 8, tickfontsize = 6, ylims = (0, 1),
              xticks = (1:N_MOTIFS, string.(1:N_MOTIFS)),
              bar_width = 0.8, linecolor = :match)
        title_str = group_title(g, data, res, target_trial)

        if all(isnan, m_avg)
            push!(plots, plot(; title = title_str, kw...))
            continue
        end

        tot16, full16 = m_avg[16], m_avg[17]
        p = bar(1:15, m_avg[1:15]; yerror = m_std[1:15], color = COL_BASE,
                title = title_str, kw...)
        # motif 16: orange = total, blue overlay = part with >=1 link in bounds
        bar!(p, [16], [tot16]; yerror = [m_std[16]], color = COL_FULL, kw...)
        bar!(p, [16], [max(0.0, tot16 - full16)]; color = COL_BASE, kw...)
        push!(plots, p)
    end

    return plot(plots...; layout = (2, 2), size = (900, 600),
                left_margin = 3Plots.mm, bottom_margin = 3Plots.mm)
end

# ==============================================================================
# RUN
# ==============================================================================
mkpath(plotsdir())
println("Loading simulation results...")
data = load_final_weights(RULES; force = FORCE_RELOAD)
res  = compute_motif_cube(data)

fig = plot_motif_distributions(data, res; target_trial = TARGET_TRIAL)
suffix = isnothing(TARGET_TRIAL) ? "avg" : "trial$(TARGET_TRIAL)"
out = plotsdir("motif_hist_subpops_$(RULES)_$suffix.png")
savefig(fig, out)
println("Saved: $out")
println("Colors: blue = motifs 1-15 and motif 16 with >=1 link in bounds; orange = motif 16 with all links >= wmax - tol")
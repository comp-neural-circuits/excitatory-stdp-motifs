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
using IterTools
using HawkesSimulator ; global const H = HawkesSimulator
using LinearAlgebra, Statistics
using ProgressMeter
using InvertedIndices # for Not()
using Printf
using JLD2
using Random

# ==============================================================================
# SCRIPT DESCRIPTION
# ==============================================================================

# This script runs simulations of a recurrent spiking network (Hawkes process model)
# with 75 excitatory and 25 inhibitory neurons. The excitatory neurons are split into
# three equally sized subpopulations (E1, E2, E3, 25 neurons each), and each subpopulation
# can follow a DIFFERENT STDP rule on its incoming excitatory synapses.
# All I->E synapses follow the same homeostatic inhibitory plasticity rule, based on
# Vogels et al. (2011). E->I and I->I synapses are static.
#
# This is the generalization of the single-rule parameter sweep script
# (one rule for all E->E synapses, with RULE = 'H', 'A' or 'S').
#
# IMPORTANT: Currently, n_trials = 5 independent trials are run, each with a different random seed. 
# To reproduce the manuscript results, the user should change it to n_trials = 500.
# Moreover, the user should change the constant RULES to one of the following 10 combinations of plasticity rules:
#
# ------------------------------------------------------------------------------
# HOW TO CHOOSE THE PLASTICITY RULES: the constant `RULES` below
# ------------------------------------------------------------------------------
# `RULES` is a string of three letters: the rule of subpopulation E1, E2 and E3,
# in this order. Each letter can be:
#     'H' = Hebbian        (PairSTDP)
#     'A' = anti-Hebbian   (PairSTDP with swapped potentiation/depression)
#     'S' = symmetric      (SymmetricSTDP)
#
# The rule of a subpopulation is applied to its incoming excitatory synapses
# (i.e., to the whole row-block of the weight matrix: synapses from E1, E2 and E3
# onto the neurons of that subpopulation).
#
# There are 10 distinct combinations of the three rules (the order of the letters
# only changes which subpopulation gets which label, so the combinations below are
# listed with letters in the order H, A, S):
#     Three equal rules : HHH, AAA, SSS
#     Two equal rules   : HHA, HHS, HAA, AAS, HSS, ASS
#     All different     : HAS   
#
# Each subpopulation has its own (theta, gamma) STDP parameters, drawn independently
# and uniformly in [0.25, 3.0], so two subpopulations with the same rule can still have
# different parameters.
#
# For every trial, results are saved to an individual .jld2 file.
#
# To reload a result file later for analysis in Julia:
#   using JLD2
#   data = load("HASnet_tr1.jld2")
#   data["result"]     # -> full results Dict
#   data["mypars"]     # -> lightweight parameters Dict
#   data["total_spikes"]
#   data["rule"]       # -> e.g. "HAS"
# ==============================================================================

const RULES = "HAS"    # plasticity rules of subpopulations E1, E2, E3 (see description above)

@assert length(RULES) == 3 && all(c -> c in ('H', 'A', 'S'), RULES) "RULES must be a string of 3 letters, each one of 'H', 'A', 'S'"

const n_trials = 5       # number of independent trials (different random seeds)
const nspikes = 100_000_000  # number of spikes per simulation (defines its duration)
const delta_t_rates = 250.0 # bin size (s) for instantaneous rate computation

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

"""
    make_ee_plasticity(rule, A, τplus, θ, γ, w_min, w_max, n_post, n_pre)

Build the E->E plasticity rule object for one block of the weight matrix
(`n_post` postsynaptic neurons x `n_pre` presynaptic neurons).

- `rule`   : 'H' (Hebbian), 'A' (anti-Hebbian) or 'S' (symmetric)
- `A`      : STDP learning rate scale
- `τplus`  : potentiation time constant (s)
- `θ`      : depression/potentiation ratio parameter
- `γ`      : ratio of STDP time constants (τminus/τplus)
- `w_min`, `w_max` : lower and upper bounds of the synaptic weights

In all three cases Aplus/Aminus/τminus are derived in the same way from A, τplus, θ and γ
"""
function make_ee_plasticity(rule::Char, A, τplus, θ, γ, w_min, w_max, n_post::Int, n_pre::Int)
    τminus = γ * τplus
    Aplus = A / τplus
    Aminus = -θ * A / τminus
    bounds = H.PlasticityBoundsLowHigh(w_min, w_max)
    if rule == 'H'
        return H.PairSTDP(τplus, τminus, Aplus, Aminus, n_post, n_pre; plasticity_bounds=bounds)
    elseif rule == 'A'
        # anti-Hebbian: potentiation and depression (amplitudes and time constants) are swapped
        return H.PairSTDP(τminus, τplus, Aminus, Aplus, n_post, n_pre; plasticity_bounds=bounds)
    else # rule == 'S'
        return H.SymmetricSTDP(τplus, τminus, Aplus, Aminus, n_post, n_pre; plasticity_bounds=bounds)
    end
end

"""
    get_spike_window(trains, t_start, t_end)

For each neuron's spike train in `trains`, return only the spike times
falling within the half-open interval [t_start, t_end).
"""
function get_spike_window(trains, t_start, t_end)
    return [filter(t -> t_start <= t < t_end, neuron_train) for neuron_train in trains]
end

"""
    mysim(cnt, total_spikes, Δt_rates)
Run a single simulation of the recurrent network (3 excitatory subpopulations + 1 inhibitory
population) with the plasticity rules given by the global `RULES`, and return two dictionaries:

- `dict_tmp`   : full results (weights over time, spike snapshots, rates, etc.)
- `only_params`: lightweight dictionary with just the simulation metadata/parameters

Arguments:
- `cnt`          : integer used both as the RNG seed and as a simulation identifier
- `total_spikes` : total number of spikes to simulate (defines simulation length)
- `Δt_rates`     : time bin (s) used to compute instantaneous firing rates

The STDP parameters (θ, γ) of each excitatory subpopulation are drawn at random
(uniformly in [0.25, 3.0]) from the RNG seeded with `cnt`.
"""
function mysim(cnt::Int64, total_spikes::Int64, Δt_rates::Float64)
    Random.seed!(cnt)

    # --------------------------------------------------------------------
    # STDP parameters of the three excitatory subpopulations.
    # The draw order (θ1,θ2,θ3,γ1,γ2,γ3) is kept fixed for reproducibility.
    # --------------------------------------------------------------------
    θ1 = 0.25 + 2.75 * rand(Float64)
    θ2 = 0.25 + 2.75 * rand(Float64)
    θ3 = 0.25 + 2.75 * rand(Float64)
    γ1 = 0.25 + 2.75 * rand(Float64)
    γ2 = 0.25 + 2.75 * rand(Float64)
    γ3 = 0.25 + 2.75 * rand(Float64)
    A1 = 1E-5              # STDP learning rate scale (subpopulation 1)
    A2 = 1E-5              # (subpopulation 2)
    A3 = 1E-5              # (subpopulation 3)

    # Plasticity rule of each subpopulation, read from the global `RULES`
    rule1, rule2, rule3 = RULES[1], RULES[2], RULES[3]

    # --------------------------------------------------------------------
    # Network size and structure
    # --------------------------------------------------------------------
    ne = 75                # number of excitatory neurons
    ni = 25                # number of inhibitory neurons
    n = ne + ni
    ne1 = Int(ne / 3)      # size of each excitatory subpopulation.
    ne2 = Int(ne / 3)      # If the number of subpopulations is changed, a new plasticity rule,
    ne3 = Int(ne / 3)      # new connections and new recorders must be added below as well.
    # Index ranges of each population within the full weight matrix
    idxe1 = 1:ne1
    idxe2 = ne1 .+ (1:ne2)
    idxe3 = ne1 + ne2 .+ (1:ne3)
    idxe = 1:ne
    idxi = ne .+ (1:ni)

    # Membrane/synaptic time constants and baseline external inputs [seconds, Hertz]
    τe = 10E-3
    τi = 10E-3
    he = 10.0  # baseline input of excitatory neurons (10.0 -> below target rate, 80 -> above target rate)
    hi = 10.0  # baseline input of inhibitory neurons

    # Weight bounds for each connection type
    w_min = 1E-5
    w_max_ee = 1.0  
    w_max_ii = 1.0  
    w_max_ie = 2.0  
    w_max_ei = 5.0  

    tauplus = 20E-3
    tauminus = 20E-3
    τvogels = 40E-3
    target_post = 5.0

    # --------------------------------------------------------------------
    # Build the initial weight matrix w_mat (n x n), block by block.
    # E->E and I->E(weights onto E, stored as negative) are random,
    # E->I and I->I are initialized at their maximum.
    # Rows = postsynaptic neurons, columns = presynaptic neurons.
    # --------------------------------------------------------------------
    w_mat_ee = w_min .+ w_max_ee .* rand(Float64, (ne, ne))
    w_mat_ei = w_min .+ w_max_ei .* rand(Float64, (ne, ni))
    w_mat_ii = fill(w_max_ii, ni, ni)
    w_mat_ie = fill(w_max_ie, ni, ne)
    w_mat = [w_mat_ee -w_mat_ei
             w_mat_ie -w_mat_ii]
    w_mat[diagind(w_mat)] .= 0.0   # no self-connections
    w_0 = copy(w_mat)

    # --------------------------------------------------------------------
    # Vector of external input rates `h_vec`.
    # All excitatory neurons share `he`, all inhibitory neurons share `hi`.
    # --------------------------------------------------------------------
    h_vec = vcat(fill(he, ne1), fill(he, ne2), fill(he, ne3), fill(hi, ni))

    # --------------------------------------------------------------------
    # Population states and synaptic traces.
    # A "trace" is required alongside each population state to support the
    # exponential-kernel connections used below.
    # --------------------------------------------------------------------
    pse1, trae1 = H.population_state_exp_and_trace(ne1, τe; label="population_e1")
    pse2, trae2 = H.population_state_exp_and_trace(ne2, τe; label="population_e2")
    pse3, trae3 = H.population_state_exp_and_trace(ne3, τe; label="population_e3")
    psi, trai = H.population_state_exp_and_trace_inhibitory(ni, τi; label="population_i")

    # --------------------------------------------------------------------
    # E->E plasticity rules.
    # `plasticityXY` is the rule acting on the synapses FROM subpopulation Y
    # ONTO subpopulation X (X = postsynaptic). The rule and parameters are those of
    # the POSTSYNAPTIC subpopulation X: rule1/θ1/γ1/A1 for X=1, etc.
    # The rule type (H/A/S) is selected by `RULES` through `make_ee_plasticity`.
    # --------------------------------------------------------------------
    # Incoming synapses onto E1
    plasticity11 = make_ee_plasticity(rule1, A1, tauplus, θ1, γ1, w_min, w_max_ee, ne1, ne1)
    plasticity12 = make_ee_plasticity(rule1, A1, tauplus, θ1, γ1, w_min, w_max_ee, ne1, ne2)
    plasticity13 = make_ee_plasticity(rule1, A1, tauplus, θ1, γ1, w_min, w_max_ee, ne1, ne3)
    # Incoming synapses onto E2
    plasticity21 = make_ee_plasticity(rule2, A2, tauplus, θ2, γ2, w_min, w_max_ee, ne2, ne1)
    plasticity22 = make_ee_plasticity(rule2, A2, tauplus, θ2, γ2, w_min, w_max_ee, ne2, ne2)
    plasticity23 = make_ee_plasticity(rule2, A2, tauplus, θ2, γ2, w_min, w_max_ee, ne2, ne3)
    # Incoming synapses onto E3
    plasticity31 = make_ee_plasticity(rule3, A3, tauplus, θ3, γ3, w_min, w_max_ee, ne3, ne1)
    plasticity32 = make_ee_plasticity(rule3, A3, tauplus, θ3, γ3, w_min, w_max_ee, ne3, ne2)
    plasticity33 = make_ee_plasticity(rule3, A3, tauplus, θ3, γ3, w_min, w_max_ee, ne3, ne3)

    # --------------------------------------------------------------------
    # I->E plasticity: homeostatic inhibitory plasticity rule based on Vogels et al. (2011),
    # identical for the three excitatory subpopulations.
    # --------------------------------------------------------------------
    plasticity_ei1 = let A = 5E-5, 
        tau = τvogels,
        target_rate = target_post,
        bounds = H.PlasticityBoundsLowHigh(w_min, w_max_ei)
        H.PlasticityInhibitory(tau, A, ne1, ni; r_target=target_rate, plasticity_bounds=bounds)
    end
    plasticity_ei2 = let A = 5E-5,
        tau = τvogels,
        target_rate = target_post,
        bounds = H.PlasticityBoundsLowHigh(w_min, w_max_ei)
        H.PlasticityInhibitory(tau, A, ne2, ni; r_target=target_rate, plasticity_bounds=bounds)
    end
    plasticity_ei3 = let A = 5E-5,
        tau = τvogels,
        target_rate = target_post,
        bounds = H.PlasticityBoundsLowHigh(w_min, w_max_ei)
        H.PlasticityInhibitory(tau, A, ne3, ni; r_target=target_rate, plasticity_bounds=bounds)
    end

    # --------------------------------------------------------------------
    # Build the synaptic connections (with exponential kernels).
    # `connection_XY`: from population Y onto population X; the trace is the one of the
    # presynaptic population Y.
    # E->E (all 9 blocks), and I->E (`connection_ei*`) undergo a plasticity rule;
    # E->I (`connection_ie*`) and I->I are static.
    # --------------------------------------------------------------------
    connection_11 = H.ConnectionExpKernel(w_mat[idxe1, idxe1], trae1, plasticity11)
    connection_22 = H.ConnectionExpKernel(w_mat[idxe2, idxe2], trae2, plasticity22)
    connection_33 = H.ConnectionExpKernel(w_mat[idxe3, idxe3], trae3, plasticity33)
    connection_12 = H.ConnectionExpKernel(w_mat[idxe1, idxe2], trae2, plasticity12)
    connection_23 = H.ConnectionExpKernel(w_mat[idxe2, idxe3], trae3, plasticity23)
    connection_31 = H.ConnectionExpKernel(w_mat[idxe3, idxe1], trae1, plasticity31)
    connection_13 = H.ConnectionExpKernel(w_mat[idxe1, idxe3], trae3, plasticity13)
    connection_21 = H.ConnectionExpKernel(w_mat[idxe2, idxe1], trae1, plasticity21)
    connection_32 = H.ConnectionExpKernel(w_mat[idxe3, idxe2], trae2, plasticity32)
    connection_ie1 = H.ConnectionExpKernel(w_mat[idxi, idxe1], trae1)
    connection_ie2 = H.ConnectionExpKernel(w_mat[idxi, idxe2], trae2)
    connection_ie3 = H.ConnectionExpKernel(w_mat[idxi, idxe3], trae3)
    # inhibitory weights are stored as positive magnitudes (sign is handled by the inhibitory trace)
    connection_ei1 = H.ConnectionExpKernel(abs.(w_mat[idxe1, idxi]), trai, plasticity_ei1)
    connection_ei2 = H.ConnectionExpKernel(abs.(w_mat[idxe2, idxi]), trai, plasticity_ei2)
    connection_ei3 = H.ConnectionExpKernel(abs.(w_mat[idxe3, idxi]), trai, plasticity_ei3)
    connection_ii = H.ConnectionExpKernel(abs.(w_mat[idxi, idxi]), trai)

    # Assemble the four populations, each receiving recurrent input from all populations
    # (including itself), beyond the baseline external input `h_vec`.
    pop_e1 = H.PopulationExpKernel(pse1, h_vec[idxe1], (connection_11, pse1), (connection_12, pse2), (connection_13, pse3), (connection_ei1, psi))
    pop_e2 = H.PopulationExpKernel(pse2, h_vec[idxe2], (connection_22, pse2), (connection_21, pse1), (connection_23, pse3), (connection_ei2, psi))
    pop_e3 = H.PopulationExpKernel(pse3, h_vec[idxe3], (connection_33, pse3), (connection_31, pse1), (connection_32, pse2), (connection_ei3, psi))
    pop_i = H.PopulationExpKernel(psi, h_vec[idxi], (connection_ie1, pse1), (connection_ie2, pse2), (connection_ie3, pse3), (connection_ii, psi))

    # ======================================================================
    # RECORDERS
    # ======================================================================
    # We record: (1) full spike trains for all populations, and
    # (2) every weight block, sampled every Δt_wrec seconds up to Tend_wrec.
    n_spikes = total_spikes
    rec_spikes_ei = H.RecFullTrain(n_spikes + 10, 4)   # "4" = number of populations (E1, E2, E3 and I)

    Δt_wrec = 250.0         # weight-recording interval (s)
    Tend_wrec = 750_000.0   # expected simulation duration (s) used to size the weight recorder
    # (this is just a guess for pre-allocation purposes; actual runtime is determined by n_spikes.
    #  If a simulation is much longer than this, increase Tend_wrec)

    # The weight recorders take the pointer to the matrix to record, and time parameters
    rec_w11 = H.RecTheseWeights(connection_11.weights, Δt_wrec, Tend_wrec)
    rec_w12 = H.RecTheseWeights(connection_12.weights, Δt_wrec, Tend_wrec)
    rec_w13 = H.RecTheseWeights(connection_13.weights, Δt_wrec, Tend_wrec)
    rec_w21 = H.RecTheseWeights(connection_21.weights, Δt_wrec, Tend_wrec)
    rec_w22 = H.RecTheseWeights(connection_22.weights, Δt_wrec, Tend_wrec)
    rec_w23 = H.RecTheseWeights(connection_23.weights, Δt_wrec, Tend_wrec)
    rec_w31 = H.RecTheseWeights(connection_31.weights, Δt_wrec, Tend_wrec)
    rec_w32 = H.RecTheseWeights(connection_32.weights, Δt_wrec, Tend_wrec)
    rec_w33 = H.RecTheseWeights(connection_33.weights, Δt_wrec, Tend_wrec)
    rec_wie1 = H.RecTheseWeights(connection_ie1.weights, Δt_wrec, Tend_wrec)
    rec_wie2 = H.RecTheseWeights(connection_ie2.weights, Δt_wrec, Tend_wrec)
    rec_wie3 = H.RecTheseWeights(connection_ie3.weights, Δt_wrec, Tend_wrec)
    rec_wei1 = H.RecTheseWeights(connection_ei1.weights, Δt_wrec, Tend_wrec)
    rec_wei2 = H.RecTheseWeights(connection_ei2.weights, Δt_wrec, Tend_wrec)
    rec_wei3 = H.RecTheseWeights(connection_ei3.weights, Δt_wrec, Tend_wrec)
    rec_wii = H.RecTheseWeights(connection_ii.weights, Δt_wrec, Tend_wrec)

    # Build the full network object: populations + all recorders together.
    the_network = H.RecurrentNetworkExpKernel((pop_e1, pop_e2, pop_e3, pop_i), (rec_spikes_ei,
        rec_w11, rec_w12, rec_w13,
        rec_w21, rec_w22, rec_w23,
        rec_w31, rec_w32, rec_w33,
        rec_wie1, rec_wie2, rec_wie3,
        rec_wei1, rec_wei2, rec_wei3,
        rec_wii))

    """
        run_simulation!(network, num_spikes; show_progress=true, t_start=0.0)

    Advance the network dynamics event-by-event (one spike per iteration) for
    `num_spikes` steps, starting from time `t_start`. Returns the final time.
    """
    function run_simulation!(network, num_spikes; show_progress=true, t_start::Float64=0.0)
        t_now = t_start
        # H.reset!(network) # would clear spike trains etc. if a fresh restart were needed
        pr = Progress(num_spikes; enabled=show_progress)
        for _ in 1:num_spikes
            t_now = H.dynamics_step!(t_now, network)
            ProgressMeter.next!(pr)
        end
        ProgressMeter.finish!(pr)
        return t_now
    end

    # --------------------------------------------------------------------
    # Run the simulation
    # --------------------------------------------------------------------
    t_end = run_simulation!(the_network, n_spikes; show_progress=true)
    println("Simulation completed at time $(round(t_end/60.;digits=1)) min or $(round(t_end/3600.;digits=1)) hours")

    # ======================================================================
    # POST-PROCESSING: extract data from the recorders
    # ======================================================================
    weights_content11 = H.get_content(rec_w11)
    weights_content12 = H.get_content(rec_w12)
    weights_content13 = H.get_content(rec_w13)
    weights_content21 = H.get_content(rec_w21)
    weights_content22 = H.get_content(rec_w22)
    weights_content23 = H.get_content(rec_w23)
    weights_content31 = H.get_content(rec_w31)
    weights_content32 = H.get_content(rec_w32)
    weights_content33 = H.get_content(rec_w33)
    weights_content_ie1 = H.get_content(rec_wie1)
    weights_content_ie2 = H.get_content(rec_wie2)
    weights_content_ie3 = H.get_content(rec_wie3)
    weights_content_ei1 = H.get_content(rec_wei1)
    weights_content_ei2 = H.get_content(rec_wei2)
    weights_content_ei3 = H.get_content(rec_wei3)
    weights_content_ii = H.get_content(rec_wii)
    spikes_content = H.get_content(rec_spikes_ei)

    """
        assemble_weight(w11, ..., wii)

    Reassemble the recorded weight sub-matrices into a single full n x n weight
    matrix, restoring the correct sign convention for the inhibitory blocks
    (I->E and I->I are stored as positive magnitudes and must be negated here).
    """
    function assemble_weight(w11::M, w12::M, w13::M,
                             w21::M, w22::M, w23::M,
                             w31::M, w32::M, w33::M,
                             wie1::M, wie2::M, wie3::M,
                             wei1::M, wei2::M, wei3::M, wii::M) where M<:AbstractMatrix
        w_mat = zeros(Float64, n, n)
        w_mat[idxe1, idxe1] = w11
        w_mat[idxe1, idxe2] = w12
        w_mat[idxe1, idxe3] = w13
        w_mat[idxe2, idxe1] = w21
        w_mat[idxe2, idxe2] = w22
        w_mat[idxe2, idxe3] = w23
        w_mat[idxe3, idxe1] = w31
        w_mat[idxe3, idxe2] = w32
        w_mat[idxe3, idxe3] = w33
        w_mat[idxi, idxe1] = wie1
        w_mat[idxi, idxe2] = wie2
        w_mat[idxi, idxe3] = wie3
        w_mat[idxe1, idxi] = -wei1
        w_mat[idxe2, idxi] = -wei2
        w_mat[idxe3, idxi] = -wei3
        w_mat[idxi, idxi] = -wii
        return w_mat
    end

    times_w = weights_content11.times
    # Reconstruct the full weight matrix at every recorded time point
    weights = let k = length(weights_content11.weights)
        map(i -> assemble_weight(weights_content11.weights[i],
                                  weights_content12.weights[i],
                                  weights_content13.weights[i],
                                  weights_content21.weights[i],
                                  weights_content22.weights[i],
                                  weights_content23.weights[i],
                                  weights_content31.weights[i],
                                  weights_content32.weights[i],
                                  weights_content33.weights[i],
                                  weights_content_ie1.weights[i],
                                  weights_content_ie2.weights[i],
                                  weights_content_ie3.weights[i],
                                  weights_content_ei1.weights[i],
                                  weights_content_ei2.weights[i],
                                  weights_content_ei3.weights[i],
                                  weights_content_ii.weights[i]), 1:k)
    end

    # Spike trains of each population (the population index follows the order of the populations
    # in the network: E1, E2, E3, I). The excitatory trains are concatenated so that
    # neuron indices match the rows/columns of the full weight matrix.
    trains_e1 = H.get_trains(spikes_content; Nneus=ne1, pop_idx=1)
    trains_e2 = H.get_trains(spikes_content; Nneus=ne2, pop_idx=2)
    trains_e3 = H.get_trains(spikes_content; Nneus=ne3, pop_idx=3)
    trains_i = H.get_trains(spikes_content; Nneus=ni, pop_idx=4)
    trains_e = vcat(trains_e1, trains_e2, trains_e3)

    t_mid = t_end / 2

    # Save short (600 s / 600 s around midpoint) snapshots of spiking activity
    # at the beginning, middle, and end of the simulation, for later inspection.
    spikes_initial = Dict(
        "e" => get_spike_window(trains_e, 0.0, 600.0),
        "i" => get_spike_window(trains_i, 0.0, 600.0)
    )
    spikes_mid = Dict(
        "e" => get_spike_window(trains_e, t_mid - 300.0, t_mid + 300.0),
        "i" => get_spike_window(trains_i, t_mid - 300.0, t_mid + 300.0)
    )
    spikes_final = Dict(
        "e" => get_spike_window(trains_e, t_end - 600.0, t_end),
        "i" => get_spike_window(trains_i, t_end - 600.0, t_end)
    )
    sim_spikes = Dict("initial" => spikes_initial, "mid" => spikes_mid, "final" => spikes_final)

    # Instantaneous population firing rates, binned every Δt_rates seconds
    times_r, rates_insta_i = H.instantaneous_rates(trains_i, Δt_rates, t_end)
    times_r1, rates_insta_e1 = H.instantaneous_rates(trains_e1, Δt_rates, t_end)
    times_r2, rates_insta_e2 = H.instantaneous_rates(trains_e2, Δt_rates, t_end)
    times_r3, rates_insta_e3 = H.instantaneous_rates(trains_e3, Δt_rates, t_end)
    rates_insta_e = vcat(rates_insta_e1, rates_insta_e2, rates_insta_e3)
    sim_rates = Dict("sim_rates_e" => rates_insta_e, "sim_rates_i" => rates_insta_i)

    sim_wfin = copy(weights[end])   # final weight matrix
    taus = Dict("tauplus" => tauplus, "tauminus" => tauminus, "taue" => τe, "taui" => τi, "tauvogels" => τvogels)

    # Mean off-diagonal weight, over the whole network and restricted to E->E only,
    # tracked across all recorded time points (useful to check convergence/stability)
    mean_w_notdiag = [mean(W[Not(diagind(W))]) for W in weights]
    mean_w_ee_notdiag = [mean(W[idxe, idxe][Not(diagind(W[idxe, idxe]))]) for W in weights]

    # Full results dictionary (everything needed for later analysis/plotting)
    dict_tmp = Dict(
        "myseed" => cnt, "rules" => RULES, "h_vec" => h_vec,
        "A1" => A1, "A2" => A2, "A3" => A3,
        "theta1" => θ1, "theta2" => θ2, "theta3" => θ3,
        "gamma1" => γ1, "gamma2" => γ2, "gamma3" => γ3,
        "t_end" => t_end, "sim_w0" => w_0, "sim_wfin" => sim_wfin, "sim_rates" => sim_rates,
        "sim_spikes" => sim_spikes, "mean_w" => mean_w_notdiag, "mean_w_ee" => mean_w_ee_notdiag,
        "taus" => taus, "targetrate" => target_post, "he" => he, "sim_tend" => t_end,
        "weights" => weights, "weights_times" => times_w
    )

    # Lightweight dictionary with only the simulation parameters
    only_params = Dict(
        "myseed" => cnt, "rules" => RULES,
        "A1" => A1, "A2" => A2, "A3" => A3,
        "theta1" => θ1, "theta2" => θ2, "theta3" => θ3,
        "gamma1" => γ1, "gamma2" => γ2, "gamma3" => γ3,
        "t_end" => t_end, "taus" => taus, "targetrate" => target_post, "he" => he, "hi" => hi
    )

    return dict_tmp, only_params
end

# ==============================================================================
# PARALLEL EXECUTION OVER TRIALS
# ==============================================================================

const nthreads = Threads.nthreads()
@info "Using $nthreads threads"

# Thread-safe counter (atomic) used to track how many simulations remain
mutable struct Atomic{T}; @atomic x::T; end

const seeds = collect(1234 .+ (1:n_trials))

"""
    time_me_please()
Run all `n_trials` simulations in parallel across available threads.
Results are saved under `datadir("sims_networks", "rules_\$RULES")`, one .jld2 file per
trial. For each trial:
  - build the expected output filename
  - skip the simulation if that file already exists (allows resuming an interrupted sweep)
  - otherwise run `mysim` and save the results
"""
function time_me_please()
    # All files for this combination of rules go into their own subfolder, e.g. data/sims_networks/rules_HAS/
    sims_dir = datadir("sims_networks", "rules_$RULES")
    mkpath(sims_dir)
    sim_counter = Atomic(n_trials)
    Threads.@threads for k in 1:n_trials
        file_name = joinpath(sims_dir, @sprintf("%snet_tr%d.jld2", RULES, k))
        # Skip already-completed simulations (enables resuming an interrupted sweep)
        if isfile(file_name)
            @atomic sim_counter.x -= 1
            continue
        end
        this_seed = seeds[k]
        result, mypars = mysim(this_seed, nspikes, delta_t_rates)
        @atomic sim_counter.x -= 1
        @info "Completed: rules=$RULES, Trial=$k. Remaining: $(sim_counter.x)"
        output = Dict("result" => result, "mypars" => mypars, "total_spikes" => nspikes,
                      "rule" => RULES, "trial" => k)
        save(file_name, output)
    end
    return nothing
end

# dry run (short simulation, just to trigger compilation before the real runs)
mysim(1, 1000, 1.0)
@time time_me_please()
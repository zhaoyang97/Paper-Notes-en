---
title: >-
  ICLR2027 Reinforcement Learning Papers · 47 Notes
description: >-
  47 ICLR2027 papers in the Reinforcement Learning area, covering Reinforcement Learning, Adversarial Robustness, LLM and more. Each note has TL;DR, motivation, method, experiments, highlights, and limitations — 5-minute reads of core ideas.
tags:
  - "ICLR2027"
  - "Reinforcement Learning"
  - "AI paper notes"
  - "paper summaries"
  - "Adversarial Robustness"
  - "LLM"
item_list:
  - u: "a_finite-sample_analysis_of_quantile_temporal-difference_learning/"
    t: "A Finite-Sample Analysis of Quantile Temporal-Difference Learning"
  - u: "an_analysis_of_mirror-descent_soft_actor-critic/"
    t: "An analysis of Mirror-Descent Soft Actor-Critic"
  - u: "beyond_scripted_search_sample-efficient_reward_discovery_via_agentic_black-box_o/"
    t: "Beyond Scripted Search: Sample-Efficient Reward Discovery via Agentic Black-box Optimization"
  - u: "beyond_uniform_token-level_trust_region_in_llm_reinforcement_learning/"
    t: "Beyond Uniform Token-Level Trust Region in LLM Reinforcement Learning"
  - u: "bilinear_world_models_learning_representations_with_structured_dynamics_for_effi/"
    t: "Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control"
  - u: "defeating_the_training-inference_mismatch_via_fp16/"
    t: "Defeating the Training-Inference Mismatch via FP16"
  - u: "directional-clamp_ppo/"
    t: "Directional-Clamp PPO"
  - u: "factorization_regret_mediates_compositional_generalization_in_latent_space/"
    t: "Factorization Regret mediates compositional generalization in latent space"
  - u: "fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg/"
    t: "Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness"
  - u: "foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol/"
    t: "FoSeRL: Formal Sequential Robustness Certification for Reinforcement Learning Policies"
  - u: "from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb/"
    t: "From Dueling Bandits to Episodic MDPs: Learning with Adversarial Preference Feedback"
  - u: "grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents/"
    t: "GROW: Aligning GRPO with State-Action Modeling for Open-World VLM Agents"
  - u: "hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies/"
    t: "Hidden States as Value Gradients: The Pontryagin Structure of Recurrent Policies"
  - u: "hierarchical_cooperative_gflownets/"
    t: "Hierarchical Cooperative GFlowNets"
  - u: "hyperbolic_inverse_reinforcement_learning/"
    t: "Hyperbolic Inverse Reinforcement Learning"
  - u: "idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models/"
    t: "IDRF: Inverse-Distilled Reward Fine-Tuning of Masked Discrete Diffusion Models"
  - u: "independent_reinforcement_learning_in_discounted_markov_games/"
    t: "Independent Reinforcement Learning in Discounted Markov Games"
  - u: "iso_an_rlvr-native_optimization_stack/"
    t: "ISO: An RLVR-Native Optimization Stack"
  - u: "latent_world_models_should_plan_with_distances_along_the_latent_manifold/"
    t: "Latent World Models Should Plan with Distances Along the Latent Manifold"
  - u: "learning_commute-time-preserving_world_models_for_planning/"
    t: "Learning Commute-Time-Preserving World Models for Planning"
  - u: "learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_/"
    t: "Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm"
  - u: "mastering_atari_2600_games_with_discovered_options/"
    t: "Mastering Atari 2600 Games With Discovered Options"
  - u: "measuring_empowerment_from_offline_data_for_intrinsically_motivated_exploration/"
    t: "Measuring Empowerment from Offline Data for Intrinsically Motivated Exploration"
  - u: "near-optimal_reinforcement_learning_with_multi-step_transition_lookahead/"
    t: "Near-Optimal Reinforcement Learning with Multi-Step Transition Lookahead"
  - u: "nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent/"
    t: "Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent"
  - u: "normal-form_correlation_in_markov_games/"
    t: "Normal-Form Correlation in Markov Games"
  - u: "on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity/"
    t: "On-Policy Self-Distillation with Sampled Demonstrations Reduces Output Diversity"
  - u: "outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl/"
    t: "Outperforming 1000 Euclidean Layers With Hyperbolic Contrastive RL"
  - u: "platoltl_scaling_ltl-guided_multi-task_rl/"
    t: "PlatoLTL: Scaling LTL-Guided Multi-Task RL"
  - u: "prior-data_fitted_networks_for_in-context_off-policy_evaluation/"
    t: "Prior-Data Fitted Networks for In-Context Off-Policy Evaluation"
item_total: 47
---

<!-- Auto-generated by src/gen_blog_index.py --lang en -->
# 🎮 Reinforcement Learning

**🔬 ICLR2027** · **47** paper notes

📌 **Same area in other venues:** [🤖 AAAI2027 (10)](../../AAAI2027/reinforcement_learning/index.md) · [🧠 NeurIPS2026 (265)](../../NeurIPS2026/reinforcement_learning/index.md) · [💬 EMNLP2026 (16)](../../EMNLP2026/reinforcement_learning/index.md) · [🎞️ ECCV2026 (12)](../../ECCV2026/reinforcement_learning/index.md) · [📷 CVPR2026 (25)](../../CVPR2026/reinforcement_learning/index.md) · [🔬 ICLR2026 (401)](../../ICLR2026/reinforcement_learning/index.md)

🔥 **Top topics:** Reinforcement Learning ×9 · Adversarial Robustness ×4 · LLM ×2

**[A Finite-Sample Analysis of Quantile Temporal-Difference Learning](a_finite-sample_analysis_of_quantile_temporal-difference_learning.md)**

:   This paper establishes global high-probability last-iterate finite-sample convergence bounds for synchronous tabular quantile temporal-difference learning (QTD) under a generative model, showing an $\tilde{O}(T^{-a/2})$ rate for polynomial step sizes $t^{-a}$ and an $\tilde{O}(\sqrt{m/T})$ $W_\infty$ rate for a tuned harmonic schedule that matches the model-based estimator in leading polynomial dependence on quantile resolution $m$ and sample size $T$.

**[An analysis of Mirror-Descent Soft Actor-Critic](an_analysis_of_mirror-descent_soft_actor-critic.md)**

:   This paper establishes the first finite-time convergence guarantee for a population-level formalization of Soft Actor-Critic (SAC) with squashed Gaussian policies and single-step projected gradient actor updates, proving an $\mathcal{O}(N^{-1/5})$ best-iterate rate under a policy mirror descent target and a Legendre-operator critic curvature condition while showing that the mirror-descent step size $\lambda$ eliminates the non-vanishing tracking floor suffered by the classical Gibbs target.

**[Beyond Scripted Search: Sample-Efficient Reward Discovery via Agentic Black-box Optimization](beyond_scripted_search_sample-efficient_reward_discovery_via_agentic_black-box_o.md)**

:   This paper introduces ARBO (Agentic Reward Black-box Optimization), which replaces scripted LLM reward-search heuristics with a tool-using LLM agent that inspects the complete evaluation history at run time to iteratively propose reward code, improving mean Bi-DexHands manipulation success rate by 29.9% and power-grid operation score by 192.8% over baseline means under a shared evaluation budget.

**[Beyond Uniform Token-Level Trust Region in LLM Reinforcement Learning](beyond_uniform_token-level_trust_region_in_llm_reinforcement_learning.md)**

:   This paper introduces Cumulative Prefix-divergence Policy Optimization (CPPO), a drop-in token-level trust-region mask combining linearly decreasing position weights with a cumulative prefix divergence budget, outperforming PPO/GRPO/DPPO/TRM baselines across four Qwen3 scales and gaining +5.56 points over DPPO on Qwen3-30B-A3B-Base with 16k rollouts.

**[Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control](bilinear_world_models_learning_representations_with_structured_dynamics_for_effi.md)**

:   Bilinear World Models restrict JEPA latent dynamics to a Cholesky-QR normalized bilinear parameterization that enforces action recoverability by construction, enabling a reduced-subspace Gauss–Newton planner that matches or exceeds SOTA control success while cutting planning time by nearly three orders of magnitude and unlocking long-horizon and 20 Hz real-time control.

**[Defeating the Training-Inference Mismatch via FP16](defeating_the_training-inference_mismatch_via_fp16.md)**

:   This paper traces the instability of LLM reinforcement learning fine-tuning to the low mantissa precision of BF16, showing that simply switching both training and inference back to FP16 virtually eliminates the training-inference mismatch, closes the deployment gap, and boosts stability and accuracy across diverse RL algorithms, frameworks, and model scales.

**[Directional-Clamp PPO](directional-clamp_ppo.md)**

:   This paper identifies that a large fraction of importance sampling ratios drift in the "wrong" direction during PPO optimization and introduces Directional-Clamp PPO (DClamp-PPO), a zero-overhead surrogate modification that enforces a steeper linear penalty in strict wrong-direction regions, cutting harmful updates by roughly one-third and improving MuJoCo returns by up to 38.3%.

**[Factorization Regret mediates compositional generalization in latent space](factorization_regret_mediates_compositional_generalization_in_latent_space.md)**

:   This paper introduces the Cognitive Gridworld—a stationary POMDP with parametric latent interactions—and an information-theoretic metric called Factorization Regret (FR) to explain why Echo State Networks plateau at Naive Bayes and hallucinate, then proposes Representation Classification Chains (RCC) to learn compositional embeddings from sparse binary rewards and achieve 99.3% of optimal reward in zero-shot control via imagined experience.

**[Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness](fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg.md)**

:   This paper develops a unified convergence theory for RE($S$), a generalized REINFORCE algorithm that refreshes its rollout policy once every $S \ge 1$ gradient steps, proving global convergence with a tight $\Theta(1/T)$ asymptotic rate for any fixed $S$ in softmax multi-armed bandits and showing that suitable off-policyness accelerates convergence under weak initialization from $\Omega(x^{-(K-1)})$ to $O(x^{-1}\log(1/x))$ steps.

**[FoSeRL: Formal Sequential Robustness Certification for Reinforcement Learning Policies](foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol.md)**

:   FoSeRL is a post-hoc formal robustness certification framework for unchanged deployed RL policies against temporally sparse action attacks, combining synchronously coupled augmented dynamics, time-dependent neural barrier certificates, and finite-sample episode-level conformal verification to certify substantially larger budgets than policy smoothing across six continuous-control benchmarks.

**[From Dueling Bandits to Episodic MDPs: Learning with Adversarial Preference Feedback](from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb.md)**

:   This paper introduces state-wise preference-based episodic MDPs with adversarial pairwise feedback under Borda-score losses, providing a minimax-optimal occupancy-measure algorithm, a closed-form policy optimization algorithm, and a matching lower bound showing that pair-dependent transitions enlarge the $T^{2/3}$ regret by an exact $H^{1/3}$ factor.

**[GROW: Aligning GRPO with State-Action Modeling for Open-World VLM Agents](grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents.md)**

:   GROW adapts Group Relative Policy Optimization (GRPO) to open-world vision-language model (VLM) agents by decomposing multi-turn rollout trajectories into discounted state-action samples and normalizing advantages within each rollout group, achieving SOTA success rates and step efficiency across over 800 Minecraft tasks and simulated Language Table manipulation.

**[Hidden States as Value Gradients: The Pontryagin Structure of Recurrent Policies](hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies.md)**

:   This paper interprets the hidden state of a recurrent policy as the co-state (optimal value function gradient) in Pontryagin's minimum principle, formalizes a class of co-state policies that encompasses modern state space models and linear RNNs, and introduces an actor-critic co-state supervision loss that boosts both co-state decodability and return on nonlinear stabilization and humanoid locomotion tasks.

**[Hierarchical Cooperative GFlowNets](hierarchical_cooperative_gflownets.md)**

:   This paper introduces Hierarchical Cooperative GFlowNets (HCG), which coordinates multiple parallel GFlowNets through a priority hierarchy, a shared mass-weighted ownership classifier, and a repelling trajectory balance objective without hand-crafted space partitions or sequential training, substantially improving mode coverage and target approximation across multimodal sampling, combinatorial optimization, and antimicrobial peptide discovery.

**[Hyperbolic Inverse Reinforcement Learning](hyperbolic_inverse_reinforcement_learning.md)**

:   This paper introduces Hyperbolic IRL, which parameterizes the reward function in Maximum Entropy IRL as the negative squared geodesic distance on a Lorentzian hyperboloid between state features and a learned parameter vector, outperforming linear and neural IRL baselines in low-data and high-density environments with linear-level parameter counts while revealing non-separable conjunctive feature coupling aligned with real human museum navigation.

**[IDRF: Inverse-Distilled Reward Fine-Tuning of Masked Discrete Diffusion Models](idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models.md)**

:   To overcome intractable sequence likelihoods and reward hacking when fine-tuning masked discrete diffusion models (MDMs) in the few-step regime, IDRF replaces the sequence-level KL penalty with inverse-distillation regularization and combines it with clipped policy gradients on the student's own trajectories, achieving high reward with up to $32\times$ fewer denoising steps across DNA, image, and text generation while preserving sample quality.

**[Independent Reinforcement Learning in Discounted Markov Games](independent_reinforcement_learning_in_discounted_markov_games.md)**

:   For radically uncoupled learning in discounted general-sum Markov games, this paper proves under ETH for PPAD that no polynomial-time algorithm can compute inverse-polynomially accurate sparse coarse correlated equilibria (CCE), and complements this lower bound with Layered Optimistic Online Mirror Descent (Layered OOMD), the first structure-free independent algorithm achieving quasi-polynomial time and sample complexity under both full and trajectory-level partial feedback.

**[ISO: An RLVR-Native Optimization Stack](iso_an_rlvr-native_optimization_stack.md)**

:   This paper functionally validates spectral inheritance in RLVR—showing that base weight singular spectra can be reused while new capabilities are acquired by adapting both singular frames—and operationalizes it as Isospectral Optimization (ISO), a unified stack comprising a data-free specialist merger (ISO-Merger) and an online fixed-spectrum optimizer (ISO-Optimizer) that improves math, coding, and merging benchmarks while reaching AdamW's 400-update accuracy on Qwen3-4B-Base in 1.5x fewer updates and 34% less wall-clock time.

**[Latent World Models Should Plan with Distances Along the Latent Manifold](latent_world_models_should_plan_with_distances_along_the_latent_manifold.md)**

:   To fix spurious low-cost basins created by ambient Euclidean terminal costs in latent world models, this paper introduces the training-free Neighborhood Graph Cost (NGC), which estimates geodesic distances along the latent manifold via shortest paths on a mutual-kNN graph and lifts LeWM's long-horizon success rates on TwoRoom and Reacher from 27.3%/80.6% to 94.6%/100.0%.

**[Learning Commute-Time-Preserving World Models for Planning](learning_commute-time-preserving_world_models_for_planning.md)**

:   This paper introduces CTWM, a reconstruction-free JEPA-style world model that pairs action-conditioned residual displacement prediction with log-determinant covariance regularization to provably recover the eigenvalue-scaled graph Laplacian representation, aligning latent Euclidean distances with environment commute times and matching or outperforming LeWM across six pixel-based continuous planning benchmarks using half the parameters (9M vs. 18M).

**[Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm](learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_.md)**

:   This paper introduces WISE, an anytime horizon-free algorithm for contextual queueing bandits that achieves rate-optimal $\widetilde{\mathcal{O}}(t^{-1/2})$ queue length regret under a weaker capacity slack condition and no feature covariance lower bound, while also proving sharpened minimax lower bounds including the first $\epsilon^{-2}$ capacity-slack lower bound.

**[Mastering Atari 2600 Games With Discovered Options](mastering_atari_2600_games_with_discovered_options.md)**

:   Wayfarer is a domain-agnostic, single-stream online deep RL agent that couples agent-centric Laplacian representation learning, parallel eigenoption discovery, and option-value control in one closed loop, setting a new single-stream model-free state of the art on the Atari 2600 challenging set with major gains on Montezuma's Revenge and Private Eye.

**[Measuring Empowerment from Offline Data for Intrinsically Motivated Exploration](measuring_empowerment_from_offline_data_for_intrinsically_motivated_exploration.md)**

:   This paper introduces the first method to estimate maximal (potential) empowerment in continuous control purely from unlabeled offline trajectories by jointly learning a skill-conditioned policy and its latent Gaussian discounted state occupancy measure via temporal differences, then using a trajectory-max empowerment bonus to guide online sparse-reward goal-conditioned RL.

**[Near-Optimal Reinforcement Learning with Multi-Step Transition Lookahead](near-optimal_reinforcement_learning_with_multi-step_transition_lookahead.md)**

:   This paper proves that exact planning with multi-step transition look-ahead ($\ell \ge 2$) remains NP-hard for every fixed rational discount factor, then introduces a two-phase randomized polynomial-time approximation scheme (RPTAS) based on a sampled transition-table dictionary and online backward induction, extending it to unknown dynamics (regret $\widetilde{O}_\ell(\sqrt{|\mathcal{S}||\mathcal{A}|T/(1-\gamma)} + |\mathcal{S}|^2|\mathcal{A}|/(1-\gamma)^2)$) and noisy forecasts while substantially outperforming BOLA and MPC on wind-farm storage control.

**[Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent](nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent.md)**

:   This paper proposes DOMD-GLB, a discounted online mirror descent algorithm for nonstationary generalized linear bandits (GLBs) that achieves $\mathcal{O}(d^3)$ computation and $\mathcal{O}(d^2)$ memory per round (independent of $t$) while proving dynamic regret bounds of $\widetilde{\mathcal{O}}(c_{\mu}^{-1/2}d^{3/4}P_T^{1/4}T^{3/4})$ in drifting environments and $\widetilde{\mathcal{O}}(c_{\mu}^{-1/3}d^{2/3}\Gamma_T^{1/3}T^{2/3})$ in piecewise-stationary environments.

**[Normal-Form Correlation in Markov Games](normal-form_correlation_in_markov_games.md)**

:   This paper gives the first fully polynomial-time approximation scheme (FPTAS) for computing an $\epsilon$-normal-form correlated equilibrium (NFCE) in finite-horizon Markov games with a fixed number of players $n$, running in time $S(AH/\epsilon)^{O(n)}\mathsf{poly}(L)$, and complements it with $\mathsf{PPAD}$-hardness results under state-independent recommendations for many-player games or exponentially small precision.

**[On-Policy Self-Distillation with Sampled Demonstrations Reduces Output Diversity](on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity.md)**

:   This paper proves theoretically and demonstrates empirically that on-policy self-distillation with sampled demonstrations (SDSD) achieves strong pass@1 accuracy at the cost of collapsing functional and semantic diversity, because its optimal policy tilts the base distribution by expected pointwise conditional mutual information (PCMI) rather than uniform task reward, flattening pass@k curves and failing on out-of-distribution tasks that require diverse strategies.

**[Outperforming 1000 Euclidean Layers With Hyperbolic Contrastive RL](outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl.md)**

:   Hyperbolic CRL replaces the Euclidean distance in contrastive reinforcement learning critics with geodesic distance on a Lorentz hyperboloid, allowing depth-64 agents to outperform 1024-layer Euclidean networks on hard humanoid mazes while training over 12x faster with roughly 13x fewer parameters.

**[PlatoLTL: Scaling LTL-Guided Multi-Task RL](platoltl_scaling_ltl-guided_multi-task_rl.md)**

:   PlatoLTL is a backbone-agnostic framework that equips LTL-guided multi-task RL methods with per-predicate parameter embeddings and unbiased, persistence-gated potential-based reward shaping (P2BRS), scaling zero-shot LTL policies to high-dimensional robotics tasks and raising Franka manipulation success rates from near zero to 75.7%–97.1%.

**[Prior-Data Fitted Networks for In-Context Off-Policy Evaluation](prior-data_fitted_networks_for_in-context_off-policy_evaluation.md)**

:   This paper introduces InCOPE, a prior-data fitted network for finite tabular MDPs that pretrains on synthetic off-policy evaluation tasks with exact dynamic programming labels so a frozen network can estimate target-policy returns in a single forward pass from limited behavior-policy logs, reducing MAE by 19.7%–67.1% over the strongest baseline across four domains.

**[Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation](privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i.md)**

:   This paper introduces a three-check diagnostic framework for on-policy self-distillation (OPSD) covering outcome alignment, cross-fitted self-dependence, and loss-to-gradient dynamics, demonstrating that privileged-likelihood scores do not automatically track token action values: on AIME 2025 the score separates correct from incorrect trajectories at chance level (AUC=0.505) and all five dense RL variants trail outcome-only GRPO by 30–40 pp (24.2%–33.9% vs 64.2%), whereas on SciKnowEval Biology strong trajectory separation (AUC=0.813–0.924) accompanies +26.8–28.0 pp SDPO gains.

**[Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs](rate-optimal_algorithm_for_learning_adversarial_linear_cmdps.md)**

:   This paper introduces a model-free, Slater-free primal-dual algorithm for episodic adversarial linear CMDPs with unknown transitions, achieving rate-optimal $\widetilde{\mathcal{O}}(\sqrt{K})$ regret, cumulative constraint violation, and hard constraint violation with $|\mathcal{S}|$-independent complexity by eliminating policy mixing through adaptive FTRL, adaptively regularized exponential Lyapunov dual updates, and polynomial dual clipping.

**[Regret Analysis of Retry-Based Bandits](regret_analysis_of_retry-based_bandits.md)**

:   This paper presents the first frequentist regret analysis of the retry-based bandit algorithm ReMax, characterizing its optimal sampling distribution via an expected-improvement balance condition, proving an $O(\sqrt{(M-1)KT\log T})$ finite-time regret bound for any fixed retry budget $M \ge 2$, and establishing an asymptotic logarithmic bound within a factor of $M-1$ of the Lai–Robbins lower bound (and exact asymptotic optimality at $M=2$) on Gaussian instances with pairwise-distinct arm means.

**[Rethinking GFlowNet Training: Negative Reinforce Dynamics](rethinking_gflownet_training_negative_reinforce_dynamics.md)**

:   This paper reveals that the score term in the full gradient of the expected Trajectory Balance loss drives anti-exploratory error avoidance, and by tying an adversarial GFlowNet-sampler game into a single policy, introduces Negative Reinforce Dynamics (NRD)—a sign-selective score correction on negative-residual (under-allocated) trajectories that substantially accelerates distribution matching and sparse-reward discovery with no auxiliary networks or extra hyperparameters.

**[Revealing After Overwriting: An Exponential POMDP OPE Lower Bound under History-Dependent Logging](revealing_after_overwriting_an_exponential_pomdp_ope_lower_bound_under_history-d.md)**

:   This paper resolves the open "history-dependent logging + multi-step revealing" cell of finite-horizon POMDP off-policy evaluation (OPE) in the negative via a four-action, at-most-four-state-per-layer two-model construction whose overlap, history-coverage, and observation-only revealing coefficients are all $O(1)$ yet every estimator requires $\Omega(4^{H-1})$ trajectories; it also establishes a finite-class polynomial upper bound via history-conditioned value representations and matching minimax rates for budgeted pre-overwrite readouts and post-reset sensor calibration.

**[Scaling Empowered Agents](scaling_empowered_agents.md)**

:   This paper introduces SEE (Skills Estimate Empowerment), a scalable online empowerment-maximization algorithm that turns mutual-information skill learning into a pointwise closed-loop empowerment lower-bound estimator, scaling to high-DoF continuous control and open-ended Craftax-Classic where agents emergently gather resources, build houses, craft tools, and survive without extrinsic rewards.

**[Score-Calibrated Flow for Sampling from Unnormalized Densities with Applications to Generative Online Reinforcement Learning](score-calibrated_flow_for_sampling_from_unnormalized_densities_with_applications.md)**

:   This paper introduces Score-Calibrated Flow (SCF), which trains a deterministic flow model to sample from unnormalized Boltzmann densities by enforcing a score-calibrated velocity fixed-point condition via stop-gradient regression on self-generated samples, matching or outperforming state-of-the-art generative online RL baselines while substantially cutting wall-clock training time.

**[Solving Robust POMDPs with Omega-regular Objectives via Partially Observable Stochastic Games](solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto.md)**

:   This paper proves for the first time a polynomial-time bidirectional semantic equivalence between $(s,a)$-rectangular polytopic Robust POMDPs (RPOMDPs) and Partially Observable Stochastic Games (POSGs) under general $\omega$-regular objectives, deriving a comprehensive computational complexity landscape for RMDPs, one-sided RPOMDPs, and two-sided RPOMDPs across four standard analysis problems.

**[Sparrow: Sparse Rollout for Stable and Efficient Long-context RL of Large Language Models](sparrow_sparse_rollout_for_stable_and_efficient_long-context_rl_of_large_languag.md)**

:   Sparrow identifies lower-tail per-token distribution mismatch as the true driver of sparse-rollout collapse in long-context RLVR, and introduces 5th-percentile dynamic sparsity scheduling plus rollout-only online LoRA distillation (DistillSparse) to achieve 1.48×–2.41× rollout speedups across Qwen3 thinking models (1.7B–14B) while matching dense-rollout convergence.

**[Spatial But Not Temporal Reward Sparsity Drives Slow Policy Learning](spatial_but_not_temporal_reward_sparsity_drives_slow_policy_learning.md)**

:   This paper introduces and analytically solves a minimal continuous target-pursuit model that disentangles spatial and temporal reward sparsity, proving that spatial sparsity causes exponential slowdowns in initial error and spatial dimension whereas temporal sparsity merely adds an exponentially fast trajectory-refinement phase, and showing that high-variance state features induce an implicit curriculum that reduces learning time from exponential to polynomial.

**[Tail-Likelihood Reinforcement Learning](tail-likelihood_reinforcement_learning.md)**

:   To counter the loss of upper-tail coverage in expected-reward RL, this paper introduces Tail-Likelihood Reinforcement Learning (TailRL), which maximizes the log-probability of exceeding a uniformly drawn reward threshold, decomposes harmonically over all Best-of-k gradients, and acts as a drop-in advantage replacement that improves test-time scaling and prevents shortcut collapse across localization, maze navigation, GUI grounding, and code optimization.

**[Taylor Representations for Model-Free RL in Networked MDPs](taylor_representations_for_model-free_rl_in_networked_mdps.md)**

:   This paper proves that local $Q$-function Taylor derivatives in networked MDPs decay exponentially with graph distance, enabling scalable model-free Linear and Neural Taylor Centroid critics (LTC/NTC) and a localized actor-critic algorithm that matches or outperforms spectral baselines across LQR, hidden-mode switched LQR, and nonlinear Kuramoto benchmarks while scaling linearly to $N=1000$ agents.

**[Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL](three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast.md)**

:   This paper extends contrastive reinforcement learning (CRL) so the critic and actor operate over $H$-step action chunks (default $H=3$) rather than single atomic actions, yielding +31.7% average gains on offline OGBench manipulation and +93.1% on online JaxGCRL benchmarks while demonstrating that action chunks directly improve critic representations by carrying more mutual information about future goals.

**[Tropical Reinforcement Learning](tropical_reinforcement_learning.md)**

:   This paper introduces Tropical Reinforcement Learning and its practical algorithm Tropic, replacing probability summation over alternative trajectories with the maximum (the max-plus semiring) so language models can assemble verified solutions from fragments across separate rollouts, outperforming the strongest on-policy baselines by up to 16.2 percentage points across four agentic benchmarks.

**[Using Reward Uncertainty to Induce Diverse Behaviour in Reinforcement Learning](using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning.md)**

:   This paper reframes behavioural diversity in reinforcement learning as a rational response to reward uncertainty, proposing the ROSA framework that optimizes non-linear set functions over action multisets under a distribution of reward functions to obtain controllable stochastic optimal policies without sacrificing expected reward.

**[Vanilla Policy Optimization Is Both Optimal and Differentially Private for Stochastic Contextual Bandits](vanilla_policy_optimization_is_both_optimal_and_differentially_private_for_stoch.md)**

:   This paper proves that vanilla exponential-weights policy optimization driven by an offline regression oracle achieves near-optimal $\widetilde{O}(\sqrt{AT\log(|\mathcal{F}|/\delta)})$ regret in stochastic contextual bandits without explicit exploration bonuses, and combines geometric batching with single-use private regression to protect the entire sequence of released predictors and policies with no cross-epoch privacy composition cost.

**[When to Stop Reusing: Dynamic Gradient Gating for Sample-Efficient RLVR](when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr.md)**

:   This paper identifies the Disproportionate Weight Divergence (DWD) phenomenon during sample reuse in RLVR, proves that the `lm_head` gradient norm lower-bounds policy divergence, and proposes lightweight Dynamic Gradient Gating (DGG) to intercept anomalous gradients pre-optimizer, achieving up to 2.93x sample efficiency and 2.14x wall-clock speedup across mathematical reasoning and agentic tasks.

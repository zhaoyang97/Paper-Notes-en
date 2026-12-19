---
title: >-
  NeurIPS2026 Image Generation Papers · 59 Notes
description: >-
  59 NeurIPS2026 papers in the Image Generation area, covering Diffusion Models, Image Editing, Reinforcement Learning, Alignment/RLHF, Domain Adaptation, Agents and more. Each note has TL;DR, motivation, method, experiments, highlights, and limitations — 5-minute reads of core ideas.
tags:
  - "NeurIPS2026"
  - "Image Generation"
  - "AI paper notes"
  - "paper summaries"
  - "Diffusion Models"
  - "Image Editing"
  - "Reinforcement Learning"
  - "Alignment/RLHF"
  - "Domain Adaptation"
  - "Agents"
item_list:
  - u: "generative_modeling_via_drifting/"
    t: "Generative Modeling via Drifting"
  - u: "representation_fréchet_loss_for_visual_generation/"
    t: "Representation Fréchet Loss for Visual Generation"
  - u: "strong_stochastic_flow_maps/"
    t: "Strong Stochastic Flow Maps"
  - u: "tessellations_of_semi-discrete_flow_matching/"
    t: "Tessellations of Semi-Discrete Flow Matching"
  - u: "paretoslider_diffusion_models_post-training_for_continuous_reward_control/"
    t: "ParetoSlider: Diffusion Models Post-Training for Continuous Reward Control"
  - u: "l2p_unlocking_latent_potential_for_pixel_generation/"
    t: "L2P: Unlocking Latent Potential for Pixel Generation"
  - u: "spherical_flows_for_sampling_categorical_data/"
    t: "Spherical Flows for Sampling Categorical Data"
  - u: "x2hdr_hdr_image_generation_in_a_perceptually_uniform_space/"
    t: "X2HDR: HDR Image Generation in a Perceptually Uniform Space"
  - u: "efficient_adjoint_matching_for_fine-tuning_diffusion_models/"
    t: "Efficient Adjoint Matching for Fine-tuning Diffusion Models"
  - u: "flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod/"
    t: "Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models"
  - u: "flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models/"
    t: "Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models"
  - u: "improved_baselines_with_representation_autoencoders/"
    t: "Improved Baselines with Representation Autoencoders"
  - u: "diffusion_guidance_is_a_controllable_policy_improvement_operator/"
    t: "Diffusion Guidance Is a Controllable Policy Improvement Operator"
  - u: "diffusion_models_without_classifier-free_guidance/"
    t: "Diffusion Models without Classifier-free Guidance"
  - u: "gen-searcher_reinforcing_agentic_search_for_image_generation/"
    t: "Gen-Searcher: Reinforcing Agentic Search for Image Generation"
  - u: "equilibrium_matching_generative_modeling_with_implicit_energy-based_models/"
    t: "Equilibrium Matching: Generative Modeling with Implicit Energy-Based Models"
  - u: "pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers/"
    t: "PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers"
  - u: "d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus/"
    t: "D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models"
  - u: "genevolve_self-evolving_image_generation_agents_via_tool-orchestrated_visual_exp/"
    t: "GenEvolve: Self-Evolving Image Generation Agents via Tool-Orchestrated Visual Experience Distillation"
  - u: "optimal_convergence_analysis_of_ddpm_for_general_distributions/"
    t: "Optimal Convergence Analysis of DDPM for General Distributions"
  - u: "reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m/"
    t: "Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models"
  - u: "uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re/"
    t: "Uniform Diffusion Models revisited: Leave-One-Out Denoiser and Absorbing State Reformulation"
  - u: "pid_fast_and_high-resolution_latent_decoding_with_pixel_diffusion/"
    t: "PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion"
  - u: "what_matters_for_diffusion-friendly_latent_manifold_prior-aligned_autoencoders_f/"
    t: "What Matters for Diffusion-Friendly Latent Manifold? Prior-Aligned Autoencoders for Latent Diffusion"
  - u: "revisiting_diffusion_model_predictions_through_dimensionality/"
    t: "Revisiting Diffusion Model Predictions Through Dimensionality"
  - u: "how_diffusion_models_memorize/"
    t: "How Diffusion Models Memorize"
  - u: "mind_monge_inception_distance_for_generative_models_evaluation/"
    t: "MIND: Monge Inception Distance for Generative Models Evaluation"
  - u: "diffratio_training_one-step_diffusion_models_without_teacher_supervision/"
    t: "DiffRatio: Training One-Step Diffusion Models Without Teacher Supervision"
  - u: "megastyle_constructing_diverse_and_scalable_style_dataset_via_consistent_text-to/"
    t: "MegaStyle: Constructing Diverse and Scalable Style Dataset via Consistent Text-to-Image Style Mapping"
  - u: "temporal_alignment_guidance_on-manifold_sampling_in_diffusion_models/"
    t: "Temporal Alignment Guidance: On-manifold Sampling in Diffusion Models"
item_total: 59
---

<!-- Auto-generated by src/gen_blog_index.py --lang en -->
# 🎨 Image Generation

**🧠 NeurIPS2026** · **59** paper notes

📌 **Same area in other venues:** [🔬 ICLR2027 (34)](../../ICLR2027/image_generation/index.md) · [🤖 AAAI2027 (9)](../../AAAI2027/image_generation/index.md) · [📷 CVPR2026 (495)](../../CVPR2026/image_generation/index.md) · [🔬 ICLR2026 (355)](../../ICLR2026/image_generation/index.md) · [💬 ACL2026 (5)](../../ACL2026/image_generation/index.md) · [🧪 ICML2026 (141)](../../ICML2026/image_generation/index.md)

🔥 **Top topics:** Diffusion Models ×25 · Image Editing ×3 · Reinforcement Learning ×3 · Alignment/RLHF ×2 · Domain Adaptation ×2

**[Generative Modeling via Drifting](generative_modeling_via_drifting.md)**

:   This paper introduces Drifting Models, a novel generative paradigm that shifts the distribution pushforward process entirely to training time via an anti-symmetric drifting field, achieving state-of-the-art native one-step (1-NFE) image generation without iterative ODE/SDE sampling or adversarial optimization.

**[Representation Fréchet Loss for Visual Generation](representation_fréchet_loss_for_visual_generation.md)**

:   By decoupling the population size required for statistical estimation of Fréchet Distance from the batch size used for back-propagation, this work introduces representation-space FD-loss as a scalable post-training objective that substantially improves one-step visual generators and repurposes multi-step denoisers into competitive one-step models without teacher distillation or adversarial training.

**[Strong Stochastic Flow Maps](strong_stochastic_flow_maps.md)**

:   Strong Stochastic Flow Maps (SSFMs) use composable shifted Legendre coefficients and semigroup self-distillation to approximate additive-noise stochastic differential equation (SDE) solutions under a given Brownian driving signal in few network evaluations, achieving lower FID than the reported weak stochastic baselines on both image benchmarks.

**[Tessellations of Semi-Discrete Flow Matching](tessellations_of_semi-discrete_flow_matching.md)**

:   With a standard Gaussian source, a uniform finite target, and independent coupling, exact semi-discrete flow matching yields open, simply connected assignment cells (homeomorphic to open balls if their inverse-flow centers lie inside them); a planar four-point counterexample shows that convexity, boundaries, boundedness, and adjacency can differ from quadratic-cost optimal transport, and that the terminal map can be non-monotone.

**[ParetoSlider: Diffusion Models Post-Training for Continuous Reward Control](paretoslider_diffusion_models_post-training_for_continuous_reward_control.md)**

:   ParetoSlider uses continuous preference vectors and per-reward advantage normalization to post-train a flow-matching model on multiple objectives, letting one model adjust reward trade-offs along a learned approximation of the Pareto front at inference time without retraining.

**[L2P: Unlocking Latent Potential for Pixel Generation](l2p_unlocking_latent_potential_for_pixel_generation.md)**

:   L2P trains a pixel interface on source-generated images using 8 GPUs while retaining the diffusion backbone, scores 86.00 on DPG-Bench at 1K (versus 84.86 for the source model), and uses real high-resolution data to train a native 4K variant.

**[Spherical Flows for Sampling Categorical Data](spherical_flows_for_sampling_categorical_data.md)**

:   To overcome norm drift and dimension scaling issues in Euclidean continuous flows for discrete sequences, this paper formulates continuous flows on the unit sphere $\mathbb{S}^{d-1}$ via von Mises-Fisher (vMF) conditional paths, reducing the continuity equation to a 1D scalar ODE via radial symmetry and enabling unified ODE, SDE, and predictor-corrector sampling with a single posterior model.

**[X2HDR: HDR Image Generation in a Perceptually Uniform Space](x2hdr_hdr_image_generation_in_a_perceptually_uniform_space.md)**

:   X2HDR encodes HDR and RAW images with PU21. In a paired-frame experiment, the frozen LDR VAE reconstructed PU21-encoded HDR with fidelity close to, but not identical to, LDR. Task-specific denoiser LoRAs enable text-to-HDR generation and single-image RAW-to-HDR reconstruction.

**[Efficient Adjoint Matching for Fine-tuning Diffusion Models](efficient_adjoint_matching_for_fine-tuning_diffusion_models.md)**

:   EAM redesigns the reference drift and terminal cost to avoid full stochastic rollouts and backward adjoint simulation during training. It preserves the optimal controlled path measure in the idealized formulation and uses one-quarter of the standard AM baseline’s GPU hours in the reported comparisons.

**[Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models](flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod.md)**

:   Flow-DPPO replaces PPO ratio clipping with a mask that uses closed-form per-step Gaussian KL divergence without an additional model forward pass, improving rollout reuse in image-generation experiments.

**[Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models](flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models.md)**

:   Flow-DPPO measures per-step policy drift using closed-form Gaussian KL divergence without additional model forward passes and improves rollout reuse in image-generation experiments with an asymmetric mask.

**[Improved Baselines with Representation Autoencoders](improved_baselines_with_representation_autoencoders.md)**

:   RAEv2 simplifies and supercharges Representation Autoencoders (RAE) by adopting parameter-free multi-layer feature addition, uncovering a complementary semantic-spatial mechanism between RAE and REPA, and repurposing the REPA head into a zero-overhead $x$-prediction self-guidance module, yielding over 10× faster convergence and a state-of-the-art 1.06 gFID in just 80 epochs on ImageNet-256.

**[Diffusion Guidance Is a Controllable Policy Improvement Operator](diffusion_guidance_is_a_controllable_policy_improvement_operator.md)**

:   This paper rigorously proves that classifier-free guidance in diffusion and flow-matching models is mathematically equivalent to a reinforcement learning policy improvement operator, introducing CFGRL to dynamically tune the exploration-optimality tradeoff at test time without retraining, and dramatically enhancing goal-conditioned behavioral cloning without learning any value function.

**[Diffusion Models without Classifier-free Guidance](diffusion_models_without_classifier-free_guidance.md)**

:   Presents Model-guidance (MG), an innovative training objective that internalizes implicit Bayesian posterior conditioning into a single-pass network, completely eliminating Classifier-free Guidance (CFG) at inference, doubling generation throughput, and achieving a state-of-the-art 1.34 FID on ImageNet 256×256.

**[Gen-Searcher: Reinforcing Agentic Search for Image Generation](gen-searcher_reinforcing_agentic_search_for_image_generation.md)**

:   Presents Gen-Searcher as the first multimodal deep search agent trained via agentic reinforcement learning for knowledge-intensive image generation, introducing a dedicated data curation pipeline, the KnowGen benchmark, and a dual-reward GRPO objective combining text and image feedback to improve Qwen-Image by 16.54 points on KnowGen.

**[Equilibrium Matching: Generative Modeling with Implicit Energy-Based Models](equilibrium_matching_generative_modeling_with_implicit_energy-based_models.md)**

:   Equilibrium Matching (EqM) replaces the time-conditional non-equilibrium dynamics of diffusion and flow models with a time-invariant equilibrium gradient field over an implicit energy landscape whose gradient vanishes on the data manifold, turning generative sampling into gradient descent optimization that achieves 1.90 FID on ImageNet 256×256 and natively handles partially noised denoising and OOD detection.

**[PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers](pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers.md)**

:   Addressing the severe quality degradation of conventional block sparse attention caused by truncating unselected blocks under high sparsity, PISA introduces a training-free piecewise sparse attention framework that combines exact computation for critical blocks with block-wise Taylor expansion for unselected blocks within a unified online Softmax, delivering 1.2×–2.57× lossless end-to-end acceleration across Wan2.1, Hunyuan-Video, and FLUX.

**[D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models](d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus.md)**

:   This paper discovers that modern diffusion models equipped with large language model (LLM) or vision-language model (VLM) encoders naturally inherit in-context learning capabilities, and proposes D-OPSD, an on-policy self-distillation framework where the same model acts as both a text-conditioned student and a multimodal-conditioned teacher to align velocity predictions along the student's own few-step rollout trajectories without external reward models.

**[GenEvolve: Self-Evolving Image Generation Agents via Tool-Orchestrated Visual Experience Distillation](genevolve_self-evolving_image_generation_agents_via_tool-orchestrated_visual_exp.md)**

:   GenEvolve reformulates open-ended image generation as a tool-orchestrated multi-turn visual trajectory learning task, distilling five-slot structured visual experience extracted from best-worst trajectory pairs into a privileged teacher branch to enable self-evolving generation agents via on-policy self-distillation and GRPO.

**[Optimal Convergence Analysis of DDPM for General Distributions](optimal_convergence_analysis_of_ddpm_for_general_distributions.md)**

:   This paper establishes a sharp convergence theory for the DDPM sampler under a relaxed non-uniform Lipschitz condition, proving a total variation convergence rate of $\widetilde{O}(\frac{\sqrt{d}\min\{L,\sqrt{d}\}}{T})$ (which reaches $\widetilde{O}(\frac{\sqrt{d}}{T})$ for common distributions where $L \le \mathrm{poly}(\log(dT))$), demonstrating for the first time that DDPM achieves the same $\sqrt{d}$ dimension dependence as deterministic DDIM alongside matching theoretical lower bounds.

**[Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models](reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m.md)**

:   The paper proposes Reward Score Matching (RSM), a unifying score-matching framework that reframes fragmented reward-based fine-tuning paradigms into regression against an optimal value-guided score target, explaining existing heuristics via bias-variance-compute tradeoffs and delivering redesigns that cut training cost by up to 5x.

**[Uniform Diffusion Models revisited: Leave-One-Out Denoiser and Absorbing State Reformulation](uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re.md)**

:   This paper demonstrates that the standard bridge plug-in parameterization of Uniform Diffusion Models (UDMs) minimizes the ELBO towards a leave-one-out posterior rather than the conventional denoising posterior, establishes exact closed-form bidirectional conversions to decouple parameterization from training losses, and introduces an absorbing state reformulation (AUDM/ReAUDM) that achieves MDM-level generative quality while preserving UDM joint laws.

**[PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion](pid_fast_and_high-resolution_latent_decoding_with_pixel_diffusion.md)**

:   PiD reformulates latent-to-pixel decoding as conditional pixel diffusion, unifying latent decoding and spatial upsampling into a single generative module, and leverages noise-aware gating and DMD2 distillation to achieve 4-step ultra-fast 2K/4K pixel-level high-quality image reconstruction.

**[What Matters for Diffusion-Friendly Latent Manifold? Prior-Aligned Autoencoders for Latent Diffusion](what_matters_for_diffusion-friendly_latent_manifold_prior-aligned_autoencoders_f.md)**

:   The paper investigates diffusion-friendly latent spaces through the lens of manifold geometry, proposing the Prior-Aligned Autoencoder (PAE) that actively shapes spatial structure, local continuity, and global semantics via targeted prior regularizations, yielding up to 13× faster convergence on ImageNet 256×256 and setting a new state-of-the-art 1.03 gFID.

**[Revisiting Diffusion Model Predictions Through Dimensionality](revisiting_diffusion_model_predictions_through_dimensionality.md)**

:   By analyzing the decoupled training dynamics of a minimal linear diffusion model across tangent and normal subspaces, this paper derives the analytical optimal prediction target $k^* = D / (D + d)$ for flow matching, and proposes $k$-Diff—an end-to-end framework that learns the optimal prediction target via a single trainable scalar.

**[How Diffusion Models Memorize](how_diffusion_models_memorize.md)**

:   Revealing that memorization in diffusion models is fundamentally driven by early overestimation of training samples amplified by classifier-free guidance, which prematurely suppresses initial noise variance and forces latent trajectories to collapse onto the memorized image.

**[MIND: Monge Inception Distance for Generative Models Evaluation](mind_monge_inception_distance_for_generative_models_evaluation.md)**

:   Addressing the sample inefficiency and vulnerability to moment-matching attacks of the classical FID caused by high-dimensional covariance estimation, this paper proposes the Monge Inception Distance (MIND) based on sliced Wasserstein distance, which matches FID-50k discriminative fidelity using only 5k samples while running two orders of magnitude faster.

**[DiffRatio: Training One-Step Diffusion Models Without Teacher Supervision](diffratio_training_one-step_diffusion_models_without_teacher_supervision.md)**

:   DiffRatio eliminates the dual-score estimation bias in traditional score-based distillation by directly estimating the score difference between student and data distributions via the gradient of a learned time-conditioned log density ratio, achieving SOTA teacher-free one-step generation on CIFAR-10 and ImageNet alongside test-time parallel importance resampling.

**[MegaStyle: Constructing Diverse and Scalable Style Dataset via Consistent Text-to-Image Style Mapping](megastyle_constructing_diverse_and_scalable_style_dataset_via_consistent_text-to.md)**

:   MegaStyle leverages the consistent text-to-image style mapping capability of advanced generative models to curate MegaStyle-1.4M (170K style prompts across 1.4M images), enabling style-supervised contrastive learning for the MegaStyle-Encoder and paired DiT training for the MegaStyle-FLUX transfer model.

**[Temporal Alignment Guidance: On-manifold Sampling in Diffusion Models](temporal_alignment_guidance_on-manifold_sampling_in_diffusion_models.md)**

:   To tackle the off-manifold drift and severe fidelity degradation in diffusion models caused by external guidance and accelerated sampling, this paper proposes Temporal Alignment Guidance (TAG), which leverages a lightweight time predictor to evaluate Time-Linked Scores and actively pulls perturbed samples back to the target data manifold at every reverse step.

**[The Geometry of Noise: Why Diffusion Models Don't Need Noise Conditioning](the_geometry_of_noise_why_diffusion_models_dont_need_noise_conditioning.md)**

:   This paper resolves the fundamental paradox of noise-agnostic diffusion models by showing they implicitly execute Riemannian gradient flow on a marginal energy landscape, proving that velocity-based parameterization guarantees sampling stability via bounded gain while noise-prediction models suffer catastrophic divergence through an amplified Jensen Gap.

**[Why Do DiT Editors Drift? Plug-and-Play Low Frequency Alignment in VAE Latent Space](why_do_dit_editors_drift_plug-and-play_low_frequency_alignment_in_vae_latent_spa.md)**

:   Investigating multi-turn semantic drift in diffusion transformer (DiT) image editors from a latent frequency perspective, this work reveals that drift stems predominantly from DiT-induced low-frequency deviations rather than VAE round trips, and introduces VAE-LFA—a training-free, plug-and-play low-frequency alignment method that effectively stabilizes multi-turn editing across both white-box and black-box models.

**[Beckmann Transport Models: From Autonomous Flows to One-Step Maps](beckmann_transport_models_from_autonomous_flows_to_one-step_maps.md)**

:   Addressing the reliance of traditional flow matching on time-conditioned networks and multi-step ODE integration, this paper proves that when the target distribution is supported on a lower-dimensional manifold with codimension at least two, a time-independent autonomous flow achieves exact pushforward measure transport via divergence balance, and introduces a kernel-free stop-gradient objective to learn one-step generative maps directly from samples.

**[BitDance: Scaling Autoregressive Generative Models with Binary Tokens](bitdance_scaling_autoregressive_generative_models_with_binary_tokens.md)**

:   BitDance introduces a scalable autoregressive (AR) image generation framework built on high-entropy binary visual tokens (with a vocabulary size up to $2^{256}$), combining a continuous-space Binary Diffusion Head with Next-Patch Diffusion parallel prediction to achieve a state-of-the-art 1.24 FID among AR models on ImageNet 256×256 and over 30× inference speedup in 1024×1024 text-to-image generation.

**[DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation](disrfm_polar_riemannian_flow_matching_for_structure-preserving_generation.md)**

:   DisRFM addresses structural degeneration and minimax optimization instability in graph domain adaptation by decomposing constant-curvature Riemannian embeddings into geodesic polar coordinates, regularizing radial scale and angular semantics, and replacing adversarial domain confusion with topology-conditioned polar flow matching along geodesic paths.

**[DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation](disrfm_polar_riemannian_flow_matching_for_structure-preserving_graph_domain_adap.md)**

:   DisRFM introduces a geometry-aware graph domain adaptation framework that decomposes graph embeddings on a constant-curvature Riemannian manifold into geodesic polar coordinates—calibrating topology-sensitive radial scales via 1D Wasserstein alignment, preserving scale-normalized angular class semantics via confidence-gated radially weighted prototypes, and replacing adversarial domain confusion with metric-corrected polar Riemannian flow matching—consistently outperforming 20 baselines across node-density, edge-density, and feature shifts.

**[ProEdit: Inversion-based Editing From Prompts Done Right](proedit_inversion-based_editing_from_prompts_done_right.md)**

:   To tackle editing failures in training-free inversion-based visual editing caused by excessive source prior injection, ProEdit introduces Latents-Shift to eliminate source bias in inverted latents and region-adaptive KV-mix to decouple edited areas from backgrounds without manual selection of layers or heads.

**[Stochastic Interpolants via Conditional Dependent Coupling](stochastic_interpolants_via_conditional_dependent_coupling.md)**

:   This paper introduces CDC-FM, a unified multi-stage flow matching framework operating in pixel space via Conditional Dependent Coupling (CDC), parameterizing a coarse-to-fine trajectory with a single shared Diffusion Transformer to achieve end-to-end optimization, significantly lower transport costs, and an FID of 1.81 on ImageNet-256.

**[SyncLight: Single-Edit Multi-View Relighting](synclight_single-edit_multi-view_relighting.md)**

:   SyncLight introduces a pose-free generative framework for consistent multi-view indoor relighting conditioned on a single reference-view edit, leveraging a multi-view diffusion transformer and latent bridge matching to propagate parametric lighting changes across uncalibrated views in a single feedforward pass.

**[The Unreasonable Effectiveness of Text Embedding Interpolation for Continuous Image Steering](the_unreasonable_effectiveness_of_text_embedding_interpolation_for_continuous_im.md)**

:   This paper introduces a training-free framework for continuous and controllable visual generation by extracting debiased difference-of-means steering vectors from LLM-constructed contrastive prompt pairs and adaptively determining smooth slider bounds via an elastic band search algorithm.

**[Are we really tilting? The mechanics of reward guidance in flow and diffusion models](are_we_really_tilting_the_mechanics_of_reward_guidance_in_flow_and_diffusion_mod.md)**

:   This paper theoretically proves that reward hacking and mode-selection failure in reward-guided flow and diffusion models stem from the finite-particle plug-in approximation of the Doob $h$-function, proposing a zero-overhead closed-form reward damping schedule to eliminate within-mode collapse and clarifying how Best-of-$n$ sampling compensates for cross-mode selection.

**[Are we really tilting? The mechanics of reward guidance in flow and diffusion models](are_we_really_tilting_the_mechanics_of_reward_guidance_in_generative_models.md)**

:   This paper proves that reward hacking during test-time reward guidance in diffusion and flow models stems fundamentally from the bias of finite-particle plug-in estimators of the Doob $h$-transform, and introduces a zero-cost closed-form reward damping schedule to rectify within-mode variance collapse and mean overshoot while elucidating best-of-$N$ sampling for mode selection.

**[Edit-R2: Context-Aware Reinforcement Learning for Multi-Turn Image Editing](edit-r2_context-aware_reinforcement_learning_for_multi-turn_image_editing.md)**

:   To tackle long-context intent dilution and state contamination in multi-turn image editing, Edit-R2 reconstructs session intent via in-context chain-of-thought and jointly optimizes discrete text reasoning with continuous latent flow matching under trajectory-level RL and prefix-valid advantage refinement.

**[Edit-R2: Context-Aware Reinforcement Learning for Multi-Turn Image Editing](edit-r2_context-aware_reinforcement_learning_for_multi.md)**

:   Edit-R2 resolves long-context attention dilution and cascading state contamination in multi-turn in-context image editing by explicitly reconstructing active session intent via In-Context Chain-of-Thought (IC-CoT) and jointly training discrete textual reasoning and continuous flow-matching visual generation with prefix-valid advantage refinement.

**[Emergence of Distortions in High-Dimensional Guided Diffusion Models](emergence_of_distortions_in_high-dimensional_guided_diffusion_models.md)**

:   Using dynamic mean-field theory and the Random Energy Model (REM) from statistical physics, this paper proves that classifier-free guidance (CFG) distortions inevitably emerge in high dimensions when the number of classes scales exponentially with dimension or is continuous, and proposes a negative-guidance window schedule that simultaneously boosts class separation and sample diversity.

**[Improving Flexible Image Tokenizers for Autoregressive Image Generation](improving_flexible_image_tokenizers_for_autoregressive_image_generation.md)**

:   To eliminate the downstream autoregressive generation bottleneck caused by information over-concentration in early tokens under naive nested dropout, ReTok introduces redundant token padding and hierarchical semantic regularization to activate tail tokens and deliver high-fidelity progressive generation.

**[SEGA: Spectral-Energy Guided Attention for Resolution Extrapolation in Diffusion Transformers](sega_spectral-energy_guided_attention_for_resolution_extrapolation_in_diffusion_.md)**

:   Addressing attention dilution and frequency imbalance when extrapolating Diffusion Transformers beyond their training resolutions, SEGA introduces a training-free framework that dynamically scales individual RoPE dimensions according to the latent's spectral energy, dramatically improving both global structural coherence and fine-detail fidelity.

**[Designing Reinforcement Learning for Diffusion Models: A Unified Path-Space View](designing_reinforcement_learning_for_diffusion_models_a_unified_path-space_view.md)**

:   Starting from continuous-time path-space importance sampling and value-gradient variance reduction, this paper unifies reverse-trajectory policy gradient methods (e.g., Flow-GRPO) and forward-noising matching methods (e.g., AWM, DiffusionNFT) into a single five-parameter design space, and introduces a rollout-reusing multi-sample KDE value-gradient estimator paired with scale-bounded timestep weights to achieve significantly faster RL convergence and higher rewards on SD3.5-Medium and Qwen-Image.

**[Preconditioned Flow Matching](preconditioned_flow_matching.md)**

:   By identifying an optimization bottleneck where ill-conditioned intermediate covariances trap gradient descent on low-variance directions, this paper proposes a precondition-then-match framework that maps data into an isotropic representation before training the flow, substantially improving convergence and generation fidelity across multiple resolutions.

**[Balancing Frequencies and Pixels in Flow Matching](balancing_frequencies_and_pixels_in_flow_matching.md)**

:   Addressing the issue where standard regression objectives in pixel-space flow matching are overwhelmingly dominated by low-frequency energy, this paper proposes the Focal Log-Frequency Loss ($f$-loss) paired with a dynamic schedule transitioning to pixel-space $v$-loss ($fv$-loss), achieving up to 40% convergence speedup and state-of-the-art ImageNet pixel synthesis without modifying the network architecture.

**[Diffusion Models Observe Only Gradients: A Geometric Perspective on Score Matching Errors](diffusion_models_observe_only_gradients_a_geometric_perspective_on_score_matchin.md)**

:   By applying a weighted Helmholtz-Hodge decomposition to score matching errors, this paper proves that only the gradient component affects reverse marginal Fokker-Planck dynamics while the solenoidal component is structurally invisible, thereby deriving a strictly tighter KL divergence upper bound and a sample-free dual Sobolev estimator that correlates substantially better with image generation quality (FID).

**[Discrete Diffusion Models Exploit Asymmetry to Solve Lookahead Planning Tasks](discrete_diffusion_models_exploit_asymmetry_to_solve_long-range_tasks.md)**

:   Reveals that multi-step forward lookahead planning exhibits single-path deterministic structural asymmetry in reverse, which discrete diffusion models naturally exploit via backwards denoising to reduce the task to simple first-order neighbor transitions, achieving exponential sample efficiency and shallower representation needs compared to causal autoregressive baselines.

**[Discrete Diffusion Models Exploit Asymmetry to Solve Lookahead Planning Tasks](discrete_diffusion_models_exploit_asymmetry_to_solve_lookahead_planning_tasks.md)**

:   By systematically comparing Autoregressive (AR) Transformers and Discrete Diffusion Language Models (dLLMs, Non-Autoregressive NAR) on the Star-Path lookahead planning benchmark, this paper shows that while both paradigms achieve 100% accuracy when trained with full-sequence gradients over the graph prefix, dLLMs spontaneously exploit topological asymmetry by decoding backwards from the target leaf to the center source, reducing complex $\ell^{\text{th}}$-order lookahead to $1^{\text{st}}$-order local neighbor transitions and converging with exponentially fewer training examples.

**[Fixed-Point Masked Generative Modeling](fixed-point_masked_generative_modeling.md)**

:   This paper introduces CoFRe, a fixed-point masked generative modeling framework that replaces intermediate fixed-depth transformer stacks with a parameter-shared fixed-point solver for adaptive depth, combined with cross-step consistency loss and token-aware three-state reuse to drastically cut parameter count and VRAM while substantially improving low-budget generation quality.

**[GVCC: Zero-Shot Video Compression via Codebook-Driven Stochastic Rectified Flow](gvcc_zero-shot_video_compression_via_codebook-driven_stochastic_rectified_flow.md)**

:   By converting pretrained rectified-flow video generative models into marginal-preserving stochastic differential equations, GVCC transmits per-step codebook atom indices and signs to directly steer the decoder's generation trajectory, achieving training-free zero-shot video compression at ultra-low bitrates.

**[HandEdit: A Unified Benchmark for Egocentric Human-to-Robot Dexterous Hand Image Editing](handedit_a_unified_benchmark_for_egocentric_human-to-robot_dexterous_hand_image_.md)**

:   To bridge the embodiment gap and avoid physical interaction disruption when transferring first-person human demonstrations to robot policies, HandEdit introduces the first large-scale embodiment-aware editing benchmark featuring 200M instances across 26 URDFs with a multi-dimensional metric suite.

**[PixelDiT2: Representation-Grounded Pixel Diffusion Transformers](pixeldit2_representation-grounded_pixel_diffusion_transformers.md)**

:   PixelDiT2 re-encodes the current noisy image at each pixel-denoising evaluation, using frozen DINO patch representations and a timestep adapter as spatial conditioning without an autoencoder, achieving FID 1.46 on ImageNet-256 after 600 epochs and 1.48 on ImageNet-512 after 680 epochs.

**[Primal-Dual Guided Decoding for Constrained Discrete Diffusion](primal-dual_guided_decoding_for_constrained_discrete_diffusion.md)**

:   Addressing the heavy computational overhead and auxiliary classifier dependencies of existing constrained discrete diffusion decoding, this paper introduces Stochastic Primal-Dual guided Decoding (SPDD), which reformulates constrained generation as online KL-regularized optimization via mirror descent to adaptively adjust token logits with minimal inference overhead and superior distributional fidelity.

**[SteerVTE: Seamless Video Text Editing with Style and Glyph Control](steervte_seamless_video_text_editing_with_style_and_glyph_control.md)**

:   SteerVTE steers a frozen pre-trained video diffusion transformer via a lightweight Text Context Adapter combining native-resolution VLM style encoding and dual-granularity glyph priors, optimized via a glyph-aware spatial-focal loss and a progressive three-stage curriculum to achieve seamless, temporally coherent video text editing.

---
title: >-
  ICLR2027 Image Generation Papers · 34 Notes
description: >-
  34 ICLR2027 papers in the Image Generation area, covering Diffusion Models, Image Editing, Multimodal/VLM and more. Each note has TL;DR, motivation, method, experiments, highlights, and limitations — 5-minute reads of core ideas.
tags:
  - "ICLR2027"
  - "Image Generation"
  - "AI paper notes"
  - "paper summaries"
  - "Diffusion Models"
  - "Image Editing"
  - "Multimodal/VLM"
item_list:
  - u: "a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_/"
    t: "A Latent Distribution Perspective on Evaluating and Improving Latent Generative Models"
  - u: "a_unified_reasoning_framework_for_world_knowledge-aligned_image_generation_and_e/"
    t: "A Unified Reasoning Framework for World Knowledge-Aligned Image Generation and Editing"
  - u: "affinetok_semantic_affine_consistency_for_diffusion-friendly_visual_tokenizer/"
    t: "AffineTok: Semantic Affine Consistency for Diffusion-Friendly Visual Tokenizer"
  - u: "area_adaptive_receptive-field_attention_for_efficient_high-resolution_diffusion_/"
    t: "AReA: Adaptive Receptive-Field Attention for Efficient High-Resolution Diffusion Transformers"
  - u: "cat-flow_curvature-adaptive_steps_for_flow_matching/"
    t: "CAT-Flow: Curvature-Adaptive sTeps for Flow Matching"
  - u: "distilling_drifting_transformers_with_representation_autoencoders/"
    t: "Distilling Drifting Transformers with Representation Autoencoders"
  - u: "featok_feature-loss_tokenization_for_image_generation/"
    t: "FeaTok: Feature-Loss Tokenization for Image Generation"
  - u: "flowbender_feedback-aware_training_for_self-correcting_conditional_flows/"
    t: "FlowBender: Feedback-Aware Training for Self-Correcting Conditional Flows"
  - u: "from_modes_to_memories_characterizing_the_scale-space_dynamics_of_diffusion_mode/"
    t: "From Modes to Memories: Characterizing the Scale-Space Dynamics of Diffusion Models"
  - u: "geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code/"
    t: "GeoShrink: Accelerating Diffusion Transformers with Two Lines of Code"
  - u: "getting_space_right_agentic_rewards_for_image_generation/"
    t: "Getting Space Right: Agentic Rewards for Image Generation"
  - u: "improved_training_of_strong_stochastic_flow_maps/"
    t: "Improved Training of Strong Stochastic Flow Maps"
  - u: "learning_clean_generative_processes_from_noisy_measurements/"
    t: "Learning Clean Generative Processes from Noisy Measurements"
  - u: "lenserase_a_foundation_model_for_erase_anything/"
    t: "LensErase: A Foundation Model for Erase Anything"
  - u: "macro_advancing_multi-reference_image_generation_with_structured_long-context_da/"
    t: "MACRO: Advancing Multi-Reference Image Generation with Structured Long-Context Data"
  - u: "moetok_sparse_expert_routing_for_1d_visual_tokenizers/"
    t: "MoETok: Sparse Expert Routing for 1D Visual Tokenizers"
  - u: "moore_escher_penrose_a_conformal_golden_braid/"
    t: "Moore, Escher, Penrose: A Conformal Golden Braid"
  - u: "mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing/"
    t: "MTEdit: Packed Trajectories Beat Rollouts for Multi-Turn Image Editing"
  - u: "normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear/"
    t: "NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning"
  - u: "one-step_generative_modeling_via_unbalanced_optimal_transport/"
    t: "One-Step Generative Modeling via Unbalanced Optimal Transport"
  - u: "one-step_generative_modeling_via_wasserstein_gradient_flows/"
    t: "One-Step Generative Modeling via Wasserstein Gradient Flows"
  - u: "purify_before_you_align_improving_representation_alignment_for_diffusion_models/"
    t: "Purify Before You Align: Improving Representation Alignment for Diffusion Models"
  - u: "refinement_is_inherently_editable_training-free_prompt-to-prompt_image_editing_w/"
    t: "Refinement Is Inherently Editable: Training-Free Prompt-to-Prompt Image Editing with Generative Refinement Network"
  - u: "registers_matter_for_pixel-space_diffusion_transformers/"
    t: "Registers Matter for Pixel-Space Diffusion Transformers"
  - u: "rethinking_generative_image_compression_at_extremely_low_bitrates/"
    t: "Rethinking Generative Image Compression at Extremely Low Bitrates"
  - u: "sald_self-referenced_advantage_learning_for_diffusion_models/"
    t: "SALD: Self-Referenced Advantage Learning for Diffusion Models"
  - u: "scaling_transformer_energy-based_models_for_high_quality_image_synthesis/"
    t: "Scaling Transformer Energy-Based Models for High Quality Image Synthesis"
  - u: "simplifying_and_improving_on-policy_distillation_for_few-step_diffusion/"
    t: "Simplifying and Improving On-Policy Distillation for Few-Step Diffusion"
  - u: "there_and_back_again_bidirectional_diffusion_bridges_for_multimodality_translati/"
    t: "There and Back Again: Bidirectional Diffusion Bridges for Multimodality Translation"
  - u: "tilted_schrödinger_bridge_matching/"
    t: "Tilted Schrödinger Bridge Matching"
item_total: 34
---

<!-- Auto-generated by src/gen_blog_index.py --lang en -->
# 🎨 Image Generation

**🔬 ICLR2027** · **34** paper notes

📌 **Same area in other venues:** [🤖 AAAI2027 (9)](../../AAAI2027/image_generation/index.md) · [🧠 NeurIPS2026 (280)](../../NeurIPS2026/image_generation/index.md) · [💬 EMNLP2026 (4)](../../EMNLP2026/image_generation/index.md) · [🎞️ ECCV2026 (335)](../../ECCV2026/image_generation/index.md) · [📷 CVPR2026 (495)](../../CVPR2026/image_generation/index.md) · [🔬 ICLR2026 (355)](../../ICLR2026/image_generation/index.md)

🔥 **Top topics:** Diffusion Models ×9 · Image Editing ×3 · Multimodal/VLM ×2

**[A Latent Distribution Perspective on Evaluating and Improving Latent Generative Models](a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_.md)**

:   This paper explains why reconstruction FID (rFID) diverges from generation FID (gFID) through encoder-versus-generator latent distribution mismatch, introduces generation-aware reconstruction (GAR) to produce a strongly correlated diagnostic proxy (GAR-FID, achieving 0.94–0.99 SRCC with gFID across 13 VAEs and mixed SiT-B/XL models), and fine-tunes only the decoder on intermediate GAR latents to improve 1-NFE iMF-XL/2 ImageNet 256×256 gFID from 1.72 to 1.50 with zero inference overhead.

**[A Unified Reasoning Framework for World Knowledge-Aligned Image Generation and Editing](a_unified_reasoning_framework_for_world_knowledge-aligned_image_generation_and_e.md)**

:   This paper introduces UniReason, a unified multimodal reasoning framework that jointly trains text-to-image generation and image editing through pre-synthesis world knowledge textual reasoning and post-synthesis editing-like visual refinement, setting new open-source records on WISE (0.78), KrisBench (68.23), and UniREditBench (70.06) while preserving top general synthesis performance.

**[AffineTok: Semantic Affine Consistency for Diffusion-Friendly Visual Tokenizer](affinetok_semantic_affine_consistency_for_diffusion-friendly_visual_tokenizer.md)**

:   This paper identifies Semantic Affine Consistency (SAC) as a missing condition for diffusion-friendly visual tokenizers, introduces a tokenizer-side proxy metric $\mathcal{M}_{\mathrm{SAC}}$ with 0.960 Pearson correlation to SiT-XL gFID, and proposes training-only GSCT and PMSA modules in AffineTok to cut 20-epoch ImageNet 256×256 gFID by 26% and reach state-of-the-art 1.21 unguided and 1.10 guided gFID.

**[AReA: Adaptive Receptive-Field Attention for Efficient High-Resolution Diffusion Transformers](area_adaptive_receptive-field_attention_for_efficient_high-resolution_diffusion_.md)**

:   AReA introduces a training-free adaptive receptive-field attention mechanism for Diffusion Transformers (DiTs) that transitions from cross-scale pooled global attention in early denoising steps to content-adaptive shrinking local windows in later steps, delivering up to $3.2\times$ speedup at $6144^2$ and state-of-the-art structural coherence without modifying RoPE or adding parameters.

**[CAT-Flow: Curvature-Adaptive sTeps for Flow Matching](cat-flow_curvature-adaptive_steps_for_flow_matching.md)**

:   By establishing a formal equivalence between straight-path Flow Matching and Euclidean gradient flow, CAT-Flow introduces two training-free, curvature-adaptive ODE step-size algorithms (CAT-OT and CAT-OV) that require zero additional neural function evaluations (NFEs) and reduce sampling steps by up to 40% across FLUX and SD-3.5 text-to-image models.

**[Distilling Drifting Transformers with Representation Autoencoders](distilling_drifting_transformers_with_representation_autoencoders.md)**

:   Drift-RAE distills pretrained Representation Autoencoder (RAE) flow transformers into one-step image generators using trajectory-free token-wise drifting fields, Diffusion-GAN-aligned refinements, and zero-overhead Internal Drifting Guidance (IDG), reaching 1.48 FID on ImageNet 256×256 in just 16 epochs.

**[FeaTok: Feature-Loss Tokenization for Image Generation](featok_feature-loss_tokenization_for_image_generation.md)**

:   FeaTok trains discrete image tokens exclusively by reconstructing multi-layer pretrained visual features while detaching the pixel decoder and prepending a quantized global token, reducing unguided ImageNet 256×256 gFDr6 by up to 29% over prior discrete baselines and outperforming the strongest unguided continuous baseline (RAEv2) with 38× less sampling compute.

**[FlowBender: Feedback-Aware Training for Self-Correcting Conditional Flows](flowbender_feedback-aware_training_for_self-correcting_conditional_flows.md)**

:   FlowBender feeds alignment errors computed via the forward operator back into a conditional flow-matching model as a first-class input during both training and sampling, learning a nonlinear self-correction policy that simultaneously improves condition fidelity and sample plausibility across image translation, restoration, and 3D mesh texturing.

**[From Modes to Memories: Characterizing the Scale-Space Dynamics of Diffusion Models](from_modes_to_memories_characterizing_the_scale-space_dynamics_of_diffusion_mode.md)**

:   This paper reinterprets a trained diffusion model as a one-parameter family of deterministic dynamical systems indexed by noise scale, introducing the critical scale $\sigma_{\mathrm{c}}$—the largest noise level at which an example persists as a fixed-scale attractor—to detect and interpret memorization across duplication, overfitting, outliers, and Stable Diffusion.

**[GeoShrink: Accelerating Diffusion Transformers with Two Lines of Code](geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code.md)**

:   GeoShrink is a training-free Diffusion Transformer acceleration method operating entirely at the solver interface: it preserves the original dense sampling grid, evaluates the model only at geometrically spaced anchor steps, and fills skipped steps by adding an adaptively shrunk fraction of the latest observed output innovation, achieving +3.10 dB PSNR on FLUX.1-dev and +5.44 dB PSNR on HunyuanVideo over the strongest fidelity baselines at roughly $5\times$ speedup.

**[Getting Space Right: Agentic Rewards for Image Generation](getting_space_right_agentic_rewards_for_image_generation.md)**

:   To resolve in-domain gains paired with out-of-domain degradation in spatial text-to-image (T2I) reinforcement learning, this paper introduces SpatialCritic—an agentic reward model backed by a spatial perception harness and RLVR alignment—together with Compositional Capability Graph (CCG) curriculum learning, reaching 95.1% accuracy on SpaRW-Eval with an 8B backbone (surpassing 320B GLM-5.3-Flash) and lifting average generation scores from 78.4 to 83.9 on SD3.5-Medium and from 83.2 to 86.5 on BAGEL.

**[Improved Training of Strong Stochastic Flow Maps](improved_training_of_strong_stochastic_flow_maps.md)**

:   This paper introduces Improved Strong Stochastic Flow Maps (iSSFM), pairing a shifted Legendre polynomial representation of Brownian paths with a Wong-Zakai derivative-based Eulerian objective (iMF) and an exponentially lifted fine-tuning parameterization to distill pretrained flow models into strong stochastic flow maps, reducing ImageNet-256 $\text{FD}_{\text{DINOv2}}$ by roughly 3x over SSFM at 4 NFE (475.1 to 143.0).

**[Learning Clean Generative Processes from Noisy Measurements](learning_clean_generative_processes_from_noisy_measurements.md)**

:   This paper constructs forward information-accumulating generative processes directly from known physical measurement laws (Gaussian, Poisson, binomial, Gamma, and negative binomial), pairing generalized Noise2Noise regression below the training information level with a self-simulated consistency loss above it to learn clean image generation from noisy observations alone, cutting CIFAR-10 continuation FID by 5.3x–14.7x and outperforming GAP on photon-counting microscopy.

**[LensErase: A Foundation Model for Erase Anything](lenserase_a_foundation_model_for_erase_anything.md)**

:   This paper introduces LensErase, a general-purpose mask-based "Erase Anything" foundation model built on the 101.07M-triplet LensErase-100M dataset, a dual-visual-branch flow-matching MMDiT with zero-overhead Mask-Aware RoPE, contract-guided reinforcement learning, and TraceFusion post-processing, achieving substantial SOTA gains across six public benchmarks and LensErase-Bench (82.80% HiFi Removal vs. 42.80% for the strongest baseline).

**[MACRO: Advancing Multi-Reference Image Generation with Structured Long-Context Data](macro_advancing_multi-reference_image_generation_with_structured_long-context_da.md)**

:   To address the severe performance degradation of open-source multi-reference image generation models beyond 3-5 input images, this paper introduces MacroData (400K structured samples with up to 10 references across Customization, Illustration, Spatial, and Temporal dimensions) and MacroBench (4,000 samples), raising fine-tuned Bagel from 3.03 to 5.71 on MacroBench and markedly narrowing the gap with closed-source models.

**[MoETok: Sparse Expert Routing for 1D Visual Tokenizers](moetok_sparse_expert_routing_for_1d_visual_tokenizers.md)**

:   This paper reveals that semantically supervised 1D visual tokenizers spontaneously differentiate learnable queries into semantic Content queries and fine-grained Detail queries, and introduces MoETok with sparse encoder MoE routing to achieve 0.76 rFID, 80.4% zero-shot accuracy, and 1.39 gFID on ImageNet under matched active compute, while reaching 87.61 on DPG-Bench and 40.04 GM on GenEval2 in a unified 4B autoregressive model.

**[Moore, Escher, Penrose: A Conformal Golden Braid](moore_escher_penrose_a_conformal_golden_braid.md)**

:   This paper introduces a training-free braided sampler for frozen text-to-image diffusion and flow-matching models that pairs a non-invertible Escher conformal warp $T$ with a matched reflexive generalized inverse $T^\dagger$, alternating denoising between the untwisted Droste source space and the twisted Escher space so scene content and recursive geometry evolve together.

**[MTEdit: Packed Trajectories Beat Rollouts for Multi-Turn Image Editing](mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing.md)**

:   This paper introduces a packed trajectory canvas (PTC) data synthesis pipeline that jointly generates multiple editing states in one pass, producing the 500K-trajectory MTEdit dataset (up to 8 turns), MTEdit-Bench, and Qwen-Image-MTEdit, which achieves the best performance among evaluated open-source multi-turn image editing models.

**[NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning](normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear.md)**

:   This paper identifies a consistent 5%–15% velocity-norm inflation during RL post-training of flow-matching image generators that drives over-sharpening and color distortion, shows that CFG-style inference-time renormalization fails to fix it, and proposes NormGuard—a one-sided training-time hinge penalty that consistently improves perceptual quality and realism while preserving reward.

**[One-Step Generative Modeling via Unbalanced Optimal Transport](one-step_generative_modeling_via_unbalanced_optimal_transport.md)**

:   This paper proposes Unbalanced Optimal Transport Gradient Flow (UOT-GF), which replaces balanced mini-batch optimal transport in one-step drifting models with a symmetrized source-fixed UOT velocity field, achieving a 1-NFE FID of 1.22 on ImageNet 256x256 (DiT-XL/2) alongside a unified Vlasov-Fokker-Planck kinetic theory.

**[One-Step Generative Modeling via Wasserstein Gradient Flows](one-step_generative_modeling_via_wasserstein_gradient_flows.md)**

:   W-Flow defines training-time distributional evolution via a Sinkhorn-divergence Wasserstein gradient flow and compresses these globally coordinated optimal-transport particle updates into a static one-step generator, achieving a state-of-the-art 1.29 FID on ImageNet 256x256 in 1 NFE with roughly 100x faster sampling than multi-step diffusion models of comparable quality.

**[Purify Before You Align: Improving Representation Alignment for Diffusion Models](purify_before_you_align_improving_representation_alignment_for_diffusion_models.md)**

:   This paper introduces Local Appearance Purification (LAP), which removes locally predictable content from frozen teacher features and aligns diffusion hidden states only to the residual, reducing MAE-based SiT-B/2 FID on ImageNet-256 from 53.1 to 42.3 while providing a closed-form constant-readout score $C_0$ that predicts purification gains before diffusion training.

**[Refinement Is Inherently Editable: Training-Free Prompt-to-Prompt Image Editing with Generative Refinement Network](refinement_is_inherently_editable_training-free_prompt-to-prompt_image_editing_w.md)**

:   This paper introduces RefineEdit, the first training-free prompt-to-prompt image editing framework built on Generative Refinement Networks (GRNs), coupling edit localization with content generation via signed bit-probability differences, adaptive spatial freezing, and finite bit locking to achieve leading background preservation and CLIP alignment across nine PIE-Bench categories.

**[Registers Matter for Pixel-Space Diffusion Transformers](registers_matter_for_pixel-space_diffusion_transformers.md)**

:   This paper reveals that pixel-space Diffusion Transformers (DiTs) do not suffer from ViT-style patch-token norm outliers yet still gain substantially from late-injected register tokens—which act as norm sinks and global semantic carriers to smooth high-noise features—and introduces Register Guidance (RG) to consistently beat CFG baselines on ImageNet 256×256 and 512×512 (reaching 1.80 FID with JiT-H/16, outperforming the 2B-parameter JiT-G/16).

**[Rethinking Generative Image Compression at Extremely Low Bitrates](rethinking_generative_image_compression_at_extremely_low_bitrates.md)**

:   This paper identifies and diagnoses "semantic collapse" in generative image codecs pushed toward zero bits, and introduces RAE-CoD—a compression-oriented diffusion model operating in a frozen DINOv3 representation autoencoder (RAE) space with direct semantic condition alignment—reducing five-VFM relative feature MSE and Fréchet Distance ratio by at least 25.7% and 69.1% on MSCOCO-30K (0.001–0.008 bpp) while preserving coherent, recognizable imagery down to 16 bits.

**[SALD: Self-Referenced Advantage Learning for Diffusion Models](sald_self-referenced_advantage_learning_for_diffusion_models.md)**

:   Without introducing an external teacher or additional trainable parameters, SALD evaluates each image-caption pair along a low-noise reference path and a high-noise training path using the same diffusion model, combining sample-level advantage weighting (AGD), persistent per-image noise-gap memory (TAM), and spectral residual gating (SAD) to consistently lower FID and improve text-image alignment across SANA, PixArt-$\Sigma$, and FLUX.2 Klein on seven benchmarks.

**[Scaling Transformer Energy-Based Models for High Quality Image Synthesis](scaling_transformer_energy-based_models_for_high_quality_image_synthesis.md)**

:   This paper introduces the Transformer Energy-Based Model (TEM), a contrastively trained latent-space Vision Transformer EBM equipped with multi-layer energy heads and Positive Representation Alignment (PRA), scaling explicit scalar-energy modeling to ImageNet $256\times 256$ (guidance-free FID-50K of 3.82) and $512\times 512$ (FID 8.24) while preserving compositional generation, zero-shot inpainting, and single-pass OOD detection.

**[Simplifying and Improving On-Policy Distillation for Few-Step Diffusion](simplifying_and_improving_on-policy_distillation_for_few-step_diffusion.md)**

:   This paper introduces Simplified Matching Distillation (SMD), a purely regression-based on-policy distillation framework that augments simple velocity matching with a training-only zero-integral residual proxy (Pivot) and weak-teacher repulsion, achieving strong 4-NFE generation across image, editing, 3D, video, and 33B joint audio-video models without modifying the deployed student.

**[There and Back Again: Bidirectional Diffusion Bridges for Multimodality Translation](there_and_back_again_bidirectional_diffusion_bridges_for_multimodality_translati.md)**

:   This paper introduces BIT (Bidirectional Image-Text Diffusion Bridges), a unified stochastic differential equation (SDE) framework that interpolates directly between continuous text token embeddings and image VAE latents in both directions, enabling text-to-image generation, image-to-text captioning, semantic round-trip variations, and structure-preserving image editing on par with or ahead of noise-to-data diffusion baselines.

**[Tilted Schrödinger Bridge Matching](tilted_schrödinger_bridge_matching.md)**

:   This paper introduces Tilted Schrödinger Bridge Matching (TSBM), a post-training algorithm that reformulates reward tilting of a pretrained Schrödinger bridge as a relative stochastic optimal control problem and alternates controller and corrector matching to converge to the exact tilted bridge $p_1^r \propto p_1 e^r$ while preserving the source marginal $p_0$, achieving superior held-out preference alignment and visual fidelity on Colored MNIST and CelebA at zero extra inference cost.

**[Trajectory Replay: Continuous-Time Mixture Transport for Lifelong Generative Models](trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode.md)**

:   This paper introduces trajectory replay for continual learning of continuous-time generative models (flow matching and diffusion), regressing an updated velocity field directly against a frozen historical velocity at intermediate trajectory times rather than simulating full replay samples, proving it recovers the exact density-weighted mixture of probability paths and outperforming generative replay and diffusion distillation across class-incremental image generation and biological perturbation benchmarks.

**[UniBioTransfer: A Unified Framework for Multiple Biometrics Transfer](unibiotransfer_a_unified_framework_for_multiple_biometrics_transfer.md)**

:   UniBioTransfer is the first unified diffusion framework to handle face swapping, motion reenactment, hair transfer, and full-head transfer within a single model, combining swapping-based attribute corruption, a landmark-guided BioMoE layer, and two-stage SVD-rank training to surpass both unified and specialized baselines while adapting to fine-grained part and compositional transfers with under 20% data and 10% training cost.

**[VibeEdit: Image Editing with Canvas Instructions](vibeedit_image_editing_with_canvas_instructions.md)**

:   VibeEdit introduces a canvas-instruction interface that overlays spatial marks and optional short notes directly onto an image, adapting Qwen-Image-Edit with layer-decoupled conditioning, region-weighted SFT, and rubric-guided diffusion RL to achieve a 79.9% VLM rubric score and 32.8 dB outside-region PSNR on a 419-case multi-object benchmark without any separate text prompt.

**[WeAgent-MMGenEdit: A Full-Stack Recipe for Multimodal Agentic Image Generation and Editing](weagent-mmgenedit_a_full-stack_recipe_for_multimodal_agentic_image_generation_an.md)**

:   This paper introduces WeAgent-MMGenEdit, a full-stack recipe for multimodal knowledge-intensive image generation and editing combining a unified retrieve-verify-integrate-deliver runtime (WeAgent-Harness), a three-layer checklist data and evaluation pipeline, and two-sided SFT+RL post-training for both the agent policy and the image backend, enabling a 30B-total/3B-active policy to outperform similarly sized models and approach a 1T-parameter agent on WeBench-MMGenEdit (64.31/62.52 vs. 65.73/65.50).

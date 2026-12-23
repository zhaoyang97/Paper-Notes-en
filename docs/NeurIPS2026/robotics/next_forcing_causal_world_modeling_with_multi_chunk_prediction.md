---
title: >-
  [Paper Note] Next Forcing: Causal World Modeling with Multi-Chunk Prediction
description: >-
  [NeurIPS 2026][World Models] Next Forcing addresses myopic supervision and appearance shortcuts in autoregressive world models by introducing a causal chain of auxiliary multi-chunk prediction modules, achieving faster convergence, higher accuracy, and 2x parallel inference acceleration.
tags:
  - "NeurIPS 2026"
  - "world models"
  - "autoregressive video generation"
  - "multi-chunk prediction"
  - "embodied AI"
content_hash: f14c4fdc0a0e69b2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/next_forcing_causal_world_modeling_with_multi_chunk_prediction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/next_forcing_causal_world_modeling_with_multi_chunk_prediction/) for clean math rendering, diagrams, and cross-venue search.

# Next Forcing: Causal World Modeling with Multi-Chunk Prediction

**Conference**: NeurIPS 2026  
**arXiv**: [2606.11187](https://arxiv.org/abs/2606.11187)  
**Code**: [https://gangweix.github.io/next-forcing/](https://gangweix.github.io/next-forcing/)  
**Area**: Robotics  
**Keywords**: world models, autoregressive video generation, multi-chunk prediction, causal chain, embodied manipulation  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/next_forcing_causal_world_modeling_with_multi_chunk_prediction/](https://en.papernotes.org/NeurIPS2026/robotics/next_forcing_causal_world_modeling_with_multi_chunk_prediction/)  

## TL;DR

Addressing the myopic supervision and appearance shortcut in autoregressive world action models caused by extreme visual similarity between consecutive frames, Next Forcing introduces a multi-chunk prediction framework with chained auxiliary modules and multi-layer feature fusion, accelerating training convergence, elevating physical fidelity, and delivering a 2× inference speedup.

## Background & Motivation

World Action Models (WAMs) that unify autoregressive video generation and action decoding have emerged as a dominant paradigm in embodied robotics. By concurrently predicting future visual dynamics and conditioned action trajectories, WAMs allow robotic agents to anticipate environmental dynamics prior to task execution. The reigning training objective for these models is teacher-forced next-chunk denoising, where the network learns to denoise a noisy current chunk given clean, ground-truth historical frames.

However, conventional single-chunk prediction is inherently local, giving rise to an insidious "appearance shortcut." Because adjacent video chunks exhibit overwhelming visual similarity, the model can drive down the denoising loss merely by fitting a near-identity mapping from the preceding clean chunk to the current one, followed by minor residual adjustments. This shortcut absorbs the majority of the gradient signal, leaving minimal learning pressure on the backbone to capture the actual underlying long-range physical dynamics. We term this pathology myopic supervision. Its ramifications become disastrous at high frame rates: at 50 fps, the visual gap between consecutive chunks narrows to near zero, causing standard teacher forcing to suffer from agonizingly slow convergence and degraded final policy accuracy.

Inspired by multi-token prediction (MTP) in large language models, our core insight is that expanding the local single-chunk objective into a long-horizon multi-chunk prediction regime forces the network to learn true latent dynamics rather than relying on surface-level copying. **Core Idea: augment the causal world model with chained auxiliary multi-chunk prediction (MCP) modules fed by multi-layer fused backbone representations, providing dense multi-scale temporal supervision during training while unlocking parallel chunk generation for 2× inference acceleration.**

## Method

### Overall Architecture

Next Forcing is built upon a Mixture-of-Transformers (MoT) framework that decomposes joint prediction into a visual dynamics stream and an inverse dynamics action stream. During training, the main model denoises the noisy current video chunk $x_t^{(i)}$ via standard flow matching. Simultaneously, three lightweight auxiliary MCP modules are attached in parallel to predict future video chunks across multiple horizons (next1, next2, and next3).

Rather than acting as isolated branches, the three MCP modules form a causal chain across prediction depths, where the denoising representation from an earlier depth directly feeds as prior context into subsequent depths. Furthermore, to ensure that long-range temporal gradients penetrate deeply into the backbone, the MCP modules do not simply attach to the final layer; instead, they harvest intermediate hidden states across four layers of the 30-layer Transformer (layers 4, 12, 20, and 30) and compress them through a fusion MLP. At test time, the auxiliary MCP modules can either be discarded for zero-overhead deployment or retained to generate the next chunk in parallel with the current chunk, doubling autoregressive generation throughput.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Clean Past Video Chunks + Language Instruction"] --> B["Main Model Backbone (30-layer MoT)"]
    B --> C["Current Chunk Denoising Prediction<br/>Flow Matching v_theta"]
    B --> D["Multi-Layer Feature Fusion (Layers 4, 12, 20, 30)"]
    D --> E["Chained MCP Modules (Depths 1..3)"]
    E --> F["Independent Noise Injection & Shifted Timesteps (s_mcp > s_main)"]
    F --> G["Joint Multi-Chunk Supervision (Gradients to Intermediate Layers)"]
    E -.->|Inference Parallel Mode| H["Parallel 2-Chunk Output (2x Inference Speedup)"]
```

### Key Designs

**1. Temporal chunk shifting and biased noise scheduling: disrupting appearance shortcuts and routing gradients into the backbone**

To provide explicit future supervision, the framework constructs temporally shifted targets $x_0^{[k]}[i] = x_0[\min(i+k, F)]$ for each prediction depth $k \in \{1, 2, 3\}$, with rotary position embeddings (RoPE) updated accordingly to reflect the temporal offset. Each target is independently perturbed with Gaussian noise following the flow matching formulation: $x_{t_k}^{[k]} = (1-t_k)x_0^{[k]} + t_k \epsilon_k$. Crucially, the timestep sampling employs a shifted schedule: while the main model uses a timestep shift parameter $s_{\text{main}}=5$, the MCP modules are governed by a substantially higher shift $s_{\text{mcp}}=10$. This biases MCP training toward higher noise levels where the input chunk carries almost no discernible information about its clean target. Consequently, the lightweight auxiliary heads are forced to rely heavily on the representations supplied by the main model, effectively driving the multi-chunk supervision gradients directly into the backbone rather than allowing the auxiliary heads to absorb the loss by overfitting local features.

**2. Multi-layer intermediate feature fusion: propagating future dynamic gradients across all representation depths**

Standard auxiliary prediction heads typically tap only the final output layer of a backbone network, which limits gradient propagation and leaves early representational stages largely unaffected. Next Forcing extracts hidden states from layers 4, 12, 20, and 30 during the main model's forward pass. These hidden states encompass both the noisy current chunk tokens and clean historical tokens, capturing both transient denoising trajectories and global contextual semantics. The states are concatenated along the feature dimension and compressed via a two-layer MLP:

$$h_{\text{fuse}} = \text{MLP}([h_4; h_{12}; h_{20}; h_{30}]) \in \mathbb{R}^{B \times N \times d}$$

During backpropagation, flow matching gradients from future chunks propagate directly back to early, middle, and late layers of the backbone, compelling the main model to organize coarse geometric structures and fine-grained dynamics around long-term temporal evolution.

**3. Causal chain architecture across MCP depths with mask reuse: scalable multi-horizon reasoning**

The three MCP modules are arranged in a causal chain rather than isolated branches. For prediction depth $k$, the noisy future chunk is embedded via a shared patch embedding layer, concatenated with the preceding depth's output $h_{\text{prev}}^{[k-1]}$, and projected through a linear layer, with the base input given by $h_{\text{prev}}^{[0]} = h_{\text{fuse}}$:

$$z^{[k]} = W_k [h_{\text{prev}}^{[k-1]}; \text{Embed}(x_{t_k}^{[k]})]$$

This combined representation is passed through 3 lightweight Transformer blocks to predict the velocity field, simultaneously providing $h_{\text{prev}}^{[k]}$ for the next depth. This causal structure ensures that distant predictions (next2, next3) are conditioned upon near-future estimates (next1). Furthermore, all MCP modules reuse the exact same attention mask structure as the main model (noisy tokens causally attend to preceding clean tokens, noisy tokens self-attend within their chunk, clean tokens attend causally to clean tokens, and clean tokens never attend to noisy tokens). A single mask construction per step suffices for all depths, eliminating extra memory and attention routing overhead.

### Loss & Training

The overall objective combines the main model losses and the auxiliary MCP losses. The main model optimizes flow matching objectives for the video dynamics stream and the action stream:

$$\mathcal{L}_{\text{video}} = \mathbb{E}_{t, x_0, \epsilon} [\|v_\theta(x_t, t, c) - (\epsilon - x_0)\|^2]$$

$$\mathcal{L}_{\text{action}} = \mathbb{E}_{t, a_0, \epsilon} [\|v_\psi(a_t, t, c_a) - (\epsilon - a_0)\|^2]$$

Each MCP module optimizes flow matching against its shifted target, with padded boundary chunks masked out:

$$\mathcal{L}_k^{\text{MCP}} = \mathbb{E}_{t_k, x_0^{[k]}, \epsilon_k} [\|v_\theta^{[k]}(x_{t_k}^{[k]}, t_k, c) - (\epsilon_k - x_0^{[k]})\|^2]$$

The joint training objective is formulated as:

$$\mathcal{L} = \mathcal{L}_{\text{video}} + \mathcal{L}_{\text{action}} + \sum_{k=1}^3 w_k \cdot \mathcal{L}_k^{\text{MCP}}$$

where weights decay with prediction depth: $w_1 = 0.5$, $w_2 = 0.2$, and $w_3 = 0.1$. The frame count $M$ per chunk is sampled uniformly from $\{1, \dots, M_{\text{max}}\}$ ($M_{\text{max}}=4$) at each training step to impart temporal-scale invariance.

## Key Experimental Results

### Main Results

On the RoboTwin benchmark spanning 50 complex bimanual manipulation tasks, Next Forcing was evaluated under both Clean (deterministic initial configurations) and Random (randomized object poses and layouts) environments:

| Method | Type | Clean Success Rate (%) | Random Success Rate (%) |
|---|---|---|---|
| X-VLA | VLA | 72.9 | 72.8 |
| $\pi_0$ | VLA | 65.9 | 58.4 |
| $\pi_{0.5}$ | VLA | 82.7 | 76.8 |
| Motus | WAM | 88.7 | 87.0 |
| Being-H0.7 | WAM | 90.2 | 89.6 |
| Fast-WAM | WAM | 91.9 | 91.8 |
| LingBot-VA (Baseline) | WAM | 92.9 | 91.5 |
| **Next Forcing (Ours)** | **WAM** | **94.1** | **93.5** |

Under high frame rate conditions (50 fps), convergence advantages become striking: at step 5k, Next Forcing achieves 61.6% success on Random compared to LingBot-VA's 31.9%—a 29.7 point lead (93.1% relative improvement)—reaching full baseline accuracy 2.3× faster. At 50k steps, final accuracy converges to 91.8% / 90.5% (Clean / Random), outstripping LingBot-VA's 88.6% / 85.2%.

In addition, Next Forcing was evaluated on the PhyWorld benchmark for adherence to physical laws and on a general pretraining dataset of 3.5M video clips:

| Benchmark | Metric | LingBot-VA | Next Forcing (Ours) | Relative Improvement |
|---|---|---|---|---|
| PhyWorld (Out-of-Template OOT) | FVD ($\downarrow$) | 5.3 | **4.7** | -11.3% |
| PhyWorld (Out-of-Template OOT) | Abnormal Ratio ($\downarrow$) | 12% | **8%** | -33.3% |
| PhyWorld (In-Template IT) | FVD ($\downarrow$) | 3.5 | **3.2** | -8.6% |
| PhyWorld (In-Template IT) | Abnormal Ratio ($\downarrow$) | 3% | **2%** | -33.3% |
| General Video Pretraining (Test Set 1) | 50k-step FVD ($\downarrow$) | 225 | **94** | -58.2% |
| General Video Pretraining (Test Set 2) | 50k-step FVD ($\downarrow$) | 204 | **97** | -52.5% |

### Ablation Study

Ablations were conducted on the RoboTwin Clean subset trained for 20k steps across 16 GPUs:

| Configuration | Success Rate SR (%) | Note |
|---|---|---|
| Baseline (LingBot-VA, $s_{\text{main}}=5$) | 75.6 | Default baseline |
| Baseline w/o noisy history augmentation | 69.8 | Removing noisy history drops performance by 5.8% |
| Baseline ($s_{\text{main}}=1$) | 65.3 | Lower timestep shift harms performance |
| Baseline ($s_{\text{main}}=10$) | 78.4 | Modest gain from increased shift alone |
| **Baseline + MCP (Default)** | **85.8** | **+10.2% improvement over baseline** |
| w/o multi-layer fusion (last layer only) | 83.6 | Missing intermediate gradient propagation (-2.2%) |
| $s_{\text{mcp}}=5$ (same shift as main) | 83.2 | Weaker coupling between MCP and backbone (-2.6%) |
| w/o weight initialization from main model | 83.8 | Slower convergence without backbone weights (-2.0%) |
| MCP Transformer blocks = 1 | 86.5 | Lighter module forces backbone to carry more dynamics |
| MCP Transformer blocks = 5 | 85.0 | Overly heavy module absorbs supervision gradients |

When testing inference acceleration by retaining the Depth-1 MCP module to predict future chunks in parallel (MCP-accelerated 2×), success rates remain resilient: at 12 fps, Clean/Random success is 93.5% / 90.6%; at 50 fps, it reaches 92.2% / 91.3%, matching standard sequential inference (91.8% / 90.5%) while achieving an exact 2× throughput speedup.

### Key Findings

- **High-frequency regimes benefit most from MCP**: At 12 fps, inter-chunk visual changes are noticeable, so appearance shortcuts are moderate; at 50 fps, adjacent frames are virtually identical, enabling baseline models to cheat by copying the prior frame. MCP forces prediction across 2 to 3 future steps (tens to hundreds of milliseconds ahead), rendering the shortcut ineffective.
- **Lighter MCP heads yield better representations**: Truncating the MCP modules to 1 Transformer block achieved the highest task success rate (86.5%), confirming that auxiliary heads should serve purely as gradient conduits rather than self-contained models. Setting them to 3 blocks provides the optimal tradeoff between representation quality and parallel visual fidelity.
- **Multi-layer penetration is critical**: Bypassing intermediate layers and tapping only the final Transformer block reduced success to 83.6%, demonstrating that lower-level geometric representations and mid-level temporal features must be directly guided by long-range future signals.

## Highlights & Insights

- **Noise scheduling offset ($s_{\text{mcp}} > s_{\text{main}}$)**: Operating the auxiliary heads in an elevated noise regime deprives them of local input cues, compelling them to extract predictive signal from the backbone and channeling future gradients deep into the core model.
- **Dual utility in training and inference**: The MCP modules serve as rich supervision scaffolds during training that can be discarded with zero test-time cost, or seamlessly repurposed into speculative/parallel generation heads for a 2× inference speedup.
- **Orthogonal and domain-agnostic**: Modifying the prediction horizon rather than context conditioning (Self Forcing) or noise scheduling (Diffusion Forcing), Next Forcing is inherently composable, and its >50% FVD reduction on 3.5M general video clips demonstrates broad utility beyond robotics.

## Limitations & Future Work

- **Increased training footprint**: Retaining 3 auxiliary prediction heads introduces additional flow matching forward-backward passes and memory consumption during pretraining.
- **Parallel generation horizon capped at depth 1**: Current parallel inference deploys only the Depth-1 head to achieve a 2× speedup; error accumulation and visual drift currently prevent uncalibrated parallel decoding across deeper horizons (Depth-2 and Depth-3).

## Related Work & Insights

- **vs LingBot-VA / Single-chunk Teacher Forcing**: Conventional models denoise only the immediately adjacent chunk, frequently degenerating into local identity copying at high frame rates. Next Forcing introduces multi-chunk causal prediction to cultivate trajectory-level physical comprehension.
- **vs Diffusion Forcing / Self Forcing**: Diffusion Forcing independent frame-noise schedules address exposure bias, and Self Forcing aligns train-test distributions via rollout histories. Both address *what context to feed*, whereas Next Forcing governs *what targets to supervise*, making them fully complementary.
- **vs Multi-Token Prediction (MTP) in LLMs**: While MTP operates in discrete token spaces via cross-entropy loss, Next Forcing formulates multi-horizon prediction for continuous video latents under iterative flow matching with causal chaining and multi-layer feature fusion.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Successfully adapts multi-token prediction to continuous flow matching world models with biased noise scheduling and chained auxiliary heads.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across 50 RoboTwin tasks, 50 fps convergence tracking, PhyWorld physics compliance, and 3.5M general video pretraining.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp exposition of appearance shortcuts and myopic supervision, supported by targeted ablations.
- Value: ⭐⭐⭐⭐⭐ Offers a practical, drop-in training paradigm that accelerates convergence, boosts policy accuracy, and cuts inference latency in half.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Language-Conditioned World Modeling for Visual Navigation](language-conditioned_world_modeling_for_visual_navigation.md)
- [\[NeurIPS 2026\] Masked Visual Actions for Unified World Modeling](masked_visual_actions_for_unified_world_modeling.md)
- [\[ECCV 2026\] MuSix: Multi-scale Mixture of World Models for Embodied Agents in Evolving Environments](https://en.papernotes.org/ECCV2026/robotics/empathic_robots_exploring_the_role_of-empathy_in_vision-language_action_models/)
- [\[NeurIPS 2026\] UniT: Toward a Unified Physical Language for Human-to-Humanoid Policy Learning and World Modeling](unit_toward_a_unified_physical_language_for_human-to-humanoid_policy_learning_an.md)
- [\[NeurIPS 2026\] EgoTac: In-the-wild Tactile Prediction from Egocentric Vision](egotac_in_the_wild_tactile_prediction_from_egocentric_vision.md)

</div>

<!-- RELATED:END -->

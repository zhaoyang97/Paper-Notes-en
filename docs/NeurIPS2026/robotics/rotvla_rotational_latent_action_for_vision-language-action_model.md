---
title: >-
  [Paper Note] RotVLA: Rotational Latent Action for Vision-Language-Action Model
description: >-
  [NeurIPS 2026][Robotics][Vision-Language-Action model] RotVLA introduces a continuous $\mathrm{SO}(n)$ rotational latent action representation trained with a triplet temporal compositionality objective, which acts as a high-level latent planner within a unified flow-matching action expert to achieve state-of-the-art results on LIBERO, RoboTwin2.0, and real-world manipulation with only 1.7B parameters.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Vision-Language-Action model"
  - "Latent Action Model"
  - "continuous rotation group"
  - "flow matching"
  - "robotic manipulation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/rotvla_rotational_latent_action_for_vision-language-action_model/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/rotvla_rotational_latent_action_for_vision-language-action_model/) for clean math rendering, diagrams, and cross-venue search.

# RotVLA: Rotational Latent Action for Vision-Language-Action Model

**Conference**: NeurIPS 2026  
**arXiv**: [2605.13403](https://arxiv.org/abs/2605.13403)  
**OpenReview**: [https://openreview.net/forum?id=VcnKuCNmo3](https://openreview.net/forum?id=VcnKuCNmo3)  
**Code**: [https://qiweili00.github.io/rotvla-page/](https://qiweili00.github.io/rotvla-page/)  
**Area**: Robotics & Embodied AI  
**Keywords**: Vision-Language-Action model, Latent Action Model, continuous rotation group, flow matching, robotic manipulation  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/rotvla_rotational_latent_action_for_vision-language-action_model/](https://en.papernotes.org/NeurIPS2026/robotics/rotvla_rotational_latent_action_for_vision-language-action_model/)  

## TL;DR
RotVLA introduces a continuous $\mathrm{SO}(n)$ rotational latent action representation trained with a triplet temporal compositionality objective, which acts as a high-level latent planner within a unified flow-matching action expert to achieve state-of-the-art results on LIBERO, RoboTwin2.0, and real-world manipulation with only 1.7B parameters.

## Background & Motivation
Vision-Language-Action (VLA) models pretrained on large-scale robot-related datasets have shown strong promise for generalist robot manipulation. However, VLA pretraining faces a critical bottleneck: cross-embodiment robot data and unlabeled human videos are inherently heterogeneous, exhibiting vast disparities in visual camera setups, mechanical embodiments, and low-level action spaces. To bridge these gaps, Latent Action Models (LAMs) have emerged to learn a unified, embodiment-agnostic action space by encoding transitions between consecutive visual observations.

Despite their potential, prevailing LAM architectures rely on discrete vector quantization (such as VQ-VAE) to discretize latent actions into discrete tokens compatible with auto-regressive next-token prediction. This paradigm introduces three severe failure modes: first, supervising latent actions via simple single-frame reconstruction easily triggers representation collapse, where the encoder degenerates into a trivial shortcut that merely encodes the static appearance of the future frame rather than genuine motion dynamics; second, physical manipulation is continuous and smooth by nature, making hard discrete quantization overly restrictive in representational capacity; third, discrete token spaces lack geometric structure and physical scale, preventing any mathematically sound compositional reasoning over sequential actions.

To address these fundamental limitations, this work liberates latent actions from discrete tokenization by formulating them as continuous elements on the $n$-dimensional special orthogonal rotation group $\mathrm{SO}(n)$. Thanks to the closure property of Lie groups, sequential action composition can be modeled as matrix multiplication. **Core idea: model latent actions as continuous elements of the rotation group $\mathrm{SO}(n)$ trained under a triplet temporal compositionality objective that penalizes static appearance shortcuts, and integrate them as high-level latent planners within a unified flow-matching action expert that guides downstream robot control.**

## Method

### Overall Architecture
RotVLA is structured into three consecutive training stages: Stage I trains a continuous rotational latent action model (LAM) with an inverse dynamics encoder $\mathcal{E}$ (DINOv2 + spatial-temporal Transformer) and a forward dynamics decoder $\mathcal{D}$ using a triplet frame learning framework; Stage II conducts large-scale VLA pretraining on cross-embodiment robot and human video datasets, training an InternVL3.5-1B backbone and a Diffusion Transformer (DiT) action head via a flow-matching objective to predict continuous latent actions; Stage III finetunes the model on downstream manipulation tasks by unifying latent planning and low-level control into a single flow-matching action expert equipped with structured causal attention.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Consecutive three-frame visual inputs<br/>(It, It+1, It+2)"] --> B["Continuous rotational latent action representation<br/>SoftVQ + SVD projection to SO(n)"]
    B --> C["Triplet dynamic composition learning<br/>Single-step + composite reconstruction losses"]
    C --> D["Flow-matching latent action pretraining<br/>InternVL3.5-1B + DiT action head"]
    D --> E["Unified flow-matching planning and control expert<br/>Jointly denoising high-level plan & low-level control"]
    E --> F["Downstream real/simulation robot manipulation<br/>abs EEF trajectory execution"]
```

### Key Designs

**1. Continuous rotational latent action representation: endowing quantitative geometry and temporal compositionality**

Standard LAMs apply discrete vector quantization to extract latent codes, creating artificial boundaries and preventing continuous geometric reasoning. RotVLA first adopts SoftVQ to soften the posterior categorical distribution over codebook codewords, preserving continuous gradients while keeping codebook compactness:

$$z = q_\phi(z \mid x) \mathcal{C}, \quad q_\phi(z \mid x) = \mathrm{Softmax}\left(-\frac{\|z - \mathcal{C}\|_2}{\tau}\right)$$

To ground the continuous latent space with rigorous algebraic and physical structure, the encoder predicts an unconstrained matrix $M \in \mathbb{R}^{n \times n}$, which is subsequently mapped to the closest rotation matrix in Frobenius norm via an SVD-based orthogonal projection operator $\mathrm{Proj}(\cdot)$:

$$\mathrm{Proj}(M) = U \operatorname{diag}\big(1, 1, \dots, \det(UV^\top)\big) V^\top, \quad \text{where } M = U \Sigma V^\top$$

By restricting the latent space to $\mathrm{SO}(n)$, the representation inherently satisfies orthogonality and unit determinant constraints. More importantly, sequential action composition directly corresponds to matrix multiplication in the Lie group, perfectly matching the compositionality of real-world physical motions.

**2. Triplet dynamic composition learning: breaking static appearance shortcuts via temporal consistency**

Conventional LAMs trained only on two consecutive frames $\hat{I}_{t+1} = \mathcal{D}(I_t, z_{t \to t+1})$ frequently collapse into trivial auto-encoders that pack the target frame's texture into latent variables. To enforce genuine motion understanding, RotVLA proposes a triplet frame training objective over three consecutive frames $(I_t, I_{t+1}, I_{t+2})$ sampled with interval $k$. Given individual step transitions $z_{t \to t+1} = \mathcal{F}(I_t, I_{t+1})$ and $z_{t+1 \to t+2} = \mathcal{F}(I_{t+1}, I_{t+2})$, the framework first eliminates gauge ambiguity by calibrating an identity anchor $z_{\mathcal{I}} = \mathrm{Proj}(\mathbb{E}(\mathcal{F}(I_t, I_t)))$ from identical frame pairs. The two-step composed latent action is calculated as:

$$z_{t \to t+2}^{\mathrm{comp}} = z_{t+1 \to t+2} \cdot z_{\mathcal{I}}^{-1} \cdot z_{t \to t+1}$$

The decoder $\mathcal{D}$ then reconstructs the third frame directly from the initial frame and the composed latent action, $\hat{I}_{t+2}^{\mathrm{comp}} = \mathcal{D}(I_t, z_{t \to t+2}^{\mathrm{comp}})$, penalized by $\mathcal{L}_{\mathrm{comp}} = \|\hat{I}_{t+2}^{\mathrm{comp}} - I_{t+2}\|_2^2$. If the latent action lazily memorized frame appearances, multiplying two matrices would produce a degraded or distorted visual prediction; only when the latent actions genuinely encode relative physical motion dynamics can their matrix multiplication accurately reconstruct the two-step future observation.

**3. Unified flow-matching planning and control expert: causal guidance from latent plan to robot control**

After pretraining, RotVLA captures rich embodiment-agnostic action semantics. For downstream deployment, the action head is extended into a unified 24-layer Diffusion Transformer (DiT) that jointly predicts continuous latent actions $z \in \mathrm{SO}(n)$ (acting as a high-level latent planner) and embodiment-specific robot action chunks $a \in \mathbb{R}^{N \times d}$ (in absolute end-effector pose with continuous Rotate6D orientations). A unified flow-matching objective supervises the joint variable $x = (a, z_{t \to t+1})$:

$$\mathcal{L}_{\mathrm{LA\text{-}RA}}^{\mathrm{FM}} = \mathbb{E}_{\tau, x, x_0}\left[\left\|v_\theta(x_\tau, \tau, h) - (x - x_0)\right\|_2^2\right]$$

Crucially, an asymmetric causal attention mask is enforced across tokens: latent action tokens attend exclusively to multimodal vision-language tokens $h$, preserving abstract planning semantics learned during pretraining without contamination from low-level control signals; in contrast, robot control action tokens cross-attend to both multimodal tokens and latent action tokens. This structured design turns latent actions into a causal planner that establishes high-level trajectory intent before conditioning concrete robot controller commands.

### Loss & Training
The framework executes across three distinct training phases:
- **Stage I (LAM Pretraining)**: Trained for 200k steps with batch size 256 over 1700+ hours of data (Open X-Embodiment, AGIBOT-beta, RoboMIND, RoboCOIN, and Ego4D) using the combined triplet objective:
$$\mathcal{L}_{\mathrm{triplet}} = \mathcal{L}_{\mathrm{single}} + \mathcal{L}_{\mathrm{comp}} + \mathcal{L}_{\mathrm{soft}}$$
where $\mathcal{L}_{\mathrm{single}} = \|\hat{I}_{t+1}-I_{t+1}\|_2^2 + \|\hat{I}_{t+2}-I_{t+2}\|_2^2$, and $\mathcal{L}_{\mathrm{soft}}$ is the KL divergence loss regularizing the SoftVQ codebook.
- **Stage II (RotVLA Pretraining)**: Freezes the Stage I LAM encoder, extracting $\mathrm{SO}(n)$ latent actions to supervise InternVL3.5-1B and the DiT action expert. Trained for 200k steps using flow matching $\mathcal{L}_{\mathrm{LA}}^{\mathrm{FM}}$ with AdamW (learning rate $1.0 \times 10^{-4}$); the action expert warms up for the first 5k steps with the VLM frozen, followed by a reduced learning rate on the VLM to prevent catastrophic forgetting.
- **Stage III (Downstream Finetuning)**: Finetuned jointly on target tasks (80k steps for LIBERO, 120k steps for RoboTwin2.0, 40k steps for real-world tasks) using $\mathcal{L}_{\mathrm{LA\text{-}RA}}^{\mathrm{FM}}$ with batch size 128.

## Key Experimental Results

### Main Results
RotVLA is benchmarked on the single-arm LIBERO manipulation suite (40 tasks across Spatial, Object, Goal, and Long sub-suites) and the bimanual RoboTwin2.0 benchmark (50 dual-arm manipulation tasks under clean and randomized settings) against leading VLA baselines:

| Methods | Size | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-Long | LIBERO-Avg. | RoboTwin2.0-Clean | RoboTwin2.0-Rand. |
|---|---|---|---|---|---|---|---|---|
| OpenVLA | 7B | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 | - | - |
| OpenVLA-OFT | 7B | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 | - | - |
| $\pi_0$ | 3B | 96.8 | 98.8 | 95.8 | 85.2 | 94.2 | - | - |
| $\pi_{0.5}$ | 3B | 96.8 | 98.8 | 95.8 | 85.2 | 94.1 | 82.7 | 76.8 |
| GR00T-N1.6 | 3B | 97.7 | 98.5 | 97.5 | 94.4 | 97.0 | - | - |
| UniVLA | 9B | 95.4 | 98.8 | 93.6 | 94.0 | 95.4 | - | - |
| villa-X | 3B | 97.5 | 97.0 | 91.5 | 74.5 | 90.1 | - | - |
| X-VLA | 0.9B | 98.2 | 98.6 | 97.6 | 97.8 | 98.1 | 72.8 | 72.8 |
| StarVLA | 4B | 97.8 | 98.6 | 96.2 | 93.8 | 96.6 | 88.2 | 88.3 |
| Motus | 8B | - | - | - | 97.8 | - | 88.7 | 87.0 |
| **RotVLA (Ours)** | **1.7B** | **98.2** | **99.6** | **98.4** | **96.4** | **98.2** | **89.6** | **88.5** |

### Ablation Study
Systematic ablations on key components are conducted on the LIBERO benchmark (Table 4):

| Config | Spatial | Object | Goal | Long | Avg. | Note |
|---|---|---|---|---|---|---|
| **RotVLA (Full model)** | **98.2** | **99.6** | **98.4** | **96.4** | **98.2** | full model ($n=16$, with $\mathrm{SO}(n)$ + triplet + planner) |
| w/o. Pretrain | 94.8 | 97.8 | 94.2 | 89.8 | 94.2 | -4.0% without latent action pretraining |
| w/o. Planner | 96.0 | 99.6 | 97.2 | 93.2 | 96.5 | dropping latent planner harms long-horizon tasks (-3.2% on Long) |
| $n = 8$ | 97.2 | 99.4 | 98.2 | 94.4 | 97.3 | smaller dimension constrains dynamic expressiveness |
| $n = 32$ | 98.2 | 99.6 | 97.4 | 94.0 | 97.3 | larger dimension increases optimization difficulty |
| Discrete | 95.4 | 99.4 | 96.6 | 89.6 | 95.3 | discrete quantization severely limits long-horizon capacity |
| Cont. | 96.6 | 99.4 | 97.2 | 93.6 | 96.7 | continuous unconstrained space improves 1.4% over discrete |
| Cont. $\mathrm{SO}(n)$ (w/o triplet) | 97.0 | 99.2 | 97.6 | 94.2 | 97.0 | structural constraint alone brings marginal gain (+0.3%) |

In testing whether dynamics representations degenerate into appearance encoding (Table 2), both the reconstruction-only baseline and our triplet framework achieve comparable immediate reconstruction errors $\mathrm{MSE}(\hat{I}_{t+1}, I_{t+1})$ (0.0029 vs 0.0030). However, when applying the learned latent action onto $I_{t+1}$ to infer an imagined next frame $\hat{I}_{t+2}'$, the reconstruction-only model yields a tiny difference $\Delta = \mathrm{MSE}(\hat{I}_{t+2}', I_{t+1}) = 0.0037$ (indicating that the latent action collapsed into static frame copying). In contrast, RotVLA achieves $\Delta = 0.0078$ (+110.8%), demonstrating that it captures true motion dynamics.

### Key Findings
- **Triplet composition is essential to prevent LAM collapse**: Ablations show that adding $\mathrm{SO}(n)$ rotation constraints without triplet composition brings only a marginal gain of 0.3% (96.7% to 97.0%), whereas adding the composed supervision $\mathcal{L}_{\mathrm{comp}}$ yields an extra 1.2% jump to 98.2%, proving that algebraic composition consistency successfully prevents representation shortcutting.
- **Latent planning stabilizes long-horizon and out-of-distribution control**: Removing the latent planner causes a 3.2% drop on LIBERO-Long. On real-world ARX R5 bimanual cup stacking and under visual domain shifts (novel patterned backgrounds and visual distractors), the latent planner effectively abstracts high-level motion semantics away from distracting visual textures, significantly outperforming $\pi_{0.5}$.
- **Exceptional cross-domain and zero-shot transferability**: On the LARY linear probing benchmark, RotVLA cuts low-level regression MSE down to 0.20 (compared to 0.87 for UniVLA) and raises high-level action classification accuracy to 70.98% (vs 18.82% for UniVLA). A latent action representing "moving right" extracted from human Ego4D video transfers zero-shot to diverse robotic hardware like Tian Qin and UR5.

## Highlights & Insights
- **Lie group algebra meets action compositionality**: Framing continuous action transitions as elements of $\mathrm{SO}(n)$ elegantly maps temporal action concatenation to matrix multiplication, avoiding ad-hoc heuristics and providing mathematically rigorous compositionality.
- **Unified flow-matching with asymmetric causal attention**: Integrating high-level latent planning and low-level robot control into a single DiT head with causal masking achieves "plan first, act second" hierarchical reasoning in a single diffusion inference pass.
- **Superior efficiency over massive models**: With only 1.7B total parameters and ~1700 hours of training data, RotVLA outperforms 7B-9B models like OpenVLA and UniVLA across diverse benchmarks while operating at a real-time inference latency of 79ms.

## Limitations & Future Work
- **Author-admitted limitations**: The model scale is moderate at 1.7B parameters, and the LAM providing supervision contains only 290M parameters; scaling up both architectures remains unexplored. Furthermore, human video data currently accounts for only 4.37% of the dataset; pretraining primarily or entirely on web-scale human videos is an open direction.
- **Implicit task geometry**: Latent action matrices currently reside in an abstract $n \times n$ manifold without explicit coordinate alignment to task frames (such as object or camera frames), making trajectory debugging reliant on visual decoder reconstructions.
- **Promising extensions**: Extending the Lie group formulation from $\mathrm{SO}(n)$ to special Euclidean groups like $\mathrm{SE}(3)$ or affine manifolds, and incorporating tactile and force sensing into the latent action stream.

## Related Work & Insights
- **vs UniVLA / LAPA**: Traditional LAMs employ discrete VQ-VAE tokens, suffering from representation collapse and limited continuous expressiveness. RotVLA utilizes continuous $\mathrm{SO}(n)$ latent actions and triplet composition, reducing downstream linear probing regression error from 0.87 to 0.20.
- **vs OpenVLA / OpenVLA-OFT**: Standard VLA methods directly predict discretized action tokens or regress continuous vectors without leveraging pretraining on unlabeled human videos. RotVLA leverages a unified flow-matching expert with high-level latent planning, exhibiting smoother trajectories and greater resilience on long-horizon bimanual tasks.
- **vs $\pi_0$ / $\pi_{0.5}$**: While $\pi_0$ uses flow matching for single-level robot control, RotVLA unifies high-level latent planning with low-level execution in a shared flow-matching head, achieving a 79ms per-step inference speed while significantly reducing failure rates on complex dual-arm tasks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers continuous Lie group $\mathrm{SO}(n)$ latent actions and triplet dynamic composition learning]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across LIBERO, 50-task RoboTwin2.0, LARY linear probing, and real-world dual-arm manipulation with deep ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical derivations, tightly articulated motivation, and well-structured empirical analyses]
- Value: ⭐⭐⭐⭐⭐ [Provides a scalable, collapse-free foundation paradigm for cross-embodiment robot pretraining and human video utilization]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Continually Evolving Skill Knowledge in Vision Language Action Model](continually_evolving_skill_knowledge_in_vision_language_action_model.md)
- [\[ICLR 2026\] Vlaser: Vision-Language-Action Model with Synergistic Embodied Reasoning](../../ICLR2026/robotics/vlaser_vision-language-action_model_with_synergistic_embodied_reasoning.md)
- [\[NeurIPS 2026\] DynamicVLA: A Vision-Language-Action Model for Dynamic Object Manipulation](dynamicvla_a_vision_language_action_model_for_dynamic_object_manipulation.md)
- [\[NeurIPS 2026\] Learning Visual Feature-Based World Models via Residual Latent Action](learning_visual_feature_based_world_models_via_residual_latent_action.md)
- [\[NeurIPS 2026\] CofactVLA: Deconfounding Vision-Language-Action Models via Counterfactual Interventions](https://en.papernotes.org/NeurIPS2026/robotics/cofactvla_deconfounding_vision_language_action_models_via_counterfactual_interve/)

</div>

<!-- RELATED:END -->

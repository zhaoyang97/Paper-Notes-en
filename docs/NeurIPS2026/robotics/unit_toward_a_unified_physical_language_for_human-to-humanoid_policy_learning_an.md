---
title: >-
  [Paper Note] UniT: Toward a Unified Physical Language for Human-to-Humanoid Policy Learning and World Modeling
description: >-
  [NeurIPS 2026][Others][Latent Action Representation] Proposes UniT, a visual-anchored tri-branch cross-reconstruction latent action tokenizer mapping heterogeneous human and humanoid motions into a shared discrete physical intent space for generalizable VLA policies and controllable world modeling.
tags:
  - NeurIPS 2026
  - Others
  - Robotics & Embodied AI
  - Humanoid Robot
  - Latent Action Representation
  - World Model
date: 2026-10-30
content_hash: 7a82b94c3e10df2a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/unit_toward_a_unified_physical_language_for_human-to-humanoid_policy_learning_an/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/unit_toward_a_unified_physical_language_for_human-to-humanoid_policy_learning_an/) for clean math rendering, diagrams, and cross-venue search.

# UniT: Toward a Unified Physical Language for Human-to-Humanoid Policy Learning and World Modeling

**Conference**: NeurIPS 2026  
**arXiv**: [2604.19734](https://arxiv.org/abs/2604.19734)  
**Paper**: [https://arxiv.org/abs/2604.19734](https://arxiv.org/abs/2604.19734)  
**Code**: [https://xpeng-robotics.github.io/unit/](https://xpeng-robotics.github.io/unit/)  
**Area**: Others  
**Keywords**: Embodied AI, Humanoid Robot, Latent Action Representation, Cross-Embodiment Transfer, World Model  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/unit_toward_a_unified_physical_language_for_human-to-humanoid_policy_learning_an/](https://en.papernotes.org/NeurIPS2026/robotics/unit_toward_a_unified_physical_language_for_human-to-humanoid_policy_learning_an/)  

## TL;DR
UniT introduces a visually anchored, tri-branch cross-reconstruction latent action tokenizer that projects heterogeneous human and humanoid movements into a shared discrete physical intent space, powering state-of-the-art VLA policy generalization, zero-shot task transfer, and cross-embodiment world model control.

## Background & Motivation
Scaling foundation models for humanoid robots is fundamentally bottlenecked by the extreme scarcity of high-quality real-robot teleoperation data. In contrast, massive first-person human interaction data (such as EgoDex) acquired via low-cost capture provides an abundant and highly scalable alternative rich in physical interaction priors. However, humans and humanoid robots exhibit intrinsic discrepancies in structural kinematics, degrees of freedom (DoF), and control dynamics, creating a formidable cross-embodiment chasm. Traditional motion retargeting pipelines rely heavily on hand-crafted inverse kinematics (IK) solvers tailored to specific morphologies—a process that is labor-intensive, unscalable, and often results in physical inconsistencies with visual observations. Furthermore, directly co-training policies end-to-end on mixed-embodiment data often leads the model to exploit embodiment-specific shortcuts, resulting in severe representational collapse rather than shared understanding.

To bypass the fragility of explicit retargeting, recent latent action frameworks seek a unified interface in latent space, yet they face an inevitable trade-off. Action-only methods rely exclusively on proprioceptive trajectory reconstruction without visual grounding, suffering severe performance drops when facing cross-embodiment kinematic distribution shifts. Vision-only methods infer latent actions directly from raw video frames, bypassing kinematic mismatches but becoming heavily entangled with low-level visual confounders such as lighting, textures, and backgrounds, while underexploiting the fine-grained structural priors in human motion data. Meanwhile, naive vision-action concatenation or unidirectional translation architectures fail to enforce deep mutual alignment, leaving the shared physical intent vocabulary disconnected.

This paper breaks the impasse by leveraging a fundamental physical principle: although human and humanoid kinematics differ in structural DoFs and harbor embodiment-specific noise, the physical outcomes of their manipulation intents manifest as identical visual transitions in the physical world. Therefore, visual observations serve as an ideal universal anchor across disparate embodiments. **Core idea: build a visually anchored, tri-branch (vision-action-fusion) cross-reconstruction latent action tokenizer (UniT) where actions predict future visual transitions to ground kinematics in physical outcomes while vision reconstructs low-level actions to filter appearance confounders, distilling a shared discrete vocabulary of embodiment-agnostic physical intents.**

## Method

### Overall Architecture
UniT projects heterogeneous human demonstrations and humanoid teleoperation sequences into a shared discrete latent action space, establishing a universal physical language that underpins both policy learning (VLA-UniT) and dynamics world modeling (WM-UniT). At the input stage, given consecutive observation pairs $(o_t, o_{t+k})$, current proprioceptive state $s_t$, and action chunk $a_{t:t+k}$, UniT employs parallel vision, action, and cross-modal fusion encoders to extract representations, which are mapped into a unified discrete intent space via a shared Residual Quantization (RQ-VAE) codebook. Subsequently, a shared visual forward dynamics decoder and embodiment-specific action decoders enforce bidirectional cross-reconstruction across all branches. In downstream tasks, VLA-UniT uses fusion-branch discrete tokens as prediction targets to guide vision-language-action context alignment while a lightweight flow matching expert generates continuous actions; WM-UniT leverages continuous pre-quantization action features as universal control conditions for video diffusion models, enabling cross-embodiment simulation and rollout.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Data<br/>Observation Pairs (o_t, o_t+k) + Action Chunk a_t:t+k + State s_t"] --> B["Visually Anchored Tri-Branch Encoding & Cross-Recon Alignment<br/>Vision Ev / Action Ea / Fusion Em Encoders"]
    B --> C["Shared Residual Discrete Quantization (RQ-VAE)<br/>Hierarchical Quantization into Unified Space C"]
    C --> D["Bidirectional Cross-Modal Reconstruction Verification<br/>Dv Predicts Visual Transitions + Da Decodes Actions"]
    D --> E["Unified Physical Language Tokens / Latent Action Rep."]
    E --> F["VLA-UniT Intent-Decoupled Policy Learning<br/>Qwen2.5-VL Discrete Prediction + Flow Matching Execution"]
    E --> G["WM-UniT Unified Action-Conditioned World Modeling<br/>Cosmos Video Diffusion + Cross-Embodiment Rollout"]
```

### Key Designs

**1. Visually Anchored Tri-Branch Encoding and Cross-Reconstruction: Grounding Heterogeneous Motions in Physical Outcomes**  
To align disparate kinematics while purging appearance confounders, UniT designs three parallel transformer encoder branches. The visual branch $E_v$ acts as an inverse dynamics model (IDM) processing frozen DINOv2 feature pairs $(f_t, f_{t+k})$ to extract environment state transitions; the action branch $E_a$ projects padded embodiment-specific states $s_t$ and action chunks $a_{t:t+k}$ through dedicated MLPs; and the fusion branch $E_m$ integrates both modalities to capture complementary cross-modal structures. The core mechanism is a symmetric bidirectional cross-reconstruction constraint: every quantized token $\hat{z}_i$ ($i \in \{v, a, m\}$) must be independently decoded by both a shared visual forward dynamics decoder $D_v$ and an embodiment-specific action decoder $D_a$:
$$
\hat{f}_{t+k}^{(i)} = D_v(\hat{z}_i, f_t), \qquad \hat{a}_{t:t+k}^{(i)} = D_a(\hat{z}_i, s_t)
$$
This bidirectional constraint operationalizes visual anchoring: forcing kinematic tokens to predict visual evolution grounds disparate joint trajectories in real-world physical consequences, filtering unobservable embodiment noise; conversely, forcing visual tokens to reconstruct motor actions strips away lighting, background textures, and appearance confounders. Only the embodiment-agnostic physical intent surviving the information bottleneck is retained.

**2. Shared Residual Discrete Quantization (RQ-VAE): Hierarchical Coarse-to-Fine Intent Discretization**  
To form a compact, robust physical vocabulary, continuous latents across all branches are quantized using a shared codebook $\mathcal{C}$ via Residual Quantization:
$$
\hat{z}_i = \operatorname{RQ}(z_i; \mathcal{C}), \quad i \in \{v, a, m\}
$$
Residual quantization naturally disentangles coarse and fine temporal structures: shallow codebook levels capture high-level manipulation goals (e.g., reaching, grasping, pouring), while deeper levels encode fine-grained wrist rotations and trajectory adjustments. Furthermore, this visual-anchoring discrete bottleneck acts as a powerful trajectory denoiser. When in-the-wild human motion data suffers from high-frequency mocap sensor jitter, ungrounded kinematic perturbations are purged during codebook mapping, reconstructing clean, kinematically executable trajectories for humanoid control.

**3. VLA-UniT Intent-Decoupled Policy Learning: Synergy Between Discrete Intent Prediction and Continuous Flow Matching**  
Standard VLA models regress high-dimensional heterogeneous actions directly, resulting in severe optimization conflict during cross-embodiment co-training. VLA-UniT adopts Qwen2.5-VL as its backbone, decomposing policy learning into discrete intent inference and continuous execution. Learnable query vectors $q_t$ appended to the VLM sequence predict discrete UniT fusion tokens $c_t$ via classification; simultaneously, a lightweight flow-matching action expert conditioned on VLM top-layer context features $x_t$ generates continuous multi-joint controls (head, waist, wrist, and dexterous hands) via velocity field regression:
$$
\mathcal{L}_{\text{fm}} = \mathbb{E}_{\tau, \epsilon}\left[\left\|V_\theta(A_t^\tau \mid x_t, \mathrm{Enc}(o_t), \tau) - (A_t - \epsilon)\right\|_2^2\right]
$$
Because predicting UniT tokens acts as an intent-level pull, VLM internal representations converge onto a shared human-humanoid manifold, allowing the single policy network to directly ingest human interaction experience and achieve zero-shot task transfer without manual retargeting.

**4. WM-UniT Unified Action-Conditioned World Modeling: Cross-Embodiment Controllable Video Generation**  
Conventional action-conditioned video world models are restricted to robot-specific raw action inputs. WM-UniT builds upon Cosmos Predict 2.5, replacing raw control vectors with UniT continuous action-branch features $\tilde{z}_t^a = E_a(s_t, a_{t:t+k})$. Because the action encoder is already visually anchored during UniT pre-training, these features provide an embodiment-agnostic control signal imbued with physical transition dynamics. Injected via cross-attention into the diffusion backbone, the model faithfully simulates future humanoid manipulation videos from human action inputs, supporting autoregressive rollouts and bidirectional cross-embodiment dynamics transfer.

### Loss & Training
The UniT tokenizer is trained end-to-end by minimizing the combined cross-reconstruction and quantization loss:
$$
\mathcal{L} = \sum_{i \in \{v, a, m\}} \left[\lambda_v \mathcal{L}_{\text{cos}}(\hat{f}_{t+k}^{(i)}, f_{t+k}) + \lambda_a \mathcal{L}_{\text{act}}(\hat{a}_{t:t+k}^{(i)}, a_{t:t+k})\right] + \mathcal{L}_{\text{RQ}}
$$
where $\mathcal{L}_{\text{cos}}$ measures cosine similarity against target DINOv2 features, $\mathcal{L}_{\text{act}}$ computes action reconstruction loss, and $\mathcal{L}_{\text{RQ}}$ enforces codebook commitment.
Downstream, VLA-UniT is trained with the joint objective $\mathcal{L}_{\text{VLA}} = \mathcal{L}_{\text{token}} + \lambda_{\text{fm}} \mathcal{L}_{\text{fm}}$, while WM-UniT optimizes the flow-matching objective $\mathcal{L}_{\text{WM}}$ in the latent video space.

## Key Experimental Results

### Main Results
Experiments were conducted on the RoboCasa GR1 humanoid simulation benchmark (24 tasks: 18 pick-and-place, 6 articulated objects), the real-world IRON-R01-1.11 humanoid (50 DoF full-body control), and DROID / EgoDex datasets.

**Table 1: Policy Success Rate on RoboCasa GR1 Simulation (Full Data: 24,000 Trajectories)**

| Method | Pick & Place | Articulated Tasks | Overall Success Rate |
| :--- | :---: | :---: | :---: |
| Diffusion Policy | 42.1% | 38.6% | 41.2% |
| UWM | 53.4% | 48.2% | 52.1% |
| $\pi$-Qwen3 | 53.1% | 47.9% | 51.8% |
| FAST-Qwen3 | 50.8% | 45.6% | 49.5% |
| OFT-Qwen3 | 54.5% | 49.3% | 53.2% |
| GR00T-Qwen2.5 (Architecture Baseline) | 48.9% | 44.5% | 47.8% |
| FLARE (Prior SOTA) | 56.2% | 51.4% | 55.0% |
| **VLA-UniT (Ours)** | **67.3%** | **64.7%** | **66.7%** |

*Note: VLA-UniT achieves a +11.7% absolute gain over the previous SOTA (FLARE) and an 18.9% gain over the un-tokenized GR00T baseline.*

**Table 2: Real-World Humanoid Manipulation on IRON-R01-1.11 (50-DoF) Across OOD Axes (%)**

| Evaluation Scenario | GR00T Baseline | VLA-UniT (Robot Only) | VLA-UniT (Co-Trained Human+Robot) | Gain (Co-Trained vs Baseline) |
| :--- | :---: | :---: | :---: | :---: |
| **In-Domain Pick & Place** | 30.0% | 70.0% | **78.0%** | +48.0% |
| **In-Domain Pouring (Bimanual)** | 5.0% | 35.0% | **75.0%** | +70.0% |
| OOD-Geometry Generalization | 10.0% | 23.3% | **63.3%** | +53.3% |
| OOD-Distractor Clutter | 13.3% | 26.7% | **60.0%** | +46.7% |
| OOD-Combinational Disambiguation | 6.7% | 10.0% | **70.0%** | +63.3% |
| **Zero-Shot Task: Stacking Bowls** | 0.0% | 10.0% | **60.0%** | +60.0% |

### Ablation Study

**Table 3: Tokenizer Paradigm Ablation on RoboCasa GR1 (Co-Trained with EgoDex)**

| Tokenizer Paradigm | In-Domain Pick & Place | OOD Average | Mechanism Analysis |
| :--- | :---: | :---: | :--- |
| VLA-Action (Action-Only Tokenizer) | 52.4% | 42.1% | Lacks visual grounding; wide cross-embodiment kinematic gap |
| VLA-Vision (Vision-Only Tokenizer) | 56.1% | 45.2% | Susceptible to visual appearance confounders; misses fine motor details |
| VLA-UniT w/o Cross-Recon | 41.3% | 30.3% | Independent vocabularies fail to bridge representation gap |
| VLA-Villa (Unidirectional V2A Recon) | 63.1% | 46.8% | Unidirectional loss fails to ground motor tokens into visual dynamics |
| **VLA-UniT (Full Bidirectional Cross-Recon)** | **66.8%** | **49.9%** | **Visual anchoring with cross-reconstruction achieves optimal alignment** |

**Table 4: World Model Video Generation Under EgoDex + RoboCasa-GR1 Co-Training**

| Dataset Partition | Conditioning Paradigm | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FVD ↓ | EPE (Optical Flow Error) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **EgoDex (Human)** | Raw Action | 24.84 | 0.800 | 0.164 | 171.37 | 0.706 |
|  | **WM-UniT** | **28.06** | **0.858** | **0.086** | **130.87** | **0.519** |
| **RoboCasa-GR1 (Humanoid)** | Raw Action | 13.45 | 0.590 | 0.259 | 237.13 | 0.558 |
|  | **WM-UniT** | **17.66** | **0.718** | **0.142** | **166.50** | **0.453** |

### Key Findings
- **$\sim 10\times$ Sample Efficiency Boost**: In few-shot RoboCasa settings (100 trajectories per task, 10% data), VLA-UniT reaches 45.5% success, virtually matching the GR00T baseline trained on 100% full data (47.8%).
- **Inherent Noise Robustness**: When injecting normalized Gaussian noise ($\sigma = 0.2$) into EgoDex actions, FAST degrades by $10.7\times$, action-only tokenization by $2.7\times$, while UniT degrades by only $1.7\times$, proving that visual anchoring filters out kinematically ungrounded noise.
- **Emergent Full-Body Coordination in Zero-Shot Transfer**: In the unseen bowl stacking task (where robot data only contains single pick-and-place), full VLA-UniT scores 60% and displays emergent full-body coordination—such as waist rotation to adjust posture and active head turning to switch viewpoints—whereas baselines score 0%.
- **Bidirectional World Model Controllability**: When conditioning robot video generation on human actions, WM-UniT captures subtle exploratory reaches, extended motions, and non-monotonic retractions (Gemini-3-Pro geometric consistency 3.09 vs raw action 2.72); when conditioning human videos on robot actions, it reproduces fine-grained wrist pre-rotation and tip-down angles (semantic consistency 3.91 vs 2.96).

## Highlights & Insights
- **The Philosophy of Visual Anchoring**: Rather than fitting fragile kinematic retargeting solvers, UniT leverages the physical invariant that disparate bodily motions lead to identical visual state evolutions in the environment, anchoring kinematics into visual consequences.
- **Symmetric Cross-Reconstruction Bottleneck**: Actions predicting vision strips kinematic artifacts; vision predicting actions eliminates lighting and texture confounders, purifying the latent space into pure physical intent.
- **Unified Policy-World Model Interface**: UniT provides a shared tokenization medium where VLA models infer discrete intent and world models simulate continuous dynamics, paving the way for test-time mental rollouts and search.

## Limitations & Future Work
- **Reliance on Tracked Hand Demonstrations**: UniT currently requires egocentric videos equipped with 3D hand/wrist pose tracks (e.g., EgoDex) and cannot yet directly ingest raw internet videos lacking motion supervision.
- **Visual Representation Ceiling of DINOv2**: While DINOv2 offers strong domain invariance, its spatial resolution may limit precision during fine-grained contact mechanics (e.g., micro-insertions or transparent object grasping).
- **Future Directions**: Exploring unsupervised latent action discovery from unlabeled web videos, and leveraging WM-UniT rollouts for closed-loop self-play and test-time planning.

## Related Work & Insights
- **vs FAST / VQ-BeT (Action-Only Tokenization)**: FAST discretizes purely in action space, suffering from severe cross-embodiment distribution misalignment; UniT grounds actions in visual transitions to bridge morphological gaps.
- **vs Moto / UniVLA (Vision-Only Latent Actions)**: Purely visual latent action models easily overfit background textures and lack fine motor control; UniT preserves structured motor priors via its tri-branch formulation.
- **vs Villa-X (Unidirectional V2A Reconstruction)**: Villa-X only decodes actions from vision; UniT demonstrates that actions predicting visual transitions (forward dynamics) is the critical mechanism for physical alignment (yielding 49.9% vs 46.8% OOD success).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Elegant visual anchoring philosophy with symmetric tri-branch cross-reconstruction)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Extensive validation across 24 simulation tasks, 50-DoF physical humanoid, 5 OOD axes, zero-shot transfer, and world model metrics)
- Writing Quality: ⭐⭐⭐⭐⭐ (Compelling narrative, clear formalization, and rigorous ablation logic)
- Value: ⭐⭐⭐⭐⭐ (Pioneering framework for distilling large-scale human demonstrations into general-purpose humanoid control)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Masked Visual Actions for Unified World Modeling](masked_visual_actions_for_unified_world_modeling.md)
- [\[NeurIPS 2026\] Feedback World Model Enables Precise Guidance of Diffusion Policy](feedback_world_model_enables_precise_guidance_of_diffusion_policy.md)
- [\[NeurIPS 2026\] SUGAR: A Scalable Human-Video-Driven Generalizable Humanoid Loco-Manipulation Learning Framework](sugar_a_scalable_human-video-driven_generalizable_humanoid_loco-manipulation_lea.md)
- [\[NeurIPS 2026\] UniSteer: Unified Noise Steering for Efficient Human-Guided VLA Adaptation](https://en.papernotes.org/NeurIPS2026/robotics/unified_noise_steering_for_efficient_human-guided_vla_adaptation/)
- [\[CVPR 2026\] Beyond Mimicry: Learning Whole-Body Human-Humanoid Interaction from Human-Human Demonstrations](../../CVPR2026/robotics/beyond_mimicry_learning_whole-body_human-humanoid_interaction_from_human-human_d.md)

</div>

<!-- RELATED:END -->

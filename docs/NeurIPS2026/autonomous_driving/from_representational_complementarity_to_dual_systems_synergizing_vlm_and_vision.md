---
title: >-
  [Paper Note] From Representational Complementarity to Dual Systems: Synergizing VLM and Vision-Only Backbones for End-to-End Driving
description: >-
  [NeurIPS2026][Multimodal VLM][End-to-End Driving] The paper investigates representational alignment and behavioral differences between VLMs and vision-only encoders under a unified diffusion planner; diagnostics via CKA/CCA and Shared-Unique SAE reveal an expanded shared decision subspace alongside persistent non-transferable residual factors. Converting this long-tail complementarity into practical planners, HybridDriveVLA achieves 92.10 PDMS via learned trajectory scoring on NAVSIM, while DualDriveVLA reaches 91.00 PDMS invoking the VLM in only 15% of scenarios with a 1.9x latency speedup.
tags:
  - "NeurIPS2026"
  - "Multimodal VLM"
  - "End-to-End Autonomous Driving"
  - "Dual Systems"
  - "Diffusion Planning"
  - "Representational Complementarity"
  - "Sparse Autoencoders"
date: 2026-10-30
content_hash: cb3cc13067c1b7b2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/from_representational_complementarity_to_dual_systems_synergizing_vlm_and_vision/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/from_representational_complementarity_to_dual_systems_synergizing_vlm_and_vision/) for clean math rendering, diagrams, and cross-venue search.

# From Representational Complementarity to Dual Systems: Synergizing VLM and Vision-Only Backbones for End-to-End Driving

**Conference**: NeurIPS 2026  
**arXiv**: [2602.10719](https://arxiv.org/abs/2602.10719)  
**Code**: [https://github.com/WilliamXuanYu/HybridDriveVLA](https://github.com/WilliamXuanYu/HybridDriveVLA)  
**Area**: Autonomous Driving  
**Keywords**: End-to-end autonomous driving, vision-language models, vision-only backbones, representational complementarity, fast-slow dual systems  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/from_representational_complementarity_to_dual_systems_synergizing_vlm_and_vision/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/from_representational_complementarity_to_dual_systems_synergizing_vlm_and_vision/)  

## TL;DR

The paper uncovers that downstream policy learning expands a shared decision subspace between VLMs and vision-only encoders while preserving functionally complementary residual factors, and exploits this via trajectory scoring (HybridDriveVLA) and fast-slow adaptive scheduling (DualDriveVLA).

## Background & Motivation

End-to-end (E2E) autonomous driving planning directly maps multimodal camera observations to future vehicle trajectories, drastically diminishing reliance on hand-crafted modular perception and rule-based pipelines. With the surge of multimodal foundation models, Vision-Language-Action (VLA) driving architectures have emerged as a dominant paradigm. The widespread intuition is that vision-language models (VLMs) endow planners with open-vocabulary commonsense understanding and long-tail semantic reasoning, whereas conventional vision-only encoders (e.g., ResNet, ViT, EVA-CLIP) offer superior geometric spatial fidelity, runtime efficiency, and lower memory footprint. However, it has remained fundamentally unclear how VLM internal representations truly differ from vision-only encoders after policy learning, whether these residual differences translate into actionable driving behavior disparities, and how to effectively synergize their complementary strengths.

This lack of mechanistic clarity has led to suboptimal system design choices in the community: practitioners either replace lightweight visual encoders entirely with massive VLMs—bearing prohibitive inference latency and compute overhead—or naively concatenate/distill representations, which frequently leads to representation redundancy or mutual interference. Crucially, if downstream policy learning causes representations from both model families to collapse into a single redundant subspace, multi-backbone fusion is rendered futile; conversely, if irreducible distinctive factors persist, simple feature-level gates consistently fail to capture closed-loop trajectory trade-offs.

To address this foundational dilemma, this work establishes a rigorous controlled evaluation under a unified "VLM-hidden + diffusion planner (DiT)" framework. By comparing leading VLM families (InternVL3, Qwen3VL) against standard vision-only encoders while keeping downstream planner architecture, data splits, and training schedules strictly identical, the study investigates cross-branch representational alignment at both backbone and decision stages. The findings demonstrate that while policy learning substantially expands a shared decision subspace, both encoders retain non-transferable residual factors that lead to stark behavioral divergence in simple geometric versus complex long-tail scenarios. **Core Idea: treat VLM and vision-only policies as complementary trajectory candidate generators rather than competing feature inputs, selecting trajectories via a learned scorer (HybridDriveVLA) or deploying them as a fast-slow dual system invoking the VLM on demand (DualDriveVLA).**

## Method

### Overall Architecture

The methodology follows an analysis-to-mechanism pipeline structured around three progressive questions: representation geometry (RQ1), behavioral complementarity (RQ2), and system exploitation (RQ3). In the base setup, the system instantiates a unified two-branch framework sharing the same downstream Diffusion Transformer (DiT) planner and action head. The VLM branch leverages domain-adapted visual tokens from a frozen VLM backbone, while the vision-only branch extracts global embeddings from a standard visual encoder. Both feature representations are mapped through linear adapters to identical planner dimensions before iterative trajectory denoising.

Building upon representation diagnostics and scenario-level behavioral findings, two deployment systems are introduced: **HybridDriveVLA** concurrently evaluates both branches, augments their endpoints with convex linear interpolations, and deploys a lightweight learned trajectory scorer to pick the optimal plan; **DualDriveVLA** operates as an asymmetric fast-slow architecture, executing the fast vision-only path by default and selectively waking up the computationally heavy VLM branch only when the fast trajectory's safety/confidence score falls below a threshold $\gamma$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Camera observations and navigation inputs"] --> B["Two-branch encoder & diffusion planner<br/>VLM branch vs Vision-only ViT branch"]
    B --> C["Shared–Unique SAE diagnostic<br/>Decompose decision-level shared core & unique residuals"]
    C --> D["Behavioral complementarity & scenario breakdown<br/>Geometry-dominant wins vs Semantic/interaction wins"]
    D --> E{"System design choice"}
    E -->|Accuracy-first selection| F["HybridDriveVLA trajectory scoring<br/>Evaluate endpoints & interpolated candidates"]
    E -->|Efficiency-first scheduling| G["DualDriveVLA fast–slow deployment<br/>Default fast ViT + threshold-triggered slow VLM"]
    F --> H["Final planned trajectory output"]
    G --> H
```

### Key Designs

**1. Shared–Unique Sparse Autoencoder (SAE): disentangling transferable core from unique residuals**

To surpass the limitations of linear CKA and CCA—which merely quantify global geometric alignment without evaluating functional substitutability—the authors introduce a Shared–Unique SAE. Operating in standardized feature space, the SAE maps VLM features $x$ and vision-only features $y$ into shared latents ($z_s^x, z_s^y \in \mathbb{R}^{d_s}$) and unique residual latents ($z_u^x, z_u^y \in \mathbb{R}^{d_u}$), reconstructing features via additive linear decoders:

$$
\hat{x} = W_s^x z_s^x + W_u^x z_u^x + \mathbf{1}(b^x)^\top, \quad \hat{y} = W_s^y z_s^y + W_u^y z_u^y + \mathbf{1}(b^y)^\top
$$

To enforce partial interchangeability while preventing representation collapse, the objective optimizes full reconstruction $\mathcal{L}_{\mathrm{rec}}$, self-shared reconstruction $\mathcal{L}_{\mathrm{sh}}$, cross-shared reconstruction $\mathcal{L}_{\mathrm{cross}}$ (decoding $x$ directly from $z_s^y$), VICReg variance-invariance-covariance regularization $\mathcal{L}_{\mathrm{vic}}$, shared-unique cross-covariance orthogonality $\mathcal{L}_{\mathrm{ort}}$, and an $\ell_1$ sparsity penalty $\mathcal{L}_{\mathrm{sp}}$ on unique codes. Empirically, the cross-reconstruction explained variance $R^2_{\mathrm{cross}}$ jumps from backbone to decision level (e.g., reaching 0.763 for ViT), mathematically confirming that policy learning aligns a common decision manifold while preserving irreducible, branch-specific variance.

**2. Latent intervention and long-tail behavioral diagnostics: verifying residual functionality**

Addressing the negative result where static representation-only gating rules (MLP/attention gates) yield only negligible gains (PDMS from 90.80 to 90.96 vs. 93.58 oracle upper bound), the paper conducts latent intervention experiments. Re-training planners using isolated SAE latent subsets reveals that policies driven purely by shared latents achieve 83.0 PDMS, while incorporating VLM-unique factors lifts performance to 86.9, dramatically increasing successful planning in 187 complex scenes from 33 to 86.

Kinematic and behavioral profiling exposes distinct driving biases: the VLM branch exhibits higher average speed (5.31 m/s vs. 5.17 m/s) and longer path progression alongside sharper braking and higher cumulative deceleration, whereas the ViT branch favors conservative, smoother driving. Crucially, scenario-level classification demonstrates that ViT prevails primarily in simple lane-keeping (55/92 wins), whereas VLM dominates complex intersections (58/78), curves/ramps (23/38), construction zones (12/15), and dense occlusion clutter (12/12 wins), establishing clear, non-overlapping operational domains.

**3. HybridDriveVLA: cross-model candidate augmentation and trajectory scoring**

Recognizing that the two models exhibit complementary progress-versus-braking trade-offs and that ground-truth expert trajectories frequently lie between their respective plans, HybridDriveVLA replaces feature-level fusion with trajectory-level discrete candidate generation and selection. For each scenario, it extracts the primary endpoint trajectories $\tau_{\mathrm{vlm}}$ and $\tau_{\mathrm{vit}}$, augmenting them via a lightweight linear interpolation sweep:

$$
\tau_\alpha = \alpha \tau_{\mathrm{vit}} + (1 - \alpha) \tau_{\mathrm{vlm}}, \quad \alpha \in \{0.1, 0.2, \ldots, 0.9\}
$$

The compact candidate set $\mathcal{C} = \{\tau_{\mathrm{vit}}, \tau_{\mathrm{vlm}}, \tau_{0.1}, \ldots, \tau_{0.9}\}$ is fed into a lightweight learned trajectory scorer. Utilizing a DINOv2-Small scene backbone and trajectory query projections, the scorer predicts decoupled sub-metrics for collision avoidance (NC), comfort, and progress (EP), composing them into an estimated meta-score $\hat{s}(\tau)$ to pick the optimal candidate $\tau^\star = \arg\max_{\tau \in \mathcal{C}} \hat{s}(\tau)$.

**4. DualDriveVLA: fast–slow adaptive scheduling under compute constraints**

To unlock real-time deployment on compute-constrained edge hardware, DualDriveVLA reframes the cross-model synergy into an asynchronous fast-slow architecture. Under normal driving conditions, the vehicle executes only the fast vision-only ViT branch (~120 ms latency) and scores its planned path $\hat{s}(\tau_{\mathrm{vit}})$.

Only when the fast path score falls below a safety-critical threshold $\gamma$ does the system asynchronously invoke the heavyweight VLM branch (~280 ms latency) to construct the hybrid candidate pool and perform multi-objective scoring. By triggering the VLM in only ~15% of challenging driving situations, DualDriveVLA cuts average inference latency to ~150 ms (a 1.9× speedup) while boosting PDMS from 90.80 to 91.00, outperforming the standalone VLM baseline at a fraction of the compute cost.

## Key Experimental Results

### Main Results

The framework is evaluated on the NAVSIM pseudo-closed-loop benchmark. Table 1 summarizes the performance on the NAVSIM-v1 navtest benchmark using the Predictive Driver Model Score (PDMS) and its constituent safety/progress metrics, comparing against prominent traditional and VLA-based planners.

| Category / Method | NC ↑ | DAC ↑ | TTC ↑ | Comf. ↑ | EP ↑ | PDMS (%) ↑ |
|---|---|---|---|---|---|---|
| **Traditional E2E Planners** | | | | | | |
| UniAD (CVPR 2023) | 97.8 | 91.9 | 92.9 | 100.0 | 78.8 | 83.4 |
| Hydra-MDP (2024) | 98.3 | 96.0 | 94.6 | 100.0 | 78.7 | 86.5 |
| DiffusionDrive (2024) | 98.2 | 96.2 | 94.7 | 100.0 | 82.2 | 88.1 |
| DiffusionDriveV2 (2025) | 98.3 | 97.9 | 94.8 | 99.9 | 88.0 | 91.2 |
| iPad (2025) | 98.6 | 98.3 | 94.9 | 100.0 | 88.0 | 91.7 |
| **VLA-based Planners** | | | | | | |
| DrivingGPT (2024) | 98.9 | 90.7 | 94.9 | 95.6 | 79.7 | 82.4 |
| PARA-Drive (CVPR 2024) | 97.9 | 92.4 | 93.0 | 99.8 | 79.3 | 84.0 |
| AutoVLA (2025) | 98.4 | 95.6 | 98.0 | 99.9 | 81.9 | 89.1 |
| ReCogDrive (2025) | 97.9 | 97.3 | 94.9 | 100.0 | 87.3 | 90.8 |
| Curious-VLA (2026) | 98.4 | 96.9 | 97.9 | 98.1 | 88.5 | 90.2 |
| WAM-diff (2025) | 99.1 | 98.3 | 96.5 | 99.9 | 84.4 | 91.0 |
| **HybridDriveVLA (Ours)** | **98.6** | **98.6** | **96.2** | **100.0** | **87.3** | **92.1** |

### Ablation Study

Table 2 reports ablation studies on NAVSIM navtest across candidate generation strategies, within-model sampling scaling, representation-level gating, and cross-model selection mechanisms.

| Decision Mechanism / Configuration | PDMS (%) ↑ | Gain vs. Baseline | Note / Mechanism Description |
|---|---|---|---|
| **Single-Model Baselines** | | | |
| ViT-large standalone | 88.88 | - | Vision-only downstream diffusion planner baseline |
| InternVL3-2B standalone | 90.80 | - | VLA downstream diffusion planner baseline |
| **Within-Model Sampling Diversity** | | | |
| ViT-large (n=6 diffusion samples) | 89.32 | +0.44 | Scaling within-model sampling yields rapid saturation |
| InternVL3-2B (n=6 diffusion samples) | 91.95 | +1.15 | VLM intra-model sampling gains remain bounded |
| **Representation-Only Gating** | | | |
| MLP feature classifier | 90.80 | +0.00 | Static latent features fail to predict closed-loop superiority |
| Self-attention regression gate | 90.96 | +0.16 | Marginally improves over baseline, far below oracle |
| **Cross-Model Selection & Augmentation** | | | |
| Cross-model Oracle (Best-of-2 endpoints) | 93.58 | +2.78 | Upper-bound selection demonstrating massive complementarity |
| Cross-model Oracle (Best-of-6 augmented) | 94.00 | +3.20 | Theoretical ceiling when incorporating interpolations |
| Direct trajectory mean (Endpoints) | 91.18 | +0.38 | Naive midpoint averaging risks kinematic degradation |
| Adaptive weighting prediction ($\alpha$) | 91.31 | +0.51 | Regression of scalar convex combination weight |
| Scorer selection (Endpoints only) | 91.75 | +0.95 | Discrete ranking between the two raw model outputs |
| **HybridDriveVLA (Endpoints + Interpolations)** | **92.10** | **+1.30** | Compact candidate set scored via learned evaluator |
| **DualDriveVLA (15% VLM invocation)** | **91.00** | **+0.20** | 150 ms latency (~1.9× speedup) while outperforming VLM |

### Key Findings

- **Asymmetric Convergence in Representation vs. Behavior**: Downstream policy training drastically elevates cross-branch decision-level CKA from 0.22 to 0.54, expanding high-correlation CCA dimensions from 5 to 28; yet Shared–Unique SAE confirms non-substitutable residual factors remain, underpinning distinct driving behaviors.
- **Fundamental Failure of Static Feature Gating**: Hand-crafted or learned gates relying on latent SAE energy ratios fail to reliably identify the superior planner (achieving at best 90.96 PDMS), demonstrating that planning efficacy is an emergent, closed-loop behavioral property rather than an intrinsic feature-space signature.
- **Diminishing Intra-Model Diversity vs. High Inter-Model Complementarity**: Scaling diffusion sampling iterations within a single model offers modest improvements (+0.44 to +1.15), whereas cross-model Best-of-2 selection achieves a 93.58 PDMS oracle upper bound, which HybridDriveVLA successfully captures via trajectory scoring.

## Highlights & Insights

- **First Systematic Mechanistic Account of VLA vs. Vision-Only Encoders**: By combining rigorous paired experiments, mathematical SAE/CCA decomposition, and behavioral latent interventions, the paper demystifies the exact representational role played by VLMs in end-to-end planning.
- **The Fast–Slow Paradigm for Edge VLA Deployment**: Instead of forcing real-time deployment of heavy multimodal foundation models on all frames, DualDriveVLA provides an actionable industrial blueprint—invoking the VLM in only 15% of ambiguous situations to achieve a 1.9× speedup without sacrificing accuracy.

## Limitations & Future Work

- **Architectural Scope**: The analysis focuses primarily on VLA systems employing frozen VLM visual backbones to feed downstream diffusion planners (e.g., RecogDrive); extending the analysis to autoregressive token-in-token-out driving LLMs (such as Orion or SimLingo) requires adapting the representation probing boundary.
- **Kinematic Constraints on Interpolated Trajectories**: HybridDriveVLA generates candidates via linear convex combination; while highly effective in benchmark evaluations, complex dynamic maneuvers could benefit from kinematically-feasible spline or motion-primitive interpolation.

## Related Work & Insights

- **vs ReCogDrive**: ReCogDrive relies purely on large frozen VLMs for end-to-end planning; this paper proves that VLMs struggle in simple geometric keeping compared to pure vision backbones, and surpasses it by orchestrating dual-system synergy.
- **vs DiffusionDrive / WAM-diff**: Pure vision diffusion models collapse under long-tail semantic ambiguity; the proposed HybridDriveVLA rescues these failure modes through lightweight trajectory scoring without requiring end-to-end joint retraining.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Pioneering mechanistic and behavioral investigation linking representation geometry to dual-system design.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous mathematical SAE proofs, latent interventions, fine-grained scene categorization, and full NAVSIM benchmark validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Impeccably structured narrative seamlessly connecting RQ1, RQ2, and RQ3 into an elegant engineering solution.
- Value: ⭐⭐⭐⭐⭐ Delivers crucial theoretical insights and an ultra-practical fast-slow deployment template for autonomous driving.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Scaling-Aware Data Selection for End-to-End Autonomous Driving Systems](../../CVPR2026/autonomous_driving/scaling-aware_data_selection_for_end-to-end_autonomous_driving_systems.md)
- [\[CVPR 2026\] DriveMoE: Mixture-of-Experts for Vision-Language-Action Model in End-to-End Autonomous Driving](../../CVPR2026/autonomous_driving/drivemoe_mixture-of-experts_for_vision-language-action_model_in_end-to-end_auton.md)
- [\[NeurIPS 2026\] MAPLE: Latent Multi-Agent Play for End-to-End Autonomous Driving](https://en.papernotes.org/NeurIPS2026/autonomous_driving/maple_latent_multi-agent_play_for_end-to-end_autonomous_driving/)
- [\[CVPR 2026\] ResAD: Normalized Residual Trajectory Modeling for End-to-End Autonomous Driving](../../CVPR2026/autonomous_driving/resad_normalized_residual_trajectory_modeling_for_end-to-end_autonomous_driving.md)
- [\[CVPR 2026\] E3AD: An Emotion-Aware Vision-Language-Action Model for Human-Centric End-to-End Autonomous Driving](../../CVPR2026/autonomous_driving/e3ad_an_emotion-aware_vision-language-action_model_for_human-centric_end-to-end_.md)

</div>

<!-- RELATED:END -->

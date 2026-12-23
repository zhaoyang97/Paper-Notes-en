---
title: >-
  [Paper Note] ROCKET: Residual-Oriented Multi-Layer Alignment for Spatially-Aware Vision-Language-Action Models
description: >-
  [NeurIPS 2026][Robotics][Embodied AI] ROCKET introduces a residual-oriented multi-layer representation alignment framework that eliminates cross-layer gradient interference via a shared projector and balances depth-wise supervision using Matryoshka-style sparse activation, achieving a 98.5% state-of-the-art success rate on LIBERO with only ~4% of previous training compute.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Embodied AI"
  - "Vision-Language-Action Models"
  - "Representation Alignment"
  - "Residual Stream"
  - "Gradient Conflict"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/rocket_residual-oriented_multi-layer_alignment_for_spatially-aware_vision-langua/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/rocket_residual-oriented_multi-layer_alignment_for_spatially-aware_vision-langua/) for clean math rendering, diagrams, and cross-venue search.

# ROCKET: Residual-Oriented Multi-Layer Alignment for Spatially-Aware Vision-Language-Action Models

**Conference**: NeurIPS 2026  
**arXiv**: [2602.17951](https://arxiv.org/abs/2602.17951)  
**Code**: [https://github.com/CASE-Lab-UMD/ROCKET-VLA](https://github.com/CASE-Lab-UMD/ROCKET-VLA)  
**Area**: Robotics & Embodied AI  
**Keywords**: Embodied AI, Vision-Language-Action Models, Representation Alignment, Residual Stream, Gradient Conflict  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/rocket_residual-oriented_multi-layer_alignment_for_spatially-aware_vision-langua/](https://en.papernotes.org/NeurIPS2026/robotics/rocket_residual-oriented_multi-layer_alignment_for_spatially-aware_vision-langua/)  

## TL;DR
ROCKET introduces a residual-oriented multi-layer representation alignment framework that eliminates cross-layer gradient interference via a shared projector and balances depth-wise supervision using Matryoshka-style sparse activation, achieving a 98.5% state-of-the-art success rate on LIBERO with only ~4% of previous training compute.

## Background & Motivation
Vision-Language-Action (VLA) models have emerged as a powerful paradigm for language-conditioned robotic manipulation. However, standard VLA backbones are predominantly pretrained on web-scale 2D vision-language corpora and inherently lack robust 3D geometric understanding and spatial relation reasoning. When robotic manipulation tasks require precise geometric interaction, viewpoint changes, or fine-grained spatial coordination, 2D VLAs frequently suffer from spatial misjudgments and policy execution failures. While incorporating explicit 3D sensory inputs like point clouds or relying on auxiliary depth estimation pipelines can alleviate this issue, these approaches incur heavy sensor dependencies, perception latency, and inference computation overhead. Consequently, representation alignment—distilling spatial features from frozen 3D vision foundation models (such as VGGT) into intermediate visual tokens of 2D VLAs—presents an appealing, zero-inference-cost solution.

Nevertheless, existing representation alignment methods predominantly rely on single-layer supervision (e.g., Spatial Forcing, GLaD). Their manipulation performance is notoriously sensitive to the selected feature layer, and the optimal alignment depth fluctuates dramatically across tasks and scene distributions, necessitating tedious and computationally demanding post-hoc search. Deep residual architectures naturally encode hierarchical geometric cues—ranging from local textures to abstract global structure—across their layers, suggesting that multi-layer alignment should theoretically yield richer 3D knowledge transfer. Yet, directly extending classical knowledge distillation by attaching independent, layer-wise projectors to multiple depths causes severe performance collapse in practice, performing substantially worse than simple single-layer alignment baselines.

Further investigation reveals that this failure stems from conflicting optimization dynamics: while hidden states along deep residual streams naturally converge into common conical feature spaces, independently initialized projectors diverge and become mutually orthogonal in parameter space during training. In Pre-LN residual networks where back-propagation acts as a near-identity shortcut, early-layer updates become an additive superposition of gradients back-propagated from all future alignment layers; mismatched projector transformations induce arbitrary non-positive-semidefinite cross terms, triggering severe destructive gradient interference and sign cancellation. To resolve this dilemma, this work reformulates multi-layer distillation as aligning one residual stream directly to another under shared dynamical mapping constraints. **Core idea: employ a single layer-invariant shared projector to map residual streams consistently and eliminate cross-layer gradient conflicts, combined with a Matryoshka-style sparse activation scheme that progressively balances alignment capacity from shallow to deep layers.**

## Method

### Overall Architecture
ROCKET models multi-layer distillation as a coherent residual-stream-to-residual-stream alignment between the student 2D VLA and a frozen 3D foundation model (such as VGGT). Rather than optimizing separate projectors per depth, ROCKET channels visual token states from multiple depths of the VLA backbone through a single shared projector $p_{\Phi}$ to match corresponding teacher features. To prevent shallow layers from overwhelming the shared parameters due to their higher intrinsic similarity and faster convergence, a Matryoshka-style nested activation mechanism selectively gates projector width, activating fewer channels for shallow layers while granting full channel capacity to deep layers.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Multi-view Observation Images + Task Instructions"] --> VLA["VLA Backbone (Pre-LN Residual Stream)"]
    In --> Teacher["Frozen 3D Vision Foundation Model (VGGT Teacher)"]
    
    VLA -->|"Extract multi-layer visual hidden states {h_s^S}"| AlignStep["Cross-Layer Shared Residual Projector<br/>Uniform parameter mapping resolves gradient conflicts"]
    Teacher -->|"Extract corresponding spatial features {h_tau^T}"| LossCalc["Alignment Loss Calculation"]
    
    AlignStep -->|"Apply depth-dependent channel mask"| Matryoshka["Matryoshka Sparse Activation<br/>Narrow width at shallow / Full width at deep"]
    Matryoshka --> LossCalc
    
    VLA --> ActHead["Action Prediction Head"]
    ActHead --> ActLoss["Action Imitation Loss L_action"]
    LossCalc --> AlignLoss["Multi-Layer Alignment Regularizer L_align"]
    
    ActLoss & AlignLoss --> JointOpt["Joint Optimization via Back-Propagation<br/>Zero additional inference latency or sensors"]
```

### Key Designs

**1. Cross-Layer Shared Residual Projector: Resolving Multi-Layer Gradient Interference**
In a Pre-LN Transformer backbone with small residual updates, back-propagating through depth is approximately identity, meaning the total alignment gradient received at an early layer representation is an additive superposition of all downstream distillation gradients: $\nabla_{h_i}\mathcal{L}_{\mathrm{align}} \approx \sum_{l \geq i} \alpha_l J_{p_{\phi_l}}(h_l)^\top g_l$. When layer-specific independent projectors $p_{\phi_l}$ are employed, their weight vectors rapidly orthogonalize in parameter space. Consequently, the cross-layer interaction matrix $J_{p_{\phi_a}}(h_a) J_{p_{\phi_b}}(h_b)^\top$ is unconstrained, non-symmetric, and non-positive-semidefinite, leading to destructive cross-term interference ($\langle v_a, v_b \rangle$) and gradient cancellation. ROCKET eliminates this by binding all aligned depths to a single shared projector parameter set $\Phi=\{W_1, W_2\}$. This parameter sharing decomposes the interaction matrix into a common positive semidefinite reference operator $M = JJ^\top \succeq 0$ plus small, bounded residual increments, establishing a rigorous signal-aligned lower bound:
$$\langle v_a, v_b \rangle_{\mathrm{share}} \geq c\, g_a^\top g_b - \eta c \frac{\|g_a\|_2^2 + \|g_b\|_2^2}{2} - |\Delta_{ab}|$$
This theoretical guarantee ensures that positively correlated teacher error signals translate into constructive, mutually reinforcing gradient updates across layers, thereby restoring optimization stability.

**2. Matryoshka-Style Sparse Activation: Balancing Supervision Across Depths**
Centered Kernel Alignment (CKA) reveals that representations in shallow layers of 2D VLAs and 3D teacher models share high geometric similarity, whereas deeper layers diverge significantly. Because shallow layers align much more easily and receive accumulated supervisory gradients from multiple losses, a standard shared projector tends to be dominated by shallow representations, failing to capture complex global 3D geometry in deeper layers. ROCKET resolves this imbalance by introducing a Matryoshka-style nested activation mechanism into the two-layer MLP projector:
$$p_{\Phi}^{(i)}(x) = W_2 \left( g_i \odot \sigma(W_1 x) \right), \quad g_i[j] = \mathbb{I}(j \leq m_i)$$
where the active hidden channel count $m_i = \lceil \rho_i m \rceil$ scales monotonically with layer index $i$ according to a linear width schedule from $\rho_{\min}=0.2$ to $\rho_{\max}=1.0$. Under this nesting, shallow layers only access the initial 20% slice of hidden channels to capture basic local geometry, preserving the remaining parameter capacity for deeper layers to absorb sophisticated spatial structure and long-range geometric reasoning.

**3. Training-Free Layer Selection Strategy: Comprehensive Depth Coverage**
Prior single-layer distillation approaches depend heavily on costly trial-and-error grid searches to locate the optimal layer. To provide a robust, search-free operational protocol, ROCKET explores multi-layer sampling criteria and adopts Even-to-Max (E2M-Last1) as the default strategy. Under E2M-Last1, layer pairs are uniformly sampled across the early-to-middle depths while explicitly anchoring the final layer (e.g., selecting 9 uniform layers from indices 2–18 plus the final layer for OpenVLA and VGGT, forming $N=10$ aligned pairs). Empirical evaluations confirm that E2M-Last1 consistently matches or exceeds computationally expensive representation-drift criteria, providing an out-of-the-box recipe for diverse robot manipulation setups.

### Loss & Training
During the fine-tuning phase, the 3D vision teacher (e.g., VGGT) remains completely frozen, and only the student VLA (via LoRA or full fine-tuning) and the lightweight shared projector are updated. The joint optimization objective combines task action cloning with multi-layer alignment regularization:
$$\mathcal{L}_{\mathrm{ROCKET}} = \mathcal{L}_{\mathrm{action}} + \lambda \frac{1}{N} \sum_{i=1}^{N} \ell\left( p_{\Phi}^{(i)}(h_{s_i}^S),\, h_{\tau_i}^T \right)$$
where $\mathcal{L}_{\mathrm{action}}$ is the standard action prediction loss, $\ell(a, b) = 1 - \cos(a, b)$ is the cosine distance metric, $N=10$ denotes the number of aligned layer pairs, and the trade-off coefficient $\lambda$ defaults to $0.5$ (lowered to $0.125$ for fast-converging single-task regimes). During real-time deployment, the teacher network and projector are entirely detached, ensuring that the student VLA policy operates with native 2D visual inference speed and zero extra memory footprint.

## Key Experimental Results

### Main Results
On the standardized language-guided manipulation benchmark LIBERO, ROCKET (built upon OpenVLA-7B) is evaluated against representative 2D VLAs, explicit 3D-augmented models, and single-layer distillation baselines (Success Rate SR %):

| Method | Paradigm / Architecture | Spatial | Object | Goal | Long | Average SR (%) |
|--------|------------------------|---------|--------|------|------|----------------|
| OpenVLA | 2D VLA Baseline (LoRA) | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 |
| PI0 | 2D Flow-Matching Policy | 96.8 | 98.8 | 95.8 | 85.2 | 94.2 |
| OpenVLA-OFT | Continuous Action Head | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 |
| GeoVLA | Explicit 3D Input (Point Cloud) | 98.4 | 99.0 | 96.6 | 96.6 | 97.7 |
| 3D-CAVLA | Explicit Depth & 3D Context | 98.2 | 99.8 | 98.2 | 96.1 | 98.1 |
| Spatial Forcing | Single-Layer Alignment (VGGT-24/24) | **99.4** | 99.6 | 98.8 | 96.0 | **98.5** |
| **ROCKET (Ours)** | Multi-Layer Residual Alignment | 98.2 | **99.8** | **98.8** | **97.0** | **98.5** |

### Ablation Study
Ablation analysis on the LIBERO benchmark systematically verifies each architectural contribution of ROCKET:

| Config | Spatial | Object | Goal | Long | Average SR (%) | Note |
|--------|---------|--------|------|------|----------------|------|
| Baseline | 96.9 | 98.7 | 97.6 | 94.8 | 96.4 | Fine-tuned without 3D representation alignment |
| + Naive Multi-layer | 93.6 | 99.2 | 42.2 | 85.0 | 80.0 | Independent projectors trigger gradient conflict (-16.4%) |
| + Shared Projector | 99.0 | 99.8 | 97.0 | 96.8 | 98.2 | Shared mapping restores gradient coherence |
| + Matryoshka Activation | 98.2 | 99.8 | 98.8 | 97.0 | **98.5** | Balanced depth capacity achieves peak performance |

Key computational and efficiency highlights include:
- **Remarkable Compute Efficiency**: While matching the 98.5% peak success rate of Spatial Forcing, ROCKET converges in only 50k steps with batch size 32 ($1\times$ relative compute), whereas Spatial Forcing required 4 model replicas for 150k steps ($24.0\times$ relative compute). ROCKET effectively achieves SOTA performance using approximately 4.1% ($\sim 4\%$) of previous training compute.
- **Data-Efficient and Robust Manipulation**: Trained on extreme 1%, 5%, and 10% demo fractions of LIBERO, ROCKET achieves 73.6%, 83.4%, and 84.3% average success rates. On LIBERO-Plus across seven environmental perturbation axes, ROCKET reaches an 81.7% average success rate, showing prominent resilience under robot embodiment shifts and spatial layout changes.

### Key Findings
- Naive multi-layer alignment collapses due to projector decoupling: Flat parameter cosine similarities between independently initialized projectors drop near zero, and on geometry-sensitive Goal tasks, success rate plunges from 97.6% to 42.2%.
- Shared projectors enforce constructive gradient alignment: Gradient cosine similarity visualizations demonstrate that sharing a projector maintains strong positive directional alignment across early and late training stages.
- Number of aligned layers exhibits clear saturation: Aligning 8 to 16 layer pairs provides optimal knowledge transfer (97.4%–98.5%), whereas scaling to 24 pairs degrades performance to 94.1% as residual-smallness bounds accumulate approximation error.

## Highlights & Insights
- **Residual-Dynamical Perspective on Feature Distillation**: Rather than naively attaching multiple distillation heads, formulating alignment as cone-to-cone mapping along residual streams provides a rigorous theoretical rationale for gradient interference in deep Pre-LN Transformers.
- **Matryoshka Width Slicing for Depth Balancing**: Utilizing nested parameter gating to dynamically partition capacity across depths addresses the representation divergence between shallow and deep layers with zero structural overhead.
- **Zero-Inference-Cost Spatial Grounding**: The framework injects rich 3D spatial priors during post-training while detaching all auxiliary modules at test time, preserving fast, sensor-free 2D deployment on physical robots.

## Limitations & Future Work
- **Reliance on Teacher Model Geometric Quality**: The upper bound of spatial reasoning remains bounded by the teacher model's (VGGT) fidelity in complex specular, transparent, or deformable physical scenes.
- **Residual-Smallness Assumptions in Extremely Deep Backbones**: In architectures exceeding 60–100 layers, accumulated residual drift may loosen the near-identity transport condition, warranting adaptive depth weighting.
- **Physical Bimanual and Tactile Generalization**: While validated in simulation (LIBERO, RoboTwin 2.0), extending multi-layer representation alignment to real-world hardware with multi-modal tactile feedback remains an open frontier.

## Related Work & Insights
- **vs Spatial Forcing (SF)**: SF uses a single fixed layer pair via heuristic search; ROCKET achieves automatic multi-depth alignment that matches or exceeds SF's performance while cutting compute budgets by $\sim 24\times$.
- **vs Explicit 3D VLAs (3D-CAVLA / GeoVLA)**: Explicit approaches mandate real-time depth sensors and point cloud tokenization during inference; ROCKET retains native 2D visual inputs with zero runtime overhead.
- **vs Classical Multi-Layer Distillation (ReviewKD / PatientKD)**: Traditional distillation uses layer-specific projections in shallow CNNs/BERT; ROCKET proves that in autoregressive residual streams, independent heads induce catastrophic gradient cancellation, resolved via parameter sharing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates multi-layer VLA distillation through residual stream dynamics and gradient coherence, introducing an elegant shared Matryoshka projector.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across LIBERO, LIBERO-Plus, and RoboTwin 2.0, spanning OpenVLA, PI0, and PI0.5 with rigorous ablation and gradient dynamics analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivations, coherent motivation, and exhaustive empirical substantiation.
- Value: ⭐⭐⭐⭐⭐ Delivers a highly practical, compute-efficient, and sensor-free plug-and-play solution for spatial grounding in robotic manipulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ATI-VLA: Action-Centric Predictive Vision–Language–Action Models via Actionable Alignment Then Adaptive Injection](https://en.papernotes.org/NeurIPS2026/robotics/ati-vla_action-centric_predictive_visionlanguageaction_models_via_actionable_ali/)
- [\[NeurIPS 2026\] CofactVLA: Deconfounding Vision-Language-Action Models via Counterfactual Interventions](https://en.papernotes.org/NeurIPS2026/robotics/cofactvla_deconfounding_vision_language_action_models_via_counterfactual_interve/)
- [\[NeurIPS 2026\] RedVLA: Physical Red Teaming for Vision-Language-Action Models](redvla_physical_red_teaming_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] PriorVLA: Prior-Preserving Adaptation for Vision-Language-Action Models](priorvla_prior-preserving_adaptation_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] Failing Forward: Adaptive Failure-Informed Learning for Vision-Language-Action Models](https://en.papernotes.org/NeurIPS2026/robotics/failing_forward_adaptive_failure_informed_learning_for_vision_language_action_mo/)

</div>

<!-- RELATED:END -->

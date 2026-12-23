---
title: >-
  [Paper Note] PriorVLA: Prior-Preserving Adaptation for Vision-Language-Action Models
description: >-
  [NeurIPS 2026][Robotics][vision-language-action models] PriorVLA introduces a prior-preserving adaptation framework that decouples prior preservation from task specialization using Dual Action Experts (a frozen Prior Expert and a trainable Adaptation Expert) and Expert Queries to capture scene and motor priors, updating only 25% of full fine-tuning parameters while dramatically boosting OOD generalization and few-shot manipulation.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "vision-language-action models"
  - "embodied AI"
  - "downstream adaptation"
  - "prior preservation"
  - "expert queries"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/priorvla_prior-preserving_adaptation_for_vision-language-action_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/priorvla_prior-preserving_adaptation_for_vision-language-action_models/) for clean math rendering, diagrams, and cross-venue search.

# PriorVLA: Prior-Preserving Adaptation for Vision-Language-Action Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10925](https://arxiv.org/abs/2605.10925)  
**Paper**: [https://arxiv.org/abs/2605.10925](https://arxiv.org/abs/2605.10925)  
**Code**: [https://priorvla.github.io/](https://priorvla.github.io/)  
**Area**: Robotics & Embodied AI  
**Keywords**: vision-language-action models, embodied AI, downstream adaptation, prior preservation, expert queries  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/priorvla_prior-preserving_adaptation_for_vision-language-action_models/](https://en.papernotes.org/NeurIPS2026/robotics/priorvla_prior-preserving_adaptation_for_vision-language-action_models/)  

## TL;DR
PriorVLA introduces a prior-preserving adaptation framework that decouples prior preservation from task specialization using Dual Action Experts (a frozen Prior Expert and a trainable Adaptation Expert) and Expert Queries to capture scene and motor priors, updating only 25% of full fine-tuning parameters while dramatically boosting OOD generalization and few-shot manipulation.

## Background & Motivation
Vision-Language-Action (VLA) models trained on large-scale, heterogeneous robot datasets have emerged as a promising foundation for generalist robotic manipulation. Through internet-scale pretraining across diverse robotic platforms and simulation environments, these models acquire broad priors that align free-form natural language instructions with visual observations and generate coherent continuous trajectories across multiple embodiments. However, because the physical world's open-ended complexity and varied operational environments cannot be completely covered during pretraining, adapting pretrained VLA models to novel tasks and specialized robotic setups remains indispensable.

In current robotic deployment practice, downstream adaptation is overwhelmingly performed via full fine-tuning. This standard paradigm fundamentally treats the rich pretrained VLA model merely as a parameter initialization point, updating all network weights on limited, task-specific demonstration datasets. Consequently, the broad, generic visual and motor priors encoded during pretraining quickly shift and overfit to the narrow distribution patterns of the training data, leading to catastrophic degradation under out-of-distribution (OOD) test conditions—such as changes in ambient lighting, visual clutter, object displacement, and table height. Under this prevailing fine-tuning regime, achieving generalizable adaptation requires collecting massive, highly diverse demonstrations across environmental variations, which undermines the core premise of foundation model pretraining.

The core tension lies in the fact that the primary value of a pretrained VLA lies not simply in its parameter weights, but in the structured visual representations and smooth action-generation regularities that emerge dynamically throughout its forward pass. Full fine-tuning overwrites these forward dynamics, while existing parameter-efficient methods either restrict parameter capacity or loosely connect visual representations without explicitly preserving and routing forward-pass action priors. **Core idea: reframe downstream VLA adaptation from fitting limited task data to preserving and actively querying pretrained priors, decoupling prior preservation from specialization via Dual Action Experts (a frozen Prior Expert and a trainable Adaptation Expert) and integrating scene and motor priors into action generation via Expert Queries while updating only 25% of parameters.**

## Method

### Overall Architecture
PriorVLA builds upon modern flow-matching VLA architectures (specifically adopting $\pi_{0.5}$ as the backbone, comprising a SigLIP vision encoder, a Gemma-2B language model, and a flow-matching Gemma-300M action expert). Given current multi-view camera observations $o_t$, language instruction $l$, and proprioceptive states $s_t$, the policy generates future action chunks $\mathbf{a}_{t:t+H-1}$ of horizon $H$. The framework introduces two coupled modules: Dual Action Experts (DAE) and Expert Queries (EQ). The original action expert is preserved as a frozen, read-only Prior Expert, while an identical trainable Adaptation Expert drives the denoising trajectory for downstream actions. Learnable token interfaces—Scene Queries, Motor Queries, and Action Queries—capture and route multi-source priors across specialized attention masks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Observations<br/>multi-view RGB + instruction + proprioception"] --> B["Pretrained VLM Forward Pass<br/>frozen Gemma-2B backbone + trainable vision encoder"]
    A --> C["Denoising Noise Trajectory<br/>noisy action chunk at step τ"]
    B --> D["Scene Queries<br/>capture structured scene priors from VLM self-attention"]
    C --> E["Dual Action Experts Branching<br/>receive identical noisy action chunks"]
    E --> F["Prior Expert (Frozen)<br/>provides read-only motor prior representations"]
    E --> G["Adaptation Expert (Trainable)<br/>specializes to downstream action generation"]
    F --> H["Motor Queries<br/>unidirectional readout of motor denoising features"]
    D --> I["Action Queries<br/>synthesize scene and motor priors inside AE"]
    H --> I
    I --> G
    G --> J["Flow-Matching Action Update<br/>single-step velocity field updates action chunk"]
    J --> K["Output Action Chunk<br/>continuous multi-step control trajectory"]
```

### Key Designs

**1. Dual Action Experts: Decoupling prior preservation from downstream task specialization**
To address the catastrophic forgetting caused by full fine-tuning shifting pretrained motor dynamics toward narrow distributions, PriorVLA branches the action generation pipeline into symmetric Dual Action Experts. The original pretrained Action Expert is retained in its entirely frozen state as a "Prior Expert (PE)", functioning as a read-only source of pretrained motor representations rather than generating final actions. Concurrently, an "Adaptation Expert (AE)" is initialized from identical pretrained weights and trained for downstream specialization. At each flow-matching denoising step $\tau$, both experts receive the exact same noisy action chunk $\tilde{\mathbf{a}}^\tau$:
$$\tilde{\mathbf{a}}_{\mathrm{PE}}^{\tau} = \tilde{\mathbf{a}}_{\mathrm{Ada}}^{\tau} = \tilde{\mathbf{a}}^{\tau},\qquad \tilde{\mathbf{a}}^{\tau+1} = \mathrm{FM}\!\left(\tilde{\mathbf{a}}^{\tau}, f_{\mathrm{Ada}}^{\tau}\right)$$
The final action prediction generated by the Prior Expert is discarded and never participates in training loss or execution. Instead, only the Adaptation Expert's predicted velocity field $f_{\mathrm{Ada}}^{\tau}$ drives the flow-matching update $\mathrm{FM}(\cdot)$ to produce the next noisy chunk $\tilde{\mathbf{a}}^{\tau+1}$. Because both branches evaluate the identical evolving action trajectory, the frozen Prior Expert reliably provides canonical motor manifold priors corresponding to the current denoising state.

**2. Expert Queries and Masked Attention Design: Multi-source prior extraction and routing**
Physical architectural separation alone does not make internal representations usable; exposing raw key-value caches from the Prior Expert directly to the Adaptation Expert leads to severe training instability. PriorVLA introduces three functional groups of learnable token interfaces ("Expert Queries") governed by an asymmetric block-attention mask:
- **Scene Queries (SQ)**: Learnable tokens inserted alongside raw visual, prompt, and state tokens in the VLM input sequence. They participate directly in VLM self-attention:
$$\mathbf{h}_{sq}^{l+1} = \mathrm{Attn}\!\left(\mathbf{Q}_{sq}^l,\; [\mathbf{K}_{obs}^l \parallel \mathbf{K}_{sq}^l],\; [\mathbf{V}_{obs}^l \parallel \mathbf{V}_{sq}^l]\right)$$
SQ tokens condense high-dimensional visual-semantic scene representations into a compact interface without being overwhelmed by hundreds of visual tokens.
- **Motor Queries (MQ)**: Learnable tokens appended to the frozen Prior Expert sequence. A strict unidirectional attention mask prevents the Prior Expert's noisy action tokens from attending to MQ or VLM prefix tokens, guaranteeing that the Prior Expert strictly executes its canonical pretrained forward pass. MQ tokens attend unidirectionally to the Prior Expert's internal action states:
$$\mathbf{h}_{mq}^{l+1} = \mathrm{Attn}\!\left(\mathbf{Q}_{mq}^l,\; [\mathbf{K}_{mq}^l \parallel \mathbf{K}_{\tilde{a}^{pe}}^l],\; [\mathbf{V}_{mq}^l \parallel \mathbf{V}_{\tilde{a}^{pe}}^l]\right)$$
This isolates motor denoising regularities and exposes them through layer-wise KV caches.
- **Action Queries (AQ)**: Inserted alongside noisy action tokens within the trainable Adaptation Expert. They integrate scene priors from SQ and motor priors from MQ inside the Adaptation Expert:
$$\mathbf{h}_{aq,\tilde{a}^{ae}}^{l+1} = \mathrm{Attn}\!\left(\mathbf{Q}_{aq,\tilde{a}^{ae}}^l,\; [\mathbf{K}_{aq,\tilde{a}^{ae}}^l \parallel \mathbf{K}_{obs}^l \parallel \mathbf{K}_{sq}^l \parallel \mathbf{K}_{mq}^l],\; [\mathbf{V}_{aq,\tilde{a}^{ae}}^l \parallel \mathbf{V}_{obs}^l \parallel \mathbf{V}_{sq}^l \parallel \mathbf{V}_{mq}^l]\right)$$
Because Action Queries are not decoded as physical actions, they function as dedicated cross-prior coordinators, fusing visual-task semantics and smooth motor dynamics to guide the final action trajectory.

### Loss & Training
PriorVLA is optimized using the standard flow-matching mean-squared error (MSE) objective on downstream demonstrations, applied strictly to the Adaptation Expert's denoising predictions:
$$\mathcal{L} = \mathbb{E}_{t, \mathbf{a}, \epsilon, \tau} \left[ \| v_\tau(\mathbf{a}, \epsilon) - f_{\mathrm{Ada}}^\tau(\tilde{\mathbf{a}}^\tau, o_t, l, s_t) \|^2 \right]$$
No auxiliary loss is applied to the Expert Queries or the Prior Expert. Regarding trainable parameter allocation, the Prior Expert and the VLM language backbone remain completely frozen; only the Adaptation Expert, the three Expert Query sets, and the VLM vision encoder are updated. This constitutes approximately 0.85B parameters—only 25% of the parameters updated during full fine-tuning (~3B+). Optimization uses AdamW with cosine learning rate decay and grouped learning rate multipliers: 2.0x for Scene Queries, 4.0x for Motor Queries and Action Queries, and 1.0x for all other trainable weights, enabling fast alignment between the trainable queries and frozen backbones.

## Key Experimental Results

### Main Results
PriorVLA is evaluated on RoboTwin 2.0 (13 bimanual tasks under Easy ID and Hard OOD domain randomization), the LIBERO benchmark across all four suites (Spatial, Object, Goal, Long), and eight real-world robotic tasks on two embodiments (single-arm Franka and dual-arm AC-One).

| Benchmark / Setting | Metric / Split | Diffusion Policy | RDT | $\pi_0$ | $\pi_{0.5}$ (Full Fine-tuning) | PriorVLA (Ours) | Gain |
|---|---|---|---|---|---|---|---|
| **RoboTwin 2.0 (Standard Data)** | Easy (ID Success Rate %)<br/>Hard (OOD Success Rate %) | 36<br/>0 | 44<br/>17 | 62<br/>22 | 67<br/>42 | **77**<br/>**53** | **+10%**<br/>**+11%** |
| **RoboTwin 2.0 (Few-Shot Data)** | Easy (ID Success Rate %)<br/>Hard (OOD Success Rate %) | -<br/>- | -<br/>- | -<br/>- | 29<br/>20 | **41**<br/>**31** | **+12%**<br/>**+11%** |
| **LIBERO Benchmark (4 Suites)** | Spatial (%)<br/>Object (%)<br/>Goal (%)<br/>Long (%)<br/>**Average Success Rate (%)** | 78.3<br/>92.5<br/>68.3<br/>50.5<br/>72.4 | -<br/>-<br/>-<br/>-<br/>- | 96.8<br/>98.8<br/>95.8<br/>85.2<br/>94.1 | 98.8<br/>98.2<br/>98.0<br/>92.4<br/>96.9 | **99.4**<br/>**99.8**<br/>**99.4**<br/>**97.6**<br/>**99.1** | +0.6%<br/>+1.6%<br/>+1.4%<br/>+5.2%<br/>**+2.2%** |
| **Real Robot (Standard Data)** | ID Average Success (%)<br/>OOD Average Success (%) | -<br/>- | -<br/>- | -<br/>- | 69<br/>41 | **81**<br/>**57** | **+12%**<br/>**+16%** |
| **Real Robot (10 Demos / Task)** | ID Average Success (%)<br/>OOD Average Success (%) | -<br/>- | -<br/>- | -<br/>- | 24<br/>10 | **48**<br/>**32** | **+24%**<br/>**+22%** |

### Ablation Study
Ablations on a representative 6-task subset of RoboTwin 2.0 isolate the impact of the Prior Expert configuration and each query component:

| Experimental Variant | Trainable Parameters | Easy (ID) Success (%) | Hard (OOD) Success (%) | Key Mechanism / Failure Note |
|---|---|---|---|---|
| **PriorVLA Full Model** | 0.85B | **77** | **49** | Complete system with frozen PE and all three query groups |
| **w/o PE (Remove Prior Expert)** | 0.85B | 75 | 42 | Disables PE-to-AE motor prior routing (functionally identical to w/o MQ) |
| **Random PE (Randomly Initialized)** | 0.85B | 75 | 43 | Replaces PE with random frozen weights; rules out capacity artifacts |
| **Trainable PE (Unfrozen Prior Expert)**| 1.28B | 73 | 44 | Unfreezes PE to adapt; demonstrates that prior drift degrades generalization |
| **w/o All Queries (No EQ)** | 0.85B | 61 | 28 | Removes query interfaces; severe collapse due to lack of prior routing |
| **w/o SQ (Remove Scene Queries)** | 0.85B | 70 | 30 | Retains MQ & AQ; losing compact scene priors causes massive 19% OOD drop |
| **w/o MQ (Remove Motor Queries)** | 0.85B | 75 | 42 | Retains SQ & AQ; losing frozen motor regularities weakens trajectory robustness |
| **w/o AQ (Remove Action Queries)** | 0.85B | 71 | 43 | Retains SQ & MQ; failure to coordinate dual priors internally impairs control |

### Key Findings
- **Robust OOD generalization driven by preserved priors**: On RoboTwin 2.0 Hard OOD evaluation, fully fine-tuned $\pi_{0.5}$ drops sharply from 67% to 42% (-25%), whereas PriorVLA maintains 53% (+11 points higher). In real-world trials under composite OOD perturbations (lighting, background clutter, position offsets, and table elevation), PriorVLA achieves 57% OOD success with standard data and 32% under 10-shot training, outperforming $\pi_{0.5}$ by 16 and 22 percentage points, respectively.
- **Maximal advantage in low-data regimes**: When trained with only 10 demonstrations per task on real robots, $\pi_{0.5}$ exhibits severe overfitting and collapse (24% ID, 10% OOD). PriorVLA doubles ID performance to 48% and triples OOD success to 32%, demonstrating that frozen priors effectively regularize action synthesis when task data is scarce.
- **Genuine pretrained priors, not structural artifacts**: Replacing the Prior Expert with an untrained random frozen network yields 43% OOD performance (statistically equivalent to removing PE altogether at 42%), confirming that gains stem from pretrained motor representations rather than increased parameter capacity. Moreover, making the Prior Expert trainable drops OOD performance to 44%, confirming that prior stability is strictly required.

## Highlights & Insights
- **Dual-branch architecture for prior preservation**: Rather than compromising between destructive full fine-tuning and parameter-restricted adapters (e.g., LoRA), PriorVLA establishes a read-only prior branch that continuously generates canonical motor representations while delegating physical trajectory updates entirely to the downstream-adapted branch.
- **Unidirectional masked attention routing**: Resolves the classic cross-attention bottleneck where dominant, high-token-count visual features dilute action-space dynamics. Unidirectional block masking forces Motor Queries to attend exclusively to the Prior Expert's internal action states, preserving the purity of motor dynamics.
- **Compute and data efficiency**: Updates only 25% of fine-tuning parameters, integrates seamlessly into standard flow-matching pipelines without auxiliary losses, and reduces training wall-clock time by ~18% relative to full fine-tuning on identical GPU hardware.

## Limitations & Future Work
- **Author-admitted limitations**: Synchronously running the frozen Prior Expert during each flow-matching denoising step introduces moderate inference compute and memory overhead. Additionally, real-world OOD evaluations applied multiple perturbations simultaneously, leaving fine-grained ablation of individual physical factors to future work.
- **Independent observations**: The architecture currently presumes identical action spaces and flow-matching formulations between the Prior and Adaptation Experts; adapting across disparate action dimensions (e.g., extending from 7-DoF arm control to 20+ DoF dexterous hands) would necessitate specialized cross-dimensional projection interfaces.
- **Future directions**: Exploring sparse prior caching (e.g., executing the Prior Expert only at initial denoising timesteps) to reduce inference latency, and generalizing the dual-expert prior preservation concept to autoregressive discrete-token VLA architectures.

## Related Work & Insights
- **vs $\pi_{0.5}$ (Full Fine-tuning)**: $\pi_{0.5}$ optimizes all weights on downstream task data, leading to prior drift and poor OOD resilience. PriorVLA freezes the prior generator as a read-only source, achieving +11% higher OOD success on RoboTwin 2.0 Hard and +22% few-shot OOD success on real robots with 25% trainable parameters.
- **vs Standard Parameter-Efficient Fine-Tuning (PEFT / LoRA / Adapters)**: Conventional PEFT methods constrain weight updates but fail to capture the rich forward-pass representations of the pretrained model. PriorVLA explicitly extracts forward scene and motor priors via dedicated queries.
- **vs Model Merging / Weight Interpolation**: Weight-space merging (e.g., spherical interpolation) attempts post-hoc compromises between pretrained and fine-tuned checkpoints, often losing fine-grained motor skills. PriorVLA instead coordinates representations dynamically in feature space via attention.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers the prior-preserving adaptation paradigm in VLA models via decoupled dual action experts and unidirectional query interfaces]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across bimanual simulation, saturated LIBERO suites, and two real-world robot embodiments across ID/OOD and few-shot regimes]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptional clarity, rigorous mathematical formulations of flow-matching dynamics, and transparent architectural diagrams]
- Value: ⭐⭐⭐⭐⭐ [Provides an elegant, practical, and highly generalizable solution to the pervasive prior-forgetting dilemma in embodied foundation models]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] NoTVLA: Semantics-Preserving Robot Adaptation via Narrative Action Interfaces](notvla_semantics-preserving_robot_adaptation_via_narrative_action_interfaces.md)
- [\[NeurIPS 2026\] CofactVLA: Deconfounding Vision-Language-Action Models via Counterfactual Interventions](https://en.papernotes.org/NeurIPS2026/robotics/cofactvla_deconfounding_vision_language_action_models_via_counterfactual_interve/)
- [\[NeurIPS 2026\] RedVLA: Physical Red Teaming for Vision-Language-Action Models](redvla_physical_red_teaming_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] Failing Forward: Adaptive Failure-Informed Learning for Vision-Language-Action Models](https://en.papernotes.org/NeurIPS2026/robotics/failing_forward_adaptive_failure_informed_learning_for_vision_language_action_mo/)
- [\[NeurIPS 2026\] VLA-Pro: Cross-Task Procedural Memory Transfer for Vision-Language-Action Models](vla-pro_cross-task_procedural_memory_transfer_for_vision-language-action_models.md)

</div>

<!-- RELATED:END -->

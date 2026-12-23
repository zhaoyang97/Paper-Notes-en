---
title: >-
  [Paper Note] ViCuR: Visual Cues as Recoverable Privilege for Multimodal On-Policy Distillation
description: >-
  [EMNLP 2026][Multimodal VLM][On-Policy Distillation] ViCuR resolves the train-test mismatch of answer-side privileged distillation by replacing answer hints with recoverable visual cues, combined with a lightweight sink-token cross-attention module that internally recovers visual evidence during prefill without autoregressive overhead.
tags:
  - "EMNLP 2026"
  - "Multimodal VLM"
  - "On-Policy Distillation"
  - "Privileged Self-Distillation"
  - "Attention Sinks"
date: 2026-11-08
content_hash: 38a8ed5eea4defa0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/multimodal_vlm/vicur_visual_cues_as_recoverable_privilege_for_multimodal_on_policy_distillation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/multimodal_vlm/vicur_visual_cues_as_recoverable_privilege_for_multimodal_on_policy_distillation/) for clean math rendering, diagrams, and cross-venue search.

# ViCuR: Visual Cues as Recoverable Privilege for Multimodal On-Policy Distillation

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.324.pdf)  
**Code**: [https://github.com/tiankanghui/ViCuR](https://github.com/tiankanghui/ViCuR)  
**Area**: Multimodal VLM  
**Keywords**: On-Policy Distillation, Privileged Self-Distillation, Visual Cue Recovery, Attention Sinks, Multimodal Reasoning  
**Web**: [https://en.papernotes.org/EMNLP2026/multimodal_vlm/vicur_visual_cues_as_recoverable_privilege_for_multimodal_on_policy_distillation/](https://en.papernotes.org/EMNLP2026/multimodal_vlm/vicur_visual_cues_as_recoverable_privilege_for_multimodal_on_policy_distillation/)  

## TL;DR
To tackle the train-test mismatch and shortcut imitation caused by answer-side privilege in multimodal on-policy self-distillation, ViCuR reformulates teacher privilege as inference-recoverable visual cues and introduces a lightweight sink-token cross-attention module that internally aggregates visual evidence during prefill without autoregressive decoding overhead or auxiliary text-generation losses.

## Background & Motivation
Multimodal reasoning tasks, such as geometry problem solving, chart analysis, and scientific diagram QA, require models to integrate fine-grained visual perception with multi-step symbolic reasoning. On-policy distillation (OPD) and on-policy self-distillation (OPSD) have emerged as powerful post-training paradigms to boost reasoning capabilities: by having a teacher supervise student rollouts on its self-sampled trajectory distribution, training directly targets the states and error modes encountered at deployment. In OPSD, where teacher and student share the identical model backbone, the teacher is commonly strengthened with privileged training-time information such as reference answers or ground-truth rationales.

However, conditioning teacher supervision on answer-side privilege induces a severe train-test mismatch. Because reference answers and golden rationales are fundamentally unreachable by the student during inference, token-level teacher distributions depend on inaccessible information. Consequently, on-policy distillation often degenerates into fitting answer-aware shortcut patterns rather than teaching the student to ground its reasoning in visual evidence. In student rollouts, this failure mode even manifests as direct lexical leakage of teacher prompt templates (Hint Leakage). In multimodal domains, where correct reasoning must hinge on visible geometry, line lengths, or plot trends, this mismatch severely degrades performance—causing vanilla OPSD to underperform even the un-distilled base model.

This paper's angle of attack is to rethink the nature of teacher privilege in multimodal reasoning: privileged information need not be answer-dependent; instead, it can be grounded entirely in visual evidence already contained in the input image. Because the source of such evidence remains accessible at inference, replacing answer privilege with visual cues bridges the information gap, converting an irreconcilable privilege mismatch into an internal evidence-recovery challenge. **Core idea: replace inaccessible answer-side teacher privilege with inference-recoverable visual cues, and deploy a dedicated sink-token cross-attention module to aggregate visual evidence internally during prefill, eliminating shortcut imitation while preserving the standard inference interface.**

## Method

### Overall Architecture
ViCuR aims to retain privileged teacher advantages while preserving the standard multimodal inference interface $X = (I, Q)$ composed of visual input $I$ and question $Q$. The framework operates via an asymmetric teacher-student scheme. On the teacher side, offline-generated visual cue text $S$ (describing visible geometric elements, labeled measurements, and relationships without solutions or answers) is appended to form privileged input $(X, S)$, yielding teacher policy $p_T(\cdot \mid X, S)$. On the student side, the model observes only the standard input $X$. To internalize cue-level visual evidence without autoregressive cue-generation overhead, a lightweight cue recovery module is integrated at selected Transformer layers. During prefill, a designated sink token (<BOS> or <|im_start|>) queries visual representations through dedicated cross-attention to produce an internal evidence state $\hat{S}$, which is broadcast to all subsequent tokens via causal self-attention. The student samples rollouts $\hat{y} \sim p_\theta(\cdot \mid X)$, and the recovery module is jointly trained end-to-end with the student via token-level advantage-weighted on-policy distillation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input X = (I, Q)"] --> B["Recoverable Visual Privilege<br/>Offline visual cue text S = f(X)"]
    A --> C["Sink-Token Dedicated Cross-Attention<br/>Sink token cross-attends visual states V"]
    B --> D["Teacher Privileged Policy p_T(· | X, S)"]
    C --> E["Internal Hidden Representation S_hat<br/>Causal attention broadcasts to subsequent tokens"]
    E --> F["Student Policy Prediction p_θ(· | X, S_hat)<br/>Rollout trajectory y_hat sampled"]
    D --> G["Task-Driven Implicit Alignment<br/>Advantage-weighted A_n policy gradient update"]
    F --> G
    G --> H["Standard Inference Deployment<br/>Zero autoregressive overhead + standard X"]
```

### Key Designs

**1. Recoverable Visual Privilege: Eliminating Information Gap via Grounded Cues**

Conventional OPSD conditions the teacher on answer-dependent privilege $R$, producing target distributions $p_T(y \mid X, R)$. Information-theoretically, the resulting train-test mismatch is quantified by the conditional mutual information $I(Y_t; R \mid X, Y_{<t}) > 0$. ViCuR replaces $R$ with visual cue text $S$ describing visible elements (e.g., "The diagram shows a circle with two intersecting chords divided into segments $x$, 8, 4, and 6"). Under an idealized deterministic mapping $S = f(X)$, the conditional entropy $H(S \mid X) = 0$, guaranteeing that the conditional mutual information identically vanishes:

$$I(Y_t; S \mid X, Y_{<t}) = H(S \mid X, Y_{<t}) - H(S \mid X, Y_{<t}, Y_t) = 0$$

Under this formulation, the teacher distribution $p_T(\cdot \mid X, S, Y_{<t})$ depends exclusively on information determined by inference-time input $X$. In practice, even when cues generated by an external LLM contain mild stochastic variations ($H(S \mid X) > 0$), they describe exclusively visible evidence rather than target answers, drastically reducing the inaccessible component compared to answer privilege. The problem is thus reframed from an impossible information gap into internal evidence extraction.

**2. Sink-Token Dedicated Cross-Attention: Implicit Evidence Aggregation with Zero Decoding Overhead**

Rather than forcing the student to explicitly generate cue text (which would alter the inference pipeline and add substantial autoregressive latency), ViCuR recovers visual cues internally using an attention-sink mechanism. At selected Transformer layers $\ell$ (inserted every 5 layers), the hidden state of a designated sink token $h_{\text{sink}}^{(\ell)} \in \mathbb{R}^d$ (e.g., the first `<|im_start|>` token in Qwen3-VL) serves as Query, while the visual token representations $V^{(\ell)} \in \mathbb{R}^{m \times d}$ serve as Keys and Values:

$$q^{(\ell)} = h_{\text{sink}}^{(\ell)} W_Q^{(\ell)}, \quad K^{(\ell)} = V^{(\ell)} W_K^{(\ell)}, \quad U^{(\ell)} = V^{(\ell)} W_V^{(\ell)}$$

$$z_{\text{sink}}^{(\ell)} = \text{Attn}\left(q^{(\ell)}, K^{(\ell)}, U^{(\ell)}\right) W_O^{(\ell)}, \quad \tilde{h}_{\text{sink}}^{(\ell)} = h_{\text{sink}}^{(\ell)} + z_{\text{sink}}^{(\ell)}$$

Here $W_Q^{(\ell)}, W_K^{(\ell)}, W_V^{(\ell)}, W_O^{(\ell)}$ are dedicated parameters that isolate cue aggregation from the pretrained self-attention pathway. Because the sink token resides at the sequence origin, its enriched state $\tilde{h}_{\text{sink}}^{(\ell)}$ is naturally visible to all subsequent question and generation tokens via standard causal self-attention. Importantly, this cross-attention executes exclusively during prefill with a single query, incurring only $\mathcal{O}(m)$ computation that scales sub-linearly with visual token length. During autoregressive decoding, the module is entirely inactive, introducing zero per-token decoding overhead.

**3. Task-Driven Implicit Alignment: End-to-End Optimization via Distillation Advantage**

ViCuR eschews auxiliary cue-generation, contrastive, or text-matching losses, training the recovery module $\theta_{\text{sink}}$ entirely under the on-policy distillation objective. For a student-sampled rollout $\hat{y} \sim p_\theta(\cdot \mid X)$, the token-level advantage is defined as:

$$A_n(X, \hat{y}) = \log p_T(\hat{y}_n \mid X, S, \hat{y}_{<n}) - \log p_\theta(\hat{y}_n \mid X, \hat{S}, \hat{y}_{<n})$$

Treating $A_n$ as a stop-gradient scalar $\text{sg}[A_n]$, the distillation policy gradient flowing into the recovery module is:

$$\nabla_{\theta_{\text{sink}}} \mathcal{L}_d = -\mathbb{E}\left[ \frac{1}{|\hat{y}|} \sum_{n=1}^{|\hat{y}|} \text{sg}[A_n(X, \hat{y})] \nabla_{\hat{S}} \log p_\theta(\hat{y}_n \mid X, \hat{S}, \hat{y}_{<n}) \cdot \nabla_{\theta_{\text{sink}}} g(V, Q; \theta_{\text{sink}}) \right]$$

This gradient formulation establishes an implicit task-driven filter: when $A_n > 0$ (the cue-conditioned teacher assigns higher probability to the sampled token), the gradient reinforces the internal visual evidence representation $\hat{S}$; when $A_n < 0$, it suppresses unhelpful representations. Through downstream prediction loss backpropagation, the question $Q$ implicitly guides $\theta_{\text{sink}}$ to select task-relevant visual features from $V$, learning robust visual grounding without spending model capacity on superficial linguistic syntax of cue text.

### Loss & Training
The framework is implemented on VeRL using 8×H200 GPUs. Teacher visual cues are pre-generated offline by Qwen3.5-397B-A17B with strict prompt constraints forbidding reasoning steps and answers. Training is conducted on the Vision R1 training set for 5 epochs (55 steps per epoch, 275 steps total) with batch size 128, learning rate $1 \times 10^{-6}$, and 1 rollout per prompt (compared to 5 rollouts for GRPO baselines). PPO-style importance clipping ensures stable policy optimization. The recovery module adds 100.7M parameters (+4.52%) for Qwen3-VL-2B and 536.9M parameters (+5.77%) for Qwen3-VL-8B.

## Key Experimental Results

### Main Results
Evaluation covers 7 benchmarks across in-domain (Vision R1-Test), near-domain mathematical reasoning (DynaMath, MathVista, WeMath, MathVerse), and out-of-domain multimodal understanding (MMMU-Val, Video-MME) at both 2B and 8B scales under OPSD and stronger-teacher OPD (2B with 8B teacher, 8B with 32B teacher).

| Model & Method | Vision R1-Test | DynaMath | MathVista | WeMath | MathVerse | MMMU-Val | Video-MME | Overall Avg. |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-VL-2B-Instruct** | | | | | | | | |
| Base Model | 23.90 | 53.23 | 61.0 | 31.43 | 39.09 | 51.11 | 58.2 | 45.42 |
| GRPO | 28.17 | 55.49 | 60.8 | 40.19 | 44.90 | 52.00 | 58.0 | 48.51 |
| OPSD (Answer Privilege) | 25.00 | 52.37 | 61.2 | 30.57 | 37.56 | 49.56 | 57.9 | 44.88 |
| **OPSD + ViCuR (Ours)** | **26.58 (+1.58)** | **51.60 (-0.77)** | **63.4 (+2.2)** | **33.90 (+3.33)** | **40.00 (+2.44)** | **49.22 (-0.34)** | **57.8 (-0.1)** | **46.07 (+1.19)** |
| OPD (Vanilla, No Privilege) | 26.34 | 52.87 | 64.4 | 35.71 | 40.56 | 51.00 | 57.6 | 46.93 |
| **OPD + ViCuR (Ours)** | **26.83 (+0.49)** | **52.38 (-0.49)** | **63.6 (-0.8)** | **36.00 (+0.29)** | **42.31 (+1.75)** | **53.30 (+2.30)** | **58.6 (+1.0)** | **47.57 (+0.64)** |
| **Qwen3-VL-8B-Instruct** | | | | | | | | |
| Base Model | 41.22 | 67.13 | 75.8 | 55.33 | 53.40 | 66.56 | 65.9 | 60.76 |
| GRPO | 58.75 | 67.44 | 76.6 | 67.05 | 56.22 | 65.56 | 65.8 | 65.35 |
| OPSD (Answer Privilege) | 42.20 | 65.99 | 73.5 | 43.62 | 52.92 | 62.33 | 66.5 | 58.15 |
| **OPSD + ViCuR (Ours)** | **45.00 (+2.80)** | **67.17 (+1.18)** | **74.1 (+0.6)** | **46.29 (+2.67)** | **53.25 (+0.33)** | **63.33 (+1.00)** | **66.6 (+0.1)** | **59.39 (+1.24)** |
| OPD (Vanilla, No Privilege) | 51.09 | 69.22 | 78.1 | 58.38 | 60.05 | 64.33 | 66.0 | 63.88 |
| **OPD + ViCuR (Ours)** | **52.07 (+0.98)** | **70.70 (+1.48)** | **76.7 (-1.4)** | **60.57 (+2.19)** | **61.55 (+1.50)** | **66.56 (+2.23)** | **66.6 (+0.6)** | **64.96 (+1.08)** |

### Ablation Study
Component breakdown on Geometry3K-test under the OPSD setting (accuracy averaged over the final 100 training steps, with $\Delta$ relative to the answer-based baseline):

| Config | 2B Student Acc (%) | $\Delta$ | 8B Student Acc (%) | $\Delta$ | Note |
|---|---|---|---|---|---|
| OPSD Baseline (Answer Privilege) | 34.14 | — | 52.40 | — | Conventional answer-side privileged self-distillation |
| w/ visual cue | 36.94 | +2.80 | 56.76 | +4.36 | Replaces teacher privilege with visual cues only |
| w/ cue recovery | 35.31 | +1.17 | 52.49 | +0.09 | Adds student cue recovery module under answer privilege |
| **ViCuR (Full Model)** | **38.94** | **+4.80** | **57.05** | **+4.65** | Visual cue teacher + sink-token cue recovery |

Computational efficiency benchmarks on a single H200 GPU demonstrate that under large-image input (1,821 total tokens, 1,782 visual tokens), prefill time increases by only +7.0% for 2B (68.79ms $\rightarrow$ 73.60ms) and +4.3% for 8B (129.20ms $\rightarrow$ 134.71ms), while per-token autoregressive decoding latency remains virtually identical (2B: 18.18ms vs 16.68ms; 8B: 23.36ms vs 21.55ms).

### Key Findings
- **Answer-side privilege degrades self-distillation**: Conventional OPSD underperforms the un-distilled base model at both 2B (44.88 vs 45.42) and 8B (58.15 vs 60.76) due to train-test mismatch; ViCuR reverses this failure, outperforming the base model at 2B and lifting 8B by +1.24 over OPSD.
- **Visual cues provide the dominant gain**: Swapping answer privilege for visual cues yields standalone improvements of +2.80 (2B) and +4.36 (8B) on Geometry3K. Pairing visual cues with the internal recovery module unlocks full synergy (+4.80 and +4.65).
- **Substantial suppression of hint leakage**: In student rollouts, explicit generation of the teacher "[Hint]" token escalates severely in baseline OPSD (reaching 3,743 samples and 44,453 occurrences by epoch 5 at 8B), whereas ViCuR suppresses it to 2,424 samples and 17,976 occurrences, and stays near zero under OPD+ViCuR (44 samples, 47 occurrences).
- **Orthogonal synergy with teacher scaling**: Under cross-scale OPD, 8B student distilled from a 32B teacher achieves an impressive +6.88 gain on Geometry3K, alongside +2.23 on MMMU-Val, verifying that inference-recoverable privilege and teacher scaling reinforce each other effectively.

## Highlights & Insights
- **Reframing privilege from answer leakage to recoverable visual priors**: Formally proving that deterministic visual cues zero out conditional mutual information, solving the long-standing dilemma between privileged teacher strength and train-test distributional drift.
- **Attention sink cross-attention for zero-decoding-latency recovery**: Exploiting natural attention sinks during prefill to inject visual representations in a single forward pass, completely bypassing expensive autoregressive text-generation pipelines.
- **Advantage-modulated implicit representation learning**: Training the visual recovery module entirely via the sign and magnitude of token-level policy advantage, eliminating cumbersome multi-task auxiliary losses and text syntax modeling.

## Limitations & Future Work
- **Dependency on offline cue generation fidelity**: The framework assumes high-quality teacher visual cues; if the offline generator hallucinates non-existent geometric relations or misses salient visual features, supervisory noise propagates to distillation.
- **Parameter capacity and potential over-fitting at larger scale**: The 8B recovery module adds 536.9M parameters (+5.77%), which showed slight sensitivity to source-domain cue formats on cross-benchmark transfer; parameter-efficient variants (e.g., LoRA) and phased optimization are promising remedies.
- **Restricted gains on arithmetic-heavy tasks**: Improvements are concentrated in geometry and diagram grounding rather than purely symbolic or numerical arithmetic tasks (e.g., portions of MathVista), reflecting that the primary benefit stems from visual evidence alignment.

## Related Work & Insights
- **vs. Conventional OPSD (e.g., Self-Distilled Reasoner)**: Conventional methods inject reference answers or rationales into the teacher, inducing shortcut memorization; ViCuR restricts privilege to visible image evidence, eliminating the train-test gap.
- **vs. Explicit Rationale Distillation (e.g., Distilling Step-by-Step)**: Traditional multi-task methods mandate explicit student rationale generation, inflating rollout length and latency; ViCuR internalizes evidence into prefill hidden activations.
- **vs. Pure RL Alignment (e.g., GRPO)**: While GRPO avoids teacher prompt mismatch, it requires multi-rollout sampling ($n=5$) and offers sparse reward signals; ViCuR provides dense, token-level visual grounding supervision with a single rollout per prompt.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Brilliantly reformulates privilege as recoverable visual cues and solves internal evidence aggregation via sink-token cross-attention.]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive evaluations across 7 diverse benchmarks, 2 model scales, token log-prob dynamics, hint leakage audits, and cross-attention heatmaps.]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous theoretical framing, crystal-clear motivation, and meticulous experimental analysis.]
- Value: ⭐⭐⭐⭐⭐ [Offers a clean, high-impact recipe for multimodal reasoning alignment and on-policy distillation.]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Visual-Advantage On-Policy Distillation for Vision-Language Models](../../NeurIPS2026/multimodal_vlm/visual-advantage_on-policy_distillation_for_vision-language_models.md)

</div>

<!-- RELATED:END -->

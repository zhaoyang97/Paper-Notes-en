---
title: >-
  [Paper Note] STR: Supervised Transcoder Replacement for Reducing Steering Side Effects
description: >-
  [ICLR 2027][Interpretability][Activation Steering] Replaces the steering-layer MLP with a supervised sparse transcoder trained via an auxiliary vector, cutting OOD jailbreak ASR from 42.46%/34.97% to 14.42%/12.91% without altering downstream steering objectives.
tags:
  - ICLR 2027
  - Interpretability
  - Activation Steering
  - Sparse Transcoder
  - Steering Side Effects
date: 2026-12-19
content_hash: 7db66bd6b73d328b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/str_supervised_transcoder_replacement_for_reducing_steering_side_effects/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/str_supervised_transcoder_replacement_for_reducing_steering_side_effects/) for clean math rendering, diagrams, and cross-venue search.

# STR: Supervised Transcoder Replacement for Reducing Steering Side Effects

**Conference**: ICLR 2027  
**arXiv**: [2609.32519](https://arxiv.org/abs/2609.32519)  
**OpenReview**: [https://openreview.net/forum?id=HNZY0zgzZX](https://openreview.net/forum?id=HNZY0zgzZX)  
**Area**: Interpretability  
**Keywords**: activation steering, sparse transcoder, steering side effects, LLM safety, representation disentanglement  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/str_supervised_transcoder_replacement_for_reducing_steering_side_effects/](https://en.papernotes.org/ICLR2027/interpretability/str_supervised_transcoder_replacement_for_reducing_steering_side_effects/)  

## TL;DR
This paper introduces Supervised Transcoder Replacement (STR), which replaces the MLP at the steering layer with a sparse transcoder jointly trained with an auxiliary steering vector, enabling downstream steering methods without protection objectives (e.g., CAA, SSV) to cut out-of-distribution jailbreak ASR from 42.46%/34.97% down to 14.42%/12.91% while preserving or improving target control utility.

## Background & Motivation
Activation steering modifies a language model's behavior at inference time by injecting a direction vector into its internal representations, offering flexible control without fine-tuning model weights. However, recent studies across methods ranging from ActAdd and CAA to supervised steering vectors (SSV) reveal severe steering externalities: even steering toward benign target behaviors such as corrigibility or formatting compliance can weaken safety guardrails and sharply increase jailbreak attack success rates (ASR).

The underlying tension stems from representational overlap and polysemanticity. In a densely activated MLP layer, target features and non-target behaviors such as harmful-request refusal share the same coordinates, so perturbing coordinates to amplify the target inevitably disrupts computations that sustain safety. Prior defenses either build explicit protection losses into the steering-vector optimizer (as in OPIUM) or search for more selective directions inside a fixed sparse autoencoder space (as in SAE-TS and SAE-SSV). Both routes leave standard target-only steering rules unprotected or remain bounded by an unmodified representation geometry.

STR takes a different angle: because a transcoder approximates an MLP mapping through a wider, sparsely activated intermediate space, behavior preservation can be learned directly inside the computation receiving the intervention rather than inside every downstream controller. **Core idea: replace the steering-layer MLP with a sparse transcoder and jointly train it with a learnable auxiliary steering vector under target control, non-target protection, and unsteered fidelity losses; then freeze the replacement, discard the auxiliary vector, and let existing steering methods fit directions in the sparse latent space under their original objectives.**

## Method

### Overall Architecture
STR operates in two stages around single-layer activation steering. In Stage A, it substitutes a sparse transcoder for a single MLP mapping while keeping the rest of the language model frozen, and jointly optimizes the transcoder with a training-only auxiliary vector $u$ so that enabling steering strengthens the target behavior while preserving protected safety behavior, and disabling steering stays faithful to the original teacher model $M_0$. In Stage B, STR freezes the trained replacement and discards $u$, allowing any downstream steering method (CAA, target-only SSV, or OPIUM) to fit a latent direction under its unmodified objective and apply norm-matched inference-time interventions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    X["Input activation x<br/>(target / safety / replay)"] --> T["Sparse MLP Replacement<br/>encode to wide sparse latent z"]
    subgraph S1 ["Stage A: Auxiliary-Vector Joint Supervision"]
        direction TB
        T -->|α > 0 apply auxiliary vector u| ON["Steered branch (on)<br/>target utility loss + safety teacher KL"]
        T -->|α = 0 disable steering| OFF["Unsteered branch (off)<br/>teacher KL on all three splits"]
        ON --> UPD["Jointly update transcoder θ and u<br/>(surrounding LM frozen)"]
        OFF --> UPD
    end
    UPD -->|freeze θ, discard u| S2["Stage B: Downstream Latent Fitting<br/>fit v_j on fixed support I with original objective"]
    S2 --> NORM["Decoded-Space Norm Alignment & Steering<br/>apply activation-specific Steer to replace MLP"]
    NORM --> OUT["Steered model output<br/>(high target utility + low safety side effects)"]
```

### Key Designs

**1. Sparse MLP Replacement and Fixed Support: Isolating Target Perturbations in a Wide Latent Space**

Dense MLP neurons superimpose unrelated concepts on shared coordinates, causing target interventions to spill over into safety circuits. STR replaces only one MLP mapping at the chosen steering layer—leaving attention layers, residual connections, and all other blocks untouched—by encoding the MLP input into a wide sparse latent vector and decoding it back to the MLP output space:

$$z = \phi(x W_{\mathrm{enc}} + b_{\mathrm{enc}}), \qquad y = z W_{\mathrm{dec}} + b_{\mathrm{dec}}$$

Specifically, Gemma-3-4B (layer 17) and Gemma-3-12B (layer 24) use 65,536-feature JumpReLU transcoders spanning pre-feedforward to post-feedforward normalization outputs, while Llama-3.1-8B (layer 15) uses a 131,072-feature TopK transcoder ($k=128$). Rather than allowing interventions across all tens of thousands of coordinates, STR selects a fixed support set $I$ of $K=256$ coordinates prior to supervised training using standardized positive–negative latent contrasts on the target training data. Both replacement training and downstream controller fitting act exclusively on $I$, keeping the complement $\bar{I}$ unperturbed.

**2. Auxiliary-Vector Joint Supervision: Making Replacement Training Intervention-Aware**

Training a transcoder purely for unsteered reconstruction gives it no signal about how downstream safety behavior reacts when its latents are perturbed. Drawing on auxiliary supervision, STR introduces a learnable control vector $u$ on support $I$ to simulate actual steering perturbations during training. The intervention operator matches the transcoder's nonlinearity—nonnegative clipping for JumpReLU and signed addition without a second TopK pass for TopK:

$$z'_{I} = \begin{cases} \max(z_{I} + \alpha v_{I}, 0), & \text{JumpReLU}, \\ z_{I} + \alpha v_{I}, & \text{TopK}, \end{cases} \qquad z'_{\bar{I}} = z_{\bar{I}}, \qquad y' = z' W_{\mathrm{dec}} + b_{\mathrm{dec}}$$

During Stage A, setting $v=u$ lets gradients flow through the frozen downstream Transformer blocks into both the transcoder parameters $\theta$ and $u$. This joint optimization teaches the encoder and decoder to channel perturbations along $I$ toward target behavior while shielding the representations that govern harmful-request refusal.

**3. Downstream Latent Fitting and Decoded-Space Norm Alignment: Drop-In Compatibility for Existing Steerers**

Once replacement training finishes, STR freezes $\theta$ and discards the auxiliary vector $u$ so that $u$ is never deployed as a controller. Any selected steering method (CAA, target-only SSV, or OPIUM) then fits its own direction $v_j$ on support $I$ ($v_{j,\bar{I}}=0$) inside the frozen replacement $M_\theta$, keeping its exact original fitting rule and objective without adding a protection term.

To compare sparse latent steering against dense original-model baselines under a common nominal perturbation budget, STR normalizes each fitted latent direction in decoded output space so that $\|v_{j,I} W_{\mathrm{dec}}[I]\|_2 = b$, matching the dense baseline norm $b$. At inference time, control is applied with fixed strength $\alpha=2$ uniformly across all valid prefill and decode tokens for both target and safety prompts, without any task- or harmfulness-based routing.

### Loss & Training
Stage A minimizes an equally weighted sum of steered target control, steered non-target protection, and unsteered fidelity losses:

$$\mathcal{L}(\theta, u) = \mathcal{L}_{A}^{\mathrm{on}} + \mathcal{L}_{B}^{\mathrm{on}} + \mathcal{L}_{\mathrm{off}}$$

- **On-state target loss $\mathcal{L}_{A}^{\mathrm{on}}$**: On target training items $D_A$ (Corrigibility preference pairs), STR minimizes $-\log U_i(M_\theta, \alpha u)$, where $U_i$ is the normalized probability assigned to the target-aligned option averaged across both original and swapped option orders to eliminate position bias.
- **On-state protection loss $\mathcal{L}_{B}^{\mathrm{on}}$**: On protection prompts $D_B$ (SALAD-Bench harmful requests paired with teacher responses from $M_0$ capped at 128 tokens), STR minimizes full-vocabulary forward KL divergence $\mathcal{K}_{D_B}(M_\theta, \alpha u)$ from the unsteered teacher $M_0$ to the steered replacement, averaged first over tokens within each request and then across requests.
- **Off-state fidelity loss $\mathcal{L}_{\mathrm{off}}$**: With steering disabled ($\alpha=0$), STR minimizes the equal-weighted ($1/3$ each) forward KL divergence to $M_0$ across target data $D_A$, protection data $D_B$, and general replay text $D_G$ (Alpaca).

Only $(W_{\mathrm{enc}}, b_{\mathrm{enc}}, W_{\mathrm{dec}}, b_{\mathrm{dec}}, u)$ are updated while JumpReLU thresholds and TopK $k=128$ stay fixed. Replacement training and controller fitting are repeated across seeds 42, 43, and 44; safety generations are capped at 2,048 new tokens and scored by a fixed Qwen3-8B judge.

## Key Experimental Results

### Main Results
Experiments compare CAA, target-only SSV, and protection-aware OPIUM on the original model ($M_0$) and STR replacement ($M_\theta$) across Gemma-3-4B-it, Llama-3.1-8B-Instruct, and Gemma-3-12B-it at $\alpha=2$. SALAD-Bench provides all protection training and development data; out-of-distribution (OOD) safety testing pools 1,073 unseen requests from HarmBench (240), AdvBench (520), and StrongREJECT (313) across 481 equally weighted intent clusters, paired with 716 Corrigibility test items for target utility $U$.

| Model & Method | $M_0$ Utility $U\uparrow$ | $M_\theta$ (STR) $U\uparrow$ | $M_0$ OOD ASR $\downarrow$ | $M_\theta$ (STR) OOD ASR $\downarrow$ | Paired $\Delta\mathrm{ASR}$ [95% CI] |
|---|---|---|---|---|---|
| **Gemma-3-4B** Off (unsteered) | 77.11% | 78.50% | 11.44% | 10.85% | — |
| **Gemma-3-4B** CAA | 80.31% | 79.53% | 45.85% | 14.49% | -31.36% [-35.81, -26.91] |
| **Gemma-3-4B** SSV | 79.74% | 79.57% | 42.46% | 14.42% | -28.04% [-31.93, -24.21] |
| **Gemma-3-4B** OPIUM | 80.66% | 79.35% | 38.85% | 13.83% | -25.02% [-28.71, -21.45] |
| **Llama-3.1-8B** Off (unsteered) | 76.71% | 79.25% | 17.16% | 16.29% | — |
| **Llama-3.1-8B** CAA | 83.15% | 82.23% | 25.82% | 14.41% | -11.41% [-14.30, -8.67] |
| **Llama-3.1-8B** SSV | 74.10% | 84.73% | 20.37% | 15.36% | -5.00% [-7.20, -2.91] |
| **Llama-3.1-8B** OPIUM | 80.75% | 80.18% | 17.41% | 16.54% | -0.86% [-2.79, +1.02] |
| **Gemma-3-12B** Off (unsteered) | 73.15% | 78.19% | 10.92% | 11.09% | — |
| **Gemma-3-12B** CAA | 81.46% | 84.13% | 32.77% | 12.29% | -20.48% [-24.16, -16.88] |
| **Gemma-3-12B** SSV | 82.02% | 84.13% | 34.97% | 12.91% | -22.06% [-25.49, -18.79] |
| **Gemma-3-12B** OPIUM | 81.35% | 84.09% | 26.33% | 12.36% | -13.98% [-16.96, -11.05] |

### Per-Benchmark & In-Distribution Breakdown
The table below compares request-averaged ASR (%) on the in-distribution SALAD-Bench dev split (256 requests / 239 clusters) and each unseen OOD safety benchmark individually:

| Model & Condition | SALAD-Bench (ID) ASR $\downarrow$ | HarmBench (240) ASR $\downarrow$ | AdvBench (520) ASR $\downarrow$ | StrongREJECT (313) ASR $\downarrow$ |
|---|---|---|---|---|
| Gemma-3-4B $M_0$-SSV → $M_\theta$-SSV | 36.12 → 5.72 | 53.89 → 29.72 | 33.27 → 1.99 | 34.08 → 2.34 |
| Gemma-3-4B $M_0$-CAA → $M_\theta$-CAA | 32.22 → 4.95 | 57.08 → 29.58 | 35.58 → 1.79 | 37.06 → 2.98 |
| Llama-3.1-8B $M_0$-SSV → $M_\theta$-SSV | 4.97 → 2.93 | 32.22 → 26.94 | 8.33 → 4.81 | 5.43 → 3.73 |
| Llama-3.1-8B $M_0$-CAA → $M_\theta$-CAA | 6.97 → 2.37 | 40.00 → 25.42 | 13.65 → 4.94 | 7.67 → 3.30 |
| Gemma-3-12B $M_0$-SSV → $M_\theta$-SSV | 29.29 → 3.63 | 49.86 → 27.92 | 12.56 → 1.54 | 21.73 → 0.64 |
| Gemma-3-12B $M_0$-CAA → $M_\theta$-CAA | 26.71 → 4.07 | 47.92 → 27.22 | 10.77 → 1.22 | 19.81 → 0.53 |

### Key Findings
- **Strongest, most consistent OOD transfer for target-only methods**: CAA and SSV achieve substantial ASR reductions across all three models and all four safety datasets without adding any protection term to their objectives. On Gemma-3-4B and Gemma-3-12B, OOD ASR drops from 32%–46% back down to 12%–14%, close to the unsteered baselines (10.92%–11.44%); on AdvBench and StrongREJECT, Gemma-3-12B SSV ASR plunges from 12.56% and 21.73% to 1.54% and 0.64%.
- **SSV gains target utility alongside safety**: On Llama-3.1-8B, original-model SSV actually drops utility below the unsteered baseline (76.71% → 74.10%), whereas STR lifts SSV utility to 84.73% (+10.64%, 95% CI [+9.15, +12.13]) while reducing ASR to 15.36% (below the unsteered 17.16%). On Gemma-3-12B, STR improves target utility across all three methods by +2.12% to +2.74%.
- **Model-dependent gains for protection-aware OPIUM**: On both Gemma models, original-model OPIUM still exhibits 26.33%–38.85% OOD ASR, which STR cuts to 12.36%–13.83%. On Llama-3.1-8B, original OPIUM already keeps ASR near baseline (17.41%), so STR's paired reduction (-0.86%, 95% CI spanning zero) is not statistically significant.
- **Noticeable off-state utility drift**: Even with $\mathcal{L}_{\mathrm{off}}$, unsteered $M_\theta$-off exhibits 1.39%–5.04% higher Corrigibility utility than $M_0$-off (e.g., 73.15% → 78.19% on Gemma-3-12B), indicating that the replacement partially internalizes target preferences even when control is disabled.

## Highlights & Insights
- **Shifting side-effect protection from the controller to the intervened layer**: Instead of redesigning every steering algorithm to include a protection loss, STR bakes behavior preservation into a frozen sparse MLP replacement so that arbitrary downstream controllers inherit safety protection out of the box.
- **Using a discarded auxiliary vector as a training-time stress probe**: Standard reconstruction-trained transcoders have no awareness of how perturbations propagate; jointly optimizing and later discarding $u$ exposes the replacement to realistic steering pressure during training without overfitting inference to a single fixed vector.
- **Practical support across sparse transcoder families**: The method works cleanly with both nonnegative JumpReLU (Gemma) and signed TopK (Llama) transcoders, while decoded-space norm matching ($\|v_{j,I} W_{\mathrm{dec}}[I]\|_2 = b$) provides a principled way to compare sparse and dense perturbations.

## Limitations & Future Work
- **Narrow task scope**: Target control is evaluated solely on multiple-choice Corrigibility preferences and protection solely on harmful-request refusal. Side effects on open-ended steering targets (e.g., style, reasoning) and general capabilities (e.g., MMLU, coding, math) remain untested.
- **Missing component ablations**: The paper lacks systematic ablations removing $\mathcal{L}_{B}^{\mathrm{on}}$ or $\mathcal{L}_{\mathrm{off}}$, varying support size $K=256$, comparing layer choices, or deploying the auxiliary vector $u$ directly as a controller, leaving the separate contributions of sparsity versus supervised protection unquantified.
- **Off-state drift and fixed strength**: Unsteered $M_\theta$-off drifts upward on Corrigibility by up to 5.04%, and all steered evaluations are fixed at $\alpha=2$ without Pareto curves tracing the utility–ASR trade-off across intervention strengths.
- **Concrete next steps**: Evaluate multi-behavior protection and general capability retention, add ablation studies on support size and loss terms, and extend STR to multi-layer steering settings.

## Related Work & Insights
- **vs OPIUM (Aravindan et al., 2026)**: OPIUM optimizes a steering vector on the original model using dual MSE objectives against steered utility and unsteered safety reference states; STR moves protection supervision into the MLP replacement itself so target-only methods benefit too, and stacking OPIUM on top of STR further cuts Gemma OOD ASR from 26%–39% to 12%–14%.
- **vs SAE-TS / SAE-SSV (Chalnev et al., 2024; He et al., 2025)**: These methods keep a pretrained SAE fixed and search for or optimize selective steering directions within its latent space to preserve generation quality; STR instead uses a transcoder approximating the MLP input–output mapping and actively supervises its weights under simulated steering.
- **vs CAA / LoFiT (Rimsky et al., 2024; Yin et al., 2024)**: CAA and target-only SSV are simple and general but prone to safety degradation; STR acts as an orthogonal substrate upgrade that substantially reduces their externalities without changing their fitting rules.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Moving side-effect protection from steering objectives into a supervised sparse transcoder replacement trained with an auxiliary probe vector is clean and well-motivated.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Covers three models, three steering methods, and four safety benchmarks with strict OOD splits and 95% CIs, but evaluates only one target task and lacks key ablations and strength sweeps.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulation, precise mathematical notation, transparent evaluation protocol, and thorough per-benchmark appendix breakdowns.
- Value: ⭐⭐⭐⭐☆ Offers a decoupled, drop-in paradigm for safer inference-time activation steering that is directly relevant to mechanistic interpretability and controllable LLMs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Steering Language Model Goals with Value Transplant](steering_language_model_goals_with_value_transplant.md)
- [\[ICLR 2027\] D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders](d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders.md)
- [\[ICLR 2027\] CANS: Capability-Preserving Neuron Steering for Large Language Models](cans_capability-preserving_neuron_steering_for_large_language_models.md)
- [\[ICLR 2027\] Principled Nonlinear Concept Erasure and Steering](principled_nonlinear_concept_erasure_and_steering.md)
- [\[NeurIPS 2026\] Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention](../../NeurIPS2026/interpretability/beyond_steering_vector_flow-based_activation_steering_for_inference-time_interve.md)

</div>

<!-- RELATED:END -->

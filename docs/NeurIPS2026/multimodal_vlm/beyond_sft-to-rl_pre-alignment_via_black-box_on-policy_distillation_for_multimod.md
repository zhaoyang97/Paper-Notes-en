---
title: >-
  [Paper Note] Beyond SFT-to-RL: Pre-alignment via Black-box On-policy Distillation for Multimodal RL
description: >-
  [NeurIPS 2026][Multimodal VLM][Large Multimodal Models] Addressing the severe distributional drift introduced by standard SFT that distorts both visual perception and reasoning in multimodal models, PRISM introduces a black-box adversarial on-policy distillation stage between SFT and RLVR with a decoupled MoE discriminator, achieving significant downstream RL performance gains.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Large Multimodal Models"
  - "Reinforcement Learning"
  - "On-Policy Distillation"
  - "Mixture-of-Experts Discriminator"
  - "Distribution Alignment"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_sft-to-rl_pre-alignment_via_black-box_on-policy_distillation_for_multimod/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_sft-to-rl_pre-alignment_via_black-box_on-policy_distillation_for_multimod/) for clean math rendering, diagrams, and cross-venue search.

# Beyond SFT-to-RL: Pre-alignment via Black-box On-policy Distillation for Multimodal RL

**Conference**: NeurIPS 2026  
**arXiv**: [2604.28123](https://arxiv.org/abs/2604.28123)  
**OpenReview**: [https://openreview.net/forum?id=NrU0jOBYTv](https://openreview.net/forum?id=NrU0jOBYTv)  
**Paper**: [https://arxiv.org/abs/2604.28123](https://arxiv.org/abs/2604.28123)  
**Code**: [https://github.com/XIAO4579/PRISM](https://github.com/XIAO4579/PRISM)  
**Area**: Multimodal Large Language Models  
**Keywords**: Large Multimodal Models, Reinforcement Learning, On-Policy Distillation, Mixture-of-Experts Discriminator, Distribution Alignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_sft-to-rl_pre-alignment_via_black-box_on-policy_distillation_for_multimod/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_sft-to-rl_pre-alignment_via_black-box_on-policy_distillation_for_multimod/)  

## TL;DR
Addressing the severe distributional drift introduced by standard SFT that distorts both visual perception and reasoning in multimodal models, PRISM introduces a black-box adversarial on-policy distillation stage between SFT and RLVR with a decoupled MoE discriminator, achieving significant downstream RL performance gains.

## Background & Motivation
Large multimodal models (LMMs) have demonstrated remarkable capabilities in complex visual reasoning, scientific diagram understanding, and mathematical problem-solving. The predominant post-training recipe relies on a two-stage paradigm: models are first initialized through offline supervised fine-tuning (SFT) on curated multimodal demonstrations, followed by online reinforcement learning with verifiable rewards (RLVR) such as GRPO, DAPO, or GSPO to boost task-specific reasoning performance. Under this formulation, SFT is assumed to anchor a strong reasoning prior in the parameter space, while RLVR refines and activates this prior through online exploration.

However, recent studies reveal a counterintuitive failure mode: offline SFT frequently introduces severe distributional drift rather than pure capability improvement. Standard offline SFT minimizes a token-level cross-entropy loss over static teacher demonstrations, treating process traces and final outcomes uniformly. This uniform token imitation fails to capture process consistency and simultaneously displaces the base model's native favorable distributions. When models already possess strong pre-trained reasoning priors, forced imitation of an external demonstration distribution degrades their inherent strengths. In multimodal scenarios, this problem becomes even more acute and fundamentally heterogeneous: visual grounding errors and deductive reasoning breakdowns degrade along distinct trajectories. Perception flaws introduce corrupted premises that compound throughout subsequent reasoning steps, leading online RL optimization to start from an already compromised distribution and get trapped in suboptimal modes.

Directly connecting SFT to RLVR forces online exploration to compensate for an inherently warped initialization. Furthermore, high-quality multimodal supervision is increasingly obtained from commercial black-box models whose internal logits are inaccessible, rendering divergence-based distillation impractical. The paper's key insight is to repurpose on-policy distillation (OPD) from a terminal training objective into an explicit intermediate pre-alignment stage. **Core idea: insert an explicit distribution-alignment stage between SFT and RLVR using black-box adversarial on-policy distillation with a Mixture-of-Experts (MoE) discriminator, decoupling perceptual and logical corrective signals without requiring teacher logits to provide a faithful policy initialization for downstream RL.**

## Method

### Overall Architecture
PRISM (PRe-alignment via black-box on-policy dIStillation for Multimodal reinforcement learning) extends the standard two-stage pipeline into a disciplined three-stage post-training pipeline:
1. **Stage 1: Cold-Start SFT**. Fine-tune the pre-trained multimodal backbone on a combined corpus of 1.37M samples (107K high-quality hard reasoning samples distilled from Gemini 3 Flash with dense visual grounding, plus 1.26M public demonstrations) to enforce a structured output format comprising visual captioning `<caption>`, step-by-step reasoning `<think>`, and final answer `<answer>`.
2. **Stage 2: Distribution Alignment via OPD**. Starting from the SFT checkpoint, freeze external teacher dependencies and set up a Mixture-of-Experts (MoE) discriminator containing dedicated perception ($D_v$) and reasoning ($D_r$) experts. Optimize an adversarial minimax game where the discriminator learns to distinguish policy rollouts from supervision demonstrations, while the policy maximizes the MoE reward without restrictive KL penalties toward the SFT baseline.
3. **Stage 3: Downstream RLVR**. Initialize downstream online RL using the distribution-aligned policy checkpoint, transition from the learned discriminator to deterministic verifiable rewards ($r_v = r_{\text{acc}} + r_{\text{fmt}}$), and train with algorithms such as GRPO, DAPO, or GSPO on a difficulty-filtered subset.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input x<br/>(Image + Text Query)"] --> B["Stage 1: Cold-Start SFT<br/>1.37M demonstrations regularize output structure"]
    B --> C["Stage 2: Adversarial Distribution Pre-alignment<br/>Policy on-policy rollout y⁻"]
    C --> D["MoE Dual-Expert Discriminator<br/>Perception expert Dv + Reasoning expert Dr"]
    D -->|Decoupled group-normalized advantages Aᵢ| E["Policy Optimization (No KL penalty)<br/>Aligns to high-fidelity supervision distribution"]
    E --> F["Stage 3: Downstream RLVR<br/>Verifiable rewards (Accuracy + Format)"]
    F --> G["Final High-Performance Multimodal Policy π*"]
```

### Key Designs

**1. Structured Decoupling and Mixture-of-Experts (MoE) Discriminator: Resolving Multimodal Heterogeneous Drift**
Errors in multimodal reasoning typically stem from two fundamentally disparate mechanisms: visual perception hallucinations (misinterpreting visual components, spatial relations, or chart values) versus logical deductive breakdowns (contradictory steps, arithmetic errors). A monolithic scalar reward collapses these two signals, causing gradient interference when one dimension improves while the other regresses. PRISM explicitly decomposes the response $y$ into a visual description $c$ and a reasoning trace $t$. The discriminator is instantiated as an MoE model with top-2 routing over four lightweight backbones, separating evaluation into a perception expert $D_v(x, c)$ and a reasoning expert $D_r(x, t)$. The combined discriminator reward is computed as:
$$r(x, y) = \alpha \cdot D_v(x, c) + (1 - \alpha) \cdot D_r(x, t)$$
where $\alpha$ balances perceptual grounding against reasoning validity (set to 0.5 by default). This decoupled architecture provides targeted, non-conflicting corrective gradients for both error modes.

**2. Logit-Free Black-Box Adversarial On-Policy Game: Eliminating Proprietary Teacher Dependency**
Standard on-policy distillation techniques require access to the teacher's next-token logits or full probability distributions, which are unavailable for leading commercial models such as Gemini 3 Flash. PRISM casts distribution alignment as a two-player minimax game between the policy generator $G_\theta$ and the MoE discriminator $D_\phi$:
$$\min_{\theta}\max_{\phi} \;\mathbb{E}_{(x, y^+) \sim \mathcal{T},\, y^- \sim G_\theta(\cdot \mid x)} \Big[ r_\phi(x, y^+) - r_\phi(x, y^-) \Big]$$
Both discriminator experts are continuously co-trained on current policy rollouts, preventing reward staleness and reward hacking common in static reward models. Crucially, PRISM completely discards the token-level KL divergence penalty against the initial SFT checkpoint (setting the KL coefficient to 0), enabling the policy parameters to freely break away from the compromised, drifted SFT state.

**3. Group-Normalized Policy Optimization and Difficulty-Calibrated Curriculum: Smooth Transition to RLVR**
To reliably update the policy without ground-truth correctness labels during the adversarial alignment phase, PRISM samples a group of $N$ rollouts $\{y_i^-\}_{i=1}^N$ ($N=16$) per prompt from the current policy, scores each with the MoE discriminator, and computes group-normalized advantages:
$$A_i = \frac{r(x, y_i^-) - \operatorname{mean}\left(\{r(x, y_j^-)\}_{j=1}^N\right)}{\operatorname{std}\left(\{r(x, y_j^-)\}_{j=1}^N\right)}$$
After 500 alignment steps, the checkpoint serves as initialization for Stage 3 RLVR. To ensure sample efficiency and prevent wasted compute on trivial or unsolvable tasks, PRISM conducts difficulty-based curriculum filtering on the 6K reserved samples, retaining only the ~2K problems where the aligned policy achieves an empirical pass rate in $[0.2, 0.8]$. Training then proceeds under verifiable accuracy $r_{\text{acc}}$ and format $r_{\text{fmt}}$ rewards (weighted 0.8:0.2).

### Loss & Training
1. **Discriminator Loss**: Using reference pairs $y^+ = (c^+, t^+)$ from supervision pool $\mathcal{T}$ and policy generations $y^- = (c^-, t^-)$, each expert is updated via the Bradley-Terry preference loss:
   $$\mathcal{L}_{D_k} = -\mathbb{E}_{(x, y^+, y^-) \sim \mathcal{T}} \left[ \log \sigma \left( D_k(x, y_k^+) - D_k(x, y_k^-) \right) \right], \quad k \in \{v, r\}$$
   Both expert losses are jointly minimized to update discriminator parameters.
2. **Policy Loss**: The policy parameters $\theta$ are updated via GRPO using the normalized advantages $A_i$. The optimizer is AdamW with a constant learning rate of $1\times 10^{-6}$, global batch size 4, rollout temperature 1.0, and 500 alignment steps.
3. **RLVR Phase**: Starting from the aligned checkpoint, verifiable reward $r_v(x, y) = 0.8 \cdot r_{\text{acc}} + 0.2 \cdot r_{\text{fmt}}$ replaces the discriminator, batch size increases to 32, max response length expands to 8192 tokens, and policy optimization runs for 1500 steps.

## Key Experimental Results

### Main Results
Evaluated on Qwen3-VL-4B and Qwen3-VL-8B across four mathematical reasoning benchmarks (MathVista, MathVerse, MathVision, WeMath) and three general multimodal benchmarks (MMMU, MMMU-Pro, HallusionBench):

| Benchmark | Metric | Qwen3-VL-4B<br/>SFT→GRPO | Qwen3-VL-4B<br/>PRISM+GRPO (Gain) | Qwen3-VL-8B<br/>SFT→GRPO | Qwen3-VL-8B<br/>PRISM+GRPO (Gain) |
|---|---|---|---|---|---|
| MathVista (testmini) | Acc (%) | 75.7 | 77.9 (+2.2) | 75.9 | 78.3 (+2.4) |
| MathVerse (testmini) | Acc (%) | 64.5 | 68.6 (+4.1) | 66.9 | 71.3 (+4.4) |
| MathVision (testmini) | Acc (%) | 35.5 | 45.4 (+9.9) | 37.1 | 52.0 (+14.9) |
| WeMath (testmini) | Acc (%) | 77.8 | 82.9 (+5.1) | 79.7 | 86.4 (+6.7) |
| MMMU (val) | Acc (%) | 60.1 | 64.1 (+4.0) | 62.6 | 66.6 (+4.0) |
| MMMU-Pro (overall) | Acc (%) | 47.3 | 49.7 (+2.4) | 48.8 | 53.3 (+4.5) |
| HallusionBench | Acc (%) | 72.0 | 74.8 (+2.8) | 71.9 | 77.2 (+5.3) |
| **Average (Avg.)** | **Acc (%)** | **61.8** | **66.2 (+4.4)** | **63.3** | **69.3 (+6.0)** |

### Ablation Study
Ablations on Qwen3-VL-4B with GRPO isolating key architectural and pipeline choices:

| Setting | Avg. Acc (%) | MathVision | WeMath | Impact vs. Full PRISM |
|---|---|---|---|---|
| **PRISM (Full Pipeline)** | **66.2** | **45.4** | **82.9** | **Reference** |
| Dense 4B Discriminator | 62.8 | 41.8 | 76.9 | -3.4 (Conflated perception and reasoning gradients) |
| Text-Only Discriminator | 62.3 | 42.8 | 76.8 | -3.9 (Superficial parrot alignment without visual grounding) |
| w/o Stage 1 SFT | 49.4 | 25.9 | 55.7 | -16.8 (Extreme distribution gap causes adversarial collapse) |
| w/o Stage 2 Alignment | 61.8 | 35.5 | 77.8 | -4.4 (Standard SFT→RLVR baseline) |
| SFT Data Scale (107K only) | 62.5 | 43.1 | 76.9 | -3.7 (Inadequate cold-start prior burdens alignment) |

### Key Findings
1. **Alignment shapes distribution, not instantaneous accuracy**: The intermediate checkpoint after Stage 2 alignment scores 57.2% on 4B and 59.3% on 8B, essentially flat compared to the raw SFT checkpoint (56.8% / 58.1%). Distribution alignment reshapes the latent reasoning structures and visual grounding descriptions without overfitting to answers, and its true potential is fully unlocked during subsequent RLVR.
2. **SFT drift penalizes stronger base models more heavily**: Applying standard SFT to Qwen3-VL-8B causes average accuracy to collapse from 63.3% to 58.1% (-5.2 points). Vanilla SFT→GRPO merely claws back to 63.3%, wasting the RL potential. In contrast, PRISM+GRPO achieves 69.3%, outperforming the original Instruct baseline by +6.0 points.
3. **Improved token efficiency**: PRISM+GRPO achieves higher benchmark accuracy while generating fewer output tokens per response across MathVision, MathVerse, and MMMU-Pro, indicating that pre-alignment eliminates verbose, wandering reasoning patterns.

## Highlights & Insights
- **Repositioning OPD as an intermediate pre-alignment stage**: Rather than treating on-policy distillation as an end-stage replacement for SFT or RL, PRISM establishes it as a vital bridge that repairs distributional drift before online exploration begins.
- **Decoupled perception and reasoning MoE discriminator**: Resolves the multi-modal credit assignment challenge by preventing perceptual hallucinations and logical leaps from mutually corrupting reward feedback.
- **Independence from proprietary teacher internals and downstream RL choices**: Functions completely without teacher logits via sample-level minimax games, delivering consistent gains across GRPO, DAPO, and GSPO.

## Limitations & Future Work
- **Increased training overhead**: Requires concurrent GPU allocation for both generator and MoE discriminator during alignment, adding 500 adversarial update steps.
- **Reliance on structured output formatting**: Explicit parsing of `<caption>` and `<think>` tags limits direct application to unstructured conversational settings.
- **Absence of continuous distribution divergence metrics**: Empirical verification currently relies on structural proxies (step count and caption items) rather than exact latent manifold divergence metrics.

## Related Work & Insights
- **vs. VOLD (Bousselham et al., 2025)**: VOLD integrates logit-based on-policy distillation from text-only teachers directly into a combined GRPO loss; PRISM decouples alignment into a standalone intermediate stage, eliminates logit dependencies via adversarial games, and uses dedicated multimodal MoE experts.
- **vs. Perception-R1 (Xiao et al., 2025) & PERL (Zhang et al., 2025a)**: While these methods introduce perception-aware rewards during RLVR, they still initialize RL directly from a drifted SFT model; PRISM corrects the foundational distributional distortion before RLVR begins.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First work to reposition black-box adversarial OPD as an intermediate pre-alignment bridge between SFT and multimodal RLVR.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across two model scales (4B/8B), three RL algorithms, and seven multimodal reasoning benchmarks with granular ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative progression, mathematically sound formulations, and high-clarity diagrams.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, highly generalizable solution to the widespread problem of SFT-induced degradation in reasoning foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Beyond SFT-to-RL: Pre-Alignment via Black-Box On-Policy Distillation for Multimodal LLMs](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_sft_to_rl_pre_alignment_via_black_box_on_policy_distillation_for_multimod/)
- [\[NeurIPS 2026\] Visual-Advantage On-Policy Distillation for Vision-Language Models](visual-advantage_on-policy_distillation_for_vision-language_models.md)
- [\[NeurIPS 2026\] Towards On-Policy Data Evolution for Visual-Native Multimodal Deep Search Agents](towards_on-policy_data_evolution_for_visual-native_multimodal_deep_search_agents.md)
- [\[NeurIPS 2026\] TRACER: Verifiable Generative Provenance for Multimodal Tool-Using Agents](tracer_verifiable_generative_provenance_for_multimodal_tool-using_agents.md)
- [\[NeurIPS 2026\] OpenSearch-VL: An Open Recipe for Frontier Multimodal Search Agents](opensearch-vl_an_open_recipe_for_frontier_multimodal_search_agents.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] PRPO: Perception-Reinforced Policy Optimization via Token-Level Dynamic Advantage Reshaping
description: >-
  [NeurIPS 2026][Others][Multimodal RL] Perception-Reinforced Policy Optimization (PRPO) introduces Robust Visual Dependency (RVD) and Perceptual Advantage Reshaping (PAR) to dynamically amplify sparse pivotal perceptual tokens, resolving the perceptual credit assignment bottleneck in LVLMs.
tags:
  - NeurIPS 2026
  - Others
  - Multimodal RL
  - Vision-Language Model
  - Credit Assignment
date: 2026-10-30
content_hash: 52a1b9c8d3e4f5a6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage/) for clean math rendering, diagrams, and cross-venue search.

# PRPO: Perception-Reinforced Policy Optimization via Token-Level Dynamic Advantage Reshaping

**Conference**: NeurIPS 2026  
**arXiv**: [2606.08708](https://arxiv.org/abs/2606.08708)  
**OpenReview**: [https://openreview.net/forum?id=EBgHiMRxW5](https://openreview.net/forum?id=EBgHiMRxW5)  
**Area**: Others  
**Keywords**: Multimodal Reinforcement Learning, Vision-Language Models, Credit Assignment, Visual Dependency, Policy Optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage/)  

## TL;DR
To tackle the coarse-grained credit assignment bottleneck where sparse visual tokens are overwhelmed by language priors in multimodal reasoning, PRPO introduces Robust Visual Dependency (RVD) via dual-perturbation probing and Perceptual Advantage Reshaping (PAR) via an S-shaped synaptic gating curve, delivering significant gains across seven benchmarks.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) combined with group-relative optimization algorithms like GRPO has unlocked extraordinary reasoning capabilities in large language models. Naturally, researchers have sought to adapt this paradigm to large vision-language models (LVLMs) to tackle visual-mathematical and multi-step geometric problem solving. However, existing multimodal RL algorithms predominantly inherit foundational designs from text-only domains: they assign a single scalar trajectory-level outcome reward to the final response and broadcast an identical advantage value across every generated token in the reasoning trajectory.

This coarse credit assignment encounters a fundamental structural mismatch in multimodal reasoning. A complex multimodal reasoning trajectory typically spans hundreds or thousands of tokens, but only a sparse subset of these tokens represents pivotal perceptual decisions grounded in visual evidence—such as geometric coordinates, specific numerical readings, or spatial labels. Detailed error analyses on Qwen2.5-VL-7B over the MathVerse benchmark reveal that failures rarely stem from logical deduction incapacity; rather, they overwhelmingly originate from early-stage perceptual misreadings that cascade into fatal errors. Under uniform advantage broadcasting, these sparse perceptual tokens suffer from severe gradient dilution: their critical learning signals are drowned out by dominant language priors and ubiquitous template tokens, teaching models to produce fluent superficial reasoning chains while neglecting visual grounding.

The core challenge lies in isolating and appropriately weighting these sparse perceptual tokens without amplifying brittle noise or inducing optimization collapse. Naive visual sensitivity metrics mistakenly amplify high-frequency pixel jitter, while abruptly zeroing out non-perceptual tokens destroys foundational linguistic competence. **Core idea: quantify Robust Visual Dependency (RVD) by pairing strong semantic corruption with weak semantic preservation to filter out brittle anchors, and apply an S-shaped synaptic activation curve (PAR) to dynamically reshape trajectory advantages into token-level weights, amplifying pivotal visual signals while retaining stable gradient floors for language reasoning.**

## Method

### Overall Architecture
PRPO targets long-horizon multimodal reasoning tasks where the model receives an image $I$ and a textual question $q$, autoregressively generating an output trajectory $o = (o_1, \dots, o_T)$. The framework operates through four interconnected phases: first, candidate trajectories (rollouts) are sampled for each prompt to record action probability distributions; second, dual-perturbation probing computes the Robust Visual Dependency (RVD) for each token; third, Perceptual Advantage Reshaping (PAR) nonlinearly maps RVD into dynamic token-level advantage weights via a synaptic S-shaped gating function; finally, policy parameters are updated via an asymmetric clipped surrogate objective.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input<br/>Image I + Text Query q"] --> B["Candidate Trajectory Sampling<br/>Group Rollouts"]
    B --> C["Robust Visual Dependency RVD<br/>Strong Corruption + Weak Invariance Probing"]
    C --> D["Dynamic Perceptual Advantage Reshaping PAR<br/>S-shaped Synaptic Non-linear Mapping"]
    D --> E["Asymmetric Trust-Region Policy Update<br/>Token-level Clipped Surrogate"]
```

### Key Designs

**1. Robust Visual Dependency: Dual-Perturbation Synergy to Filter Brittle Anchors**

Identifying tokens causally grounded in visual evidence begins with testing output sensitivity under a strong information-corrupting perturbation $\mathcal{P}_{\text{str}}$ (e.g., random patch masking). This yields the Visual Dependency metric ($S_t$):
$$S_t \coloneqq D_{\text{KL}}\big(\pi_{\theta}(\cdot \mid I, q, o_{<t}) \,\|\, \pi_{\theta}(\cdot \mid \mathcal{P}_{\text{str}}(I), q, o_{<t})\big)$$
From an information-theoretic view, $S_t$ bounds the pointwise mutual information (PMI) between the token and visual evidence. However, empirical analysis uncovers "Brittle Anchors"—tokens with high $S_t$ that are merely hyper-sensitive to numerical noise rather than robust semantics. To eliminate these spurious signals, PRPO introduces a weak, information-preserving perturbation $\mathcal{P}_{\text{wk}}$ (infinitesimal pixel jitter $\bm{\delta} \sim \mathcal{N}(0, \sigma^2 I)$ leaving semantics invariant), defining Visual Inconsistency ($S'_t$):
$$S'_t \coloneqq D_{\text{KL}}\big(\pi_{\theta}(\cdot \mid I, q, o_{<t}) \,\|\, \pi_{\theta}(\cdot \mid \mathcal{P}_{\text{wk}}(I), q, o_{<t})\big)$$
Geometrically, $S'_t$ measures the local curvature of the policy manifold via the Fisher Information Matrix; sharp curvature indicates extreme vulnerability to imperceptible noise. Truly pivotal perceptual tokens must exhibit high dependency ($S_t \uparrow$) alongside low inconsistency ($S'_t \downarrow$). PRPO synthesizes both into the Robust Visual Dependency index:
$$\text{RVD}_t = S_t \cdot \text{ReLU}\left(1 - \frac{S'_t}{S_t + \eta}\right)$$
where $\eta$ serves as a numerical stability threshold. The ReLU gate zeroes out tokens in the brittle regime ($S'_t \ge S_t$) while fully preserving the true perceptual anchors ($S'_t \ll S_t$).

**2. Dynamic Perceptual Advantage Reshaping: Synaptic Gating with Non-Zero Floors**

Directly multiplying raw $\text{RVD}_t$ with advantages induces severe training instability: because over 75% of tokens have near-zero RVD, naive scaling causes gradient starvation across non-perceptual reasoning tokens, triggering representation collapse. To overcome this, PRPO designs a differentiable, bounded transformation $\mathcal{T}(x)$ inspired by biological synaptic activation functions:
$$\mathcal{T}(x) = m + \frac{M - m}{1 + \exp\left(-k \cdot (x - \mu)\right)}$$
The curve is governed by four interpretable parameters: the activation threshold $\mu$ (set to the 25th percentile of RVD), the upper saturation bound $M$ (set to 4.0), the activation sharpness $k$ (set to 2.0), and the lower suppression floor $m$ (set to 0.10). By reshaping trajectory advantage $\hat{A}_i$ into token-level advantage:
$$\hat{A}_t^{i, \text{PAR}} = \hat{A}_i \cdot \mathcal{T}(\text{RVD}_t^i)$$
the policy selectively amplifies tokens exceeding perceptual relevance threshold $\mu$ while strictly guaranteeing $m > 0$, preserving stable gradient signals for foundational language reasoning.

### Loss & Training
The reshaped advantages $\hat{A}_t^{i, \text{PAR}}$ are integrated into an asymmetric clipped surrogate objective with global token-length normalization:
$$\mathcal{J}_{\text{PRPO}}(\theta) = \mathbb{E}\left[\frac{1}{\sum_{i=1}^G |o^i|} \sum_{i=1}^G \sum_{t=1}^{|o^i|} \min\left(r_t^i(\theta) \hat{A}_t^{i, \text{PAR}}, \,\text{clip}\big(r_t^i(\theta), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}}\big) \hat{A}_t^{i, \text{PAR}}\right)\right]$$
where the importance sampling ratio is $r_t^i(\theta) = \frac{\pi_\theta(o_t^i \mid I, q, o_{<t}^i)}{\pi_{\theta_{\text{old}}}(o_t^i \mid I, q, o_{<t}^i)}$, and clipping thresholds are set to $\epsilon_{\text{low}} = 0.20$ and $\epsilon_{\text{high}} = 0.28$. The policy is trained on ViRL39K for 2 epochs using AdamW with a constant learning rate of $1\times 10^{-6}$, 8 rollouts per prompt, and a maximum response length of 2048 tokens.

## Key Experimental Results

### Main Results
Evaluated across seven challenging multimodal benchmarks (Geo3K, MathVista, We-Math, MMK12, MathVerse, MathVerse$_V$, LogicVista, MMMU-Pro), PRPO establishes new SOTA performance across both 3B and 7B scales.

| Model / Method | Geo3K | MathVista | We-Math | MMK12 | MathVerse | LogicVista | MMMU-Pro | MathVerse$_V$ | AVG |
|---|---|---|---|---|---|---|---|---|---|
| **3B Models** | | | | | | | | | |
| Qwen2.5-VL-3B (Base) | 18.8 | 46.4 | 29.8 | 37.1 | 33.8 | 30.8 | 19.3 | 30.1 | 30.7 |
| + GRPO | 28.7 | 59.3 | 58.9 | 57.2 | 55.3 | 38.1 | 25.7 | 52.3 | 46.9 |
| + DAPO | 31.2 | 60.9 | 60.0 | 66.8 | 56.3 | 40.7 | 28.4 | 53.1 | 49.7 |
| + PAPO-D | 35.7 | 62.5 | 62.7 | 64.1 | 60.5 | 41.7 | 28.8 | 57.7 | 51.7 |
| + VPPO | 35.8 | 63.6 | 61.4 | 65.3 | 61.3 | 42.0 | 28.8 | 58.1 | 52.1 |
| **+ PRPO (Ours)** | **37.3** | **65.3** | **63.9** | **66.9** | **62.7** | **44.9** | **30.3** | **60.7** | **54.0** |
| **7B Models** | | | | | | | | | |
| Qwen2.5-VL-7B (Base) | 36.7 | 63.6 | 46.7 | 43.3 | 39.5 | 42.0 | 25.2 | 34.3 | 41.4 |
| + GRPO | 40.2 | 65.5 | 68.1 | 72.3 | 66.5 | 45.6 | 35.2 | 61.7 | 56.9 |
| + DAPO | 35.9 | 61.9 | 58.5 | 75.9 | 55.6 | 37.1 | 29.0 | 51.0 | 50.6 |
| + PAPO-D | 44.1 | 67.5 | 68.3 | 80.6 | 68.6 | 46.7 | 36.3 | 64.9 | 59.6 |
| + VPPO | 44.4 | 70.5 | 68.9 | 80.1 | 71.0 | 47.5 | 38.8 | 65.5 | 60.8 |
| **+ PRPO (Ours)** | **46.9** | **72.2** | **70.8** | **82.8** | **72.2** | **49.7** | **38.8** | **66.3** | **62.5** |

### Ablation Study
Ablations on Qwen2.5-VL-7B demonstrate the essential contributions of individual components in the PRPO framework.

| Config | Geo3K | MathVista | We-Math | MMK12 | MathVerse | LogicVista | MMMU-Pro | MathVerse$_V$ | AVG | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| Full Model (PRPO) | **46.9** | **72.2** | **70.8** | **82.8** | **72.2** | **49.7** | **38.8** | **66.3** | **62.5** | Full pipeline |
| w/o VI (no inconsistency penalty) | 44.8 | 71.0 | 69.2 | 80.5 | 71.3 | 48.1 | 38.6 | 65.8 | 61.2 | Unfiltered brittle noise degrades grounding |
| w/o PAR (no synaptic reshaping) | 43.9 | 69.9 | 68.4 | 79.5 | 70.2 | 46.9 | 38.1 | 65.0 | 60.2 | Unbounded weights collapse language representations |
| DAPO Baseline | 35.9 | 61.9 | 58.5 | 75.9 | 55.6 | 37.1 | 29.0 | 51.0 | 50.6 | Uniform trajectory credit assignment |

### Key Findings
- **Synergistic Dual Perturbations Are Essential**: Dropping the Visual Inconsistency penalty (w/o VI) causes a 1.3% drop in average accuracy. Word-cloud analysis shows high lexical overlap (e.g., numbers, geometric terms) between true anchors and brittle noise, proving single-metric KL cannot distinguish genuine perception from stochastic fragility. Removing PAR (w/o PAR) degrades performance further to 60.2%, demonstrating the need for bounded S-shaped gating.
- **Superior Sample Efficiency Under Equal Wall-Clock Budgets**: When matched to the exact training time of 38.2 hours, DAPO reaches only 48.9% (stagnating completely), while PRPO achieves 60.2%. The computational overhead of calculating RVD is vastly outweighed by the accelerated convergence and high-quality gradient directions.
- **Concise Reasoning Trajectories**: Case studies show that by grounding perceptual anchors correctly from the start, PRPO eliminates repetitive backtracking and self-doubt loops, resulting in notably shorter and cleaner CoT reasoning chains.

## Highlights & Insights
- **Dual Information-Theoretic and Geometric Grounding**: PRPO theoretically links strong corruption KL to Pointwise Mutual Information (PMI) lower bounds and weak jitter KL to Fisher Information Matrix local curvature, offering an elegant mathematical formalization of perceptual robustness.
- **Synaptic Sigmoidal Gating Avoids Dead Zones**: The smooth logistic curve with bounded suppression ($m = 0.10$) and saturation ($M = 4.0$) resolves the classic dilemma between gradient dilution (uniform weighting) and gradient starvation (binary masking).
- **Plug-and-Play Algorithm Design**: PRPO modifies advantage formulation without requiring auxiliary value networks, making it easily adaptable to any modern group-based policy gradient infrastructure.

## Limitations & Future Work
- **Training Computational Overhead**: Computing RVD requires auxiliary forward passes over perturbed visual inputs during rollout evaluation, increasing wall-clock cost compared to standard vanilla GRPO.
- **Sensitivity of Visual Perturbation Style**: Patch masking works well for natural images and diagrams, but fine-grained document/OCR reasoning may require semantics-preserving adaptive masking to avoid distorting dense text layouts.

## Related Work & Insights
- **vs PAPO**: PAPO incorporates perception-aware signals but still broadcasts scalar advantages uniformly across all sequence tokens, leaving gradient dilution unsolved; PRPO conducts dynamic token-level advantage reshaping.
- **vs VPPO**: VPPO shapes rewards at the trajectory level using single-metric visual dependency, risking the amplification of brittle numerical artifacts; PRPO incorporates dual-metric RVD and continuous synaptic gating to ensure stability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decouples robust visual perception from brittle noise using dual perturbations and introduces S-shaped token advantage reshaping.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation across 7 benchmarks, dual model scales (3B/7B), equal-budget runtime comparisons, and complete parameter ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivations, coherent motivation, and meticulous diagnostic analysis.
- Value: ⭐⭐⭐⭐⭐ Directly addresses credit assignment in multimodal RLVR, providing a principled foundation for future multimodal reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Visual-Advantage On-Policy Distillation for Vision-Language Models](visual-advantage_on-policy_distillation_for_vision-language_models.md)
- [\[NeurIPS 2026\] ReToken: Improving Long-Context VLMs with Visual Retrieval Token](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/retoken_improving_long_context_vlms_with_visual_retrieval_token/)
- [\[NeurIPS 2026\] I-Perceive: A Foundation Model for Vision-Language Active Perception](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/i_perceive_a_foundation_model_for_vision_language_active_perception/)
- [\[NeurIPS 2026\] Dynamic Resolution Routing for Efficient Egocentric Grounding](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/dynamic_resolution_routing_for_efficient_egocentric_grounding/)
- [\[NeurIPS 2026\] SenseBench: A Benchmark for Remote Sensing Low-Level Visual Perception and Description in Large Vision-Language Models](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/sensebench_a_benchmark_for_remote_sensing_low-level_visual_perception_and_descri/)

</div>

<!-- RELATED:END -->

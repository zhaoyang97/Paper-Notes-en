---
title: >-
  [Paper Note] AVIS: Adaptive Test-Time Scaling for Vision–Language Models
description: >-
  [NeurIPS 2026][VLM Reasoning][vision-language models] To tackle the severe memory and compute inflation caused by visual context prefilling and long chain-of-thought generation in vision-language models, AVIS introduces a training-free $O(N)$ Key Diversity Visual (KDV) pruning rule coupled with a lightweight difficulty predictor under shared-prefill inference, substantially cutting FLOPs and latency while outperforming the vanilla baseline across diverse multimodal benchmarks…
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "vision-language models"
  - "test-time scaling"
  - "visual token pruning"
  - "adaptive inference"
  - "self-consistency"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/avis_adaptive_test-time_scaling_for_visionlanguage_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/avis_adaptive_test-time_scaling_for_visionlanguage_models/) for clean math rendering, diagrams, and cross-venue search.

# AVIS: Adaptive Test-Time Scaling for Vision–Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2606.11576](https://arxiv.org/abs/2606.11576)  
**OpenReview**: [https://openreview.net/forum?id=k6TG2sm2Hc](https://openreview.net/forum?id=k6TG2sm2Hc)  
**Paper**: [https://arxiv.org/abs/2606.11576](https://arxiv.org/abs/2606.11576)  
**Code**: [https://avis-vlm.github.io/](https://avis-vlm.github.io/)  
**Area**: VLM Reasoning  
**Keywords**: vision-language models, test-time scaling, visual token pruning, adaptive inference, self-consistency  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/avis_adaptive_test-time_scaling_for_visionlanguage_models/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/avis_adaptive_test-time_scaling_for_visionlanguage_models/)  

## TL;DR
To tackle the severe memory and compute inflation caused by visual context prefilling and long chain-of-thought generation in vision-language models, AVIS introduces a training-free $O(N)$ Key Diversity Visual (KDV) pruning rule coupled with a lightweight difficulty predictor under shared-prefill inference, substantially cutting FLOPs and latency while outperforming the vanilla baseline across diverse multimodal benchmarks.

## Background & Motivation
As vision-language models evolve from basic visual captioning and recognition engines into sophisticated visual reasoners, chain-of-thought prompting and reasoning-oriented post-training via reinforcement learning have enabled models to produce detailed step-by-step rationales. However, these capabilities come with steep inference costs: high-resolution imagery and multi-frame video inputs generate massive visual token sequences that bloat the prefilling FLOPs and KV-cache memory, while inference-time search strategies such as Best-of-N and self-consistency compound decoding compute across multiple trajectories. Under constrained real-world deployment budgets, dynamically allocating resources—spending minimal compute on straightforward instances while scaling compute for demanding queries without sacrificing accuracy—has become a central challenge in visual reasoning.

Existing efficiency and scaling techniques typically optimize "seeing" (Visual Context Scaling, VCS) and "thinking" (Visual Reasoning Scaling, VRS) in isolation. Token pruning and compression frameworks discard visual tokens to optimize single-pass decoding latency, neglecting how subsequent reasoning rollouts depend on subtle visual details; conversely, test-time reasoning scaling works treat the visual context as static and scale sampling trajectories or reasoning length uniformly, which burns disproportionate decoding compute. This separation produces an inefficient compute allocation: full contexts are retained despite severe spatiotemporal visual redundancy, while reasoning budgets are over-allocated to trivial examples or wasted on inherently unsolvable ones.

The core tension is that while scaling reasoning trajectories is powerful, repeating large visual prefilling steps is prohibitively expensive, whereas pruning visual tokens frees up precisely the memory and prefill bandwidth required to support multiple parallel reasoning chains. **Core idea: formulate multimodal inference as a joint, sample-dependent compute allocation problem across visual context scaling and reasoning search, pruning visual redundancy before prefilling via training-free Key Diversity Visual (KDV) pruning and adaptively concentrating rollout budgets on intermediate, solvable instances via a lightweight difficulty predictor under shared-prefill inference.**

## Method

### Overall Architecture
AVIS formulates inference as a constrained optimization problem, learning an adaptive sample-dependent policy $\pi(x) = (\rho(x), K(x))$ that assigns a visual token retention ratio $\rho$ and rollout count $K$ to each multimodal query $x = (I, Q)$ while keeping overall compute below the baseline. Given visual embeddings $E_v$ from the vision encoder, AVIS first applies training-free Key Diversity Visual (KDV) pruning, discarding redundant background tokens based on multi-head key diversity before language model prefilling. Concurrently, a lightweight difficulty predictor estimates the query solvability probability directly from $E_v$ and maps it to a discrete rollout budget $K \in \{1, 3, 5, 7\}$. Finally, the language model executes a single shared prefill pass over the compact visual prefix and prompt to construct the KV cache, across which $K$ parallel chain-of-thought trajectories are decoded and aggregated via majority voting.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input<br/>Image/Video I + Query Q"] --> B["Vision Encoder Extracts Embeddings Ev"]
    B --> C["Key Diversity Visual Pruning KDV<br/>Filter background tokens via angular distance"]
    B --> D["Lightweight Difficulty Predictor<br/>Estimate solvability and assign rollouts K"]
    C --> E["Shared Prefill Builds KV Cache<br/>Compact visual prefix + text prompt"]
    D --> F["Adaptive Self-Consistency<br/>Parallel CoT rollouts reusing KV cache"]
    E --> F
    F --> G["Majority Voting Aggregation<br/>Final reasoned prediction"]
```

### Key Designs

**1. Key Diversity Visual (KDV) Pruning: Training-Free $O(N)$ Context Compression**

Existing importance-based token pruning techniques often reconstruct dense attention matrices at selected transformer layers, which introduces substantial runtime overhead, breaks hardware-optimized kernels like FlashAttention, and triggers out-of-memory errors on long video sequences. Clustering and graph-reduction approaches similarly suffer from $O(N^2)$ quadratic complexity. To circumvent these bottlenecks, KDV introduces a training-free visual token selection criterion grounded in attention-key diversity. It exploits the insight that redundant, uninformative visual tokens (such as plain backgrounds) exhibit high directional alignment with the mean key vector across heads, whereas salient visual anchors diverge significantly.

In practice, KDV normalizes the attention key $\hat{k}_{h,i}$ of visual token $i$ in head $h$ and computes its cosine similarity against the head's mean key vector $\mu(\hat{K}_h)$. The retention score $r_i$ is computed as the negative average cosine similarity across all $H$ attention heads:

$$r_i = -\frac{1}{H}\sum_{h=1}^{H}\operatorname{CosSim}\left(\mu(\hat{K}_{h}),\hat{k}_{h,i}\right)$$

Rather than enforcing a rigid global pruning quota, AVIS applies an angular threshold $\tau$ (default $\pi/4$), retaining only tokens whose multi-head angular divergence exceeds $\tau$, defined as $S_{\tau}(x) = \{i \mid r_i \ge -\cos(\tau)\}$. Because this calculation involves only a single pass to compute head means and element-wise dot products, it runs in linear $O(n_v)$ time. Crucially, pruning takes place before the language model stack, producing a compact visual prefix that drastically reduces prefill FLOPs and KV-cache footprints for all subsequent rollouts.

**2. Solvability Difficulty Predictor: Inverted-U Marginal Utility Budgeting**

Uniformly scaling chain-of-thought rollouts across all inputs yields diminishing returns and wastes decoding compute. Formally, letting $p(x)$ denote the single-trajectory success probability under independent identical distribution assumptions, the probability of obtaining the correct answer under self-consistency with majority voting is:

$$P_{\mathrm{SC}}(p,K) = \sum_{j=\lceil(K+1)/2\rceil}^{K}\binom{K}{j}p^{j}(1-p)^{K-j}$$

This relationship demonstrates an inverted-U marginal utility profile: when $p(x) \approx 1$, the instance is already trivial and single-pass greedy decoding ($K=1$) suffices; when $p(x) < 0.5$, majority voting cannot overcome systematic bias and may even degrade performance; the primary gains from scaling $K$ occur strictly in the intermediate, hard-but-solvable regime.

AVIS trains a lightweight auxiliary network (consisting of 1D Conv, GroupNorm, SiLU, global average pooling, and a shallow MLP) operating directly on visual embeddings $E_v$. Requiring only $\sim 6$ GFLOPs (less than 0.1% of total inference compute), it predicts the solvability probability $\hat{p}(x)$. A calibrated piecewise-constant binning policy then deterministically maps $\hat{p}(x)$ to discrete rollout actions $K \in \{1, 3, 5, 7\}$, assigning $K=1$ to the extreme easy and extreme hard cases while concentrating $K=5$ and $K=7$ on the high-gain intermediate spectrum.

**3. Shared-Prefill Engine Synergy: Reallocating Context Savings into Search**

In autoregressive multimodal serving, the main barrier to parallel sampling is the memory footprint and prefill latency of duplicating context states. Under shared-prefill inference, total compute decomposes into one vision pass $F_v(I)$, one prefill pass $F_{\mathrm{pre}}(\rho n_v, n_q)$, and $K$ parallel autoregressive decoding passes:

$$F_{K}(I,Q) = F_{v}(I) + F_{\mathrm{pre}}(\rho n_v, n_q) + \sum_{k=1}^{K}F_{\mathrm{dec}}(\rho n_v, n_q, T_k)$$

By pruning visual tokens by $\approx 75\%$ via KDV before prefilling, AVIS cuts prefill operations roughly in half and dramatically shrinks the memory required for the prefix KV cache. The GPU memory previously monopolized by a single full visual context is repurposed to host $K$ parallel decoding streams. AVIS thus achieves a favorable compute trade-off, substituting expensive visual redundancy with high-value reasoning diversity.

### A Worked Example
Consider a multimodal geometry problem from MathVista:
1. **Visual Context Pruning**: The original diagram contains 1,280 visual tokens. Uniform background regions and grid patterns exhibit low angular separation from the mean key vector ($<\pi/4$) and are dropped by KDV, while tokens covering geometric curves, angle annotations, and coordinate labels are preserved, yielding 320 tokens ($\rho \approx 25\%$).
2. **Difficulty Prediction & Budgeting**: The lightweight prediction head evaluates the visual embedding sequence and estimates solvability at $\hat{p}(x) = 0.58$. This falls squarely within the intermediate bin $[b_2, b_3)$, triggering an allocation of $K=7$ rollouts. Conversely, for a trivial object categorization query ($\hat{p}(x) = 0.94$), the policy outputs $K=1$.
3. **Shared-Prefill Execution & Voting**: The 320 retained visual tokens combined with the textual prompt are prefilled once to establish the shared KV cache. The engine then branches out 7 parallel CoT reasoning paths with `<think>` tags. Five paths converge on coordinates $(2, 3)$ while two experience calculation drift; majority voting selects the plurality answer $(2, 3)$, successfully recovering the correct solution.

## Key Experimental Results

### Main Results
Evaluated on Qwen2.5-VL-7B across 12 image and 6 video benchmarks, with inference FLOPs normalized against the Vanilla baseline ($\rho=0, K=1$). Lower #F indicates reduced compute.

| Category | Benchmark | Vanilla (K=1) | Fixed Prune (ρ=75%, K=1) | Fixed Scaling (ρ=0, K=5) | AVIS (Adaptive) | FLOPs #F (AVIS) |
|---|---|---|---|---|---|---|
| Math Reasoning | MathVista | 67.5 | 66.6 | 70.5 | **68.1** | 0.46 |
| Math Reasoning | MathVerse | 57.5 | 55.7 | 62.9 | **58.9** | 0.45 |
| Math Reasoning | MathVision | 22.4 | 22.3 | 27.0 | **25.0** | 0.78 |
| Document VQA | DocVQA | 81.43 | 76.79 | 89.71 | **87.71** | 0.32 |
| Multi-discipline | MMMU-Pro | 42.62 | 40.54 | 45.68 | **43.10** | 0.68 |
| Comprehensive VQA | MME | 2263 | 2227 | 2386 | **2364** | 0.42 |
| Visual Perception | CVBench | 70.6 | 70.5 | 74.9 | **73.1** | 0.43 |
| Hallucination | POPE | 84.3 | 83.9 | 84.9 | **84.5** | 0.38 |
| Video Reasoning | Video-MME | 65.2 | 62.8 | 70.0 | **65.8** | 0.32 |
| Video Temporal | TempCompass | 73.6 | 72.4 | 79.0 | **76.2** | 0.28 |
| Deep Video Reasoning | Video-TT | 35.2 | 36.4 | 36.8 | **37.6** | 0.29 |
| Video Perception | MVBench | 56.2 | 54.5 | 59.8 | **57.8** | 0.46 |

### Ablation Study
Table A evaluates one-axis versus dual-axis adaptation, while Table B compares AVIS with fixed configurations under matched FLOP budgets ($\sim 45\%$ of baseline).

**Table A: Single-Axis vs. Joint Dual-Axis Adaptation (Qwen2.5-VL-7B)**

| Configuration | MathVision (Score / #F) | MME (Score / #F) | DocVQA (Score / #F) | CVBench (Score / #F) | Note |
|---|---|---|---|---|---|
| Vanilla Baseline ($\rho=0, K=1$) | 22.4 / 1.00 | 2263 / 1.00 | 81.40 / 1.00 | 70.6 / 1.00 | Full visual context, single-pass greedy |
| Fixed Joint ($\rho=75\%, K=5$) | 22.3 / 1.04 | 2373 / 0.58 | 83.97 / 0.36 | 74.3 / 0.55 | Static pruning ratio and fixed rollouts |
| Adapt-VCS only (Adapt-$\rho, K=5$) | 24.9 / 1.05 | 2347 / 0.52 | 84.70 / 0.35 | 73.8 / 0.53 | Dynamic KDV threshold, fixed rollouts |
| Adapt-VRS only ($\rho=75\%$, Adapt-$K$) | 25.3 / 0.83 | 2280 / 0.41 | 86.20 / 0.31 | 73.2 / 0.49 | Fixed 75% pruning, dynamic rollouts |
| **AVIS (Joint Adaptive)** | **25.0 / 0.78** | **2364 / 0.42** | **87.70 / 0.32** | **73.1 / 0.43** | **Joint dual-axis allocation, Pareto optimal** |

**Table B: Matched-FLOPs Comparison ($\sim 45\%$ Compute Budget)**

| Benchmark | Vanilla (1.00 #F) | Fixed Prune ($\rho=0.6, K=1$) | Fixed Reasoning ($\rho=0.85, K=5$) | AVIS (Adaptive) |
|---|---|---|---|---|
| MathVista | 67.5 (1.00 #F) | 66.6 (0.48 #F) | 65.2 (0.45 #F) | **68.1 (0.46 #F)** |
| MathVerse | 57.5 (1.00 #F) | 56.5 (0.44 #F) | 56.4 (0.48 #F) | **58.9 (0.45 #F)** |
| MME | 2263 (1.00 #F) | 2230 (0.43 #F) | 2311 (0.48 #F) | **2364 (0.42 #F)** |
| TreeBench | 37.3 (1.00 #F) | 36.8 (0.39 #F) | 35.1 (0.43 #F) | **37.5 (0.42 #F)** |

### Key Findings
- **Shifting the Accuracy-Compute Pareto Frontier**: Across 12 image benchmarks and 6 video benchmarks, AVIS outperforms the vanilla baseline by 3.0% and 2.4% on average while slashing FLOPs by 52% and 66%, respectively. On DocVQA, it reaches 87.71 (vs. 81.43 baseline) while using only 0.32× FLOPs.
- **Robust Transferability to RL-Post-Trained VLMs**: On post-trained reasoning models like VL-Rethinker, Vision-R1, and OpenVLThinker, AVIS retains or improves reasoning accuracy at substantially reduced compute. On Vision-R1, AVIS boosts MME from 2408 to 2469 while using only 0.43× baseline FLOPs.
- **Hardware-Level Latency Reduction**: On a single NVIDIA L40 (48GB) GPU using vLLM v0.10.0, evaluating 100 image-question pairs under vanilla execution took 795s, whereas AVIS completed decoding in 757s while achieving higher accuracy, confirming practical wall-clock speedups enabled by shared-prefill caching.

## Highlights & Insights
- **Dual-Axis Synergy between Seeing and Thinking**: Rather than treating visual context pruning and test-time search as unrelated techniques, AVIS shows that prefill and KV-cache savings from pruning can directly fund parallel search rollouts under shared prefilling.
- **Exploiting Non-Monotonic Inverted-U Marginal Utility**: Acknowledging that self-consistency is ineffective on trivial and unsolvable queries, AVIS uses a lightweight solvability estimator to concentrate rollout budgets strictly on intermediate hard-but-solvable instances.
- **Clean Training-Free Pre-LLM Decoupling**: KDV operates directly on vision key representations prior to language model prefill, avoiding in-transformer attention extraction and preserving full compatibility with FlashAttention and optimized inference engines.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: The visual pruning rule and rollout predictor operate in a decoupled two-stage fashion rather than being jointly trained end-to-end; furthermore, the difficulty predictor relies exclusively on visual embeddings, omitting the textual question.
- **Observed Constraints**: Pooling visual embeddings without query context may misjudge questions requiring nuanced cross-modal reasoning or reading small text elements; discrete binning rules can also exhibit boundary effects.
- **Future Directions**: Exploring lightweight multimodal difficulty predictors that ingest both early text tokens and visual tokens, as well as extending the allocation framework to sequential search algorithms such as Monte Carlo Tree Search (MCTS) guided by process reward models.

## Related Work & Insights
- **vs KeyDiff (Park et al., NeurIPS 2025)**: While KeyDiff focuses on KV-cache token eviction during long-context LLM decoding, AVIS reformulates key cosine divergence across multi-head attention spaces to prune visual tokens prior to language prefill.
- **vs s1 / Damani et al. (ICLR 2025)**: Prior work on adaptive test-time scaling in language models treats input context length as invariant; AVIS expands the search space by simultaneously controlling visual context size and reasoning trajectories.
- **vs FastV / PyramidDrop / VisionZip**: Prior visual pruning approaches either discard tokens inside intermediate LLM layers (disrupting FlashAttention) or assume single-pass decoding; AVIS prunes entirely before LLM prefilling, unlocking maximum KV-cache reuse for shared-prefill parallel search.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a unified two-axis compute allocation framework that couples visual context pruning with test-time search.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Broad evaluation across 18 multimodal benchmarks, covering RL-tuned backbones, matched-compute baselines, and real GPU latency measurements.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation, clear token-linear FLOP derivations, and coherent narrative structure.
- Value: ⭐⭐⭐⭐⭐ Delivers practical efficiency gains and immediate deployment viability for serving complex reasoning VLMs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] When and How Much to Imagine: Adaptive Test-Time Scaling with World Models for Visual Spatial Reasoning](when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi.md)
- [\[ECCV 2026\] On Test-Time Scaling for Vision-Language Models](https://en.papernotes.org/ECCV2026/vlm_reasoning/on_test-time_scaling_for_vision-language_models/)
- [\[NeurIPS 2026\] Test-time scaling of diffusions with flow maps](test-time_scaling_of_diffusions_with_flow_maps.md)
- [\[NeurIPS 2026\] Temporal Backtracking Search for Test-time Generative Video Reasoning](temporal_backtracking_search_for_test-time_generative_video_reasoning.md)
- [\[CVPR 2026\] Scaling Test-Time Robustness of Vision-Language Models via Self-Critical Inference Framework](../../CVPR2026/vlm_reasoning/scaling_test-time_robustness_of_vision-language_models_via_self-critical_inferen.md)

</div>

<!-- RELATED:END -->

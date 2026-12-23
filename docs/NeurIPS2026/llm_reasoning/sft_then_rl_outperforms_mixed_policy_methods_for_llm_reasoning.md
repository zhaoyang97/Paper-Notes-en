---
title: >-
  [Paper Note] SFT-then-RL Outperforms Mixed-Policy Methods for LLM Reasoning
description: >-
  [NeurIPS 2026][LLM Reasoning][Reinforcement Learning] Demonstrates that classic SFT-then-RL pipeline surpasses recent mixed-policy methods once silent distributed training framework bugs in DeepSpeed and OpenRLHF are corrected.
tags:
  - NeurIPS 2026
  - LLM Reasoning
  - Reinforcement Learning
  - Supervised Fine-Tuning
  - Mathematical Reasoning
date: 2026-10-30
content_hash: 260423747sftrl26
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# SFT-then-RL Outperforms Mixed-Policy Methods for LLM Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2604.23747](https://arxiv.org/abs/2604.23747)  
**OpenReview**: [https://openreview.net/forum?id=pWkCETOQnA](https://openreview.net/forum?id=pWkCETOQnA)  
**Code**: [https://github.com/alek6kun/sft_then_rl](https://github.com/alek6kun/sft_then_rl)  
**Area**: LLM Reasoning  
**Keywords**: Reinforcement Learning, Supervised Fine-Tuning, Mathematical Reasoning, Mixed-Policy Optimization, Baseline Rectification  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning/)  

## TL;DR
Reveals that numerous recent mixed-policy LLM reasoning methods rely on severely deflated baselines caused by two silent bugs in distributed training frameworks (DeepSpeed CPU-offload optimizer and OpenRLHF loss aggregation), and proves that the corrected classic SFT-then-RL pipeline decisively outperforms all published mixed-policy alternatives with far fewer FLOPs.

## Background & Motivation
In post-training for large language model complex mathematical and scientific reasoning, the sequential two-stage pipeline of supervised fine-tuning (SFT) followed by reinforcement learning with verifiable rewards (RLVR)—popularized by breakthrough models like OpenAI o1 and DeepSeek-R1—has become the standard paradigm. Under this recipe, SFT equips the base model with foundational reasoning knowledge, problem-solving demonstrations, and response formatting, while the subsequent RL phase sharpens the policy toward high-reward exploration strategies. Recently, however, a wave of research has championed "mixed-policy optimization" methods (such as LUFFY, ReLIFT, SRFT, Prefix-RFT, and HPT). These works argue that the two-stage paradigm is intrinsically flawed: on-policy RL suffers from sparse reward signals on challenging problems where models struggle to produce valid solutions, while pure SFT limits autonomous exploration. Consequently, they advocate for interleaving, blending, or prefix-guiding off-policy demonstrations and on-policy rollouts within a single stage, claiming substantial empirical gains over SFT and SFT-then-RL baselines.

However, these apparent breakthroughs rest upon a compromised empirical foundation. A rigorous inspection of widely used open-source training infrastructure reveals that the baselines in these publications were systematically weakened by two silent software bugs: a gradient accumulation flaw in DeepSpeed ZeRO-2 CPU-offloaded Adam that silently discards intermediate micro-batch gradients, and a loss aggregation error across distributed ranks in OpenRLHF that distorts gradient weighting on variable-length sequences. Together, these defects artificially deflated SFT baseline accuracy by up to 5.7 points, fabricating an illusion of superiority for mixed-policy approaches.

This work undertakes an end-to-end audit and empirical re-evaluation to restore clarity to the post-training literature. **Core idea: by fixing the silent framework bugs that drop intermediate micro-batch gradients and distort distributed loss averages, we demonstrate that the standard SFT-then-RL pipeline consistently and significantly surpasses all evaluated mixed-policy methods in accuracy, out-of-distribution generalization, and computational efficiency, needing as few as 50 RL steps to outperform the best alternatives.**

## Method

### Overall Architecture
The methodology centers on pinpointing and resolving two critical bugs in distributed training infrastructure, re-establishing uncompromised SFT and RL baselines across independent implementations (DeepSpeed/OpenRLHF vs. PyTorch FSDP/verl), and conducting systematic head-to-head empirical comparisons against five prominent mixed-policy reasoning techniques.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: OpenR1-Math-46k Prompts & R1 Demonstrations"] --> B["Framework Bug Rectification<br/>Fix DeepSpeed CPU Offload & OpenRLHF Loss Aggregation"]
    B --> C["Stage 1: Standardized SFT Bootstrapping<br/>Full demonstration tuning provides dense prior knowledge"]
    C --> D["Stage 2: Verifiable Reward RL (RLVR)<br/>GRPO policy sharpening & verbosity reduction on high rewards"]
    D --> E["Output: High-Performance Reasoning Model"]
```

### Key Designs

**1. Optimizer Communication Defect Rectification: Eliminating Silent Intermediate Gradient Drops**  
To fine-tune 7B/8B reasoning models within constrained GPU memory, standard distributed SFT pipelines (such as OpenRLHF and Llama-Factory) commonly configure DeepSpeed ZeRO Stage 2 with CPU-offloaded Adam. However, DeepSpeed source code (`deepspeed/runtime/zero/stage_1_and_2.py`, introduced in PR #6550) contained a critical conditional bug: the function `copy_gradients_to_cpu()` was placed inside an `else` block executed exclusively when `micro_step_id == 0`. As a result, during gradient accumulation, while intermediate micro-batches correctly accumulated gradients on the GPU, they never triggered a copy to CPU memory. When the optimizer stepped, it operated solely on the gradients from the first micro-batch, silently discarding all subsequent micro-batches. Moving `copy_gradients_to_cpu()` outside the conditional branch ensures that accumulated gradients are fully synchronized to the host memory prior to parameter updates, completely restoring gradient norms and training loss dynamics to their theoretical reference levels.

**2. Distributed Variable-Length Loss Aggregation Calibration: Correcting Mean-of-Means Token Weighting**  
In reasoning post-training, reasoning chains and responses exhibit high variance in length across different problems. Masking out padding and prompt tokens leaves each distributed data-parallel rank and mini-batch with a disparate number of active response tokens. Standard implementations derived from pre-training routines mistakenly calculated a mean of per-mini-batch means, treating each rank and batch equally regardless of its active token count $n_k$. This distorted the optimization landscape by assigning disproportionate weight to shorter responses while introducing high gradient variance. The calibrated implementation computes the exact sum of unreduced token losses $S_k = \sum_{i} (-\ell_i \cdot m_i)$ and active tokens $n_k = \sum_{i} m_i$ locally, performs an `AllReduce` sum to determine total global tokens $N = \sum_k n_k$, and scales the local loss before backpropagation:
$$\mathcal{L}_k = \dfrac{S_k}{N} \times D$$
where $D$ represents the data-parallel world size. This calibration ensures mathematically rigorous per-token cross-entropy loss across all distributed nodes.

**3. Decoupled SFT Bootstrapping and Truncated High-Reward RL: Maximizing Sample and Compute Efficiency**  
Mixed-policy methods operate under the premise that RL needs continuous SFT guidance because on-policy rollouts initially fail to discover correct reasoning paths. The authors reveal that this premise only holds when SFT is crippled by framework bugs. When properly trained, the SFT model already achieves a high success rate on mathematical benchmarks. When RLVR begins, initial rollout rewards are already high (~80% on Qwen2.5-Math-7B, ~60% on Llama-3.1-8B), meaning RL operates in a dense-reward regime from step zero. Instead of blindly struggling to find solutions, RL rapidly sharpens the high-probability reasoning trajectories and prunes verbose CoT tokens (shrinking average response length from ~5k to ~3.7k tokens). Consequently, running just 50 steps of RL with an elevated learning rate of $5 \times 10^{-6}$ captures over 95% of full 500-step RL gains while drastically undercutting the FLOPs required by mixed-policy methods.

### Loss & Training
1. **SFT Stage**: Trained on OpenR1-Math-46k-8192 for 3 epochs with batch size 64, AdamW optimizer ($\beta_1=0.9, \beta_2=0.999$, weight decay 0.01), peak learning rate $5 \times 10^{-5}$ with cosine decay (10% warmup, minimum ratio 0.1).
2. **RL Stage**: Optimizes with an improved variant of GRPO featuring token-level loss, asymmetric clipping ($\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$), zero KL penalty, and removed length/standard-error normalization. Uses rollout batch size 128, 8 rollouts per prompt, mini-batch size 64, temperature 1.0, and maximum sequence length 8192 tokens. Trains for 500 steps ($1 \times 10^{-6}$ learning rate) or 50 steps ($5 \times 10^{-6}$ learning rate).

## Key Experimental Results

### Main Results
Evaluations span six in-distribution (ID) math benchmarks (AIME 24, AIME 25, AMC, MATH-500, Minerva, OlympiadBench) and three out-of-distribution (OOD) reasoning benchmarks (ARC-Challenge, GPQA-Diamond, MMLU-Pro) across Qwen2.5-Math-7B and Llama-3.1-8B.

| Model & Method | AIME 24 | AIME 25 | AMC | MATH-500 | Minerva | Olympiad | Avg ID | Avg OOD |
|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-Math-7B** | | | | | | | | |
| LUFFY (reproduced) | 25.0 | 16.9 | 64.2 | 85.2 | 35.7 | 50.8 | 46.3 | 58.0 |
| ReLIFT (reproduced) | 25.6 | 21.0 | 63.0 | 86.2 | 41.5 | 55.6 | 48.8 | 56.2 |
| LUFFY (reported) | 29.4 | 23.1 | 65.6 | 87.6 | 37.5 | 57.2 | 50.1 | 57.8 |
| ReLIFT (reported) | 28.3 | 22.9 | 65.1 | 87.9 | – | 57.3 | – | 59.5 |
| SRFT (reported) | 35.3 | 21.6 | 74.3 | 89.8 | 39.7 | 58.3 | 53.2 | **62.5** |
| Prefix-RFT (reported) | 31.8 | 26.4 | 68.2 | 88.4 | 40.3 | 55.7 | 51.8 | 58.4 |
| HPT (reported) | 33.0 | 21.9 | 69.4 | 89.2 | 46.0 | 56.9 | 52.7 | 59.0 |
| **SFT (Ours, Corrected)** | 33.6 | 28.2 | 65.4 | 90.0 | 40.6 | 55.7 | 52.2 | 52.4 |
| **SFT→RL (50 steps)** | 37.1 | 29.4 | 70.3 | 91.7 | **44.1** | 61.3 | 55.6 | 59.2 |
| **SFT→RL (500 steps)** | **40.4** | **29.8** | 73.2 | **92.0** | 43.9 | **62.8** | **57.0** | 59.9 |
| **Llama-3.1-8B** | | | | | | | | |
| LUFFY | 0.8 | – | 13.1 | 34.6 | 12.5 | 10.8 | 14.4 | – |
| ReLIFT | 0.6 | – | 14.5 | 35.4 | 14.7 | 12.8 | 15.6 | – |
| SRFT | 1.9 | – | 14.3 | 40.1 | 15.3 | 9.5 | 16.2 | – |
| Prefix-RFT | 1.3 | – | 13.3 | 40.6 | 18.1 | 11.9 | 17.0 | – |
| HPT | 2.1 | – | 18.6 | 47.8 | 18.8 | 20.4 | 21.5 | – |
| **SFT (Ours, Corrected)** | 7.0 | – | 40.4 | 68.4 | 17.3 | 36.2 | 33.9 | – |
| **SFT→RL (500 steps)** | **16.5** | – | **53.9** | **78.6** | **20.7** | **48.5** | **43.7** | – |

### Ablation Study

**1. Stepwise Framework Bug Decomposition on Qwen2.5-Math-7B SFT**

| SFT Configuration | AIME 24 | AIME 25 | AMC | MATH-500 | Olympiad | MMLU-Pro | Avg Score |
|---|---|---|---|---|---|---|---|
| OpenRLHF baseline (buggy) | 25.8 | 25.2 | 59.0 | 85.9 | 50.4 | 43.8 | 48.3 |
| + Fix loss aggregation only | 28.7 | 24.4 | 60.1 | 85.5 | 51.8 | 44.0 | 49.1 (+0.8) |
| + Fix CPU-offload optimizer only | 35.1 | 26.9 | 64.9 | 88.6 | 55.3 | 49.4 | 53.4 (+5.1) |
| + Fix both bugs | 34.9 | 28.2 | 65.5 | 89.7 | 55.6 | 49.8 | **54.0 (+5.7)** |
| verl baseline (independent reference) | 33.6 | 28.2 | 65.4 | 90.0 | 55.7 | 50.2 | 53.8 |

**2. Training Compute Efficiency and FLOPs Comparison (Qwen2.5-Math-7B)**

| Method | Avg ID Math | Avg OOD | Total Training FLOPs ($\times 10^{19}$) | Relative Compute |
|---|---|---|---|---|
| LUFFY | 46.3 | 58.0 | 6.65 | 1.83× |
| ReLIFT | 48.8 | 56.2 | 8.76 | 2.41× |
| **SFT→RL (50 steps)** | **55.6** | **59.2** | **3.63** | **1.00× (Lowest)** |
| SFT→RL (500 steps) | 57.0 | 59.9 | ~12.0 | 3.30× |

### Key Findings
- **CPU-offload optimizer bug dominates baseline suppression**: Fixing the DeepSpeed gradient copy bug alone improves the SFT average score by +5.1 points (accounting for ~90% of the deflation). Fixing loss aggregation adds another +0.6 points and stabilizes loss variance, completely closing the gap to verl's reference implementation.
- **Mixed-policy methods fail catastrophically on general-purpose models**: On Llama-3.1-8B, which lacks extensive math pre-training, mixed-policy methods stagnate below 30% training reward and score between 14.4 and 21.5. In contrast, SFT-then-RL bootstraps the model via SFT to 33.9, and RL propels it to 43.7 (+22.2 points above the strongest mixed-policy method, HPT).
- **Truncated 50-step RL achieves superior performance at lower FLOPs**: Armed with clean SFT initialization, a 50-step RL schedule scores 55.6 ID Avg, outperforming every published mixed-policy method (e.g., SRFT at 53.2) while consuming 45% fewer FLOPs than LUFFY and 59% fewer than ReLIFT.

## Highlights & Insights
- **Systems debugging as scientific rigor**: Exposes how silent distributed systems bugs in foundational training frameworks can systematically distort academic literature, producing spurious SOTA claims.
- **Clear division of labor in LLM post-training**: Affirms that knowledge acquisition and format adherence belong in SFT, while policy sharpening and redundancy pruning belong in RLVR; trying to do both simultaneously under weak initial policies is empirically counterproductive.
- **Cross-framework validation necessity**: Establishes that post-training machine learning research must validate baselines across independent distributed stacks (e.g., FSDP vs. DeepSpeed) to prevent framework-specific bugs from polluting empirical claims.

## Limitations & Future Work
- The experiments center on 7B/8B models and mathematical reasoning, leaving open how these dynamics play out on 70B+ scales or in domains like code generation and open-ended tool use.
- Evaluates mixed-policy algorithms solely as single-stage alternatives to SFT-then-RL, without testing whether applying mixed-policy algorithms *on top of* a fully corrected SFT checkpoint could provide supplementary gains.
- Future work could explore hybrid exploration mechanisms for ultra-challenging frontier problems that remain unsolved even after extensive SFT bootstrapping.

## Related Work & Insights
- **vs LUFFY / ReLIFT**: LUFFY mixes off-policy demonstrations into GRPO, and ReLIFT alternates SFT and RL rounds; both underperform the corrected sequential SFT-then-RL pipeline while incurring substantially higher compute costs.
- **vs SRFT / HPT**: SRFT uses adaptive entropy balancing, and HPT employs accuracy-based gating; both are shown to outperform only deflated or suboptimally tuned SFT baselines.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Highly insightful and rigorous empirical deconstruction that corrects widespread misconceptions across numerous recent top-tier papers.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous multi-seed, cross-node, cross-framework, and cross-model family evaluations with detailed FLOPs and ablation breakdowns.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, compelling, and methodically structured narrative.
- Value: ⭐⭐⭐⭐⭐ Essential landmark study for the LLM reasoning post-training community.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Beyond Two-Stage Training: Cooperative SFT and RL for LLM Reasoning](../../ICML2026/llm_reasoning/beyond_two-stage_training_cooperative_sft_and_rl_for_llm_reasoning.md)
- [\[NeurIPS 2026\] What are Key Factors for Updates in RL for LLM Reasoning?](https://en.papernotes.org/NeurIPS2026/llm_reasoning/what_are_key_factors_for_updates_in_rl_for_llm_reasoning/)
- [\[NeurIPS 2026\] ExpLang: Improved Exploration and Exploitation in LLM Reasoning with On-Policy Thinking Language Selection](https://en.papernotes.org/NeurIPS2026/llm_reasoning/explang_improved_exploration_and_exploitation_in_llm_reasoning_with_on_policy_th/)
- [\[NeurIPS 2026\] Outcome-Based RL Provably Leads Transformers to Reason, but Only With the Right Data](outcome-based_rl_provably_leads_transformers_to_reason_but_only_with_the_right_d.md)
- [\[NeurIPS 2026\] From Noise to Diversity: Random Embedding Injection in LLM Reasoning](https://en.papernotes.org/NeurIPS2026/llm_reasoning/from_noise_to_diversity_random_embedding_injection_in_llm_reasoning/)

</div>

<!-- RELATED:END -->

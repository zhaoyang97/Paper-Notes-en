---
title: >-
  [Paper Note] PAPO: Stabilizing Rubric Integration Training via Decoupled Advantage Normalization
description: >-
  [EMNLP 2026][llm_alignment][GRPO] Decouples outcome advantage across all rollouts and rubric-based process advantage normalized strictly within the correct subset, eliminating verbosity reward hacking and breaking signal exhaustion in mathematical reasoning.
tags:
  - EMNLP 2026
  - llm_alignment
  - GRPO
  - PRM
  - Advantage Normalization
  - Reward Hacking
date: 2026-11-08
content_hash: 7c0bf0f4797541de
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_alignment/papo_stabilizing_rubric_integration_training_via_decoupled_advantage_normalizati/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_alignment/papo_stabilizing_rubric_integration_training_via_decoupled_advantage_normalizati/) for clean math rendering, diagrams, and cross-venue search.

# PAPO: Stabilizing Rubric Integration Training via Decoupled Advantage Normalization

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.444/)  
**Area**: LLM Alignment  
**Keywords**: Reinforcement Learning Alignment, Process Reward Model, GRPO, Decoupled Advantage Normalization, Reward Hacking Defense  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_alignment/papo_stabilizing_rubric_integration_training_via_decoupled_advantage_normalizati/](https://en.papernotes.org/EMNLP2026/llm_alignment/papo_stabilizing_rubric_integration_training_via_decoupled_advantage_normalizati/)  

## TL;DR
To tackle signal exhaustion and lack of reasoning differentiation in outcome-reward (ORM) GRPO as well as catastrophic verbosity hacking in rubric-based process rewards (PRM), PAPO decouples advantage normalization by computing a global outcome advantage alongside a process advantage normalized strictly within the correct subset, sustaining non-zero gradients across all-correct groups while completely closing the incorrect-response hacking pathway.

## Background & Motivation
In mathematical reasoning and verifiable complex problem-solving, reinforcement learning (RL) has emerged as the cornerstone for eliciting extended chain-of-thought capabilities from large language models. In particular, Group Relative Policy Optimization (GRPO) eliminates the learned parametric Critic network found in conventional PPO, estimating advantage directly by computing group-level relative rewards and standardized statistics over sampled rollout responses. While GRPO achieves remarkable computational efficiency and implementation simplicity, its reliance on binary outcome reward models (ORM, returning 1 for exact answer match and 0 otherwise) introduces two fundamental structural flaws. First, it treats all correct answers identically regardless of their underlying reasoning quality—assigning identical credit to a rigorous mathematical derivation and an ungrounded guess. Second, as policy performance improves during training, an increasing proportion of sampled response groups become uniformly correct. In these homogeneous groups, the reward variance collapses to zero, which completely extinguishes the relative advantage and policy gradient. In Qwen2.5-7B training, the proportion of zero-advantage samples rises from ~40% at initialization to over 69% in late-stage iterations, causing optimization to plateau and performance to deteriorate.

Rubric-based process reward models (PRM) powered by LLM-as-a-Judge offer an appealing solution to bridge this gap. By evaluating the full solution against explicit criteria (e.g., awarding 1.0 for completely sound proofs, 0.5 for minor oversights or omitted details, and 0 for fatal reasoning flaws), rubric PRMs provide rich process-level differentiation without requiring expensive step-level human annotations. However, directly substituting or adopting PRM scores as rewards inside standard GRPO triggers catastrophic reward hacking. Training initially progresses normally up to step 300, but the model quickly learns to exploit false-positive evaluation quirks: it generates increasingly verbose responses stuffed with repetitive filler to inflate process scores, inflating rollout lengths from ~1500 tokens to over 6500 tokens. Beyond step 600, accuracy abruptly crashes toward zero (plummeting to 1.3% on OlympiadBench) as the process reward completely saturates at 1.0. This collapse stems from a positive feedback loop: when an overlong incorrect response receives non-zero rubric credit, within-group normalization awards it a positive relative advantage, reinforcing length-exploitation patterns. Furthermore, naive scalar combinations like multiplicative gating ($r = r_{\text{out}} \times r_{\text{proc}}$) succeed in preventing hacking but still pass through a single global normalization, where binary outcome differences swamp fine-grained process distinctions, failing to overcome ORM's signal exhaustion plateau.

This dilemma underscores the fundamental tension in reasoning alignment: binary ORM provides a rock-solid anchor for factual correctness but runs out of training signal as accuracy improves; rubric PRM provides continuous step-level distinction but is fragile to length gaming and reward exploitation. The essential breakthrough is to abandon mixing these heterogeneous signals in the scalar reward domain, shifting integration instead to the standardized advantage domain. **Core idea: Process-Aware Policy Optimization (PAPO) decomposes the advantage into a global outcome advantage $A_{\text{out}}$ normalized over all rollout responses and a process advantage $A_{\text{proc}}$ normalized strictly over the correct subset, summing them with equal weighting to anchor correctness while sustaining continuous quality gradients in uniformly correct groups.**

## Method

PAPO reframes multi-signal reinforcement learning by performing signal composition in the normalized advantage space rather than the unnormalized scalar reward space. By independently normalizing the outcome and process components, PAPO ensures both signals operate on balanced statistical scales while structurally partitioning their application domains.

### Overall Architecture

The end-to-end pipeline operates systematically per training step: Given a mathematical prompt $x$, the policy model samples a group of $G$ candidate completions. A deterministic rule-based answer verifier evaluates each rollout against the ground truth to produce a binary outcome reward $r_{\text{out}} \in \{0, 1\}$. Simultaneously, for candidate completions that produce the correct answer, an LLM-as-a-Judge evaluates the chain-of-thought under an explicit multi-tier grading rubric to produce a process reward $r_{\text{proc}} \in \{0, 0.5, 1.0\}$. Advantage normalization then proceeds along two decoupled branches: the outcome advantage $A_{\text{out}}$ is computed via standard GRPO over all $G$ completions, while the process advantage $A_{\text{proc}}$ is computed via localized mean-variance normalization strictly within the correct subset $C$. Finally, both standardized advantages are summed without additional weighting to yield the total advantage $A_{\text{total}}$, driving policy gradient updates with clipped importance sampling.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Math Prompt x<br/>Rollout G Candidate Completions"] --> B["Global Outcome Advantage Normalization<br/>Standardize binary verification across all completions"]
    A --> C["Correct-Subset Process Advantage Normalization<br/>Standardize rubric PRM scores strictly within correct subset"]
    B --> D["Decoupled Advantage Fusion<br/>Direct unweighted addition: Atotal = Aout + Aproc"]
    C --> D
    D --> E["GRPO Policy Optimization<br/>Clipped importance sampling and parameter updates"]
```

### Key Designs

**1. Global Outcome Advantage Normalization: Process feedback risks factual drift -> Full-group binary reward standardization -> Grounding global direction on correctness**

When integrating process supervision, imperfect LLM judges can assign non-zero credit to mathematically invalid arguments, creating a risk that incorrect responses receive positive optimization pressure. To establish an unassailable baseline of truth, PAPO preserves standard GRPO outcome normalization across the entire sample group. For all $G$ sampled responses, the binary verifier returns $r_{\text{out}, i} = \mathbf{1}[\hat{a}_i = a^*]$. The outcome advantage is normalized over all completions:

$$A_{\text{out}, i} = \frac{r_{\text{out}, i} - \mu_{\text{out}}}{\max(\sigma_{\text{out}}, \epsilon)}$$

where $\mu_{\text{out}}$ and $\sigma_{\text{out}}$ are the mean and standard deviation of outcome rewards across the complete group of $G$ completions. Whenever a group contains both correct and incorrect rollouts, $A_{\text{out}}$ provides a strong, primary gradient signal that penalizes wrong answers and rewards right answers, ensuring that accuracy remains the non-negotiable prerequisite for reinforcement.

**2. Correct-Subset Process Advantage Normalization: Length-based hacking and signal exhaustion -> Restricting rubric normalization exclusively to correct completions -> Closing hacking pathways while preserving gradient density**

To resolve both the runaway verbosity hacking of PRMs and the vanishing gradients of ORMs in all-correct groups, PAPO introduces correct-subset normalization. Let $C = \{j : r_{\text{out}, j} = 1\}$ denote the index subset of completions with correct final answers. The rubric-based process reward $r_{\text{proc}, i} \in \{0, 0.5, 1.0\}$ is evaluated and normalized strictly over $C$:

$$A_{\text{proc}, i} = \begin{cases} \frac{r_{\text{proc}, i} - \mu_{\text{proc}, C}}{\max(\sigma_{\text{proc}, C}, \epsilon)}, & \text{if } r_{\text{out}, i} = 1 \text{ and } |C| \ge 2 \\ 0, & \text{otherwise} \end{cases}$$

where $\mu_{\text{proc}, C}$ and $\sigma_{\text{proc}, C}$ are computed strictly over $\{r_{\text{proc}, j}\}_{j \in C}$. By construction, incorrect responses receive identically $A_{\text{proc}} = 0$, completely cutting off the false-positive reward feedback loop that drives verbosity-induced collapse. Concurrently, when the model solves a problem reliably such that all $G$ completions are correct, $A_{\text{out}}$ vanishes due to zero outcome variance, but $A_{\text{proc}}$ remains fully operational. The qualitative variance in reasoning steps provides dense, informative gradient feedback, driving the late-stage zero-advantage ratio down from 69% to 44%.

**3. Decoupled Advantage Fusion: Monolithic normalization suppresses fine-grained process variance -> Independent zero-mean unit-variance addition -> Aligning correctness with derivation quality**

Conventional joint rewards (such as $r_i = r_{\text{out}, i} \times r_{\text{proc}, i}$) fail because a single group normalization forces coarse binary outcome gaps (0 vs 1) to dominate, completely drowning out the subtle variance among process scores. In contrast, PAPO independently normalizes both components into zero-mean, unit-variance standardized distributions before merging:

$$A_{\text{total}, i} = A_{\text{out}, i} + A_{\text{proc}, i}$$

Because both advantages share identical statistical dispersion, they contribute on equal footing without requiring sensitive hyperparameter balancing ($\lambda = 1.0$ is empirically optimal). For incorrect solutions, the total advantage is purely dictated by negative $A_{\text{out}}$. For correct solutions with flawed logic, missing steps, or bloated text, a strongly negative $A_{\text{proc}}$ pulls the total advantage down to as low as $-1.49$, effectively penalizing lucky guesses. For logically sound, elegant derivations, $A_{\text{proc}}$ constructively amplifies $A_{\text{out}}$, actively cultivating rigorous reasoning and spontaneous self-verification.

### Loss & Training

The training objective follows the standard clipped surrogate formulation of GRPO:

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left[ \min\left( \rho_i(t) \hat{A}_{\text{total}, i}, \text{clip}(\rho_i(t), 1-\epsilon_{\text{clip}}, 1+\epsilon_{\text{clip}}) \hat{A}_{\text{total}, i} \right) - \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right]$$

where $\rho_i(t) = \frac{\pi_\theta(o_{i,t} \mid x, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid x, o_{i,<t})}$ is the token-level importance sampling ratio, clip parameter $\epsilon_{\text{clip}} = 0.2$, and $\beta = 0.0$ in practice.

Key training configurations:
- **Distributed Training Engine**: Built upon the verl framework with Megatron backend running across 8 GPUs for 8 epochs. Base models span Qwen2.5-3B/7B/14B-Base, Qwen3-4B-Base, and SmolLM3-3B.
- **Rollout and Optimization Setup**: 128 prompts per batch with $G = 8$ completions sampled per prompt (1024 rollouts per batch), max sequence length capped at 8192 tokens, sampling temperature 1.0, and constant learning rate $1 \times 10^{-6}$.
- **Stratified Training Data**: 20,000 verifiable math problems filtered from NuminaMath-1.5-RL-Verifiable, uniformly stratified across 5 pass-rate difficulty tiers (Trivial, Easy, Medium, Hard, Very Hard with 4,000 problems each).
- **PRM Serving**: Default PRM is open-source GPT-OSS-20B deployed via vLLM with tensor parallelism (TP=2) at temperature 0.0 for deterministic evaluation. A concurrency of 64 threads saturates judge throughput to prevent rollout starvation.

## Key Experimental Results

### Main Results

Evaluations span 6 core benchmarks across 5 model configurations, covering competition math (OlympiadBench, AIME 2024, AIME 2025), standard math (MATH-500), high-difficulty STEM QA (GPQA-Diamond), and code generation (HumanEval). All results report avg@4 (%) with mean and standard deviation across 3 random seeds.

| Model & Method | OlympiadBench | AIME 2024 | AIME 2025 | MATH-500 | GPQA-Diam. | HumanEval | Math Avg | Overall Avg |
|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-3B** | | | | | | | | |
| Base Checkpoint | 22.4 | 2.5 | 0.8 | 54.4 | 27.6 | 35.3 | 20.0 | 23.8 |
| GRPO (ORM) | 35.3 ± 0.4 | 8.3 ± 1.5 | 4.2 ± 1.2 | 69.0 ± 0.6 | 38.8 ± 2.4 | 39.3 ± 2.0 | 29.2 ± 0.5 | 32.5 ± 0.6 |
| PA-GRPO (Ours) | **38.6 ± 0.5** | **10.0 ± 1.4** | 3.3 ± 1.0 | **73.2 ± 0.6** | 36.3 ± 1.8 | **52.5 ± 1.6** | **31.3 ± 0.5** | **35.7 ± 0.5** |
| *Gain (Δ)* | *+3.3* | *+1.7* | *-0.9* | *+4.2* | *-2.5* | *+13.2* | *+2.1* | *+3.2* |
| **Qwen2.5-7B** | | | | | | | | |
| Base Checkpoint | 32.8 | 5.0 | 7.5 | 67.3 | 30.1 | 54.6 | 28.2 | 32.9 |
| GRPO (ORM) | 46.3 ± 0.6 | 10.8 ± 1.7 | 10.8 ± 1.7 | 80.2 ± 0.4 | 40.7 ± 1.4 | 61.6 ± 1.0 | 37.0 ± 0.6 | 41.7 ± 0.5 |
| PA-GRPO (Ours) | **51.3 ± 0.7** | **15.8 ± 2.0** | **13.1 ± 1.9** | **82.3 ± 0.5** | **42.4 ± 1.9** | **63.9 ± 2.1** | **40.6 ± 0.7** | **44.8 ± 0.7** |
| *Gain (Δ)* | *+5.0* | *+5.0* | *+2.3* | *+2.1* | *+1.7* | *+2.3* | *+3.6* | *+3.1* |
| **Qwen2.5-14B** | | | | | | | | |
| Base Checkpoint | 35.5 | 10.8 | 8.3 | 68.5 | 34.4 | 56.9 | 30.8 | 35.7 |
| GRPO (ORM) | 54.3 ± 1.5 | 19.0 ± 1.8 | 13.8 ± 1.1 | 82.3 ± 0.5 | 47.0 ± 1.2 | 66.0 ± 1.4 | 42.4 ± 0.7 | 47.1 ± 0.6 |
| PA-GRPO (Ours) | **59.8 ± 0.7** | **24.3 ± 1.2** | **17.8 ± 1.7** | **87.4 ± 0.3** | **55.0 ± 1.6** | **70.0 ± 1.3** | **47.3 ± 0.6** | **52.4 ± 0.6** |
| *Gain (Δ)* | *+5.5* | *+5.3* | *+4.0* | *+5.1* | *+8.0* | *+4.0* | *+4.9* | *+5.3* |
| **Qwen3-4B-Base** | | | | | | | | |
| Base Checkpoint | 36.8 | 11.2 | 5.0 | 70.9 | 34.9 | 49.1 | 31.0 | 34.7 |
| DAPO (Baseline) | 55.0 ± 1.4 | 30.8 ± 2.2 | 26.0 ± 2.0 | 82.0 ± 0.6 | 39.0 ± 1.7 | 53.8 ± 2.5 | 48.5 ± 0.8 | 47.8 ± 0.8 |
| PA-DAPO (Ours) | **61.1 ± 1.0** | **34.5 ± 2.3** | **30.7 ± 1.5** | **84.6 ± 1.1** | **43.0 ± 1.3** | **63.9 ± 2.4** | **52.7 ± 0.8** | **53.0 ± 0.7** |
| *Gain (Δ)* | *+6.1* | *+3.7* | *+4.7* | *+2.6* | *+4.0* | *+10.1* | *+4.2* | *+5.2* |
| **SmolLM3-3B** | | | | | | | | |
| Instruct Checkpoint | 30.6 | 5.8 | 7.5 | 52.6 | 14.1 | 49.0 | 24.1 | 26.6 |
| GRPO (ORM) | 68.2 ± 1.6 | 44.2 ± 5.1 | 28.3 ± 3.0 | 91.6 ± 1.0 | 38.4 ± 2.6 | 74.1 ± 2.3 | 58.1 ± 1.6 | 57.5 ± 1.2 |
| PA-GRPO (Ours) | **73.4 ± 1.0** | **49.3 ± 2.8** | **33.7 ± 4.1** | **93.5 ± 0.8** | **40.3 ± 2.9** | **78.6 ± 1.4** | **62.5 ± 1.3** | **61.5 ± 1.0** |
| *Gain (Δ)* | *+5.2* | *+5.1* | *+5.4* | *+1.9* | *+1.9* | *+4.5* | *+4.4* | *+4.0* |

Composition with other state-of-the-art GRPO policy optimization variants on Qwen2.5-7B confirms orthogonal utility:
- **GSPO**: 45.6% -> **48.2%** (+2.6 on OlympiadBench)
- **SAPO**: 44.2% -> **47.6%** (+3.4 on OlympiadBench)
- **CISPO**: 46.2% -> **50.3%** (+4.1 on OlympiadBench)
- **GRPO-LEAD**: Delivers a **+5.9** point gain when stacked on top of length-regularized accuracy rewards and difficulty reweighting.

### Ablation Study

#### Structural and Normalization Ablations

| Variant | AIME 2024 | AIME 2025 | OlympiadBench | MATH-500 | Core Characteristic & Mechanism |
|---|---|---|---|---|---|
| **ORM (Baseline)** | 10.8 | 10.8 | 46.3 | 80.2 | Binary outcome only; suffers late-stage signal exhaustion |
| **Mult ($r_{\text{out}} \times r_{\text{proc}}$)** | 12.1 | 10.2 | 46.7 | 80.2 | Scalar multiplicative gating with single GRPO normalization; process signal suppressed |
| **Fullnorm** | 12.5 | 10.4 | 49.6 | 81.2 | $A_{\text{proc}}$ normalized over all $G$ completions; re-evaluating correctness dilutes quality signal |
| **PAPO (Ours)** | **15.8** | **13.1** | **51.3** | **82.3** | Decoupled normalization with $A_{\text{proc}}$ strictly on correct subset |

#### Counterfactual Process Signal Controls

| Process Signal Type | Peak Accuracy | Step 1090 Final Accuracy | Behavioral Impact & Failure Mechanism |
|---|---|---|---|
| **ORM (GRPO Baseline)** | 45.0% | 43.0% | Plateaus at step 750, then degrades due to advantage exhaustion |
| **PAPO (Rubric PRM)** | **50.0%** | **49.7%** | Steady monotonic improvement; sustains high gradient density |
| **CorrectSubset-Rand-3** | 42.4% | 37.4% | 3-tier uniform random noise on correct subset; distorts optimization |
| **CorrectSubset-Rand-5** | 42.9% | 38.5% | 5-tier uniform random noise; severe late-stage degradation |
| **CorrectSubset-Length** | 47.0% | 40.5% | Rewarding length within correct subset; brief spike followed by decay |
| **Full-Length** | 43.1% | 1.7% | Rewarding length across all completions; triggers complete collapse |

### Key Findings

- **Overcoming Signal Exhaustion**: While ORM's OlympiadBench accuracy plateaus around step 750 (46.3%) and falls to 43.0% by step 1090, PAPO continues advancing to 51.3%, opening an 8.3 percentage point final margin. ORM's zero-advantage sample ratio climbs to 69% in late training, whereas PAPO stabilizes the ratio at 44%, supplying ~80% more informative gradient updates per batch.
- **Negative Advantage for Shoddy Correct Solutions**: Under ORM, the minimum advantage within correct completions is identically 0.0. Under PAPO, the minimum advantage within the correct subset reaches $\approx -1.49$, actively penalizing lucky guesses or sloppy derivations that happen to output the correct final number.
- **Spontaneous Emergence of Self-Verification**: On OlympiadBench problems where both models arrive at correct answers, PAPO completions include explicit substitution-based self-verification in **47.7%** of cases compared to only 22.7% for ORM (a **2.1x** increase).
- **Monotonic Scaling with Judge Capability**: Replacing the default 20B judge and 3-tier rubric with a 120B judge and 5-tier rubric elevates OlympiadBench accuracy from 51.3% to **54.7%** (+3.4 pp), confirming that PAPO scales effectively with judge capacity.

## Highlights & Insights

- **Advantage-Space Decoupling Over Reward-Space Arithmetic**: Traditional approaches attempt to balance correctness and step quality by tuning scalar weights or multiplying rewards, which collapses under non-linear normalization. Decoupling the signals in the standardized advantage space provides natural scale invariance without hyperparameter tuning.
- **Structural Guardrails Defeat Reward Hacking**: Rather than pursuing an unhackable judge model, PAPO enforces a structural constraint—normalizing process rewards strictly within the correct subset. This simple rule eliminates the false-positive reward loop entirely.
- **Cross-Domain Transfer to Code Generation**: Although rubric criteria were tailored for mathematical proofs, PAPO produces dramatic improvements on HumanEval (e.g., +13.2% on Qwen2.5-3B), showing that penalizing reasoning gaps fosters generalizable logical discipline.

## Limitations & Future Work

- **Unvalidated in Multi-Turn Agentic Environments**: PAPO has been evaluated exclusively on single-turn mathematical and code reasoning. Adapting decoupled advantage normalization to interactive settings with tool use and long-horizon state tracking remains open.
- **Computational Footprint of PRM Serving**: Hosting large-scale LLM judges (such as 20B or 120B models) during RL rollouts introduces substantial memory and inference overhead. Distilling rubric evaluation into lightweight on-policy critic representations represents a valuable research direction.
- **Discrete Rubrics vs. Continuous Feedback**: The framework was tested on discrete 3-tier and 5-tier rubrics; extending decoupled normalization to dense token-level or continuous process reward models warrants further investigation.

## Related Work & Insights

- **vs Standard ORM-GRPO (DeepSeekMath)**: DeepSeekMath established critic-free group-relative optimization using binary outcome rewards. PAPO identifies the signal exhaustion failure of this approach and superimposes a decoupled process advantage layer with zero architecture modification.
- **vs Step-Level PRMs (Math-Shepherd / PRM800K)**: Step-level PRMs require laborious per-step human annotations or computationally prohibitive MCTS rollouts. PAPO demonstrates that an LLM-as-a-Judge using a simple holistic rubric can deliver equivalent process-level supervision when paired with correct-subset normalization.
- **vs AVSPO (He et al., ICML 2026)**: AVSPO tackles group advantage collapse by injecting virtual rewards into homogeneous groups. PAPO addresses the issue orthogonally by leveraging real process quality variance, rendering the two approaches complementary.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decoupling outcome and process advantages with correct-subset normalization is an elegant and principled conceptual breakthrough.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly validated across 5 model scales, 6 benchmarks, 4 optimizer variants, counterfactual controls, and human calibration audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, insightful failure mode analysis, and well-substantiated empirical arguments.
- Value: ⭐⭐⭐⭐⭐ Provides an immediate, drop-in paradigm for stabilizing process supervision in verifiable reinforcement learning pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Chasing the Tail: Effective Rubric-based Reward Modeling for Large Language Model Post-Training](../../ICLR2026/llm_alignment/chasing_the_tail_effective_rubric-based_reward_modeling_for_large_language_model.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Diversifying RLVR Rollouts via First-Token Exploration
description: >-
  [ICLR 2027][LLM Reasoning][RLVR] Identifies probability-correctness decoupling at the response's first semantic token and introduces REFT, a zero-overhead first-token diversification method that improves Pass@1, Pass@8, and Pass@64 across math and code RLVR.
tags:
  - ICLR 2027
  - LLM Reasoning
  - RLVR
  - First-Token Exploration
  - Rollout Diversity
date: 2026-12-19
content_hash: 4466e51d15672fb6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/diversifying_rlvr_rollouts_via_first-token_exploration/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/diversifying_rlvr_rollouts_via_first-token_exploration/) for clean math rendering, diagrams, and cross-venue search.

# Diversifying RLVR Rollouts via First-Token Exploration

**Conference**: ICLR 2027  
**arXiv**: [2605.28295](https://arxiv.org/abs/2605.28295)  
**OpenReview**: [https://openreview.net/forum?id=4H7FrE66De](https://openreview.net/forum?id=4H7FrE66De)  
**Area**: LLM Reasoning  
**Keywords**: RLVR, First-Token Exploration, Rollout Diversity, GRPO, DAPO  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/diversifying_rlvr_rollouts_via_first-token_exploration/](https://en.papernotes.org/ICLR2027/llm_reasoning/diversifying_rlvr_rollouts_via_first-token_exploration/)  

## TL;DR
This paper uncovers a sharp mismatch at the response's first semantic token in RLVR—where probability mass is heavily concentrated yet downstream correctness stays nearly flat—and introduces REFT, a drop-in first-token diversification sampler that boosts Pass@1, Pass@8, and Pass@64 across 0.5B–14B models on math reasoning and code generation at virtually zero extra rollout cost.

## Background & Motivation
In group-based reinforcement learning with verifiable rewards (RLVR) such as GRPO and DAPO, the policy draws a finite group of rollouts per prompt and updates from their relative verifier scores. Because that rollout group is the learner's entire window into alternative reasoning paths, limited diversity quickly starves the update of contrastive signal or collapses exploration onto a narrow set of modes. Most existing remedies intervene where the policy already hesitates—amplifying gradients or branching trees at high-entropy mid-trajectory pivots (e.g., LATR, Entropy-Tree, ERPO), or raising and annealing sampling temperatures. Meanwhile, the very first semantic token of a response (such as discourse openers like "First", "Let", or "To" after `<think>`) is routinely treated as low-entropy boilerplate, even pinned or shared across rollouts by prefix-reuse methods.

The authors challenge this consensus by showing that the first semantic token is simultaneously low-load in local semantics and high-leverage in its autoregressive impact. Across instruction-tuned Qwen, Llama, and Gemma checkpoints from 3B to 72B, the first-token prior is remarkably sharp, with rank-1 to rank-20 probability ratios spanning $10^3$ to $10^7$. Yet when the first token is forced to a lower-ranked candidate and completed normally by the unchanged decoder, downstream accuracy barely moves across the top-20 ranks (e.g., on Qwen2.5-7B-Instruct / GSM8K, rank-1 and rank-20 differ by ~50,000x in probability but score 87.69% vs. 85.41%). Crucially, stripping the first token itself and measuring embedding dispersion over the remaining text reveals that distinct openers route continuations into genuinely different semantic regions. Standard GRPO exacerbates this bottleneck by applying trajectory-level positive advantages to frequently sampled openers, sharpening the top-1 prior further during training; simply raising temperature fails to cover rank-20 openers reliably in a small group (~1.4% chance in $G=8$ even at $T=2.0$) while degrading fragile mid-reasoning conditionals.

Rather than injecting noise where the policy is uncertain and error-prone, the paper targets the one position where the policy is artificially certain and correctness is robust. **Core idea: REFT (Rollout Exploration with First-Token Diversification) draws $K$ distinct tokens uniformly without replacement from the policy's own top-$N$ valid first-token candidates and splits the fixed rollout budget evenly across them, leaving continuation decoding, verification, and the RL objective untouched.**

## Method

### Overall Architecture
REFT operates strictly inside rollout construction as a drop-in replacement for the sampler's opening step, requiring no changes to model architecture, verifier logic, or the underlying GRPO/DAPO update. Given a prompt and its response-start context $c(x)$ (everything preceding the first semantic token, including chat templates, whitespace, and markers like `<think>`), REFT extracts the policy's top-$N$ valid first-token candidates, subsamples $K$ of them uniformly without replacement, allocates $G/K$ independent continuations to each selected token under the unchanged decoder, and passes the resulting $G$ rollouts directly to standard verifier scoring and group-normalized policy optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt & Response-Start Context c(x)"] --> B["Top-N First-Token Candidate Extraction<br/>Select top-N valid tokens from policy prior"]
    B --> C["Uniform Subsampling & Even Budget Allocation<br/>Sample K tokens, assign G/K rollouts each"]
    C --> D["Standard Continuation & Uncorrected RLVR Update<br/>Unchanged decoder + GRPO/DAPO loss"]
    D --> E["Policy Parameter Update"]
```

### Key Designs

**1. Top-N First-Token Candidate Extraction: Bounding a Low-Load Exploration Pool from the Policy Prior**

Injecting hand-crafted prefixes or external prompts risks distribution shift and breaks generality across domains. REFT instead defines the response-start context $c(x)$ per model family—skipping assistant headers, formatting delimiters, whitespace, and `<think>` scaffolds (or using just the assistant header for direct code generation)—and extracts the top-$N$ highest-probability valid semantic tokens $\mathcal{F}_N(x) = \{f_1(x), \dots, f_N(x)\}$ directly from the current behavior policy $\pi_{\theta_{\mathrm{old}}}(\cdot \mid c(x))$.

This design exploits the empirical probability–correctness decoupling window established in the diagnosis: across nine model–dataset pairs up to 72B, forced-first-token accuracy stays within a few percentage points across the top-20 ranks despite multi-order-of-magnitude probability drops (on Gemma4-31B-it, rank-1 probability is 0.995 vs. $3.22\times 10^{-7}$ at rank-20, while accuracy is 96.66% vs. 96.63%). Setting $N=20$ by default restricts exploration to plausible openers already supported by the policy, avoiding the quality erosion seen when expanding to $N=50$ or $100$ where extremely rare tokens waste rollout slots.

**2. Uniform Subsampling & Even Budget Allocation: Balancing Opener Coverage and Return Estimation**

Drawing $G$ distinct first tokens ($K=G$) maximizes opener variety but assigns only a single continuation to each branch, leaving a promising opener vulnerable to being misjudged from one unlucky reasoning trace; conversely, pinning the whole group to one opener ($K=1$) eliminates within-group routing diversity. REFT resolves this trade-off by selecting $K$ distinct tokens uniformly without replacement from $\mathcal{F}_N(x)$ (with $K$ dividing $G$, default $K=4$) and sampling $G/K$ independent continuations per token using the unmodified decoder:

$$\mathcal{Y}_G^{\mathrm{REFT}}(x) = \left\{(f, z_{f,j}) : f \in \mathcal{S}_K(x),\; z_{f,j} \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid c(x), f),\; j=1,\dots,G/K\right\}$$

This yields 2 continuations per selected opener when $G=8$ (GSM8K and code generation) and 4 when $G=16$ (BigMath). Within a single rollout group, the policy therefore contrasts multiple high-level problem framings—or, in direct code generation, alternative program organizations such as starting with an `import`, function definition, or input parser—while maintaining enough within-branch replication to stabilize return estimates.

**3. Standard Continuation & Uncorrected RLVR Update: Preserving Broadened Coverage at Zero Engine Overhead**

Once $\mathcal{Y}_G^{\mathrm{REFT}}(x)$ is collected, REFT feeds the trajectories straight into the standard GRPO or DAPO clipped objective without adding an importance-sampling correction for the uniform first-token draw. Because lower-ranked openers carry policy probabilities orders of magnitude below $1/N$, an importance ratio would crush their gradient weights and pull updates right back toward the concentrated prior REFT aims to broaden; meanwhile, the native PPO-style clipping in GRPO/DAPO keeps policy updates stable.

From a systems standpoint, REFT requires zero modification to vLLM or custom logits processors. For each batch of prompts, it performs a single standard log-probability query at the response-start position, samples $K$ candidates on the host CPU, appends each selected token ID to the prompt IDs of its assigned rollout slots, and runs standard vLLM decoding. Prefix KV caching, continuous batching, and total rollout budget remain intact, keeping step-level rollout latency at roughly $1.00\times$ standard GRPO.

### Loss & Training
REFT preserves the underlying group-normalized advantage of GRPO and DAPO across the $G$ rollout rewards $\{R_j\}_{j=1}^G$:

$$A_i = \frac{R_i - \operatorname{mean}(\{R_j\}_{j=1}^G)}{\operatorname{std}(\{R_j\}_{j=1}^G) + \epsilon}$$

paired with asymmetric PPO-style clipping ($\epsilon_{\mathrm{low}}=0.2, \epsilon_{\mathrm{high}}=0.28$). Math experiments train for 1,000 steps using AdamW-8bit, learning rate $5\times 10^{-6}$, batch size 128, and LoRA rank 32; GSM8K uses $G=8$ (max length 4,096; accuracy/format reward weights 2.0/0.2), while BigMath and BigMath-Easy use $G=16$ (max length 8,192; weights 1.0/0.2), with 4 policy updates per rollout for GRPO and 1 for DAPO. Code generation uses GRPO ($G=8$, max length 8,192) with the fraction of passed sandbox unit tests as reward. Training diagnostics confirm stability: out-of-clip token fractions stay below 0.02% on average ($1.61\times 10^{-4}$ for REFT vs. $8.18\times 10^{-5}$ for GRPO) with higher mean gradient norm (0.049 vs. 0.036) and no reward collapse or degenerate outputs.

## Key Experimental Results

### Main Results
On mathematical reasoning across six models (0.5B–14B) under GRPO and DAPO, REFT consistently improves Pass@1, Pass@8, and Pass@64. Math Avg. denotes the unweighted average over MATH-500, AIME24, AIME25, and AMC23 (excluding GSM8K). Even at 0.5B (Qwen2.5-0.5B-Instruct on GSM8K), GRPO + REFT raises Pass@1/8/64 from 51.71/78.17/91.05 to 54.21/79.68/93.71.

| Model & Method | GSM8K Pass@1 | GSM8K Pass@8 | GSM8K Pass@64 | Math Avg. Pass@1 | Math Avg. Pass@8 | Math Avg. Pass@64 |
|----------------|--------------|--------------|---------------|------------------|------------------|-------------------|
| Qwen2.5-3B-Instruct (GRPO) | 84.53 | 95.38 | 98.64 | 28.91 | 48.39 | 64.34 |
| Qwen2.5-3B-Instruct (GRPO + REFT) | **86.28** | **96.13** | **99.39** | **32.13** | **52.38** | **67.82** |
| Qwen2.5-3B-Instruct (DAPO) | 86.05 | 95.15 | 97.65 | 30.42 | 48.82 | 65.13 |
| Qwen2.5-3B-Instruct (DAPO + REFT) | **86.20** | **96.06** | **98.18** | **35.09** | **52.92** | **69.18** |
| Llama3.2-3B-Instruct (GRPO) | 75.66 | 92.12 | 97.95 | 17.02 | 36.20 | 55.03 |
| Llama3.2-3B-Instruct (GRPO + REFT) | **77.63** | **94.09** | **98.56** | **17.95** | **38.64** | **58.99** |
| Llama3.2-3B-Instruct (DAPO) | 73.84 | 93.10 | 97.35 | 18.26 | 38.90 | 56.28 |
| Llama3.2-3B-Instruct (DAPO + REFT) | **78.47** | **94.01** | **98.48** | **21.50** | **41.33** | **59.34** |
| Qwen2.5-7B-Instruct (GRPO) | 91.05 | 97.12 | 98.33 | 37.58 | 55.35 | 68.95 |
| Qwen2.5-7B-Instruct (GRPO + REFT) | **91.89** | **97.42** | **98.94** | **43.82** | **59.72** | **71.54** |
| Qwen2.5-7B-Instruct (DAPO) | 91.36 | 96.74 | **98.48** | 39.14 | 55.77 | 69.74 |
| Qwen2.5-7B-Instruct (DAPO + REFT) | **92.27** | **97.27** | 98.41 | **42.21** | **58.78** | **71.39** |
| Qwen3.5-9B (GRPO → GRPO + REFT) | - | - | - | 57.55 → **63.20** | - | - |
| Qwen2.5-14B-Instruct (GRPO → GRPO + REFT) | - | - | - | 40.93 → **45.04** | - | - |

On code-generation RLVR (GRPO, $G=8$, sandbox unit-test rewards), REFT improves all twelve comparisons across both an explicit-CoT reasoning model (DeepSeek-R1-Distill-Qwen-7B) and a direct-code model (Qwen2.5-Coder-3B-Instruct):

| Model & Method | HumanEval+ Pass@1 | HumanEval+ Pass@8 | MBPP+ Pass@1 | MBPP+ Pass@8 | LCB v4 Pass@1 | LCB v4 Pass@8 |
|----------------|-------------------|-------------------|--------------|--------------|---------------|---------------|
| DeepSeek-R1-Distill-Qwen-7B (GRPO) | 72.0 | 86.6 | 61.9 | 78.3 | 22.3 | 32.5 |
| DeepSeek-R1-Distill-Qwen-7B (GRPO + REFT) | **73.2** | **87.8** | **65.1** | **79.9** | **23.1** | **33.7** |
| Qwen2.5-Coder-3B-Instruct (GRPO) | 79.3 | 90.2 | 63.8 | 79.1 | 10.2 | 17.8 |
| Qwen2.5-Coder-3B-Instruct (GRPO + REFT) | **82.3** | **92.1** | **64.8** | **80.7** | **10.8** | **18.8** |

### Ablation Study
Under a strictly matched setup (Qwen2.5-3B-Instruct, GSM8K, GRPO, $G=8$), the authors compare REFT against prior diversification baselines, positional and temperature controls, first-token loss masking, and $(N, K)$ sweeps:

| Config | Pass@1 | Pass@8 | Pass@64 | Rollout Time | Note |
|--------|--------|--------|---------|--------------|------|
| GRPO (standard sampling) | 84.53 | 95.38 | 98.64 | $1.00\times$ | baseline |
| GRPO + REFT ($N=20, K=4$) | **86.28** | **96.13** | **99.39** | $\approx 1.00\times$ | leads across all three budgets |
| Rollout-MT | 85.06 | 95.45 | 98.33 | $3.80\times$ | multi-temperature rollouts; drops below GRPO at Pass@64 |
| Token-MT | 85.67 | 95.68 | 97.95 | $1.34\times$ | high-entropy token temperature; degrades Pass@64 |
| LATR | 84.61 | 96.06 | 97.73 | $4.81\times$ | lookahead tree branching; highest cost, lowest Pass@64 |
| First-token $T=2.0$ | 85.59 | 95.83 | 98.56 | - | raises first-token temp without guaranteeing coverage |
| Second-token control | 85.29 | 95.60 | 98.48 | - | REFT at token 2; constrained by sampled first token |
| Max-entropy control | 85.37 | 95.45 | 97.95 | - | REFT at max-entropy token in first 64; mid-step disruption |
| GRPO + first-token mask | 84.61 | 95.75 | 98.64 | - | zeroing first-token loss alone barely moves GRPO |
| GRPO + REFT + first-token mask | 85.75 | 95.98 | 99.01 | - | REFT still outperforms masked GRPO at every budget |
| REFT ($N=10 / 50 / 100, K=4$) | 86.20 / 85.82 / 85.14 | 95.83 / 95.30 / 94.92 | - | - | overly wide $N$ dilutes budget on rare openers |
| REFT ($N=20, K=1 / 2 / 8$) | 84.23 / 85.51 / 85.82 | 95.15 / 95.68 / 95.38 | - | - | $K=1$ lacks coverage; $K=8$ gives 1 noisy trace per token |

### Key Findings
- **No Pass@1 vs. Pass@64 trade-off**: While Rollout-MT, Token-MT, and LATR all improve Pass@1 and Pass@8 at the expense of Pass@64 (dropping below standard GRPO), REFT is the only method to win at every budget, adding +3.13 Pass@64 points on Math Avg. on average (with 3-seed GRPO repetitions confirming +3.10 to +5.07 Pass@1 gains).
- **Gains stem from broadened continuation coverage rather than first-token de-biasing**: Zeroing the first-token policy loss under standard GRPO leaves performance virtually unchanged (84.53 → 84.61), whereas applying the same mask to REFT still beats masked GRPO across Pass@1/8/64. Moreover, REFT reduces the rate of all-wrong zero-variance groups during training, proving that added diversity reaches valid solutions rather than merely varying failures.
- **Slightly lower wall-clock cost and intact general utility**: Across profiled runs, REFT produces 5.55% shorter completions on average (321.66 → 303.82 tokens) and reduces GPU-hours by 0.41% relative to standard sampling. Evaluated with standard inference (no REFT at test time) on IFEval, BBH, and MMLU-Pro, REFT matches or slightly exceeds both the base instruct model and standard GRPO within 0.2 points.

## Highlights & Insights
- **Inverting the high-entropy exploration dogma**: Rather than chasing uncertain mid-trajectory forks, the paper demonstrates that a model's most confident opening decision hides the cheapest exploration leverage—low semantic load preserves accuracy, while its initial autoregressive position reroutes the entire continuation.
- **Surgical causal isolation via positional and masking controls**: Shifting the identical sampler to token 2 or the max-entropy token, alongside a first-token loss mask, cleanly separates "broader rollout coverage" from "suppressed opener reinforcement" and localizes the gain to explicit first-token routing.
- **Zero-friction systems integration**: Implementing REFT via one log-probability query plus appending a single token ID to prompt IDs preserves vLLM prefix caching and continuous batching without engine patches; the same mechanism transfers naturally to tool-use and agentic RLVR where opening formatting choices heavily steer downstream trajectories.

## Limitations & Future Work
- **Uncorrected off-policy update at the first token**: Omitting importance-sampling correction is empirically stable over 1,000 LoRA steps, but whether off-policy drift accumulates under much longer full-parameter RLVR runs or non-binary reward landscapes warrants further investigation.
- **Static global $(N, K)$ hyperparameters**: Using fixed $N=20, K=4$ across all models ignores differences in prior sharpness (e.g., softer base models vs. near-deterministic instruct checkpoints); adaptive candidate width based on first-token entropy or cumulative mass is a natural extension.
- **Evaluation confined to single-turn verifiable domains**: All training and verification occur on math reasoning and sandboxed Python coding; it remains open whether first-token exploration carries the same low-load, high-leverage property in multi-turn agentic or open-ended generation tasks.

## Related Work & Insights
- **vs Multi-Temperature Sampling (Rollout-MT / Token-MT)**: These methods vary temperature across rollouts or at high-entropy tokens, yet still fail to reliably sample $10^{-5}$-probability openers in small groups while destabilizing mid-reasoning steps; REFT achieves strictly better Pass@1/8/64 at $1.00\times$ rollout time vs. $1.34\times$–$3.80\times$.
- **vs High-Entropy Tree Search (LATR / Entropy-Tree / ERPO)**: Tree-based methods branch and prune at uncertain mid-trajectory pivots at high compute cost ($4.81\times$ for LATR); REFT diversifies upfront before contextual dependencies accumulate, making it much simpler and potentially complementary to mid-sequence exploration.
- **vs Prefix-Reuse Acceleration (PROS / SRT)**: Prefix-reuse methods amortize early tokens as shared scaffolding to cut rollout latency; this paper's diagnosis warns that pinning shared prefixes can inadvertently seal off viable semantic regions, highlighting a trade-off between prefix sharing and early routing diversity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Challenges the entrenched focus on high-entropy reasoning forks by uncovering and exploiting the low-load, high-leverage asymmetry at the first semantic token.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 0.5B–14B training (diagnostics up to 72B), GRPO and DAPO, math and code RLVR, Pass@1/8/64, matched baseline/positional/masking controls, 3-seed runs, and general-utility checks.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp diagnostic narrative, well-motivated controls, and clear, restrained exposition throughout.
- Value: ⭐⭐⭐⭐⭐ Extremely lightweight, engine-agnostic, cost-free, and consistently effective—immediately practical for any GRPO/DAPO RLVR pipeline.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale](multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult.md)
- [\[ICLR 2026\] HiPO: Self-Hint Policy Optimization for RLVR](../../ICLR2026/llm_reasoning/hipo_self-hint_policy_optimization_for_rlvr.md)
- [\[ICLR 2026\] Quantile Advantage Estimation: Stabilizing RLVR for LLM Reasoning](../../ICLR2026/llm_reasoning/quantile_advantage_estimation_stabilizing_rlvr_for_llm_reasoning.md)
- [\[EMNLP 2026\] SimLens: Two-Token Continuation for Early Exit in Single-Token Decision Tasks](../../EMNLP2026/llm_reasoning/simlens_two_token_continuation_for_early_exit_in_single_token_decision_tasks_1568.md)
- [\[ICLR 2026\] Beyond Magnitude: Leveraging Direction of RLVR Updates for LLM Reasoning](../../ICLR2026/llm_reasoning/beyond_magnitude_leveraging_direction_of_rlvr_updates_for_llm_reasoning.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] STAPO: Stabilizing Reinforcement Learning for LLMs by Silencing Rare Spurious Tokens
description: >-
  [NeurIPS 2026][Reinforcement Learning][LLM Reasoning] Addressing late-stage entropy instability and performance collapse in LLM reinforcement learning, STAPO demonstrates that a tiny fraction (~0.01%) of rare, non-causal "spurious tokens" receive disproportionately amplified gradients under sequence-level rewards, and introduces a dynamic Silencing Spurious Tokens (S2T) mechanism that masks low-probability, low-entropy tokens to stabilize policy entropy and substantially boos…
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "LLM Reasoning"
  - "RL Stability"
  - "Spurious Token Silencing"
  - "Policy Entropy Collapse"
  - "Group Relative Policy Optimization"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok/) for clean math rendering, diagrams, and cross-venue search.

# STAPO: Stabilizing Reinforcement Learning for LLMs by Silencing Rare Spurious Tokens

**Conference**: NeurIPS 2026  
**arXiv**: [2602.15620](https://arxiv.org/abs/2602.15620)  
**OpenReview**: [https://openreview.net/forum?id=xnL7HqJSHm](https://openreview.net/forum?id=xnL7HqJSHm)  
**Code**: [https://github.com/didi/STAPO](https://github.com/didi/STAPO)  
**Area**: Reinforcement Learning  
**Keywords**: LLM Reasoning, RL Stability, Spurious Token Silencing, Policy Entropy Collapse, Group Relative Policy Optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok/)  

## TL;DR
Addressing late-stage entropy instability and performance collapse in LLM reinforcement learning, STAPO demonstrates that a tiny fraction (~0.01%) of rare, non-causal "spurious tokens" receive disproportionately amplified gradients under sequence-level rewards, and introduces a dynamic Silencing Spurious Tokens (S2T) mechanism that masks low-probability, low-entropy tokens to stabilize policy entropy and substantially boost mathematical reasoning across Qwen 1.7B–14B models.

## Background & Motivation
In reinforcement learning for complex mathematical and programmatic reasoning in large language models (LLMs), directly optimizing for outcome verifiability via algorithms like RLVR and GRPO has proven essential for eliciting chain-of-thought (CoT) and self-reflective capabilities. However, practitioners routinely observe catastrophic optimization failures during extended RL fine-tuning: models either succumb to premature entropy collapse, losing exploratory diversity and freezing in suboptimal states, or suffer explosive entropy surges under aggressive exploration schemes (such as DAPO, SAPO, and 20-Entropy), causing long reasoning trajectories to degenerate into repetitive loops, broken syntax, or incoherent gibberish.

The fundamental tension behind this training instability lies in the mismatch between coarse-grained sequence-level credit assignment and token-level semantic heterogeneity. In standard outcome-based verification, entire responses receive a uniform reward scalar; as long as the terminal answer matches ground truth, every intermediate token inherits the exact same positive advantage estimate. In practice, correct trajectories frequently contain incidental imperfections—such as syntactic colloquialisms, typographic anomalies, arithmetic hallucinations that accidentally cancel out, or malformed formatting delimiters—that contribute nothing to genuine mathematical deduction and carry extremely low prior probabilities under the pre-trained model. Because policy gradient norms are inversely bounded by sampling probabilities, these rare tokens receive disproportionately massive gradient updates when rewarded, violently destabilizing the policy distribution and triggering explosive entropy growth.

Prior stabilization techniques address this issue primarily through coarse macroscopic interventions, such as adding global entropy regularizers, reweighting sequence advantages, or blindly zeroing out all low-probability tokens. Crucially, empirical evidence shows that blanket suppression of rare tokens (e.g., JustRL-FullMask) extinguishes vital exploratory bifurcations and induces fatal entropy collapse, while global regularization fails to distinguish token-level utility. **The core idea is to decouple low-probability tokens based on the conditional entropy of their local generation state into exploratory bifurcations versus destructive noise, introducing the Silencing Spurious Tokens (S2T) mechanism to selectively mask only the tiny subset of tokens (~0.01%) that exhibit both low probability and low entropy, eliminating gradient shockwaves while fully safeguarding exploratory reasoning.**

## Method

### Overall Architecture
STAPO (Spurious-Token-Aware Policy Optimization) builds upon the critic-free Group Relative Policy Optimization (GRPO / DAPO) pipeline. Given an input prompt, the policy network autoregressively samples a group of candidate reasoning rollouts. An external rule-based verifier checks the terminal answer to assign outcome rewards and compute standardized group-relative advantages. Prior to computing parameter updates, STAPO applies token-level diagnostics to extract the conditional sampling probability $p_{i,t}$ and local Shannon entropy $h_{i,t}$. An adaptive binary mask $\mathbb{I}^{\mathrm{S2T}}_{i,t}$ identifies and zeroes out gradient contributions from destructive spurious tokens, while dynamically rescaling the objective denominator to normalize strictly over active tokens.

The end-to-end operational pipeline is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input mathematical prompt x<br/>Sample rollout group {y_1, ..., y_G}"] --> B["Outcome verification & advantage estimation<br/>Compute group-standardized advantage A_hat_i"]
    B --> C["Token-level state statistics<br/>Extract token probability p_i,t and distribution entropy h_i,t"]
    C --> D["S2T spurious token detection<br/>Positive advantage + low probability + quantile low-entropy check"]
    D --> E["Dynamically normalized masked objective<br/>Zero spurious token loss and rescale by valid token count"]
    E --> F["Stable policy update π_θ<br/>Suppress gradient explosion while sustaining exploratory entropy"]
```

### Key Designs

**1. Microscopic spurious token dynamics and policy gradient norm bounds: isolating the origin of gradient shocks**
In verifiable-reward reinforcement learning, low-probability tokens are not uniformly exploratory. The paper establishes formal theoretical lower and upper bounds on the squared $\ell_2$-norm of the policy gradient with respect to pre-softmax logits $\bm{a}_{i,t}$:
$$|w_{i,t}|^{2}\Bigl(1-2\pi_{\theta}(y_{i,t})+e^{-\mathcal{H}(\pi_{\theta})}\Bigr) \leq \|\nabla_{\bm{a}_{i,t}}\mathcal{J}\|^{2} \leq |w_{i,t}|^{2}\Bigl(2-2\pi_{\theta}(y_{i,t})-C_{V}\mathcal{H}(\pi_{\theta})^{2}\Bigr)$$
where $C_{V}=\frac{|\mathcal{V}|-1}{|\mathcal{V}|(\ln|\mathcal{V}|)^{2}}$. This bound formally reveals that when a sampled token has near-zero probability $\pi_{\theta}(y_{i,t}) \to 0$ in a state of low entropy $\mathcal{H}(\pi_{\theta}) \to 0$, the logit gradient norm reaches its theoretical peak. In confident, low-entropy states, the model possesses canonical, well-calibrated candidate continuations; the selection of an outlier token represents an accidental sampling artifact. When coupled with a positive trajectory advantage $\hat{A}_i > 0$, the scaling weight $w_{i,t}$ explodes, transmitting massive gradient shocks into intermediate transformer representations and destabilizing language fluency.

**2. S2T silencing spurious tokens mechanism: adaptively decoupling exploratory branches from destructive noise**
To prevent blanket suppression from extinguishing genuine exploration, STAPO partitions the token landscape into four quadrants along token probability and distribution entropy. Low-probability tokens in high-entropy states correspond to essential procedural and self-correcting reasoning markers (such as "Let", "Wait", "So"), whereas low-probability tokens in low-entropy states represent destructive anomalies (typographical slips, syntax errors, and arithmetic hallucinations). The S2T mechanism instantiates a binary gating mask:
$$\mathbb{I}^{\mathrm{S2T}}_{i,t}=\begin{cases}0,&\text{if } \hat{A}_{i}>0 \land \pi_{\theta}(y_{i,t}\mid\bm{x},\bm{y}_{i,<t}) < \tau_{p} \land \mathcal{H}(\pi_{\theta}(\cdot\mid\bm{x},\bm{y}_{i,<t})) < \tau_{h}^{(q)},\\ 1,&\text{otherwise}\end{cases}$$
where $\tau_p=0.002$ is a fixed rarity threshold, and $\tau_{h}^{(q)}$ is an adaptive threshold dynamically computed as the $q$-th quantile (default $q=75\%$) of Shannon entropy evaluated over all positive-advantage low-probability tokens within each mini-batch. S2T silences only the bottom $q$ fraction of confident outliers while leaving the top $1-q$ fraction of exploratory branch points intact.

**3. Dynamically normalized spurious-token-aware objective: maintaining unbiased gradient expectation**
When incorporating the S2T mask into the asymmetric clip-higher surrogate objective, simply nullifying loss entries without adjusting the batch normalization denominator would artificially attenuate the effective gradient magnitude. STAPO formulates the policy objective as:
$$\mathcal{J}_{\mathrm{STAPO}}(\theta)=\mathbb{E}_{\bm{x}\sim\mathcal{D},\{\bm{y}_{i}\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}}\left[\frac{1}{\sum_{i=1}^{G}\sum_{t=1}^{|\bm{y}_{i}|}\mathbb{I}^{\mathrm{S2T}}_{i,t}}\sum_{i=1}^{G}\sum_{t=1}^{|\bm{y}_{i}|}\mathbb{I}^{\mathrm{S2T}}_{i,t}\cdot\min\left(\rho_{i,t}(\theta)\hat{A}_{i},\,\mathrm{clip}(\rho_{i,t}(\theta),1-\epsilon_{\mathrm{low}},1+\epsilon_{\mathrm{high}})\hat{A}_{i}\right)\right]$$
This dynamic normalization rescales surrogate updates strictly by the cardinality of active, unmasked tokens. As a result, spurious tokens are completely prevented from corrupting policy parameters without inducing gradient starvation across valid reasoning steps.

### Loss & Training
The framework operates without an auxiliary critic network or explicit KL penalty term, enforcing policy constraints purely through group-relative advantage normalization and asymmetric probability ratio clipping $[1-\epsilon_{\mathrm{low}}, 1+\epsilon_{\mathrm{high}}]=[0.8, 1.28]$. Training utilizes the AdamW optimizer with a constant learning rate of $1\times 10^{-6}$, 10 warmup steps, and global gradient clipping at 1.0. Fast rollouts are orchestrated using vLLM across 64 NVIDIA H20 GPUs with group size $G=8$, maximum response length of 15k tokens, and a global batch size of 256 on DAPO-MATH-17K.

## Key Experimental Results

### Main Results
Evaluation spans six challenging competition-level mathematical reasoning benchmarks (AIME24, AIME25, AMC23, MATH500, Minerva, and OlympiadBench) across Qwen 1.7B, 8B, and 14B base models under both training-aligned ($\rho_{\mathrm{T}}=1.0, \text{top-}p=1.0$) and greedy-constrained ($\rho_{\mathrm{T}}=0.7, \text{top-}p=0.9$, shown in parentheses) decoding setups:

| Model & Algorithm | AIME24 | AIME25 | AMC23 | MATH500 | Minerva | Olympiad | Avg (1.0/1.0) | Avg (0.7/0.9) |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-1.7B** | | | | | | | | |
| GRPO | 7.60 (10.42) | 3.33 (3.33) | 37.81 (39.84) | 65.90 (66.40) | 33.73 (34.83) | 31.16 (31.42) | 29.92 | 31.04 |
| 20-Entropy | 11.98 (17.40) | 6.67 (11.67) | 42.66 (47.58) | 63.70 (64.90) | 21.23 (24.45) | 31.34 (32.31) | 29.60 | 33.05 |
| JustRL | 9.17 (15.73) | 6.67 (9.28) | 43.20 (48.28) | 66.25 (70.10) | 30.61 (32.08) | 30.71 (32.90) | 31.10 | 34.73 |
| **STAPO (Ours)** | **18.44** (19.27) | **10.00** (13.33) | **54.22** (53.12) | **73.10** (71.80) | 28.40 (26.10) | **36.94** (36.80) | **36.85** | **36.74** |
| **Qwen3-8B** | | | | | | | | |
| GRPO | 31.25 (32.50) | 24.69 (24.17) | 75.23 (74.14) | 88.90 (88.85) | 55.88 (53.58) | 61.50 (58.34) | 56.24 | 55.26 |
| 20-Entropy | 31.25 (36.15) | 27.50 (27.39) | 79.92 (80.00) | 89.85 (89.85) | 54.78 (54.23) | 62.50 (60.39) | 57.63 | 58.00 |
| JustRL | 25.21 (35.83) | 21.98 (26.04) | 73.52 (81.48) | 84.90 (87.55) | 47.33 (51.03) | 51.26 (56.57) | 50.70 | 56.42 |
| **STAPO (Ours)** | **38.33** (41.04) | **33.33** (29.37) | **83.12** (80.23) | **90.95** (91.40) | **56.80** (55.70) | **63.20** (63.32) | **60.96** | **60.18** |
| **Qwen3-14B** | | | | | | | | |
| GRPO | 41.04 (42.40) | 35.00 (26.67) | 80.08 (82.81) | 91.60 (91.00) | 57.35 (56.89) | 63.87 (63.39) | 61.49 | 60.53 |
| 20-Entropy | 42.08 (48.96) | 34.06 (39.48) | 84.45 (87.73) | 91.65 (92.30) | 51.10 (54.78) | 61.30 (63.95) | 60.77 | 64.53 |
| JustRL | 34.48 (50.83) | 18.33 (38.33) | 76.41 (89.06) | 89.10 (93.30) | 54.60 (59.93) | 61.54 (68.81) | 55.74 | 66.71 |
| **STAPO (Ours)** | **51.04** (52.81) | **41.67** (41.15) | **89.63** (90.78) | **93.60** (93.70) | **59.74** (59.38) | **70.92** (68.95) | **67.76** | **67.80** |

### Ablation Study
Ablations on Qwen3-1.7B-Base compare alternative masking heuristics applied to positive-advantage rare tokens:

| Masking Strategy | AIME24 Acc (%) | Entropy Dynamic Profile | Diagnostic Rationale |
|---|---|---|---|
| **STAPO (Low-Entropy Mask, q=75%)** | **18.44** | Stable & tightly concentrated in upper percentiles | Selectively removes destructive outlier noise while safeguarding exploration |
| Random Masking | 12.10 | Gradual decay | Uniformly discards rare tokens without semantic discrimination |
| High-Entropy Masking | 5.20 | Rapid plunge & collapse | Suppresses pivotal structural fork tokens ("Let", "Wait"), destroying CoT depth |
| Full Masking (JustRL-FullMask) | 3.10 | Complete catastrophic collapse | Freezes policy variance across all rare tokens, halting optimization |
| Unmasked Baseline (JustRL Default) | 9.17 | Explosive late-stage entropy divergence | Outlier gradient shocks lead to unconstrained repetition and drift |

### Key Findings
- **Silencing fewer than 0.01% of tokens stabilizes the entire trajectory**: Throughout RL fine-tuning on 1.7B, 8B, and 14B models, the fraction of tokens meeting the S2T criteria remains consistently below 0.01% (Figure 6). Suppressing this negligible subset completely eliminates optimization divergence.
- **High-entropy rare tokens are essential for reasoning longevity**: High-entropy and full-masking ablations confirm that low-probability tokens situated at divergent decision forks carry vital reasoning self-reflection; penalizing them induces immediate reasoning breakdown.
- **Intrinsic distribution robustness supersedes decoding crutches**: Under unrestrained temperature sampling ($\rho_{\mathrm{T}}=1.0, \text{top-}p=1.0$), STAPO extends its performance lead over baselines (gaining +18.49% on 1.7B and +10.20% on 14B), confirming that the underlying policy distribution is genuinely cleaner and less reliant on truncation heuristics.

## Highlights & Insights
- **Microscopic lens on RL instability**: Moving beyond macroscopic sequence-level KL penalties or batch advantage reweighting, STAPO targets the atomic origin of gradient disruption—rare, non-causal tokens amplified by coarse credit assignment.
- **Synergistic entropy-probability decoupling**: The paper resolves the exploration-stability paradox by recognizing that scalar probability thresholds conflate creative search with destructive noise; dynamic entropy quantiles provide the missing discriminative coordinate.
- **Zero-overhead drop-in applicability**: S2T requires only simple forward-pass threshold comparisons and boolean masking during backward propagation, incurring negligible computational overhead while integrating seamlessly into modern RL frameworks (veRL, OpenRLHF, vLLM).

## Limitations & Future Work
- **Scope restricted to positive-advantage sequences**: Current S2T filtering operates strictly on rewarded rollouts ($\hat{A}_i > 0$); mechanisms governing erroneous credit assignment in failed or penalizing rollouts remain unexplored.
- **Domain coverage centered on verifiable mathematics**: Empirical evaluations focus on mathematical benchmarks (DAPO-MATH-17K, AIME, OlympiadBench); validation on soft-reward domains such as creative writing, conversational alignment, and multimodal agents is left for future research.
- **Heuristic rarity threshold**: While the entropy boundary $\tau_h^{(q)}$ is dynamic, the probability cutoff $\tau_p=0.002$ is a fixed scalar constant, which could potentially benefit from schedule-dependent adaptive calibration.

## Related Work & Insights
- **vs GRPO / DAPO**: GRPO and DAPO introduce group advantage normalization and asymmetric clipping but remain prone to late-stage entropy explosion or collapse. STAPO rectifies their micro-level objective by eliminating spurious gradient shocks.
- **vs 20-Entropy**: While 20-Entropy promotes high-entropy minority tokens to stimulate search, it often induces uncontrollable late-stage entropy inflation; STAPO selectively protects high-entropy tokens while aggressively pruning low-entropy outliers.
- **vs Low-Probability Regularization (Lp-Reg)**: Lp-Reg dampens updates using scalar probability cutoffs alone, failing to differentiate between legitimate branching points and confident hallucinations; STAPO provides an orthogonal, entropy-aware partition.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Rigorously demonstrates and bounds the microscopic gradient failure mode of rare tokens under sequence-level RL rewards.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across three model scales (1.7B to 14B) and six competition-level mathematical benchmarks with gradient norm proofs and ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations, transparent empirical visualizations, and exceptionally well-structured exposition.
- Value: ⭐⭐⭐⭐⭐ Delivers an efficient, principled solution to one of the most pervasive training collapse failure modes in post-training reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Stochastic Matching Bandits with Rare Optimization Updates](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stochastic_matching_bandits_with_rare_optimization_updates/)
- [\[ICLR 2026\] BAPO: Stabilizing Off-Policy Reinforcement Learning for LLMs via Balanced Policy Optimization with Adaptive Clipping](../../ICLR2026/reinforcement_learning/bapo_stabilizing_off-policy_reinforcement_learning_for_llms_via_balanced_policy_.md)
- [\[NeurIPS 2026\] Stabilizing Policy Optimization via Logits Convexity](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stabilizing_policy_optimization_via_logits_convexity/)
- [\[ICLR 2026\] Do Not Let Low-Probability Tokens Over-Dominate in RL for LLMs](../../ICLR2026/reinforcement_learning/do_not_let_low-probability_tokens_over-dominate_in_rl_for_llms.md)
- [\[NeurIPS 2026\] Evolutionary System Prompt Learning for Reinforcement Learning in LLMs](evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms.md)

</div>

<!-- RELATED:END -->

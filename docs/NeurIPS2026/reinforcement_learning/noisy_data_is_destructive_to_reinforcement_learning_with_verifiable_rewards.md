---
title: >-
  [Paper Note] Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards
description: >-
  [NeurIPS 2026][Reinforcement Learning][RLVR] Demonstrates that prior claims of RLVR robustness to 100% label noise stemmed from contamination by correct annotations; after rigorous multi-stage re-verification, truly noisy data proves destructive to RLVR, existing algorithmic improvements cannot compensate, and real-world Text2SQL noise causes a 5-12% performance drop.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "reinforcement_learning"
  - "RLVR"
  - "Data Quality"
  - "GRPO"
  - "Mathematical Reasoning"
date: 2026-10-31
content_hash: 22c9534e3f257b77
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards/) for clean math rendering, diagrams, and cross-venue search.

# Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards

**Conference**: NeurIPS 2026  
**arXiv**: [2603.16140](https://arxiv.org/abs/2603.16140)  
**OpenReview**: [https://openreview.net/forum?id=UY4F6bcSSP](https://openreview.net/forum?id=UY4F6bcSSP)  
**Paper**: [https://arxiv.org/abs/2603.16140](https://arxiv.org/abs/2603.16140)  
**Code**: [https://github.com/uiuc-kang-lab/noisy-rlvr](https://github.com/uiuc-kang-lab/noisy-rlvr)  
**Area**: Reinforcement Learning  
**Keywords**: RLVR, Annotation Noise, Data Quality, GRPO, Confirmation Bias Loop  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards/)  

## TL;DR
Challenging recent claims that reinforcement learning with verifiable rewards (RLVR) is inherently robust to annotation noise, this paper shows that prior "100% noisy" datasets suffered from severe clean-data contamination (at least 16.4%); after rectifying the data via a multi-stage re-verification pipeline, truly noisy data proves destructive to RLVR, existing algorithmic mitigations fail to compensate, and real-world human annotation errors induce 5–12% performance degradation.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR, exemplified by DeepSeek-R1 and the GRPO family) has emerged as the premier post-training paradigm for scaling complex reasoning in large language models. However, acquiring verified ground-truth labels at scale remains prohibitively labor-intensive and error-prone. A growing body of recent literature (e.g., Shao et al., Spurious Rewards; Lv et al., 2025) proposed an intriguing yet counter-intuitive "noise robustness hypothesis": they claimed that with modern algorithmic safeguards (such as reward shaping, objective corrections, and asymmetric clipping), models trained on 100% incorrect annotations or up to 40% random reward flips could achieve reasoning gains nearly indistinguishable from training on clean data (e.g., within 5% on MATH-500). This perspective rapidly fostered an optimistic consensus that data curation is secondary to algorithmic ingenuity.

This optimism directly conflicts with fundamental policy gradient theory. In RLVR, optimization gradients are guided entirely by relative advantage estimates derived from equivalence checking against reference annotations. If reference annotations are purely incorrect, policy updates should logically reinforce flawed reasoning trajectories. Upon inspecting the "100% noisy" math reasoning datasets released in prior work (curated from incorrect generations of Qwen2.5-Math-7B on DeepScaleR), the authors uncovered a critical data contamination flaw: math problems frequently admit multiple valid algebraic forms (insufficient ground-truth coverage), and rigid symbolic verifiers fail across differing syntactic formats. As a consequence, many annotations labeled as "incorrect" were in fact completely valid mathematical solutions. It was this hidden subset of correct answers that artificially inflated the performance of models trained on nominal "noise."

To eliminate this confounding artifact and rigorously map the true boundaries of RLVR data tolerance, this paper conducts a comprehensive empirical refutation. **Core idea: develop a multi-stage data re-verification pipeline combining frontier model full-solution discovery, symbolic equivalence checking, LLM-as-a-Judge filtering, and double-blind manual auditing to curate a truly uncontaminated noisy dataset, thereby demonstrating across 6 base models, 6 benchmarks, and 5 state-of-the-art algorithms that pure label noise and real-world human errors severely degrade RLVR reasoning performance beyond the rescue of algorithmic mitigations.**

## Method

### Overall Architecture
The investigation is structured around two key methodological phases: first, curating a genuinely clean-data-free synthetic noise dataset alongside an expert-corrected real-world Text2SQL dataset; second, benchmarking policy optimization across diverse noise models, corruption ratios, and algorithmic variants under strictly decoupled experimental conditions. The full workflow takes flawed historical datasets and naturally noisy BIRD benchmarks as inputs, runs them through multi-stage semantic sanitization, and trains models on SkyRL and Tinker infrastructures to analyze policy entropy, reasoning lengths, and capability boundaries.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Datasets<br/>DeepScaleR Noise Subset / BIRD Annotations"] --> B["Multi-Stage Data Re-verification Pipeline<br/>Full Ground-Truth Expansion & Semantic Equivalence"]
    B --> C["Noise Modeling & Dataset Partitioning<br/>Clean / Truly Noisy / Random / Format-only / Corrected"]
    C --> D["RLVR Multi-Algorithm Comparative Optimization<br/>GRPO / Dr. GRPO / TIS / DAPO / SAPO / PGFC"]
    D --> E["Dual-Dimensional Dynamic & Capability Evaluation<br/>Pass@k Reasoning Boundary, Length & Bias Loop"]
```

### Key Designs

**1. Multi-Stage Data Re-verification Pipeline: Eliminating Hidden Clean-Label Contamination**

To systematically resolve the dual failure modes of prior noisy datasets—insufficient ground-truth annotations (where valid alternative representations are flagged as wrong) and inadequate equivalence verification (where differing formatting breaks symbolic parsers)—the paper introduces a 4-stage filtering pipeline:
- **GPT-5 Pro Full Ground-Truth Discovery**: Given the question and initial single-answer label, GPT-5 Pro is prompted to exhaustively discover all legitimate mathematical formulations and alternative expressions, substantially broadening the set of acceptable gold answers;
- **Enhanced Symbolic Equivalence Verification**: Using math-verify, candidate "incorrect" responses are tested against the expanded gold solution set;
- **LLM-as-a-Judge Semantic Filtering**: For outputs that pass symbolic checks, GPT-5 acts as an impartial judge evaluating whether any candidate annotation is semantically or algebraically equivalent to any member of the correct set;
- **Iterative Manual Inspection**: Random batches of 100 samples are inspected by the authors. Any judge discrepancies are codified into updated prompt instructions. In the final validation round, the manual audit error was 0%, guaranteeing with 95% confidence that residual contamination is upper-bounded at 3% under a binomial proportion model.

The pipeline identified that 9.0% of the initial dataset suffered from incomplete gold labels. In total, 16.4% of ostensibly "incorrect" items were proven valid and purged, yielding an uncontaminated benchmark of 12,769 genuinely noisy math problems.

**2. Systematic Correction of Real-World Human Annotation Errors: The Text2SQL Case Study**

To confirm whether synthetic findings generalize to natural engineering environments, the authors investigated Text2SQL tasks, where natural language ambiguity and complex schema joins frequently induce human labeling errors. Sampling 600 training instances from the BIRD benchmark (`BIRD-600-Original`), the authors instituted an independent double-check protocol: one author formulated a corrected SQL query while a second independently verified execution consistency on the database. Conflicts were arbitrated by a third author. The audit revealed that 372 out of 600 instances (62%) contained genuine annotation flaws. Correcting them produced `BIRD-600-Corrected`, establishing a solid baseline for measuring the destructive impact of real-world human annotation noise.

**3. Confirmation Bias Loop Diagnosis: Mechanistic Failure Under Noisy Supervision**

To uncover why truly noisy rewards cripple model capabilities, the paper tracked average training reward and policy entropy trajectories:
- When optimized on its own past incorrect outputs, the model does not acquire novel reasoning pathways; rather, it exploits pre-existing high-probability flaws embedded in its pre-trained prior distribution;
- Under 100% noise, the model achieved a 149% higher average reward while experiencing a 9% steeper collapse in policy entropy compared to clean training. This dynamic establishes a pathological "Confirmation Bias Loop": the policy rapidly becomes overconfident in its flawed priors, terminates stochastic exploration prematurely, contracts reasoning chain lengths, and causes its general problem-solving boundaries to atrophy.

### Loss & Training

In mathematical reasoning runs, the policy is optimized via Group Relative Policy Optimization (GRPO). For a question-answer prompt $(q, a)$, the learner samples a candidate group $\{\tau_1, \ldots, \tau_G\}$ and optimizes the token-level clipped surrogate objective:
$$\mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|\tau_i|}\sum_{t=1}^{|\tau_i|}\left(\min\left(r_{i,t}\hat{A}_i, \text{clip}(r_{i,t}, 1\pm\epsilon)\hat{A}_i\right)\right)\right]$$
with standardized advantage:
$$\hat{A}_i = \frac{R(\tau_i, a) - \text{mean}\left(\{R(\tau_j, a)\}_{j=1}^G\right)}{\text{std}\left(\{R(\tau_j, a)\}_{j=1}^G\right)}$$
Evaluated algorithmic extensions address three specific failure modes:
1. **Gradient Bias Mitigation**: Dr. GRPO applies sequence-mean loss reduction ($\frac{1}{B}\sum_{i=1}^B \frac{1}{T_{\max}}\sum_t \ell_{i,t}$) to eradicate length-induced gradient skew; Truncated Importance Sampling (TIS) caps off-policy probability ratios at 2.0; Policy Gradient with Forward Correction (PGFC) uses the exact noise rate $\rho$ to analytically debias advantage calculation;
2. **Dynamic Sampling**: DAPO and TIS dynamically filter out non-informative rollout groups where reward variance is zero;
3. **Adaptive / Asymmetric Clipping**: DAPO enforces asymmetric bounds ($\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$), while SAPO computes group-advantage-conditioned soft clipping thresholds ($\tau_+=1.0, \tau_-=1.05$).

## Key Experimental Results

### Main Results

Evaluations were conducted using Qwen2.5-Math-7B on mathematical benchmarks (MATH-500, AIME 2024/2025, AMC 2023/2024) and 5 frontier open models on Text2SQL (BIRD Mini-Dev corrected set).

**Table 1: Qwen2.5-Math-7B on Math Benchmarks Across Clean vs. Noisy Regimes (Greedy Pass@1, %)**

| Training Regime | MATH-500 | AIME (2024/2025) | AMC (2023/2024) | Average Accuracy | Relative Gap vs. Clean |
|---|---|---|---|---|---|
| Base Model | 79.8 | 16.7 | 48.8 | 48.4 | - |
| GRPO (Clean Data) | **83.6** | **23.3** | **57.5** | **54.8** | Baseline |
| GRPO (Format-only Reward) | 76.0 | 16.7 | 51.2 | 48.0 | -6.8% |
| GRPO (100% Truly Noisy) | 74.6 | 13.3 | 49.0 | 45.6 | **-9.2%** |
| GRPO (Pure Random Labels) | 52.0 | 0.0 | 42.1 | 31.4 | -23.4% |

**Table 2: Execution Accuracy on Verified BIRD Mini-Dev Under Real-World Annotation Noise (%)**

| Base Model | BIRD-Corrected-600 (Clean) | BIRD-Original-600 (Real Noise) | PGFC Noise Mitigation | Performance Loss from Real Noise |
|---|---|---|---|---|
| Qwen3-235B-A22B-Instruct | **72.1** | 62.4 | 62.0 | -9.7% |
| DeepSeek-V3.1 | **70.5** | 64.8 | 63.9 | -5.7% |
| Qwen3-32B | **66.8** | 56.7 | 56.2 | -10.1% |
| GPT-OSS-120B-A5 | **68.4** | 56.3 | 52.1 | **-12.1%** |
| Llama-3.3-70B-Instruct | **64.2** | 57.5 | 58.1 | -6.7% |

### Ablation Study

**Table 3: Algorithmic Mitigation Efficacy Under 50% Synthetic Noise on Math Benchmarks**

| Algorithmic Category | Method | MATH-500 (%) | AIME (%) | AMC (%) | Takeaway & Observation |
|---|---|---|---|---|---|
| Baseline | GRPO (100% Clean) | 83.6 | 23.3 | 57.5 | Performance upper bound |
| Baseline | GRPO (50% Noisy) | 78.4 | 16.7 | 52.5 | Noise baseline reference |
| Bias Mitigation | Dr. GRPO (Sequence Mean) | 78.8 | 16.7 | 53.0 | Difference vs. GRPO < 0.5% |
| Bias Mitigation + Dynamic Sampling | TIS (IS Cap = 2.0) | 78.2 | 16.7 | 52.0 | No statistically significant recovery |
| Theoretical Reward Correction | PGFC (Known Noise Rate $\rho$) | 79.0 | 18.3 | 53.2 | Marginal gain; trails clean by 4.3% |
| Dynamic Sampling + Asymmetric Clip | DAPO | 78.6 | 16.7 | 52.8 | Cannot prevent reasoning boundary contraction |
| Adaptive Clipping | SAPO | 78.4 | 16.7 | 52.2 | Ineffective against correlated noise |

### Key Findings
- **Destructive Shrinkage of the Solvable Boundary**: In pass@k evaluations ($k > 1$), clean training expands the pool of solvable problems beyond the base model (by 4.6–16.6%). In contrast, models trained on 100% noise only match the base model at $k=1$ and underperform it by up to 6.1% when $k > 1$, proving that noisy rewards actively degrade sampling diversity and exploration capacity.
- **Noise Induces "Thinking Length Collapse"**: As noise scales from 10% to 100%, generation length on AIME drops monotonically from 1,343 tokens (clean) to 932 tokens (100% noise), representing a >30% contraction. Erroneous reward signals effectively penalize deep, multi-step explorations.
- **Algorithms Fail When Noise is Non-i.i.d.**: Algorithmic fixes that assume independent, identically distributed noise fail in practice because real-world errors are semantically correlated with problem complexity, causing all advanced optimizers to collapse back onto vanilla GRPO curves.

## Highlights & Insights
- **Decisive Empirical Disproof**: The paper dismantles the appealing myth that RLVR is inherently immune to corrupt annotations, pinpointing exactly how unindexed equivalent solutions and brittle regex parsers corrupted prior "noise" baselines.
- **Confirmation Bias Loop Dynamics**: By demonstrating that noisy supervision yields 149% higher training rewards alongside a 9% accelerated entropy collapse, the authors show that RL without ground truth degenerates into an echo chamber for pre-existing model biases.
- **Rigorous Clean-Benchmarking**: Beyond synthetic math experiments, the authors invested in manual SQL query verification across 600 BIRD instances, providing an indisputable real-world proof that human annotation noise causes up to a 12.1% performance drop.

## Limitations & Future Work
- **Scope Limited to Outcome-Based Rewards**: The current analysis centers on discrete deterministic tasks (math solutions and executable SQL). Whether process reward models (PRMs) evaluating step-level rationales exhibit identical vulnerabilities remains an open research question.
- **RLVR vs. SFT Noise Sensitivity**: The paper primarily examines post-training reinforcement learning; comparing whether SFT displays greater or lesser noise tolerance under identical corrupted distributions would provide additional architectural clarity.
- **Future Directions**: Post-training resources should prioritize automated semantic verification infrastructure (e.g., formal interactive theorem provers like Lean 4) rather than tuning increasingly complex heuristic clipping ratios.

## Related Work & Insights
- **vs. Shao et al. (Spurious Rewards, 2025)**: Shao et al. reported that training on 100% incorrect data retained within 5% of clean accuracy; this study proves their dataset had a 16.4% clean contamination rate, and removing this contamination results in an 8–10% performance collapse.
- **vs. Lv et al. (The Climb Carves Wisdom Deeper, 2025)**: Lv et al. relied on a stochastic reward-flipping noise model; this paper demonstrates that practical RLVR suffers from deterministic, systematic verifier/annotation failures where stochastic clipping mitigations are largely ineffective.
- **vs. Cai et al. (PGFC, 2025) & Mansouri et al. (Noise-Corrected GRPO, 2025)**: These theoretical works assume global i.i.d. noise rates; in real-world settings where errors are question-dependent, their correction terms offer negligible empirical benefit over vanilla GRPO.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a rigorous re-verification pipeline that cleanly refutes an influential, counter-intuitive misconception in modern post-training literature.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Sweeps 6 base models, 5 algorithm families, synthetic math reasoning, and manually audited real-world Text2SQL benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Methodical exposition, precise definitions of failure modes, and clear decoupling of confounding factors.
- Value: ⭐⭐⭐⭐⭐ Essential course correction for the post-training community, emphasizing that data curation cannot be bypassed via algorithmic tricks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)
- [\[ICLR 2026\] Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains](../../ICLR2026/reinforcement_learning/rubrics_as_rewards_reinforcement_learning_beyond_verifiable_domains.md)
- [\[ICLR 2026\] Towards High Data Efficiency in Reinforcement Learning with Verifiable Reward](../../ICLR2026/reinforcement_learning/towards_high_data_efficiency_in_reinforcement_learning_with_verifiable_reward.md)
- [\[NeurIPS 2026\] Multi-Step Likelihood-Ratio Correction for Reinforcement Learning with Verifiable Rewards](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/multi_step_likelihood_ratio_correction_for_reinforcement_learning_with_veri/)
- [\[NeurIPS 2026\] DUET: Optimize Token-Budget Allocation for Reinforcement Learning with Verifiable Rewards](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/duet_optimize_token_budget_allocation_for_reinforcement_learning_with_verifiable/)

</div>

<!-- RELATED:END -->

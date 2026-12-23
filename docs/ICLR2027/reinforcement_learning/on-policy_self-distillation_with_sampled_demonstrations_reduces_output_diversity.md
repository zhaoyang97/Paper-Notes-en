---
title: >-
  [Paper Note] On-Policy Self-Distillation with Sampled Demonstrations Reduces Output Diversity
description: >-
  [ICLR 2027][Reinforcement Learning][On-Policy Self-Distillation] Shows theoretically and empirically that self-distillation with sampled demonstrations tilts the optimal policy by expected PCMI rather than uniform reward, sharpening dominant modes and collapsing functional and semantic diversity.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - On-Policy Self-Distillation
  - Output Diversity
  - Pointwise Conditional Mutual Information
date: 2026-12-19
content_hash: 76fe108342abe960
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity/) for clean math rendering, diagrams, and cross-venue search.

# On-Policy Self-Distillation with Sampled Demonstrations Reduces Output Diversity

**Conference**: ICLR 2027  
**arXiv**: [2606.26091](https://arxiv.org/abs/2606.26091)  
**OpenReview**: [https://openreview.net/forum?id=YrFQfNdCBC](https://openreview.net/forum?id=YrFQfNdCBC)  
**Area**: Reinforcement Learning  
**Keywords**: on-policy self-distillation, output diversity collapse, pointwise conditional mutual information, GRPO, pass@k scaling  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity/](https://en.papernotes.org/ICLR2027/reinforcement_learning/on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity/)  

## TL;DR
This paper proves theoretically and demonstrates empirically that on-policy self-distillation with sampled demonstrations (SDSD) achieves strong pass@1 accuracy at the cost of collapsing functional and semantic diversity, because its optimal policy tilts the base distribution by expected pointwise conditional mutual information (PCMI) rather than uniform task reward, flattening pass@k curves and failing on out-of-distribution tasks that require diverse strategies.

## Background & Motivation
In large language model (LLM) post-training, supervised fine-tuning (SFT) instills initial behaviors and on-policy reinforcement learning (RL) methods such as GRPO refine and explore strategies, while on-policy distillation sits in between by using a stronger teacher to provide dense token-level supervision on student rollouts. Recent on-policy self-distillation approaches—including SDPO, SDFT, OPSD, and OPCD—remove the external teacher altogether: the same model (or its exponential moving average, EMA) is conditioned on privileged information such as a sampled correct demonstration to supply dense per-token feedback, yielding strong average accuracy on scientific QA, continual learning, and agentic benchmarks.

However, strong average accuracy hides a critical failure mode. When multiple valid solution strategies exist or when test-time compute scales through additional sampling, Self-Distillation with Sampled Demonstrations (SDSD) produces flat `pass@k` curves where generating additional rollouts rarely solves new problems, whereas binary-reward GRPO exhibits steep `pass@k` gains. Prior work largely attributes diversity loss in on-policy post-training to generic mode-seeking optimization dynamics and relies on token-level entropy as a proxy, overlooking structural biases baked into the self-distillation objective itself and leaving unexamined whether token entropy actually reflects high-level strategy diversity.

This paper examines the interaction between double sampling (student rollouts and teacher demonstrations) and shared teacher-student inductive biases. **Core idea: prove that the optimal SDSD policy tilts the base distribution by expected pointwise conditional mutual information (PCMI) between student rollouts and sampled demonstrations rather than uniform task reward—thereby amplifying probability gaps even among equally correct solutions—and diagnose the resulting collapse in functional and semantic diversity across controlled concept-graph and scientific QA benchmarks.**

## Method

### Overall Architecture
The study follows a four-stage diagnostic pipeline comparing SDSD against standard on-policy RL (GRPO): mechanism analysis, closed-form optimal-policy theory, controlled and real-world empirical testing, and diversity-metric evaluation. On the theoretical side, the authors dissect how double sampling interacts with a context-conditioned teacher and derive the closed-form optimal policy of KL-regularized SDSD relative to KL-regularized RL. On the empirical side, they evaluate both paradigms across a minimal bimodal action environment, a controlled Concept-Graph path-finding benchmark (including diverse external demonstrations), and SciKnowEval scientific QA (including multi-teacher ensembles), replacing misleading token-level entropy with functional and semantic diversity metrics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt & Base Policy"] --> B["Double-Sampling Alignment Bias<br/>Student Rollouts + Sampled-Demo Teacher"]
    B --> C["Expected-PCMI Optimal Policy Sharpening<br/>Sequence & Token-Level Ratio Amplification"]
    C -->|Contrast with Uniform-Reward RL| D["Controlled Concept-Graph & Diagnostic Benchmarks<br/>Bimodal Toy / Concept-Graph / Science QA / External Demos"]
    D --> E["Functional & Semantic Diversity Metrics<br/>pass@k Slope & Unique Concept Coverage"]
    E --> F["Finding: Higher pass@1<br/>with Collapsed Diversity & OOD Failure"]
```

### Key Designs

**1. Double-Sampling Alignment Bias: exposing the self-reinforcing loop toward common solutions**

While all on-policy methods exhibit mode-seeking behavior during optimization, SDSD introduces two compounding sampling biases. For each prompt, the student first samples a group of rollouts, and a correct demonstration is then sampled uniformly from the verified subset (or an external demonstration pool) to condition the teacher. When an input admits both a common correct solution and a novel valid alternative, the common solution is both more likely to be sampled as a demonstration and more likely to share stylistic and structural patterns with other rollouts.

Because the teacher is initialized from the same model family and shares the student's inductive biases, a teacher conditioned on a canonical demonstration assigns higher likelihood—and therefore stronger reinforcement—to student rollouts that closely resemble that demonstration, while providing weaker or even suppressive learning signals to valid but atypical strategies. Across training updates, this creates a rich-get-richer ("likely-get-likelier") feedback loop stronger than standard RL.

**2. Expected-PCMI Optimal Policy Sharpening: separating self-distillation from RL at the optimum**

To show that diversity collapse is inherent to the objective rather than purely an optimization artifact, the authors derive the closed-form optimal policy under base-policy KL regularization. Standard KL-regularized RL yields $\pi^{*}_{\mathrm{RL}}(y \mid x) \propto \pi_0(y \mid x)\exp\!\left(\frac{1}{\beta_{\mathrm{RL}}} R(y \mid x)\right)$, which preserves the exact base-policy probability ratio between any two equally rewarded correct rollouts. In contrast, minimizing the expected reverse KL against a demonstration-conditioned base teacher $p_{\mathrm{corr}}(\cdot \mid x)$ plus a base KL penalty gives the SDSD-KL optimum:

$$\pi^{*}_{\mathrm{SD\text{-}KL}}(y \mid x) \propto \pi_0(y \mid x)\exp\!\left(\frac{1}{1+\beta}\,\mathbb{E}_{y^{\mathrm{corr}} \sim p_{\mathrm{corr}}(\cdot \mid x)}\big[i(y; y^{\mathrm{corr}} \mid x)\big]\right)$$

where the pointwise conditional mutual information (PCMI) is defined as $i(y; y^{\mathrm{corr}} \mid x) := \log \frac{\pi_0(y \mid x, y^{\mathrm{corr}})}{\pi_0(y \mid x)}$, measuring how much conditioning on a demonstration increases the teacher's preference for rollout $y$. Consequently, for two equally correct sequences with base ratio $\pi_0(y_1 \mid x) = k\,\pi_0(y_2 \mid x)$ ($k \ge 1$), their ratio under the optimal SDSD-KL policy becomes:

$$\frac{\pi^{*}_{\mathrm{SD\text{-}KL}}(y_1 \mid x)}{\pi^{*}_{\mathrm{SD\text{-}KL}}(y_2 \mid x)} = k\,\exp\!\left(\frac{1}{1+\beta}\,\mathbb{E}_{y^{\mathrm{corr}} \sim p_{\mathrm{corr}}(\cdot \mid x)}\big[i(y_1; y^{\mathrm{corr}} \mid x) - i(y_2; y^{\mathrm{corr}} \mid x)\big]\right)$$

Whenever sampled demonstrations support the already-more-probable sequence $y_1$ more strongly on average than $y_2$, the exponential factor exceeds 1 and sharpens the distribution at the optimum itself. Appendix B.3 extends the same derivation to the token-level objective: each next-token distribution is tilted by token-level expected PCMI, and because the teacher is myopic to future tokens in the student rollout, sequence-level equivalences are harder to recognize at intermediate positions, causing sharpening to compound autoregressively.

**3. Controlled Concept-Graph & Diagnostic Benchmarks: linking strategy diversity directly to OOD generalization**

Because high-level strategy diversity is difficult to measure cleanly in open-ended QA, the authors design two controlled testbeds alongside SciKnowEval. First, a minimal discrete action environment ($D=100$ actions split into four quarters, with the first and third quarters equally rewarded) defines a Gaussian-kernel teacher $\pi_{\bar{\theta}}(y \mid y^{\mathrm{corr}}) \propto \pi_\theta(y)\cdot K(y, y^{\mathrm{corr}})$ and verifies that SDSD collapses to a single mode for every KL coefficient $\beta$, whereas GRPO covers both rewarded modes for any $\beta > 0$.

Second, the **Concept-Graph path-finding task** prompts an LLM with a star-shaped graph whose central `start` node branches into multiple concept chains (each consisting of instances from one semantic category, such as birds `pigeon -> parrot -> sparrow` or fruits `plum -> mango`) terminating at four shape nodes (two identically named valid targets and two distractors). Training graphs embed a shortcut bias: some valid paths are short (11 nodes, easier) while others are long (15 nodes, harder). Models are evaluated in-distribution and on two out-of-distribution (OOD) splits: **Larger Graphs** (all paths fixed at length 20) and **Harder Graphs** (length 11, but one edge is removed from chains leading to one target node, requiring diverse learned routes). To test whether demonstration sourcing or ensembling fixes collapse, the authors also train SDSD with external demonstrations drawn from `GRPO+diversity` checkpoints of varying diversity, and evaluate a $K=3$ multi-teacher ensemble on Science QA.

**4. Functional & Semantic Diversity Metrics: replacing insufficient token-level entropy**

To diagnose diversity beyond surface-level token randomness, the paper tracks two concrete measures. **Functional diversity** is the rate at which additional sampled rollouts solve new problems, captured by the slope of the `pass@k` curve. **Semantic diversity** captures whether rollouts employ distinct high-level strategies, measured precisely in Concept-Graph as the average number of unique concept categories covered across 64 sampled rollouts per query. Alongside a `GRPO+diversity` baseline (whose diversity reward equals the fraction of the other $N-1$ rollouts in the group using a disjoint set of concepts), these metrics expose cases where token-level entropy fails to distinguish semantically diverse policies or even anti-correlates with `pass@16`.

### Loss & Training
Practical training follows SDPO-style token-level reverse KL self-distillation. Given a prompt $x$, the student samples $N$ rollouts $\mathcal{Y}(x)=\{y_1,\dots,y_N\}$ with verified correct subset $\mathrm{C}(x) \subseteq \mathcal{Y}(x)$, and an EMA teacher with stop-gradient parameters $\bar{\theta}$ provides token-level targets:

$$\mathcal{L}_{\mathrm{SD}}(\theta; x) = \frac{1}{N}\sum_{y \in \mathcal{Y}(x)}\mathbb{E}_{y^{\mathrm{corr}} \sim \mathrm{C}(x)}\left[\sum_{t=1}^{|y|}\mathrm{KL}\!\left(\pi_{\theta}(\cdot \mid x, y_{<t}) \,\middle\|\, \mathrm{sg}\!\left[\pi_{\bar{\theta}}(\cdot \mid x, y^{\mathrm{corr}}, y_{<t})\right]\right)\right]$$

- **Concept-Graph setup**: Qwen3-1.7B trained on 16k graphs and tested on 128 graphs for 1,000 steps (mini-batch 16 queries, $N=4$ rollouts/query, max generation length 8,192 tokens, KL regularization to the reference model), run on a single GPU using `nano-aha-moment` across 3 seeds.
- **Science QA (SciKnowEval) setup**: Qwen3-8B and Olmo-3-7B-Instruct trained with AdamW across Biology, Chemistry, Material, and Physics for up to 30 epochs within a 5-hour budget on 4 Nvidia H200 GPUs (32 queries/step, mini-batch 8 for GRPO, $N=8$ rollouts/query at temperature 1.0, evaluated with $N=16$ rollouts/query across 3 seeds). SDSD ($K=3$) averages distillation losses over up to three distinct correct demonstrations per rollout, adding only 5.8% wall-clock time per step because rollout generation dominates runtime.

## Key Experimental Results

### Main Results
The table below summarizes `Pass@1` and `Pass@16` at the best checkpoint (selected by average accuracy) on the four SciKnowEval tasks (mean $\pm$ std across 3 seeds; bold indicates best per model and column):

| Model / Method | Biology (P@1 / P@16) | Chemistry (P@1 / P@16) | Material (P@1 / P@16) | Physics (P@1 / P@16) | Average (P@1 / P@16) |
|---|---|---|---|---|---|
| **Qwen3-8B** — GRPO | $57.2_{\pm 3.9}$ / **$\mathbf{69.3_{\pm 2.9}}$** | $76.6_{\pm 3.6}$ / **$\mathbf{87.3_{\pm 1.7}}$** | **$\mathbf{79.3_{\pm 0.4}}$** / **$\mathbf{82.3_{\pm 0.7}}$** | $74.4_{\pm 2.9}$ / **$\mathbf{95.6_{\pm 0.5}}$** | $71.9_{\pm 2.0}$ / **$\mathbf{83.6_{\pm 1.1}}$** |
| **Qwen3-8B** — SDSD ($K=1$) | $57.5_{\pm 1.2}$ / $60.3_{\pm 3.2}$ | **$\mathbf{78.8_{\pm 0.9}}$** / $86.5_{\pm 0.1}$ | $78.1_{\pm 2.3}$ / $80.1_{\pm 2.6}$ | **$\mathbf{76.6_{\pm 2.6}}$** / $88.1_{\pm 2.7}$ | $72.7_{\pm 1.1}$ / $78.7_{\pm 1.2}$ |
| **Qwen3-8B** — SDSD ($K=3$) | **$\mathbf{61.8_{\pm 1.5}}$** / $64.8_{\pm 1.0}$ | $78.5_{\pm 0.4}$ / $83.9_{\pm 1.1}$ | $77.7_{\pm 1.0}$ / $80.1_{\pm 0.6}$ | $75.8_{\pm 2.8}$ / $85.4_{\pm 3.3}$ | **$\mathbf{73.4_{\pm 0.8}}$** / $78.5_{\pm 0.6}$ |
| **Olmo-3-7B-Instruct** — GRPO | $50.2_{\pm 3.2}$ / **$\mathbf{80.9_{\pm 5.8}}$** | $59.8_{\pm 5.7}$ / **$\mathbf{85.2_{\pm 2.6}}$** | $74.9_{\pm 0.6}$ / $79.6_{\pm 1.0}$ | $63.1_{\pm 1.3}$ / **$\mathbf{90.5_{\pm 1.4}}$** | $62.0_{\pm 2.4}$ / **$\mathbf{84.0_{\pm 1.4}}$** |
| **Olmo-3-7B-Instruct** — SDSD ($K=1$) | **$\mathbf{53.4_{\pm 1.4}}$** / $56.4_{\pm 2.4}$ | $79.5_{\pm 0.5}$ / $83.2_{\pm 0.8}$ | $76.6_{\pm 1.3}$ / $84.1_{\pm 1.4}$ | $67.1_{\pm 2.7}$ / $78.3_{\pm 1.5}$ | **$\mathbf{69.1_{\pm 0.9}}$** / $75.5_{\pm 0.9}$ |
| **Olmo-3-7B-Instruct** — SDSD ($K=3$) | $53.2_{\pm 3.3}$ / $56.4_{\pm 3.3}$ | **$\mathbf{80.8_{\pm 1.1}}$** / $84.3_{\pm 0.3}$ | **$\mathbf{78.6_{\pm 1.2}}$** / **$\mathbf{85.1_{\pm 1.7}}$** | **$\mathbf{67.4_{\pm 1.8}}$** / $79.5_{\pm 2.7}$ | $68.7_{\pm 2.7}$ / $75.3_{\pm 2.6}$ |

### Ablation Study
The table below consolidates the key diagnostic studies across KL regularization, demonstration diversity, teacher ensembling, and diversity metrics:

| Config / Variable | Metric | Note |
|---|---|---|
| Bimodal toy environment (varying KL $\beta$) | Mode coverage | GRPO recovers both rewarded modes for all $\beta > 0$; SDSD collapses to the slightly favored base mode at every $\beta$ |
| Concept-Graph (ID / Larger / Harder) | `pass@k` slope & unique concepts | SDSD matches or leads `pass@1` on ID and Larger Graphs, but has flat `pass@k`, lowest semantic diversity, and fails completely on Harder Graphs |
| Concept-Graph: GRPO vs GRPO+diversity | Semantic diversity & Harder Graphs | GRPO+diversity markedly boosts concept diversity and Harder Graph accuracy, yet token-level entropy fails to separate the two |
| Concept-Graph: SDSD w/ diverse external demos | ID `pass@8`, Harder `pass@8`, semantic diversity | Across external demo pools of increasing diversity from GRPO+diversity checkpoints, SDSD retains high ID accuracy but still collapses in semantic diversity and Harder Graph performance |
| Science QA: multi-teacher SDSD ($K=3$ vs $K=1$) | Avg `Pass@1` / `Pass@16` & overhead | Only +5.8% step time; improves Qwen3-8B P@1 to 73.4 (+0.7) but leaves P@16 at 78.5 (-5.1 vs GRPO) and Olmo P@16 at 75.3 (-8.7 vs GRPO) |
| Token entropy audit (Concept-Graph vs Science QA) | Entropy vs functional/semantic diversity | On Science QA, SDSD exhibits higher token-level entropy than GRPO despite much lower `Pass@16` and functional diversity, proving token entropy is an unreliable proxy |

### Key Findings
- **Consistent `pass@1` vs. `pass@16` inversion**: Across both Qwen3-8B and Olmo-3-7B-Instruct, SDSD beats GRPO on average `Pass@1` (+0.8 to +1.5 points on Qwen3-8B; +6.7 to +7.1 points on Olmo-3-7B-Instruct) while trailing sharply on average `Pass@16` (-4.9 to -5.1 points on Qwen3-8B; -8.5 to -8.7 points on Olmo-3-7B-Instruct), a gap that persists throughout the 5-hour training horizon.
- **Neither diverse external demonstrations nor teacher ensembling cures collapse**: Replacing self-generated demonstrations with highly diverse external solutions or averaging $K=3$ teachers fails to restore semantic diversity or steepen `pass@k` curves, confirming that the issue stems from the expected-PCMI tilt itself rather than single-sample variance.
- **Semantic diversity governs OOD robustness**: In Concept-Graph, SDSD latches onto shorter shortcut routes during training, resulting in the lowest concept coverage and near-total failure on Harder Graphs where alternative routes are required; explicitly rewarding disjoint concepts (`GRPO+diversity`) preserves coverage.
- **Token-level entropy is a flawed diagnostic**: Token entropy cannot distinguish `GRPO+diversity` from vanilla GRPO on Concept-Graph and inversely ranks SDSD above GRPO on Science QA despite SDSD's lower `pass@16`, underscoring the need for functional and semantic diversity evaluations.

## Highlights & Insights
- **Expected-PCMI framing of self-distillation**: Casting SDSD-KL alongside KL-regularized RL in the same variational optimum reveals immediately that RL's effective reward is task reward $R(y \mid x)$ while SDSD's effective reward is expected PCMI. This cleanly explains why sharpening persists at the theoretical optimum and resists arbitrary KL regularization.
- **Principled Concept-Graph testbed for semantic diversity**: Combining star-shaped concept chains, shortcut length bias, and edge-removal OOD splits turns "strategy diversity" from an intuition into an exact count of explored concept categories directly predictive of OOD generalization.
- **Counterintuitive falsification of obvious fixes**: Both using highly diverse external demonstrations and ensembling multiple teachers ($K=3$) fail to prevent collapse, demonstrating that conditioning a shared-bias teacher on sampled trajectories is structurally prone to mode sharpening.
- **Reusable evaluation discipline**: Any post-training method intended for test-time scaling, best-of-N selection, or multi-path exploration should report `pass@k` slopes and task-grounded semantic diversity rather than relying on `pass@1` and token entropy alone.

## Limitations & Future Work
- **Restricted to sampled-demonstration conditioning**: As the authors note, the analysis covers SDSD with sampled correct rollouts as context and does not cover richer privileged signals such as coding runtime errors, environmental feedback, or external verifiers, where feedback is directly tailored to the student rollout.
- **Simplified theoretical assumptions**: The closed-form derivation assumes a teacher frozen at the base policy $\pi_0$ and demonstrations drawn from a fixed distribution $p_{\mathrm{corr}}$, whereas practical implementations use an EMA teacher and evolving self-generated demonstrations that add further self-selection bias.
- **Diagnostic rather than algorithmic fix**: The paper rigorously diagnoses PCMI sharpening and rules out simple external-demo or ensembling mitigations, but leaves open how to retain dense token-level self-distillation efficiency without sacrificing diversity.
- **Future directions**: Promising remedies include debiasing or clipping the PCMI tilt (e.g., inverse-propensity reweighting of common demonstrations), decoupling teacher and student inductive biases via heterogeneous teachers, or combining self-distillation with `pass@k`-aware objectives and semantic diversity regularizers.

## Related Work & Insights
- **vs SDPO (Hübotter et al., 2026) & OPSD (Zhao et al., 2026)**: Those works established on-policy self-distillation from self-generated or external demonstrations as a fast way to boost `pass@1`; this paper uncovers its hidden cost in `pass@k` scaling and OOD robustness, showing that even external OPSD-style demonstrations still induce collapse.
- **vs RLSD (Yang et al., 2026)**: RLSD identifies privileged-information leakage under mini-batch self-distillation and restricts teacher guidance to modulating RL gradient magnitudes while preserving verifier-reward direction; this paper provides a complementary optimal-policy explanation via expected-PCMI sharpening.
- **vs Pass@k-aware RL & diversity rewards (Chen et al., 2025b; Li et al., 2025)**: Prior work combats RLHF/RLVR entropy collapse via `pass@k` objectives or embedding-clustered diversity rewards; this study demonstrates why token entropy is insufficient and provides a controlled benchmark for evaluating semantic diversity preservation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Framing self-distillation collapse through expected-PCMI tilting at the optimal policy is crisp, illuminating, and theoretically grounded.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers a bimodal toy setup, controlled Concept-Graph with external demos, $K=3$ teacher ensembles, and two model families on SciKnowEval; adding long-CoT math/code tasks or a concrete mitigation would make it even stronger.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, tight alignment between theory and experiments, and informative figures.
- Value: ⭐⭐⭐⭐☆ Timely warning for the rapidly growing on-policy self-distillation literature that `pass@1` gains can mask severe `pass@k` and OOD degradation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation](privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i.md)
- [\[ICML 2026\] Making Expert Reasoning Learnable with Self-Distillation](../../ICML2026/reinforcement_learning/making_expert_reasoning_learnable_with_self-distillation.md)
- [\[ICLR 2027\] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness](fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg.md)
- [\[ICLR 2027\] Prior-Data Fitted Networks for In-Context Off-Policy Evaluation](prior-data_fitted_networks_for_in-context_off-policy_evaluation.md)
- [\[ICLR 2027\] Spatial But Not Temporal Reward Sparsity Drives Slow Policy Learning](spatial_but_not_temporal_reward_sparsity_drives_slow_policy_learning.md)

</div>

<!-- RELATED:END -->

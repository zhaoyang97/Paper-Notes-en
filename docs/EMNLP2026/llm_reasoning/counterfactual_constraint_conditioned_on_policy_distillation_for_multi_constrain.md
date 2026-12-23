---
title: >-
  [Paper Note] Counterfactual Constraint-Conditioned On-Policy Distillation for Multi-Constraint Instruction Following
distinctions: [Outstanding Paper, Oral]
description: >-
  [Reasoning][on-policy distillation] CC-OPD introduces a leave-one-out counterfactual teacher-scoring framework that extracts dense, per-token, per-constraint log-likelihood shifts from a frozen teacher on student rollouts, enabling a 1.5B student model to surpass its own 7B RL-trained teacher on the multi-dimensional constraint benchmark MulDimIF.
tags:
  - "Reasoning"
  - "on-policy distillation"
  - "multi-constraint instruction following"
  - "counterfactual conditioning"
  - "reward shaping"
  - "constraint dilution"
content_hash: 8f330182de78524f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/counterfactual_constraint_conditioned_on_policy_distillation_for_multi_constrain/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/counterfactual_constraint_conditioned_on_policy_distillation_for_multi_constrain/) for clean math rendering, diagrams, and cross-venue search.

# Counterfactual Constraint-Conditioned On-Policy Distillation for Multi-Constraint Instruction Following

**Title**: Counterfactual Constraint-Conditioned On-Policy Distillation for Multi-Constraint Instruction Following  
**Authors**: Yanzhao Zheng, Yuanqiang Yu, Tianze Xu, Chao Ma, Zhentao Zhang, Jihuai Zhu, Baohua Dong, Hangcheng Zhu, Ruohui Huang  
**Affiliation**: Alibaba Group  
**Paper**: https://aclanthology.org/2026.emnlp-main.1037/  
**Code**: [https://aclanthology.org/2026.emnlp-main.1037/](https://aclanthology.org/2026.emnlp-main.1037/)  
**Area**: Reasoning  
**Keywords**: on-policy distillation, multi-constraint instruction following, counterfactual conditioning, reward shaping, constraint dilution  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/counterfactual_constraint_conditioned_on_policy_distillation_for_multi_constrain/](https://en.papernotes.org/EMNLP2026/llm_reasoning/counterfactual_constraint_conditioned_on_policy_distillation_for_multi_constrain/)  

## TL;DR
CC-OPD introduces a leave-one-out counterfactual teacher-scoring framework that extracts dense, per-token, per-constraint log-likelihood shifts from a frozen teacher on student rollouts, enabling a 1.5B student model to surpass its own 7B RL-trained teacher on the multi-dimensional constraint benchmark MulDimIF.

## Background & Motivation
Modern instruction-following assistants routinely face user requests that simultaneously bundle multiple complex constraints, including output formatting, length boundaries, stylistic tone, required or forbidden keywords, and safety policies. In this multi-constraint regime, even top-tier instruction-tuned language models routinely fail when many constraints are concurrently active. As constraints become harder and more numerous, compliance plummets sharply, turning multi-constraint execution into a key bottleneck in post-training alignment.

Prior work tackles this challenge via two primary directions, yet both leave a structural piece of the constraint supervision signal underutilized. Rubric-based reinforcement learning relies on external verifiers, programmatic checkers, or expensive LLM judges to score individual criteria and aggregate them into scalar or token-level rewards. However, external judges cannot supply smooth, token-level likelihood preferences grounded directly in the generative model's internal probability landscape. Conversely, on-policy distillation (OPD) minimizes token-level KL divergence against a frozen teacher on student-generated rollouts. When applied to multi-constraint instructions, canonical OPD conditions the teacher on the full joint prompt. This triggers severe "constraint dilution": as more constraints become active, the teacher spreads its probability mass across all requirements, making it impossible to isolate the marginal credit or penalty attributable to any single constraint.

Rather than pursuing an additive paradigm that augments the supervision channel with increasingly cumbersome external rubrics, this paper inverts the design by introducing an ablative mechanism on the teacher side. The student continues to receive the full joint instruction at both training and inference time. Concurrently, the frozen teacher evaluates the exact same student rollout under $|C|+1$ prompt contexts: the full instruction context and $|C|$ counterfactual contexts, each with exactly one constraint removed. **Core idea: extract per-constraint, per-token marginal log-likelihood shifts through leave-one-out teacher forced scoring, and compose their clipped summation with vanilla on-policy distillation rewards to directly provide fine-grained, verifier-free credit assignment.**

## Method

### Overall Architecture
The CC-OPD pipeline operates via four synchronized phases: full-context student rollout generation, multi-branch counterfactual teacher forced scoring, per-constraint likelihood differential extraction with clipping, and standard PPO-based student policy optimization. At each step, an input query $q$ and its constraint set $C = \{c_1, \dots, c_N\}$ are combined into natural-language instruction $\text{inst}(q, C)$. The student policy $\pi_\theta$ generates a single response trajectory $y = (y_1, \dots, y_L)$ conditioned on the full instruction. Next, the frozen teacher model $P_T$ forced-scores the identical output $y$ across $|C|+1$ prompts: the full set $C$ and each leave-one-out context $C \setminus \{c_i\}$. The resulting per-token log-likelihood differentials isolate each constraint's marginal contribution, which are summed across constraints, symmetrically clipped to bound gradient variance, and additively merged into the vanilla sampled-token OPD reward.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query & Constraint Set<br/>inst(q, C) with full constraints"] --> B["Student Rollout Generation<br/>Sample single response y ~ π_θ(·|q, C)"]
    B --> C["Teacher Multi-Branch Forced Scoring<br/>Score y under full C and |C| LOO contexts C \ {c_i}"]
    C --> D["Per-Constraint Attribution<br/>Compute log-likelihood shifts δ_i(t)"]
    D --> E["Constraint Aggregation & Clipping<br/>Sum over constraints and clip to [-c, +c]"]
    E --> F["Additive Reward Shaping<br/>Compose r_t = -c_KL(t) + λ δ̂(t)"]
    F --> G["Student PPO Policy Update<br/>Ratio-clipped update on student only"]
```

### Key Designs

**1. Leave-One-Out Counterfactual Teacher Scoring: Disentangling Marginal Constraint Credit**

In canonical sampled-token OPD, the token-level reverse-KL reward estimate is $\hat{\text{KL}}(t) = \log \pi_\theta(y_t \mid h_t) - \log P_T(y_t \mid h_t)$, where $h_t = (q, C, y_{<t})$ conditions on the entire prompt joint context. To restore per-constraint resolution without altering the student's deployment-time inputs, the frozen teacher forced-scores the identical student sequence $y$ under ablated prompt contexts:
$$\ell(A; t) = \log P_T(y_t \mid q, A, y_{<t}), \quad A \subseteq C$$
For each individual constraint $c_i$, its leave-one-out (LOO) differential at step $t$ measures the likelihood gain induced by its presence:
$$\delta_i(t) = \ell(C; t) - \ell(C \setminus \{c_i\}; t)$$
A positive shift $\delta_i(t) > 0$ flags a constraint-supporting token where the teacher explicitly favors $y_t$ because $c_i$ is active. A near-zero value indicates irrelevance, while $\delta_i(t) < 0$ marks constraint violations or interference. Crucially, LOO preserves multi-constraint context interactions, which naive single-constraint isolation ($\ell(\{c_i\}) - \ell(\emptyset)$) completely destroys.

**2. Symmetric Hard Clipping & Additive Reward Shaping: Outlier-Resistant Policy Gradients**

While $\delta_i(t)$ supplies a $K \times T$ attribution matrix across constraints and token positions, policy optimization requires a single scalar advantage per token. CC-OPD sums the marginal shifts across all active constraints:
$$\delta(t) = \sum_{i=1}^{|C|} \delta_i(t)$$
To prevent single outlier tokens—such as sentence terminators `<|im_end|>`, rare vocabulary items, or numerical artifacts—from dominating the policy gradient, a symmetric hard clipping function with threshold $c$ is applied:
$$\hat{\delta}(t) = \text{clip}(\delta(t), -c, +c)$$
The final token reward combines the base OPD reward with this shaped attribution term via scaling factor $\lambda$:
$$r_t = -c_{\text{KL}}(t) + \lambda \hat{\delta}(t)$$
Using default values $\lambda = 2.0$ and $c = 5.0$, CC-OPD provides an exact reduction: when the aggregate shift $\delta(t) = 0$, the shaped term vanishes and the objective strictly reduces to vanilla sampled-token OPD. Furthermore, the shaping term is constructed solely from teacher forced-scoring log-likelihoods, making it backbone-agnostic across varied token-level OPD formulations.

**3. Möbius Interaction Analysis: Theoretical Justification of LOO over Leave-All**

To understand why excising constraints one-by-one outperforms a single prompt-versus-no-prompt baseline (Leave-All, LA: $\delta_{\text{LA}} = \ell(C) - \ell(\emptyset)$), the paper analyzes the teacher's set function via Möbius inversion on the Boolean lattice $2^C$. Decomposing the log-probability into irreducible interaction coefficients $f_t(S) = \sum_{T \subseteq S} m_t(T)$ reveals a clean structural dichotomy:
$$\delta_{\text{LA}}(t) = \sum_{\emptyset \neq T \subseteq C} m_t(T), \quad \delta_{\text{LOO}}(t) = \sum_{\emptyset \neq T \subseteq C} |T| \cdot m_t(T)$$
Their algebraic residual highlights the differential treatment of higher-order interactions:
$$\delta_{\text{LA}}(t) - \delta_{\text{LOO}}(t) = - \sum_{|T| \ge 2} (|T| - 1) m_t(T)$$
While LA weights every non-empty interaction uniformly with coefficient 1, LOO scales an order-$k$ multi-constraint interaction by its cardinality $k$. In realistic multi-constraint prompts, constraints interact nonlinearly. On 15,450 HIR-16K training instances, empirical measurements demonstrate a substantial 31.9% sign disagreement rate and a relative $L_1$ residual of 0.918 between LA and LOO, formally rejecting the naive additivity assumption and proving that LOO appropriately amplifies high-order constraint synergy.

### Loss & Training
The student model parameters $\theta$ are optimized with ratio-clipped PPO using token rewards $r_t$:
$$\mathcal{L}_{\text{PPO}}(\theta) = -\hat{\mathbb{E}}_t \left[ \min\left( \frac{\pi_\theta(y_t \mid h_t)}{\pi_{\theta_{\text{old}}}(y_t \mid h_t)} \hat{A}_t, \, \text{clip}\left(\frac{\pi_\theta(y_t \mid h_t)}{\pi_{\theta_{\text{old}}}(y_t \mid h_t)}, 1-\epsilon, 1+\epsilon\right) \hat{A}_t \right) \right]$$
with clipping ratio $\epsilon = 0.2$. In the OPD regime, no critic network or GAE estimation is required; $r_t$ directly forms the advantage signal. Training is executed on the open-source verl framework across 32 GPUs. Prompts are batched at 128 per step with 8 rollouts each (1,024 trajectories per verl-step, mapped to 8 gradient update mini-batches). The actor uses AdamW with a constant learning rate of $2 \times 10^{-6}$ and weight decay 0.01. CC-OPD reaches validation performance saturation by 1,500 verl-steps.

## Key Experimental Results

### Main Results
Evaluations span two model architectures (Qwen2.5-1.5B student paired with a 7B GRPO teacher; Qwen3-4B student paired with an identical-sized 4B GRPO teacher) across seven representative benchmarks. Results report instruction-level strict accuracy (%):

| Model Setting / Method | IFEval | IFBench | MulDimIF | ComplexB | InfoB | FollowB | CFB | Avg. |
|---|---|---|---|---|---|---|---|---|
| **Qwen2.5 Family (1.5B Student / 7B Teacher)** | | | | | | | | |
| Qwen2.5-1.5B-Instruct (Untrained base) | 43.6 | 15.3 | 23.6 | 48.2 | 37.0 | 34.2 | 24.1 | 32.3 |
| Teacher (Qwen2.5-7B + GRPO-IR) | 80.5 | 32.1 | 70.1 | 66.7 | 52.1 | 51.9 | 51.2 | 57.8 |
| SFT (Distilled on teacher rollouts) | 66.7 | 21.6 | 65.4 | 50.8 | 41.9 | 38.2 | 29.6 | 44.9 |
| GRPO-IR (Instruction reward RL) | 54.3 | 18.6 | 36.0 | 51.1 | 39.9 | 35.0 | 27.8 | 37.5 |
| GRPO-CR (Criterion reward RL) | 56.6 | 19.2 | 49.0 | 52.3 | 44.1 | 39.6 | 31.4 | 41.7 |
| RTT-GRPO (Token-level RL) | 52.3 | 18.0 | 38.8 | 50.9 | 39.9 | 37.3 | 26.8 | 37.7 |
| Vanilla Sampled OPD | 70.7 | 22.8 | 69.5 | 54.4 | 43.0 | 38.7 | 34.4 | 47.6 |
| Teacher-TopK RKL ($k=32$) | 68.0 | 24.2 | 67.5 | 53.5 | 42.9 | 35.7 | 33.8 | 46.5 |
| EOPD ($k=16, \tau=0.8$) | 69.7 | 24.2 | 70.1 | 54.5 | 43.3 | 37.7 | 33.6 | 47.6 |
| ExOPD ($\lambda=1.25$) | 73.9 | 24.8 | 70.3 | 55.2 | 43.0 | 39.4 | 35.2 | 48.8 |
| ExOPD ($\lambda=2.0$) | 75.0 | 22.4 | 71.3 | 53.8 | 43.7 | 39.1 | 36.5 | 48.9 |
| OPD-aug-LOO (Augmented context OPD) | 72.1 | 23.7 | 69.1 | 54.3 | 42.5 | 39.0 | 33.8 | 47.8 |
| **CC-OPD (Ours)** | **76.0** | **28.2** | **72.9** | **54.8** | **46.4** | **43.8** | **37.8** | **51.4** |
| **Qwen3 Family (4B Student / 4B Teacher)** | | | | | | | | |
| Qwen3-4B-Instruct (Untrained base) | 83.8 | 29.9 | 56.9 | 70.6 | 55.3 | 57.8 | 61.2 | 59.4 |
| Teacher (Qwen3-4B + GRPO-IR) | 83.4 | 32.5 | 74.3 | 71.2 | 57.7 | 58.1 | 62.7 | 62.8 |
| SFT | 82.1 | 29.7 | 71.7 | 69.7 | 56.3 | 57.5 | 61.9 | 61.3 |
| Vanilla Sampled OPD | 84.8 | 29.8 | 74.0 | 69.3 | 55.8 | 57.4 | 62.0 | 61.9 |
| Teacher-TopK RKL ($k=32$) | 84.7 | 29.9 | 75.2 | 70.9 | 58.4 | 57.8 | 62.7 | 62.8 |
| ExOPD ($\lambda=1.25$) | 85.8 | 31.6 | 74.5 | 70.0 | 57.7 | 55.7 | 63.4 | 62.7 |
| **CC-OPD (Ours)** | **86.1** | **37.6** | **76.2** | **71.0** | **57.4** | **58.4** | **63.4** | **64.3** |

### Ablation Study

#### 1. Counterfactual Prompt Construction Variants (Qwen2.5-1.5B)
Ablating the counterfactual contrast structure across LOO (leave-one-out), LA (leave-all), RSS (random subset ablation), and NAO (no-context anchor only):

| Variant | IFEval | IFBench | MulDimIF (All) | MulDimIF (L4) | ComplexB | InfoB | FollowB | CFB | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| **LOO (CC-OPD)** | **76.0** | 28.2 | **72.9** | **59.4** | **54.8** | **46.4** | **43.8** | 37.8 | **51.4** |
| LA (Full vs. Empty) | 75.0 | 27.1 | 71.0 | 57.1 | 53.5 | 45.3 | 43.5 | **38.0** | 50.5 |
| RSS (Random Subset) | 75.5 | **28.8** | 72.1 | 57.7 | 52.9 | 44.5 | 42.6 | 37.3 | 50.5 |
| NAO (Isolated Single) | 71.2 | 26.5 | 66.4 | 45.3 | 54.6 | 45.0 | 41.7 | 35.7 | 48.7 |

Across MulDimIF's four difficulty tiers, LOO consistently outperforms LA: Level-1 (+2.3 pp), Level-2 (+0.6 pp), Level-3 (+2.2 pp), and Level-4 (+2.3 pp, 59.4% vs. 57.1%).

#### 2. Signal Aggregation Rule & Subsampling Ratio Sweep
Comparing summation against top-$k$ sparsification, and assessing compute amortization via subsampling ratio $\rho$:

| Dimension | Configuration | MulDimIF Overall | MulDimIF L4 | IFEval | IFBench |
|---|---|---|---|---|---|
| **Aggregation Rule** | Sum (Default) | **72.9** | 59.4 | 76.0 | 28.2 |
| | Top-$k=2$ | 71.7 | **59.7** | - | - |
| | Top-$k=1$ (Max) | 71.0 | 57.9 | - | - |
| **Subsampling Ratio $\rho$** | $\rho = 0.10$ | 71.3 (+1.8) | 57.3 (+2.4) | 75.1 (+4.4) | 25.6 (+2.8) |
| | $\rho = 0.25$ | 72.5 (+3.0) | 58.4 (+3.5) | 74.5 (+3.8) | 26.1 (+3.3) |
| | $\rho = 0.50$ | 71.6 (+2.1) | 58.2 (+3.3) | **76.0** (+5.3) | 26.9 (+4.1) |
| | $\rho = 1.00$ (Default) | **72.9** (+3.4) | **59.4** (+4.5) | **76.0** (+5.3) | **28.2** (+5.4) |
| Reference | OPD Baseline | 69.5 | 54.9 | 70.7 | 22.8 |

### Key Findings
- **Student Crosses Teacher Performance Ceiling**: In the Qwen2.5 setting, the 1.5B student model reaches 72.9% on MulDimIF overall, outperforming its own 7B RL-trained teacher by +2.8 pp (70.1%), with the margin widening to +6.3 pp on the hardest Level-4 split (59.4% vs. 53.1%). On Qwen3, the student exceeds the teacher across five of seven benchmarks.
- **Superior Sample & FLOP Efficiency**: CC-OPD matches the vanilla OPD baseline's peak accuracy in $15.2\times$ fewer gradient steps on overall MulDimIF and $16.6\times$ fewer steps on Level-4. Despite incurring a $4.63\times$ teacher compute overhead per step, CC-OPD consumes only $\approx 30\%$ of OPD's total FLOPs on Qwen2.5 and $\approx 53\%$ on Qwen3 at matched accuracy.
- **Denser Sampling Matters in Stress Regimes**: While $\rho=0.25$ captures most performance on aggregate metrics, dense sampling ($\rho=1.00$) yields an additional +2.6 pp on IFBench and +2.1 pp on MulDimIF Level-4 over $\rho=0.10$, proving that dense counterfactual credit attribution is particularly vital when constraints are heavily saturated.

## Highlights & Insights
- **Inverting the Post-Training Alignment Paradigm**: Rather than complicating the reward channel with fragile external verifiers or grading models, CC-OPD demonstrates that ablative counterfactual queries into a frozen teacher provide smooth, intrinsic token-level guidance.
- **Möbius Inversion Grounding**: Connecting set functions on Boolean lattices to distillation mathematically proves that leave-one-out scoring scales order-$k$ constraint interactions by $k$, explaining why Leave-All fails to localize credit on specific lexical and structural tokens.
- **Zero-Shift Identity Guarantee**: The shaped reward strictly equals vanilla OPD whenever net counterfactual shift is zero, bounding training variance while ensuring seamless drop-in integration with existing RL pipelines.

## Limitations & Horizons
- **Requirement for White-Box Teacher Forced Scoring**: CC-OPD necessitates token-level log-probability access across $|C|+1$ prompt passes, excluding proprietary, API-only models.
- **Span-Deletion Heuristic**: The method assumes individual constraints can be cleanly excised via string span deletion without introducing grammatical incoherence or altering core query semantics.
- **Future Directions**: Exploring speculative draft scoring to amortize teacher passes, extending LOO counterfactual shaping to multi-turn dialogues, and investigating applicability to code and mathematical reasoning constraints.

## Related Work & Comparison
- **vs. Rubric-based RL (ROPD / RTT-GRPO / RaR)**: External verifiers yield sparse or noisy rewards that struggle with linguistic subtleties; CC-OPD derives dense token credits solely from generative teacher distributions without external graders.
- **vs. Canonical OPD (GKD / MiniLLM / DistiLLM)**: Standard OPD collapses all constraints into a single joint context causing constraint dilution; CC-OPD maintains full-context student rollouts while restoring constraint-level resolution at the teacher.
- **vs. Classifier-Free Guidance Distillation (DR-CFG / CAD)**: CFG-based distillation relies on a single conditional vs. unconditional prompt contrast; CC-OPD generalizes this to multi-constraint subsets, explicitly resolving combinatorial interactions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Inverts the standard alignment design by introducing leave-one-out counterfactual teacher scoring with a rigorous Möbius interaction foundation.
- Experimental Rigor: ⭐⭐⭐⭐⭐ Evaluated across two model families, seven major benchmarks, extensive baseline comparisons, and exhaustive structural ablations.
- Practical Value: ⭐⭐⭐⭐☆ Demonstrates rare student-surpasses-teacher capability and higher FLOP efficiency, though per-step multi-pass compute remains notable.
- Overall Recommendation: ⭐⭐⭐⭐⭐ An essential contribution to post-training alignment, multi-constraint following, and on-policy knowledge distillation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] MathAgent: Adversarial Evolution of Constraint Graphs for Mathematical Reasoning Data Synthesis](../../ACL2026/llm_reasoning/mathagent_adversarial_evolution_of_constraint_graphs_for_mathematical_reasoning_.md)

</div>

<!-- RELATED:END -->

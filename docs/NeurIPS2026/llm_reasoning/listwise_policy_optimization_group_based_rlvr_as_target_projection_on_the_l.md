---
title: >-
  [Paper Note] Listwise Policy Optimization: Group-based RLVR as Target-Projection on the LLM Response Simplex
description: >-
  [NeurIPS 2026][LLM (Other)][Reinforcement Learning] A geometric framework revealing that group-based RLVR implicitly performs approximate reverse KL projections on the response simplex, introducing LPO to decouple listwise target construction from divergence projection with monotonic improvement guarantees.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Reinforcement Learning
  - Verifiable Rewards
  - Response Simplex
  - Listwise Optimization
date: 2026-10-30
content_hash: d7080dd5b31a2bfa
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/listwise_policy_optimization_group_based_rlvr_as_target_projection_on_the_l/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/listwise_policy_optimization_group_based_rlvr_as_target_projection_on_the_l/) for clean math rendering, diagrams, and cross-venue search.

# Listwise Policy Optimization: Group-based RLVR as Target-Projection on the LLM Response Simplex

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06139](https://arxiv.org/abs/2605.06139)  
**Paper**: [https://arxiv.org/abs/2605.06139](https://arxiv.org/abs/2605.06139)  
**Code**: [https://github.com/CheemsWang/LPO](https://github.com/CheemsWang/LPO)  
**Area**: Reasoning  
**Keywords**: reinforcement learning, verifiable rewards, group relative policy optimization, response simplex, listwise policy optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/listwise_policy_optimization_group_based_rlvr_as_target_projection_on_the_l/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/listwise_policy_optimization_group_based_rlvr_as_target_projection_on_the_l/)  

## TL;DR

This paper unifies group-based RLVR algorithms as implicit first-order reverse KL projections toward reward-weighted targets on the response simplex, and introduces Listwise Policy Optimization (LPO) to explicitly decouple target construction from divergence projection, achieving provable monotonic improvement and mitigating entropy collapse.

## Background & Motivation

Reinforcement learning with verifiable rewards (RLVR) has become the predominant post-training paradigm for unleashing sophisticated mathematical, coding, and logical reasoning capabilities in large language models (LLMs). Among practical implementations, critic-free, group-based policy gradient recipes—epitomized by Group Relative Policy Optimization (GRPO)—dominate community practice: they sample a group of candidate responses per prompt, score them via rule-based verifiers, and update the autoregressive policy using advantage signals computed through group-level centering and scaling. Subsequent refinements (such as Dr.GRPO, MaxRL, and DAPO) have primarily focused on empirical advantage normalization and variance clipping tricks to stabilize training trajectories.

However, viewing these algorithmic variations purely through the lens of heuristic advantage normalization obscures the underlying optimization geometry. In reality, the finite collection of responses sampled for a given prompt naturally defines a discrete probability simplex (the response simplex). Existing group-based methods implicitly construct an exponential-family Gibbs target distribution on this simplex, while standard policy gradient updates merely execute a local first-order Taylor approximation of a reverse Kullback-Leibler (KL) projection toward that target. As the parameterized policy undergoes multiple optimization steps and drifts away from the sampling distribution (off-policy drift), this first-order approximation error grows linearly, leading to optimization instability. Furthermore, conflating target construction with reverse KL projection rigidly locks the optimization space, completely precluding the use of alternative statistical divergences (such as mode-covering forward KL) that are essential for preserving solution diversity.

This paper addresses this fundamental bottleneck by making the probability distribution over the finite response simplex explicit, thereby fully decoupling the target distribution design from the projection geometry. **Core idea: by formulating group-based RLVR as an explicit target-projection framework on the response simplex (LPO), we derive a closed-form Gibbs target via a local proximal RL objective with trust-region interpretation, and subsequently project the policy onto this target via exact divergence minimization whose gradients are bounded, zero-sum, and self-correcting by construction.**

## Method

### Overall Architecture

Listwise Policy Optimization (LPO) explicitly disentangles each training iteration into two modular, principled steps on the response simplex $\Delta^{K-1}$: (i) **Target Step**, where a local proximal reinforcement learning problem subject to a Kullback-Leibler trust-region constraint around the pre-update policy $P_t$ is solved in closed form to yield a unique reward-weighted Gibbs target $w^\ast$; and (ii) **Projection Step**, where the policy distribution $P_\theta$ is updated by minimizing a chosen statistical divergence $D(w^\ast \| P_\theta)$ or $D(P_\theta \| w^\ast)$ directly on the simplex.

For an input prompt $x$, a frozen behavior policy $\pi_b$ generates $K$ independent response candidates $\{y_1, \ldots, y_K\}$, receiving a verifiable scalar reward vector $R = [R_1, \ldots, R_K]^\top$. The policy $\pi_\theta$'s joint preference across these candidates forms a listwise distribution $P_\theta = \text{softmax}(s_\theta)$ on the response simplex, where the logit vector components are defined by the sequence-level log-ratios $s_{\theta,k} = \log [\pi_\theta(y_k|x) / \pi_b(y_k|x)]$. Once the explicit target $w^\ast$ is established using task-adaptive temperature scaling $\tau$, policy parameters are optimized via exact analytical gradient descent across the sampled responses.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt and Group Sampling<br/>Prompt x with K Candidate Responses"] --> B["Response Simplex and Listwise Distribution<br/>Relative Logits and P_theta Normalization"]
    B --> C["Simplex Explicit Gibbs Target Derivation<br/>Trust-Region Proximal Objective with Temperature tau"]
    C --> D["Decoupled Divergence Exact Projection<br/>Forward KL or Reverse KL Analytical Gradient"]
    D --> E["Policy Parameter Gradient Update<br/>Bounded, Zero-Sum, and Self-Correcting Execution"]
```

### Key Designs

**1. Response Simplex and Listwise Distribution: Unmasking the Implicit Reverse KL Approximation**

Rather than treating response candidates independently as in standard policy gradients, LPO models the policy's relative preference over the $K$ responses as a valid distribution lying on the probability simplex $\Delta^{K-1} = \{p \in \mathbb{R}^K : p_k \ge 0, \sum_k p_k = 1\}$:
$$P_{\theta,k} = \frac{\exp(s_{\theta,k})}{\sum_{j=1}^K \exp(s_{\theta,j})}, \quad s_{\theta,k} = \log \frac{\pi_\theta(y_k|x)}{\pi_b(y_k|x)}$$
At the exact on-policy point ($\pi_\theta = \pi_b$), the relative logits vanish ($s_{\theta,k} = 0$), collapsing $P_\theta$ into a uniform distribution $1/K$. The authors theoretically prove that for any zero-mean advantage vector $A \in \mathbb{R}^K$ ($\sum_k A_k = 0$), the standard group-based policy gradient $g_{\text{PG}} = \frac{1}{K}\sum_k A_k \nabla_\theta \log \pi_\theta(y_k|x)$ exactly matches the negative gradient of the reverse KL divergence toward the implicit target $w^\ast = \text{softmax}(A)$:
$$g_{\text{PG}} = -\nabla_\theta D_{\text{KL}}(P_\theta \| w^\ast) \Big|_{\pi_\theta = \pi_b}$$
This identifies existing recipes as first-order approximations of reverse KL projections. When multi-step gradient updates introduce off-policy drift $\bar{\delta} = \max_k |\frac{\pi_\theta(y_k|x)}{\pi_b(y_k|x)} - 1|$, the discrepancy between the true reverse KL gradient and standard policy gradient scales as $\mathcal{O}(\bar{\delta}(1+\|A\|_\infty)/K)$, demonstrating that empirical heuristics quickly deteriorate under policy shifts.

**2. Simplex Explicit Gibbs Target Derivation: Analytical Optimality and Monotonic Guarantees**

To establish a principled foundation for the target distribution, LPO formulates a local proximal RL objective directly on the finite response simplex, maximizing the expected listwise reward while enforcing a KL divergence trust region with respect to the baseline policy distribution $P_t$:
$$\max_{w \in \Delta^{K-1}} \hat{J}(w) = \sum_{k=1}^K w_k R_k - \tau D_{\text{KL}}(w \| P_t)$$
Through Lagrangian duality on the simplex, this concave optimization problem admits a unique, closed-form maximizer—the listwise Gibbs target:
$$w_k^\ast = \text{softmax}(\phi)_k, \quad \phi_k = \frac{R_k}{\tau} + s_{t,k}$$
Here, the temperature parameter $\tau > 0$ governs the sharpness of the target distribution ($\tau \to 0$ recovers a one-hot distribution on the maximum-reward response, while $\tau \to \infty$ preserves $P_t$). Existing advantage normalizations (such as $\tau = \sigma_G$ in GRPO or $\tau = \mu_G$ in MaxRL) are naturally recovered under the on-policy setting as adaptive trust-region schedules. Crucially, the authors prove a performance improvement bound: if the projection step achieves total variation error $\text{TV}(P_{t+1}, w^\ast) \le \epsilon_{\text{proj}}$, the expected listwise reward strictly satisfies:
$$\hat{R}(P_{t+1}) \ge \hat{R}(P_t) + \tau \big[ D_{\text{KL}}(w^\ast \| P_t) + D_{\text{KL}}(P_t \| w^\ast) \big] - 2 R_{\max} \epsilon_{\text{proj}}$$
Because the target gain term represents the non-negative symmetric Jeffreys divergence, exact projection guarantees strict monotonic improvement across training iterations.

**3. Decoupled Divergence Exact Projection: Bounded and Self-Correcting Updates**

Because both $w^\ast$ and $P_\theta$ reside on a tractable, finite discrete simplex $\Delta^{K-1}$, the projection step can be computed exactly without intractable continuous partition functions. LPO develops two canonical projection variants:
- **Forward KL Projection ($\text{LPO}_{\text{fwd}}$)**: Minimizing $D_{\text{KL}}(w^\ast \| P_\theta)$ yields the parameter gradient:
$$\nabla_\theta \mathcal{L}_{\text{LPO}_{\text{fwd}}} = \sum_{k=1}^K (P_{\theta,k} - w_k^\ast) \nabla_\theta \log \pi_\theta(y_k|x)$$
The gradient coefficients $c_k^{\text{fwd}} = P_{\theta,k} - w_k^\ast$ satisfy three structural properties: (a) **strictly bounded**: $|c_k^{\text{fwd}}| \le 1$; (b) **strictly zero-sum**: $\sum_k c_k^{\text{fwd}} = 0$, acting as an intrinsic control variate that suppresses variance; and (c) **self-correcting**: $c_k^{\text{fwd}} \to 0$ as $P_\theta \to w^\ast$. Furthermore, forward KL enforces mode-coverage: if $w_k^\ast \ge \alpha$ and $D_{\text{KL}} \le D$, then $P_{\theta,k} > \alpha \exp(-D/\alpha - 1)$, establishing an analytical barrier against mode collapse and preserving reasoning diversity.
- **Reverse KL Projection ($\text{LPO}_{\text{rev}}$)**: Minimizing $D_{\text{KL}}(P_\theta \| w^\ast)$ using the logit gap $d_k = s_{\theta,k} - \phi_k$ and its policy-weighted expectation $\bar{d} = \sum_j P_{\theta,j} d_j$ yields:
$$\nabla_\theta \mathcal{L}_{\text{LPO}_{\text{rev}}} = \sum_{k=1}^K P_{\theta,k} (d_k - \bar{d}) \nabla_\theta \log \pi_\theta(y_k|x)$$
This formulation contains an implicit entropy bonus (equivalent to maximizing $\sum_k P_{\theta,k} \phi_k + H(P_\theta)$), naturally retaining baseline-subtraction mechanics while preserving zero-sum stability.

### Loss & Training

The complete training protocol follows an iterative two-stage rollout without requiring separate critic networks or learned value estimators:
1. **Rollout Stage**: The behavior policy $\pi_b = \pi_{\theta_{\text{old}}}$ samples $K=8$ candidate trajectories per prompt with generation temperature 1.0, evaluated against rule-based verifiers ($R_k \in [0, 1]$). The KL penalty is set to $\beta = 0$.
2. **Target Construction**: Target weights $w^\ast$ are computed using the paired baseline temperature setting (e.g., $\tau = \sigma_G$ for GRPO-matched evaluation).
3. **Projection Update**: For $E$ gradient epochs, token-level clipped importance ratios ($\epsilon = 0.2$) are weighted by the listwise divergence coefficients $c_k$. Optimization uses Adam with learning rate $1 \times 10^{-6}$ and weight decay 0.1 across 8 NVIDIA H20 GPUs.

## Key Experimental Results

### Main Results

Evaluations across mathematical competition benchmarks using Qwen3-1.7B-Base and Qwen3-8B-Base under identical temperature schedules across policy gradient baselines and LPO variants:

| Backbone | Method | MATH500 (Avg@1) | OlympiadBench (Avg@1) | Minerva (Avg@4) | AMC23 (Avg@32) | AIME24 (Avg@32) | AIME25 (Avg@32) | Overall Pass@1 (↑) | Overall Pass@k (↑) |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-1.7B** | Base (Zero-shot) | 52.8 | 21.2 | 21.2 | 30.0 | 3.4 | 3.3 | 22.0 | 40.2 |
| Qwen3-1.7B | GRPO Baseline | 71.4 | 33.5 | 29.8 | 45.4 | 10.8 | 4.2 | 32.5 | 42.1 |
| Qwen3-1.7B | **LPO_fwd (Ours)** | 72.0 | **38.1** | 29.9 | **50.1** | 13.2 | **8.6** | **35.3** | **46.1** |
| Qwen3-1.7B | **LPO_rev (Ours)** | **73.0** | 37.1 | 29.2 | 47.0 | **13.9** | 9.6 | 35.0 | 42.3 |
| Qwen3-1.7B | Dr.GRPO Baseline | 69.2 | 36.1 | 29.8 | 43.3 | 8.5 | 6.3 | 32.2 | 42.2 |
| Qwen3-1.7B | **LPO_fwd (Ours)** | **73.8** | 36.5 | 28.3 | **46.2** | **10.3** | 5.3 | **33.4** | 42.5 |
| Qwen3-1.7B | MaxRL Baseline | 72.6 | 35.3 | 28.6 | 42.4 | 10.6 | 4.8 | 32.4 | 42.8 |
| Qwen3-1.7B | **LPO_fwd (Ours)** | 71.8 | **37.5** | **30.5** | **49.9** | **11.8** | **8.5** | **35.0** | **45.6** |
| **Qwen3-8B** | Base (Zero-shot) | 68.0 | 33.7 | 31.7 | 46.5 | 12.1 | 7.9 | 33.3 | 50.0 |
| Qwen3-8B | GRPO Baseline | 86.2 | 51.9 | 40.4 | 63.8 | 24.0 | 19.5 | 47.6 | 54.5 |
| Qwen3-8B | **LPO_fwd (Ours)** | **86.4** | **55.8** | **42.3** | **69.1** | **29.3** | 19.1 | **50.3** | **58.3** |
| Qwen3-8B | Dr.GRPO Baseline | 85.8 | 54.7 | 42.2 | 67.7 | 24.9 | 19.3 | 49.1 | 60.4 |
| Qwen3-8B | **LPO_fwd (Ours)** | **87.4** | 51.6 | **42.6** | **70.2** | **25.6** | **19.8** | **49.5** | 59.4 |
| Qwen3-8B | MaxRL Baseline | 86.4 | 53.6 | 42.6 | 66.0 | 23.9 | 18.9 | 48.6 | 58.2 |
| Qwen3-8B | **LPO_fwd (Ours)** | **89.4** | 54.5 | 44.8 | 69.0 | 23.9 | 21.3 | 50.5 | **63.1** |
| Qwen3-8B | **LPO_rev (Ours)** | 87.6 | **55.8** | **45.3** | **70.1** | 22.5 | **22.5** | **50.6** | 60.3 |

### Ablation Study

Ablation on MATH (Qwen3-1.7B-Base) evaluating the impact of listwise normalization, divergence types, and pointwise projections:

| Configuration | Projection Formulation | Gradient Constraint Properties | Response Entropy Trajectory | Overall Pass@1 (Avg) | Overall Pass@k (Avg) | Empirical Behavior |
|---|---|---|---|---|---|---|
| **LPO_fwd (Full Listwise)** | Listwise Forward KL | Zero-sum, bounded, self-correcting | Preserves peak entropy & long CoT | **35.3** | **46.1** | **Mode-coverage prevents diversity collapse** |
| **LPO_rev (Full Listwise)** | Listwise Reverse KL | Zero-sum, baseline-subtracted | Sustained intrinsic entropy bonus | 35.0 | 42.3 | Exploits high-reward solution paths effectively |
| Pointwise Projection | Weighted NLL cross-entropy | Uncalibrated one-sided pull | Collapses entropy rapidly | 29.8 | 36.4 | Uncoupled updates cause variance explosion |
| GRPO Baseline | First-order reverse KL approx | Centered advantage heuristic | Gradual entropy degradation | 32.5 | 42.1 | Off-policy drift accumulates error over epochs |
| Strictly On-Policy Run | Single-step reverse KL | No off-policy drift present | Indistinguishable from GRPO | 32.7 | 42.2 | Empirically confirms Proposition 1 identity |

### Key Findings

- **Listwise Normalization is Essential**: Ablating the simplex listwise distribution into independent pointwise weighted negative log-likelihood (as in classical AWR/MPO) causes catastrophic degradation (Pass@1 dropping from 35.3% to 29.8%). This validates that gains do not merely stem from soft Gibbs reweighting, but fundamentally require the two-sided, zero-sum control variate enabled by simplex normalization.
- **Divergence Decoupling Unlocks Solution Diversity**: $\text{LPO}_{\text{fwd}}$ outperforms $\text{LPO}_{\text{rev}}$ in 13 out of 15 Pass@k benchmark settings, systematically maintaining higher response entropy and generating longer reasoning trajectories. Its mode-covering property directly combats the notorious entropy collapse in RLVR, while $\text{LPO}_{\text{rev}}$ demonstrates aggressive mode-seeking for single-pass accuracy.
- **Superior Sample Efficiency and Backbone Generalization**: When varying group size $K \in \{2, 4, 8, 16, 32\}$, LPO exhibits pronounced sample efficiency gains at small group budgets ($K=2, 4$). On the 53k Polaris benchmark with Qwen3-14B-Base, $\text{LPO}_{\text{fwd}}$ reaches GRPO's 200-step peak performance within only 70 steps, demonstrating robust scaling across Qwen, DeepSeek, Mistral, and Llama families.

## Highlights & Insights

- **Geometric Demystification of Policy Gradients**: Proves mathematically that GRPO, Dr.GRPO, MaxRL, and DAPO are all first-order Taylor approximations of reverse KL projections on the response simplex, reducing varied advantage normalizations to explicit temperature schedules $\tau$.
- **Decoupled Objective and Divergence Design**: By separating "what distribution to target" from "how to project toward it," LPO unlocks previously inaccessible divergence geometries—most notably forward KL, which natively provides mode coverage and response diversity in RLVR.
- **Drop-in Plug-and-Play Simplicity**: The forward KL gradient requires only computing probability discrepancies $P_{\theta,k} - w_k^\ast$ on the simplex and weighting the standard policy loss. It incurs zero extra forward passes and requires no value networks, integrating seamlessly into existing frameworks like verl.

## Limitations & Future Work

- **Sequence-Level Credit Assignment**: Current LPO formulations define projections strictly over entire response trajectories, without decomposing advantages into step-level or token-level reasoning graph verifications.
- **Restricted Divergence Space**: The empirical study evaluates forward and reverse KL divergences; exploring broader $f$-divergences (e.g., Jensen-Shannon, Rényi) or optimal transport geometries remains open.
- **Out-of-Distribution Generalization Gaps**: Transferring models trained exclusively on mathematical reasoning to general question-answering benchmarks (such as GPQA or ARC-c) exhibits noticeable task-specific variance, indicating the need for multi-domain joint training.

## Related Work & Insights

- **vs GRPO / Dr.GRPO / MaxRL**: Traditional group-based methods engineer heuristic advantage baselines that act as first-order approximations of reverse KL; LPO unifies them under explicit simplex target temperatures $\tau$ and eliminates off-policy drift via exact projection.
- **vs MPO / AWR**: Classical RL-as-inference approaches operate in continuous action spaces with uncoupled pointwise maximum likelihood; LPO leverages the finite discrete response simplex to formulate coupled, zero-sum listwise projections.
- **vs DPO / LiPO**: DPO represents offline preference optimization on static datasets; at $K=2$, LPO's forward KL reduces to a soft-target binary cross-entropy, naturally extending pairwise preference modeling into an online, multi-candidate RLVR framework without ranking-model assumptions.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates a unified geometric target-projection perspective for group-based RLVR and successfully decouples target design from divergence projection.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluations across logic, math, code, and multimodal tasks spanning 1.5B–14B backbones with full tracking of entropy, gradient norms, and length dynamics.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical exposition, bridging empirical RLVR practices with classical probabilistic inference and information geometry.
- Value: ⭐⭐⭐⭐⭐ Offers a mathematically grounded, highly performant, and drop-in alternative to standard GRPO for LLM post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Scaf-GRPO: Scaffolded Group Relative Policy Optimization for Enhancing LLM Reasoning](../../ICLR2026/llm_reasoning/scaf-grpo_scaffolded_group_relative_policy_optimization_for_enhancing_llm_reason.md)
- [\[ICLR 2026\] HiPO: Self-Hint Policy Optimization for RLVR](../../ICLR2026/llm_reasoning/hipo_self-hint_policy_optimization_for_rlvr.md)
- [\[NeurIPS 2026\] Advancing Entropy-Level Credit Assignment in RLVR via Proximal Entropy Policy Optimization](https://en.papernotes.org/NeurIPS2026/llm_reasoning/advancing_entropy_level_credit_assignment_in_rlvr_via_proximal_entropy_policy_op/)
- [\[ICLR 2026\] Improving Reasoning for Diffusion Language Models via Group Diffusion Policy Optimization](../../ICLR2026/llm_reasoning/improving_reasoning_for_diffusion_language_models_via_group_diffusion_policy_opt.md)
- [\[NeurIPS 2026\] SFT-then-RL Outperforms Mixed-Policy Methods for LLM Reasoning](sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning.md)

</div>

<!-- RELATED:END -->

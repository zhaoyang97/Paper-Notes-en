---
title: >-
  [Paper Note] Beyond Augmented-Action Surrogates for Multi-Expert Learning-to-Defer
description: >-
  [NeurIPS 2026][Learning Theory][learning-to-defer] Addressing optimization pathologies such as target distortion, gradient amplification, and expert starvation in augmented-action multi-expert learning-to-defer (L2D), this paper departs from the augmented-action paradigm and proposes a decoupled surrogate that pairs a softmax classifier head with independent sigmoid expert heads, achieving coordinatewise updates and an excess-risk consistency bound invariant to expert pool si…
tags:
  - "NeurIPS 2026"
  - "Learning Theory"
  - "learning-to-defer"
  - "multi-expert routing"
  - "surrogate loss"
  - "optimization geometry"
  - "consistency bound"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/beyond_augmented_action_surrogates_for_multi_expert_learning_to_defer/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/beyond_augmented_action_surrogates_for_multi_expert_learning_to_defer/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Augmented-Action Surrogates for Multi-Expert Learning-to-Defer

**Conference**: NeurIPS 2026  
**arXiv**: [2604.09414](https://arxiv.org/abs/2604.09414)  
**Area**: Learning Theory  
**Keywords**: learning-to-defer, multi-expert routing, surrogate loss, optimization geometry, consistency bound  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/beyond_augmented_action_surrogates_for_multi_expert_learning_to_defer/](https://en.papernotes.org/NeurIPS2026/learning_theory/beyond_augmented_action_surrogates_for_multi_expert_learning_to_defer/)  

## TL;DR
Addressing optimization pathologies such as target distortion, gradient amplification, and expert starvation in augmented-action multi-expert learning-to-defer (L2D), this paper departs from the augmented-action paradigm and proposes a decoupled surrogate that pairs a softmax classifier head with independent sigmoid expert heads, achieving coordinatewise updates and an excess-risk consistency bound invariant to expert pool size.

## Background & Motivation
Learning-to-defer (L2D) systems augment automated classifiers with the option of handing difficult inputs to one of several available external experts. In the multi-expert setting, the Bayes-optimal decision rule exhibits an intuitive comparison: it balances the categorical class posterior $\eta_k(x) = \Pr(Y=k \mid X=x)$ residing on the simplex $\Delta^K$ against the unconstrained expert utilities $\alpha_j(x) = \Pr(M_j=Y \mid X=x)$ in $[0,1]^J$, predicting directly whenever the maximum class posterior exceeds the highest expert utility and deferring to the best expert otherwise. However, the dominant multi-expert surrogate framework follows an augmented-action reduction that casts all $K$ class actions and $J$ defer-to-expert choices into a single shared $(K+J)$-dimensional action geometry, deriving both classification and routing supervision from a shared score vector.

This shared action geometry produces severe optimization and statistical misalignments. While prior literature demonstrated that augmented softmax formulations produce unbounded probability estimates and cause severe underfitting when redundant experts exist, subsequent remedies have largely offered incremental patches within the same geometry, repeatedly trading one pathology for another. Additive cross-entropy (Additive CE) flattens the population Bayes target by $1+\sum_j \alpha_j(x)$ and inflates sample gradients and curvatures by $1+|\mathcal{J}(y,m)|$, biasing training toward easy, high-agreement inputs. Winner-take-all schemes like PiCCE mitigate gradient amplification by picking a single winning expert, but consequently generate repulsive positive gradients that actively starve non-winning correct experts and suppress rare specialists. The acceptable-set surrogate (Mao25) operates like a set-valued MAE loss that cannot rank experts by quality. Asymmetric softmax (A-SM) rectifies the statistical target but retains $O(\sqrt{J})$ class–expert gradient leakage, while one-vs-all (OvA) decouples expert gradients at the expense of tearing the multiclass posterior into unnormalized independent binary tasks.

The fundamental culprit is the structural mismatch of forcing two distinct statistical objects into a shared normalization simplex. This paper breaks free from the augmented-action family by directly estimating both Bayes quantities on their native scales. **The core idea is to completely discard the augmented-action geometry and introduce a decoupled surrogate that models the class posterior via a softmax head on $\Delta^K$ and expert utilities via independent sigmoid heads on $[0,1]^J$, achieving coordinatewise decoupled gradients, an identically zero class–expert Hessian block, and an excess-risk calibration constant invariant to expert pool size when per-expert weights are fixed.**

## Method

### Overall Architecture
The decoupled surrogate splits the predictor into two separate heads: a classifier head outputting logits $w(x) \in \mathbb{R}^K$, mapped via standard softmax to a categorical posterior estimate $p(x) \in \Delta^K$; and an expert routing head outputting logits $s(x) \in \mathbb{R}^J$, mapped via independent logistic sigmoids to expert correctness utility estimates $u_j(x) = \sigma(s_j(x)) \in (0,1)$. During training, the classifier head is supervised solely with standard multiclass log-loss against the true label $y$, while each expert head receives independent Bernoulli log-loss supervision against binary indicators $t_j = \mathbf{1}\{m_j=y\}$, weighted by a normalized budget factor $\lambda / J$. At inference time, plug-in Bayes routing is executed directly in native probability space: if $\max_k p_k(x) \ge \max_j u_j(x)$, the classifier predicts $h_{\mathrm{dec}}(x) \in \argmax_k p_k(x)$; otherwise, control is handed to the expert with highest predicted utility $\argmax_j u_j(x)$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Sample x and Expert Predictions M"] --> B["Dual-Head Decoupled Probability Modeling<br/>Softmax Class Posterior and Independent Sigmoid Expert Utilities"]
    B --> C["Coordinatewise Supervision and Uncoupled Curvature Control<br/>Multiclass Log-Loss and Independent Bernoulli Log-Losses"]
    C --> D["Plug-in Probability Comparison Inference<br/>Native Confidence Comparison and Deterministic Routing"]
    D --> E["Decision Output: Predict or Defer to Expert"]
```

### Key Designs

**1. Dual-Head Decoupled Probability Modeling: Eliminating Artificial Action Coupling and Target Distortion**
Conventional augmented-action formulations force $K$ classes and $J$ experts to compete for probability mass within the same $(K+J)$-simplex, which causes additive cross-entropy to shrink conditional targets by $1+U(x)$ (where $U(x)=\sum_j \alpha_j(x)$) and push all probabilities toward zero as redundant experts accumulate. The decoupled surrogate estimates both quantities on their native mathematical scales:
$$p_k(x) = \frac{\exp(w_k(x))}{\sum_{\ell=1}^K \exp(w_\ell(x))}, \qquad u_j(x) = \sigma(s_j(x)) = \frac{1}{1 + \exp(-s_j(x))}$$
The class posterior estimate $p(x)$ remains a proper categorical distribution on $\Delta^K$ throughout training (avoiding the uncalibrated scale violations of OvA's independent sigmoids), while each expert utility $u_j(x)$ resides independently in $(0,1)$ without competing with other experts. At population optimality, the conditional minimizer directly and uniquely recovers the true Bayes quantities $p^\star(x) = \eta(x)$ and $u_j^\star(x) = \alpha_j(x)$, eliminating target distortion by design.

**2. Coordinatewise Supervision and Uncoupled Curvature Control: Eradicating Amplification, Starvation, and Cross-Leakage**
Shared action losses induce destructive gradient interactions during backpropagation: additive CE suffers a $1+|\mathcal{J}(y,m)|$ multiplier on gradients and curvature; PiCCE's argmax selection applies positive gradients $2 q_{K+k} > 0$ that suppress non-winning correct experts; A-SM incurs $O(\sqrt{J})$ mixed Hessian leakage. The decoupled samplewise surrogate loss is defined as:
$$\Phi^{\mathrm{dec}}_\lambda(w, s; x, y, m) = -\log p_y(x) - \frac{\lambda}{J} \sum_{j=1}^J \Bigl( t_j \log u_j(x) + (1 - t_j) \log (1 - u_j(x)) \Bigr)$$
where $t_j = \mathbf{1}\{m_j=y\}$. Differentiating with respect to classifier and expert logits yields clean, coordinatewise gradients:
$$\frac{\partial \Phi^{\mathrm{dec}}_\lambda}{\partial w_r} = p_r(x) - \mathbf{1}\{r=y\}, \qquad \frac{\partial \Phi^{\mathrm{dec}}_\lambda}{\partial s_j} = \frac{\lambda}{J} (u_j(x) - t_j)$$
The classifier gradient depends exclusively on class probabilities and the true label, completely free from expert predictions and eliminating leakage. Each expert gradient depends strictly on its individual residual $u_j(x) - t_j$; whenever an expert is correct ($t_j=1$ and $u_j < 1$), its gradient is strictly negative, ensuring positive reinforcement regardless of rival scores. This entirely prevents PiCCE's starvation effect and removes the $1+|\mathcal{J}|$ amplification factor. The resulting Hessian is strictly block-diagonal:
$$\nabla^2_{(w,s)} \Phi^{\mathrm{dec}}_\lambda = \begin{pmatrix} \mathrm{Diag}(p) - p p^\top & \mathbf{0} \\ \mathbf{0} & \frac{\lambda}{J} \mathrm{Diag}\bigl(u_j(1 - u_j)\bigr) \end{pmatrix}$$
The mixed cross-block is identically zero, with classifier curvature uniformly bounded by $\lambda_{\max} \le 1/2$ and expert curvature diagonal entries bounded by $\lambda / (4J)$.

**3. Plug-in Probability Comparison Inference: Direct Bayes Mapping Without Threshold Recalibration**
At test time, no heuristic logit transformations, temperature recalibrations, or threshold searches are required. Decision making proceeds via plug-in comparison directly in probability space:
$$r_{\mathrm{dec}}(x) \in \begin{cases} \{0\}, & \text{if } \max_{k \in [K]} p_k(x) \ge \max_{j \in [J]} u_j(x) \\ \argmax_{j \in [J]} u_j(x), & \text{otherwise} \end{cases}$$
When $r_{\mathrm{dec}}(x) = 0$, the classifier outputs $h_{\mathrm{dec}}(x) \in \argmax_{k \in [K]} p_k(x)$. Because both heads output well-calibrated native conditional probabilities, the decision directly evaluates whether direct classification error $1 - \max_k p_k(x)$ is lower than the error of handing off to the most proficient expert $1 - \max_j u_j(x)$.

### Loss & Training
The hyperparameter $\lambda > 0$ balances the relative learning rates between classification and expert routing. Theoretical analysis reveals that the structurally meaningful quantity is the per-expert weight $\beta = \lambda / J$. When scaling up the expert pool, holding $\lambda / J$ fixed (scaling $\lambda$ linearly with $J$) guarantees invariant per-expert gradient scales and curvature bounds.

The paper proves a quantitative consistency bound (Theorem 10): for any distribution $\mathcal{D}$, the true L2D excess risk $\mathcal{E}_\perp(f_{p,u}) - \mathcal{E}_\perp^\star$ is strictly controlled by the decoupled surrogate excess risk $\mathcal{E}_{\mathrm{dec}}(p,u) - \mathcal{E}_{\mathrm{dec}}^\star$:
$$\mathcal{E}_\perp(f_{p,u}) - \mathcal{E}_\perp^\star \le \max\left\{2\sqrt{2}, \sqrt{\frac{2J}{\lambda}}\right\} \sqrt{\mathcal{E}_{\mathrm{dec}}(p,u) - \mathcal{E}_{\mathrm{dec}}^\star}$$
Whenever the per-expert weight satisfies $\lambda / J \ge 1/4$, the calibration constant collapses to $2\sqrt{2}$, achieving complete invariance to the expert pool size $J$. This establishes the first multi-expert L2D consistency bound whose constant does not blow up with $J$.

## Key Experimental Results

### Main Results
End-to-end training of ResNet-12 on CIFAR-10 with synthetic nested redundant experts ($J \in \{8, 16, 32\}$) across 4 random seeds:

| Method | Sys. Acc. (J=8) ↑ | Sys. Acc. (J=16) ↑ | Sys. Acc. (J=32) ↑ | Cls. Acc. (J=8) ↑ | Cls. Acc. (J=16) ↑ | Cls. Acc. (J=32) ↑ |
|---|---|---|---|---|---|---|
| **Decoupled (Ours)** | **.918±.001** | **.919±.003** | **.919±.002** | .909±.001 | .909±.002 | **.908±.003** |
| Standalone Classifier | .910±.002 | .911±.001 | .908±.002 | **.910±.002** | **.911±.001** | **.908±.002** |
| OvA | .901±.001 | .890±.002 | .880±.003 | .875±.001 | .859±.004 | .844±.003 |
| PiCCE | .858±.007 | .860±.011 | .859±.008 | .888±.008 | .895±.006 | .880±.014 |
| A-SM | .860±.002 | .827±.003 | .783±.006 | .831±.002 | .772±.003 | .680±.009 |
| Add. CE | .815±.002 | .790±.013 | .712±.015 | .902±.004 | .895±.003 | .872±.009 |
| Mao25 | .703±.000 | .703±.000 | .703±.000 | .105±.024 | .111±.010 | .105±.025 |

Tuning L2D heads on CIFAR-10H with real human annotators sampled from the crowd over 55 random draws:

| Method | Sys. Acc. (J=5) ↑ | Sys. Acc. (J=10) ↑ | Sys. Acc. (J=20) ↑ | Cls. Acc. (J=5) ↑ | Cls. Acc. (J=10) ↑ | Cls. Acc. (J=20) ↑ |
|---|---|---|---|---|---|---|
| **Decoupled (Ours)** | **.960±.005** | **.958±.003** | **.961±.004** | **.892±.001** | **.892±.003** | .889±.001 |
| OvA | .959±.005 | .954±.008 | .956±.006 | .889±.001 | .799±.203 | **.890±.002** |
| A-SM | .959±.004 | .952±.007 | .949±.005 | .890±.002 | .747±.313 | .470±.435 |
| PiCCE | .954±.003 | .957±.004 | .953±.002 | .889±.001 | .890±.002 | .890±.001 |
| Add. CE | .953±.004 | .952±.004 | .951±.003 | .889±.002 | .888±.001 | .742±.331 |
| Mao25 | .950±.005 | .948±.003 | .948±.004 | .116±.133 | .077±.024 | .045±.014 |

### Ablation & Pathology Isolation Experiments
Four synthetic benchmark suites isolating specific theoretical failure modes:

| Test Scenario & Hypothesis | Evaluated Metric | Decoupled (Ours) | Affected Baseline Performance | Empirical Finding |
|---|---|---|---|---|
| Nested Redundancy ($J=24$): Additive Amplification | Defer Regret ↓ | **0.0002** | Add. CE: 0.348 (PiCCE: 0.238) | Completely prevents severe underfitting driven by $1+\|\mathcal{J}\|$ amplification |
| Rare Specialist: Winner-Take-All Starvation | Specialist Selection Prob. ↑ | **0.994** | PiCCE: 0.000 | Confirms PiCCE's repulsive gradient completely suppresses non-winning specialists |
| Shared Acceptability: Set-Mass Collapse | Defer Regret ↓ | **0.0008** | Mao25: 0.154 | Validates that set-mass losses cannot discriminate individual expert qualities |
| Class–Expert Coupling ($J=1 \to 17$) | Mixed Hessian Norm ↓ | **0.000 (Constant)** | A-SM: 0.12 to 0.48 ($\approx 0.12\sqrt{J}$) | Verifies that A-SM exhibits $O(\sqrt{J})$ cross-task gradient and curvature leakage |

### Key Findings
- **Robustness Under Expert Expansion**: On CIFAR-10, as redundant experts scale from 8 to 32, all augmented-action methods experience marked degradation: A-SM classifier accuracy plummets from 83.1% to 68.0%, and Additive CE system accuracy drops from 81.5% to 71.2%. In contrast, Decoupled maintains steady 91.9% system accuracy and stable $\ge 90.8\%$ classifier accuracy.
- **Preservation of Rare Specialists**: When a rare domain specialist coexists with generalist experts, PiCCE's argmax selection generates positive feedback suppression, driving the specialist selection rate to zero. Decoupled rewards each correct expert independently, maintaining a 99.4% selection rate.
- **Superior Real-World Model Routing**: On Forest CoverType with 5 heterogeneous model experts, Decoupled achieves 0.934 system accuracy and 0.941 classifier accuracy, surpassing the standalone classifier (0.929) and remaining the only L2D method to achieve synergistic improvement.

## Highlights & Insights
- **Paradigm Shift Away From Augmented Action Spaces**: While prior L2D literature focused on repairing individual symptoms within the shared simplex, this work demonstrates that statistical consistency does not guarantee sound optimization geometry, unifying both through architectural decoupling.
- **Scale-Invariant Consistency Guarantees**: By normalizing expert loss contributions by $\lambda / J$, the paper proves the first excess-risk transfer bound with an $O(1)$ constant invariant to pool size $J$ (collapsing to $2\sqrt{2}$ when $\lambda / J \ge 1/4$).
- **Clean and Practical Implementation**: Requiring no winner-take-all indexing, asymmetric log-sum-exp transformations, or set-membership tracking, the decoupled surrogate simply sums standard multiclass and Bernoulli log-losses, facilitating effortless real-world deployment.

## Limitations & Future Work
- **Inference-Time Expert Availability Assumption**: The framework assumes that all experts observed during training remain available at test time, without handling missing experts or dynamically arriving decision-makers.
- **Non-Stationary Experts and Trust Dynamics**: In human-in-the-loop triage, annotator accuracy may shift due to fatigue or distribution shift; integrating online uncertainty estimation and dynamic reliability tracking remains an open avenue.

## Related Work & Insights
- **vs Additive CE (Mozannar & Sontag, 2020)**: Additive CE accumulates losses over all correct actions in a shared softmax, causing $1+U(x)$ target shrinkage and $1+|\mathcal{J}|$ gradient amplification; Decoupled eliminates all overlap scaling.
- **vs PiCCE (Liu et al., 2026)**: PiCCE selects a single winning expert to fix amplification but introduces starvation through repulsive positive gradients; Decoupled provides independent positive updates to all correct experts.
- **vs A-SM (Cao et al., 2024)**: A-SM rectifies the target via asymmetric softmax but retains $O(\sqrt{J})$ class–expert gradient coupling; Decoupled yields an identically zero cross-Hessian block.
- **vs OvA (Verma et al., 2022)**: OvA decouples gradients but decomposes classification into independent binary tasks, departing from the probability simplex; Decoupled preserves the categorical nature of the class posterior.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decisively departs from the long-standing augmented-action formulation, systematically uncovering five geometric pathologies and resolving them via native decoupling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Combines targeted synthetic stress tests with extensive CIFAR-10, CIFAR-10H human annotator, and CoverType tabular routing benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical exposition, elegant interplay between statistical targets and optimization geometry, and crystal-clear argumentation.
- Value: ⭐⭐⭐⭐⭐ Establishes foundational theory and an effective, lightweight algorithmic recipe for multi-expert learning-to-defer systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Pure Exploration Beyond Reward Feedback: The Role of Post-Action Context](pure_exploration_beyond_reward_feedback_the_role_of_post-action_context.md)
- [\[ICLR 2026\] Why Ask One When You Can Ask k? Learning-to-Defer to the Top-k Experts](../../ICLR2026/learning_theory/why_ask_one_when_you_can_ask_k_learning-to-defer_to_the_top-k_experts.md)
- [\[NeurIPS 2026\] The Pareto Frontier of Randomized Learning-Augmented Online Bidding](https://en.papernotes.org/NeurIPS2026/learning_theory/the_pareto_frontier_of_randomized_learning-augmented_online_bidding/)
- [\[ICLR 2026\] On the Bayes Inconsistency of Disagreement Discrepancy Surrogates](../../ICLR2026/learning_theory/on_the_bayes_inconsistency_of_disagreement_discrepancy_surrogates.md)
- [\[NeurIPS 2026\] Beyond Pessimism: Offline Learning in KL-regularized Games](beyond_pessimism_offline_learning_in_kl_regularized_games.md)

</div>

<!-- RELATED:END -->

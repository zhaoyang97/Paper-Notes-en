---
title: >-
  [Paper Note] Recovering Predictions without Regretting Decisions: A Cone-constrained Prediction Recovery for Decision-Focused Learning
description: >-
  [AAAI2027][Others][Decision-Focused Learning] A cone-constrained quadratic program improves cost forecasts after training and preserves decisions on correction instances under strict anchoring and unique linear-program optima.
tags:
  - AAAI2027
  - Others
  - Decision-Focused Learning
  - Prediction Recovery
  - Optimality Cones
content_hash: 98b277259e14ef8a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/recovering_predictions_without_regretting_decisions_a_cone-constrained_predictio/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/recovering_predictions_without_regretting_decisions_a_cone-constrained_predictio/) for clean math rendering, diagrams, and cross-venue search.

# Recovering Predictions without Regretting Decisions: A Cone-constrained Prediction Recovery for Decision-Focused Learning

**Conference**: AAAI2027 (acceptance reported by the authors, not independently verified)  
**arXiv**: [2612.10859](https://arxiv.org/abs/2612.10859)  
**Area**: Optimization  
**Keywords**: decision-focused learning, optimality cones, prediction correction, convex quadratic programming, optimality cuts  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/recovering_predictions_without_regretting_decisions_a_cone-constrained_predictio/](https://en.papernotes.org/AAAI2027/optimization/recovering_predictions_without_regretting_decisions_a_cone-constrained_predictio/)  

## TL;DR
Cone-constrained Prediction Recovery (CPR) corrects a trained prediction head with a convex quadratic program: average squared prediction error cannot increase on the correction set, original decisions are preserved there under unique base LP solutions and strict anchoring, and five decision-focused baselines show lower test error with relatively small changes in regret.

## Background & Motivation
A predict-then-optimize pipeline turns context into cost coefficients and hands them to a solver. Prediction-focused training penalizes coefficient errors without knowing which directions would change the action. Decision-Focused Learning (DFL) instead trains for the quality of the resulting decisions—for instance, SPO+ supplies a learning signal through a surrogate loss. But even a good decision can come from an inaccurate cost forecast.

This need not be an inherent trade-off. The true cost gives both zero prediction error and zero regret on an individual example. Multiplying a nonzero cost vector that uniquely selects a solution by any positive factor leaves the decision and its regret unchanged, yet can make prediction error arbitrarily large. A shared parameter update moves many predictions together, however, so directions that improve individual predictions without changing decisions may not be jointly realizable. Adding prediction error to the training objective also lets gains on some examples offset higher regret on others.

**Core idea: freeze the decisions selected by the trained model, turn continued optimality into a hard constraint, and fit a more accurate shared prediction head only within the resulting feasible region.**

## Method

### Overall Architecture
The inputs are a trained predictor, labeled correction examples, and a downstream solver. CPR applies Base Decision Anchoring and then Shared Head Fitting; Optimality-Cut Separation repeatedly identifies omitted constraints until none are violated beyond tolerance.
At inference time, the frozen representation and corrected head produce cost coefficients for the downstream solver. True costs and Optimality-Cut Separation are needed only during correction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained model<br/>+ correction features"] --> B["Base Decision Anchoring"]
    B --> C["Shared Head Fitting"]
    L["True cost labels"] -->|Correction only| C
    C --> D["Optimality-Cut Separation"]
    D -->|Violation: add cut| C
    D -->|No violation| E["Corrected head"]
    E --> F["New costs → downstream decision"]
```

### Key Designs

**1. Base Decision Anchoring: retain a margin against ties**

The optimality cone $K_i$ contains all cost vectors under which the base decision $\bar z_i$ remains optimal for instance $i$. In a minimization problem, this means every feasible alternative has a nonnegative cost gap relative to the base decision. That is weaker than making the solver return the same decision: at the cone boundary, it can pick a different tied optimum.

$$
A_i^\alpha=(1-\alpha)\hat c_i^0+K_i,\qquad 0\leq\alpha\leq1.
$$

CPR translates the cone by a fraction of the base prediction $\hat c_i^0$ and requires the corrected cost to lie in the anchored region. Subtracting the offset from the base prediction leaves a nonnegative multiple of that prediction, so the base is feasible; the shifted region also stays inside the original cone. If the base optimum is unique and $\alpha<1$, the retained positive fraction contributes a strictly positive cost gap against every other feasible solution, and the cone component cannot shrink it. Increasing $\alpha$ widens the region; at $\alpha=1$, the base decision is still optimal, but ties are no longer ruled out.

**2. Shared Head Fitting: turn instancewise recoverability into a deployable model**

Projecting the true cost onto the full optimality cone gives an instancewise error floor when the base decision must remain optimal: half the squared distance to the cone. This is zero exactly when the base decision has zero exact regret. When regret is positive, the true cost violates the halfspace constraint associated with the true optimum, so the distance to that halfspace already gives a lower bound (Proposition 1). The independent projections use labels, can reach tie boundaries, and may not be jointly realizable by a single prediction head. They are a reference, not an inference algorithm.

CPR freezes the representation and jointly fits a single affine head subject to each correction example's anchored cone. Let $\tilde\phi_i$ be the frozen representation with an appended constant, $\Theta_0$ the base head, and $\Theta$ the head being fitted:

$$
\min_\Theta\;\frac{1}{2n}\sum_{i=1}^{n}\|\Theta\tilde\phi_i-c_i\|_2^2+\frac{\lambda}{2}\|\Theta-\Theta_0\|_F^2,
\qquad \Theta\tilde\phi_i\in A_i^\alpha\quad(i=1,\ldots,n).
$$

The base head is feasible and pays no regularization penalty, so the average squared error cannot rise at an exact optimum. This does not guarantee improvement in each prediction. When $\lambda>0$, strong convexity gives a unique head. For a predictor without a directly correctable affine head, its original predictions can serve as frozen features with an identity initialization. If the prediction is an upstream quantity such as electricity price, a known linear map is applied inside the cone constraints while error is still measured in price space (Appendix D).

**3. Optimality-Cut Separation: add only alternatives that actually beat the base decision**

Writing out every optimality condition requires many constraints or dual variables. The algorithm starts with a quadratic program without cuts, subtracts the anchor offset from each candidate prediction, and asks the downstream solver for the cheapest feasible solution under the residual cost. If the solver finds a solution cheaper than the base decision beyond the tolerance, a linear cut requires that this alternative cost no less than the base decision. Separation can run in parallel across examples.

If no violations remain under exact separation, the current solution is both optimal for the relaxation and feasible for the full program. The finite bound in Proposition 3 assumes exact round solves, separation at an optimal vertex, zero tolerance, and no removal of cuts. Under those conditions, at most $n|\operatorname{vert}(Z)|$ cuts are added. The implementation uses numerical tolerances and prunes cuts with small multipliers before separating again, so the exact bound cannot be applied directly.

### A Worked Example
Suppose only one of two routes can be chosen. With initial predicted costs $(1,3)$, the solver picks the first route. Using $\alpha=0.5$ for this example, the anchored region requires the second route to cost at least $1$ more than the first after correction. A provisional fit of $(2,2.4)$ still favors the first route, but by only $0.4$. Subtracting the anchor offset gives $(1.5,0.9)$, so the separation solver picks the second route and returns a cut. The next fit must respect the retained margin. Separation checks the anchored region rather than whether the candidate happens to select the original route.

### Loss & Training
The base model is trained once as usual. Correction does not need gradients of the base loss, but does require labeled correction data and access to a downstream solver. The paper defaults to $\alpha=0.9$ and $\lambda=10^{-3}$, with Gurobi for base decisions and separation and OSQP for the quadratic program in each round (Appendix C.4). Correction examples typically come from the training set; the energy tasks use $276$ days. For a non-integral relaxation, the method anchors the relaxed solution, while test regret is evaluated on actual integer decisions.

## Key Experimental Results

### Main Results
The evaluation covers the PyEPO shortest-path task on a $5\times5$ grid, a $100$-item knapsack, and two machine-scheduling configurations driven by real electricity prices. Synthetic targets use polynomial degrees $2,4,6,8$. The baselines are SPO+, PFYL, DBB, LAVA, and PEAR, with an MSE-trained predictor as an accuracy reference.
Regret is the true objective gap between the induced decision and the optimum under true costs. Normalized regret divides total test regret by the sum of absolute true optimal objective values and expresses the result as a percentage. The table selects paired SPO+ results from Tables 1–2, reported as means ± standard deviations over $5$ random seeds.

| Dataset | Base regret (%) | CPR regret (%) | Base MSE | CPR MSE |
|---|---:|---:|---:|---:|
| Shortest Path (degree 8) | 4.402 ± 1.927 | 4.768 ± 1.918 | 8.576 ± 0.803 | 4.356 ± 0.842 |
| Knapsack (degree 8) | 0.773 ± 0.087 | 0.779 ± 0.089 | 146.158 ± 26.252 | 138.224 ± 24.680 |
| Energy-1 | 1.6262 ± 0.1404 | 1.6255 ± 0.1408 | 4114 ± 728 | 757 ± 70 |
| Energy-2 | 2.0775 ± 0.2127 | 2.0779 ± 0.2114 | 5906 ± 447 | 749 ± 70 |

On Energy-1, CPR takes SPO+ test MSE from 4114 to 757, with normalized regret moving from 1.6262% to 1.6255%. The rise in shortest-path test regret does not contradict the theorem, which covers correction instances rather than test instances.

### Ablation Study
Table 8 removes only the cone constraints while retaining the prediction objective and parameter regularization. The following three SPO+ test comparisons retain the source precision and use $5$ random seeds. This differs from relaxing $\alpha$ to $1$, which retains the cone constraints.

| Config | CPR regret (%) | No-cone regret (%) | CPR MSE | No-cone MSE |
|---|---:|---:|---:|---:|
| Shortest Path (degree 8) | 4.77 ± 1.92 | 16.47 ± 3.32 | 4.36 ± 0.84 | 4.25 ± 0.84 |
| Knapsack (degree 8) | 0.78 ± 0.09 | 3.64 ± 0.20 | 138.22 ± 24.68 | 119.19 ± 21.00 |
| Energy-1 | 1.625 ± 0.141 | 1.743 ± 0.166 | 757 ± 70 | 705 ± 75 |

### Key Findings
- Removing the cone constraints reduces MSE further but increases regret on the tasks in the table. On shortest path, a small additional MSE gain comes with an increase in normalized regret from 4.77% to 16.47%.
- Appendix Table 4 reports shortest-path decision agreement of 1.000 on correction instances and 0.935 on test instances for $\alpha=0.9$, versus 0.965 and 0.926, respectively, for $\alpha=1$. Agreement is the fraction for which the same solver returns exactly the base decision; similar regret does not imply agreement.
- With shortest-path arcs and endpoints changed, but the predictor and correction kept fixed, SPO+ test regret goes from 84.33% to 14.02%, compared with 13.22% for the MSE-trained reference (Table 11). The results illustrate transfer across problem formulations, not preservation of the same decision.

## Highlights & Insights
- Cone projection separates error that must remain when a suboptimal base decision is kept from recoverable error that regret cannot see. This can help decide whether to change the decision or just correct the coefficients.
- Hard constraints separate protecting individual decisions from fitting prediction error. Proposition 2 shows that for any nonnegative prediction-loss weight, the hybrid objective can fall while regret rises on at least one example; it does not establish that hybrid training is inferior in general.
- Anchoring controls ties without differentiating through the downstream solver. Post-processing other linear-cost models could likewise begin by identifying the decisions to retain and then asking which prediction freedoms can serve new uses.

## Limitations & Future Work
- Exact invariance covers constrained correction examples and the corresponding linear problems. Knapsack and scheduling use cones that certify only their relaxed solutions. Agreement of actual integer decisions should be reported separately from normalized regret.
- Test examples carry no cone constraints, and changes to the optimization problem fall outside the theorem. The error-based upper bound in Appendix B.1 does not guarantee lower realized test regret; future evaluations could vary correction-set coverage and the magnitude of the problem shift.
- Section 6.2 describes the scheduling comparison in terms of an equal training budget, but Appendix C.3 says the MSE reference was given additional epochs. The table results are informative, but do not constitute a strictly budget-matched comparison.

## Related Work & Insights
- **vs SPO+ and PEAR**: SPO+ trains with a regret surrogate, while PEAR retains the decision-relevant directions of the prediction-error gradient at training time. CPR instead freezes the trained model's decisions and uses the remaining freedom for correction rather than replacing base training.
- **vs CaVE and inverse optimization**: CaVE aligns to the ground-truth decision cone during training; CPR uses cones for the model's own decisions afterward. It borrows the inverse-optimization geometry of keeping a given solution optimal, but fits a shared head with labels rather than assuming that a decision reveals a unique true cost.

## Rating
- Novelty: 4/5. Connects underidentification, strict anchoring, and deployable post-processing in one method.
- Experimental Thoroughness: 4/5. Main results, ablations, and problem shifts are covered; integer decision preservation and broader transfer still need evidence.
- Writing Quality: 4/5. The geometry is explained clearly, but the main text and appendix should agree on scheduling training budgets.
- Value: 4/5. Offers prediction recovery without retraining and clearly separates formal guarantees from empirical behavior.

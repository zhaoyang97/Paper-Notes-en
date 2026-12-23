---
title: >-
  [Paper Note] Classification with Abstention under Class-Conditional Error Constraints: Minimax Rate and Algorithm
description: >-
  [ICLR 2027][Learning Theory][Classification with Abstention] Establishes the distribution-free minimax rate for binary classification with abstention under two class-conditional error constraints and introduces surrogate-loss primal-dual training.
tags:
  - ICLR 2027
  - Learning Theory
  - Classification with Abstention
  - Class-Conditional Error Constraints
  - Minimax Rate
date: 2026-12-19
content_hash: ab42b57b33372e53
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/classification_with_abstention_under_class-conditional_error_constraints_minimax/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/classification_with_abstention_under_class-conditional_error_constraints_minimax/) for clean math rendering, diagrams, and cross-venue search.

# Classification with Abstention under Class-Conditional Error Constraints: Minimax Rate and Algorithm

**Conference**: ICLR 2027  
**arXiv**: [2609.22632](https://arxiv.org/abs/2609.22632)  
**OpenReview**: [https://openreview.net/forum?id=sRFfu07zKr](https://openreview.net/forum?id=sRFfu07zKr)  
**Area**: Learning Theory  
**Keywords**: classification with abstention, class-conditional error constraints, minimax rate, surrogate loss, primal-dual optimization  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/classification_with_abstention_under_class-conditional_error_constraints_minimax/](https://en.papernotes.org/ICLR2027/learning_theory/classification_with_abstention_under_class-conditional_error_constraints_minimax/)  

## TL;DR
This paper characterizes the distribution-free $\tilde{\Theta}(\sqrt{d_{\mathcal{H}}/n})$ minimax rate of excess abstention risk for binary classification under two separate class-conditional error constraints, and pairs additive and multiplicative surrogate losses with a one-projection stochastic primal-dual algorithm that substantially lowers abstention across six datasets.

## Background & Motivation
In high-stakes binary decision problems such as medical diagnosis and fraud detection, misclassifications carry severe and often asymmetric consequences. Allowing a classifier to abstain when evidence is weak prevents unreliable decisions, yet abstaining too frequently degrades practical utility. Classical cost-based reject-option frameworks (such as Chow's formulation) trade off overall error against abstention through a single scalar penalty, which cannot enforce separate guarantees on each class when classes are imbalanced or both error types are critical. Neyman–Pearson classification controls one class-conditional error while minimizing the other, but without an abstention option the two errors inevitably trade off and cannot generally be bounded below arbitrary thresholds $\alpha_0, \alpha_1$ simultaneously.

Lei (2014) formalized this exact goal—minimizing the probability of an ambiguous abstention region subject to both class-conditional error constraints—and proposed a nonparametric plug-in procedure based on conditional probability estimation. However, that line of work relies on distributional smoothness and margin assumptions over unrestricted Bayes-optimal regions, leaving open the distribution-free statistical complexity over a prescribed hypothesis class $\mathcal{H}$. Practically, nonparametric conditional probability estimation also deteriorates in higher dimensions and does not integrate naturally with modern parametric models like neural networks.

This paper bridges both the statistical and computational gaps by analyzing empirical constrained learning over finite-VC classes before moving to smooth score-based optimization. **Core idea: formulate two-sided error-constrained abstention as minimizing the overlap of two class-specific acceptance regions, establish the matching $\tilde{\Theta}(\sqrt{d_{\mathcal{H}}/n})$ distribution-free minimax rate under 0–1 loss, and optimize neural or linear score functions via additive and multiplicative surrogate ambiguity losses using a one-projection stochastic primal-dual algorithm.**

## Method

### Overall Architecture
Given a binary joint distribution $P$, target class-conditional error thresholds $\alpha_0, \alpha_1 \in (0,1)$, and a hypothesis class $\mathcal{H}$, the learner selects two binary decision rules $(h_0, h_1)$ that define candidate acceptance regions $C_0(h_0)$ and $C_1(h_1)$. Points falling exclusively in $C_0$ or $C_1$ are assigned to class 0 or class 1, respectively, while points in the intersection $C_0 \cap C_1$ form the ambiguous region where the classifier abstains (points outside both regions are conventionally assigned to class 0 without increasing ambiguity). The objective is to minimize the marginal ambiguity risk $R_{\mathrm{amb}}(h_0, h_1) = P_X(h_0(X)=1, h_1(X)=1)$ subject to $R_j(h_j) = P_j(h_j(X)=0) \le \alpha_j$ for $j \in \{0,1\}$. The paper first pins down the 0–1 statistical minimax rate, then replaces indicators with Lipschitz surrogate losses over real-valued score functions $(f_0, f_1) \in \mathcal{F} \times \mathcal{F}$, and solves the resulting empirical constrained program via stochastic gradient descent–ascent with a single final projection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Labeled sample S^n and thresholds (alpha_0, alpha_1)"] --> B["Constrained ERM & Randomized Calibration<br/>0-1 minimax rate analysis"]
    B --> C["Additive & Product Surrogate Ambiguity Losses<br/>Lipschitz surrogates over score functions"]
    C --> D["One-Projection Stochastic Primal-Dual Optimization<br/>Lagrangian GDA + single feasible projection"]
    D --> E["Trained score functions (f_0, f_1) & abstention region"]
```

### Key Designs

**1. Constrained ERM & Randomized Calibration: Achieving the Minimax Rate Without Violating Feasibility**

Directly enforcing strict empirical constraints $\widehat{R}_j(h_j) \le \alpha_j$ risks excluding the population optimum $(h_0^*, h_1^*)$ due to finite-sample fluctuations. In fact, Proposition 1 constructs a simple distribution where even with full knowledge of $P$, every deterministic pair satisfying strict constraints $R_j(h_j) < \alpha_j$ suffers maximal excess ambiguity risk $\mathcal{E}_{\mathrm{amb}} = 1$. To bypass this impossibility, the empirical constrained learner relaxes each constraint by a VC-dependent slack $\epsilon_j(n_j, \delta)/2$ while minimizing empirical ambiguity $\widehat{R}_{\mathrm{amb}}$. Conditional on observing both classes ($\mathcal{E}_n$), Theorem 1 shows that with high probability the learned pair satisfies $R_j(\widehat{h}_j) \le \alpha_j + \epsilon_j(n_j, \delta)$ and achieves excess ambiguity risk $O(\sqrt{(d_{\mathcal{H}}\log(en)+\log(1/\delta))/n})$.

To eliminate the constraint slack altogether, the authors introduce a randomized learner that keeps $\widehat{h}_j$ with probability $q_j = \alpha_j / (\alpha_j + \epsilon_j(n_j, \delta))$ and otherwise falls back to the constant-one classifier $\mathbf{1}$, whose class-conditional error is zero. This simple Bernoulli mixing pulls expected class-conditional errors strictly within $\alpha_j$ while adding at most $(1-q_0)+(1-q_1)$ to expected ambiguity, preserving the $\tilde{O}(\sqrt{d_{\mathcal{H}}/n})$ excess risk rate (Theorem 2). To prove tightness, Theorem 3 constructs a Gilbert–Varshamov packing over $2m+2$ shattered points ($m \sim d_{\mathcal{H}}$) with opposite-sign probability perturbations of order $\gamma \sim \sqrt{d_{\mathcal{H}}/n}$ across the two classes. Any estimation error in recovering the sign vector, combined with the feasibility constraints, forces overlap between the two regions—yielding a matching $\Omega(\sqrt{d_{\mathcal{H}}/n})$ lower bound even for randomized learners allowed same-order constraint slack.

**2. Additive & Product Surrogate Ambiguity Losses: Making Constrained Abstention Differentiable**

Because 0–1 indicator losses lead to intractable combinatorial problems, the framework shifts to bounded real-valued score functions $f_0, f_1 \in \mathcal{F}$ (inducing $h_{f_j}(x) = \mathbf{1}\{f_j(x) \ge 0\}$) and a nondecreasing $L_\phi$-Lipschitz surrogate $\phi$ with $\phi(0)=1$ (such as hinge, squared hinge, or logistic loss). Each class-conditional constraint is upper-bounded by the surrogate risk $R_{\phi,j}(f_j) = \mathbb{E}_{P_j}[\phi(-f_j(X))]$, while the ambiguity event $\{f_0(x) \ge 0, f_1(x) \ge 0\}$ is upper-bounded by two pointwise surrogate ambiguity losses:

$$\ell_{\mathrm{amb},\phi}^{\mathrm{add}}(f_0, f_1; x) := \left[\phi(f_0(x)) + \phi(f_1(x)) - 1\right]_+, \qquad \ell_{\mathrm{amb},\phi}^{\mathrm{prod}}(f_0, f_1; x) := \phi(f_0(x))\phi(f_1(x))$$

The two formulations reflect a clear trade-off between convexity and geometric fidelity. The additive surrogate remains convex whenever $\phi$ and the parameterization of $\mathcal{F}$ are convex, enabling clean optimization guarantees, but a large positive score from one classifier can still incur heavy loss even when the other classifier rejects the point. The product surrogate is generally nonconvex, yet it dampens the penalty whenever either score is negative, aligning far more closely with the true intersection event. Under a standard $O(B_{\mathcal{F}}/\sqrt{m})$ Rademacher complexity bound for $\mathcal{F}$, vector-contraction analysis (Theorem 4) establishes $O(1/\sqrt{n})$ finite-sample bounds on both the true 0–1 class-conditional errors and the excess surrogate ambiguity risk for both formulations.

**3. One-Projection Stochastic Primal-Dual Optimization: Scalable Training with Convex Complexity Guarantees**

Parameterizing the score functions by $\theta = (\theta_0, \theta_1)$, the two empirical surrogate constraints are folded into a single constraint function $g(\theta_0, \theta_1) := \max\{\widehat{R}_{\phi,0}(f_{\theta_0}) - \alpha_0 - \epsilon_0,\ \widehat{R}_{\phi,1}(f_{\theta_1}) - \alpha_1 - \epsilon_1\} \le 0$. Rather than projecting onto the constraint set at every step, the paper adopts the one-projection stochastic primal-dual algorithm of Mahdavi et al. (2012) on the Lagrangian $\min_{\theta}\max_{\lambda \ge 0} \{\widehat{R}_{\mathrm{amb},\phi}^\diamond(f_{\theta_0}, f_{\theta_1}) + \lambda g(\theta_0, \theta_1)\}$.

At each of the $T$ iterations, the algorithm samples a point $X_t$, updates $\theta$ via stochastic subgradient descent clipped to the unit $\ell_2$ ball, and updates the dual multiplier $\lambda$ via damped ascent $\lambda_{t+1} = [(1-\mu\eta)\lambda_t + \eta g(\theta^t)]_+$. After $T$ steps, it performs a single $\ell_2$ projection of the averaged iterate $\frac{1}{T}\sum_{t=0}^{T-1}\theta^t$ onto $\{g(\theta) \le 0\}$. In the convex setting (additive surrogate), Theorem 5 proves an $O(1/\sqrt{T})$ optimization error bound, showing that $T = \Omega(1/(\epsilon_{\mathrm{amb},\phi}^{\mathrm{add}}(n,\delta))^2)$ iterations suffice to match the statistical excess surrogate ambiguity rate while preserving feasibility.

### Loss & Training
Experiments instantiate $\phi$ with hinge and squared hinge losses under both additive and product ambiguity surrogates, training linear models and three-layer MLPs via Algorithm 1. Datasets are split using stratified 70%/30% train–test partitions with training-set feature standardization, target class-conditional error levels fixed at $\alpha_0 = \alpha_1 = 0.05$, and results reported as mean $\pm$ standard deviation over ten runs.

## Key Experimental Results

### Main Results
The paper evaluates on five real-world datasets (Vertebral Column, MAGIC Gamma Telescope, BCI Competition IV Dataset 2b Subject 4, Phoneme, and Sensorless Drive Diagnosis classes 6 vs. 9) plus a 10D synthetic Gaussian dataset against Lei's (2014) nonparametric plug-in method at $\alpha_0 = \alpha_1 = 0.05$ (10-run mean $\pm$ std):

| Dataset | Method | $R_0$ | $R_1$ | Ambiguity Risk $R_{\mathrm{amb}}$ |
|---------|--------|-------|-------|-----------------------------------|
| Vertebral Column | Lei (2014) | 0.0333±0.0351 | 0.0524±0.0290 | 0.3505±0.1152 |
| Vertebral Column | MLP, hinge, additive | 0.0400±0.0344 | 0.0524±0.0375 | 0.3086±0.1153 |
| Vertebral Column | MLP, hinge, product | 0.0467±0.0358 | 0.0540±0.0383 | **0.2591±0.1029** |
| MAGIC Gamma | Lei (2014) | 0.0501±0.0046 | 0.0485±0.0064 | 0.5966±0.0197 |
| MAGIC Gamma | MLP, hinge, additive | 0.0316±0.0204 | 0.0520±0.0232 | 0.5107±0.0889 |
| MAGIC Gamma | MLP, hinge, product | 0.0418±0.0091 | 0.0493±0.0092 | **0.4332±0.0263** |
| Phoneme | Lei (2014) | 0.0531±0.0122 | 0.0540±0.0069 | 0.5606±0.0257 |
| Phoneme | MLP, hinge, additive | 0.0387±0.0308 | 0.0462±0.0170 | 0.5292±0.0607 |
| Phoneme | MLP, hinge, product | 0.0551±0.0204 | 0.0479±0.0151 | **0.4482±0.0341** |
| Sensorless Drive | Lei (2014) | 0.0538±0.0093 | 0.0505±0.0059 | 0.2833±0.1541 |
| Sensorless Drive | MLP, hinge, additive | 0.0441±0.0203 | 0.0527±0.0127 | 0.0644±0.0527 |
| Sensorless Drive | MLP, hinge, product | 0.0437±0.0154 | 0.0543±0.0116 | **0.0166±0.0123** |

### Ablation Study
On BCI Competition IV Dataset 2b (Subject 4) and the 10D synthetic Gaussian dataset, the authors further compare model capacity (Linear vs. MLP), base surrogate loss (hinge vs. squared hinge), and ambiguity formulation (additive vs. product):

| Dataset | Config | $R_0$ | $R_1$ | Ambiguity Risk $R_{\mathrm{amb}}$ | Note |
|---------|--------|-------|-------|-----------------------------------|------|
| BCI IV 2b (S4) | Lei (2014) | 0.0351±0.0361 | 0.0252±0.0163 | 0.2293±0.4065 | nonparametric plug-in baseline, high variance |
| BCI IV 2b (S4) | Linear, hinge, product | 0.0505±0.0279 | 0.0450±0.0147 | 0.0077±0.0090 | linear model already cuts abstention to 0.77% |
| BCI IV 2b (S4) | Linear, hinge, additive | 0.0459±0.0242 | 0.0450±0.0147 | 0.0117±0.0098 | both class errors strictly below 0.05 |
| BCI IV 2b (S4) | MLP, hinge, additive | 0.0523±0.0268 | 0.0495±0.0196 | **0.0050±0.0113** | lowest ambiguity risk |
| BCI IV 2b (S4) | MLP, hinge, product | 0.0658±0.0321 | 0.0396±0.0114 | 0.0072±0.0085 | $R_0$ slightly exceeds target |
| BCI IV 2b (S4) | MLP, sq. hinge, product | 0.0459±0.0270 | 0.0423±0.0113 | 0.0158±0.0133 | squared hinge stabilizes constraints |
| 10D Gaussian | Lei (2014) | 0.0485±0.0051 | 0.0510±0.0104 | 0.6038±0.0207 | plug-in abstains on over 60% of points |
| 10D Gaussian | MLP, hinge, additive | 0.0473±0.0173 | 0.0490±0.0195 | 0.5056±0.0921 | both errors below 0.05, ~10% less abstention |
| 10D Gaussian | MLP, hinge, product | 0.0611±0.0092 | 0.0519±0.0103 | **0.4089±0.0392** | lowest abstention, mild $R_0$ overshoot |
| 10D Gaussian | MLP, sq. hinge, product | 0.0512±0.0109 | 0.0479±0.0098 | 0.4415±0.0441 | strong balance of error and abstention |
| 10D Gaussian | MLP, sq. hinge, additive | 0.0655±0.0193 | 0.0496±0.0174 | 0.4565±0.0754 | $R_0$ slightly above threshold |

### Key Findings
- **Product surrogate consistently drives down abstention**: Across almost all six datasets, the product ambiguity loss beats the additive surrogate on $R_{\mathrm{amb}}$ (e.g., 0.4332 vs. 0.5107 on MAGIC Gamma; 0.0166 vs. 0.0644 on Sensorless Drive), confirming that attenuating the penalty whenever either score is negative matches the true intersection semantics much better.
- **Additive surrogate tends to be more conservative on error control**: On Phoneme and the 10D Gaussian benchmark, additive + hinge keeps both mean class-conditional errors strictly below 0.05, whereas product + hinge achieves noticeably lower abstention at the cost of a small overshoot in $R_0$ (0.0551 and 0.0611).
- **Large gains over nonparametric plug-in in higher dimensions**: On the 48-dimensional Sensorless Drive task, Lei (2014) suffers an ambiguity risk of 0.2833 versus 0.0166 for MLP + product; on the 10D Gaussian task, ambiguity drops from 0.6038 to 0.4089–0.5056, highlighting the advantage of direct discriminative boundary optimization over conditional density estimation.

## Highlights & Insights
- **Clean ambiguity-to-Hamming reduction for the minimax lower bound**: By perturbing class-conditional masses in opposite directions across $m \sim d_{\mathcal{H}}$ paired shattered points at scale $\gamma \sim \sqrt{d_{\mathcal{H}}/n}$, the proof forces any sign-recovery error under feasibility constraints to manifest directly as region overlap, cleanly establishing the $\Omega(\sqrt{d_{\mathcal{H}}/n})$ lower bound.
- **Complete characterization of constraint slack**: Pairing the deterministic impossibility counterexample (Proposition 1) with the Bernoulli mixing trick against the constant-one classifier (Theorem 2) clarifies exactly why deterministic learners need slack and how minimal randomization removes it without hurting the statistical rate.
- **Explicit convexity-vs.-alignment surrogate comparison**: Contrasting the convex additive upper bound against the tighter, nonconvex product surrogate illustrates a reusable design pattern for constrained set-intersection objectives in deep learning.

## Limitations & Future Work
- **Two open theoretical gaps between guarantees and practice**: As the authors note, Theorem 5's optimization complexity holds only for convex parameterizations with the additive surrogate rather than the nonconvex MLP + product setup that performs best empirically; additionally, Theorem 4 bounds excess *surrogate* ambiguity risk rather than transferring it to excess 0–1 ambiguity risk via calibration inequalities.
- **Binary-only scope and narrow empirical baselines**: The formulation is restricted to binary classification, and experiments focus on small-to-medium tabular/signal datasets compared solely against Lei (2014), leaving out modern deep selective classification baselines such as SelectiveNet or post-hoc calibration methods.
- **Concrete next steps**: Establishing surrogate-to-0–1 excess ambiguity transfer bounds, analyzing nonconvex primal-dual convergence for the product loss, and extending the dual-constraint framework to multiclass abstention on large-scale vision or language models.

## Related Work & Insights
- **vs Lei (2014)**: Both minimize the ambiguous region under two class-conditional error constraints, but Lei (2014) studies unrestricted population-optimal regions under smoothness/margin conditions via nonparametric plug-in estimation; this paper delivers distribution-free $\tilde{\Theta}(\sqrt{d_{\mathcal{H}}/n})$ minimax rates over hypothesis classes plus a neural-network-compatible surrogate primal-dual algorithm that dramatically lowers abstention in higher dimensions.
- **vs Cost-Based Abstention (Chow, 1970; Bartlett & Wegkamp, 2008; Yuan & Wegkamp, 2010)**: Cost-based methods assign a fixed abstention penalty and minimize a single composite risk without enforcing separate class-conditional guarantees or proving matching minimax lower bounds; this paper directly constrains both class errors, making it better suited to imbalanced or doubly risk-sensitive domains.
- **vs Neyman–Pearson Classification (Rigollet & Tong, 2011; Tong, 2013; Kalan & Kpotufe, 2024)**: Neyman–Pearson classification controls only one class-conditional error while minimizing the other without abstention; this formulation generalizes to simultaneous two-sided error control, using abstention probability as the explicit price of feasibility.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First distribution-free minimax rate characterization for two-sided class-conditional error-constrained abstention, paired with practical surrogate primal-dual training.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Covers six real and synthetic datasets with loss/architecture ablations, though restricted to a single baseline (Lei, 2014) and moderate-scale tabular/signal tasks.
- Writing Quality: ⭐⭐⭐⭐☆ Rigorous and well-structured progression from 0–1 minimax theory to surrogate generalization and optimization guarantees, with clear intuition and complete proofs.
- Value: ⭐⭐⭐⭐☆ Establishes a solid statistical benchmark and a directly usable constrained optimization recipe for high-stakes selective classification.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections](tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in.md)
- [\[ICLR 2027\] Consistent Learning-to-Defer with Expert-Conditional Advice](consistent_learning-to-defer_with_expert-conditional_advice.md)
- [\[ICLR 2027\] Factorized AdaBoost.MH Achieves the Same Convergence Rate as AdaBoost.MH](factorized_adaboostmh_achieves_the_same_convergence_rate_as_adaboostmh.md)
- [\[ICLR 2026\] Practical Estimation of the Optimal Classification Error with Soft Labels and Calibration](../../ICLR2026/learning_theory/practical_estimation_of_the_optimal_classification_error_with_soft_labels_and_ca.md)
- [\[ICLR 2027\] Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity](bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity.md)

</div>

<!-- RELATED:END -->

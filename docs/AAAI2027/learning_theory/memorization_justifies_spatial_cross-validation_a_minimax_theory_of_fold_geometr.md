---
title: >-
  [Paper Note] Memorization Justifies Spatial Cross-Validation: A Minimax Theory of Fold Geometry Under Dependence
description: >-
  A solvable block-field model shows why random folds can improve risk estimation for majority vote but fail for a learner that memorizes block identity.
tags:
  - AAAI 2027
  - Pretraining
  - Spatial Cross-Validation
  - Memorization
  - Extrapolation Stability
date: 2026-12-10
content_hash: e309571f179b3d4f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/learning_theory/memorization_justifies_spatial_cross-validation_a_minimax_theory_of_fold_geometr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/learning_theory/memorization_justifies_spatial_cross-validation_a_minimax_theory_of_fold_geometr/) for clean math rendering, diagrams, and cross-venue search.

# Memorization Justifies Spatial Cross-Validation: A Minimax Theory of Fold Geometry Under Dependence

**Conference**: AAAI 2027 (acceptance reported by the author only; not independently verified)  
**arXiv**: [2612.07170](https://arxiv.org/abs/2612.07170)  
**Area**: Learning Theory  
**Keywords**: spatial cross-validation, fold geometry, minimax risk estimation, memorization, extrapolation stability  
**Web**: [https://en.papernotes.org/AAAI2027/learning_theory/memorization_justifies_spatial_cross-validation_a_minimax_theory_of_fold_geometr/](https://en.papernotes.org/AAAI2027/learning_theory/memorization_justifies_spatial_cross-validation_a_minimax_theory_of_fold_geometr/)  

## TL;DR

Using a solvable spatial model of independent blocks with within-block dependence, the paper shows that random folds can reduce the worst-case risk estimation error for majority vote but give a nonvanishing error for a block interpolator; for general learners, the accuracy of blocked folds depends on extrapolation stability.

## Background & Motivation

Spatial cross-validation often holds out entire blocks: if nearby observations share a signal, a random split can put close neighbors of validation sites in the training set. The resulting score may describe performance when nearby observations are available rather than performance in an independent region. Conversely, if the held-out region already has a different feature distribution, blocking can turn an in-distribution evaluation into a regional extrapolation test. Measuring label dependence alone cannot settle the issue, because different learners can use the same observations in very different ways.

There is another distinction: cross-validation fits each fold model to a smaller training set, but the evaluator usually wants the risk of the model fit to all the data. Even if validation sets are disjoint, training data are reused, and fold errors need not be independent. Making the average score less biased does not automatically make it more accurate under mean-squared error. The author uses a simple block field to separate label dependence, leakage of block identity, and changes in training size.

**Core idea: hold the new-block risk target fixed, compare the minimax error of both fold geometries for learners that can and cannot memorize, and use extrapolation stability to characterize when whole-block holdout tracks the full-sample risk.**

## Method

### Overall Architecture

The inputs are a binary-labeled block field and a learning algorithm; the target is the misclassification risk of the full-sample model on a new independent block. The analysis first fixes the risk target and fold geometry, then uses majority vote to isolate label dependence and block identity memorization to isolate feature leakage. Extrapolation stability extends the blocked-fold analysis to general algorithms. The diagram shows the order of the analysis, not a model's training or inference architecture.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Block field and learner"] --> B["Risk target and fold geometry"]
    B --> C["Majority vote"]
    C --> D["Block identity memorization"]
    D --> E["Extrapolation stability"]
    E --> F["Worst-case error and scope"]
```

### Key Designs

**1. Risk target and fold geometry: define risk on the same new block throughout**

The $n$ sites form $N=n/r$ contiguous blocks of $r$ sites each. All sites within a block share a label, and block labels are independent draws from $\operatorname{Bernoulli}(p)$. In the memorization setting, each block also shares a label-independent feature drawn from an atomless distribution $\nu$, so a new block's feature is almost surely unseen. Aligned blocked folds are contiguous and respect block boundaries, requiring the block size $r$ to divide the fold size $m=n/k$. Random folds instead partition sites uniformly into equal-sized folds, independently of the data.

Each fold fits a model to the remaining sites and computes an average 0–1 loss $\widehat L_i$ on its held-out sites. The risk $L(A(S_n))$ of the full-sample model varies with the training sample; it is not the risk averaged over all possible training samples. Both geometries use the same mean-squared error against this target, with the worst case taken over $p$:

$$
\widehat L_{\mathrm{CV}}=\frac{1}{k}\sum_{i=1}^{k}\widehat L_i,\qquad
\mathrm{MSE}=\mathbb E\left[(\widehat L_{\mathrm{CV}}-L(A(S_n)))^2\right].
$$

**2. Majority vote: separate fold-level label fluctuations from cross-fold dependence**

Majority vote outputs one constant label and predicts 0 in a tie. With aligned blocked folds, training and validation label counts and majority thresholds can all be divided by $r$. The joint distribution of the fold losses and target risk is therefore exactly that of an independent and identically distributed (i.i.d.) problem with sample size $N$. For random folds, it suffices to draw the number of blocks labeled 1 and then allocate the corresponding site-level ones to folds by a multivariate hypergeometric split. These counts determine both the fold scores and the full-sample prediction. To see the sign of the bias, consider a block split across folds: its training portion can flip the prediction only when the remaining training labels place the count near the majority threshold. Such a flip improves prediction on the validation sites from the same block. This threshold event explains the optimism under balanced labels; shared blocks do not all affect the prediction equally.

For the MSE, the author takes a Gaussian limit that separates fluctuations in the field-wide label fraction from deviations of each fold around that fraction. The fold deviations sum to zero and cannot be treated as independent noise. For large blocks, the label composition of each random-fold training set resembles the full field, so the majority rarely flips. The average fold score approaches the plug-in estimate $\min(\widehat p,1-\widehat p)$, where $\widehat p$ is the observed fraction of ones. With blocked folds, in contrast, training data change in whole-block units. When $|p-1/2|$ is on the order of $\sqrt{r/n}$, fold majorities can still disagree with the full-sample majority, and the two predictions no longer have equal population risk. That is why evaluating only at $p=1/2$ misses the worst case for small fold counts. For majority vote, Appendix E.1 also reduces risk estimation to estimating $p$ and gives a two-point lower bound of $r/(128n)$, so changing the validation scheme cannot beat the $r/n$ rate.

**3. Block identity memorization: distinguish scores on seen blocks from risk on new blocks**

The block interpolator returns the stored label for a seen feature and falls back to the training majority on an unseen feature. In aligned blocked folds, validation features are absent from the corresponding training set, just like the feature of a new independent block. Thus both the fold losses and the full-sample risk coincide with those of majority vote. A random fold truly tests an unseen feature only if all $r-1$ other sites in the block join the current validation fold. The finite-sample probability and its limit for fixed $k,r$ are:

$$
\pi_{n,r,k}=\prod_{t=1}^{r-1}\frac{m-t}{n-t}\;\longrightarrow\;k^{-(r-1)}.
$$

If any site from the block is in training, the validation loss is zero; at $p=1/2$, only unseen blocks contribute an expected loss of $1/2$. Consequently, the random-fold score converges to $k^{-(r-1)}/2$, while the full-sample model's new-block risk stays at $1/2$. This optimism is not a small perturbation near a majority threshold: much of the validation set is testing a different task, namely retrieval of a label from a seen block. For the two learners studied, incorrectly choosing blocked folds costs only a bounded factor, whereas incorrectly choosing random folds can cost a factor of $\Theta(n/r)$.

**4. Extrapolation stability: test whether removing a fold alters predictions on new blocks**

For a general algorithm, an aligned blocked-fold score is still conditionally unbiased for the risk of its own fold model. The held-out blocks are independent of that fold's training set and their features follow the same distribution as a new block. What remains is to link the fold models' risks to the full-sample model's risk. Let $q_h$ denote the probability that model $h$ predicts 1 on a fresh feature, $q_n$ this probability for the full-sample model, and $\bar q_{-\cdot}$ the average of these probabilities over fold models. Extrapolation stability is measured by $\beta_{\mathrm{ext}}=\mathbb E[(\bar q_{-\cdot}-q_n)^2]$, with smaller values indicating less drift. Since features and labels are independent in the block field, risk is $p+(1-2p)q_h$. Separating fold sampling error from risk drift due to the smaller training sets, without assuming independent fold errors, Theorem 9 gives:

$$
\left|\sqrt{\mathrm{MSE}_{\mathrm{blocked}}}-|1-2p|\sqrt{\beta_{\mathrm{ext}}}\right|\le\sqrt{\frac{kr}{4n}}.
$$

When $kr=o(n)$, consistency is equivalent to $(1-2p)^2\beta_{\mathrm{ext}}\to0$. Even a constant prediction on unseen features can flip between fold and full-sample models if it depends on the parity of the training size. Appendix E.3 uses such an interpolator to show that low complexity does not guarantee stability. Proposition 1 further constructs two algorithms that agree on all sample-feature queries under arbitrary sub-training sets but disagree on fresh features after full-sample training. As a result, validation schemes restricted to those sample-feature queries cannot consistently validate all interpolators.

### A Worked Example

Take $r=2$, $k=4$, and $p=1/2$, with $n$ growing along sample sizes that permit aligned blocked folds. Under random folds, a validation site's partner from the same block stays in that validation fold with probability approaching $1/4$. The block interpolator uses its default only for those sites, so the random-fold score tends to $1/8$. A new independent block never hits the memory, however, so its risk is $1/2$ and the random-fold MSE tends to $9/64$. Aligned blocked folds hold out both sites together, so both validation and deployment use the default. This is a worked consequence of Lemmas 3–4, not a separate simulation.

## Key Experimental Results

### Main Results

The first table summarizes the theoretical comparison in Theorems 6–7, not measured predictive accuracy. The metric is $n\sup_{p\in[0,1]}\mathrm{MSE}$. Take the large-sample limit at fixed $k,r$ before reading the large-block expansion for majority vote with random folds. The interpolator's lower bound follows from $p=1/2$ and applies for $r\ge 2$; it is not an exact worst-case value over all $p$.

| Learner | Aligned blocked folds | Random folds |
|---|---:|---:|
| Majority vote | Tends to $rC^*(k)$ | Limit is $\frac r4(1+O(k/r))$ |
| Block interpolator | Tends to $rC^*(k)$ | Asymptotic lower bound is $\frac n4(1-k^{-(r-1)})^2$ |

Figure 1 and Appendix F report a smooth-field simulation. On a $40\times40$ grid, the distance at which correlation falls to 0.05 is about 6.9 sites. The author uses $k=4$ and 300 replications, randomly assigning squares from single sites up to sizes beyond the correlation range to balanced folds. The target is the risk of each replication's full-sample fit on a new independent field; the vertical axis shows risk-estimation RMSE, with error bars of plus or minus 2 standard errors. Coordinate-aware 1-NN and a 60-tree random forest underestimate risk by about 0.2 with random folds, and their estimation error falls as the squares grow. Logistic regression without coordinates is about equally accurate under the two geometries. The bias figure comes from the paper's prose, not from reading bias off the RMSE axis.

### Ablation Study

This is the fold-count sensitivity analysis from Table 2, not a network ablation. $C^*(k)$ is the worst-case MSE constant for blocked folds after removing the $r/n$ scale; $\mu^*(k)$ is the nonnegative standardized label tilt that attains it. The values come from numerical quadrature of the Gaussian limit in the critical regime.

| Fold count $k$ | $C^*(k)$ | $\mu^*(k)$ |
|---:|---:|---:|
| 2 | 0.6147 | 1.62 |
| 3 | 0.5205 | 1.30 |
| 4 | 0.5010 | 1.06 |
| 5 | 0.5033 | 0.82 |
| 6 | 0.5169 | 0.49 |
| 8 | 0.5590 | 0.00 |
| 10 | 0.5974 | 0.00 |

### Key Findings

- With balanced labels, two blocked folds are optimal. Allowing the label proportion to take its worst-case value changes the quadrature optimum to four folds, with a more precise constant of 0.50103. This result is for majority vote in the specified block field, not a general fold-count prescription.
- At fixed $k$ in the large-block limit, the ratio of worst-case MSEs for blocked versus random folds with majority vote tends to $4C^*(k)$: about 2.4589 for two folds and 2.0041 for four folds. For the block interpolator, the unnormalized random-fold MSE under balanced labels has a nonzero limit of at least $1/16$.
- In Appendix F, making covariates spatially independent while keeping the residual field smooth cuts the memorization effect roughly in half without changing the trend with block size. The random-fold bias of logistic regression is $-0.017$ with smooth covariates and $-0.008$ with independent covariates. The simulation does not establish majority vote's theoretical advantage in the narrow critical regime.

## Highlights & Insights

- The paper compares estimation errors against the same target risk, not the numerical size of the validation scores. This distinction allows greater optimism and greater estimation accuracy to coexist.
- Majority vote and the block interpolator behave identically on a new block but give very different errors under random validation folds. That comparison separates block identity leakage from label dependence alone.
- In repeated-measures settings, first ask whether deployment means predicting for a new subject or predicting a new record for an existing subject. A new subject corresponds to a new block; if deployment permits the use of earlier records from the same person, subject-wise holdout answers a different question.

## Limitations & Future Work

- The quantitative constants rely on exact label duplication within blocks and independence between blocks. They cannot be applied directly to smooth fields. The smooth-field simulation supports the memorization mechanism but varies both the learner and access to coordinates, so it cannot isolate their individual contributions or replace real-data validation.
- The local limit theorem for the optimism of majority vote requires $r\le c(n/\log n)^{1/3}$. Numerical checks remain reasonably accurate when $r$ is on the order of $\sqrt n$, but they are not a proof. Whether the factor $k$ in the blocked-fold stability bound can be improved is also open.
- If folds partition feature space, held-out features may no longer follow $\nu$. Stability in the global prediction rate then does not guarantee an accurate fold score. The interval construction in Appendix E.4 shows the need to control how predictions in the held-out region differ from those under the global distribution.

## Related Work & Insights

- **vs Nachum, Urbanke, and Weinberger (2026a)**: Their work analyzes cross-validation error for majority vote under i.i.d. sampling. This paper reduces aligned blocked folds exactly to that setting and uses the critical tilt to explain why balanced and worst-case label distributions favor different fold counts.
- **vs Rabinowicz and Rosset (2022)**: Their work characterizes and corrects bias for linear models with squared loss under dependence. This paper compares the full MSE of two fold geometries in binary classification, illustrating why correcting bias and reducing worst-case MSE are different objectives.
- **vs Wadoux et al. (2021)**: Their concern is that spatial holdout can turn in-distribution evaluation into extrapolation. This paper fixes the new-block target in the independent-block model and shows when the concern applies through a counterexample with feature-space folds.

## Rating

- Novelty: 5/5. It characterizes how memorization reverses the ranking of fold geometries for the same risk target.
- Experimental Thoroughness: 3/5. Quadrature and simulations test the mechanism, but there is no real-task validation.
- Writing Quality: 4/5. The main argument is clear, though some numerical conclusions need to be read with the appendices to distinguish proof from numerical evidence.
- Value: 4/5. It offers conditions to check when choosing spatial folds, but the constants depend on the block-field assumptions.

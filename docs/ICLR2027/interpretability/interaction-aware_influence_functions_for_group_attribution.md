---
title: >-
  [Paper Note] Interaction-Aware Influence Functions for Group Attribution
description: >-
  [ICLR 2027][Interpretability][Influence Functions] Augments first-order group influence with a target-curvature pairwise interaction term, improving retraining faithfulness by up to +0.67 Spearman correlation and boosting Llama-3.1-8B instruction-tuning selection to 66.85 avg across 7 tasks.
tags:
  - ICLR 2027
  - Interpretability
  - Influence Functions
  - Group Attribution
  - Data Selection
date: 2026-12-19
content_hash: 0d603ec0fb9bd016
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/interaction-aware_influence_functions_for_group_attribution/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/interaction-aware_influence_functions_for_group_attribution/) for clean math rendering, diagrams, and cross-venue search.

# Interaction-Aware Influence Functions for Group Attribution

**Conference**: ICLR 2027  
**arXiv**: [2605.15675](https://arxiv.org/abs/2605.15675)  
**OpenReview**: [https://openreview.net/forum?id=aZ4BU8bGIL](https://openreview.net/forum?id=aZ4BU8bGIL)  
**Area**: Interpretability  
**Keywords**: Influence Functions, Group Attribution, Data Selection, Second-Order Expansion, Instruction Tuning  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/interaction-aware_influence_functions_for_group_attribution/](https://en.papernotes.org/ICLR2027/interpretability/interaction-aware_influence_functions_for_group_attribution/)  

## TL;DR
By expanding the target function to second order around the trained parameters, this paper augments standard additive influence functions with a pairwise target-curvature interaction term, improving leave-group-out retraining correlation by up to 0.67 across six small-scale benchmarks and raising Llama-3.1-8B instruction-tuning data selection to 66.85 average score across seven tasks (+9.54 over additive influence).

## Background & Motivation
Measuring how training examples shape a learned model underpins training data attribution, dataset valuation, and targeted data selection. Classical influence functions approximate leave-one-out retraining by linearizing both the parameter shift and the target function response, and standard practice extends this to groups by summing individual influences. That additive rule assumes examples act independently, which breaks down whenever examples overlap: two near-duplicates each look individually valuable, yet adding both produces roughly the benefit of one. Consequently, additive group influence systematically misestimates joint retraining effects, and top-$k$ influence-based selection often yields redundant subsets that collapse onto a handful of classes and underperform uniform random sampling.

Prior work by Basu et al. introduced a non-additive second-order group influence estimator, but it expands the reweighted parameter path $\hat{\theta}(\epsilon; S)$ rather than the target function. In non-convex neural networks, the parameter minimizer need not vary smoothly with the reweighting scalar $\epsilon$, making response-side second-order corrections ill-conditioned and brittle. Moreover, that formulation operates at the parameter level without yielding an interpretable pairwise structure across examples, limiting both theoretical insight into redundancy versus complementarity and efficient use in iterative subset selection.

This paper starts from the observation that group attribution ultimately cares about how examples jointly affect the target function $f(\theta)$, which—for held-out losses or task likelihoods—is already twice continuously differentiable in $\theta$. **Core idea: retain the first-order parameter-shift approximation while expanding the target function itself to second order, yielding a pairwise interaction term $\kappa(a,b) = u_a^\top H_f u_b$ that captures redundancy and complementarity directly and powers a fast greedy data-selection rule.**

## Method

### Overall Architecture
Given trained parameters $\hat{\theta}$, a smooth scalar target function $f(\theta)$ to minimize, and a group or candidate pool of examples, the pipeline operates in two stages. First, scalable curvature approximations (damped Gauss-Newton with block-diagonal EK-FAC, plus LoGra low-rank gradient projection at LLM scale) compute each example's first-order parameter shift $u_i$ and target-curvature product $H_f u_i$, which feed into the second-order target expansion to score group removal or inclusion. Second, for data selection, the inclusion estimator is rewritten as an exact marginal gain per candidate, allowing a greedy loop with a single running curvature accumulator to select diverse, high-utility subsets.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Trained Model & Target Function<br/>Candidate Pool & Validation Target"] --> B["Scalable Curvature Approximation<br/>Damped Gauss-Newton + EK-FAC / LoGra"]
    B --> C["Second-Order Target Expansion & Pairwise Interaction<br/>Individual Influence + Curvature Alignment"]
    C -->|Analysis| D["Closed-Form Class-Agreement Factorization<br/>Same-Class Redundancy vs. Cross-Class Complementarity"]
    C -->|Selection| E["Interaction-Aware Greedy Data Selection<br/>Accumulator Discounts Overlapping Candidates"]
    E --> F["Group Attribution Score or Diverse Subset"]
```

### Key Designs

**1. Second-Order Target Expansion & Pairwise Interaction: capturing joint target effects**

To recover interactions discarded by linearizing the target, the authors substitute the first-order parameter shift $\delta_S \approx \frac{1}{N} u_S$ (with $u_i = H^{-1}\nabla_\theta \ell(z_i, \hat{\theta})$ and $u_S = \sum_{z_i \in S} u_i$) into a second-order Taylor expansion of $f$ around $\hat{\theta}$. This produces interaction-aware estimators for both group removal and group addition:

$$\hat{\mathcal{I}}^{-}(S) = \frac{1}{N}\nabla_\theta f(\hat{\theta})^\top u_S + \frac{1}{2N^2} u_S^\top H_f u_S, \qquad \hat{\mathcal{I}}^{+}(S) = -\frac{1}{N}\nabla_\theta f(\hat{\theta})^\top u_S + \frac{1}{2N^2} u_S^\top H_f u_S$$

where $H_f = \nabla_\theta^2 f(\hat{\theta})$ is the target Hessian. Expanding $u_S$ decomposes the quadratic term into pairwise contributions $u_S^\top H_f u_S = \sum_{z_i, z_j \in S} \kappa(z_i, z_j)$ with $\kappa(a, b) = u_a^\top H_f u_b$. When $H_f$ is positive definite, $\kappa(a, b)$ acts as an inner product measuring how closely two examples' parameter shifts align under the target curvature; when $H_f$ is indefinite, spectral decomposition turns it into an eigenvalue-weighted bilinear form. Crucially, moving from removal to addition flips the sign of the linear term while keeping the quadratic term unchanged. Under loss minimization, the linear term rewards individually beneficial examples while the quadratic term penalizes mutually aligned ones, so the classic quality-diversity trade-off arises naturally from Taylor expansion rather than from an ad hoc diversity regularizer.

**2. Closed-Form Class-Agreement Factorization: formalizing redundancy and complementarity**

To demystify what the pairwise term measures, Proposition 1 derives a closed-form factorization of $\kappa(a, b)$ for $\ell_2$-regularized binary logistic regression:

$$\kappa(a, b) = (\sigma_a - y_a)(\sigma_b - y_b) \cdot \langle x_a, x_b \rangle_M, \qquad M = H^{-1} H_f H^{-1}$$

Whenever two inputs are similar under the curvature-induced bilinear form ($\langle x_a, x_b \rangle_M > 0$), the sign of $\kappa(a, b)$ is governed entirely by the residual product $(\sigma_a - y_a)(\sigma_b - y_b)$. Because $\sigma_i \in [0, 1]$, same-class pairs yield positive $\kappa(a, b)$ (overlapping evidence and diminishing returns), whereas cross-class pairs yield negative $\kappa(a, b)$ (complementary examples that jointly sharpen the decision boundary). The appendix extends this result to deep multi-class classifiers by replacing raw features with logit Jacobians $J_i = \nabla_\theta f_{\hat{\theta}}(x_i)$ and scalar residuals with vector residuals $r_i = p_i - y_i$, obtaining a matrix-valued empirical neural tangent kernel form $\kappa(a, b) = r_a^\top (J_a^\top M J_b) r_b$ that preserves the same-class-redundant, cross-class-complementary structure.

**3. Interaction-Aware Greedy Data Selection & Scalable Curvature Approximation: scaling to LLMs**

Selecting a budget-$K$ subset $S \subseteq \mathcal{D}_{\mathrm{pool}}$ that minimizes $\hat{\mathcal{I}}^{+}(S)$ is combinatorially intractable, so Algorithm 1 builds $S$ greedily using the exact marginal score $m(z_i \mid S) = \hat{\mathcal{I}}^{+}(S \cup \{z_i\}) - \hat{\mathcal{I}}^{+}(S)$:

$$m(z_i \mid S) = -\frac{1}{N}\nabla_\theta f(\hat{\theta})^\top u_i + \frac{1}{N^2} u_S^\top H_f u_i + \frac{1}{2N^2} u_i^\top H_f u_i$$

The three terms respectively evaluate individual first-order utility, cross-interaction with the already-selected set $S$ (discounting redundant candidates), and the candidate's self-curvature shift. By precomputing $u_i$, $w_i = H_f u_i$, and $q_i = u_i^\top w_i$ once before the loop and maintaining a single running accumulator $w = H_f u_S$ updated via $w \leftarrow w + w_{i^\star}$, each greedy iteration reduces to $O(P)$ inner products, giving $O(KPd)$ total complexity. To make curvature tractable, the training Hessian $H$ is approximated by the damped Gauss-Newton matrix $G + \lambda I$ inverted per layer via block-diagonal EK-FAC, while $H_f$-vector products are evaluated directly without inversion. For Llama-3.1-8B, gradients and target curvature factors are projected into a shared low-dimensional subspace via LoGra (dimension 16), keeping the entire greedy selection loop to roughly 50 seconds per target task.

### Loss & Training
The framework leaves the base training objective untouched and applies to exponential-family negative log-likelihood losses (cross-entropy, squared error, and token-level NLL), where the Gauss-Newton matrix coincides with the model-distribution Fisher. In small-scale experiments, logistic regression uses exact Hessian inversion ($\ell_2$ penalty $0.01$), while MLPs ($128 \to 64$) and ResNet-9 are trained with SGD and use EK-FAC with damping $\lambda = 10^{-2}$ for attribution and $\lambda = 5 \times 10^{-1}$ for subset selection. For LLM instruction tuning, the pipeline follows LESS: a warmup checkpoint $\hat{\theta}$ is trained on 13,534 random examples from the ~270K LESS pool with LoRA (rank 8, scaling 16, AdamW, peak LR $10^{-4}$, 4 epochs), gradients are extracted with LoGra (projection dimension 16), 5% of the pool ($K = 13{,}534$) is selected per task using instruction-masked validation likelihood as $f$, and the original pretrained Llama-3.1-8B is re-finetuned from scratch (4 epochs for GSM8K, 1 epoch for the remaining six tasks).

## Key Experimental Results

### Main Results
On Llama-3.1-8B instruction-tuning data selection (5% budget from the ~270K LESS pool, mean and std over five seeds), the proposed method surpasses random selection on all seven tasks and achieves the top score on five of seven:

| Method | GSM8K (EM) | AQuA (Acc) | ARC-E (Acc) | HellaSwag (Acc) | PIQA (Acc) | ECQA (Acc) | SQuAD (F1) | Avg. |
|--------|------------|------------|-------------|-----------------|------------|------------|------------|------|
| Random | 46.75±2.69 | 24.65±0.72 | 90.03±0.19 | 56.46±0.69 | 77.50±0.47 | 69.85±0.22 | 75.76±0.55 | 63.00 |
| Additive IF (w/o interaction) | 19.35±1.07 | 20.63±1.03 | 88.72±0.30 | 48.66±1.99 | 77.38±0.79 | 69.52±0.29 | 76.92±0.30 | 57.31 |
| LESS | 41.83±1.32 | 8.82±2.87 | 90.11±0.15 | 62.11±0.87 | 77.40±0.49 | 71.19±0.12 | 76.73±0.51 | 61.17 |
| RDS+ | **58.44±1.29** | 24.65±2.87 | 88.70±0.32 | 52.19±1.03 | 75.14±1.14 | 70.88±0.41 | 57.60±1.91 | 61.09 |
| NV-Embed | 57.97±0.47 | 8.43±1.06 | 89.01±0.16 | 53.94±0.74 | 75.13±0.44 | **71.75±0.24** | 76.52±1.10 | 61.82 |
| **Ours** | 52.69±0.96 | **30.94±0.72** | **90.44±0.11** | **63.43±0.34** | **79.39±0.32** | 71.17±0.19 | **79.87±0.34** | **66.85** |

In leave-group-out retraining faithfulness experiments across six dataset–model pairs (MNIST/LR, MNIST/MLP, FashionMNIST/MLP, Concrete/MLP, Parkinsons/MLP, CIFAR-10/ResNet-9) using high intra-group similarity subsets, Ours (F+I) achieves the highest Spearman rank correlation in every setting, outperforming first-order influence (F) by up to **0.67** and maintaining meaningful positive correlation even where F nears zero; summed TRAK and TracIn perform comparably to F.

### Ablation Study
The table below contrasts the interaction-term ablation (Additive IF) and total GPU-hour costs on the LESS pool with Llama-3.1-8B (8× NVIDIA RTX A6000):

| Config / Method | 7-Task Avg. | Warmup (GPU-h) | Selection (GPU-h) | Total (GPU-h) | Note |
|-----------------|-------------|----------------|-------------------|---------------|------|
| **Ours (Full, F+I)** | **66.85** | 9.2 (shared) | 22 (shared LoGra) + 0.07/target | 31 | Greedy loop takes ~50s per target |
| Additive IF (w/o interaction) | 57.31 | 9.2 (shared) | 22 (shared LoGra) | 31 | -9.54 avg without interaction; below Random |
| LESS | 61.17 | 9.2 (shared) | 306 | 315 | 8192-dim projections; ~10× compute cost |
| NV-Embed | 61.82 | – | 109 | 109 | Retrieval embeddings; collapses on AQuA (8.43) |
| RDS+ | 61.09 | – | 23 | 23 | Hidden-state similarity; drops to 57.60 on SQuAD |

In small-scale attribution and selection ablations, adding Basu et al.'s response-side second-order term (F+B) is unstable on non-linear models, and combining it with Ours (F+I+B) either brings negligible change or degrades correlation sharply. Across damping values $\lambda \in \{0.005, 0.01, 0.02, 0.05, 0.1\}$ on MNIST and FashionMNIST MLPs, Ours remains nearly flat, whereas F and F+B exhibit noticeably larger sensitivity.

### Key Findings
- **Class collapse explains why first-order influence fails at selection**: On MNIST and FashionMNIST MLPs, F and F+B suffer sharp drops in class Shannon entropy at small budgets, concentrating picks on a few classes and yielding worse retrained test loss than random sampling. Including the interaction term keeps class entropy on par with random selection across all budgets while achieving the lowest test loss.
- **Empirical pairwise interactions match Proposition 1**: Averaging $\kappa$ over all class pairs on MNIST/LR, FashionMNIST/MLP, and CIFAR-10/ResNet-9 shows that the lowest-$\kappa$ (most complementary) pairs are visually similar cross-class examples, while the highest-$\kappa$ (most redundant) pairs come from the same class.
- **Narrow task distributions favor representation retrieval**: On GSM8K, Ours beats Random and influence baselines (52.69 vs. 46.75 / 19.35) but trails RDS+ (58.44) and NV-Embed (57.97). The authors attribute this to GSM8K's concentrated arithmetic format, where retrieving semantically near-identical problems is unusually effective, whereas on broader reasoning tasks (AQuA, HellaSwag, SQuAD) representation baselines degrade sharply while Ours remains consistent.

## Highlights & Insights
- **Shifting the second-order expansion from parameter response to the target function is the decisive move**: Unlike expanding $\hat{\theta}(\epsilon; S)$, expanding $f(\theta)$ avoids non-convex path ill-conditioning and produces an exact pairwise bilinear form $\kappa(a, b) = u_a^\top H_f u_b$ that unifies attribution, theory, and selection.
- **Quality-diversity balance emerges without heuristic tuning**: Because adding data flips the linear term's sign while leaving the quadratic curvature term positive, penalizing intra-group redundancy is baked directly into the Taylor expansion instead of bolted on via separate diversity objectives.
- **The accumulator trick makes pairwise interaction virtually free at LLM scale**: Precomputing $u_i$, $H_f u_i$, and self-curvature scalars lets Algorithm 1 track $H_f u_S$ in one vector update per step, adding only ~50 seconds per target on a 270K pool—a pattern easily transferable to pretraining data curation and batch active learning.

## Limitations & Future Work
- **No formal optimality guarantee for greedy selection**: While greedy minimization of $\hat{\mathcal{I}}^{+}(S)$ works well empirically, it lacks submodularity or approximation-ratio guarantees, particularly when $H_f$ is indefinite.
- **Dependence on Hessian and projection approximations**: Both $u_i$ and $H_f u_i$ inherit approximation error from damped Gauss-Newton, block-diagonal EK-FAC, and aggressive low-rank projection (dimension 16 for Llama-3.1-8B); better scalable inverse-Hessian-vector products should directly strengthen robustness.
- **Single-checkpoint selection and hybrid opportunities**: LLM selection relies on one warmup checkpoint and one-shot 5% selection without iterative re-estimation; combining target-curvature interaction with semantic retrieval could also help close the gap on narrow-format tasks like GSM8K.

## Related Work & Insights
- **vs Basu et al. (2020)**: They expand the reweighted parameter minimizer $\hat{\theta}(\epsilon; S)$ to second order, which lacks a pairwise decomposition and suffers from ill-conditioning in non-convex networks; this work expands the target function $f(\theta)$ instead, gaining both stability and closed-form pairwise interpretability.
- **vs LESS / Additive IF / TRAK / TracIn**: These attribution and selection methods aggregate individual scores additively, causing redundant subsets in top-$k$ selection; sharing the exact same LoGra gradient pipeline as Additive IF, this method adds only ~50s per target to gain +9.54 average points at one-tenth the total GPU cost of LESS.
- **vs RDS+ / NV-Embed**: Embedding-similarity methods excel when the target task is narrow and lexically concentrated (GSM8K), but can collapse unpredictably on tasks like AQuA or SQuAD; curvature-aware influence aligns directly with parameter updates and maintains strong performance across all seven tasks.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Redirecting second-order expansion to the target function is clean, well-motivated, and yields an illuminating closed-form factorization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers six retraining-faithfulness benchmarks, class-entropy diagnostics, damping sensitivity, and seven Llama-3.1-8B tasks with full compute accounting.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, rigorous derivations, and tight alignment between theory and empirical diagnostics.
- Value: ⭐⭐⭐⭐⭐ Directly resolves the redundancy failure mode of influence-based data selection at negligible marginal cost, making it immediately useful for LLM data curation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Influence Dynamics and Stagewise Data Attribution](../../ICLR2026/interpretability/influence_dynamics_and_stagewise_data_attribution.md)
- [\[ICLR 2027\] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale](dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_.md)
- [\[ICLR 2027\] WOMBAT: Whitebox Oracle for Molecular Benchmarking and Attribution Testing](wombat_whitebox_oracle_for_molecular_benchmarking_and_attribution_testing.md)
- [\[ICLR 2027\] Matryoshka attribution: Learning to attribute language model outputs to representations and weights](matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent.md)
- [\[AAAI 2026\] Unsupervised Feature Selection Through Group Discovery](../../AAAI2026/interpretability/unsupervised_feature_selection_through_group_discovery.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Differentially Private Mixing of Public Datasets Improves Private Learning
description: >-
  [ICLR 2027][LLM Safety][Differential Privacy] DP-MixMin privately learns multi-source public pretraining mixtures via low-dimensional DP convex optimization and parallel composition, improving medical X-ray AUC by up to +0.037 and cutting Enron user-level DP perplexity by up to 16%.
tags:
  - ICLR 2027
  - LLM Safety
  - Differential Privacy
  - Public Pretraining
  - Data Mixing
date: 2026-12-19
content_hash: 82be228e5decdfc2
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/differentially_private_mixing_of_public_datasets_improves_private_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/differentially_private_mixing_of_public_datasets_improves_private_learning/) for clean math rendering, diagrams, and cross-venue search.

# Differentially Private Mixing of Public Datasets Improves Private Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.06636](https://arxiv.org/abs/2610.06636)  
**OpenReview**: [https://openreview.net/forum?id=7CCTaMlmaj](https://openreview.net/forum?id=7CCTaMlmaj)  
**Area**: LLM Safety  
**Keywords**: Differential Privacy, Public Pretraining, Data Mixing, DP-SGD, Convex Optimization  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/differentially_private_mixing_of_public_datasets_improves_private_learning/](https://en.papernotes.org/ICLR2027/llm_safety/differentially_private_mixing_of_public_datasets_improves_private_learning/)  

## TL;DR
This paper introduces DP-MixMin, the first end-to-end differentially private pipeline for learning pretraining mixtures over multiple public datasets via low-dimensional private convex optimization, outperforming uniform pretraining and random search on medical X-ray classification (up to +0.037 macro AUC on NIH ChestX-ray14) and language modeling (up to 16% lower test perplexity on Enron under user-level DP).

## Background & Motivation
Training machine learning models on sensitive domains such as medical records or personal emails requires differential privacy (DP) to prevent individual data leakage, yet training from scratch with DP-SGD severely degrades utility. A widely adopted remedy is to pretrain on public data before privately fine-tuning on the sensitive dataset. However, the utility of public pretraining depends heavily on how closely the public sources match the target private task. When multiple public datasets are available, standard practice still defaults to uniform mixing across all sources, lacking a principled and private way to learn task-specific pretraining weights.

Directly applying private hyperparameter search to select a public data mixture hits a severe computational and privacy bottleneck. As the number of candidate public sources $k$ grows, the simplex of mixtures expands exponentially, requiring repeated pretraining runs and sensitive-data evaluations. Theoretically, the authors show that Poisson-sampled private hyperparameter search can require the privacy budget $\epsilon$ to scale at least linearly with $k$ ($\Omega(k)$) for a fixed excess error. Meanwhile, existing private selection methods either break down structurally—such as Gradient Subspace Distance (GSD), which assigns zero distance when candidate sources share the same input distribution—or lose their advantage at larger model scales, as observed with DP domain-classifier filtering at GPT-2 Medium scale.

The authors build on MixMin, a non-private data mixing reduction showing that as per-source models approach Bayes optimality, finding the optimal pretraining mixture reduces to solving a convex optimization problem over a $k$-dimensional linear combination. Because private stochastic convex optimization (DP-SCO) over $k$ dimensions incurs a privacy cost growing at most as $O(\sqrt{k})$, this low-dimensional objective is far better suited to DP learning. **Core idea: partition the sensitive dataset into two disjoint splits under parallel composition, privately solve for public-source mixture weights on the first split using DP-SGD with entropic descent over public proxy predictions, and then pretrain on the learned mixture before DP fine-tuning on the second split.**

## Method

### Overall Architecture
Given $k$ candidate public datasets over a shared input-output domain and a sensitive target dataset, DP-MixMin outputs a downstream model with an end-to-end $(\epsilon, \delta)$-DP guarantee. The pipeline operates in three stages: first, proxy models are trained exclusively on public data and used to pre-compute predictions on the private mixture-learning split at zero privacy cost; second, DP-MixMin privately optimizes mixture weights $\lambda \in \Delta_k$ via clipped and noisy entropic gradient descent; third, the downstream model is pretrained on the public sources weighted by $\lambda$ and privately fine-tuned via DP-SGD on the disjoint fine-tuning split. Because the two private stages touch disjoint subsets of the sensitive data, parallel composition bounds the total privacy loss by the maximum of the two stages rather than their sum.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Public Datasets + Sensitive Dataset"] --> B["Multi-Source Proxy Construction<br/>Public Training & Pre-computed Predictions"]
    A --> C["Disjoint Split & Parallel Composition<br/>Mixing Split vs Fine-tuning Split"]
    B --> D["Private Convex Mixture Optimization<br/>DP Clipping, Noise & Entropic Descent"]
    C --> D
    D --> E["Mixture-Weighted Public Pretraining (λ)"]
    C --> F["DP-SGD Downstream Fine-tuning<br/>End-to-End DP Model"]
    E --> F
```

### Key Designs

**1. Multi-Source Proxy Construction: Replacing Bayes-optimal models with public proxies while amortizing classification cost**

MixMin's convex reduction assumes access to the Bayes-optimal predictor for each public source, which is unavailable in practice. DP-MixMin replaces each ideal model with an empirically trained proxy trained solely on its corresponding public dataset, and pre-computes proxy predictions on the private mixing split before optimization begins so that proxy training consumes no privacy budget.

Training and storing $k$ separate proxies becomes expensive when mixing many classification sources. For classification tasks sharing an input space (such as the 14 disease tasks in CheXpert or MIMIC-CXR), the authors concatenate all $k$ label spaces and train a single multi-output proxy model to jointly predict the $k$-dimensional probability vector, reading coordinate $i$ as the proxy output for source $i$. At Bayes optimality this matches per-source training while sharply cutting compute and storage; for generative language modeling, the pipeline trains one lightweight proxy (GPT-2 Small) per public domain.

**2. Private Convex Mixture Optimization: Achieving $O(\sqrt{k})$ privacy scaling via DP entropic descent on the simplex**

Whereas private hyperparameter search must evaluate exponentially many random mixtures in high dimensions—requiring $\epsilon = \Omega(k)$ in the worst case (Lemma 4.1)—the MixMin reduction under cross-entropy or MSE loss turns mixture selection into a $k$-dimensional convex empirical risk minimization problem over the simplex $\Delta_k$:

$$\min_{\lambda \in \Delta_k} \; \frac{1}{|D_{\lambda}^{\text{priv}}|} \sum_{(x,y) \in D_{\lambda}^{\text{priv}}} L\!\left(\sum_{i=1}^{k} \lambda_i \hat{f}_i(x), \; y\right)$$

DP-MixMin optimizes this objective by pairing DP-SGD with entropic mirror descent. At each iteration, per-example gradients with respect to $\lambda$ are computed, clipped to norm $C$, summed, and perturbed with Gaussian noise calibrated to $(\epsilon, \delta)$-DP. The noisy average gradient $\bar{g}$ drives the multiplicative update $\lambda_i \leftarrow \lambda_i e^{-\eta \bar{g}_i}$, followed by normalization back onto $\Delta_k$. For user-level DP (as on Enron emails), the data is partitioned along user boundaries: each step samples $B$ users, draws up to $G_{\text{ULS}}$ examples per user, averages the loss gradient within each user, and clips and noises the per-user gradients to bound user-level sensitivity. Under DP-SCO theory, this convex formulation achieves fixed excess error with $\epsilon = O(\sqrt{k})$, providing an asymptotic privacy-utility advantage as $k$ grows.

**3. Disjoint Split & Parallel Composition: Trading a small data fraction for better mixtures without adding privacy cost**

Using the full private dataset for both mixture selection and fine-tuning would require splitting the privacy budget via sequential composition. Instead, DP-MixMin reserves a fraction $\rho$ of the sensitive training set for mixture estimation and uses the disjoint $1-\rho$ remainder for DP fine-tuning, allowing both stages to run at the full target $(\epsilon, \delta)$ while maintaining an end-to-end $(\epsilon, \delta)$-DP guarantee by parallel composition.

To help practitioners choose $\rho$ a priori, the authors derive a sample-size threshold from the DP-SCO error bound requiring the mixing split to exceed both the statistical estimation term $4/\alpha^2$ and the privacy-noise term $2\sqrt{k\ln(1/\delta)}/(\epsilon \alpha)$. For $\epsilon \ge 1$, the statistical term dominates, making $\rho=0.1$ a reliable default for vision and example-level language tasks; in small-population user-level settings such as Enron (148 users total), increasing $\rho$ to 0.3 substantially lowers mixture variance and yields better overall utility despite leaving fewer users for fine-tuning.

### Loss & Training
- **Medical Image Classification**: ResNet-50 proxies (4 epochs on CheXpert, 10 epochs on MIMIC-CXR); DP-MixMin uses clipping norm $C=13.0$, batch size 1000, and $\rho=0.1$. The downstream model is a randomly initialized ResNet-18 pretrained with binary cross-entropy against the mixture-weighted target $\sum_{c=1}^{14} \lambda_c y_c$, then DP-SGD fine-tuned for 36,000 steps with $C=2.0$ and learning rate $10^{-4}$.
- **Language Modeling**: 16 domains from The Common Pile ($\ge$10GB each) with one GPT-2 Small (124M) proxy trained for ~45M tokens per domain. Downstream GPT-2 Medium (355M) models are pretrained from scratch for $7.1\times 10^9$ tokens on the learned mixture, then DP fine-tuned on the last two layers and output head due to GPU memory limits. Enron uses user-level DP (effective batch size 100 users, $G_{\text{ULS}}=15$, fine-tuning $C=0.5$, 25M tokens); OpenWebMath uses example-level DP (batch size 500, 50M tokens). All runs use Opacus privacy accounting at $\delta=10^{-5}$ for $\epsilon \in \{1, 2, 5\}$.

## Key Experimental Results

### Main Results
Across medical X-ray transfer (CheXpert / MIMIC-CXR $\rightarrow$ NIH ChestX-ray14 across all 14 binary disease tasks, Macro AUC) and language modeling (The Common Pile $\rightarrow$ Enron under user-level DP and OpenWebMath under example-level DP, test perplexity), DP-MixMin consistently outperforms random initialization, uniform pretraining, and non-private random search at every privacy budget.

| Task / Dataset | Metric | Privacy Budget $\epsilon$ | DP-MixMin (Ours) | Uniform | Random Search (Non-private) | Gain vs. Uniform |
|---|---|---|---|---|---|---|
| CheXpert $\rightarrow$ NIH (14 tasks) | Macro AUC ($\uparrow$) | 1 | **0.707** | 0.670 | 0.667 | +0.037 |
| CheXpert $\rightarrow$ NIH (14 tasks) | Macro AUC ($\uparrow$) | 2 | **0.719** | 0.687 | 0.684 | +0.032 |
| CheXpert $\rightarrow$ NIH (14 tasks) | Macro AUC ($\uparrow$) | 5 | **0.729** | 0.701 | 0.698 | +0.029 |
| MIMIC-CXR $\rightarrow$ NIH (14 tasks) | Macro AUC ($\uparrow$) | 1 | **0.712** | 0.679 | 0.670 | +0.033 |
| MIMIC-CXR $\rightarrow$ NIH (14 tasks) | Macro AUC ($\uparrow$) | 2 | **0.724** | 0.696 | 0.683 | +0.028 |
| MIMIC-CXR $\rightarrow$ NIH (14 tasks) | Macro AUC ($\uparrow$) | 5 | **0.730** | 0.706 | 0.703 | +0.024 |
| Common Pile $\rightarrow$ Enron ($\rho=0.3$) | Test PPL ($\downarrow$) | 1 | **16.78** | 19.88 | 20.46 | -15.6% |
| Common Pile $\rightarrow$ Enron ($\rho=0.3$) | Test PPL ($\downarrow$) | 2 | **16.44** | 19.18 | 19.72 | -14.3% |
| Common Pile $\rightarrow$ Enron ($\rho=0.3$) | Test PPL ($\downarrow$) | 5 | **15.71** | 18.24 | 18.72 | -13.9% |
| Common Pile $\rightarrow$ OpenWebMath ($\rho=0.1$) | Test PPL ($\downarrow$) | 1 | **12.22** | 14.05 | — | -13.0% |

### Ablation Study
The table below summarizes the effect of mixing split ratio $\rho$ on Enron, the gap between DP-MixMin and its non-private upper bound (which pays no privacy cost for mixing and reuses all data for fine-tuning), proxy training budget sensitivity, and sequential vs. parallel composition (all at $\epsilon=1, \delta=10^{-5}$).

| Ablation / Config | Task & Metric | Result | Note |
|---|---|---|---|
| Mixing split $\rho=0.1$ | Enron Test PPL ($\downarrow$) | 17.97 $\pm$ 2.72 | 12 users for mixing; higher variance but beats Uniform (19.88) |
| Mixing split $\rho=0.2$ | Enron Test PPL ($\downarrow$) | 17.52 $\pm$ 1.55 | 24 users; both mean perplexity and cross-seed std drop |
| Mixing split $\rho=0.3$ | Enron Test PPL ($\downarrow$) | **16.78 $\pm$ 0.55** | 35 users; lowest perplexity and tightest variance |
| DP-MixMin vs. Non-private MixMin | CheXpert $\rightarrow$ NIH Macro AUC | 0.711 vs. 0.712 | Within 0.001 of non-private upper bound; weight cosine sim 0.97 |
| DP-MixMin vs. Non-private MixMin | MIMIC-CXR $\rightarrow$ NIH Macro AUC | 0.717 vs. 0.723 | Within 0.006 of non-private upper bound; weight cosine sim 0.93 |
| Proxy epochs $E \in \{1, 2, 4, 6\}$ | NIH Atelectasis AUC ($\uparrow$) | 0.744 / 0.745 / 0.742 / 0.749 | Insensitive to proxy budget; all well above Uniform (0.707) |
| Sequential vs. Parallel composition | NIH Atelectasis AUC ($\uparrow$) | 0.740 vs. 0.747 | Comparable performance; both close to non-private (0.746) |

### Key Findings
- **Gains widen under tighter privacy budgets**: Relative to uniform pretraining, DP-MixMin's advantage grows as $\epsilon$ decreases—from +0.029 at $\epsilon=5$ to +0.037 at $\epsilon=1$ on CheXpert $\rightarrow$ NIH, and from 13.9% to 15.6% perplexity reduction on Enron. On NIH Cardiomegaly at $\epsilon=1$, DP-MixMin achieves a +22.8% relative AUC gain over uniform pretraining (0.872 vs. 0.710).
- **Strong transfer on rare and unmatched classes**: Even on Group B NIH diseases that are rare or lack a direct CheXpert/MIMIC label match (e.g., Hernia at 0.20% prevalence, Fibrosis at 1.50%), DP-MixMin still delivers +0.034 (CheXpert) and +0.037 (MIMIC-CXR) average AUC gains at $\epsilon=1$.
- **Empirical confirmation of $O(\sqrt{k})$ scaling and privacy auditing**: Scaling $k$ from 2 to 1000 ImageNet-1k classes on CIFAR-100 yields a log-log excess-error slope of 0.49 (matching $\sqrt{k}$). Canary-based privacy audits across all 14 NIH tasks measure $\epsilon_{\text{LB}} \le 0.131 \ll 1$ under DP, while removing noise reveals $\epsilon_{\text{LB}}$ up to 5.60, confirming both genuine leakage risk and effective privatization.

## Highlights & Insights
- **Low-dimensional convex reduction for high-dimensional private pretraining**: Rather than searching over full model pretraining runs under DP, compressing private learning into a $k$-dimensional linear simplex objective preserves high signal-to-noise ratio and reduces worst-case privacy scaling from $\Omega(k)$ to $O(\sqrt{k})$.
- **Better public pretraining beats extra private fine-tuning data**: Parallel composition demonstrates empirically that diverting 10%–30% of sensitive data to learn a tailored public pretraining mixture consistently outperforms using 100% of sensitive data to fine-tune a uniformly pretrained model.
- **Amortized multi-output proxies**: Concatenating label spaces across $k$ shared-input classification sources into a single multi-output proxy slashes training and storage costs without sacrificing Bayes-optimal equivalence, a trick directly transferable to multi-task healthcare, recommendation, and vision attribute transfer.

## Limitations & Future Work
- **No-covariate-shift assumption**: The simplified MixMin reduction assumes public sources share the same input distribution $d_i(x)=d_j(x)$. As noted by the authors, tabular or heterogeneous-feature sources violate this assumption and require extending the framework to joint input-output distribution matching.
- **Per-task pretraining cost and partial LLM fine-tuning**: Once a mixture is learned, the downstream model must still be pretrained from scratch on that mixture (the paper's vision and language suites consumed ~20,000 and ~5,000 L40 GPU-hours respectively). In addition, GPU memory constraints restricted GPT-2 Medium DP fine-tuning to the last two layers and output head, leaving full-parameter DP fine-tuning interactions unexplored.
- **Room for tighter simplex optimization**: Replacing DP entropic mirror descent with DP Frank-Wolfe could further improve dimension dependence on generalized linear simplex losses as suggested by prior DP-SCO theory.

## Related Work & Insights
- **vs MixMin (Thudi et al., 2025)**: MixMin introduced the convex reduction for data mixing in the non-private setting; DP-MixMin privatizes the full pipeline for both example-level and user-level DP, establishes asymptotic superiority over private hyperparameter search, and validates privacy via canary auditing.
- **vs GSD (Gu et al., 2025)**: GSD selects a single public dataset using gradient subspace distance on randomly labeled examples, which collapses to zero distance whenever candidate sources share the same input space and lacks end-to-end private evaluation; DP-MixMin leverages label distributions and learns continuous mixtures over all sources.
- **vs Selective Pre-training (Yu et al., 2024)**: Filtering examples within a single public corpus using a DP domain classifier loses its gain over unfiltered pretraining at GPT-2 Medium (355M) scale, whereas DP-MixMin operates at the multi-source mixture level and sustains 13%–16% perplexity reductions at GPT-2 Medium scale.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First end-to-end differentially private multi-source public data mixing pipeline, cleanly combining convex reduction with parallel composition.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across medical imaging and language modeling, covering example-level and user-level DP, $O(\sqrt{k})$ scaling, proxy robustness, and canary privacy audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical motivation, explicit algorithms, a-priori $\rho$ selection guidelines, and thorough empirical analysis.
- Value: ⭐⭐⭐⭐☆ High practical impact for privacy-sensitive domains like healthcare and enterprise text, tempered mainly by the need to re-pretrain per target mixture.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Differentially Private Synthetic Data from Sliced Chebyshev Moments](differentially_private_synthetic_data_from_sliced_chebyshev_moments.md)
- [\[ICLR 2027\] Tight End-to-End Accounting for Differentially Private Synthetic Data](tight_end-to-end_accounting_for_differentially_private_synthetic_data.md)
- [\[NeurIPS 2025\] On the Sample Complexity of Differentially Private Policy Optimization](../../NeurIPS2025/llm_safety/on_the_sample_complexity_of_differentially_private_policy_optimization.md)
- [\[ICLR 2026\] Secret-Protected Evolution for Differentially Private Synthetic Text Generation](../../ICLR2026/llm_safety/secret-protected_evolution_for_differentially_private_synthetic_text_generation.md)
- [\[NeurIPS 2026\] SynBench: A Benchmark for Differentially Private Text Generation](../../NeurIPS2026/llm_safety/synbench_a_benchmark_for_differentially_private_text_generation.md)

</div>

<!-- RELATED:END -->

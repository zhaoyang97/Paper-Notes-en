---
title: >-
  [Paper Note] FMMI: Flow Matching Mutual Information Estimation
distinctions: [Spotlight]
description: >-
  [NeurIPS2026][Self-Supervised Learning][Mutual Information] FMMI estimates mutual information from expected divergence of a learned velocity field without integrating individual trajectories. The paper extends the approach to multivariate O-information.
tags:
  - NeurIPS2026
  - Self-Supervised Learning
  - Mutual Information
  - Flow Matching
  - O-Information
date: 2026-10-26
content_hash: d803335280f13b47
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/self_supervised/fmmi_flow_matching_mutual_information_estimation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/self_supervised/fmmi_flow_matching_mutual_information_estimation/) for clean math rendering, diagrams, and cross-venue search.

# FMMI: Flow Matching Mutual Information Estimation

**Conference**: NeurIPS 2026  
**arXiv**: [2511.08552](https://arxiv.org/abs/2511.08552)  
**Code**: [https://github.com/pytorch-fmmi](https://github.com/pytorch-fmmi)  
**Area**: Self-Supervised Learning  
**Keywords**: Mutual Information Estimation, Flow Matching, Continuous Normalizing Flows, O-Information, High-Dimensional Statistical Dependence  
**Web**: [https://en.papernotes.org/NeurIPS2026/self_supervised/fmmi_flow_matching_mutual_information_estimation/](https://en.papernotes.org/NeurIPS2026/self_supervised/fmmi_flow_matching_mutual_information_estimation/)  

## TL;DR
FMMI learns a velocity field between the product of marginals and the joint distribution, then estimates mutual information from expected divergence without integrating individual ODE trajectories. A related estimator applies the same idea to multivariate O-information.

## Background & Motivation
Mutual Information (MI) serves as a foundational metric for quantifying non-linear statistical dependencies between random vectors, undergirding key machine learning paradigms such as self-supervised representation learning, feature selection, generalization bounds, and information bottleneck analyses. In practical data-driven workflows, the underlying joint distribution $\mathbb{P}_{X,Y}$ and the product of marginals $\mathbb{P}_X \otimes \mathbb{P}_Y$ are inaccessible, forcing practitioners to estimate MI from finite empirical samples. However, non-parametric estimators (such as $k$-NN, kernel density estimation, or random slicing) quickly succumb to the curse of dimensionality, while also exhibiting catastrophic saturation when faced with high true MI values or long-tailed heavy-tailed distributions.

Parametric neural estimators have consequently emerged as the dominant paradigm, broadly bifurcated into discriminative and generative families. Discriminative estimators (such as MINE, InfoNCE, and NWJ) train a neural classifier to predict the density ratio $\frac{\mathrm{d}\mathbb{P}_{X,Y}}{\mathrm{d}(\mathbb{P}_X \otimes \mathbb{P}_Y)}$. While structurally elegant, they essentially operate as generalized energy-based models (GEBMs) and suffer from severe density chasm issues: when dependencies are strong, the divergence between distributions causes gradient vanishing, bounded sample bounds, or severe variance collapse. Although infinitesimal classification schemes like DRE-$\infty$ attempt to smooth this transition, they impose brittle non-degeneracy requirements on local density ratio paths. Conversely, state-of-the-art generative estimators (such as diffusion-based MINDE or bridge-matching InfoBridge) circumvent density ratio estimation but incur exorbitant computational footprints: they reconstruct entire high-dimensional distributions from scratch starting from isotropic Gaussian priors, requiring hundreds of thousands of gradient steps and massive sample budgets.

The fundamental tension lies between discriminative models failing under extreme distribution mismatch and generative models wasting immense computational effort learning data distributions that are already empirically available at the margins. **Core idea: reframe mutual information estimation as a measure transport problem via flow matching, directly learning the velocity field that couples the product of marginals into the joint distribution, and computing mutual information as a simulation-free expected divergence without numerical ODE integration.**

## Method

### Overall Architecture
FMMI grounds mutual information estimation upon the difference of entropies (DoE) identity $I(X; Y) = h(X) + h(Y) - h(X, Y) = h(X) - h(X|Y)$ formulated via Continuous Normalizing Flows (CNFs). In a continuous dynamical system parameterized by velocity field $\partial x_t/\partial t = v(x_t, t)$, the instantaneous rate of change in log-density along the trajectory equals the negative divergence of the velocity field. Crucially, FMMI bypasses the costly numerical ODE integration of standard CNFs by deriving a simulation-free expectation identity: the differential entropy change over the unit interval equals the expected velocity divergence under uniform time sampling $T \sim \mathcal{U}[0, 1]$.

For bivariate mutual information, the framework introduces two complementary configurations: joint estimation (jFMMI), which transports $\mathbb{P}_X \otimes \mathbb{P}_Y$ to $\mathbb{P}_{X,Y}$ over full dimensional space $\mathcal{X} \times \mathcal{Y}$, and conditional estimation (cFMMI), which transports unconditional marginals $\mathbb{P}_X$ to conditional distributions $\mathbb{P}_{X|Y}$ in the lower-dimensional subspace $\mathcal{X}$. For multivariate systems, the paper generalizes this formulation to high-order O-information via a block matrix entropy decomposition, employing a novel multi-dimensional time amortization scheme (FMOI) that decouples synergy and redundancy using a single network evaluated across a 2D time plane.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Paired Data Samples<br/>(X, Y) ~ Joint P(X, Y)"] --> B["Data-Coupled Flow Matching<br/>In-batch index shuffling to form P(X)⊗P(Y)"]
    B --> C["Dual Operational Paradigms<br/>jFMMI (joint space) or cFMMI (conditional subspace)"]
    C --> D["Simulation-Free Expected Divergence<br/>Uniform time sampling + Hutchinson trace estimator div v"]
    D --> E["Multidimensional Time Amortization<br/>2D temporal grid for multi-variable O-Information"]
```

### Key Designs

**1. Data-Coupled Flow Matching: Converting density ratio classification into measure transport regression**
Conventional discriminative estimators frame mutual information estimation as a binary classification game between joint and marginal samples, which encounters severe gradient saturation when high mutual information induces disjoint support. FMMI reformulates the estimation task into learning a continuous push-forward velocity field that transports the product of empirical marginals $\mathbb{P}_0 = \mathbb{P}_X \otimes \mathbb{P}_Y$ into the true joint distribution $\mathbb{P}_1 = \mathbb{P}_{X,Y}$. By defining an affine conditional optimal transport path $Z_t = (1-t)Z_0 + tZ_1$ with analytical target velocity $v(Z_t, t | Z_1) = Z_1 - Z_0$, the network is trained via standard mean-squared error regression $\mathbb{E}_{T \sim \mathcal{U}[0,1]} \|\hat{v}(Z_T, T) - (Z_1 - Z_0)\|_2^2$. This eliminates adversarial min-max games, avoids intractable partition functions, and tracks sample trajectories smoothly without suffering from the density chasm.

**2. Simulation-Free Expected Divergence: Trace estimation without coordinate-wise differentiation**
Evaluating Jacobian determinants in standard continuous normalizing flows typically mandates integrating ODE trajectories numerically across time, introducing severe computational bottlenecks. FMMI overcomes this limitation via Lemma 4.1, proving that the change in differential entropy between endpoints matches the expectation of velocity divergence under uniform time sampling:
$$h(X_1) - h(X_0) = \mathbb{E}_{T \sim \mathcal{U}[0, 1], X_T \sim \mathbb{P}_{X_T}} [\mathrm{div}\, v(X_T, T)]$$
This identity unlocks completely simulation-free evaluation directly from sampled states. Furthermore, to eliminate the $O(d)$ backpropagation passes required by naive divergence calculations in $d$-dimensional space, the method incorporates the Hutchinson stochastic trace estimator: drawing random Gaussian vectors $a \sim \mathcal{N}(0, I)$ converts divergence computation into a single vector-Jacobian product $\mathrm{div}\, v(x, t) = \mathbb{E}_a [a^\top \frac{\partial v}{\partial x} a]$, using one vector–Jacobian product per probe, whose cost still depends on network size and dimension. The trace estimate is unbiased for a fixed velocity field; this does not make the learned mutual-information estimate unbiased.

**3. Dual Joint and Conditional Paradigms: In-batch permutation and dimension reduction**
To accommodate varied data geometries, FMMI formulates both joint (jFMMI) and conditional (cFMMI) variants. In practice, independent marginal samples require no external samplers; they are constructed in GPU memory simply by permuting sample indices independently within each mini-batch. When dealing with high-dimensional random vectors where $\dim(\mathcal{X}) + \dim(\mathcal{Y})$ poses high variance, the conditional formulation cFMMI maps $\mathbb{P}_X$ to $\mathbb{P}_{X|Y=y}$ directly in the lower $d_X$-dimensional space, with $y$ concatenated as conditional context. Corollary 4.3 controls the expected-divergence error in terms of mean-square velocity error for smooth, compactly supported path densities with Lipschitz log densities. Theorem 4.4 adds regularity and sampling assumptions for its convergence bound.

**4. Multidimensional Time Amortization: Unifying synergy and redundancy in high-order O-information**
Pairwise mutual information is structurally incapable of disentangling synergy from redundancy in complex multivariate systems. High-order O-information $\Omega(X) = \mathcal{T}(X) - \mathcal{D}(X)$ quantifies these interactions by contrasting total correlation with dual total correlation, but traditionally requires training $2d$ distinct conditional neural models. The authors establish that for a matrix $M$ populated with i.i.d. draws of $X$, the joint entropy of diagonal entries and conditional entropy of off-diagonal entries exactly reconstitute $\mathcal{T}(X)$ and $\mathcal{D}(X)$. FMOI operationalizes this insight by parameterizing a single velocity field over a two-dimensional time vector $t = (t_1, t_2) \in [0, 1]^2$: setting $t=(0,0)$ anchors the empirical joint $\mathbb{P}_X$, $t=(1,0)$ reaches the fully factorized marginals $\prod_{i=1}^d \mathbb{P}_{X_i}$, and $t=(0,1)$ reaches the fully conditional product $\prod_{i=1}^d \mathbb{P}_{X_i | X_{\setminus i}}$. This shares one network across the two entropy differences, with two forward passes per batch. Their difference describes the balance of redundancy and synergy; it does not estimate each separately.

### A Worked Example
Consider evaluating the mutual information between two 64-dimensional vectors $X$ and $Y$ across a mini-batch of size $B=1024$ using cFMMI:
1. **Batch Preparation**: Given paired batch $\{(x^{(i)}, y^{(i)})\}_{i=1}^B$, define target endpoints $X_1^{(i)} = x^{(i)}$. Generate source endpoints $X_0^{(i)} = x^{(\pi(i))}$ by randomly permuting sample indices $\pi \in \mathcal{S}_B$, while keeping condition vectors $y^{(i)}$ fixed.
2. **Trajectory Sampling**: Sample scalar time steps $t^{(i)} \sim \mathcal{U}[0, 1]$ and form interpolated points $X_t^{(i)} = (1 - t^{(i)}) X_0^{(i)} + t^{(i)} X_1^{(i)}$. Set ground-truth conditional target velocities to $v^{*(i)} = X_1^{(i)} - X_0^{(i)}$.
3. **Velocity Matching**: Forward interpolated coordinates $X_t^{(i)}$, condition vectors $y^{(i)}$, and time $t^{(i)}$ through a 2-layer MLP (512 hidden units), predicting $\hat{v}(X_t^{(i)}, y^{(i)}, t^{(i)})$. Compute mean-squared error against $v^{*(i)}$ and backpropagate using AdamW.
4. **Simulation-Free Inference**: Once converged, draw evaluation points $X_t$, sample probe vectors $a \sim \mathcal{N}(0, I_{64})$, and compute $a^\top \nabla_X [\hat{v}(X_t, y, t)^\top a]$ via automatic differentiation. Averaging across the evaluation batch and negating the mean directly yields the estimated mutual information $I(X; Y)$ in nats, without integrating an ODE. Accuracy still depends on the learned velocity field and sampling.

### Loss & Training
FMMI minimizes the mean squared regression loss of flow matching:
$$\mathcal{L}_{\mathrm{FM}}(\hat{v}) = \mathbb{E}_{T \sim \mathcal{U}[0, 1], (Z_0, Z_1) \sim \mathbb{P}_0 \otimes \mathbb{P}_1} \left[ \left\| \hat{v}(Z_T, T) - (Z_1 - Z_0) \right\|_2^2 \right]$$
FMOI uses a two-dimensional time coordinate to distinguish two transport paths within one network. In §7, the MI experiments use a two-layer MLP with width 512, while the O-information experiments use width 128. The reported setup uses AdamW at learning rate $10^{-3}$ for $10^4$ gradient updates. Sample counts and how estimates are summarized vary by experiment.

## Key Experimental Results

### Main Results
The authors evaluated FMMI on the comprehensive `mutinfo` benchmark against state-of-the-art discriminative (InfoNCE, MINE) and diffusion/bridge generative estimators (MINDE-C, InfoBridge). Test beds include Correlated Normal (Corr. $\mathcal{N}$), Half-cube Correlated Normal (H.-C. Corr. $\mathcal{N}$), Correlated Uniform (Corr. U), and Smoothed Uniform (Sm. U) distributions, scaling dimensionality up to 160 and true mutual information up to 80 nats.

Section 7.1 uses $10^5$ training samples, $10^4$ test samples, and $10^4$ gradient updates for FMMI. Figure 3 adopts baseline results from Kholkin et al. The authors report that cFMMI tracks the benchmark ground truth more closely than MINDE and InfoBridge using about one twentieth as many gradient steps. Update counts are not wall-clock timings, and the plots do not establish unbiasedness or rule out saturation outside the tested range.

### Ablation Study & High-Order Synthetic Tests
To assess the amortized multivariate estimator FMOI under severe sample scarcity, synthetic Gaussian tests were conducted across dimensions $d \in \{3, 4, 5, 6, 8\}$ with random covariance matrices sampled from the Wishart distribution $\Sigma = A^\top A$ ($20$ independent runs per dimension). The sample budget was constrained to only $10^3$ training points, despite effective dimensionalities scaling to $d^2 = 64$:

| Dimension | Mean absolute ground truth | Mean absolute error | Ratio of means (error / ground truth) | Mean per-run relative error |
|---|---|---|---|---|
| 3 | 0.34 nats | 0.05 nats | 15% | 29% |
| 4 | 0.77 nats | 0.08 nats | 10% | 15% |
| 5 | 1.09 nats | 0.14 nats | 13% | 15% |
| 6 | 1.35 nats | 0.09 nats | 7% | 10% |
| 8 | 2.47 nats | 0.45 nats | 18% | 18% |

For the HCP fMRI data, the authors repeat the train/test split of 581 samples across 10 runs. Figure 4 summarizes each run’s median test estimate over the final 100 training epochs. Estimates are generally near zero for settings with fewer selected regions and positive for settings with more, suggesting redundancy dominates under this statistic. Near-zero O-information can also reflect cancellation between redundancy and synergy; it does not establish independence or a causal mechanism.

### Key Findings
- **The MI comparison is limited to the tested range**: The authors report close tracking for cFMMI in Figure 3 without averaging over the final epochs. That is not a general claim about training; the fMRI experiment separately reports medians over the final 100 epochs.
- **18% is an average error, not a bound**: Table 1 reports 18% for both relative error summaries with eight variables. With three variables, the mean of per-run relative errors is 29%, but the ratio of mean absolute error to mean absolute ground truth is 15%.

## Highlights & Insights
- **Conceptual Unification**: Bypasses the dilemma between unstable density ratio estimation and wasteful generative density modeling by viewing mutual information estimation as a direct transport problem between known empirical distributions.
- **Simulation-Free Inference**: Connecting continuous normalizing flows to expected divergence removes the primary computational drawback of continuous flows—numerical ODE integration at inference time.
- **Generalizable Temporal Amortization**: Structuring multidimensional time variables $t \in [0, 1]^k$ enables a single network to bridge multiple arbitrary marginal combinations, opening a path toward estimating complex information quantities like Transfer Entropy.

## Limitations & Future Work
- **Compute and sample costs remain**: Avoiding trajectory integration does not eliminate the cost of fitting a velocity field, sampling evaluation points, or differentiating the network.
- **Lipschitz Regularity Assumptions**: Theoretical error bounds rely on finite Lipschitz bounds of the underlying score function, which may loosen on datasets with highly singular or disconnected supports.
- **Future Directions**: Integrating FMMI directly as a drop-in replacement for InfoNCE in self-supervised representation learning and multi-view contrastive pretraining.

## Related Work & Insights
- **Compared with MINDE / InfoBridge**: FMMI learns velocity fields between data distributions. Figure 3 compares estimator performance and training-step budgets on a specific benchmark, not runtime on matched hardware.
- **vs DRE-$\infty$**: DRE-$\infty$ requires non-degenerate local density ratios along interpolation paths; FMMI models continuous velocity vectors directly, bypassing potential ratio singularities.
- **vs RFMI**: RFMI uses flow matching but still relies on standard Gaussian priors requiring separate models; FMMI maps marginals directly to joints within a unified architecture.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates mutual information and high-order O-information estimation as simulation-free flow matching between empirical distributions.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive synthetic validation across 160 dimensions and 80 nats, alongside real-world neuroimaging HCP fMRI benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation, transparent physical intuition, and complete convergence proofs.
- Value: ⭐⭐⭐⭐⭐ Provides an accurate, scalable, and computationally efficient tool for high-dimensional dependency measurement and representation learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Contrastive Predictive Coding Done Right for Mutual Information Estimation](../../ICLR2026/self_supervised/contrastive_predictive_coding_done_right_for_mutual_information_estimation.md)
- [\[CVPR 2026\] Robust Spiking Neural Networks by Temporal Mutual Information](../../CVPR2026/self_supervised/robust_spiking_neural_networks_by_temporal_mutual_information.md)
- [\[NeurIPS 2026\] Efficient Dataset Distillation for Pre-Trained Self-Supervised Models via Statistical Flow Matching](https://en.papernotes.org/NeurIPS2026/self_supervised/efficient_dataset_distillation_for_pre-trained_self-supervised_models_via_statis/)
- [\[ICLR 2026\] Rethinking Unsupervised Cross-Modal Flow Estimation: Learning from Decoupled Optimization and Consistency Constraint](../../ICLR2026/self_supervised/rethinking_unsupervised_cross-modal_flow_estimation_learning_from_decoupled_opti.md)
- [\[CVPR 2026\] TeFlow: Enabling Multi-frame Supervision for Self-Supervised Feed-forward Scene Flow Estimation](../../CVPR2026/self_supervised/teflow_enabling_multi-frame_supervision_for_self-supervised_feed-forward_scene_f.md)

</div>

<!-- RELATED:END -->

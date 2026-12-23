---
title: >-
  [Paper Note] When and Why SignSGD Outperforms SGD: A Theoretical Study Based on $\ell_1$-norm Lower Bounds
description: >-
  [NeurIPS 2026][Optimization & Theory][SignSGD] Proves matched $\ell_1$-norm upper and lower bounds under $\ell_\infty$-smoothness and separable noise, demonstrating that SignSGD achieves up to a d-fold complexity gain over SGD under sparse noise and generalizing the framework to Muon.
tags:
  - NeurIPS 2026
  - Optimization & Theory
  - SignSGD
  - Stochastic Optimization
  - Muon Optimizer
date: 2026-10-30
content_hash: 7d6c5a2e8f1b4a90
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/when_and_why_signsgd_outperforms_sgd_a_theoretical_study_based_on_ell_1-norm_low/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/when_and_why_signsgd_outperforms_sgd_a_theoretical_study_based_on_ell_1-norm_low/) for clean math rendering, diagrams, and cross-venue search.

# When and Why SignSGD Outperforms SGD: A Theoretical Study Based on $\ell_1$-norm Lower Bounds

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06615](https://arxiv.org/abs/2605.06615)  
**OpenReview**: [https://openreview.net/forum?id=Up1I1hhYE6](https://openreview.net/forum?id=Up1I1hhYE6)  
**Code**: [https://github.com/Dingzhen230/SignSGD_Outperforms_SGD](https://github.com/Dingzhen230/SignSGD_Outperforms_SGD)  
**Area**: Optimization & Theory  
**Keywords**: SignSGD, stochastic optimization, complexity lower bounds, $\ell_1$-norm stationarity, sparse noise, Muon optimizer  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/when_and_why_signsgd_outperforms_sgd_a_theoretical_study_based_on_ell_1-norm_low/](https://en.papernotes.org/NeurIPS2026/optimization/when_and_why_signsgd_outperforms_sgd_a_theoretical_study_based_on_ell_1-norm_low/)  

## TL;DR
The paper circumvents the classical obstacle of SGD's minimax optimality in $\ell_2$ Euclidean geometry by establishing an $\ell_\infty$-smoothness and separable noise theoretical framework, proving that SignSGD achieves up to a $d$-fold dimension complexity speedup over SGD under sparse noise, and seamlessly extending this tight bound to the matrix Muon optimizer via SVD dynamical isomorphism.

## Background & Motivation
In large foundation model pretraining, sign-based optimization algorithms such as SignSGD and Muon (which computes matrix sign operations) have exhibited dramatic empirical advantages over classical stochastic gradient descent (SGD) and AdamW in convergence speed and training stability. Despite this empirical success, a rigorous theoretical explanation has long remained elusive. The central bottleneck stems from standard optimization theory being fundamentally tethered to $\ell_2$ Euclidean geometry: under standard $\ell_2$-smoothness and finite variance assumptions, finding an $\epsilon$-stationary point in $\ell_2$-norm requires at least $\Omega(\epsilon^{-4})$ stochastic gradient queries, a lower bound tightly matched by vanilla SGD. Consequently, in the conventional theoretical setting, SGD is already worst-case optimal, fundamentally precluding any provable complexity gains for sign-based methods.

However, sign-based optimizers perform coordinate-wise step truncation, where parameter updates move strictly along the boundaries of a hypercube. This behavior naturally aligns with $\ell_\infty$-geometry and coordinate-wise anisotropic gradient noise, rather than isotropic spherical $\ell_2$-geometry. Empirical observations in deep learning further indicate that gradient noise in modern large models is heavily imbalanced, where variance is concentrated in a tiny fraction of coordinates—a fine-grained structure that standard scalar variance bounds completely obscure.

To bridge this theory-practice gap, this paper fundamentally shifts the geometric perspective and stationarity criteria from canonical $\ell_2$-geometry to an $\ell_\infty$-geometry characterized by $\ell_\infty$-smoothness, coordinate-wise separable variance vectors, and $\ell_1$-norm gradient stationarity. **Core idea: construct an analytical framework tailored to signed updates based on $\ell_\infty$-geometry and separable noise, establish tight matching $\ell_1$-norm upper and lower bounds for SignSGD, rigorously prove its provable $d$-fold dimensional complexity speedup over SGD under sparse noise, and extend this framework to the matrix optimizer Muon via orthogonal invariance.**

## Method

### Overall Architecture
The paper formulates a four-stage theoretical framework to determine under what problem classes sign-based optimizers provably outperform SGD. First, it establishes the problem geometry tailored to sign descent ($\ell_\infty$-smoothness, separable coordinate noise $\bm{\sigma}$, and $\ell_1$-norm stationarity). Second, it derives matching upper and lower bounds $\Theta(\cdot)$ for SignSGD. Third, it constructs the corresponding lower bound for SGD under identical assumptions, quantitatively characterizing the complexity separation via a noise density metric $\phi(\bm{\sigma})$. Finally, via singular value decomposition (SVD) and orthogonal transformation invariance, it projects the vector analysis onto matrix optimization, proving matching bounds for Muon without dimension penalties.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Problem Setup & Geometric Reformulation<br/>ℓ∞-smoothness + separable noise vector σ + ℓ1 stationarity"] --> B["SignSGD Tight Convergence Analysis<br/>Derivation of matching upper and lower bounds Θ(·)"]
    B --> C["SGD Lower Bound in ℓ∞ Geometry<br/>Revealing dimensional penalty d and noise density ϕ(σ)"]
    C --> D["Complexity Separation & Provable Gains<br/>Identifying regimes where SignSGD achieves a d-fold speedup"]
    D --> E["SVD Dynamical Isomorphism & Matrix Extension<br/>Generalizing tight lower and upper bounds to Muon"]
```

### Key Designs

**1. Geometric Reformulation: Transitioning from $\ell_2$ Euclidean Space to $\ell_\infty$ Coordinate Smoothness and $\ell_1$ Stationarity**

Traditional optimization assumes $f$ is $\ell_2$-smooth: $|f(\mathbf{y}) - (f(\mathbf{x}) + \langle \nabla f(\mathbf{x}), \mathbf{y}-\mathbf{x} \rangle)| \le \frac{L_2}{2}\|\mathbf{y}-\mathbf{x}\|_2^2$, which presumes curvature unfolds uniformly across all directions, directly conflicting with SignSGD's fixed-step coordinate updates $\eta \text{sign}(\mathbf{g}_t)$. The paper adopts $\ell_\infty$-smoothness:
$$|f(\mathbf{y}) - (f(\mathbf{x}) + \langle \nabla f(\mathbf{x}), \mathbf{y}-\mathbf{x} \rangle)| \le \frac{L_\infty}{2}\|\mathbf{y}-\mathbf{x}\|_\infty^2$$
For $\mathbf{L}$-separable smooth objectives ($|D_f(\mathbf{x}, \mathbf{y})| \le \frac{1}{2}\|\mathbf{y}-\mathbf{x}\|_\mathbf{L}^2$), Lemma 1 establishes $L_\infty = \|\mathbf{L}\|_1$. Furthermore, a separable noise model bounds variance independently per coordinate: $\mathbb{E}[|\mathbf{g}_{t,i}^b - \nabla_i f(\mathbf{x}_t)|^2 \mid \mathcal{F}_{t-1}] \le \sigma_i^2$. Because steepest descent in $\ell_\infty$-norm is measured by the dual $\ell_1$-norm, stationarity is evaluated as $\min_t \|\nabla f(\mathbf{x}_t)\|_1 \le \epsilon$. Under total query budget $N = BT$, SignSGD achieves the upper bound:
$$\mathbb{E}\left[\frac{1}{T}\sum_{t=1}^T \|\nabla f(\mathbf{x}_t)\|_1\right] = \mathcal{O}\left(\sqrt{\frac{L_\infty \Delta}{N}} + \left(\frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{N}\right)^{\frac{1}{4}}\right)$$

**2. Tight Lower Bound Construction: 1D Adversarial Stall Oracle and Dimensional Lifting**

To verify the sharpness of the upper bound, the authors develop a resisting oracle proof technique. They construct a 1D hard objective maintaining constant slope $-2\epsilon$ over $N$ query points, coupled with a specialized bimodal stochastic noise oracle:
$$\mathbb{P}\left(g_t^b = 0 \mid x_t\right) = \frac{\sigma_i^2}{\sigma_i^2 + 4\epsilon^2}, \quad \mathbb{P}\left(g_t^b = \frac{\sigma_i^2 + 4\epsilon^2}{4\epsilon^2} p'(x_t) \mid x_t\right) = \frac{4\epsilon^2}{\sigma_i^2 + 4\epsilon^2}$$
This oracle remains strictly unbiased with exact variance $\sigma_i^2$, yet returns zero gradient with probability close to 1 when $\sigma_i^2 \gg \epsilon^2$. Because $\text{sign}(0)=0$, this forces SignSGD into an optimization stall, maximizing the iterations needed to escape the high-gradient plateau. By distributing global parameters $L_i \propto \sigma_i$ and $\Delta_i$ across coordinates adversarially, the proof establishes a tight lower bound matching the upper bound: $\Omega\left(\sqrt{\frac{L_\infty \Delta}{N}} + \left(\frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{N}\right)^{1/4}\right)$.

**3. Dimensional Separation: Noise Density Function $\phi(\bm{\sigma})$ and Sparse Acceleration**

To determine when and why SignSGD outperforms SGD, the authors prove an $\ell_1$-norm lower bound for SGD under identical $\ell_\infty$-smoothness: $\Omega\left(\sqrt{\frac{d L_\infty \Delta}{T}} + \left(\frac{d \|\bm{\sigma}\|_2^2 L_\infty \Delta}{T}\right)^{1/4}\right)$. By defining the noise vector density metric:
$$\phi(\bm{\sigma}) = \frac{\|\bm{\sigma}\|_1^2}{d \|\bm{\sigma}\|_2^2} \in \left[\frac{1}{d}, 1\right]$$
where $\phi(\bm{\sigma}) \approx 1/d$ signifies extreme coordinate sparsity and $\phi(\bm{\sigma})=1$ indicates uniform variance, the total queries required to locate an $\ell_1$ $\epsilon$-stationary point become $\Theta\left(\frac{L_\infty \Delta}{\epsilon^2} + \frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{\epsilon^4}\right)$ for SignSGD, versus $\Omega\left(\frac{d L_\infty \Delta}{\epsilon^2} + \frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{\phi(\bm{\sigma}) \epsilon^4}\right)$ for SGD. SignSGD eliminates the explicit dimensional factor $d$ in the deterministic term, and reduces the stochastic term by a factor of $d$ when gradient noise is sparse ($\phi(\bm{\sigma}) \to 1/d$).

**4. Matrix Domain Generalization: SVD Dynamical Isomorphism for Muon**

Modern architectures operate heavily on weight matrices. The Muon optimizer generalizes sign updates to matrices via singular value decomposition: $\text{msgn}(\mathbf{G}) = \mathbf{U}\mathbf{V}^\top$. The authors extend the framework to spectral-norm smoothness ($L_*$-smoothness) and nuclear-norm stationarity $\|\nabla F(\mathbf{W})\|_*$. By constructing a matrix hard instance $F(\mathbf{W}) = \sum_{i=1}^m f_i((\mathbf{Q}\mathbf{W}\mathbf{P}^\top)_{ii})$ with orthogonal matrices $\mathbf{Q}, \mathbf{P}$, and setting the stochastic oracle to $\mathbf{G}_t = \mathbf{Q}^\top \text{diag}(\mathbf{g}_t) \mathbf{P}$, the thin SVD factorizes directly:
$$\mathbf{W}_{t+1} = \mathbf{W}_t - \eta \mathbf{Q}^\top \text{diag}(\text{sign}(\mathbf{g}_t)) \mathbf{P} \implies \mathbf{x}_{t+1} = \mathbf{x}_t - \eta \text{sign}(\mathbf{g}_t)$$
Because orthogonal transformations preserve singular values, the gradient nuclear norm $\|\nabla F(\mathbf{W}_t)\|_*$ equals the vector $\ell_1$-norm $\|\nabla f(\mathbf{x}_t)\|_1$, and $\|\bm{\Sigma}\|_* = \|\bm{\sigma}\|_1$. This yields the first dimension-free matching lower bound for Muon: $\Theta\left(\sqrt{\frac{L_* \Delta}{N}} + \left(\frac{\|\bm{\Sigma}\|_*^2 L_* \Delta}{N}\right)^{1/4}\right)$.

## Key Experimental Results

### Main Results
The following table summarizes the theoretical query complexity bounds for finding an $\epsilon$-stationary point under $\ell_\infty$ / spectral geometry:

| Algorithm / Metric | Stationarity Criterion | Deterministic Complexity ($\sigma=0$) | Stochastic Complexity ($\sigma > 0$) | Explicit Dimension Factor $d$ |
|---|---|---|---|---|
| **SignSGD (Upper Bound)** | $\mathbb{E}[\|\nabla f(\mathbf{x})\|_1] \le \epsilon$ | $\mathcal{O}\left(\frac{L_\infty \Delta}{\epsilon^2}\right)$ | $\mathcal{O}\left(\frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{\epsilon^4}\right)$ | **Dimension-free bound** |
| **SignSGD (Lower Bound)** | $\mathbb{E}[\|\nabla f(\mathbf{x})\|_1] \le \epsilon$ | $\Omega\left(\frac{L_\infty \Delta}{\epsilon^2}\right)$ | $\Omega\left(\frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{\epsilon^4}\right)$ | **Tight matching bound** |
| **SGD (Lower Bound)** | $\mathbb{E}[\|\nabla f(\mathbf{x})\|_1] \le \epsilon$ | $\Omega\left(\frac{d L_\infty \Delta}{\epsilon^2}\right)$ | $\Omega\left(\frac{\|\bm{\sigma}\|_1^2 L_\infty \Delta}{\phi(\bm{\sigma}) \epsilon^4}\right)$ | **Incurs $d$-fold penalty under sparse noise** |
| **Muon (Matrix Extension)** | $\mathbb{E}[\|\nabla F(\mathbf{W})\|_*] \le \epsilon$ | $\Theta\left(\frac{L_* \Delta}{\epsilon^2}\right)$ | $\Theta\left(\frac{\|\bm{\Sigma}\|_*^2 L_* \Delta}{\epsilon^4}\right)$ | **Free of $\min\{m,n\}$ dimension penalty** |

### Ablation Study
The empirical study evaluates synthetic quadratic objectives with extreme anisotropic curvatures and noise distributions, as well as real-world vision and language model training trajectories:

| Experiment / Setting | Curvature / Noise Configuration | Noise Density $\phi(\bm{\sigma})$ | SGD Optimization Dynamics | SignSGD Optimization Dynamics |
|---|---|---|---|---|
| **Deterministic Quadratic** | $d=5000, L_1=1000, L_{i>1}=1$ | N/A (zero noise) | Learning rate constrained by $L_1$; convergence stalls | Uniform coordinate steps; rapid convergence |
| **Sparse Noise Quadratic** | $d=100, \mathcal{N}(0, 100^2)$ in coordinate 1 | Extreme sparsity $\phi \approx 0.01$ | Severe gradient oscillations; fails to converge | Invariant to gradient magnitudes; converges steadily |
| **ResNet-20 (CIFAR-10)** | 160 epochs, 4x Pro 6000 DDP | Homogenizes rapidly to $\phi \approx 0.70$ | Steady progress; comparable to SignSGD | Parity with SGD (noise is isotropic Gaussian) |
| **nanoGPT-124M (C4)** | 10k steps, batch 512, seq 512 | Drops from $\phi \approx 0.30$ to $\phi \to 0.03$ | Rapid early drop followed by immediate plateau | Sustained fast loss drop; decisively lower validation loss |

### Key Findings
- **Noise distributions differ fundamentally across neural architectures**: In CNNs (ResNet-20), gradient noise density $\phi(\bm{\sigma})$ quickly stabilizes around $0.70$ (approximating theoretical isotropic Gaussian noise $2/\pi \approx 0.637$), explaining why SignSGD and SGD exhibit comparable empirical performance on vision tasks. In contrast, during LLM pretraining (nanoGPT-124M), $\phi(\bm{\sigma})$ plummets towards extreme sparsity ($\phi \to 0.03$), concentrating variance into very few coordinates.
- **Sign updates provide intrinsic immunity against variance heterogeneity**: Under extreme noise sparsity ($\phi \to 1/d$), SGD updates scaled by gradient magnitudes are destabilized by outlier coordinate variances, whereas SignSGD updates rely purely on sign direction, effectively suppressing variance shocks and realizing the theoretical $d$-fold speedup.

## Highlights & Insights
- **Geometric Reframing of Optimizer Benchmarks**: Challenges the dogma that SGD is universally minimax optimal by showing that the $\ell_2$ framework is artificially biased toward SGD; adopting $\ell_\infty$ geometry and $\ell_1$ stationarity naturally captures coordinate-wise update dynamics.
- **Bimodal Stall Oracle Technique**: The construction of an adversarial noise oracle with mass concentrated at zero establishes a rigorous way to derive lower bounds for discontinuous, non-smooth sign operators.
- **Dynamical Isomorphism between Vectors and Matrices**: Leverages orthogonal invariance in SVD to reduce matrix Muon updates directly to coordinate SignSGD updates, delivering the first dimension-free lower bound for Muon.

## Limitations & Future Work
- **Strict Dependence on $\text{sign}(0)=0$**: The stall mechanism in the lower bound construction relies on zero gradient remaining zero; practical implementations that break ties randomly or use momentum buffers (e.g., Lion, MuonLight) require smoother lower bound constructions.
- **Omission of Momentum and Adaptive Stepsizes**: The analysis focuses on constant step-size SignSGD without momentum; extending the dimensional separation to momentum-accelerated or variance-reduced sign methods remains an open theoretical direction.

## Related Work & Insights
- **vs SGD (Arjevani et al., 2023; Robbins & Monro, 1951)**: Standard $\ell_2$ theory proves SGD is unimprovable; this work shifts to $\ell_\infty$-smoothness and proves SignSGD strictly improves complexity by a factor of $d$ under sparse noise.
- **vs Vector Sign Optimizers (Bernstein et al., 2018, 2019; Yu et al., 2026b)**: Prior works focused primarily on communication compression or heavy-tailed upper bounds; this work provides the first matching minimax lower bounds.
- **vs Matrix Optimizers (Jordan et al., 2024; Shen et al., 2025)**: Previous Muon analyses suffered from explicit matrix dimension factors like $\min\{m,n\}$; this work proves that SVD preserves optimal dimensional scaling without dimension penalties.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Overcomes the classical $\ell_2$ barrier to prove the first dimension-dependent superiority of SignSGD over SGD.
- Experimental Thoroughness: ⭐⭐⭐⭐ Validated via controlled numerical simulations, distributed variance-tracking pipelines, and GPT-2 pretraining.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional mathematical clarity, rigorous proof constructions, and seamless narrative progression.
- Value: ⭐⭐⭐⭐⭐ Provides crucial theoretical justification for the modern shift toward sign-based and matrix-based optimizers in LLM pretraining.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Phases of Muon: When Muon Eclipses SignSGD](phases_of_muon_when_muon_eclipses_signsgd.md)
- [\[NeurIPS 2026\] Curvature-Dependent Lower Bounds for Frank–Wolfe](https://en.papernotes.org/NeurIPS2026/optimization/curvature_dependent_lower_bounds_for_frank_wolfe/)
- [\[ICLR 2026\] Scaling Laws of SignSGD in Linear Regression: When Does It Outperform SGD?](../../ICLR2026/optimization/scaling_laws_of_signsgd_in_linear_regression_when_does_it_outperform_sgd.md)
- [\[NeurIPS 2026\] Query Lower Bounds for Diffusion Sampling](https://en.papernotes.org/NeurIPS2026/optimization/query_lower_bounds_for_diffusion_sampling/)
- [\[NeurIPS 2026\] Predicting Plasticity in Deep Continual Learning: A Theoretical Perspective](https://en.papernotes.org/NeurIPS2026/optimization/predicting_plasticity_in_deep_continual_learning_a_theoretical_perspective/)

</div>

<!-- RELATED:END -->

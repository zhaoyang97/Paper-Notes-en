---
title: >-
  [Paper Note] Measure-to-measure Regression with Transformers
description: >-
  [NeurIPS 2026][Others][Measure-to-Measure Regression] Formalizes nonlinear measure-to-measure regression and proposes static pushforward transformers and dynamic Transformer Flow Matching (M2M-TFM) using mean-field self-attention.
tags:
  - NeurIPS 2026
  - Others
  - Measure-to-Measure Regression
  - Flow Matching
  - Transformers
date: 2026-10-30
content_hash: 7d18dcf1781066a3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/measure_to_measure_regression_with_transformers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/measure_to_measure_regression_with_transformers/) for clean math rendering, diagrams, and cross-venue search.

# Measure-to-measure Regression with Transformers

**Conference**: NeurIPS 2026  
**arXiv**: [2605.28075](https://arxiv.org/abs/2605.28075)  
**Area**: Learning Theory  
**Keywords**: Measure-to-Measure Regression, Flow Matching, Transformers, Mean-Field Dynamics, Single-Cell Perturbation Response  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/measure_to_measure_regression_with_transformers/](https://en.papernotes.org/NeurIPS2026/learning_theory/measure_to_measure_regression_with_transformers/)  

## TL;DR
This paper formalizes nonlinear measure-to-measure (M2M) regression and leverages the inherent mean-field and measure-dependent structure of transformers to introduce static pushforward maps and dynamic Transformer Flow Matching (M2M-TFM) operators for continuous distributional extrapolation.

## Background & Motivation
In modern data science and the natural sciences, fundamental statistical objects frequently appear as entire probability distributions of populations or interacting particles rather than independent individual vectors. Examples range from point clouds and bags of time series to high-throughput single-cell perturbation screens. In molecular and cell biology, cells under therapeutic or environmental stimuli do not evolve independently; rather, they communicate and adapt collectively through intricate cell-cell interactions. Predicting post-treatment cell states from pre-treatment control populations thus requires learning an unknown operator directly defined on probability measure spaces.

Traditional statistical regression paradigms assume independent and identically distributed samples and fail to account for collective, population-level dependencies. Earlier distribution regression formulations either relied on kernel mean embeddings or were restricted to settings where either the input or output was a Euclidean vector. Recent attempts based on optimal transport (OT) model regression as transport maps on the sample space, but they rely on restrictive linear operators or Markov kernel classes. Beyond computational scalability issues, these linear formulations face a fundamental expressivity roadblock: whenever two input measures have overlapping supports, their pushforward images under any Markov operator or transport map must also overlap.

To circumvent these fundamental barriers, the authors observe that multi-head self-attention naturally possesses permutation equivariance and a mean-field structure, operating intrinsically as a nonlinear operator parameterized by the input empirical measure. **Core idea: exploit the intrinsic empirical measure-dependence of transformers to parameterize nonlinear measure-to-measure operators, constructing both a static one-step pushforward map and a dynamic continuous-time Transformer Flow Matching (M2M-TFM) velocity field to achieve expressive and scalable distribution regression without external population encoders.**

## Method

### Overall Architecture
The measure-to-measure (M2M) regression framework operates on the space of probability measures $\mathcal{P}(\mathbb{R}^d)$. Given a training dataset of $n$ empirical measure pairs $\{(\mu_i, \nu_i)\}_{i=1}^n$, where $\mu_i = \frac{1}{N}\sum_{j=1}^N \delta_{x_{ij}}$ denotes the source measure and $\nu_i = \frac{1}{N}\sum_{j=1}^N \delta_{y_{ij}}$ denotes the target measure, the goal is to estimate an unknown nonlinear pushforward operator $\mathcal{T}^\star(\mu) = (f_\mu)_\# \mu$ that generalizes to unseen test measures $\mu_j$ to predict $\hat{\nu}_j$.

The paper develops two complementary paradigms: static M2M regression (M2M-Static), where a deep transformer directly acts as a single-step transport map $F_\mu^\theta$ optimized via differentiable distributional metrics (such as ED, MMD, or Wasserstein distances); and dynamic M2M regression (M2M-TFM), where a time-dependent transformer parameterizes the velocity field $\chi_t^\theta[\mu(t)](\cdot)$ in a measure-dependent continuity equation, reducing the infinite-dimensional distributional learning problem to tractable pointwise conditional flow matching.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input empirical measure particles<br/>X = {x_1, ..., x_N} ~ mu"] --> B["Spatial Fourier feature embedding<br/>128-dim sinusoidal features + projection"]
    B --> C{"Model Paradigm Choice"}
    C -->|Static one-step pushforward| D["Static Transformer Map<br/>Mean-field self-attention + differentiable loss"]
    C -->|Dynamic continuous evolution| E["Transformer Flow Matching M2M-TFM<br/>AdaLN time modulation + velocity regression"]
    D --> F["Single-step predicted measure<br/>nu_hat = (F_mu)# mu"]
    E --> G["Euler numerical ODE solver<br/>Integrate along velocity field t from 0 to 1"]
    G --> H["Dynamic target measure output<br/>nu_hat = (f_mu)# mu"]
```

### Key Designs

**1. Transformers as Mean-field Measure Operators: directly treating self-attention as a measure-dependent map**
Standard approaches to handling sets or distributions require auxiliary encoder architectures (such as DeepSets or Graph Convolutional Networks) to extract a single pooling embedding vector, which discards particle-level granular interactions and complicates joint optimization. In contrast, standard transformer encoders naturally exhibit permutation equivariance. For an empirical measure $\mu_N = \frac{1}{N}\sum_{j=1}^N \delta_{x_j}$ and any query particle $x$, the continuous formulation of single-head attention corresponds exactly to:
$$
\mathrm{Attn}(x; \mu) = \frac{V \int y \exp(\langle Qx, Ky \rangle) d\mu(y)}{\int \exp(\langle Qx, Ky \rangle) d\mu(y)}
$$
By stacking attention layers with pointwise feedforward networks, layer normalization, and residual connections, the entire transformer forms a discrete-time interacting particle system mathematically equivalent to an empirical measure-dependent map $F_\mu^\theta(\cdot): \mathbb{R}^d \to \mathbb{R}^d$. Deep transformers act as universal approximators for M2M operators without requiring secondary distribution encoders.

**2. Static Pushforward Optimization: single-step operator learning with differentiable geometric losses**
To recover the M2M operator directly in a single forward pass, the static formulation defines the operator as $\mathcal{T}(\mu_N) = (F_{\mu_N}^\theta)_\# \mu_N = \frac{1}{N}\sum_{i=1}^N \delta_{F_{\mu_N}^\theta(x_i)}$. Model parameters $\theta$ are trained using Adam by minimizing the expected distributional divergence over measure pairs:
$$
\mathcal{L}_{\text{M2M}}(\theta) = \frac{1}{n} \sum_{i=1}^n \mathbb{E}_{(x, y) \sim \gamma_i} [\mathbf{D}(F_{\mu_i}^\theta(x), y)]
$$
where $\mathbf{D}$ is an auto-differentiable distributional divergence, including Maximum Mean Discrepancy (MMD), Energy Distance (ED), Sinkhorn-approximated Wasserstein distances ($\mathcal{W}_1, \mathcal{W}_2$), or Mean Squared Error under optimal transport couplings (OTMSE). This architecture requires only a single function evaluation at inference, though high-dimensional distributional distance optimization exhibits non-negligible gradient variance.

**3. Dynamic Continuous-time Flow Matching M2M-TFM: reducing continuity equations to pointwise velocity regression**
To bypass the curse of dimensionality and high variance inherent in optimizing high-dimensional distributional metrics, the authors leverage Otto calculus on the 2-Wasserstein space $\mathcal{P}_2(\mathbb{R}^d)$, describing the distributional curve via the continuity equation $\partial_t \mu(t) + \nabla \cdot (\mu(t) \chi_t[\mu(t)]) = 0$. The velocity field $\chi_t^\theta[\mu(t)](\cdot)$ is parameterized by an AdaLN-Transformer modulated by sinusoidal time embeddings. For sampled OT couplings $(x, y) \sim \gamma_i$, defining a linear interpolation path $\phi_t(x, y) = (1-t)x + ty$ yields a constant analytical velocity $\frac{\partial}{\partial t}\phi_t(x, y) = y - x$. The training objective simplifies to a tractable pointwise mean squared error:
$$
\mathcal{L}_{\mathrm{TFM}}(\theta) = \frac{1}{n} \sum_{i=1}^n \mathbb{E}_{(x, y) \sim \gamma_i} \int_0^1 \left\| \chi_t^\theta[\mu_{i,t}](\phi_t(x,y)) - (y - x) \right\|^2 dt
$$
At test time, given an unseen source measure $\mu_j$, Euler integration of the ODE from $t=0$ to $t=1$ transports the particle population along the learned flow to synthesize the predicted measure $\hat{\nu}_j$.

### Loss & Training
Static models are trained using Adam with a learning rate of $1\times 10^{-4}$, employing the GeomLoss library for Sinkhorn approximations of Wasserstein divergences. Dynamic M2M-TFM pairs particles using mini-batch OT and samples integration times uniformly $t \sim \mathcal{U}[0, 1]$. Optimization uses a linear learning rate schedule decaying from an initial factor of 1.0 down to 0.01 across iterations, minimizing the MSE between model-predicted and target constant velocities.

## Key Experimental Results

### Main Results
The models were evaluated across three diverse benchmarks: (1) 2D synthetic multi-measure letter silhouettes recovering from forward diffusion and kernel-interaction corruptions (evaluated on held-out letters X/Y, numbers, shapes, and multi-object compositions); (2) high-dimensional McKean-Vlasov stochastic particle systems (Kuramoto, FitzHugh-Nagumo, and Mean-Field Atlas); (3) real-world colorectal cancer patient-derived organoid (PDO) mass-cytometry single-cell screens across 44 protein biomarkers evaluated on held-out patients (PDO-21, PDO-27, PDO-75).

The table below summarizes performance across the multi-measure synthetic corruptions (diffusion and kernel interaction average metrics) and patient-specific colorectal cancer treatment response prediction:

| Task / Benchmark | Metric | CFM (Baseline) | Meta-FM (Baseline) | M2M-ED (Ours Static) | M2M-W1 (Ours Static) | M2M-OTMSE (Ours Static) | M2M-TFM (Ours Dynamic) |
|---|---|---|---|---|---|---|---|
| Multi-measure - Diffusion | $\mathcal{W}_1 \downarrow$ | 0.2491 | 0.2306 | 0.2204 | 0.2092 | 0.1680 | **0.1300** |
| Multi-measure - Diffusion | $\text{ED} \downarrow$ | 0.0071 | 0.0082 | 0.0087 | 0.0085 | 0.0044 | **0.0023** |
| Multi-measure - Kernel | $\mathcal{W}_1 \downarrow$ | 0.2744 | 0.2292 | 0.2155 | 0.1663 | 0.1334 | **0.0780** |
| Multi-measure - Kernel | $\text{ED} \downarrow$ | 0.0128 | 0.0130 | 0.0106 | 0.0069 | 0.0053 | **0.0020** |
| Organoid Treatment Response | $\mathcal{W}_1 \downarrow$ | 4.4099 | 4.4358 | 4.5184 | **4.1005** | 4.2772 | 4.3526 |
| Organoid Treatment Response | $\text{ED} \downarrow$ | 0.4828 | 0.5160 | 0.5689 | 0.8270 | 1.0085 | **0.4715** |
| Organoid Treatment Response | $r^2 \uparrow$ | 0.8961 | 0.8986 | 0.8882 | 0.7660 | 0.7211 | **0.9029** |

### Ablation Study
On the 100-dimensional McKean-Vlasov dynamical system (Kuramoto model), the paper investigates baseline architectures alongside inference numerical integration steps for M2M-TFM:

| Model Configuration / Architecture | Kuramoto 100D $\mathcal{W}_1 \downarrow$ | Kuramoto 100D $\text{ED} \downarrow$ | Note / Analysis |
|---|---|---|---|
| CFM (non-measure dependent) | 11.312 | 6.978 | Ignores mean-field interactions, leading to severe error |
| MF-Transformer (finite derivative) | 13.657 | 21.019 | Finite-difference target is highly sensitive to time steps |
| NMKV (Neural McKean-Vlasov) | 9.978 | 14.130 | Designed for intra-measure rather than inter-measure regression |
| Meta-FM (dual-network optimization) | 7.303 | 6.231 | Conditions solely on $t=0$ and splits optimization budget |
| M2M-W1 (Static Transformer) | 3.684 | 4.786 | Competitive single-step map, bounded by high-dim OT loss |
| M2M-TFM (1 step/marginal) | 3.219 | 2.633 | Single Euler step already achieves high regression accuracy |
| M2M-TFM (10 steps/marginal) | 3.226 | 2.586 | Moderate refinement lowers energy distance |
| M2M-TFM (100 steps/marginal) | **3.229** | **2.584** | Full model yields smooth and robust dynamical trajectories |

### Key Findings
- **Dynamic flow matching decisively outperforms static distributional loss minimization**: Across synthetic objects and physical particle systems, M2M-TFM reduces transport errors by over 40% compared to static counterparts. Pointwise velocity regression evades the high sample variance of high-dimensional empirical divergence estimators.
- **Distributional dependence is indispensable in collective systems**: The non-measure-dependent CFM baseline degrades severely on 100D Kuramoto dynamics (11.312 $\mathcal{W}_1$ vs. 3.229 for M2M-TFM), confirming that collective interacting systems require explicit empirical measure conditioning.
- **Robust and balanced performance on real single-cell clinical screens**: In the 10-patient colorectal organoid screen, while static M2M-$\mathcal{W}_1$ peaks specifically on its optimization metric, it degrades on other distances; M2M-TFM delivers balanced, top-tier performance across both Energy Distance (0.4715) and correlation coefficient $r^2$ (0.9029).

## Highlights & Insights
- **Self-attention naturally realizes mean-field operators**: Reframes transformer self-attention as an empirical measure-dependent pushforward map, bridging theoretical mean-field analysis with scalable deep learning.
- **Unified architecture without auxiliary encoders**: Unlike Meta-FM, which requires separate graph neural networks and alternating updates, M2M-TFM allows a single transformer to jointly perceive the particle context and output velocity fields end-to-end.
- **Universal extrapolation across measure spaces**: The formulation seamlessly generalizes across variable particle counts and non-paired particle sets, establishing a versatile backbone for scientific distribution modeling.

## Limitations & Future Work
- **Linear interpolation path constraint**: The dynamic formulation currently relies on straight-line OT paths, which cannot model non-conservative phenomena such as cellular proliferation and apoptosis.
- **Absence of statistical finite-sample convergence guarantees**: While universal approximation is supported by literature, finite-sample generalization bounds for continuous velocity field learning in measure spaces remain unproven.
- **Unbalanced transport and giga-scale cellular atlases**: Future opportunities include integrating Wasserstein-Fisher-Rao metrics for mass-varying systems and validating scalability on giga-scale perturbation atlases such as Tahoe-100m.

## Related Work & Insights
- **vs Meta-FM (Atanackovic et al., 2025)**: Meta-FM uses a separate encoder network to condense distributions into single conditioning vectors with alternating optimization; M2M-TFM processes particles collectively through full-trajectory attention in a single unified transformer.
- **vs WFM (Haviv et al., 2025)**: WFM is an unsupervised distribution alignment method requiring meta-OT across unpaired measures; M2M-TFM solves supervised input-output regression and substantially outperforms WFM on paired extrapolation tasks.
- **vs CellOT (Bunne et al., 2023)**: CellOT fits static ICNN transport potentials on individual samples independently; M2M-TFM models collective multi-particle interactions driven by the source population state.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of mean-field transformer operators with continuous-time conditional flow matching for measure-to-measure regression.]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive validation across synthetic shape corruptions, high-dimensional McKean-Vlasov physical processes, and real clinical organoid screens.]
- Writing Quality: ⭐⭐⭐⭐⭐ [Mathematically rigorous and conceptually clear transition from measure continuity equations to practical deep algorithms.]
- Value: ⭐⭐⭐⭐⭐ [Offers a scalable foundation for biological perturbation screens, particle dynamics, and general distribution-to-distribution forecasting.]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] How Do Transformers Learn to Represent Symmetries?](https://en.papernotes.org/NeurIPS2026/learning_theory/how_do_transformers_learn_to_represent_symmetries/)
- [\[ICLR 2026\] Transformers as Measure-Theoretic Associative Memory: A Statistical Perspective and Minimax Optimality](../../ICLR2026/learning_theory/transformers_as_measure-theoretic_associative_memory_a_statistical_perspective_a.md)
- [\[NeurIPS 2026\] Fixed Universal Transformers](https://en.papernotes.org/NeurIPS2026/learning_theory/fixed_universal_transformers/)
- [\[NeurIPS 2026\] Latent Process Generator Matching](https://en.papernotes.org/NeurIPS2026/learning_theory/latent_process_generator_matching/)
- [\[NeurIPS 2026\] LLM Flow Processes for Text-Conditioned Regression](https://en.papernotes.org/NeurIPS2026/learning_theory/llm_flow_processes_for_text_conditioned_regression/)

</div>

<!-- RELATED:END -->

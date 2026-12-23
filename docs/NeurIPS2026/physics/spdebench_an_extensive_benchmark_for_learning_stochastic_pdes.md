---
title: >-
  [Paper Note] SPDEBench: An Extensive Benchmark for Learning Stochastic PDEs
description: >-
  [NeurIPS 2026][Physics & Scientific Computing][Stochastic PDEs] Addressing the lack of unified benchmarks and controlled simulations for stochastic partial differential equations (SPDEs), SPDEBench introduces a rigorous testbed across 1D–3D regular and singular SPDEs with exact renormalization schemes, 7 evaluation metrics, and a renormalization-aware operator baseline (NSPDE-S).
tags:
  - "NeurIPS 2026"
  - "Physics & Scientific Computing"
  - "Stochastic PDEs"
  - "Neural Operators"
  - "Singular SPDEs"
  - "Renormalization"
  - "Benchmarking"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/physics/spdebench_an_extensive_benchmark_for_learning_stochastic_pdes/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/physics/spdebench_an_extensive_benchmark_for_learning_stochastic_pdes/) for clean math rendering, diagrams, and cross-venue search.

# SPDEBench: An Extensive Benchmark for Learning Stochastic PDEs

**Conference**: NeurIPS 2026  
**arXiv**: [2505.18511](https://arxiv.org/abs/2505.18511)  
**Area**: Physics-Informed ML  
**Keywords**: Stochastic PDEs, Neural Operators, Singular SPDEs, Renormalization, Benchmarking  
**Web**: [https://en.papernotes.org/NeurIPS2026/physics/spdebench_an_extensive_benchmark_for_learning_stochastic_pdes/](https://en.papernotes.org/NeurIPS2026/physics/spdebench_an_extensive_benchmark_for_learning_stochastic_pdes/)  

## TL;DR
Addressing the lack of unified benchmarks and controlled simulations for stochastic partial differential equations (SPDEs), SPDEBench introduces a rigorous testbed across 1D–3D regular and singular SPDEs with exact renormalization schemes, 7 evaluation metrics, and a renormalization-aware operator baseline (NSPDE-S).

## Background & Motivation
Stochastic Partial Differential Equations (SPDEs) driven by spatio-temporal random noise serve as a foundational mathematical framework for describing complex multi-scale dynamical systems characterized by intrinsic stochasticity. From turbulent fluid flows and superconductor phase transitions to stochastic quantization in quantum field theory, SPDEs bridge microscopic random fluctuations and macroscopic physical phenomena. In recent years, scientific machine learning (SciML) surrogate models—particularly neural operators such as FNO and DeepONet—have achieved dramatic empirical success in accelerating deterministic PDE simulations. However, the systematic benchmarking and architectural exploration of neural operators for SPDEs have remained critically constrained.

The most acute bottleneck arises in the regime of "singular SPDEs" (such as dynamic $\Phi^4_2$, $\Phi^4_3$, and KPZ equations). Under rough driving noise (e.g., space-time white noise), solutions possess low or negative Hölder regularity, rendering nonlinear terms ill-defined in classical function spaces. Defining and numerically resolving their mild solutions necessitates delicate "renormalization" procedures stemming from Martin Hairer’s theory of regularity structures, where diverging counterterms are explicitly subtracted. Prior machine learning studies, however, frequently treated stochastic numerical discretization, noise spectral truncation, and renormalization constants as fixed, unexamined implementation artifacts. Furthermore, standard evaluations have relied almost exclusively on relative $L^2$ error, failing to gauge whether models preserve spatial derivatives (Sobolev norms) or capture the higher-order statistical and path-space distributions of stochastic trajectories.

To resolve these longstanding theoretical and empirical gaps, this paper establishes the first comprehensive, controlled benchmark for ML-based SPDE learning. **Core idea: create SPDEBench, a unified testbed covering regular and singular SPDEs with exact Wick-renormalized solvers, explicit truncation control, a 7-metric evaluation protocol spanning Sobolev and path-space signature distances (Sig-$W_1$), and a renormalization-gated operator baseline NSPDE-S.**

## Method

### Overall Architecture
SPDEBench formalizes two core operator-learning paradigms: mapping driving noise to spatio-temporal solutions under a fixed initial condition, $\mathcal{G}_1: \{\xi(t,x)\}_{t\in[0,T]} \mapsto \{u(t,x)\}_{t\in[0,T]}$; and mapping both varying initial data and driving noise to the solution trajectories, $\mathcal{G}_2: (u_0(x), \{\xi(t,x)\}_{t\in[0,T]}) \mapsto \{u(t,x)\}_{t\in[0,T]}$. The system is structured into three integrated components: a controlled data-generation engine (implementing exact Wick-power renormalization and lattice IMEX schemes), an extensive model bank (ranging from general neural operators to regularity-informed architectures and the novel NSPDE-S), and a multi-level evaluation protocol (incorporating sample-wise norms, spatio-temporal correlations, and path-space distribution distances).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Configuration Input<br/>SPDE type / initial condition / noise type & truncation degree J"] --> B["Controlled Data Generation Engine<br/>Spectral truncation with Wick-power/lattice renormalization"]
    B --> C["Model Bank & Surrogates<br/>Generic operators (FNO/GT) + SPDE/regularity-aware (NSPDE/DLR-Net/NSPDE-S)"]
    C --> D["Multi-Level Evaluation Protocol<br/>Sample-wise (L2/H1) + spatio-temporal (ACF/Corr) + path distribution (Sig-W1)"]
```

### Key Designs

**1. Controlled Data Generation Engine: Explicit parameter control and rigorous singular renormalization**
To prevent evaluation bias caused by ad-hoc numerical discretization, SPDEBench explicitly parameterizes noise type (trace-class Q-Wiener vs. cylindrical Wiener processes), basis representations (Fourier vs. Sine), noise truncation degree $J \in \{32, 64, 128, 256\}$, and boundary conditions. For regular SPDEs (1D dynamic $\Phi^4_1$, 1D KdV, 1D nonlinear wave, and 2D incompressible Navier-Stokes vorticity equations), high-order central difference and spectral Galerkin schemes are deployed. For singular SPDEs (2D $\Phi^4_2$, 3D $\Phi^4_3$, and 1D KPZ), rigorous time-dependent counterterms are derived and subtracted during simulation. In the 2D $\Phi^4_2$ model, the solution is decomposed into stochastic convolution $X_J$ and a smoother remainder $v$, with the cubic nonlinearity replaced by its Wick-renormalized counterpart:
$$u^{\diamond 3} := v^3 + 3v^2 X_J + 3v X_J^{\diamond 2} + X_J^{\diamond 3},\quad \text{where } X_J^{\diamond 2} = X_J^2 - a_{J^{-1}}(t),\quad X_J^{\diamond 3} = X_J^3 - 3a_{J^{-1}}(t)X_J$$
with counterterm $a_{J^{-1}}(t) = \sigma^2 \left(t + \sum_{0<|k|\le J} \frac{1 - e^{-2\lambda_k t}}{2\lambda_k}\right)$. Without renormalization, simulated fields exhibit severe macroscopic drift and unphysical high-frequency artifacts, contaminating the ground truth.

**2. Model Bank & Surrogates: Broad baselines and renormalization-aware NSPDE-S**
SPDEBench benchmarks standard neural operators (FNO, Wavelet Neural Operator WNO, DeepONet, Galerkin Transformer GT), neural differential equations (NCDE, NRDE, NCDE-FNO), and regularity-structure-inspired models (Neural SPDE, DLR-Net, NORS). To demonstrate how mathematical priors from singular SPDE theory can guide architecture design, the authors propose NSPDE-S. Designed specifically for singular SPDEs, NSPDE-S takes the analytically determined scalar renormalization constant $a_\epsilon$ as an auxiliary data-dependent input. After the latent state $z_s$ ($B \times T \times d_h$) is generated by the internal solver, it is rescaled via a soft gating mechanism:
$$\text{gate} = 2 \cdot \sigma(|a_\epsilon|), \quad z_s \leftarrow z_s \odot \text{gate}$$
This scaling factor amplifies latent feature capacity when renormalization corrections are large, while smoothly saturating to identity ($a_\epsilon \approx 0$) to recover standard NSPDE dynamics when singularity vanishes.

**3. Multi-Level Evaluation Protocol: Beyond pointwise loss to spatio-temporal and path-space metrics**
Recognizing that relative $L^2$ error alone cannot evaluate the statistical fidelity of stochastic processes, SPDEBench introduces 7 metrics across three levels. Beyond relative/absolute $L^2$ and RMSE, the protocol includes: first, the Sobolev $W^{1,2}$ ($H^1$) norm, weighting Fourier modes with $w(\xi) = (1+|\xi|^2)^{1/2}$ to measure spatial gradient accuracy; second, spatio-temporal Auto-Correlation Functions (ACF) and spatial Cross-Correlation errors, quantifying temporal lag and spatial dependencies; third, the Sig-$W_1$ metric based on expected path signatures. By lifting local solution trajectories to time-augmented paths $t \mapsto (t, u(t,x))$, Sig-$W_1$ computes the Wasserstein distance between empirical trajectory laws across all spatial locations:
$$\mathrm{SigW}_{1}(U,\hat{U}) = \frac{1}{M} \sum_{i=1}^M \left\| \frac{1}{N} \sum_{n=1}^N S^{(m)}(U^{(n)}_{i,\cdot}) - \frac{1}{N} \sum_{n=1}^N S^{(m)}(\hat{U}^{(n)}_{i,\cdot}) \right\|_2$$
where $S^{(m)}(\cdot)$ denotes the truncated signature of degree $m$, capturing higher-order non-commutative path statistics inaccessible to pointwise distances.

### Loss & Training
Models are trained primarily by minimizing the empirical relative $L^2$ loss using the Adam optimizer with a ReduceLROnPlateau learning rate scheduler and early stopping on validation loss:
$$\mathcal{L}_{\text{rel-}L^2} = \frac{1}{n}\sum_{i=1}^n \frac{\|u^{(i)} - \hat{u}^{(i)}\|_{L^2}}{\|u^{(i)}\|_{L^2}}$$
For applications requiring enhanced gradient fidelity, SPDEBench also supports direct training under the relative Sobolev $W^{1,2}$ loss. While Sobolev training yields superior final $H^1$ test performance, it increases per-epoch wall-clock training time by roughly 70%; therefore, relative $L^2$ serves as the default benchmark training loss.

## Key Experimental Results

### Main Results
On the 1D dynamic $\Phi^4_1$ dataset (Dirichlet boundary conditions, $\sigma=0.1$), the relative $L^2$ test error and inference times across various noise truncation levels $J \in \{32, 64, 128, 256\}$ are summarized below:

| Model | #Params | Time (ms) | $\xi \mapsto u$ ($J=32$) | $\xi \mapsto u$ ($J=128$) | $\xi \mapsto u$ ($J=256$) | $(u_0,\xi) \mapsto u$ ($J=32$) | $(u_0,\xi) \mapsto u$ ($J=128$) | $(u_0,\xi) \mapsto u$ ($J=256$) |
|---|---|---|---|---|---|---|---|---|
| Numerical Solver | — | 2.438 | — | — | — | — | — | — |
| NCDE | 545,088 | 0.197 | 0.097 | 0.100 | 0.158 | 0.121 | 0.130 | 0.210 |
| NRDE | 8,656,656 | 0.201 | 0.147 | 0.141 | 0.235 | 0.269 | 0.256 | 0.360 |
| NCDE-FNO | 48,769 | 1.734 | 0.038 | 0.056 | 0.086 | 0.052 | 0.079 | 0.084 |
| DeepONet | 4,329,472 | 0.009 | 0.125 | 0.137 | 0.212 | — | — | — |
| FNO | 4,924,449 | 0.166 | 0.022 | 0.023 | 0.033 | — | — | — |
| WNO | 3,844,161 | 0.720 | 0.041 | 0.043 | 0.063 | — | — | — |
| GT | 39,329 | 0.166 | 0.063 | 0.073 | 0.104 | 0.073 | 0.080 | 0.109 |
| NORS | 6,300,449 | 0.115 | 0.005 | 0.012 | 0.007 | 0.014 | 0.012 | 0.013 |
| NSPDE | 3,283,457 | 0.156 | 0.003 | 0.004 | 0.006 | 0.008 | 0.011 | 0.012 |
| **DLR-Net** | 133,178 | 0.110 | **0.002** | **0.003** | **0.004** | **0.004** | **0.004** | **0.006** |

In terms of inference efficiency, learned neural surrogates achieve roughly a $22\times$ speedup over the numerical solver on 1D $\Phi^4_1$, and over $270\times$ speedup on 2D $\Phi^4_2$ (reducing solver latency from 129.29 ms to ~0.47 ms per sample).

### Ablation Study
To investigate out-of-distribution (OOD) generalization across noise truncation regimes and validate the benefit of the renormalization prior, the table below reports relative $L^2$ errors for the 2D singular dynamic $\Phi^4_2$ model across truncation levels $J$:

| Training Split | Test Split | Model | $J=2$ | $J=8$ | $J=32$ | $J=64$ | $J=128$ (Ground Truth Proxy) |
|---|---|---|---|---|---|---|---|
| In-Distribution $\mathcal{D}_J^{\text{re}}$ | $\mathcal{D}_J^{\text{re}}$ | NSPDE | 0.006 | 0.016 | 0.069 | 0.132 | 0.245 |
| In-Distribution $\mathcal{D}_J^{\text{re}}$ | $\mathcal{D}_J^{\text{re}}$ | **NSPDE-S** | **0.006** | **0.016** | **0.063** | **0.123** | **0.205** |
| Shift $\mathcal{D}_J^{\text{re}}$ | $\mathcal{D}_{128}^{\text{re}}$ (OOD) | NSPDE | 0.358 | 0.278 | 0.281 | 0.253 | 0.245 |
| Shift $\mathcal{D}_J^{\text{re}}$ | $\mathcal{D}_{128}^{\text{re}}$ (OOD) | **NSPDE-S** | **0.369** | **0.275** | **0.245** | **0.234** | **0.205** |
| Mixed $\mathcal{D}_{\text{mix}}^{\text{re}}$ | $\mathcal{D}_J^{\text{re}}$ | NSPDE | 0.006 | 0.017 | 0.068 | 0.135 | 0.253 |
| Mixed $\mathcal{D}_{\text{mix}}^{\text{re}}$ | $\mathcal{D}_J^{\text{re}}$ | **NSPDE-S** | **0.006** | **0.016** | **0.063** | **0.124** | **0.232** |

Across singular SPDEs evaluated with multi-metric protocols (Table I8, $J=128$), for the KPZ equation, FNO attains a lower relative $L^2$ error (0.042 vs. NSPDE's 0.100), yet both exhibit severe distributional discrepancy under Sig-$W_1$ (3.911 vs. 12.11). On 3D $\Phi^4_3$ ($J=8$), FNO achieves 0.137 relative $L^2$ error, whereas standard NSPDE completely destabilizes (0.995 error).

### Key Findings
- **SPDE-specific inductive biases dominate**: Models explicitly encoding SPDE or regularity structure priors (DLR-Net, NORS, NSPDE) consistently outperform generic neural operators (FNO, DeepONet, GT). Notably, DLR-Net uses only 133K parameters while delivering the lowest errors and highest variance tracking accuracy.
- **Renormalization priors enhance OOD robustness**: Incorporating the analytical renormalization constant via NSPDE-S consistently reduces error by 15%–20% under high truncation degrees and out-of-distribution shifts ($J \to 128$), demonstrating that physical renormalization parameters are valuable inductive biases.
- **Path-level metrics reveal hidden failures**: While generic models like FNO can achieve low pointwise $L^2$ error on certain rough equations (e.g., KPZ), path-level signature distances (Sig-$W_1$) expose their inability to accurately reproduce continuous stochastic laws.
- **Model capacity, not data volume, is the scaling bottleneck**: Scaling the training set from 1,000 to 10,000 samples on $\Phi^4_1$ produces only marginal accuracy gains (DLR-Net improves from 0.0177 to 0.0141), indicating that architectural capability to handle rough noise is the primary limitation.

## Highlights & Insights
- **First benchmark incorporating mathematical renormalization**: Bridges deep learning and regularity structures by implementing exact Wick-renormalized finite-difference and lattice IMEX solvers for singular SPDEs.
- **Multi-metric evaluation framework**: Combines Sobolev $W^{1,2}$, temporal ACF, spatial cross-correlation, and path-space Sig-$W_1$ metrics, establishing a comprehensive standard that exposes failure modes masked by simple $L^2$ losses.
- **Lightweight gating with renormalization constants**: NSPDE-S proves that simple, soft feature gating conditioned on analytical renormalization constants can substantially boost model generalization under severe noise roughness.

## Limitations & Future Work
- **Reliance on synthetic simulations**: All datasets currently derive from numerical solvers rather than empirical measurements from physical fluid dynamics or experimental quantum systems.
- **Computational limits in 3D singular regimes**: Due to lattice convolution and multi-index counterterm evaluation costs, 3D $\Phi^4_3$ is restricted to a coarse $17^3$ mesh; scaling to higher resolutions remains computationally demanding.
- **Lack of large-scale foundation models**: Evaluations focus on task-specific surrogates; exploring unified pre-trained foundation models across varying stochastic physical domains is a promising future trajectory.

## Related Work & Insights
- **vs Neural SPDE (Salvi et al., 2022)**: Neural SPDE introduced continuous-time neural solvers for SPDEs but lacked support for singular equations with renormalization, evaluating only on $L^2$ norms. SPDEBench extends this with singular solvers, NSPDE-S, and path-level Sig-$W_1$ metrics.
- **vs DLR-Net (Gong et al., 2023)**: DLR-Net showed state-of-the-art performance on specific equations using regularity-structure features. SPDEBench includes DLR-Net in a standardized benchmark, validating its low variance error while highlighting the difficulty of manually engineering its feature layers for arbitrary equations.
- **vs Generic Neural Operators (FNO, DeepONet)**: Standard operators assume smooth function spaces; SPDEBench demonstrates that when subjected to rough space-time white noise, generic operators experience significant degradation in Sobolev and path-space metrics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic benchmark for regular and singular SPDE learning incorporating regularity structure theory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 5 equations across 1D–3D, 10+ baselines, 7 distinct metrics, truncation sensitivities, and scaling analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivations, well-structured exposition, and clear experimental narratives.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable and reproducible testbed for stochastic scientific machine learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Learning to Solve PDEs on Neural Shape Representations](https://en.papernotes.org/CVPR2026/physics/learning_to_solve_pdes_on_neural_shape_representations/)
- [\[NeurIPS 2026\] Generalization Error Bounds for Picard-Type Operator Learning in Nonlinear Parabolic PDEs](https://en.papernotes.org/NeurIPS2026/physics/generalization_error_bounds_for_picard_type_operator_learning_in_nonlinear_parab/)
- [\[NeurIPS 2025\] Quantum Doubly Stochastic Transformers](../../NeurIPS2025/physics/quantum_doubly_stochastic_transformers.md)
- [\[ICML 2026\] Hermite-NGP: Gradient-Augmented Hash Encoding for Learning PDEs](../../ICML2026/physics/hermite-ngp_gradient-augmented_hash_encoding_for_learning_pdes.md)
- [\[ICLR 2026\] DRIFT-Net: A Spectral--Coupled Neural Operator for PDEs Learning](../../ICLR2026/physics/drift-net_a_spectral--coupled_neural_operator_for_pdes_learning.md)

</div>

<!-- RELATED:END -->

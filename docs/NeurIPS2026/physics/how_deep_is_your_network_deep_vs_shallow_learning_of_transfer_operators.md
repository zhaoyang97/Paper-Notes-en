---
title: >-
  [Paper Note] How deep is your network? Deep vs. shallow learning of transfer operators
description: >-
  [NeurIPS 2026][Physics & Scientific Computing][Transfer operators] This paper introduces RaNNDy, a randomized neural network framework combined with variational principles for learning transfer operators in dynamical systems; by freezing random hidden layer weights and training only the output layer via closed-form generalized eigenvalue solutions, it achieves competitive accuracy with deep VAMPnets while speeding up training by two to three orders of magnitude.
tags:
  - "NeurIPS 2026"
  - "Physics & Scientific Computing"
  - "Transfer operators"
  - "Koopman operator"
  - "Randomized neural networks"
  - "Variational principles"
  - "Spectral decomposition"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/physics/how_deep_is_your_network_deep_vs_shallow_learning_of_transfer_operators/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/physics/how_deep_is_your_network_deep_vs_shallow_learning_of_transfer_operators/) for clean math rendering, diagrams, and cross-venue search.

# How deep is your network? Deep vs. shallow learning of transfer operators

**Conference**: NeurIPS 2026  
**arXiv**: [2509.19930](https://arxiv.org/abs/2509.19930)  
**Area**: Physics & Scientific Computing  
**Keywords**: Transfer operators, Koopman operator, Randomized neural networks, Variational principles, Spectral decomposition  
**Web**: [https://en.papernotes.org/NeurIPS2026/physics/how_deep_is_your_network_deep_vs_shallow_learning_of_transfer_operators/](https://en.papernotes.org/NeurIPS2026/physics/how_deep_is_your_network_deep_vs_shallow_learning_of_transfer_operators/)  

## TL;DR
This paper introduces RaNNDy, a randomized neural network framework combined with variational principles for learning transfer operators in dynamical systems; by freezing random hidden layer weights and training only the output layer via closed-form generalized eigenvalue solutions, it achieves competitive accuracy with deep VAMPnets while speeding up training by two to three orders of magnitude.

## Background & Motivation
Transfer operators in dynamical systems, including the Koopman operator and the Perron–Frobenius operator, as well as the Schrödinger operator in quantum mechanics, provide foundational mathematical machinery for characterizing the evolution of observables, probability densities, and wave functions. By examining the spectral decomposition (eigenvalues and eigenfunctions) of these infinite-dimensional linear operators, researchers can uncover global macroscopic behaviors—such as metastable state transitions in molecular dynamics, coherent transport sets in fluid flows, and quantum bound states—without requiring explicit mathematical governing equations. Traditional data-driven approximation techniques, notably Extended Dynamic Mode Decomposition (EDMD) and kernel EDMD, rely heavily on pre-selected dictionaries of fixed basis functions; however, constructing optimal dictionaries for high-dimensional or geometrically intricate systems remains a long-standing challenge.

To overcome the expressivity limitations of handcrafted dictionaries, deep learning approaches such as VAMPnets have been developed to parameterize basis functions via deep neural networks trained to maximize the variational VAMP score. Nevertheless, training deep networks via iterative backpropagation introduces substantial computational overhead and optimization instability: as network depth and width grow, gradient updates become computationally expensive, training frequently suffers from slow convergence, local minima, saddle points, or vanishing/exploding gradients, and performance is notoriously sensitive to hyperparameter tuning such as learning rates. Furthermore, black-box deep models offer no straightforward mechanism for quantifying spatial uncertainties in the estimated spectral properties.

This paper addresses these limitations by revisiting randomized neural networks (such as Extreme Learning Machines and Random Vector Functional Link networks) and uniting them with variational principles of linear operators. **The core idea is to develop RaNNDy, a randomized neural network framework that freezes random nonlinear feature maps in hidden layers and analytically solves for the output layer via closed-form generalized eigenvalue problems for self-adjoint and non-self-adjoint operators, while enabling spatial uncertainty quantification through ensemble learning.**

## Method

### Overall Architecture
RaNNDy formulates data-driven operator approximation as a shallow randomized learning pipeline. The input consists of dynamical system snapshot pairs $(X, Y) = (X_t, X_{t+\tau})$ or quantum grid coordinate points. The data is first transformed into a high-dimensional random feature space via one or more fully connected hidden layers with fixed random weights and biases passed through a nonlinear activation function (Random Feature Map, RFM). Next, utilizing the Rayleigh quotient variational principle for self-adjoint operators (such as Koopman operators under detailed balance and Schrödinger operators) or the singular value variational principle for non-self-adjoint operators (such as non-reversible transport systems), the output layer weights are formulated as constrained optimization problems. Finally, by solving the empirical generalized eigenvalue problem in closed form, the dominant eigenfunctions or singular functions are extracted directly without iterative backpropagation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Dynamical trajectory data<br/>X, Y snapshots or quantum grid points"] --> B["Hidden layer random feature map<br/>R(x) = σ(Wx + b) with fixed weights"]
    B --> C["Empirical covariance matrix construction<br/>C00, C01, C11 moment estimates"]
    C -->|Self-adjoint / reversible dynamics| D["Self-adjoint variational analytical solver<br/>C00⁺ C01 Wo = Wo Λ"]
    C -->|Non-self-adjoint / irreversible dynamics| E["Non-self-adjoint SVD analytical solver<br/>C00⁺ C01 C11⁺ C10 Wo = Wo Λ²"]
    D --> F["Explicit eigenfunctions & spectral modes<br/>φ_i(x) = Wo^{(i)⊤} R(x)"]
    E --> F
    F --> G["Ensemble learning across random initializations<br/>Multi-base-learner mean & variance uncertainty"]
```

### Key Designs

**1. Hidden Layer Random Feature Mapping: Constructing Expressive Non-Iterative Feature Dictionaries**

Classical EDMD relies on pre-selected monomials or radial basis functions that struggle with the curse of dimensionality, whereas deep networks optimize all layer weights at high computational cost. RaNNDy builds upon the universal approximation theorems of randomized neural networks to generate rich nonlinear dictionaries. For input $x \in \mathbb{R}^d$, the hidden layers evaluate $R(x) = \sigma(W x + b)$, where weights $W \in \mathbb{R}^{N \times d}$ and biases $b \in \mathbb{R}^N$ are sampled once from a specified probability distribution and kept strictly fixed throughout. The resulting random feature vector acts directly as the nonlinear basis dictionary $\psi(x) = R(x)$, converting a non-convex representation learning problem into a convex linear operator projection.

**2. Self-Adjoint Variational Closed-Form Solution: Direct Analytic Extraction of Eigenfunctions**

For reversible stochastic processes satisfying detailed balance (where Koopman operators are self-adjoint with respect to the stationary distribution) and quantum systems governed by the Hamiltonian, dominant eigenmodes maximize the Rayleigh quotient. Letting the output layer represent the eigenfunctions $\varphi(x) = W_o^\top R(x)$ with orthonormal constraints $W_o^\top C_{00} W_o = I$ for $n$ outputs $W_o \in \mathbb{R}^{N \times n}$, the variational problem becomes:
$$
\max_{W_o \in \mathbb{R}^{N \times n}} \text{tr}\left(W_o^\top C_{01} W_o\right) \quad \text{s.t.} \quad W_o^\top C_{00} W_o = I
$$
The empirical covariance matrices are formed from data: $\widehat{C}_{00} = \frac{1}{m} \Psi_0 \Psi_0^\top$ and $\widehat{C}_{01} = \frac{1}{m} \Psi_0 \Psi_1^\top$, where $\Psi_0 = R(X)$ and $\Psi_1 = R(Y)$ (or $\mathcal{H} R(X)$ for the Schrödinger operator). Differentiating the Lagrangian with respect to $W_o$ yields the generalized eigenvalue problem:
$$
\widehat{C}_{00}^+ \widehat{C}_{01} W_o = W_o \Lambda
$$
The columns of $W_o$ are the eigenvectors corresponding to the largest eigenvalues, providing closed-form weights whose linear combinations directly evaluate the dominant eigenfunctions $\varphi_i(x) = (w^{(i)})^\top R(x)$ globally without any iterative optimization.

**3. Non-Self-Adjoint Variational SVD Extension: Analytical Singular Modes for Non-Reversible Dynamics**

Non-reversible systems (e.g., advective fluid transport like the Bickley jet) generate non-self-adjoint transfer operators with complex spectra, requiring singular value decomposition (SVD) of the reweighted Perron–Frobenius operator $\mathcal{T}^\tau$ or the forward-backward operator $\mathcal{F}^\tau = \mathcal{K}^\tau \mathcal{T}^\tau$. RaNNDy sets left and right singular ansatz functions $f(x) = W_o^\top R(x)$ and $g(y) = W_o'^\top R(y)$ and maximizes the cross-covariance under dual norm constraints:
$$
\max_{W_o, W_o' \in \mathbb{R}^{N \times n}} \text{tr}\left(W_o^\top C_{01} W_o'\right) \quad \text{s.t.} \quad W_o^\top C_{00} W_o = I, \; W_o'^\top C_{11} W_o' = I
$$
Eliminating the left singular weights $W_o'$ via first-order optimality yields a generalized squared-eigenvalue problem solely in terms of the right singular weight matrix $W_o$:
$$
\widehat{C}_{00}^+ \widehat{C}_{01} \widehat{C}_{11}^+ \widehat{C}_{10} W_o = W_o \Lambda^2
$$
where $\widehat{C}_{11} = \frac{1}{m} \Psi_1 \Psi_1^\top$. This formulation is closely related to canonical correlation analysis (CCA) and the VAMP-2 score, yet delivers the optimal singular modes via single-step matrix inversion and eigendecomposition, enabling robust identification of coherent sets in fluid flows.

**4. Multi-Base-Learner Ensemble Learning: Spatially Resolved Spectral Uncertainty Quantification**

Because a single random parameter realization can exhibit localized variance depending on weight initialization, RaNNDy introduces an ensemble learning framework. By drawing $K$ independent sets of hidden parameters $\{(W^{(k)}, b^{(k)})\}_{k=1}^K$, $K$ base learners are formed. Each base learner independently solves the closed-form generalized eigenvalue problem to obtain dominant eigenvalues and eigenfunctions $\varphi_i^{(k)}(x)$. The ensemble averages provide smoothed macroscopic eigenmode approximations, while the pointwise variances across models quantify estimation uncertainties. This reveals high physical interpretability: regions densely covered by simulation trajectories (such as potential wells and folded native states) display negligible uncertainty, whereas undersampled transition states, chaotic unfolded conformations, and domain boundaries manifest elevated variances.

### Loss & Training
In addition to the primary closed-form eigenfunction approximator detailed in Algorithm 1, the authors also introduce an "optimal basis approximator" where the output layer parameterizes $n$ basis functions and is trained iteratively by maximizing the trace of the projected operator matrix:
$$
\max_{W_o} \text{tr}\left(\widehat{C}_{00}(W_o)^+ \widehat{C}_{01}(W_o)\right) \iff \max_{W_o} \text{tr}\left(\widehat{A}(W_o)\right)
$$
While this variant provides an algorithmic bridge to VAMPnets, the direct eigenfunction approximator with closed-form solution bypasses gradient updates entirely. The computational routine consists of evaluating feature matrices $\Psi_0, \Psi_1$, computing pseudoinverses via truncated SVD, and solving the resulting generalized eigenvalue problem, completing in a fraction of a second.

## Key Experimental Results

### Main Results
Experiments were conducted on benchmark stochastic differential equations (overdamped Langevin dynamics), the quantum harmonic oscillator, high-dimensional molecular dynamics trajectories of protein folding (Chignolin and NuG2), and atmospheric flow (Bickley jet). Benchmarks ran on a laptop CPU (12th Gen Intel Core i7, 32 GB RAM) using JAX/Flax implementations. The identical network architecture (3 dense hidden layers: 256, 512, 256 neurons) was evaluated for RaNNDy versus VAMPnets (trained for 100 epochs).

On the overdamped Langevin systems, RaNNDy achieved dramatic computational speedups while matching exact analytical spectra (Table 2):

| System | RaNNDy Run Time (s) | VAMPnets Run Time (100 epochs, s) | Speedup | Accuracy Agreement |
|---|---|---|---|---|
| Ornstein–Uhlenbeck (OU) process | 0.32 | 121.35 | 379.2× | Perfect match with analytical eigenvalues/functions |
| Lemon-slice potential (5 wells) | 0.33 | 117.65 | 356.5× | Exact clustering into 5 potential wells |
| Triple-well potential | 0.65 | 125.70 | 193.4× | Eigenfunctions accurately mirror energy landscape |

For long-trajectory molecular dynamics benchmarks, RaNNDy identified folded and unfolded macrostates with accuracy nearly identical to deep VAMPnets at a tiny fraction of the wall-clock time (Table 3):

| Protein | Total Analyzed Frames | RaNNDy Time (s) | VAMPnets Time (s) | RaNNDy Folded Frames | VAMPnets Folded Frames | RaNNDy Unfolded Frames | VAMPnets Unfolded Frames |
|---|---|---|---|---|---|---|---|
| Chignolin (CLN025) | 10,694 | 0.52 | 60.44 | 8282 | 8296 | 2412 | 2398 |
| NuG2 (Protein G) | 18,585 | 1.34 | 139.98 | 11398 | 11393 | 7187 | 7192 |

### Ablation Study
The ensemble learning mechanism was ablated across 100 base learners on the triple-well potential and the NuG2 protein to inspect model variance and uncertainty properties:

| Ensemble Configuration | Target Property | Observed Empirical Behavior | Theoretical / Physical Mechanism |
|---|---|---|---|
| 100 models ensemble | Triple-well $\lambda_1, \lambda_2, \lambda_3$ | Minimal variance for dominant eigenvalues; growing variance for smaller eigenvalues | Dominant slow timescales are strongly constrained by data; faster modes decay rapidly and are noise-sensitive |
| 100 models ensemble | Spatial eigenfunctions $\varphi_2, \varphi_3$ | Negligible variance in well basins; elevated variance near domain boundaries | Trajectory density directly dictates conditioning and coverage of random feature projections |
| 100 models ensemble | NuG2 second eigenfunction | Low variance in folded state; pronounced uncertainty in unfolded region | Unfolded states occupy high-entropy chaotic conformational spaces with dispersed contacts |

### Key Findings
- In computational efficiency, RaNNDy reduces training times from several minutes down to 0.3–1.3 seconds across all benchmark systems, delivering 100× to 380× acceleration and eliminating backpropagation bottlenecks.
- In macrostate identification, RaNNDy identifies folded versus unfolded conformations with less than 0.2% discrepancy compared to iteratively trained VAMPnets (e.g., 8282 vs. 8296 folded frames in Chignolin; 11398 vs. 11393 in NuG2), yielding structurally consistent inter-residue contact frequency maps.
- In quantum and fluid applications, RaNNDy accurately computes the ground and excited states of the quantum harmonic oscillator and cleanly clusters the 9 persistent coherent vortices in the non-autonomous Bickley jet flow from the leading 9 right singular functions.

## Highlights & Insights
- **Harmonious integration of randomized neural features and operator variational principles**: Seamlessly connecting random feature maps with Rayleigh quotient and VAMP-SVD variational principles yields closed-form generalized eigenvalue solutions that eliminate deep iterative training.
- **Freedom from backpropagation pathologies**: Bypassing gradient descent eliminates saddle points, vanishing gradients, learning rate tuning, and convergence stalls, allowing operator learning on standard laptop CPUs in seconds.
- **Extremely cheap uncertainty quantification**: Because individual randomized models solve almost instantaneously, generating an ensemble of 100 models takes only seconds, providing spatially resolved uncertainty maps that reveal data sparsity and conformational disorder.

## Limitations & Future Work
- **Author-admitted limitations**: The spectral accuracy of the approximation depends on the choice of weight and bias distributions for the randomized hidden layers; poorly chosen priors may yield ill-conditioned covariance matrices and destabilize higher-order eigenmodes. Furthermore, fixed random bases lack adaptive flexibility if the target operator resides on an extraordinarily sparse or irregular manifold where deep feature adaptation is strictly required.
- **Observed limitations**: Constructing covariance matrices and performing generalized eigenvalue decomposition scales as $\mathcal{O}(N^3)$ with the number of hidden features $N$; scaling to tens of thousands of features for ultra-high-resolution flow fields could hit memory and linear algebraic limits.
- **Future directions**: Integrating random Fourier features with kernel learning theory to provide principled priors for hidden parameter sampling; exploring Krylov subspace methods (e.g., Lanczos or Arnoldi algorithms) to extract leading spectral modes without full pseudoinverse matrix construction.

## Related Work & Insights
- **vs VAMPnets**: VAMPnets optimizes deep representations via end-to-end backpropagation, offering maximum representational flexibility at the cost of slow training and hyperparameter fragility; RaNNDy freezes the hidden layers and obtains closed-form output solutions, matching VAMPnets' accuracy on benchmark tasks at two orders of magnitude lower computational cost.
- **vs EDMD / kEDMD**: Classical EDMD depends on manual dictionary engineering (monomials or predefined kernels) prone to dimension explosion; RaNNDy uses nonlinear neural layers to automatically construct expressive, high-dimensional random feature spaces without manual basis crafting.
- **vs Reservoir Computing**: While reservoir computing employs recurrent random dynamics for time-series modeling, RaNNDy targets static nonlinear representations paired with variational operator principles and generalized eigenvalue solutions, extending directly to quantum Schrödinger operators and non-reversible singular value problems.

## Rating
- Novelty: ⭐⭐⭐⭐☆ (Combines randomized neural networks with operator variational principles to derive closed-form spectral solutions)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Evaluated across Langevin equations, 2D potentials, quantum oscillators, molecular dynamics protein folding, and fluid transport)
- Writing Quality: ⭐⭐⭐⭐⭐ (Clean mathematical derivations, well-structured flow from self-adjoint to non-self-adjoint operators)
- Value: ⭐⭐⭐⭐⭐ (Provides an exceptionally fast and practical tool for macroscopic kinetic modeling and spectral analysis in scientific computing)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Deep-Koopman-KANDy: Dictionary Discovery for Deep-Koopman Operators with Kolmogorov-Arnold Networks for Dynamics](https://en.papernotes.org/NeurIPS2026/physics/deep_koopman_kandy_dictionary_discovery_for_deep_koopman_operators_with_kolmogor/)
- [\[ICLR 2026\] Deep Learning for Subspace Regression](../../ICLR2026/physics/deep_learning_for_subspace_regression.md)
- [\[ICLR 2026\] Advancing Universal Deep Learning for Electronic-Structure Hamiltonian Prediction of Materials](../../ICLR2026/physics/advancing_universal_deep_learning_for_electronic-structure_hamiltonian_predictio.md)
- [\[ICML 2026\] Quantum latent distributions in deep generative models](../../ICML2026/physics/quantum_latent_distributions_in_deep_generative_models.md)
- [\[NeurIPS 2025\] Toward Complete Merger Identification at Cosmic Noon with Deep Learning](../../NeurIPS2025/physics/toward_complete_merger_identification_at_cosmic_noon_with_deep_learning.md)

</div>

<!-- RELATED:END -->

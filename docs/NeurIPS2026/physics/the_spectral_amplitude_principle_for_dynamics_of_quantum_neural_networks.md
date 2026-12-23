---
title: >-
  [Paper Note] The Spectral Amplitude Principle for Dynamics of Quantum Neural Networks
description: >-
  [NeurIPS 2026][Physics & Scientific Computing][Quantum Neural Networks] Discovers the Spectral Amplitude Priority principle in QNNs, proving that training dynamics are governed by spectral magnitude rather than frequency index, overcoming classical spectral bias.
tags:
  - NeurIPS 2026
  - Physics & Scientific Computing
  - Quantum Neural Networks
  - Quantum Neural Tangent Kernel
  - Spectral Dynamics
date: 2026-10-26
content_hash: 6e17b6051378a8a6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/physics/the_spectral_amplitude_principle_for_dynamics_of_quantum_neural_networks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/physics/the_spectral_amplitude_principle_for_dynamics_of_quantum_neural_networks/) for clean math rendering, diagrams, and cross-venue search.

# The Spectral Amplitude Principle for Dynamics of Quantum Neural Networks

**Conference**: NeurIPS 2026  
**arXiv**: [2409.06682](https://arxiv.org/abs/2409.06682)  
**Paper**: [arXiv](https://arxiv.org/abs/2409.06682)  
**Area**: Physics & Scientific Computing  
**Keywords**: Quantum Neural Networks, Spectral Amplitude Priority, Frequency-Domain Gradients, Quantum Neural Tangent Kernel, Discrete Logarithm Problem  
**Web**: [https://en.papernotes.org/NeurIPS2026/physics/the_spectral_amplitude_principle_for_dynamics_of_quantum_neural_networks/](https://en.papernotes.org/NeurIPS2026/physics/the_spectral_amplitude_principle_for_dynamics_of_quantum_neural_networks/)  

## TL;DR
The paper theoretically and empirically establishes the "Spectral Amplitude Priority" principle in Quantum Neural Networks (QNNs), demonstrating that QNN optimization is prioritized by the spectral magnitude of residual components rather than their frequency indices, effectively breaking the fundamental low-frequency spectral bias of classical deep neural networks.

## Background & Motivation
Quantum machine learning (QML), predominantly realized via parameterized quantum circuits (PQCs) within quantum neural networks (QNNs), has drawn extensive research attention across computational complexity, expressibility, generalization bounds, and trainability. However, despite intense focus on optimization bottlenecks such as barren plateaus, the fundamental training dynamics of QNNs remain largely unexplored. In particular, it remains an open question how QNNs navigate the spectral landscape of training data during optimization, and under what conditions they can capture high-frequency components that pose formidable challenges for classical neural architectures.

In classical deep neural networks (DNNs), training dynamics are notoriously governed by "Spectral Bias" (also known as the Frequency Principle). Due to the smoothness properties of standard nonlinear activation functions, the gradient norm in classical architectures decays drastically with increasing frequency order (commonly decaying at $1/k^2$). Consequently, classical networks inevitably prioritize smooth low-frequency trends and struggle or fail to fit high-frequency details. While classical workarounds like Fourier Feature Networks (FFNs) attempt to alleviate this bias via random coordinate projections, they remain fragile and hypersensitive to hand-tuned frequency scale parameters. In the quantum domain, existing literature has focused primarily on static expressibility—characterizing which Fourier frequencies a PQC can represent—without addressing the dynamical sequence in which different frequencies are actually learned.

To bridge this fundamental gap, this work systematically formulates the frequency-domain loss gradients and quantum neural tangent kernel (QNTK) residual dynamics. **Core idea: Quantum neural network training is fundamentally governed by spectral amplitude rather than frequency indices (Spectral Amplitude Priority); whenever high-frequency components exhibit significant spectral magnitude, QNNs prioritize and exponentially converge on them, thereby circumventing the classical spectral bias.**

## Method

### Overall Architecture
The framework is built upon the widely adopted data re-uploading paradigm for quantum neural networks. By interleaving data encoding unitary blocks with parameterized trainable unitary blocks, the expectation value of a measured observable is mathematically expressed as a partial Fourier series. The authors formulate the frequency-domain gradients of the training loss, and subsequently establish the frequency-domain quantum neural tangent kernel (QNTK) within the lazy training regime to derive a closed-form differential equation governing residual decay.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Data x"] --> Enc["Data Re-uploading Ansatz<br/>Interleaved S(x) encoding & W(θ) variational blocks"]
    Enc --> D1["1. Frequency-Domain Gradient Decomposition<br/>Spectrally neutral gradient scaling directly with residual amplitude A(k)"]
    D1 --> D2["2. Frequency-Domain QNTK Residual Dynamics<br/>Closed-form kernel dynamics proving exponential residual decay"]
    D2 --> D3["3. Variational Quantum Kernel Alignment<br/>Kernel-target alignment for high-frequency discrete logarithm tasks"]
    D3 --> Out["Output Predictions & Convergence Diagnostics"]
```

### Key Designs

**1. Frequency-Domain Gradient Decomposition: Spectrally Neutral Gradient Dynamics**
Classical backpropagation inherently penalizes higher frequencies due to smooth activation derivatives accumulating along deep layers. To investigate the micro-level gradient dynamics of QNNs, the authors examine an $L$-layer data re-uploading circuit $U(x, \boldsymbol{\theta}) = W_{\theta_{(L)}} S(x) \cdots W_{\theta_{(1)}} S(x)$ with encoding operators $S(x) = e^{-ixH}$. Given an observable measurement $M$, the circuit output expands as a partial Fourier series:
$$f(x, \boldsymbol{\theta}) = \sum_{\omega \in \Omega} C(\omega, \boldsymbol{\theta}) e^{i \omega x}$$
where the accessible frequency set $\Omega$ is governed by the Hamiltonian $H$, and Fourier coefficients $C(\omega, \boldsymbol{\theta})$ are parameterized by $\boldsymbol{\theta}$. Defining the frequency-domain residual as $\hat{\varepsilon}(k, \boldsymbol{\theta}) = \hat{f}(k, \boldsymbol{\theta}) - \hat{y}(k) = A(k) e^{i\phi(k)}$, the loss gradient with respect to parameter $\theta_j$ in the frequency domain is derived as:
$$\frac{\partial\hat{L}(k)}{\partial\theta_j} = A(k) \left[ e^{i\phi(k)} \sum_{\omega \in \Omega} \frac{\partial C^\dagger(\omega, \boldsymbol{\theta})}{\partial\theta_j} \delta_{k, \omega} + h.c. \right]$$
The critical theoretical distinction is that the circuit derivative $\partial \hat{f} / \partial \theta$ remains spectrally neutral across accessible frequencies $\Omega$—it does not vanish or decay as the frequency index $k$ increases. Therefore, the gradient magnitude at each frequency index scales in direct linear proportion to its current residual amplitude $A(k)$. The gradient optimizer naturally assigns the highest update priority to whichever frequency carries the largest spectral error, formally establishing the "Spectral Amplitude Priority" principle.

**2. Frequency-Domain QNTK Residual Dynamics: Guaranteed Exponential Convergence**
To extend beyond instantaneous gradient analysis and establish rigorous trajectory guarantees over full training iterations, the authors leverage the Quantum Neural Tangent Kernel in the lazy training regime. With a sufficiently small learning rate $\eta$, parameters remain confined within a local neighborhood of initialization, allowing the QNTK to be treated as a time-invariant operator $\overline{\mathcal{K}}(x_{i'}, x_i)$. Applying a two-dimensional Discrete Fourier Transform maps the residual difference equation into the frequency domain:
$$\Delta\varepsilon(k) = -\sum_{k'} \eta \overline{\mathcal{K}}(k, k') \varepsilon(k')$$
Solving this system of linear differential equations yields the explicit closed-form trajectory for frequency residuals:
$$\varepsilon(t) = e^{-\eta \overline{\mathcal{K}} t} \varepsilon(0)$$
This analytical solution mathematically establishes that the training residual vector decays exponentially along the kernel eigenspaces. Frequencies corresponding to dominant spectral peaks in the target function (which possess large initial residual amplitudes $\varepsilon(0)$) experience rapid exponential suppression during early training. While minor numerical discrepancies exist between analytical and empirical dynamics for very low-amplitude secondary components, the overall training trajectory aligns remarkably well with this QNTK formulation.

**3. Variational Quantum Kernel Alignment for High-Frequency Quantum Advantage**
To demonstrate the concrete utility of Spectral Amplitude Priority in provable quantum-advantage settings, the authors investigate the Discrete Logarithm Problem (DLP) over the finite group $\mathbb{Z}_p^*$. Governed by modular exponentiation $\alpha^x \equiv \beta \pmod p$, the DLP exhibits violent, discontinuous fluctuations where signal energy is dispersed almost entirely across high-frequency spectral indices, completely devoid of low-frequency smooth components. Classical DNNs are crippled by spectral bias on this landscape, collapsing to random guessing. The authors employ an 8-qubit, 24-layer variational quantum circuit $|\psi(x)\rangle = U(x, \boldsymbol{\theta})|0\rangle^{\otimes n}$ to form a parameterized quantum kernel matrix $K_{ij} = |\langle \psi(x_i) | \psi(x_j) \rangle|^2$. Before training downstream support vector machines (SVM), the variational parameters $\boldsymbol{\theta}$ are optimized by maximizing Kernel-Target Alignment:
$$\mathcal{A}(K, Y) = \frac{\langle K, Y Y^T \rangle_F}{\sqrt{\langle K, K \rangle_F \langle Y Y^T, Y Y^T \rangle_F}}$$
Because the QNN dynamics prioritize prominent spectral peaks regardless of frequency index, the optimizer rapidly captures the high-frequency spectral peaks of the DLP, enabling polynomial-time classification that is provably inaccessible to classical polynomial-time algorithms.

### A Worked Example
Consider fitting the high-frequency dominated composite function $f_H(x) = 0.1\sin(x) + 0.1\sin(3x) + 0.9\sin(8x)$, which contains three spectral peaks: fundamental (index $x$, amplitude 0.1), intermediate (index $3x$, amplitude 0.1), and high-frequency (index $8x$, amplitude 0.9).
1. **Initialization**: A 4-qubit, 20-layer QNN is randomly initialized in $[0, 2\pi]$. The accessible spectrum $\Omega$ comfortably encompasses all target harmonics. The initial residuals mirror target amplitudes: $A(\text{low}) \approx 0.1$ and $A(\text{high}) \approx 0.9$.
2. **Frequency Gradient Evaluation**: According to the closed-form gradient equation, the gradient magnitude for the $8x$ frequency component is approximately nine times larger than that of the low-frequency component due to its dominant amplitude.
3. **Training Evolution**: Over the initial 50 iterations, the relative error of the high-frequency component plunges rapidly from 1.0 to below 0.05, whereas classical DNNs require tens of thousands of epochs and remain trapped in low-frequency approximations. The low-amplitude components are smoothly learned in subsequent stages.

### Loss & Training
The continuous curve-fitting regression tasks minimize the standard Mean Squared Error (MSE) loss:
$$\mathcal{L}(\boldsymbol{\theta}) = \frac{1}{N} \sum_{i=1}^N \left( f(x_i, \boldsymbol{\theta}) - y_i \right)^2$$
Analytical quantum gradients are evaluated with a learning rate $\eta = 0.01$ over 200 epochs on a 4-qubit, 20-layer circuit (160 parameters). Classical baselines utilize Adam optimization for up to 10,000 epochs. For classification and DLP tasks, variational parameters are tuned via MSE or Kernel-Target Alignment before SVM decision boundary fitting.

## Key Experimental Results

### Main Results
To rigorously benchmark the spectral capabilities of QNNs against classical models, the authors conducted an extensive architectural sweep across classical DNN configurations on the high-frequency dominated target $f_H(x)$, evaluated under accuracy defined as $1 - \mathcal{L}(\boldsymbol{\theta})$.

| Model Architecture (Hidden Layers) | Parameters | Train Acc. | Test Acc. | Remarks |
|-------------------------------------|------------|------------|-----------|---------|
| DNN [200, 200, 200, 100] | 100,300 | 0.99 | 0.75 | Best performing classical baseline, but shows severe generalization gap |
| DNN [50, 50] | 2,600 | 0.63 | 0.62 | Under-parameterized classical model, unable to resolve high-frequency modes |
| DNN [100, 100] | 10,200 | 0.61 | 0.60 | Shallow network with stagnant test convergence |
| DNN [300, 300, 300] | 180,600 | 0.64 | 0.56 | Increased width degrades test generalization due to spectral fitting failure |
| DNN [500, 500, 500, 500] | 751,000 | 0.87 | 0.70 | Extreme over-parameterization memorizes training data but fails to generalize |
| **QNN (4-qubit, 20-layer)** | **160** | **0.99** | **0.96** | **Nearly 3 orders of magnitude fewer parameters, superior high-frequency generalization** |

### Ablation & Baseline Comparisons
The authors further investigated hyperparameter sensitivity against Fourier Feature Networks (FFNs), convergence across varying spectral profiles ($f_L, f_M, f_H$), and performance on Iris and DLP benchmarks.

| Task / Scenario | Model Configuration | Parameter Budget | Spectral Optimization Mechanism | Core Performance & Sensitivity |
|-----------------|---------------------|------------------|---------------------------------|--------------------------------|
| High-Frequency $f_H(x)$ | Fourier Feature Net (FFN) | ~10^4 | Random Fourier projections via scale $\sigma$ | Sharp U-shaped test MSE curve; extreme sensitivity to $\sigma$ (fails at 0.01 and 5.0) |
| High-Frequency $f_H(x)$ | **QNN (4-qubit, 20-layer)** | **160** | **Spectral Amplitude Priority** | **Consistently low MSE; naturally immune to frequency scaling hyperparameters** |
| Low-Frequency $f_L(x)$ | Classical DNN [200,200,200,100] | 100,300 | Classical low-frequency spectral bias | Train 0.99 / Test 0.98; standard classical comfort zone |
| Low-Frequency $f_L(x)$ | **QNN (4-qubit, 20-layer)** | **160** | **Spectral Amplitude Priority** | **Train 0.99 / Test 0.97; matches classical low-frequency performance** |
| Iris Classification | QNN (2-qubit, 6-layer) | 12 | Peak-amplitude driven residual decay | Relative errors at dominant data spectral peaks converge first |
| Discrete Logarithm (DLP) | Variational Quantum Kernel (8q, 24L) | 192 | Amplitude priority + Kernel Alignment | High-accuracy polynomial-time classification on 40 samples across high-energy peaks |
| Discrete Logarithm (DLP) | Classical DNN Baselines | Polynomial capacity | Spectral bias suppresses non-smooth patterns | Provably incapable of learning; equivalent to random guessing (0.50 accuracy) |

### Key Findings
- **Over-parameterization cannot overcome classical spectral bias**: Scaling DNN parameters from 2,600 to 751,000 failed to lift high-frequency test accuracy beyond 0.75. Classical networks exploit huge parameter counts to memorize points rather than generalize along high-frequency trajectories. In contrast, the QNN achieves near-perfect generalization with only 160 parameters, confirming that its advantage is rooted in dynamical inductive bias rather than brute-force capacity.
- **Hyperparameter robustness vs. FFN fragility**: Although FFNs can theoretically capture high frequencies, their test MSE exhibits extreme sensitivity to the random projection scale parameter $\sigma$. QNNs bypass manual frequency tuning entirely because their unitary data re-uploading and parameterization natively adapt to spectral amplitudes.
- **High fidelity of QNTK analytical predictions**: Empirical residual trajectories $\varepsilon(t)$ align tightly with theoretical predictions from $e^{-\eta \overline{\mathcal{K}} t} \varepsilon(0)$, corroborating that exponential convergence is strictly driven by the initial spectral amplitudes.

## Highlights & Insights
- **Paradigm shift from static expressibility to training dynamics**: While prior QML studies focused on what Fourier frequencies a circuit *can* represent, this paper provides the first formal dynamical equations governing the *sequence and speed* in which frequencies are learned.
- **Analytical elegance of spectrally neutral gradients**: Formulating the backpropagation gradient in the frequency domain reveals that parameterized quantum circuits do not penalize higher frequency indices, proving that gradient magnitude is linearly proportional to residual amplitude $A(k)$.
- **Frequency-domain interpretation of quantum advantage**: The paper provides a clear, intuitive spectral explanation for why classical models fail on cryptographically hard tasks like the Discrete Logarithm Problem, framing quantum advantage as the ability to learn high-frequency, non-smooth landscapes.

## Limitations & Future Work
- **Idealized noise-free simulation assumptions**: The theoretical proofs and empirical validations assume noise-free, fully connected unitary operations. On real NISQ quantum hardware, decoherence, gate crosstalk, and measurement noise may induce spectral broadening or damp gradient propagation.
- **Scope restricted to gradient-based optimization**: The Spectral Amplitude Priority principle is derived strictly within gradient-based dynamics. Gradient-free optimization algorithms (e.g., Nelder-Mead, SPSA) require separate theoretical investigation.
- **Multi-dimensional frequency scaling**: The explicit analytical formulas focus primarily on univariate data re-uploading; scaling to high-dimensional multivariate inputs poses curse-of-dimensionality and frequency mixing challenges that necessitate further study into sparse frequency selection.

## Related Work & Insights
- **vs. Classical Spectral Bias / Frequency Principle (Xu, 2018; Rahaman et al., 2019)**: Classical literature proves that DNN gradients decay as $1/k^2$, enforcing an inescapable preference for low frequencies. This work proves that QNN gradients are spectrally neutral, prioritizing components by amplitude rather than frequency index.
- **vs. Quantum Fourier Expressibility (Schuld et al., 2021; Casas & Cervera-Lierta, 2023)**: Prior work established that data re-uploading models express truncated Fourier series. This paper builds on that representation foundation to derive the explicit dynamical convergence rates and QNTK closed-form solutions.
- **vs. Trainable Frequency Quantum Models (Jaderberg et al., 2024; Poppel et al., 2025)**: Earlier approaches introduced explicit frequency-scaling variables or pruning heuristics to manually align quantum circuits with target spectra. This work reveals that standard QNN architectures already possess intrinsic spectral amplitude priority without ad-hoc frequency hyperparameters.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the Spectral Amplitude Priority principle in QNNs with elegant mathematical formulation and clear physical intuition.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive validation across continuous synthetic targets, DNN sweeps, FFN sensitivity, Iris, and DLP, though real NISQ hardware verification is left for future work.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical derivations, clear visual comparisons, and seamless logical progression.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational theoretical pillar for understanding the inductive bias and representational advantages of quantum neural networks in complex spectral domains.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Neural Quantum Spectral Operator Learning for Solving Partial Differential Equations](https://en.papernotes.org/NeurIPS2026/physics/neural_quantum_spectral_operator_learning_for_solving_partial_differential_/)
- [\[NeurIPS 2026\] Winning Lottery Tickets in Neural Networks via a Quantum-Inspired Classical Algorithm](https://en.papernotes.org/NeurIPS2026/physics/winning_lottery_tickets_in_neural_networks_via_a_quantum-inspired_classical_algo/)
- [\[NeurIPS 2026\] Deep-Koopman-KANDy: Dictionary Discovery for Deep-Koopman Operators with Kolmogorov-Arnold Networks for Dynamics](https://en.papernotes.org/NeurIPS2026/physics/deep_koopman_kandy_dictionary_discovery_for_deep_koopman_operators_with_kolmogor/)
- [\[ICLR 2026\] Spectral-Guided Physical Dynamics Distillation](../../ICLR2026/physics/spectral-guided_physical_dynamics_distillation.md)
- [\[ICLR 2026\] Accelerating Inference for Multilayer Neural Networks with Quantum Computers](../../ICLR2026/physics/accelerating_inference_for_multilayer_neural_networks_with_quantum_computers.md)

</div>

<!-- RELATED:END -->

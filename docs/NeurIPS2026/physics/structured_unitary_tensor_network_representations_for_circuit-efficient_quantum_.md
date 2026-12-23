---
title: >-
  [Paper Note] Structured Unitary Tensor Network Representations for Circuit-Efficient Quantum Data Encoding
description: >-
  [NeurIPS 2026][Physics][Quantum Data Encoding] Proposes TNQE, a tensor network framework using quantized tensor trains and learnable block unitaries to compile high-dimensional classical data into quantum circuits with 0.04x depth.
tags:
  - NeurIPS 2026
  - Physics
  - Quantum Data Encoding
  - Tensor Networks
  - Quantum Machine Learning
date: 2026-10-30
content_hash: 58a36b9e4d1f2a7c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/physics/structured_unitary_tensor_network_representations_for_circuit-efficient_quantum_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/physics/structured_unitary_tensor_network_representations_for_circuit-efficient_quantum_/) for clean math rendering, diagrams, and cross-venue search.

# Structured Unitary Tensor Network Representations for Circuit-Efficient Quantum Data Encoding

**Conference**: NeurIPS 2026  
**arXiv**: [2602.16266](https://arxiv.org/abs/2602.16266)  
**OpenReview**: [https://openreview.net/forum?id=aFs3FmmvmA](https://openreview.net/forum?id=aFs3FmmvmA)  
**Paper**: [https://arxiv.org/abs/2602.16266](https://arxiv.org/abs/2602.16266)  
**Area**: Physics  
**Keywords**: Quantum Data Encoding, Tensor Networks, Quantized Tensor Train, Block Unitaries, Quantum Machine Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/physics/structured_unitary_tensor_network_representations_for_circuit-efficient_quantum_/](https://en.papernotes.org/NeurIPS2026/physics/structured_unitary_tensor_network_representations_for_circuit-efficient_quantum_/)  

## TL;DR
The paper introduces TNQE, a circuit-efficient quantum data encoding framework based on structured unitary tensor network representations that maps classical data into shallow quantum circuits via quantized tensor train decomposition and learnable block unitaries, cutting circuit depth to 0.04× of amplitude encoding while maintaining downstream accuracy on real quantum processors.

## Background & Motivation
Quantum machine learning (QML) promises to expand computational boundaries by exploiting physical phenomena such as quantum superposition and entanglement. However, loading classical high-dimensional information into quantum states represents a fundamental and pervasive bottleneck across the entire field. The choice of encoding strategy acts as the entry portal from classical data to the quantum state space, directly dictating the initial state, the resulting circuit topology, and the physical noise vulnerability of all downstream operations. Existing quantum data encoding methods face an intractable trade-off: basis encoding requires an exponential number of physical qubits; amplitude encoding compresses data logarithmically into qubit counts but requires deep circuits spanning the full pixel Hilbert space with intense global entangling operations; and feature-based classical-quantum hybrid methods sacrifice full information representation by relying on classical neural networks for upstream compression and downstream decoding, thereby diminishing genuine quantum utility.

The core tension lies in achieving full-information representation and minimal qubit overhead without constructing excessively deep circuits whose global entangling gates catastrophically accumulate hardware noise on NISQ-era processors. Tensor networks (TNs) provide compact factorizations of high-dimensional tensors into low-rank local cores in classical computation and share a deep mathematical foundation with quantum multi-body states and local quantum operators. Nevertheless, prior tensor-based encodings (such as standard MPS formulations) disrupt two-dimensional spatial topology through linear patch flattening and require cumbersome post hoc unitary synthesis (e.g., Quantum Shannon Decomposition), leaving compiled circuits still too deep and detached from the optimization objective.

This paper's angle of attack is to decouple data encoding into structured tensor decomposition and local core compilation while integrating quantum unitary geometry directly into the classical optimization phase. **Core idea: develop TNQE, a circuit-efficient quantum data encoding framework that leverages quantized tensor train (QTT) representations to align image hierarchies with qubit registers, introducing sequential isometric compilation, disentangled parallel core encoding, and a unitary-aware optimization paradigm that directly parameterizes tensor cores as hardware-efficient learnable block unitaries for zero-synthesis, ultra-shallow quantum circuit generation.**

## Method

### Overall Architecture
The TNQE pipeline is divided into two decoupled stages: multi-scale classical tensor decomposition and quantum circuit compilation. Given a compressible image $x \in \mathbb{R}^{s \times s}$ with $s = 2^L$, mode quantization recursively decomposes physical dimensions into binary factors and groups corresponding hierarchical scales across spatial coordinates, casting the image into an $L$-core Quantized Tensor Train (QTT) representation. Next, TNQE provides three distinct quantum circuit compilation pipelines:
1. **TNQE-full**: Reshapes the QTT cores into an MPS, brings them into a right-canonical form via an SVD sweep, extracts isometries, and applies orthonormal completion to build local unitaries executed in sequential topological order;
2. **TNQE-core**: Normalizes each QTT core as an independent state vector prepared on disjoint qubit registers using local amplitude encoding, completely eliminating inter-core entangling gates to achieve a shallow, parallelizable circuit;
3. **TNQE-unitary** (primary contribution): Bypasses post hoc unitary synthesis entirely by parameterizing each tensor core as a learnable block unitary comprising single-qubit rotations and fixed hardware-efficient entanglers, optimized in classical space via KL divergence to directly output physical gate parameters.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["High-Dimensional Classical Image<br/>s × s, s = 2^L"] --> B["Mode Quantization & Grouping<br/>2L-dimensional QTT hypercube"]
    B --> C{"Encoding Strategy Selection"}
    C -->|SVD & Post-hoc Synthesis| D["1. Right-Canonical Isometric Decomposition<br/>Right-to-left SVD with Gram-Schmidt completion"]
    C -->|Disentangled Parallelism| E["2. Disjoint Core-Wise Register Encoding<br/>Local amplitude encoding per core, zero cross-gates"]
    C -->|Unitary-Aware Prior| F["3. Unitary-Aware Parameterized Block Unitaries<br/>RY-RZ rotations + hardware-efficient CNOTs"]
    D --> G["Sequential Global Entangled Circuit<br/>Synthesized via QSD, depth O(4 r^2 log s)"]
    E --> H["Parallel Modular Shallow Circuit<br/>Independent sub-circuits, depth O(4 r^2)"]
    F --> I["End-to-End Direct Executable Circuit<br/>Zero gate synthesis overhead, depth O(N_l log s)"]
```

### Key Designs

**1. Right-Canonical Isometric Decomposition: Exact norm-preserving unitary embedding from tensor cores**  
Standard tensor network decompositions do not inherently satisfy quantum unitary constraints, causing norm drift or unphysical states upon compilation. TNQE-full addresses this by executing an exact right-to-left SVD sweep across the MPS tensors $A^{(k)} \in \mathbb{C}^{r_{k-1} \times d \times r_k}$. By reshaping each tensor into $\mathbf{A}^{(k)} \in \mathbb{C}^{r_{k-1} \times (d r_k)}$ and absorbing non-isometric singular factors into the adjacent left neighbor $\mathbf{A}^{(k-1)}$, all cores for $k \ge 2$ satisfy the strict right-isometric condition $\mathbf{A}^{(k)} (\mathbf{A}^{(k)})^\dagger = I_{r_{k-1}}$. The global state norm depends strictly on the first core $\mathbf{A}^{(1)}$, which is scaled to enforce $\|\psi\|=1$. To realize the resulting isometry $V^{(k)} \equiv (\mathbf{A}^{(k)})^\dagger \in \mathbb{C}^{m \times n}$ ($m = d r_k, n = r_{k-1}$) on quantum hardware, Gram-Schmidt orthogonalization constructs an orthonormal complement $W^{(k)} \in \mathbb{C}^{m \times (m-n)}$ satisfying $(V^{(k)})^\dagger W^{(k)} = 0$, assembling a full unitary operator:
$$U^{(k)} = \begin{bmatrix} V^{(k)} & W^{(k)} \end{bmatrix} \in \mathbb{C}^{m \times m}$$
When acting on ancilla initialized to $|0\rangle$, this ensures that quantum execution exactly replicates the multi-linear contraction of the underlying tensor network.

**2. Disjoint Core-Wise Register Encoding: Eliminating inter-core entanglement for modular parallelism**  
On noisy quantum processors, long-range entangling operations across large qubit registers act as the dominant catalyst of decoherence and gate infidelities. TNQE-core departs from the convention of preparing a single globally entangled state. Each QTT core $\mathcal{A}^{(k)}$ is flattened into a vector of length $4 r_{k-1} r_k$, zero-padded to the nearest power of two $N_k$, normalized to form $|\psi_k\rangle = \mathbf{v}^{(k)} / \|\mathbf{v}^{(k)}\|_2$, and loaded onto a dedicated register of $\log_2(N_k)$ qubits using standard amplitude encoding:
$$|\Psi\rangle = \bigotimes_{k=1}^L |\psi_k\rangle$$
Because no CNOT or multi-qubit entangling gates exist between distinct registers, the entire circuit decouples into independent sub-circuits that can be simultaneously executed across hardware partitions. The global circuit depth is bounded by the maximum sub-circuit depth $O(4 r^2)$, completely decoupled from the exponential scaling of the overall image Hilbert space.

**3. Unitary-Aware Parameterized Block Unitaries: Direct gate compilation without post hoc synthesis**  
While isometric completion produces exact unitary matrices, synthesizing them into discrete quantum gates via Quantum Shannon Decomposition (QSD) yields substantial gate depth. TNQE-unitary eliminates the conversion stage entirely by restricting the parameter space of each tensor core to a pre-structured, hardware-efficient ansatz:
$$U^{(k)}(\theta^{(k)}) = \prod_{\ell=1}^{N_\ell} \left( U_e \cdot \bigotimes_{q=0}^{N_b+1} R_Z(\beta_{\ell,q}^{(k)}) R_Y(\alpha_{\ell,q}^{(k)}) \right)$$
where $U_e$ consists of a fixed lattice of bond-to-bond, bond-to-physical, and physical-to-physical CNOT gates. Because any single-qubit unitary can be fully spanned by Euler rotations using only $R_Y$ and $R_Z$, omitting $R_X$ avoids rotational redundancy. By extracting the leading $n$ columns $V^{(k)} = U^{(k)}(:, 0:n)$ as isometric tensor cores during classical contraction, unitary constraints are preserved by construction. Upon convergence, the optimized parameter set $\Theta$ maps directly to physical rotation angles on quantum hardware without any gate approximation or decomposition overhead.

### Loss & Training
For TNQE-full and TNQE-core, the classical QTT cores are optimized via the Adam optimizer with a learning rate of 0.01 for 2000 epochs under Mean Squared Error (MSE) loss.

For TNQE-unitary, optimization is conducted in classical tensor space under the Born probability convention ($|X_{ij}| \propto \sqrt{Y_{ij}}$), allowing direct image decoding from measurement shot counts without phase retrieval. The loss function minimizes the Kullback-Leibler (KL) divergence between the normalized target image distribution $p_Y$ and the reconstructed quantum probability distribution $p_X(\cdot; \Theta)$:
$$\mathcal{L}_{\mathrm{KL}}(\Theta) = \sum_{i,j} p_Y(i,j) \left[ \log p_Y(i,j) - \log p_X(i,j; \Theta) \right]$$
where $p_X(i,j; \Theta) = |X_{ij}(\Theta)|^2 / \sum_{i',j'} |X_{i'j'}(\Theta)|^2$. Training utilizes the AdamW optimizer with a maximum learning rate of 0.03, weight decay of $10^{-4}$, and a OneCycle learning rate scheduler over 1000 epochs. Because backpropagation proceeds via classical tensor contractions rather than simulated quantum circuit shots, the optimization is impervious to conventional quantum barren plateaus.

## Key Experimental Results

### Main Results
On the MNIST dataset ($32 \times 32$ zero-padded), quantum circuit resource overhead (Table 1) and approximation / semantic fidelity (Table 2) were benchmarked against exact amplitude encoding and automatic circuit encoding (AQCE).

| Encoding Method | Qubits | Circuit Depth | Unitary Matrices | CNOT Gates | Total Operators |
|:---|:---:|:---:|:---:|:---:|:---:|
| Amplitude Encoding (Baseline) | 10 | 2028 | 1023 | 1013 | 2036 |
| Automatic Encoding (AQCE) | 10 | 208 | 371 | 129 | 500 |
| **TNQE-full** ($r=4$) | 12 | 945 | 900 | 475 | 1375 |
| **TNQE-core** ($r=4$) | 26 | 116 | 219 | 193 | 412 |
| **TNQE-unitary** ($r=8, N_\ell=4$) | **13** | **81** | **100** | **120** | **220** |

Approximation fidelity and downstream classification accuracy using pre-trained frozen classifiers:

| Encoding Method | Recon. MSE ↓ | Recon. BCE ↓ | PSNR (dB) ↑ | SSIM ↑ | CNN Acc. (%) ↑ | MLP Acc. (%) ↑ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Amplitude Encoding (Sim. Noiseless) | 0.0000 | 0.0000 | $\infty$ | 1.0000 | 98.90 | 97.90 |
| Automatic Encoding (AQCE) | 0.0157 | 0.1475 | 18.37 | 0.8825 | 98.05 | 93.30 |
| **TNQE-full** | 0.0157 | 0.1296 | 18.68 | 0.9070 | 98.22 | 94.48 |
| **TNQE-core** | 0.0156 | 0.1293 | 18.69 | 0.9072 | 98.23 | 94.53 |
| **TNQE-unitary** | **0.0112** | **0.0923** | **20.58** | **0.9159** | **98.70** | **97.60** |

On real IBM Quantum processors (Heron architecture, 50,000 measurement shots per circuit), amplitude encoding collapsed due to deep circuit noise, whereas TNQE demonstrated robust noise resilience:

| Quantum Processor (QPU) | Amp. CNN (%) | Auto. CNN (%) | **TNQE (Ours) CNN (%)** | Amp. SSIM | **TNQE (Ours) SSIM** |
|:---|:---:|:---:|:---:|:---:|:---:|
| `ibm_torino` (Heron r1) | 13.0 | 81.0 | **91.0** | 0.0084 | **0.7357** |
| `ibm_fez` (Heron r2) | 13.0 | 78.0 | **95.0** | 0.0003 | **0.7737** |
| `ibm_boston` (Heron r3) | 10.0 | 87.0 | **95.0** | 0.0225 | **0.7894** |

### Ablation Study
Ablations on tensor bond dimension $r$ and circuit layer depth $N_\ell$ demonstrate explicit resource-fidelity control:

| Configuration | Parameter Value | Circuit (Qubits, Depth) | MSE ↓ | PSNR (dB) ↑ | SSIM ↑ | Key Observations |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **TNQE-unitary Rank** | $r=1$ | (10, 8) | 0.1626 | 8.21 | 0.1847 | Minimal rank lacks multi-scale expressiveness |
| ($N_\ell=4$ fixed) | $r=2$ | (11, 56) | 0.0450 | 13.78 | 0.6738 | Single bond qubit restores primary digit contours |
| | $r=4$ | (12, 61) | 0.0184 | 18.03 | 0.8559 | Fast convergence toward low-error regime |
| | $r=8$ (Default) | (13, 81) | 0.0112 | 20.58 | 0.9159 | Optimal fidelity-to-depth trade-off operating point |
| | $r=16$ | (14, 82) | 0.0083 | 21.85 | 0.9395 | Depth remains essentially flat; marginal fidelity gain |
| **TNQE-unitary Layers** | $N_\ell=1$ | (13, 21) | 0.0450 | 13.62 | 0.6942 | Ultra-shallow circuit preserves coarse topology |
| ($r=8$ fixed) | $N_\ell=2$ | (13, 41) | 0.0216 | 17.26 | 0.8405 | SSIM reaches 0.84 at a mere depth of 41 |
| | $N_\ell=4$ (Default) | (13, 81) | 0.0112 | 20.58 | 0.9159 | Primary benchmark setting |
| | $N_\ell=10$ | (13, 201) | 0.0026 | 27.82 | 0.9811 | Approaching near-exact reconstruction at 1/10 depth |
| | $N_\ell=20$ | (13, 401) | 0.0005 | 38.86 | 0.9966 | High-fidelity regime with MSE dropping to 0.0005 |

### Key Findings
- **Drastic circuit depth reduction**: TNQE-unitary achieves 0.04× the depth of amplitude encoding (depth 81 vs. 2028, a 96% reduction) while slashing total quantum operators from 2036 to 220.
- **Superior noise robustness on physical QPUs**: Under real hardware decoherence, amplitude encoding degrades to random guess accuracy (10%~13%), whereas TNQE-core sustains up to 95.0% downstream CNN classification accuracy without active quantum error mitigation.
- **High-resolution scalability**: While amplitude encoding experiences an exponential gate explosion beyond $16 \times 16$, TNQE scales logarithmically ($\log s$), demonstrating simulated quantum state preparation for $256 \times 256$ grayscale and RGB images.

## Highlights & Insights
- **Geometric synergy between QTT and qubits**: By pairing dyadic mode quantization with local qubit registers, QTT cores naturally reflect the spatial hierarchy of images without 1D boundary tearing.
- **Parameters-as-gates paradigm**: Parameterizing tensor cores directly with physical rotation angles inside the classical tensor network contraction eliminates the need for expensive post hoc quantum Shannon synthesis.
- **Barren-plateau-free classical training**: Because gradient optimization is computed classically over contracted tensor products rather than via noisy quantum shot sampling, training converges smoothly with minimal empirical variance.

## Limitations & Future Work
- **Reliance on input compressibility**: Low-rank QTT representations inherently assume multi-scale data compressibility. On high-frequency uniform random noise, reconstruction error plateaus.
- **Theoretical optimization landscape**: The convergence dynamics of block unitaries constrained on compact Lie groups $U(N)$ remain to be formalized mathematically.
- **Future directions**: Integrating hardware-specific qubit routing, incorporating device noise-aware loss functions, and extending the framework to state preparation in quantum generative adversarial networks (QGANs).

## Related Work & Insights
- **vs Amplitude Encoding**: Amplitude encoding is exact in noiseless theory but constructs dense $O(s^2)$ circuits that collapse on physical QPUs. TNQE trades negligible approximation error for a 96% depth reduction.
- **vs CNN Hybrid Encoding**: Feature-based hybrids discard full information and depend on classical decoders; TNQE retains full information and permits direct quantum state reconstruction via measurements.
- **vs Traditional MPS Encodings (Dilip et al., Jobst et al.)**: Prior MPS approaches disrupt 2D geometry via 1D patching and rely on deep post hoc synthesis; TNQE combines 2D QTT mode quantization with direct unitary-aware optimization.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of unitary constraints directly into tensor core parameterization for direct quantum compilation]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across simulations, $256 \times 256$ stress tests, and three real IBM Heron QPUs]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical derivations, comprehensive visual diagrams, and rigorous error analyses]
- Value: ⭐⭐⭐⭐⭐ [Resolves the critical data encoding bottleneck for near-term quantum machine learning on physical hardware]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] ATP: Adaptive Threshold Pruning for Efficient Data Encoding in Quantum Neural Networks](../../CVPR2025/physics/atp_adaptive_threshold_pruning_for_efficient_data_encoding_in_quantum_neural_net.md)
- [\[NeurIPS 2026\] Toward the Goldilocks: Blind Compression of Quantum States](https://en.papernotes.org/NeurIPS2026/physics/toward_the_goldilocks_blind_compression_of_quantum_states/)
- [\[NeurIPS 2026\] Random Neural Network Expressivity for Non-Linear Partial Differential Equations](https://en.papernotes.org/NeurIPS2026/physics/random_neural_network_expressivity_for_non-linear_partial_differential_equations/)
- [\[NeurIPS 2026\] Sparsely-Supervised Data Assimilation via Physics-Informed Schrödinger Bridge](https://en.papernotes.org/NeurIPS2026/physics/sparsely-supervised_data_assimilation_via_physics-informed_schr%C3%B6dinger_bridge/)
- [\[ICLR 2026\] AQER: A Scalable and Efficient Data Loader for Digital Quantum Computers](../../ICLR2026/physics/aqer_a_scalable_and_efficient_data_loader_for_digital_quantum_computers.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Training a Predictive Coding Network on ImageNet using Equilibrium Propagation
description: >-
  [NeurIPS 2026][Optimization][Equilibrium Propagation] First demonstration of training deep predictive coding networks with equilibrium propagation at full-scale ImageNet, achieving 13.23% Top-5 test error.
tags:
  - NeurIPS 2026
  - "Optimization"
  - Equilibrium Propagation
  - Predictive Coding Networks
  - Neuromorphic Computing
date: 2026-10-30
content_hash: 7d4a8e2b1c9f0a3e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/training_a_predictive_coding_network_on_imagenet_using_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/training_a_predictive_coding_network_on_imagenet_using_/) for clean math rendering, diagrams, and cross-venue search.

# Training a Predictive Coding Network on ImageNet using Equilibrium Propagation

**Conference**: NeurIPS 2026  
**arXiv**: [2606.03584](https://arxiv.org/abs/2606.03584)  
**Area**: Optimization  
**Keywords**: Equilibrium Propagation, Predictive Coding Networks, Physical Learning Algorithms, Energy-Based Models, Neuromorphic Computing  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/training_a_predictive_coding_network_on_imagenet_using_/](https://en.papernotes.org/NeurIPS2026/optimization/training_a_predictive_coding_network_on_imagenet_using_/)  

## TL;DR
This paper bridges Equilibrium Propagation (EP) and Predictive Coding Networks (PCNs) using a modified projected gradient descent (mod-PGD) scheme with asynchronous layer relaxation, successfully training a 10-layer convolutional PCN on full-scale ImageNet to achieve a 13.23% top-5 error rate, closely approaching backpropagation (12.20%).

## Background & Motivation
The surging computational and energy demands of modern deep learning have catalyzed intense exploration into alternative neuromorphic computing platforms and analog hardware. Within this landscape, "physical learning algorithms" have emerged as a prominent paradigm, leveraging intrinsic physical dynamics for both inference and parameter optimization. Equilibrium Propagation (EP) stands out as an energy-based contrastive learning framework capable of estimating cost gradients through infinitesimal perturbations across equilibrium states. However, practical applications of EP have historically remained confined to toy physical substrates—such as continuous Hopfield networks, resistive grids, and coupled oscillator systems—scaling at best to tiny datasets or heavily downsampled variants like ImageNet 32x32.

The fundamental impediment to scaling physical learning algorithms has been the difficulty in decoupling the intrinsic limitations of the EP framework from the expressivity and simulation bottlenecks of the underlying physical systems. Physical networks generally lack a direct structural mapping to standard deep convolutional architectures, require computationally expensive numerical solvers to reach equilibrium, and suffer from gradient estimation bias. Concurrently, Predictive Coding Networks (PCNs)—rooted in computational neuroscience—behave identically to standard feedforward networks at inference time, yet conventional PCN implementations rely almost exclusively on output clamping, similarly remaining stalled at Tiny ImageNet scale. Earlier attempts to integrate EP-style nudging into PCNs investigated only forward finite-difference schemes and yielded pessimistic conclusions, leaving open the broader question of whether non-backpropagation algorithms can truly scale to full-scale visual benchmarks.

This work adopts PCNs as an ideal decoupling platform: PCNs reach their free-phase equilibrium in a single forward pass without numerical relaxation, enabling a clean, direct benchmark against backpropagation. **Core idea: integrate Equilibrium Propagation with predictive coding networks via cross-entropy energy nudging, centered and random finite-difference schemes, and an inhibitory-buffered modified projected gradient descent (mod-PGD) equilibration schedule, breaking through the long-standing scalability ceiling to demonstrate the first successful training of deep convolutional PCNs on full-resolution ImageNet.**

## Method

### Overall Architecture
The framework formulates a deep feedforward convolutional architecture as an energy minimization system. For an input image $x$ and internal layer activations $h=(h_1, \ldots, h_L)$, the unsupervised PCN energy is defined as the sum of squared prediction errors between layer states and bottom-up predictions:
$$E_{\rm PCN}(\theta, x, h) = \frac{1}{2}\sum_{k=1}^L \|h_k - f_k(\theta_k, h_{k-1})\|^2$$
with $h_0 = x$. In the free phase (inference), the nudging parameter $\beta=0$. The global minimum energy is identically zero, and the equilibrium state is resolved in a single forward pass, perfectly matching standard neural network inference.

In the nudge phase (training), a supervised task loss $C(h_L, y)$ is introduced to define the total scalar energy: $F_{\rm PCN}(\theta, \beta, h) = E_{\rm PCN}(\theta, x, h) + \beta C(h_L, y)$. A non-zero nudging parameter $\beta$ applies an external pull on the output units, generating a top-down prediction error that cascades back through the network. The system undergoes modified projected gradient descent (mod-PGD) in the state space to settle into the nudged equilibrium state, after which synaptic weights are updated via local contrasts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input image x"] --> Free["Free-Phase Forward Inference<br/>Single forward pass reaches free equilibrium"]
    Free --> Nudge["Cost-Driven Energy Nudging<br/>Introduce task loss to induce top-down prediction error"]
    Nudge --> Dyn["Modified PGD with Asynchronous Relaxation<br/>Even/odd layer alternating dynamics reach nudge equilibrium"]
    Dyn --> Diff["Centered and Random Finite-Difference Updates<br/>Local Hebbian-like contrastive gradient estimation"]
    Diff --> Out["In-Place Synaptic Weight Update<br/>Matches backpropagation performance boundary"]
```

### Key Designs

**1. Cross-Entropy Energy Nudging: Escaping the Clamping Expressivity Bottleneck**
Conventional PCN algorithms enforce hard boundary clamping on output units: $h_{\rm out}^\beta = (1-\beta)h_{\rm out}^0 + \beta y$. Clamping lacks an explicit objective function, and parameter updates do not strictly correspond to gradient descent on any scalar cost, leading to severe gradient mismatch on multi-class visual tasks. In contrast, EP introduces task supervision directly as an additive energy term $\beta C(h_L, y)$, driving output dynamics via $h_L \leftarrow a_L - \beta \frac{\partial C}{\partial h_L}$. Incorporating cross-entropy loss (CE-Nudge) instead of mean-squared error (MSE) produces a dynamically scaled error signal that counteracts gradient attenuation in deep networks, unlocking superior accuracy on complex classification tasks.

**2. Modified Projected Gradient Descent (mod-PGD) with Asynchronous Traversal: Inhibitory Buffering Against Divergence**
During nudge-phase equilibration, standard PGD on ReLU hidden layers follows $h_k \leftarrow \text{ReLU}(\text{ReLU}(a_k) + \Delta_k)$, where $a_k$ is the bottom-up pre-activation and $\Delta_k = \frac{\partial \epsilon_{k+1}^2}{\partial h_k}$ is the top-down feedback signal. When a neuron is inhibited from below ($a_k < 0$), even tiny positive top-down feedback ($\Delta_k > 0$) abruptly activates the neuron in standard PGD, causing instability and training divergence (NaN). The proposed modified PGD (mod-PGD) replaces this update with:
$$h_k \leftarrow \text{ReLU}\left(a_k + \frac{\partial \epsilon_{k+1}^2}{\partial h_k}\right)$$
In mod-PGD, negative bottom-up pre-activation serves as an inhibitory buffer, keeping the unit inactive unless top-down feedback is sufficiently strong to overcome local inhibition. Furthermore, rather than updating all layers synchronously, an asynchronous scheme updates even-indexed layers first, followed by odd-indexed layers, accelerating signal propagation by two layers per relaxation step.

**3. Single-Phase Random Scheme and High-Precision Centered Scheme: Balancing Efficiency and Accuracy**
At equilibrium, gradients are extracted via finite-difference approximations. While the centered scheme evaluates both positive and negative perturbations ($h_\star^{+\beta}$ and $h_\star^{-\beta}$) to achieve an $O(\beta^2)$ truncation error, this work demonstrates that the random scheme (sampling the sign of $\beta$ randomly per sample) remains remarkably competitive. Because the PCN energy derivative at the free state vanishes identically ($\frac{\partial F}{\partial \theta}(\theta, 0, h_\star^0) = 0$), the random scheme requires only a single nudged phase per training step, effectively halving computational overhead while matching full-scale ImageNet accuracy within 0.8%.

**4. Convolutional Topology and Residual Skip-Connection Generalization**
To support realistic vision benchmarks, PCN energy dynamics are systematically derived for 2D convolutions, max pooling, and downsampling layers, computing exact local transpose-convolution error flows during relaxation. To verify scalability to modern non-sequential architectures, the framework incorporates $1 \times 1$ strided convolutional skip connections between layers 2-to-5 and 5-to-8 (VGG10Skip), integrating residual error paths into the global scalar energy and proving compatibility with directed acyclic computation graphs.

### Loss & Training
Hyperparameters are optimized via a decoupled two-stage schedule: shared hyperparameters (momentum 0.9, weight decay $2 \times 10^{-4}$, cosine annealing scheduler, batch size 256) are tuned on backpropagation, followed by calibrating EP-specific parameters. For full-scale ImageNet training, nudging strength is set to $\beta=0.05$, the relaxation horizon is set to $K=10$ iterations (matching the minimum propagation depth of a 10-layer network), and mod-PGD is trained end-to-end for 50 epochs.

## Key Experimental Results

### Main Results
The primary benchmark evaluates a 10-layer convolutional PCN (VGG10) on full-scale ImageNet (1.28M images, 1000 classes, $224 \times 224$ resolution), alongside prior PCN and EP benchmarks and the backpropagation baseline.

| Dataset | Model / Algorithm | Scale & Resolution | Top-1 Error (%) | Top-5 Error (%) |
|---|---|---|---|---|
| Tiny ImageNet | Pinchetti et al. (2024) [PCN] | 100K, 64x64, 200 classes | 58.85 | 33.75 |
| Tiny ImageNet | Qi et al. (2025) [PCN] | 100K, 64x64, 200 classes | 44.69 | 20.70 |
| ImageNet 32x32 | Laborieux & Zenke (2022) [EP] | 1.28M, 32x32, 1000 classes | 63.50 | 39.20 |
| ImageNet 32x32 | Høier et al. (2023) [EP] | 1.28M, 32x32, 1000 classes | 58.52 | 35.10 |
| ImageNet 32x32 | Nest & Ernoult (2024) [EP] | 1.28M, 32x32, 1000 classes | 54.00 | 30.00 |
| **ImageNet (Full-size)** | **VGG10 + EP (Random scheme)** | **1.28M, 224x224, 1000 classes** | **34.73** | **14.02** |
| **ImageNet (Full-size)** | **VGG10 + EP (Centered scheme)** | **1.28M, 224x224, 1000 classes** | **33.81** | **13.23** |
| ImageNet (Full-size) | VGG10 + BP (Baseline) | 1.28M, 224x224, 1000 classes | 32.35 | 12.20 |
| ImageNet (Full-size) | VGG10Skip + EP (Centered scheme) | 1.28M, 224x224, 1000 classes | 33.92 | 13.32 |
| ImageNet (Full-size) | VGG10Skip + BP (Skip baseline) | 1.28M, 224x224, 1000 classes | 32.40 | 12.10 |

### Ablation Study
The ablation evaluates state relaxation dynamics (mod-PGD vs standard PGD) and relaxation iterations $K$ across multiple benchmark datasets under MSE-Nudge on VGG5.

| Dynamics Configuration | Iterations $K$ | CIFAR-10 Top-1 Error (%) | CIFAR-100 Top-1 Error (%) | ImageNet 32x32 Top-1 Error (%) | Note |
|---|---|---|---|---|---|
| mod-PGD (Ours) | K = 5 | **7.82 ± 0.14** | **30.13 ± 0.08** | **70.82 ± 0.20** | Stable convergence, prevents excessive top-down excitation |
| Standard PGD | K = 5 | 22.97 ± 0.30 | 30.47 ± 0.09 | 71.38 ± 0.19 | Diverges on CIFAR-10 during training (NaN) |
| Standard PGD | K = 10 | 7.86 ± 0.09 | 30.20 ± 0.27 | 71.30 ± 0.11 | Requires double the relaxation budget to avoid instability |
| CE-Nudge + Centered | K = 5 | 9.70 ± 0.20 | 34.70 ± 0.10 | 60.00 ± 0.10 | Cross-entropy drops ImageNet 32x32 error by >10% |
| Output Clamping | K = 5 | - | ~35.00 | ~67.00 | Traditional clamping falls behind on large-scale tasks |

### Key Findings
- **Robustness of Inhibitory Buffering**: Without bottom-up buffering, standard PGD triggers catastrophic activation flips under small iteration budgets ($K=5$), causing numeric explosion on CIFAR-10. mod-PGD completely suppresses this vulnerability.
- **Impact of Objective Function**: While MSE and CE nudging show comparable accuracy on CIFAR datasets, CE-Nudge outperforms MSE and clamping by over 10% on ImageNet 32x32 and full ImageNet, proving that flexible cost function choice is vital for scaling.
- **Competitiveness of the Random Scheme**: On full-scale ImageNet, the single-phase random scheme reaches 14.02% top-5 error—only 0.79% behind the two-phase centered scheme and comfortably outperforming the landmark AlexNet benchmark (15.3%)—demonstrating practical viability for hardware with tight latency constraints.

## Highlights & Insights
- **Decoupling Algorithm from Substrate**: By establishing that EP trains deep PCNs smoothly on full-scale ImageNet, this work refutes the assumption that physical contrastive learning cannot handle complex real-world data, clarifying that prior bottlenecks stemmed from physical hardware constraints rather than EP theory.
- **Inhibitory Buffer Mechanism**: mod-PGD preserves unactivated pre-activation as a natural resistance to top-down feedback, echoing neurobiological hyperpolarization while mathematically stabilizing discrete-time relaxation.
- **Scaling in the Infinitesimal Regime**: Successful training with nudging strength as low as $\beta \approx 0.0002$ demonstrates that physical systems with high dynamic range can reliably approximate exact gradient descent without large boundary distortions.

## Limitations & Future Work
- **Residual Accuracy Gap**: A modest ~1.0% top-5 accuracy gap remains between centered EP (13.23%) and backpropagation (12.20%), pointing to subtle gradient attenuation over iterative relaxations.
- **Digital Simulation Wall-Clock Cost**: On GPUs, simulating iterative state relaxation across $K=10$ steps inflates training wall-clock time by $2\times\text{--}3\times$ compared to standard backpropagation, requiring dedicated analog neuromorphic hardware to realize true energy advantages.
- **Advanced Architecture Exploration**: The study does not evaluate Batch Normalization or Vision Transformers, where tracking dynamic running statistics during non-feedforward relaxation presents an open algorithmic challenge.

## Related Work & Insights
- **vs. Pinchetti et al. (2024)**: Prior PCN scaling relied on output clamping and tiny-step momentum gradient descent on Tiny ImageNet; this work transitions to EP's energy-nudging framework, unlocking full-scale ImageNet.
- **vs. Millidge et al. (2023)**: Earlier theoretical unifications evaluated only forward finite-difference schemes and deemed EP inferior to standard PCNs; this work demonstrates that centered, backward, and random schemes enable EP to surpass traditional PCNs.
- **vs. Laborieux et al. (2021) & Nest & Ernoult (2024)**: Previous EP scaling was restricted to Hopfield networks and 32x32 downsampled images; this paper scales EP to deep convolutional and residual PCNs on 224x224 images.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First demonstration of both predictive coding networks and equilibrium propagation at full-scale ImageNet.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive sensitivity analysis across five datasets, testing difference schemes, cost functions, relaxation dynamics, and architectures.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from probabilistic foundations and energy formulation to practical algorithmic modifications and empirical validation.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational milestone and validation benchmark for neuromorphic computing and non-backpropagation learning algorithms.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Propagation of Chaos in Contextual Flow Maps](../learning_theory/propagation_of_chaos_in_contextual_flow_maps.md)
- [\[NeurIPS 2026\] Predictive Geometry of Hidden Trajectories in Transformers](https://en.papernotes.org/NeurIPS2026/interpretability/predictive_geometry_of_hidden_trajectories_in_transformers/)
- [\[ICLR 2026\] Stable and Scalable Deep Predictive Coding Networks with Meta-Prediction Errors](../../ICLR2026/others/stable_and_scalable_deep_predictive_coding_networks_with_meta-prediction_errors.md)
- [\[NeurIPS 2026\] Network of Theseus (like the ship)](https://en.papernotes.org/NeurIPS2026/model_compression/network_of_theseus_like_the_ship/)
- [\[NeurIPS 2026\] Network Intervention by Polling Strategic Agents](https://en.papernotes.org/NeurIPS2026/optimization/network_intervention_by_polling_strategic_agents/)

</div>

<!-- RELATED:END -->

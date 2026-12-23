---
title: >-
  [Paper Note] Grokking or Glitching? How Low-Precision Drives Slingshot Loss Spikes
description: >-
  [NeurIPS 2026][Optimization][Slingshot Mechanism] The paper proves that periodic slingshot loss spikes in unregularized long-term training stem from floating-point absorption errors breaking the cross-entropy gradient zero-sum constraint, triggering an anti-parallel exponential explosion of classifier and feature means (Numerical Feature Inflation) that ultimately erupts under amplified Adam step sizes.
tags:
  - "NeurIPS 2026"
  - "Optimization"
  - "Slingshot Mechanism"
  - "Floating-Point Precision"
  - "Absorption Error"
  - "Neural Collapse"
  - "Numerical Feature Inflation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/grokking_or_glitching_how_low_precision_drives_slingshot_loss_spikes/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/grokking_or_glitching_how_low_precision_drives_slingshot_loss_spikes/) for clean math rendering, diagrams, and cross-venue search.

# Grokking or Glitching? How Low-Precision Drives Slingshot Loss Spikes

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06152](https://arxiv.org/abs/2605.06152)  
**Code**: [https://github.com/google-deepmind/nanodo](https://github.com/google-deepmind/nanodo)  
**Area**: Optimization  
**Keywords**: Slingshot Mechanism, Floating-Point Precision, Absorption Error, Neural Collapse, Numerical Feature Inflation  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/grokking_or_glitching_how_low_precision_drives_slingshot_loss_spikes/](https://en.papernotes.org/NeurIPS2026/optimization/grokking_or_glitching_how_low_precision_drives_slingshot_loss_spikes/)  

## TL;DR
The paper proves that periodic slingshot loss spikes in unregularized long-term training stem from floating-point absorption errors breaking the cross-entropy gradient zero-sum constraint, triggering an anti-parallel exponential explosion of classifier and feature means (Numerical Feature Inflation) that ultimately erupts under amplified Adam step sizes.

## Background & Motivation
In neural network training and the study of grokking under unregularized settings, models frequently exhibit an intriguing periodic instability long after reaching 100% training accuracy: the norms of penultimate-layer features and final classifier weights inflate exponentially, followed by an abrupt, massive loss spike back toward random-guessing levels, after which generalization improves in stepwise jumps. This behavior, known as the "Slingshot Mechanism", has long been treated by the community as an intrinsic optimization phenomenon. Prior accounts typically attributed it to the Edge of Stability (EOS) where optimizers cross curvature boundaries on the loss surface, or to the intrinsic dynamics of adaptive optimizers like Adam interacting across multi-scale gradients.

However, standard continuous optimization theory directly clashes with these empirical observations. Under cross-entropy loss without explicit weight decay, as predictions approach one-hot targets, the maximum eigenvalue of the Hessian matrix $\lambda_{\max}$ provably vanishes toward zero. The asymptotic loss landscape becomes extremely flat rather than sharp, ruling out the curvature-driven progressive sharpening required by classical EOS. Furthermore, while lower numerical precision had been empirically noted to worsen these spikes and recent work identified "Softmax Collapse" (SC)—where absorption errors round the correct-class gradient strictly to zero—prior literature viewed SC merely as a roadblock halting generalization or saw Slingshots as an optimization escape response, failing to establish the true causal trigger.

This paper identifies the root cause in the foundational arithmetic of modern deep learning: finite floating-point precision in cross-entropy computation. In exact arithmetic, cross-entropy gradients across all class rows of the final classifier satisfy a strict zero-sum constraint, keeping the global classifier center stationary. Once high-confidence training triggers Softmax Collapse, the correct-class gradient vanishes while incorrect classes maintain tiny non-zero residuals, shattering this zero-sum invariance. **Core idea: floating-point absorption error breaks the cross-class gradient zero-sum constraint, driving an anti-parallel positive feedback loop between global classifier and feature means (Numerical Feature Inflation, $\mathcal{NFI}$) that forces exponential norm inflation until outlier margin collapse abruptly restores gradients into an amplified Adam step size, exploding the loss.**

## Method

### Overall Architecture
The paper formulates a complete causal loop running from low-level floating-point roundoff to macro-level loss spikes. The dynamics unfold through three interconnected phases: high-confidence Softmax Collapse, the Numerical Feature Inflation ($\mathcal{NFI}$) feedback loop, and outlier margin breakdown that triggers the Adam-amplified loss explosion.

As training enters the terminal phase, the network geometry settles into Neural Collapse (NC), where intra-class features collapse to class means arranged as a Simplex Equiangular Tight Frame (ETF). When prediction confidence grows such that the margin between the correct logit and incorrect logits exceeds the mantissa absorption threshold, the Log-Sum-Exp operator rounds the correct-class probability residual to zero. This breaks the algebraic cancellation across classes: the non-zero gradients on incorrect classes impart a persistent drift to the classifier centroid toward the negative feature mean. In reverse, this centroid drift biases feature updates back toward the negative classifier centroid. The resulting discrete dynamical system has a dominant eigenvalue strictly greater than 1, driving both centroids to align anti-parallelly and inflate exponentially. As this drift continues, outlier training samples closer to the decision boundary lose their margin and fall below the absorption threshold, suddenly reviving the correct-class gradient into an Adam optimizer whose second-moment accumulator has decayed to near-zero, delivering an enormous parametric shock that destroys the representation and spikes the loss.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Late High-Confidence Regime<br/>Logit margin exceeds mantissa threshold"] --> B["Floating-Point Absorption & Zero-Sum Violation<br/>Correct gradient rounds to 0, residual on incorrect"]
    B --> C["Numerical Feature Inflation (NFI)<br/>Anti-parallel exponential surge of classifier & feature means"]
    C --> D["Margin Fragility & Gradient Re-emergence<br/>Outlier samples drop below threshold, gradient returns"]
    D --> E["Adam Effective Step-Size Explosion<br/>Near-zero second moment delivers massive shock"]
```

### Key Designs

**1. Floating-point absorption and zero-sum violation: broken cancellation induces directional drift**  
In exact real-number arithmetic, the gradient of the cross-entropy loss $\mathcal{L}$ with respect to the classifier weight vector $\bm{W}_k$ for a sample with feature $\bm{h}$ is $\nabla_{\bm{W}_k}\mathcal{L} = (\hat{y}_k - y_k)\bm{h}$. Summing across all $K$ classes reveals a strict zero-sum constraint:
$$\sum_{k=1}^K \nabla_{\bm{W}_k}\mathcal{L} = \left(\sum_{k=1}^K \hat{y}_k - \sum_{k=1}^K y_k\right)\bm{h} = (1 - 1)\bm{h} = \mathbf{0}$$
Consequently, the global classifier centroid $\bm{W}_G = \frac{1}{K}\sum_k \bm{W}_k$ receives zero net gradient and remains static. However, under IEEE 754 floating-point arithmetic (e.g. Float32 with mantissa bits $p=24$), when the logit margin satisfies $z_r - \max_{k \neq r} z_k > (p-1)\ln 2 \approx 15.94$, absorption error truncates the Log-Sum-Exp denominator. The backpropagated gradient for the correct class $r$ becomes strictly $g_r = \hat{y}_r - 1 = e^{z_r - z_r} - 1 = 0$, while incorrect classes maintain tiny positive gradients $g_k = e^{z_k - z_r} > 0$. The cross-class gradient sum collapses to $\sum_k \nabla_{\bm{W}_k}\mathcal{L} \xrightarrow{SC} \sum_{k \neq r}\hat{y}_k \bm{h} = \epsilon \bm{h}$, where $\epsilon = \sum_{k \neq r}\hat{y}_k > 0$. Averaging over a class-balanced batch with feature mean $\bm{\mu}_G$, this introduces a systematic, uncancelled drift on $\bm{W}_G$:
$$\mathbb{E}_{\mathcal{B}}[\Delta \bm{W}_G] = -\frac{\eta \epsilon}{K}\bm{\mu}_G$$

**2. Numerical Feature Inflation (NFI): positive feedback and anti-parallel exponential growth**  
When the centroid $\bm{W}_G$ drifts away from zero, the classifier decomposes into $\bm{W}_k = \bm{W}_G + \bm{W}_k^*$, where the centered weights $\bm{W}_k^*$ maintain ETF alignment orthogonal to $\bm{W}_G$. When backpropagating to the penultimate feature layer, the feature gradient is $\nabla_{\bm{h}}\mathcal{L} = \sum_k (\hat{y}_k - y_k)(\bm{W}_G + \bm{W}_k^*)$. Under Softmax Collapse, because the centered ETF weights cancel out, the projection of the feature gradient onto the drift direction evaluates directly to:
$$\text{Proj}_{\bm{W}_G}(\nabla_{\bm{h}}\mathcal{L}) = \epsilon \bm{W}_G$$
This means updating features via $\bm{h} \leftarrow \bm{h} - \eta \nabla_{\bm{h}}\mathcal{L}$ pulls the batch feature mean $\bm{\mu}_G$ toward $-\bm{W}_G$. Because $\Delta \bm{W}_G \propto -\bm{\mu}_G$ and $\Delta \bm{\mu}_G \propto -\bm{W}_G$, the coupled updates form a linear dynamical system:
$$\begin{bmatrix}\bm{W}_G^{(t+1)} \\ \bm{\mu}_G^{(t+1)}\end{bmatrix} = \begin{bmatrix} I & -\frac{\eta\epsilon}{K} I \\ -\eta\epsilon I & I \end{bmatrix} \begin{bmatrix}\bm{W}_G^{(t)} \\ \bm{\mu}_G^{(t)}\end{bmatrix}$$
The dominant eigenvalue of this system is $\lambda_1 = 1 + \eta\epsilon/\sqrt{K} > 1$, whose corresponding eigenvector satisfies $\bm{W}_G = -\frac{1}{\sqrt{K}}\bm{\mu}_G$. Over extended training steps, the cosine similarity between $\bm{W}_G$ and $\bm{\mu}_G$ asymptotically approaches $-1$ (strictly anti-parallel), while their norms compound exponentially at the rate $(1 + \eta\epsilon/\sqrt{K})^t$.

**3. Margin fragility and gradient re-emergence: Adam amplification triggers the Slingshot**  
During the exponential inflation phase, the drift speed along $\bm{\mu}_G$ is proportional to each sample's residual error $\epsilon_i$. Outlier samples closer to the decision boundary carry larger residuals and drift faster along $\bm{\mu}_G$, causing intra-class variance to grow until it rivals inter-class separation. Eventually, the margin $z_r - \max_{k \neq r} z_k$ for these vulnerable samples contracts below the critical threshold $(p-1)\ln 2$, causing the correct-class gradient to abruptly re-emerge from exactly zero to a finite magnitude ($\ge 1.19 \times 10^{-7}$). Because the network spent prolonged epochs in the silent regime, Adam's second-moment accumulator $v_t$ decayed towards its floor, elevating the effective learning rate ceiling to $\eta / \varepsilon_{\text{Adam}} = 10^{-3} / 10^{-8} = 10^5$. When the non-zero gradient strikes, Adam cannot adapt its moments instantaneously, producing a parameter update magnitude roughly 50 times larger than normal that knocks the weights out of the basin and spikes the loss.

### Loss & Training
Experiments are conducted under unregularized standard cross-entropy loss (weight decay = 0.0) optimized with Adam. For modular arithmetic, a 2-layer Transformer ($d_{model}=128$, $n_{head}=4$) and a 6-layer MLP are trained on division modulo $p=97$ for 100,000 steps. For CIFAR-10, 6-layer MLP, VGG11, ResNet18, and a 12-layer ViT (10M parameters) are trained for 10,000 epochs with base learning rate $\eta=10^{-3}$, $\beta_1=0.9$, $\beta_2=0.95$ (or $0.999$), and $\varepsilon_{\text{Adam}}=10^{-8}$.

## Key Experimental Results

### Main Results
The authors evaluated the presence of Slingshot loss spikes and $\mathcal{NFI}$ dynamics across multiple datasets, network architectures, and precision settings.

| Dataset / Task | Architecture | Slingshot Spike? | Key Dynamical Observations | Reference |
|---|---|---|---|---|
| Modular Division ($p=97$) | 2-layer Transformer | Yes | Recurrent loss spikes accompany stepwise jumps in test accuracy to 100% | Figure 6 |
| Modular Division ($p=97$) | 6-layer MLP | Yes | Exponential growth of last-layer norms prior to each loss spike | Figure 7 |
| CIFAR-10 Classification | 6-layer MLP | Yes | Anti-parallel alignment $\cos(\bm{W}_G, \bm{\mu}_G) \to -1$; correct logits turn negative | Figure 8 |
| CIFAR-10 Classification | VGG11 (no classifier BN) | Yes | Prolonged zero loss followed by violent spike; residual $\epsilon$ stagnates | Figure 9 |
| CIFAR-10 Classification | VGG11 (conv-only BN) | Yes | Downstream ReLU restores rank collapse, spikes persist | Figure 10 |
| CIFAR-10 Classification | ViT (12-layer, 10M) | Yes | Attention architecture undergoes identical $\mathcal{NFI}$ inflation and spikes | Figure 11 |
| CIFAR-10 Classification | ResNet18 | No | Fast residual decay $\epsilon(t) \propto 1/t$ suppresses exponential feedback | Figure 12 |

### Ablation Study
The paper systematically investigated interventions across floating-point precision, optimizer parameters, geometric projections, and normalization techniques to validate the causal chain.

| Configuration / Intervention | Stability & Dynamics Behavior | Mechanism Note |
|---|---|---|
| Baseline (Float32 Adam, $\varepsilon=10^{-8}$) | Recurrent loss spikes up to $10^0$ scale | Standard setting; triggers $\mathcal{NFI}$ and slingshot spikes |
| Logits/Loss cast to Float64 | Loss spikes completely eliminated (0 spikes) | Absorption threshold pushed to $2^{-52} \approx 2.22 \times 10^{-16}$, proving numerical origin |
| Zero-Sum Gradient Projection ($g \leftarrow g - \frac{1}{K}\sum g_k$) | Loss spikes completely eliminated | Restores cross-class zero-sum invariance, preventing centroid drift |
| Increased Adam damping ($\varepsilon=10^{-6}$) | Spike frequency substantially reduced | Lowers effective step-size upper bound $\eta/\varepsilon_{\text{Adam}}$ |
| Increased Adam damping ($\varepsilon=10^{-5}$) | Loss spikes completely eliminated | Caps effective step size below destabilizing threshold |
| LayerNorm before classifier | Spikes accelerate; norms surge in stepwise bursts | Constraining feature norm makes angular drift breach threshold earlier |
| BatchNorm before classifier | Loss spikes completely eliminated | Centering batch features removes $\bm{\mu}_G$, cutting the feedback loop |
| Label Smoothing ($\alpha > 0$) | Eliminates $\mathcal{NFI}$ spikes, introduces EOS oscillations | Caps logit growth, but keeps Hessian $\lambda_{\max} > 0$, entering true EOS |

### Key Findings
- **Theoretical update magnitude matches empirical measurement**: The analytic estimate of Adam's step size upon gradient re-emergence is $\eta \frac{m_t}{\sqrt{v_t}+\varepsilon} \approx 4 \times 10^{-4}$. Empirical measurements of parameter updates at the spike epoch show the distribution splitting into two sharp, symmetric modes centered at $+4 \times 10^{-4}$ and $-4 \times 10^{-4}$ (compared to background updates of $\sim 1 \times 10^{-5}$), confirming the quantitative accuracy of the mechanism.
- **ResNet18 escapes Slingshot via convergence speed**: The emergence of exponential $\mathcal{NFI}$ requires $\epsilon(t)$ to remain quasi-constant. ResNet18 optimizes rapidly enough that $\epsilon(t)$ decays as $\mathcal{O}(1/t)$ or faster, reducing cumulative growth to sub-exponential and bypassing the instability window.
- **Slingshots act as implicit perturbations aiding Grokking**: In algorithmic tasks like modular division, each precision-driven loss spike operates as a large structured perturbation, knocking the model out of sharp overfitted local minima and steering it toward flatter, generalizable representations.

## Highlights & Insights
- **Reframing an optimization mystery as a precision glitch**: Demonstrates that the Slingshot Mechanism is not an intrinsic property of deep optimization landscapes or adaptive algorithms, but an artifact of IEEE 754 floating-point absorption in cross-entropy loss computation that vanishes in Float64.
- **Uncovering the anti-parallel feature-classifier feedback loop**: Proves that under Neural Collapse, broken gradient symmetry drives the global classifier centroid and feature mean into an exact anti-parallel lock ($\cos \to -1$) with exponential norm inflation.
- **Pinpointing normalization subtleties**: Clarifies why LayerNorm (per-sample) fails to prevent—and in fact accelerates—slingshots, whereas BatchNorm applied immediately before the linear head strictly eliminates them by subtracting $\bm{\mu}_G$.

## Limitations & Future Work
- **Reliance on the Unconstrained Feature Model (UFM)**: The theoretical derivation assumes the penultimate layer features can be freely moved by gradients; in shallow networks or highly constrained architectures, inductive biases may limit feature mobility, explaining why slingshots are difficult to observe in very shallow models.
- **Complexity in Large Language Models**: In language modeling, natural token distributions follow Zipf's law; the inherent class imbalance generates a large non-zero embedding mean even without Softmax Collapse, creating distinct positive logit divergence that interacts differently with precision.
- **Risks for extreme low-precision training**: Modern pretraining increasingly targets FP8 and FP4 where mantissa precision drops to 2-3 bits. The threshold for absorption error drops drastically, making $\mathcal{NFI}$-like zero-sum violations a major latent hazard for large-scale training stability.

## Related Work & Insights
- **vs Thilak et al. [1] (Original Slingshot Paper)**: Attributed the phenomenon to adaptive optimizers traversing non-convex loss boundaries at the Edge of Stability; this work disproves the intrinsic explanation by showing that casting only the loss to Float64 eliminates spikes, and that vanilla GD with matched large step sizes reproduces the same spike timing.
- **vs Prieto et al. [5] (Softmax Collapse)**: Identified the zeroing of correct-class gradients under absorption error but hypothesized that Slingshot was an optimization reaction to escape collapse; this work identifies the crucial secondary effect—zero-sum violation driving $\mathcal{NFI}$—establishing a direct causal chain from SC to Slingshot.
- **vs Cohen et al. [3] (Edge of Stability, EOS)**: EOS requires progressive sharpening where Hessian curvature reaches $2/\eta$; this work proves that under cross-entropy loss with hard labels, the maximum Hessian eigenvalue asymptotically vanishes ($\lambda_{\max} \to 0$), establishing that Slingshots are fundamentally distinct from curvature-driven EOS.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decisively demystifies a prominent empirical puzzle with an elegant, rigorous numerical proof.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Validated across modular arithmetic, CV architectures (MLP, VGG, ResNet, ViT), and LLMs with tight quantitative alignment.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation with seamless transitions between theory and experiments.
- Value: ⭐⭐⭐⭐⭐ Provides crucial theoretical foundations for diagnosing late-stage training instability and designing safe low-precision (FP8/FP4) training recipes.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Adaptive Preconditioners Trigger Loss Spikes in Adam](../../ICML2026/optimization/adaptive_preconditioners_trigger_loss_spikes_in_adam.md)
- [\[NeurIPS 2026\] A Differentiable Interior-Point Method in Single Precision](a_differentiable_interior-point_method_in_single_precision.md)
- [\[ICLR 2026\] How does the optimizer implicitly bias the model merging loss landscape?](../../ICLR2026/optimization/how_does_the_optimizer_implicitly_bias_the_model_merging_loss_landscape.md)
- [\[NeurIPS 2026\] Two Speeds of Learning: A Representation-Readout Decomposition of Grokking and Double Descent](https://en.papernotes.org/NeurIPS2026/optimization/two_speeds_of_learning_a_representation-readout_decomposition_of_grokking_and_do/)
- [\[NeurIPS 2026\] The two clocks and the innovation window: When and how generative models learn rules](https://en.papernotes.org/NeurIPS2026/optimization/the_two_clocks_and_the_innovation_windowwhen_and_how_generative_models_learn_rul/)

</div>

<!-- RELATED:END -->

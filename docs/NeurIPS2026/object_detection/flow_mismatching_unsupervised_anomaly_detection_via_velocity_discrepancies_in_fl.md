---
title: >-
  [Paper Note] Flow Mismatching: Unsupervised Anomaly Detection via Velocity Discrepancies in Flow Matching Models
description: >-
  [NeurIPS2026][Object Detection][Anomaly Detection] Flow Mismatching presents an unsupervised industrial anomaly detection method that eliminates the reconstruction paradigm. Treating flow matching as geometric dynamics, it detects anomalies via local velocity discrepancies between the learned normal flow and the geometric path toward the test image, aggregating across multiple paths and time steps to produce sharp heatmaps and image-level scores.
tags:
  - "NeurIPS2026"
  - "Object Detection"
  - "Object Detection"
  - "Flow Matching"
  - "Velocity Discrepancy"
  - "Unsupervised Learning"
  - "No-Reconstruction Paradigm"
content_hash: 4afdd751f2eb4eb9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/object_detection/flow_mismatching_unsupervised_anomaly_detection_via_velocity_discrepancies_in_fl/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/object_detection/flow_mismatching_unsupervised_anomaly_detection_via_velocity_discrepancies_in_fl/) for clean math rendering, diagrams, and cross-venue search.

# Flow Mismatching: Unsupervised Anomaly Detection via Velocity Discrepancies in Flow Matching Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.23070](https://arxiv.org/abs/2605.23070)  
**OpenReview**: [https://openreview.net/forum?id=uo8TtP3G5g](https://openreview.net/forum?id=uo8TtP3G5g)  
**Code**: [https://github.com/chen-shengzhe/FlowMismatching](https://github.com/chen-shengzhe/FlowMismatching)  
**Area**: Object Detection  
**Keywords**: Anomaly Detection, Flow Matching, Velocity Discrepancy, Unsupervised Learning, No-Reconstruction Paradigm  
**Web**: [https://en.papernotes.org/NeurIPS2026/object_detection/flow_mismatching_unsupervised_anomaly_detection_via_velocity_discrepancies_in_fl/](https://en.papernotes.org/NeurIPS2026/object_detection/flow_mismatching_unsupervised_anomaly_detection_via_velocity_discrepancies_in_fl/)  

## TL;DR

Flow Mismatching bypasses generative reconstruction and memory bank paradigms by treating flow matching as geometric dynamics, directly probing local velocity discrepancies between the learned normal vector field and the geometric path toward a test image to produce robust pixel-level heatmaps and image-level anomaly scores.

## Background & Motivation

Industrial visual anomaly detection aims to reliably detect and localize subtle manufacturing defects where defective samples are scarce, diverse, and costly to miss. Because training data typically consist entirely of defect-free normal images, methods must learn representations of normal appearance in an unsupervised manner and flag deviations at test time. For years, the literature has been dominated by reconstruction paradigms (such as GANs, autoencoders, and diffusion models) and feature-matching paradigms (such as memory banks with patch retrieval built on pre-trained ViT or DINO features). However, reconstruction-based approaches frequently suffer from an "over-reconstruction" dilemma: expressive generative networks often reconstruct plausible defect patterns rather than removing them, thereby diminishing the reconstruction residual. Conversely, feature retrieval methods require massive memory banks, expensive nearest-neighbor searches, and heavy pre-trained backbones that limit standalone efficiency.

With the advent of continuous-time generative modeling, Flow Matching (FM) has offered a compelling geometric framework by regressing a deterministic velocity field that pushes probability distributions along continuous trajectories. However, existing FM-based anomaly detection methods largely treat the flow model as a density estimator (e.g., WT-Flow evaluating Gaussian energy on backward endpoints) or an iterative latent-code corrector solving test-time inverse problems (e.g., Reflect and D-Flow). These formulations either require costly multi-step numerical ODE integration and test-time back-propagation, or encounter high variance and numerical instability on high-resolution image manifolds.

This points to a fundamental question: since a flow matching model trained exclusively on normal images parameterizes the vector field of normal generative dynamics, why not probe this velocity field directly rather than integrating it to produce full reconstructions? When a test image contains abnormal defects, the geometric velocity transporting noise to the target image must force its way through non-normal regions, creating a stark directional and magnitude conflict against the model's normal-restoring velocity. **The core idea is to bypass reconstruction entirely and treat flow matching as geometric dynamics, directly detecting anomalies via local velocity discrepancies along affine paths from noise to the target image, weighted by inverse variance over time and aggregated conservatively across independent paths.**

## Method

### Overall Architecture

Flow Mismatching operates entirely through forward passes at inference time, without requiring test-time optimization, feature memory banks, or external feature extractors. Given a test image $y$, the system draws $K$ independent Gaussian seeds $x_0^k \sim \mathcal{N}(0, I)$ and constructs linear affine interpolation paths $x_t^k = (1-t)x_0^k + ty$. The geometric path velocity $g^k = y - x_0^k$ represents the exact transport direction toward target $y$, whereas the flow matching model outputs $v_\theta(x_t^k, t)$, capturing the learned normal feature dynamics.

Across a set of discrete interior time steps $\mathcal{T}$, the model measures per-pixel squared velocity residuals between the two fields. At each time step $t$, it applies a minimum aggregator across the $K$ paths to eliminate spurious seed-dependent responses. Finally, it aggregates across time using an inverse-variance weight $w(t)=t^2$ to produce the pixel-wise anomaly heatmap $H$, from which the image-level anomaly score $S$ is computed using the maximum value plus the average of the top 1% pixel scores.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input test image y"] --> Paths["Construct affine paths & geometric velocities<br/>Sample K noise seeds to form x_t and g=y-x_0"]
    Paths --> Model["Flow matching model forward pass<br/>U-Net predicts normal dynamics velocity v_θ(x_t, t)"]
    Model --> Mismatch["Per-pixel velocity discrepancy metric<br/>Compute Z_t = ||v_θ(x_t, t) - g||²"]
    Mismatch --> MinAgg["Conservative path aggregation<br/>Take per-pixel minimum across K paths to suppress false alarms"]
    MinAgg --> TimeAgg["Variance-weighted temporal fusion<br/>Apply w(t)=t² across interior time steps T"]
    TimeAgg --> Out["Output pixel-level heatmap H(i)<br/>and image-level anomaly score S"]
```

### Key Designs

**1. Affine path velocity discrepancy: bridging velocity residuals with posterior mean errors**

Conventional diffusion- or flow-based anomaly detection methods perform iterative numerical integration across dozens of steps to synthesize a reconstructed image $\hat{y}$ before calculating $\|y - \hat{y}\|$. Flow Mismatching proves that this multi-step reconstruction is analytically mirrored in the single-step velocity discrepancy. For any fixed time $t \in (0,1)$, consider the linear interpolation $x_t = (1-t)x_0 + ty$ and the geometric velocity $g(x_0, y, t) = \frac{d}{dt}x_t = y - x_0$. Assuming the model accurately approximates the oracle marginal velocity $v_p(t, x) = \mathbb{E}_p[y - x_0 \mid x_t = x]$, the conditional expectation under the normal distribution yields the deterministic link:

$$
y - \mu_p(x_t) = (1-t)\big((y - x_0) - v_p(t, x_t)\big)
$$

where $\mu_p(x_t) = \mathbb{E}_p[y \mid x_t]$ denotes the normal posterior mean. Taking the squared Euclidean norm gives $\|y - \mu_p(x_t)\|^2 = (1-t)^2 \|v_p(t, x_t) - (y - x_0)\|^2$. Consequently, the squared velocity residual $\|v_\theta(x_t, t) - (y - x_0)\|^2$ is an unnormalized, instantaneous manifestation of the endpoint reconstruction error. On normal regions, $v_\theta$ aligns closely with $y - x_0$; on anomalous regions, $y - x_0$ incorporates defective signals while $v_\theta$ pulls toward normal characteristics, producing strong local vector divergence. Averaging these squared norms over RGB color channels directly produces a localized anomaly response.

**2. Population mismatch decomposition: separating denoising error and Fisher divergence**

To establish why velocity discrepancies reliably isolate anomalies, the paper presents an exact decomposition of the population-weighted mismatch. Let $p$ be the normal data distribution, $q$ be the anomaly-bearing test distribution, and $s_{p_t} = \nabla \log p_t$ and $s_{q_t} = \nabla \log q_t$ denote the corresponding marginal score functions. Weighted by $t^2$, the expected velocity discrepancy under law $q$ decomposes as:

$$
t^2 \mathbb{E}_q\big[\|v_p(t, X_t) - (Y - X_0)\|_2^2\big] = \underbrace{\frac{t^2}{(1-t)^2} D_q(t)}_{\text{weighted denoising error}} + \underbrace{(1-t)^2 J(q_t \parallel p_t)}_{\text{Fisher divergence}}
$$

where $D_q(t) = \mathbb{E}_q\|Y - \mu_q(X_t)\|_2^2$ is the minimum mean squared error under $q$, and $J(q_t \parallel p_t) = \mathbb{E}_{X \sim q_t}\big[\|s_{q_t}(X) - s_{p_t}(X)\|_2^2\big]$ is the Fisher divergence between the test-conditioned path marginal and the normal marginal. This result illuminates the anomaly separation mechanism: on normal samples, the Fisher divergence vanishes and the mismatch reflects only irreducible, smooth denoising uncertainty. On anomalous samples, the Fisher divergence term activates sharply, inflating the mismatch specifically where score vectors disagree.

**3. Inverse-variance time weighting and late-time contraction**

The interpolation time $t \in (0,1)$ governs the noise scale at which the model is probed. Rescaling the state to $z_t = x_t / t = y + \frac{1-t}{t}x_0$ reveals that $z_t$ is an observation of $y$ perturbed by Gaussian noise with variance $\sigma_t^2 I = (\frac{1-t}{t})^2 I$. Near $t \to 0$, the effective noise variance is vast, yielding smooth but low-resolution velocity fields with higher semantic bias. Near $t \to 1$, the noise variance is minimal, providing sharp spatial localization that is nonetheless sensitive to Monte Carlo fluctuations. Applying generalized least squares (GLS) inverse-variance weighting in endpoint space dictates $w_y(t) \propto \frac{1}{\sigma_t^2} = \frac{t^2}{(1-t)^2}$.

When transferred to the velocity residual space, the prefactor $(1-t)^2$ cancels out cleanly, yielding the time weight:

$$
w(t) = t^2
$$

Moreover, because the posterior Bayes risk contracts as $D_q(t) \le d \frac{(1-t)^2}{t^2}$, the weighted denoising term satisfies $\frac{t^2}{(1-t)^2} D_q(t) \le d$ uniformly on $(0,1)$, preventing endpoint divergence. In practice, the discrete set of time steps is chosen as $\mathcal{T} = \{\frac{j}{T+1}\}_{j=1}^T$, naturally omitting the singular endpoints $t=0$ and $t=1$.

**4. Conservative path aggregation and exponential false-positive suppression**

Because the initial seed $x_0^k$ is drawn stochastically, an individual path can exhibit spurious local velocity deviations due to random noise alignment, creating false alarms. Rather than using an average aggregator that targets the unconstrained expected value, Flow Mismatching defaults to a minimum aggregator across $K$ independent seeds:

$$
\delta_t(i) = \min_{k \in [K]} Z_t^{(k)}(i) = \min_{k \in [K]} \|v_\theta(x_t^k, t)(i) - g^k(i)\|_2^2
$$

Statistically, if a normal pixel has a probability $r < 1$ of exceeding a decision threshold $\tau$ along a single path, the independent sampling across $K$ seeds drives the joint exceedance probability down to $r^K$. This consensus mechanism acts as an exponential filter against random noise: a pixel receives a high anomaly score only if the velocity disagreement persists consistently across all sampled trajectories.

### Loss & Training

The training stage strictly follows the standard continuous Conditional Flow Matching (CFM) objective, trained exclusively on uncorrupted normal images:

$$
\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{x_0 \sim \mathcal{N}(0,I),\, y \sim p_{\mathrm{data}},\, t \sim \mathcal{U}(0,1)}\left[\left\|v_\theta\big((1-t)x_0 + ty,\, t\big) - (y - x_0)\right\|_2^2\right]
$$

The velocity field is parameterized by a time-conditioned attention U-Net with 64 base channels, channel multipliers (1, 1, 2, 2, 4, 4), and multi-head self-attention applied at lower spatial resolutions (downsample factors 4, 8, 16, 32). The network is optimized using StableAdamW with AMSGrad, learning rate $1\times 10^{-4}$, weight decay $1\times 10^{-4}$, batch size 32, update RMS threshold 1.0, and 2000 training epochs on $128 \times 128$ images.

At inference time, the default budget uses $K=10$ paths and $T=10$ time steps ($K \times T = 100$ total forward passes per image). The image-level anomaly score combines the global maximum with the mean of the top 1% pixels: $S = \max_{i \in \Omega} H(i) + \frac{1}{|\Omega_{\text{top1\%}}|} \sum_{i \in \Omega_{\text{top1\%}}} H(i)$.

## Key Experimental Results

### Main Results

Evaluated across the standard industrial benchmarks MVTec-AD (15 categories) and VisA (12 categories), Flow Mismatching was benchmarked against prominent reconstruction-, diffusion-, and flow-based methods across 7 standard metrics.

**Table 1: Performance comparison against reconstruction- and diffusion-based anomaly detection baselines on MVTec-AD and VisA**

| Paradigm | Method | MVTec I-AUROC | MVTec I-AP | MVTec P-AUROC | MVTec P-AP | MVTec P-PRO | VisA I-AUROC | VisA I-AP | VisA P-AUROC | VisA P-AP | VisA P-PRO |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Distillation | RD4AD (CVPR'22) | 94.6 | 96.5 | 96.1 | 48.6 | 91.1 | 92.4 | 92.4 | 98.1 | 38.0 | 91.8 |
| Normalizing Flow | CFLOW-AD (WACV'22) | 92.7 | 97.2 | 95.8 | 46.8 | 89.0 | 87.2 | 89.5 | 97.8 | 34.2 | 87.3 |
| Memory/Reconstruction | UniAD (NeurIPS'22) | 96.5 | 98.8 | 96.8 | 43.4 | 90.7 | 88.8 | 90.8 | 98.3 | 33.7 | 85.5 |
| Discriminative | SimpleNet (CVPR'23) | 95.3 | 98.4 | 96.9 | 45.9 | 86.5 | 87.2 | 87.0 | 96.8 | 34.7 | 81.4 |
| Diffusion | DiAD (AAAI'24) | 97.2 | 99.0 | 96.8 | 52.6 | 90.7 | 86.8 | 88.3 | 96.0 | 26.1 | 75.2 |
| State Space | MambaAD (NeurIPS'24) | 98.5 | 99.5 | 97.7 | 56.1 | 93.6 | 94.3 | 94.5 | 98.5 | 39.4 | 91.0 |
| Transformer | ViTAD (CVIU'25) | 98.3 | 99.4 | 97.7 | 55.3 | 91.4 | 90.5 | 91.7 | 98.2 | 36.6 | 85.1 |
| Distilled Diffusion | AMDM / OmiAD (ICML'25) | 98.4 | 99.0 | 97.5 | 51.5 | 92.6 | 94.8 | 95.6 | 98.8 | 39.8 | 88.4 |
| **Velocity Dynamics** | **Ours (Flow Mismatching)** | **98.7** | **99.5** | **97.7** | **67.5** | **91.9** | **98.0** | **98.4** | **97.5** | **40.2** | **90.6** |

**Table 2: Controlled same-backbone comparison against flow matching (FM) methods on MVTec-AD**

| Paradigm | Method | I-AUROC | I-AP | I-F1-max | P-AUROC | P-AP | P-F1-max | P-PRO |
|---|---|---|---|---|---|---|---|---|
| Training Modification | Reflect (MICCAI'25) | 66.4 | 86.3 | 84.6 | 60.2 | 19.5 | 24.9 | 31.6 |
| Training Modification | TCCM (NeurIPS'25) | 53.6 | 77.7 | 85.1 | 73.0 | 23.1 | 28.8 | 49.9 |
| Training Modification | WT-Flow (arXiv'25) | 85.0 | 92.3 | 90.7 | 85.4 | 46.5 | 50.6 | 70.2 |
| Test-time Inference | D-Flow (ICML'24) | 75.3 | 88.1 | 88.3 | 87.1 | 37.6 | 41.8 | 62.3 |
| Test-time Inference | ReconFlow (Same-backbone reconstruction) | 91.8 | 97.2 | 94.3 | 92.4 | 53.8 | 56.1 | 72.7 |
| **Test-time Inference** | **Ours (Flow Mismatching)** | **98.7** | **99.5** | **97.7** | **97.7** | **67.5** | **64.8** | **91.9** |

### Ablation Study

**Table 3: Inference compute scaling ablation across paths $K$ and time steps $T$ on MVTec-AD**

| Setting | Configuration | Compute $K \times T$ | I-AUROC (%) | I-AP (%) | P-AUROC (%) | P-AP (%) | P-PRO (%) | Throughput (FPS) |
|---|---|---|---|---|---|---|---|---|
| Fixed $K=5$, vary $T$ | $T=2$ | 10 | 97.9 | 99.3 | 96.2 | 63.4 | 89.9 | 37.48 |
| Fixed $K=5$, vary $T$ | $T=4$ | 20 | 98.1 | 99.3 | 96.9 | 65.5 | 90.3 | 18.85 |
| Fixed $K=5$, vary $T$ | $T=8$ | 40 | 98.2 | 99.3 | 97.2 | 66.3 | 91.0 | 9.42 |
| Fixed $K=5$, vary $T$ | $T=10$ | 50 | 98.2 | 99.3 | 97.2 | 66.4 | 91.5 | 7.56 |
| Fixed $T=5$, vary $K$ | $K=2$ | 10 | 96.2 | 98.5 | 96.1 | 62.8 | 88.9 | 34.96 |
| Fixed $T=5$, vary $K$ | $K=6$ | 30 | 98.4 | 99.4 | 97.1 | 66.2 | 91.0 | 12.61 |
| Fixed $T=5$, vary $K$ | $K=10$ | 50 | 98.6 | 99.5 | 97.4 | 66.7 | 91.3 | 7.73 |
| Fixed $T=5$, vary $K$ | $K=16$ | 80 | 98.7 | 99.5 | 97.6 | 67.0 | 91.6 | 4.88 |
| Ultra-low budget | $K=2, T=2$ | 4 | 96.0 | 98.4 | 95.9 | 61.2 | 88.1 | 86.40 |
| Default budget | $K=10, T=10$ | 100 | **98.7** | **99.5** | **97.7** | **67.5** | **91.9** | 3.87 |

### Key Findings

1. **Substantial gains in fine-grained pixel localization**: On MVTec-AD, Flow Mismatching achieves a pixel-level average precision (P-AP) of **67.5%**, outperforming heavy feature-based and reconstruction models (MambaAD 56.1%, ViTAD 55.3%, DiAD 52.6%) by more than 11.4 percentage points. On VisA, it reaches **98.0%** image-level AUROC, beating the prior best AMDM (94.8%) by 3.2 percentage points.
2. **Decisive superiority in controlled flow matching comparisons**: When restricted to the identical U-Net architecture without pre-trained feature extractors, test-time optimization (D-Flow) yields only 75.3% image AUROC at 0.07 FPS, while explicit endpoint reconstruction (ReconFlow) achieves 91.8% AUROC and 53.8% P-AP. Flow Mismatching jumps to 98.7% AUROC and 67.5% P-AP, confirming the inherent power of the velocity residual over full-trajectory integration.
3. **Flexible and graceful test-time compute trade-offs**: Scaling $(K, T)$ demonstrates monotonic performance improvements. At the minimal budget ($K=T=2$, 86.4 FPS), performance remains strong (96.0% I-AUROC, 61.2% P-AP), while larger budgets ($K=T=10$) maximize localization precision.

## Highlights & Insights

- **Conceptual paradigm shift**: Transitioning from a generative "reconstruction machine" to a geometric "velocity vector probe" circumvents the failure mode where expressive decoders inadvertently reconstruct anomalies.
- **Rigorously grounded mathematical formulation**: Tweedie's identity connects velocity residuals to posterior mean errors, and the population expectation cleanly splits into an irreducible denoising floor and a Fisher divergence term separating normal and anomalous score distributions.
- **Elegant variance-weighted integration**: Time weighting $w(t)=t^2$ exactly balances effective Gaussian observation noise, while the minimum aggregator across independent paths establishes an exponential defense against false positives.

## Limitations & Future Work

- **Boundary-only highlights on large semantic anomalies**: When defects cover large, uniform semantic structures (e.g., completely missing components), pixel-space velocity fields primarily fire at the outer boundaries, leaving the interior anomaly score relatively subdued.
- **Computational overhead on high-resolution imagery**: Evaluating $K \times T$ forward passes per image becomes computationally demanding on megapixel inputs ($1024 \times 1024$), making high-throughput edge deployment challenging without further optimization.
- **Future directions**: Adapting velocity mismatching to multi-scale latent spaces (Latent Flow Matching) could resolve semantic defects, while adaptive trajectory pruning could reduce the number of required forward passes.

## Related Work & Insights

- **vs ReconFlow & Reconstruction Baselines (DiffusionAD / DiAD)**: Reconstruction methods require completing full reverse ODE/SDE integration paths, risking reconstruction of the defect itself. Flow Mismatching inspects the velocity field directly at intermediate states without synthesizing an output image.
- **vs D-Flow & Reflect**: D-Flow requires iterative test-time gradient descent through ODE solvers (yielding a slow 0.07 FPS), while Reflect modifies the training distribution using artificial corruption. Flow Mismatching maintains standard CFM training and relies solely on forward passes at test time.
- **vs PatchCore & SimpleNet**: Feature memory-bank methods depend heavily on external pre-trained feature extractors and high RAM consumption. Flow Mismatching trains end-to-end from scratch with a lightweight U-Net without auxiliary memory banks.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ (Elegant formulation of anomaly detection via flow matching velocity discrepancies, departing cleanly from reconstruction)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Exhaustive evaluations across two benchmarks, rigorous theoretical proofs, controlled same-backbone FM baselines, and complete compute ablations)
- Writing Quality: ⭐⭐⭐⭐⭐ (Exceptionally well-structured mathematical arguments and transparent failure analysis)
- Value: ⭐⭐⭐⭐⭐ (Establishes a viable, non-reconstructive paradigm for continuous generative anomaly detection)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Adaptive Conformal Anomaly Detection with Time Series Foundation Models for Signal Monitoring](../../ICLR2026/time_series/adaptive_conformal_anomaly_detection_with_time_series_foundation_models_for_sign.md)
- [\[CVPR 2026\] Multi-Prototype Compactness and Boundary-Aware Synthesis for Unsupervised Anomaly Detection](../../CVPR2026/object_detection/multi-prototype_compactness_and_boundary-aware_synthesis_for_unsupervised_anomal.md)
- [\[ECCV 2026\] A Comprehensive Analysis about Unsupervised Outlier Detection for Images](https://en.papernotes.org/ECCV2026/anomaly_detection/a_comprehensive_analysis_about_unsupervised_outlier_detection_for_images/)
- [\[ECCV 2026\] BAAF: Universal Transformation of One-Class Classifiers for Unsupervised Image Anomaly Detection](https://en.papernotes.org/ECCV2026/anomaly_detection/baaf_universal_transformation_of_one-class_classifiers_for_unsupervised_image_an/)
- [\[CVPR 2026\] Dual-Prototype-Guided Multi-task Learning for Unsupervised Anomaly Detection and Classification](../../CVPR2026/object_detection/dual-prototype-guided_multi-task_learning_for_unsupervised_anomaly_detection_and.md)

</div>

<!-- RELATED:END -->

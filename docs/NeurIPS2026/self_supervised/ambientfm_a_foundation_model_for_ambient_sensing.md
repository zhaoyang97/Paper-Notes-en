---
title: >-
  [Paper Note] AmbientFM: A Foundation Model for Ambient Sensing
description: >-
  [NeurIPS 2026][Self-Supervised Learning][WiFi Sensing] Pre-trained on 9.2M in-the-wild CSI samples across 20 commercial devices, AmbientFM provides a unified foundation model backbone transferring to 9 downstream sensing tasks via lightweight adaptation with >0.90 AUROC.
tags:
  - Self-Supervised Learning
  - Self-Supervised Learning
  - WiFi Sensing
  - Channel State Information
  - Foundation Models
date: 2026-10-29
content_hash: e2ec658a34e26306
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/self_supervised/ambientfm_a_foundation_model_for_ambient_sensing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/self_supervised/ambientfm_a_foundation_model_for_ambient_sensing/) for clean math rendering, diagrams, and cross-venue search.

# AmbientFM: A Foundation Model for Ambient Sensing

**Conference**: NeurIPS 2026  
**arXiv**: [2602.11200](https://arxiv.org/abs/2602.11200)  
**OpenReview**: [https://openreview.net/forum?id=RxX10wg674](https://openreview.net/forum?id=RxX10wg674)  
**Paper**: [https://arxiv.org/abs/2602.11200](https://arxiv.org/abs/2602.11200)  
**Code**: [https://ai-sensing.github.io/ambient-fm/index.html](https://ai-sensing.github.io/ambient-fm/index.html)  
**Area**: Self-Supervised Learning  
**Keywords**: WiFi Sensing, Channel State Information (CSI), Foundation Models, Self-Supervised Learning, Ambient Intelligence  
**Web**: [https://en.papernotes.org/NeurIPS2026/self_supervised/ambientfm_a_foundation_model_for_ambient_sensing/](https://en.papernotes.org/NeurIPS2026/self_supervised/ambientfm_a_foundation_model_for_ambient_sensing/)  

## TL;DR
AmbientFM pre-trains a unified foundation backbone on 9.2 million unlabeled in-the-wild WiFi CSI samples collected over 439 days from 20 commercial IoT device types, combining adaptive frequency aggregation, wireless-tailored contrastive learning, masked reconstruction, and physics-informed autocorrelation prediction to transfer to 9 downstream sensing tasks with >0.90 AUROC under lightweight adaptation.

## Background & Motivation
Ambient intelligence envisions physical environments that seamlessly comprehend human presence, daily activities, and vital signs, powering smart home automation, elderly fall emergency response, and passive health monitoring. Among potential sensing substrates, ambient WiFi signals provide an exceptionally scalable foundation: radio frequency waves penetrate walls, operate independently of ambient lighting, demand no worn sensors, and inherently safeguard visual privacy. The billions of commercially deployed access points, smart home hubs, and connected appliances continuously transmit packets whose Channel State Information (CSI) registers subtle motion-induced multipath perturbations, holding the promise of ubiquitous, always-on perception without extra hardware deployment.

However, existing WiFi sensing literature remains fundamentally fragmented, relying almost exclusively on task-specific models trained from scratch on small, laboratory-collected datasets. Each new sensing application—whether advancing from coarse human activity recognition to fine-grained hand gesture interpretation or indoor localization—requires engineering bespoke network architectures, undertaking labor-intensive data collection and annotation, and discarding previous representations. While foundation models in computer vision and natural language processing demonstrate that large-scale self-supervised pre-training yields versatile representations that drastically reduce annotation burdens, directly transferring standard visual self-supervised frameworks to wireless signals fails. WiFi is fundamentally an opportunistic communication system repurposed for sensing: commercial chipsets dynamically shift bandwidth, carrier bands, and MIMO antenna setups at runtime; the MAC layer introduces bursty gain jumps and jittered packet timing; and omnidirectional antennas capture severe static multipath reflections that are 10 to 100 times stronger than subtle human motion perturbations.

To bridge the gap between fragmented wireless sensing and general-purpose representation learning, this paper develops AmbientFM, the first foundation model built for ambient sensing over ubiquitous commodity WiFi infrastructure. **Core idea: integrate an adaptive frequency cross-attention aggregator and relative temporal Transformer backbone pre-trained over 9.2 million in-the-wild CSI samples with physics-informed autocorrelation modeling, wireless-tailored contrastive learning, and full-spectrum masked reconstruction, delivering a single reusable backbone that achieves high data efficiency across diverse downstream classification and dense spatial reconstruction tasks.**

## Method

### Overall Architecture
AmbientFM processes raw complex CSI streams by extracting amplitude matrices, standardizing input dimensions through zero-padding to a unified frequency size ($F_{\max}=112$) and fixed temporal duration ($T=500$ at 100 Hz, representing 5-second segments), and applying min-max normalization. The encoder pipeline comprises two primary stages: first, an adaptive frequency aggregation module dynamically maps heterogeneous, noisy subcarriers into $F'=10$ latent frequency channels via cross-attention guided by learnable queries; second, a 6-layer Transformer encoder ($d=256$, 8 heads) augmented with relative temporal position bias captures translation-invariant motion dynamics. During self-supervised pre-training, the shared representations are simultaneously optimized under three complementary objectives: domain-informed contrastive learning, full-spectrum masked reconstruction, and physics-grounded autocorrelation function (ACF) prediction. For downstream adaptation, the pre-trained encoder is either frozen with a lightweight temporal probe or tuned via parallel bottleneck adapters to service 9 distinct sensing benchmarks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw WiFi CSI Amplitude Input<br/>X in R^(B×1×T×F) (T=500, F=112)"] --> B["Adaptive Frequency Aggregation<br/>Cross-attention compression with learnable frequency queries"]
    B --> C["Relative Temporal Encoding & Transformer Backbone<br/>6-layer Transformer (d=256) with relative position bias"]
    C --> D{"Pre-training / Downstream Branching"}
    D -->|Self-Supervised Pre-training| E["Multi-Objective Wireless Representation Learning<br/>Contrastive learning + Masked reconstruction + ACF prediction"]
    D -->|Lightweight Adaptation| F["Task-Specific Probing & Bottleneck Adaptation<br/>Temporal Probe (TP) / Bottleneck Adapters (BA) + LSTM"]
    F --> G["9 Downstream Multimodal Tasks<br/>Fall detection / HAR / Gesture / Localization / WiFi Imaging"]
```

### Key Designs

**1. Adaptive Frequency Aggregation: Heterogeneity-Resilient Subcarrier Compression**

Commercial WiFi chipsets operating across divergent IEEE standards (802.11n/ac), channel bandwidths (20/40/80 MHz), and antenna layouts yield substantial variation in effective OFDM subcarrier counts, while severe frequency-selective fading causes signal-to-noise ratios to fluctuate sharply across frequency bins. Flattening raw subcarriers into fixed linear layers introduces severe dimensional mismatch and noise vulnerability. AmbientFM overcomes this by employing cross-attention to compress input subcarriers $F$ into $F'=10$ latent frequency channels using learnable queries $\mathbf{q} \in \mathbb{R}^{F'\times d_q}$ across $c=16$ output channels, conditioned on sinusoidal frequency encodings $\mathbf{p}_f$:

$$\mathbf{z}_{t}=\sum_{f=1}^{F}\alpha_{tf}\left(\mathbf{W}_{v}\mathbf{x}_{tf}+\mathbf{p}_{f}\right),\quad\alpha_{tf}=\text{softmax}_{f}\left(\frac{\mathbf{q}^{\top}(\mathbf{W}_{k}\mathbf{x}_{tf}+\mathbf{p}_{f})}{\sqrt{d_{q}}}\right)$$

This attention mechanism dynamically assigns higher weights to informative, motion-sensitive subcarriers while suppressing faded or uncalibrated channels, achieving a 5–11$\times$ frequency compression and standardizing diverse hardware configurations into a unified latent space.

**2. Relative Temporal Encoding: Shift-Invariant Activity Representation**

In unscripted, continuous real-world environments, human physical actions (such as walking, falling, or gesturing) occur at arbitrary time offsets within any 5-second sampling window. Absolute positional encodings rigidly anchor dynamic motion signatures to specific temporal coordinates, causing identical activities with slight time shifts to produce disparate feature trajectories. AmbientFM replaces absolute encodings with relative position bias inside the 6-layer Transformer encoder:

$$\mathrm{Attn}_{ij}=\mathrm{softmax}\left(\frac{\mathbf{q}_{i}^{\top}\mathbf{k}_{j}}{\sqrt{d_{k}}}+b_{ij}\right)\mathbf{v}_{j},\quad b_{ij}=f_{\theta}(j-i)$$

where $b_{ij}$ is a learned scalar bias determined solely by the temporal distance $j-i$. This architectural inductive bias guarantees translation invariance along the temporal axis, ensuring that the model focuses on the continuous Doppler frequency evolution rather than the onset timestamp of an activity.

**3. Physics-Informed Autocorrelation Function Prediction: Doppler Rhythm Extraction**

A fundamental hurdle in passive RF sensing is that static environmental multipath components (reflections from walls, ceilings, and stationary furniture) are often 10 to 100 times stronger than dynamic reflections induced by moving human bodies. Standard reconstruction models routinely overfit to static channel backgrounds rather than learning motion semantics. Grounded in electromagnetic scattering theory, the temporal Autocorrelation Function (ACF) of signal power directly characterizes target Doppler velocity spreads and periodicity, while remaining inherently robust to static path gain and device-level power shifts. AmbientFM computes the normalized ACF over CSI energy $s_t=\mathbb{E}_f[\mathbf{X}_{tf}^2]$:

$$\mathrm{ACF}[k]=\frac{\sum_{t=0}^{T-k-1}s_t s_{t+k}}{\sum_{t=0}^{T-1}s_t^2}$$

Using a lightweight MLP head applied to the pooled representation, the model predicts the first $K=50$ lags (corresponding to 0.5 s of Doppler history at 100 Hz), minimizing the mean squared error $\mathcal{L}_{\text{ACF}}=\|\widehat{\mathrm{ACF}}-\mathrm{ACF}(\mathbf{X})\|_2^2$. This physics-guided constraint compels the encoder to extract intrinsic periodicities and motion velocities from complex multipath fields.

**4. Wireless-Tailored Contrastive Learning and Full-Spectrum Masked Reconstruction**

Conventional computer vision data augmentations (e.g., severe spatial cropping or extreme warping) catastrophically destroy the temporal continuity and phase coherence essential for wireless sensing. AmbientFM formulates 9 domain-grounded wireless augmentations—including additive Gaussian noise, amplitude modulation simulating automatic gain control steps, frequency perturbation, and temporal shifts—optimized via the NT-Xent contrastive loss $\mathcal{L}_{\text{CL}}$. Complementing contrastive invariance, a masked channel modeling task randomly masks 10% of temporal slices and 10% of subcarrier bands to mimic packet drops and deep multipath notches. Crucially, unlike standard MAE approaches that compute loss only on masked tokens, AmbientFM reconstructs the entire full-spectrum spectrogram via a 3-layer Transformer decoder using $\mathcal{L}_{\text{REC}}=\|\hat{\mathbf{X}}-\mathbf{X}\|_2^2$, forcing the backbone to learn cross-subcarrier correlations and global multipath structures. The joint pre-training objective balances the components as $\mathcal{L} = \mathcal{L}_{\text{CL}} + 4\mathcal{L}_{\text{REC}} + \mathcal{L}_{\text{ACF}}$.

### Loss & Training
Pre-training is conducted using AdamW with an initial learning rate of $5\times 10^{-5}$, weight decay of $10^{-4}$, a 10-epoch linear warmup, and cosine annealing over 100 epochs (~165 hours total). Distributed across 8 NVIDIA A100 40GB GPUs with mixed precision (FP16/BF16), training employs a global batch size of 80 (10 per GPU). For downstream adaptation, two lightweight protocols are evaluated: (1) **Temporal Probing (TP)**: freezes the entire 5.57M encoder and trains only a 1-layer LSTM plus linear head, evaluating the raw separability of frozen representations; (2) **Bottleneck Adaptation (BA)**: inserts residual bottleneck adapters ($r=192$, GELU, zero-initialized up-projection) in parallel to all linear layers within the Transformer blocks, introducing only 2.37M trainable parameters while keeping the backbone frozen to prevent overfitting under low-data regimes.

## Key Experimental Results

### Main Results
AmbientFM is benchmarked across 9 downstream tasks from three public datasets: CSI-Bench (7 tasks spanning physiological, activity, spatial, and biometric perception), SignFi (276-class fine-grained gesture recognition), and WiFiCam (through-wall spatial imaging). Pre-training and downstream datasets are completely disjoint across devices, environments, subjects, and time.

| Downstream Task | #Classes / Samples | Metric | Supervised Baseline | AmbientFM + Temporal Probe (TP) | AmbientFM + Bottleneck Adapt (BA) | Gain (BA vs. Supervised) |
|---|---|---|---|---|---|---|
| Fall Detection (Fall) | 2 / 6,700 | AUROC | 0.916 (0.899, 0.932) | 0.873 (0.851, 0.893) | **0.919 (0.902, 0.935)** | +0.003 (large few-shot gain) |
| Activity Recognition (HAR) | 5 / 41,503 | AUROC | 0.527 (0.513, 0.541) | 0.915 (0.906, 0.922) | **0.923 (0.915, 0.932)** | **+0.396** |
| Gesture Recognition (Gesture) | 276 / 8,280 | AUROC | 0.564 (0.562, 0.568) | 0.634 (0.623, 0.645) | **0.999 (0.999, 0.999)** | **+0.435** |
| User Identification (UID) | 6 / 20,300 | AUROC | 0.995 (0.993, 0.997) | **0.996 (0.994, 0.997)** | 0.993 (0.990, 0.995) | Maintained high separability |
| Room Localization (Loc.) | 6 / 7,062 | AUROC | 0.631 (0.606, 0.653) | 0.990 (0.986, 0.994) | **0.995 (0.992, 0.997)** | **+0.364** |
| Motion Source Recog. (MSR) | 4 / 60,900 | AUROC | 0.593 (0.581, 0.606) | **0.992 (0.991, 0.993)** | 0.974 (0.970, 0.977) | **+0.381** |
| Occupancy Detection (Occ.) | 2 / ~6,000 | AUROC | 0.566 (0.544, 0.587) | 0.989 (0.985, 0.992) | **0.989 (0.986, 0.992)** | **+0.423** |
| Proximity Recognition (Prox.) | 4 / 64,154 | AUROC | 0.494 (0.477, 0.510) | 0.928 (0.919, 0.938) | **0.936 (0.927, 0.946)** | **+0.442** |
| WiFi Imaging (Imaging) | Continuous / 18,148 | SSIM / PSNR | 0.726 / 18.41 | 0.722 / 18.43 | **0.726 / 18.87** | +0.46 dB PSNR |

### Ablation Study

**1. Self-Supervised Objective Ablation (Evaluated on 1/5 Pre-training Corpus with Bottleneck Adaptation)**

| Pre-training Objective Config | Fall Detection | HAR | MSR | 3-Task Mean AUROC | Mechanism Analysis |
|---|---|---|---|---|---|
| Full Objective (CL + REC + ACF) | **0.816** | **0.687** | **0.753** | **0.752** | Optimal synergy across all physics & discriminative criteria |
| w/o Physics ACF (CL + REC) | 0.790 | 0.645 | 0.728 | 0.721 | Lacks Doppler rhythm prior; periodic activity recognition degrades |
| Contrastive Learning Only (CL only) | 0.772 | 0.612 | 0.689 | 0.691 | Loses fine-grained multi-frequency reconstruction capabilities |
| Masked Reconstruction Only (REC only) | 0.678 | 0.485 | 0.410 | 0.524 | Overfits static multipath background; discriminative capacity collapses |

**2. Model Scaling Behavior (Bottleneck Adaptation AUROC & Pre-training Loss)**

| Model Scale | Encoder Params | Converged Pre-train Loss | Fall | HAR | Prox. | Loc. |
|---|---|---|---|---|---|---|
| Small | 2M | 3.63 | 0.898 | 0.840 | 0.901 | 0.979 |
| **Base (Adopted)** | **5M** | **3.09** | **0.919** | **0.923** | **0.936** | **0.995** |
| Large | 12M | 3.27 | 0.627 | 0.524 | 0.496 | 0.985 |

### Key Findings
- **Reconstruction Alone Suffers from Static Multipath Bias**: Pure masked reconstruction (REC only) yields an average AUROC of only 0.524 across motion tasks. Because static multipath is orders of magnitude stronger than body perturbations, MSE reconstruction causes the model to memorize the room geometry rather than human dynamics. Adding contrastive learning and ACF prediction is indispensable for disentangling dynamic semantics.
- **Image Augmentations are Detrimental to CSI**: Applying vision-style SimCLR crops and aggressive distortions degrades HAR AUROC from 0.923 to 0.561 and Proximity from 0.936 to 0.608, proving that wireless signal representations demand physics-aligned perturbations (e.g., gain modulation and Gaussian jitter) that preserve Doppler phase continuity.
- **Remarkable Few-Shot Efficiency & Geometric Expansion**: Under 25-shot supervision ($K=25$), AmbientFM achieves 0.754 AUROC on Fall Detection and 0.811 on UID. Geometric representation analysis confirms that self-supervised pre-training expands inter-class Euclidean distance by an average of 25.9$\times$ (up to 52.0$\times$ on HAR) compared to random initialization, enabling rapid adaptation with minimal labels.
- **Capacity Saturation at Current Data Scale**: The 5M Base model achieves the lowest pre-training loss (3.09) and the highest downstream transfer. The 12M Large model underperforms Base on motion-centric tasks (converging to a higher loss of 3.27), indicating that model capacity must scale in tandem with broader, multi-environment physical data.

## Highlights & Insights
- **Largest In-the-Wild WiFi CSI Pre-training Corpus**: 9.2 million unlabeled CSI samples spanning 439+ continuous days, 20 IoT device types, 8 chipset vendors, and 11 real residences elevate WiFi sensing from small-scale academic proof-of-concepts into the foundation model era.
- **Physics-Informed Auxiliary Pre-training**: Leveraging the statistical autocorrelation function (ACF) to supervise Doppler energy decay provides an elegant signal-processing inductive bias that decouples human motion signatures from dominant environmental multipath.
- **Edge-Ready Inference Latency**: The 5.57M Base encoder processes a 5-second window in just 26.3–29.0 ms on a commodity laptop CPU (AMD Ryzen 7 PRO 7840U) without GPU acceleration, well within real-time sensing deadlines.

## Limitations & Future Work
- **Lack of Zero-Shot Prompting Interface**: AmbientFM currently requires a lightweight probing or adapter tuning stage on downstream labeled data; it does not yet support natural language prompting or zero-shot task specification.
- **Fixed Context Length Horizon**: The backbone encodes fixed 500-step (5 s) windows. Applications spanning extended temporal dependencies (e.g., sleep apnea progression, multi-hour circadian monitoring) require hierarchical segment-level aggregation.
- **Fundamental Physics and Channel Resolution Limits**: Extremely degraded links (such as packet loss exceeding 40% or severe physical blockages) inevitably eliminate sensing cues. Furthermore, WiFi cannot resolve sub-centimeter visual appearance details beyond electromagnetic diffraction limits.

## Related Work & Insights
- **vs. SSL-HAR / CIG-MAE**: Prior self-supervised WiFi sensing models were trained on small, task-specific datasets ($\le 45\text{K}$ samples) and tested on single tasks (primarily activity recognition). AmbientFM pre-trains on 9.2M in-the-wild samples across heterogeneous chipsets and demonstrates general transfer across 9 distinct tasks.
- **vs. CSI-MAE / WiFo-CF**: Wireless foundation models such as CSI-MAE and WiFo-CF focus on physical communication layer tasks (CSI feedback, channel reconstruction) using synthetic/simulated channel datasets. AmbientFM targets human-centric ambient sensing across real-world physical environments.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Pioneering foundation model for ambient WiFi sensing with physics-informed objectives and subcarrier aggregation)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Comprehensive evaluation on 9 downstream tasks, rigorous cross-domain protocols, and geometric representation analysis)
- Writing Quality: ⭐⭐⭐⭐⭐ (Clear problem formulation, transparent design rationale, and thorough ablation studies)
- Value: ⭐⭐⭐⭐⭐ (Demonstrates a concrete, scalable path toward privacy-preserving, always-on ambient intelligence over existing IoT hardware)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] InfoAtlas: A Foundation Model for Zero-Shot Statistical Dependence Estimation](../../ICML2026/self_supervised/infoatlas_a_foundation_model_for_zero-shot_statistical_dependence_estimate.md)
- [\[NeurIPS 2026\] MONROE: A Molecular Foundation Model for In-Context Probabilistic Inference](https://en.papernotes.org/NeurIPS2026/self_supervised/monroe_a_molecular_foundation_model_for_in_context_probabilistic_inference/)
- [\[ECCV 2026\] One Slide, Many Views: Unifying Complementary Foundation Model Perspectives for WSI Analysis](https://en.papernotes.org/ECCV2026/self_supervised/one_slide_many_views_unifying_complementary_foundation_model_perspectives_for_ws/)
- [\[ICML 2026\] How 'Neural' is a Neural Foundation Model?](../../ICML2026/self_supervised/how_neural_is_a_neural_foundation_model.md)
- [\[CVPR 2026\] MOMO: Mars Orbital Model — Foundation Model for Mars Orbital Applications](../../CVPR2026/self_supervised/momo_mars_orbital_model_foundation_model_for_mars_orbital_applications.md)

</div>

<!-- RELATED:END -->

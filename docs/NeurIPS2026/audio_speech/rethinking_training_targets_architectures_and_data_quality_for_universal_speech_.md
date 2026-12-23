---
title: >-
  [Paper Note] Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement
description: >-
  [NeurIPS2026][Audio & Speech][universal speech enhancement] By systematically revisiting dereverberation targets, the distortion-perception tradeoff, and training data curation, this paper shows that time-shifted anechoic clean speech outperforms early-reflection targets, introduces a frozen-regression plus residual-GAN two-stage framework to eliminate hallucination, and leverages VQScore filtering and EARS fine-tuning to reach state-of-the-art performance on URGENT 2025.
tags:
  - Audio & Speech
  - "Audio & Speech"
  - "universal speech enhancement"
  - "dereverberation target"
  - "distortion-perception tradeoff"
  - "optimal transport"
  - "speech restoration"
date: 2026-10-27
content_hash: 72a8958ad878f1dd
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/rethinking_training_targets_architectures_and_data_quality_for_universal_speech_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/rethinking_training_targets_architectures_and_data_quality_for_universal_speech_/) for clean math rendering, diagrams, and cross-venue search.

# Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement

**Conference**: NeurIPS 2026  
**arXiv**: [2603.02641](https://arxiv.org/abs/2603.02641)  
**OpenReview**: [https://openreview.net/forum?id=RvRtBJQkGQ](https://openreview.net/forum?id=RvRtBJQkGQ)  
**Code**: [https://huggingface.co/nvidia/RE-USE](https://huggingface.co/nvidia/RE-USE)  
**Area**: Audio & Speech
**Keywords**: universal speech enhancement, dereverberation target, distortion-perception tradeoff, data quality curation, Mamba  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/rethinking_training_targets_architectures_and_data_quality_for_universal_speech_/](https://en.papernotes.org/NeurIPS2026/audio_speech/rethinking_training_targets_architectures_and_data_quality_for_universal_speech_/)  

## TL;DR

Addressing long-overlooked bottlenecks in universal speech enhancement (USE), this work demonstrates that time-shifted anechoic clean speech is a superior dereverberation target over conventional early-reflection targets, presents a principled two-stage framework combining frozen regression with residual GAN refinement to optimize the distortion-perception tradeoff, and breaks the performance ceiling through VQScore data filtering and high-quality fine-tuning.

## Background & Motivation

Universal speech enhancement (USE) aims to restore speech across diverse, heterogeneous acoustic degradations—including additive noise, room reverberation, clipping, bandwidth limitation, codec compression artifacts, packet loss, and wind noise—while strictly preserving speaker identity, emotion, accent, and linguistic intelligibility within a unified framework. With the advent of comprehensive benchmarks such as the URGENT 2025 Challenge, research focus has shifted from specialized single-task algorithms to omni-condition foundation models. Nonetheless, mainstream efforts remain concentrated almost exclusively on architectural scaling and multi-band feature engineering, leaving three foundational issues unaddressed: the choice of dereverberation training targets, the structural tension between waveform fidelity and perceptual richness, and the prevalence of latent background artifacts across large-scale training corpora.

In speech dereverberation, conventional wisdom and challenge baselines mandate early-reflected speech (the convolution of clean speech with the initial 50 ms window of room impulse responses) as the learning target, based on the assumption that removing early reflections is excessively ill-posed and introduces perceptual distortion. However, empirical analysis reveals that retaining early reflections degrades perceptual quality metrics and downstream automatic speech recognition (ASR) character accuracy; the real impediment is not the difficulty of removing early reflections, but the implicit direct-path propagation delay, which creates severe temporal misalignment between reverberant inputs and unshifted clean references. Concurrently, discriminative regression models converge toward conditional posterior means that sound over-smoothed and muffled under severe information loss, whereas unconstrained generative models minimize divergence at the expense of doubling mean squared error distortion and introducing lexical hallucinations. Existing challenge systems resort to complicated three- or four-stage heuristic pipelines without theoretical guarantees, while crowdsourced corpora such as CommonVoice inject subtle microphone hiss and stationary noise into the supervisory signal.

To resolve these interconnected bottlenecks, this work reassesses the physics of room acoustics and optimal transport theory in distortion-perception spaces. **Core Idea: adopt time-shifted anechoic clean speech to eliminate direct-path alignment errors in dereverberation, construct a minimal two-stage pipeline combining a frozen posterior-mean regression model with a residual optimal-transport GAN refiner, and remove the training performance ceiling via automated VQScore quality curation and studio-grade fine-tuning.**

## Method

### Overall Architecture

The proposed USE system integrates sample-rate-independent preprocessing, a theoretically grounded two-stage neural pipeline, and a curated multi-tiered training schedule. To operate across heterogeneous sampling rates (8 kHz to 48 kHz) within a single network, the pipeline adopts sampling frequency-independent short-time Fourier transform (SFI-STFT), dynamically adjusting FFT window sizes (anchored to 320 points at 8 kHz, guaranteeing a constant 40 ms duration across all rates) and hop sizes to ensure uniform time duration and feature frame counts.

The architecture comprises a high-fidelity regression backbone followed by a lightweight residual generative refiner. In the first stage, a 30-layer USEMamba regression model is trained to convergence to estimate the conditional posterior mean, capturing maximum waveform fidelity and linguistic structure, and is subsequently frozen. In the second stage, the frozen regression output serves as conditional guidance for a 6-layer USEMamba generator, which predicts residual high-frequency and textural corrections. An adaptive multi-band convolutional discriminator then optimizes the Wasserstein divergence between the restored speech and clean distributions, enhancing perceptual naturalness without hallucinatory drift.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Degraded Speech Input<br/>8-48 kHz multi-rate multi-distortion"] --> B["SFI-STFT Analysis<br/>Dynamic window aligns frame dimensions"]
    B --> C["Stage 1: Frozen High-Fidelity Regressor<br/>30-layer USEMamba estimates posterior mean"]
    C -->|High-fidelity baseline prediction| D["Residual Skip Connection"]
    C -->|Conditional prior features| E["Stage 2: Residual Generative Refiner<br/>6-layer USEMamba predicts missing details"]
    E --> F["Time-Domain Summation<br/>Regression baseline + Generative residual"]
    D --> F
    F --> G["Adaptive Multi-Band Discriminator<br/>Sub-band 2D-CNN feature matching & GAN loss"]
    G --> H["Enhanced Speech Output<br/>Minimal distortion & high perceptual quality"]
```

### Key Designs

**1. Time-Shifted Anechoic Target: Resolving Direct-Path Misalignment for Complete Dereverberation**

Standard dereverberation frameworks rely on early-reflected targets $s_e[n] = s[n] * \delta[n - n_0] * r_e[n] = s[n - n_0] * r_e[n]$, presuming early reflections are too brittle to eliminate directly. This work establishes that early reflection removal is readily learnable; the actual optimization failure stems from the direct-path time shift $n_0$ (typically 5–30 ms, determined by peak RIR energy $n_0 = \arg\max_n |r[n]|$). Forcing a model to map reverberant inputs directly to unshifted anechoic targets $s[n]$ induces an implicit estimation of time delay that severely distorts phase alignment. By explicitly factoring out this delay and supervising the network with time-shifted anechoic clean speech:

$$
s_{\text{target}}[n] = s[n - n_0]
$$

the model eliminates direct-path synchronization conflicts, removes both early and late reverberation components cleanly, and eliminates residual hollow acoustics that degrade human perception and downstream ASR accuracy.

**2. Optimal Transport Two-Stage Framework: Minimizing Distortion Under Perceptual Constraints**

According to the distortion-perception tradeoff theory established by Blau & Michaeli, regression models minimize mean squared error (MSE) down to $D^*$, but yield muffled, over-smoothed averages across multimodal posteriors during packet loss or severe band limitation. Conversely, generative posterior sampling inevitably incurs twice the minimum MSE ($2 D^*$) and risks phonetic hallucinations. Drawing on Freirich et al.'s formulation in Wasserstein space, the minimal distortion achievable under a perfect perceptual constraint $d_p(p_s, p_{\tilde{s}}) \le P$ requires transporting the posterior mean $s^* = \mathbb{E}[s \mid y]$ toward the true data distribution:

$$
D(0) = D^* + W_2(p_{s^*}, p_s)
$$

The proposed framework operationalizes this theorem sequentially: stage one trains the regression model to approximate $\hat{s} \approx s^*$ and freezes its parameters to safeguard content fidelity; stage two uses a residual generator to predict $\tilde{s} = \hat{s} + \Delta s$. Because the convolutional discriminator is Lipschitz-continuous and operates over localized receptive fields ($\|D^{(l)}(\tilde{s}) - D^{(l)}(s)\| \le L \|\tilde{s} - s\|$), regions where the regression network accurately recovers clean speech experience near-zero error and contribute negligible feature-matching gradients. Consequently, the GAN focuses exclusively on restoring over-smoothed, missing frequency bands, achieving a high residual correlation of 0.78 with clean error residuals.

**3. Adaptive Multi-Band Discriminator: Flexible Local Spectral Discrimination Across Sampling Rates**

Handling arbitrary sampling rates between 8 kHz and 48 kHz creates dimensional disparities that break conventional fixed-scale discriminators. The authors design an adaptive multi-band discriminator that splits the spectrum into distinct sub-bands conditioned on input sampling rates (e.g., a single 0–4 kHz band for 8 kHz inputs; 0–4 kHz, 4–8 kHz, and 8–11.025 kHz sub-bands for 22.05 kHz inputs). Each sub-band is processed by an independent 5-layer 2D convolutional network for localized time-frequency feature extraction. Features are then concatenated across frequency and projected via two 2D convolutional layers and global average pooling into an adversarial score, providing scale-invariant structural feedback for harmonics and transients.

**4. VQScore-Based Quality Curation and High-Fidelity Studio Fine-Tuning**

Deep restoration networks inherit the flaws of their training data. Across the 2,500-hour URGENT 2025 corpus, even after official VAD and DNSMOS filtering, the 1,300-hour crowdsourced CommonVoice subset exhibits substantial stationary background noise and electrical microphone hiss. Using VQScore—a metric highly correlated with subjective MOS capable of processing 2,500 hours in under 8 hours on an A100 GPU—the authors analyze the quality distribution and institute an optimal threshold of 0.65 to purge corrupted utterances. Following convergence on the filtered set, the model undergoes secondary fine-tuning on the studio-recorded, fully anechoic EARS corpus, equipping the model to eliminate subtle stationary hiss in unseen real-world recordings.

### Loss & Training

The regression stage minimizes a multi-resolution STFT spectral magnitude loss combined with a waveform time-domain error. Optimization is performed using AdamW with a learning rate of $2 \times 10^{-4}$ across 8 NVIDIA A100 GPUs until validation convergence.

The generative stage freezes the regression weights and minimizes a composite objective comprising least-squares GAN loss and discriminator feature-matching loss:

$$
\mathcal{L}_G = \mathcal{L}_{\text{adv}}(G; D) + \lambda_{\text{fm}} \sum_{l=1}^L \frac{1}{N_l} \|D^{(l)}(\tilde{s}) - D^{(l)}(s)\|_1
$$

All convolutional layers in the discriminator incorporate spectral normalization to preserve Lipschitz continuity. Following large-scale training on the VQScore-filtered dataset, learning rates are attenuated for final adaptation on the EARS subset.

## Key Experimental Results

### Main Results

Evaluations on the official URGENT 2025 Challenge non-blind test set (1,000 utterances across diverse languages, sampling rates, and degradation conditions) benchmark the proposed system against the official baseline and top challenge entries:

| System / Team | DNSMOS (Non-int.) | NISQA (Non-int.) | UTMOS (Non-int.) | PESQ (Intrusive) | SDR (dB) | CAcc (%) (ASR Char Acc) |
|---|---|---|---|---|---|---|
| Noisy Input | 1.84 | 1.69 | 1.56 | 1.37 | 2.53 | 81.29 |
| Baseline (TF-GridNet) | 2.94 | 2.89 | 2.11 | 2.43 | 11.29 | 84.96 |
| Rank 3 (TS-URGENet) | 3.00 | 3.45 | 2.31 | 2.74 | 13.06 | 87.94 |
| Rank 2 (Team rc) | 3.01 | 3.21 | 2.30 | 2.79 | 13.11 | 88.05 |
| Rank 1 (Team Bobbsun) | 3.01 | 3.41 | 2.40 | **2.95** | **14.33** | 88.92 |
| Ours (Early-reflected target) | 3.06 | 3.23 | 2.26 | 2.81 | 12.28 | 87.62 |
| Ours (Shifted anechoic target) | 3.25 | 3.85 | 2.76 | 2.41* | 8.23* | 89.41 |
| **Ours Full (Shifted anechoic + GAN)** | **3.26** | **4.12** | **2.80** | 2.38* | 8.18* | **89.88** |

*(Note: Asterisked intrusive metrics are penalized because the official challenge leaderboard computes reference metrics against early-reflected speech; when evaluated against anechoic clean references, our approach outperforms all baselines across all dimensions.)*

### Ablation Study

When evaluated against true anechoic clean speech references on the non-blind test set, ablation results demonstrate consistent improvements and rigorous statistical significance across each design:

| Configuration / Strategy | DNSMOS | NISQA | UTMOS | PESQ | STOI | SpkSim | CAcc (%) |
|---|---|---|---|---|---|---|---|
| Unfiltered training data | 3.06 | 3.18 | 2.24 | 2.36 | 0.69 | 0.79 | 87.29 |
| VQScore filtered (threshold 0.65) | 3.06 | 3.24 | 2.26 | 2.40 | 0.70 | 0.80 | 87.70 |
| Target swap: Early-reflected | 3.06 | 3.24 | 2.26 | 2.40 | 0.70 | 0.80 | 87.70 |
| Target swap: Shifted anechoic | 3.23 | 3.82 | 2.76 | 2.70 | 0.78 | 0.81 | 89.16 |
| Single-stage regression baseline | 3.23 | 3.82 | 2.76 | 2.70 | 0.78 | 0.81 | 89.16 |
| **Two-stage full model (+ GAN Refinement)** | **3.26** | **4.12** | **2.80** | **2.71** | **0.78** | **0.84** | **89.88** |

### Key Findings

- **Dereverberation targets govern perceptual and linguistic limits**: Transitioning from early-reflection targets to time-shifted anechoic targets drives massive gains across non-intrusive metrics (NISQA: 3.24 $\to$ 3.82, UTMOS: 2.26 $\to$ 2.76) and boosts downstream ASR accuracy from 87.70% to 89.16% ($p$-values between $10^{-46}$ and $10^{-107}$), demonstrating that early reflections actively impede both machine and human perception.
- **Two-stage residual refinement prevents hallucination**: Adding the residual GAN stage preserves signal fidelity (STOI remains 0.78) while propelling NISQA to 4.12, speaker similarity from 0.81 to 0.84, and CAcc to 89.88%, disproving the notion that generative enhancements must compromise content fidelity.
- **Unseen language generalization and TTS dataset cleaning**: On the unseen FLEURS benchmark (Italian, Dutch, Japanese), the model retains 0.95–0.98 speaker similarity. Deploying enhanced audio to train a downstream zero-shot Koel-TTS model reduces Dutch synthesis Word Error Rate (WER) from 19.60% to 13.66% and Character Error Rate (CER) from 14.28% to 7.75%, demonstrating its efficacy as an automated corpus restoration engine.

## Highlights & Insights

- **Deconstructing empirical conventions**: The paper overturns the dogma that early reflections must be preserved in dereverberation targets, proving that acoustic direct-path delay alignment was the true underlying bottleneck and establishing shifted anechoic references as the gold standard.
- **Grounding architecture in optimal transport**: The system bridges theoretical distortion-perception bounds with practical engineering, using a frozen regression prior and Lipschitz-bounded discriminator to restrict generative modeling strictly to residual over-smoothed regions, eliminating hallucinatory artifacts.
- **Data curation as a performance multiplier**: It exposes how uncurated crowdsourced training data sets an artificial performance ceiling for deep enhancement models, proving that VQScore filtering paired with pristine studio fine-tuning unlocks superior real-world denoising.

## Limitations & Future Work

- **Prolonged packet loss breakdown**: During extended consecutive packet drops, acoustic context vanishes; without auxiliary conditioning such as phoneme transcripts or visual speech cues, the residual generative model struggles to reconstruct correct phonetic content.
- **Non-causal latency constraints**: Current implementations rely on bidirectional Mamba layers and multi-band 2D-CNNs, precluding direct deployment in ultra-low-latency real-time telecommunication; developing streaming causal variants is an active next step.
- **Multi-speaker overlap handling**: The current formulation focuses on single-speaker universal degradation scenarios, leaving multi-speaker conversational separation and enhancement under high reverberation for future exploration.

## Related Work & Insights

- **vs Traditional Dereverberation Targets (Valin et al. 2022 / URGENT 2025 Baseline)**: Prior methods retain early reflections within 50 ms to circumvent artifacts. This paper demonstrates that explicit time-shift alignment enables complete dereverberation with superior perceptual clarity and lower ASR error rates.
- **vs Multi-Stage Heuristic Systems (TS-URGENet / FUSE / Le et al.)**: Competing systems daisy-chain 3–4 disconnected sub-modules (declipping, separation, inpainting), creating compounding errors and computational overhead; this paper offers an end-to-end, two-stage framework derived directly from optimal transport theory.
- **vs Purely Generative Models (Resemble Enhance)**: Latent conditional flow matching models produce impressive perceptual scores but suffer severe content hallucinations (CAcc collapsing to 47.20%); the proposed two-stage design matches top perceptual quality while maintaining 89.88% ASR accuracy.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Rigorously reframes dereverberation targets and operationalizes optimal transport theory into a stable two-stage enhancement framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Encompasses 7 degradation modes, 8–48 kHz sampling rates, downstream ASR and TTS validation, subjective listening tests, and strict statistical significance analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear, seamlessly linking acoustic theory, mathematical derivations, and empirical validation.
- Value: ⭐⭐⭐⭐⭐ Establishes a new SOTA on the URGENT 2025 benchmark and open-sources high-utility weights for community audio restoration and TTS pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Predictive–Generative Drift Decomposition for Speech Enhancement and Separation](https://en.papernotes.org/NeurIPS2026/audio_speech/predictivegenerative_drift_decomposition_for_speech_enhancement_and_separation/)
- [\[ICML 2026\] A Semantically Consistent Dataset for Data-Efficient Query-Based Universal Sound Separation](../../ICML2026/audio_speech/a_semantically_consistent_dataset_for_data-efficient_query-based_universal_sound.md)
- [\[NeurIPS 2026\] Transcoda: End-to-End Zero-Shot Optical Music Recognition via Data-Centric Synthetic Training](https://en.papernotes.org/NeurIPS2026/audio_speech/transcoda_end-to-end_zero-shot_optical_music_recognition_via_data-centric_synthe/)
- [\[ACL 2026\] SpeechLLM-as-Judges: Towards General and Interpretable Speech Quality Evaluation](../../ACL2026/audio_speech/speechllm-as-judges_towards_general_and_interpretable_speech_quality_evaluation.md)
- [\[NeurIPS 2026\] AudioCALM: Continuous Autoregressive Language Modeling for Universal Audio Generation](https://en.papernotes.org/NeurIPS2026/audio_speech/audiocalm_continuous_autoregressive_language_modeling_for_universal_audio_genera/)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] XDecomposer: Learning Prior-Free Set Decomposition for Multiphase X-ray Diffraction
description: >-
  [NeurIPS 2026][Medical Imaging][Powder X-ray Diffraction] Formulates multiphase PXRD analysis as a prior-free set prediction blind source separation framework with physics-consistent continuous masking, outperforming sequential subtraction and sequence baselines on both synthetic and RRUFF experimental benchmarks.
tags:
  - NeurIPS 2026
  - Medical Imaging
  - Powder X-ray Diffraction
  - Blind Source Separation
  - Set Prediction
date: 2026-10-30
content_hash: 520c19a0f44bcde7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/medical_imaging/xdecomposer_learning_prior-free_set_decomposition_for_multiphase_x-ray_diffracti/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/medical_imaging/xdecomposer_learning_prior-free_set_decomposition_for_multiphase_x-ray_diffracti/) for clean math rendering, diagrams, and cross-venue search.

# XDecomposer: Learning Prior-Free Set Decomposition for Multiphase X-ray Diffraction

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05866](https://arxiv.org/abs/2605.05866)  
**OpenReview**: [https://openreview.net/forum?id=2Q4B95mpTf](https://openreview.net/forum?id=2Q4B95mpTf)  
**Code**: [https://github.com/Licht0812/XDecomposer](https://github.com/Licht0812/XDecomposer)  
**Area**: Medical Imaging  
**Keywords**: powder X-ray diffraction, multiphase separation, blind source separation, set prediction, self-supervised pretraining  
**Web**: [https://en.papernotes.org/NeurIPS2026/medical_imaging/xdecomposer_learning_prior-free_set_decomposition_for_multiphase_x-ray_diffracti/](https://en.papernotes.org/NeurIPS2026/medical_imaging/xdecomposer_learning_prior-free_set_decomposition_for_multiphase_x-ray_diffracti/)  

## TL;DR
To tackle severe peak overlap and unknown phase mixtures in multiphase powder X-ray diffraction (PXRD), XDecomposer formulates multiphase analysis as a blind source separation set-prediction task, combining self-supervised global pretraining, phase-query latent modulation, and physics-consistent continuous masking to cleanly disentangle single-phase signals and abundance ratios in one shot without candidate phase priors.

## Background & Motivation
Powder X-ray diffraction (PXRD) is a foundational characterization technique in condensed matter physics, crystallography, and materials discovery for determining crystalline structures. In practical experimental synthesis and industrial crystallization, samples routinely consist of complex multiphase mixtures whose overall observed diffraction pattern represents a linear superposition of individual single-phase Bragg reflections across a one-dimensional scattering angle grid. Classical full-profile refinement approaches, such as the Rietveld, Pawley, and Le Bail methods, strictly assume that the constituent crystalline phases are already known a priori; when unknown byproducts, polymorphic transformations, or precursor impurities violate this assumption, standard refinement routines diverge or yield unreliable quantitative analyses. While recent deep learning architectures have achieved impressive milestones in single-phase PXRD retrieval, classification, and generative structure prediction, they uniformly fail on multiphase mixtures because they lack the ability to disentangle overlapping composite signals.

The central bottleneck of multiphase phase identification is fundamentally mathematical: it is an underdetermined single-channel blind source separation (BSS) problem where multiple latent diffraction components with unknown identities, quantities, and relative proportions must be extracted from a single composite scan. The established paradigm across the field relies on sequential iterative subtraction, where a model identifies a dominant phase, simulates its diffraction contribution, subtracts it from the mixture, and repeats the search on the residual spectrum. However, because component proportions are unknown in advance, each subtraction is intrinsically imprecise; worse, severe peak overlap causes inaccurate subtractions to corrupt neighboring reflections of remaining phases, leading to catastrophic error accumulation across iterations.

Addressing the structural flaws of sequential subtraction, this work departs from candidate phase libraries and greedy matching loops by re-framing multiphase diffraction analysis as an unordered set prediction problem with dynamic phase cardinality. **Core idea: formulate multiphase PXRD analysis as an end-to-end blind source separation framework combining large-scale single-phase MAE pretraining with phase-query-guided latent modulation, leveraging physics-consistent continuous masking to directly disentangle single-phase components, abundance ratios, and phase activity from a single mixed spectrum in one shot.**

## Method

### Overall Architecture
XDecomposer uses a two-stage training scheme coupled with a modular one-dimensional set decomposition architecture. In Stage I, a global-context Transformer encoder is pretrained on single-phase PXRD patterns via an MAE-style masked autoencoding task over 100k crystal structures, capturing long-range Bragg reflection co-occurrence dependencies and crystallographic symmetries. In Stage II, the pretrained global encoder is frozen, and the downstream decomposition modules—hierarchical convolutional analyzer, phase-guided latent decomposition module, and physics-consistent reconstruction decoder—are trained end-to-end using permutation-invariant training (PIT) on multiphase mixtures to achieve cardinality-adaptive component separation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Mixed Pattern x(θ)<br/>3500-point normalized 1D scan"] --> B["Hierarchical Multi-Scale Extraction & Global Encoding<br/>1D CNN analyzer + Transformer bottleneck"]
    B --> C["Phase-Query Latent Modulation<br/>Learnable slot queries + spatial competition"]
    C --> D["Physics-Consistent Continuous Mask Reconstruction<br/>Skip fusion + soft mask decoding y_k = m_k ⊙ x"]
    D --> E["Output Unordered Component Set<br/>Decomposed single-phase patterns + activity logits + proportions"]
```

### Key Designs

**1. Hierarchical Multi-Scale Extraction & Global Encoding: Preserving Peak Geometry alongside Long-Range Symmetries**
Standard sequential or 1D CNN backbones either suffer from narrow receptive fields that miss distant reciprocal lattice relationships, or apply unconstrained global self-attention that blurs local sharp peak profiles. XDecomposer begins with a 4-layer 1D convolutional analyzer $E(x)$ with an overall downsampling factor of 20 to extract multi-scale spectral features, resolving peak broadening, pseudo-Voigt profiles, and background perturbations while keeping intermediate feature maps as skip connections $\mathcal{S}$. The downsampled sequence $h \in \mathbb{R}^{T \times D}$ is then fed into a pretrained 4-layer Transformer global context encoder $G(h)$, producing shared latent representations $z \in \mathbb{R}^{T \times D}$. Crystallographic physics dictates that multiple diffraction peaks originating from the same phase share strict structural factor and unit-cell constraints across the entire angular domain; the global bottleneck guarantees that single-phase components retain whole-pattern structural coherence.

**2. Phase-Query Latent Modulation: Unordered Slot Competition and Sample-Level Gating**
To handle variable numbers of constituent phases ($1 \le K \le K_{\max}$, set to $K_{\max}=4$) without candidate-phase databases, the model deploys a set of learnable phase queries $Q=\{q_k\}_{k=1}^{K_{\max}}$. Each query $q_k$ interacts with the shared latent sequence $z$ via cross-attention to summarize phase-specific context: $s_k = \text{CrossAttn}(q_k, z, z)$, which is subsequently projected to an activity logit $a_k = f_{\text{act}}(s_k)$ and FiLM modulation vectors $(\gamma_k, \beta_k) = f_{\text{mod}}(s_k)$. To allocate overlapping peak features stably and non-redundantly, the network enforces spatial competition at each latent position $t$:
$$w_{k,t} = \frac{\exp(\langle \gamma_k, z_t \rangle / \sqrt{D})}{\sum_{j=1}^{K_{\max}} \exp(\langle \gamma_j, z_t \rangle / \sqrt{D})}$$
Multiplying the spatial competition weight by the sample-level activity probability $p_k = \sigma(a_k)$ yields the effective slot weight $\alpha_{k,t} = w_{k,t} p_k$. These weights assemble spatially adaptive FiLM parameters $\tilde{\gamma}_t = \sum_k \alpha_{k,t} \gamma_k$ and $\tilde{\beta}_t = \sum_k \alpha_{k,t} \beta_k$, modulating the latent representation into $z'_t = z_t \odot (1 + \tilde{\gamma}_t) + \tilde{\beta}_t$. This explicit competition inside the latent space forces queries to specialize in distinct crystalline phases and avoids slot collapse.

**3. Physics-Consistent Continuous Mask Reconstruction: Strict Non-Negativity and Boundedness**
Directly regressing single-phase spectral intensities often produces unphysical negative intensities or invents hallucinated diffraction peaks in flat background regions. XDecomposer's decoder takes the modulated representation $z'$ alongside the multi-scale skip features $\mathcal{S}$ and predicts $K_{\max}$ soft continuous masks $m_k = \sigma(U_k) \in (0, 1)^L$. Each single-phase component is reconstructed via point-wise multiplication with the observed mixture:
$$\hat{y}_k = m_k \odot x$$
Because $x \ge 0$ and $m_k \in (0, 1)$, every separated component naturally satisfies $0 \le \hat{y}_k \le x$. The predicted intensity of any phase at any diffraction angle cannot exceed the total observed intensity, and any zero-background channel automatically suppresses the output, eliminating spurious noise peaks. The composite reconstructed mixture is synthesized by summing candidate single-phase outputs: $\hat{x} = \sum_{k=1}^{K_{\max}} \hat{y}_k$.

### Loss & Training
During training, permutation-invariant training (PIT) resolves assignment ambiguity between predicted unordered slots and ground-truth phases: $\pi^* = \arg\min_\pi \sum_{k=1}^K \mathcal{L}_{\text{decomp}}(\hat{y}_{\pi(k)}, y_k)$. The decomposition objective combines three physically motivated losses:
$$\mathcal{L}_{\text{decomp}} = \mathcal{L}_{\text{amp}} + \lambda_{\text{shape}} \mathcal{L}_{\text{shape}} + \lambda_{\text{geo}} \mathcal{L}_{\text{geo}}$$
where the amplitude term $\mathcal{L}_{\text{amp}} = \frac{1}{K}\sum_{k=1}^K \text{mean}[|\hat{y}_{\pi^*(k)} - y_k| \cdot (1 + \alpha y_k)]$ penalizes primary peak errors; the shape loss $\mathcal{L}_{\text{shape}} = -\text{SI-SDR}(\hat{y}, y)$ maximizes scale-invariant profile correlation; and the geometry loss $\mathcal{L}_{\text{geo}}$ applies L1 penalties to first- and second-order derivatives on square-root profiles to preserve line widths and Bragg angles. The overall objective incorporates slot activity binary cross-entropy $\mathcal{L}_{\text{act}}$ and mixture consistency $\mathcal{L}_{\text{mix}} = \|\hat{x} - x\|_1$:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{decomp}}^{\text{PIT}} + \lambda_{\text{act}} \mathcal{L}_{\text{act}} + \lambda_{\text{mix}} \mathcal{L}_{\text{mix}}$$

## Key Experimental Results

### Main Results
Experiments were conducted on both simulated diffraction mixtures (MP500 Materials Project dataset with 100,315 crystal structures augmented via PySimXRD with instrumental geometry and broadening variations) and the experimental RRUFF mineral database (662 experimental single-phase scans after WPEM baseline stripping). Baselines encompass domain-specific PXRD models (XQueryer, XRD_Proportion_Inference, XRDAutoAnalyzer) and general sequence architectures (Transformer, iTransformer, PatchTST).

#### Comparison on Simulated Mixtures (K = 2, 3, 4)

| K | Method Type | Model | Pearson ↑ | Peak Shift (°) ↓ | ΔFWHM (°) ↓ | Top-1 (%) ↑ | Top-10 (%) ↑ |
|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **K=2** | Domain | XQueryer | 0.6873 | 0.0363 | 5.0005 | N/A | N/A |
| | Domain | XRD_Proportion_Inference | 0.6330 | 0.0742 | 10.7957 | 30.44 | 43.90 |
| | Domain | XRDAutoAnalyzer | 0.0135 | 0.0897 | 27.5939 | 1.62 | 2.43 |
| | Sequence | Transformer | 0.9486 | 0.0322 | 3.1322 | 76.43 | 88.17 |
| | Sequence | iTransformer | 0.9291 | 0.0347 | 3.6935 | 74.25 | 86.42 |
| | Sequence | PatchTST | 0.9278 | 0.0336 | 3.3702 | 75.29 | 86.74 |
| | **Proposed** | **XDecomposer** | **0.9691** | **0.0272** | **2.4330** | **87.92** | **92.50** |
| **K=3** | Domain | XQueryer | 0.5943 | 0.0501 | 8.6083 | N/A | N/A |
| | Domain | XRD_Proportion_Inference | 0.5274 | 0.0773 | 12.2785 | 13.95 | 23.35 |
| | Sequence | Transformer | 0.8608 | 0.0414 | 4.4464 | 64.60 | 78.62 |
| | Sequence | iTransformer | 0.7949 | 0.0444 | 4.9595 | 58.19 | 72.45 |
| | Sequence | PatchTST | 0.8010 | 0.0429 | 4.4322 | 60.21 | 73.94 |
| | **Proposed** | **XDecomposer** | **0.9101** | **0.0389** | **3.7836** | **81.13** | **86.81** |
| **K=4** | Domain | XQueryer | 0.5372 | 0.0612 | 12.9371 | N/A | N/A |
| | Domain | XRD_Proportion_Inference | 0.4092 | 0.0799 | 13.2168 | 5.68 | 11.25 |
| | Sequence | Transformer | 0.7491 | 0.0499 | 5.7736 | 48.41 | 62.13 |
| | Sequence | iTransformer | 0.7084 | 0.0527 | 6.4041 | 40.54 | 53.52 |
| | Sequence | PatchTST | 0.7146 | 0.0519 | 5.7424 | 42.66 | 55.81 |
| | **Proposed** | **XDecomposer** | **0.8322** | **0.0480** | **5.2410** | **69.68** | **76.21** |

#### Five-Fold Cross-Validation on RRUFF Real Mineral Data (K = 2, 3, 4)

| K | Model | Pearson ↑ | Peak Shift (°) ↓ | ΔFWHM (°) ↓ | Top-1 (%) ↑ | Top-10 (%) ↑ |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **K=2** | XQueryer | 0.6519 ± 0.0244 | 0.0164 ± 0.0006 | 1.0097 ± 0.0842 | N/A | N/A |
| | Transformer | 0.5117 ± 0.0114 | 0.0245 ± 0.0011 | 2.7504 ± 0.2616 | 40.68 ± 1.66 | 66.80 ± 2.32 |
| | iTransformer | 0.5984 ± 0.0150 | 0.0221 ± 0.0027 | 3.3806 ± 0.5232 | 49.34 ± 3.28 | 89.30 ± 4.36 |
| | PatchTST | 0.5544 ± 0.0099 | 0.0183 ± 0.0014 | 2.7112 ± 0.4100 | 49.08 ± 0.89 | 76.75 ± 1.62 |
| | **XDecomposer** | **0.6956 ± 0.0091** | 0.0197 ± 0.0018 | 1.4538 ± 0.1293 | **65.31 ± 2.62** | **97.51 ± 0.67** |
| **K=3** | XQueryer | 0.5294 ± 0.0012 | 0.0221 ± 0.0019 | 1.4311 ± 0.2081 | N/A | N/A |
| | Transformer | 0.3304 ± 0.0134 | 0.0302 ± 0.0021 | 3.3232 ± 0.3127 | 26.49 ± 3.15 | 48.84 ± 2.57 |
| | iTransformer | 0.3961 ± 0.0063 | 0.0279 ± 0.0018 | 4.0545 ± 0.5033 | 34.42 ± 1.41 | 64.65 ± 0.76 |
| | **XDecomposer** | **0.5821 ± 0.0070** | 0.0286 ± 0.0015 | 2.0912 ± 0.0545 | **53.49 ± 1.48** | **92.96 ± 1.38** |
| **K=4** | XQueryer | 0.4651 ± 0.0017 | 0.0277 ± 0.0017 | 1.8599 ± 0.2528 | N/A | N/A |
| | Transformer | 0.2461 ± 0.0097 | 0.0342 ± 0.0017 | 3.9567 ± 0.3040 | 21.02 ± 1.92 | 38.86 ± 2.28 |
| | iTransformer | 0.2834 ± 0.0107 | 0.0328 ± 0.0016 | 4.7631 ± 0.4952 | 25.86 ± 2.41 | 50.34 ± 1.02 |
| | **XDecomposer** | **0.5009 ± 0.0074** | 0.0359 ± 0.0018 | 2.6735 ± 0.1577 | **41.90 ± 1.74** | **87.36 ± 1.80** |

### Ablation Study
Ablations on simulated four-phase mixtures ($K=4$) evaluate architectural components and reconstruction designs:

| Variant | Pearson ↑ | Peak Shift (°) ↓ | ΔFWHM (°) ↓ | Top-1 (%) ↑ | Note |
|:---|:---:|:---:|:---:|:---:|:---|
| **Full XDecomposer** | **0.8307** | **0.0486** | **5.2546** | **69.76** | Full model with all modules |
| w/o multi-scale skip fusion | 0.4649 | 0.0635 | 17.7708 | 11.58 | Loses high-frequency peak width; ΔFWHM spikes by 238% |
| w/o geometry constraint | 0.4273 | 0.0709 | 11.9110 | 15.24 | Line curvature distorted; retrieval degrades sharply |
| w/o phase-guided modulation | 0.4197 | 0.0744 | 12.2133 | 15.41 | Latent slot disentanglement fails |
| w/o global-context encoder $G(\cdot)$ | 0.4124 | 0.0813 | 13.5547 | 12.30 | Worst structural ablation; loses reciprocal lattice context |
| Direct Output | 0.3439 | 0.0682 | 16.3048 | 14.24 | Unconstrained regression introduces severe spurious peaks |
| Hard Mask Output | 0.1916 | 0.1276 | 22.3597 | 2.35 | Binary partitioning collapses under peak overlap |
| w/o mixture-consistency loss $\mathcal{L}_{\text{mix}}$ | 0.7912 | 0.0524 | 5.4364 | 60.34 | Reconstruction sum drifts from input mixture |
| w/o self-supervised pretraining | 0.4067 | 0.0787 | 13.5071 | 14.00 | Training from scratch fails to capture diffraction priors |

### Key Findings
- **Skip Connections and Soft Masking are Vital for Peak Line-Shapes**: Omitting multi-scale skip connections causes $\Delta\text{FWHM}$ to blow up from 5.25° to 17.77°, proving that deep convolutions without skip fusion erase acute reflection profiles. Binarizing soft masks into hard assignments collapses Top-1 retrieval to 2.35%, confirming that overlapping reflections physically demand smooth continuous decomposition.
- **Pretraining Governs Generalization**: Ablating Stage I self-supervised MAE pretraining drops $K=4$ Top-1 accuracy from 69.68% to 14.00%, confirming that learning single-phase Bragg peak co-occurrences on large-scale databases is essential to solve underdetermined multiphase separation.
- **Sim-to-Real Resilience**: Even under real-world instrument noise and baseline drift in RRUFF minerals, XDecomposer delivers an 87.36% Top-10 retrieval accuracy under four-phase mixtures, outperforming sequence models by over 37 percentage points.

## Highlights & Insights
- **Formulating PXRD Multiphase Analysis as Permutation-Invariant Blind Source Separation**: Bypasses the decades-old dependence on candidate phase libraries and sequential subtraction loops, unlocking true prior-free, one-shot source decomposition.
- **Physics-Compliant Continuous Masking**: By parameterizing single-phase outputs through point-wise multiplication with the input spectrum, the network natively satisfies $0 \le \hat{y}_k \le x$, preventing unphysical hallucinations in flat background regions.
- **Seamless Integration with Crystallography Toolchains**: Outputs standardized 1D PXRD profiles that feed directly into downstream crystal structure identifiers (e.g., XQueryer), refinement software (e.g., WPEM, Rietveld), or inverse generative models.

## Limitations & Future Work
- **Fixed Slot Cardinality Ceiling**: The present architecture fixes $K_{\max}=4$, which accommodates the majority of synthetic and mineral mixtures, but requires dynamic slot scaling for high-entropy alloys or multi-mineral rocks with $\ge 5$ phases.
- **Experimental Strain & Orientation Distortions**: Severe preferred orientations and micro-strain cause non-uniform peak intensity distortion and anisotropic peak broadening; incorporating differentiable crystallographic physics modules into fine-tuning will further close the sim-to-real gap.

## Related Work & Insights
- **vs XRDAutoAnalyzer & Sequential Subtraction**: Sequential subtraction schemes suffer from catastrophic error accumulation when overlapping peaks are subtracted, yielding only 0.14% Top-1 accuracy at $K=4$; XDecomposer performs joint parallel separation across slots.
- **vs XQueryer & Single-Phase Identifiers**: While XQueryer excels at single-phase identification, applying it directly to mixed inputs yields degraded Pearson scores (0.5372 at $K=4$); XDecomposer serves as an upstream blind separation engine to restore clean single-phase inputs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First prior-free set-prediction BSS framework for multiphase PXRD, featuring mathematically elegant physical constraints.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning the 100k MP500 simulation corpus and real-world RRUFF minerals across varying phase counts and proportions.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulations, rigorous crystallographic background, and complete ablation insights.
- Value: ⭐⭐⭐⭐⭐ Resolves a long-standing bottleneck in crystallography and high-throughput materials discovery.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] 3D Field of Junctions: A Noise-Robust, Training-Free Structural Prior for Volumetric Inverse Problems](https://en.papernotes.org/ECCV2026/medical_imaging/3d_field_of_junctions_a_noise-robust_training-free_structural_prior_for_volumetr/)
- [\[ECCV 2026\] BrainFIBRE: A Foundation Model via Information Decomposition for Brain Microstructure](https://en.papernotes.org/ECCV2026/medical_imaging/brainfibre_a_foundation_model_via_information_decomposition_for_brain_microstruc/)
- [\[NeurIPS 2026\] A Steerable Deep Network for Model-Free Diffusion MRI Registration](https://en.papernotes.org/NeurIPS2026/medical_imaging/a_steerable_deep_network_for_model-free_diffusion_mri_registration/)
- [\[NeurIPS 2026\] Positive-Unlabeled Preference Optimization for Chest X-Ray Report Generation](https://en.papernotes.org/NeurIPS2026/medical_imaging/positive-unlabeled_preference_optimization_for_chest_x-ray_report_generation/)
- [\[AAAI 2026\] PriorRG: Prior-Guided Contrastive Pre-training and Coarse-to-Fine Decoding for Chest X-ray Report Generation](../../AAAI2026/medical_imaging/priorrg_prior-guided_contrastive_pre-training_and_coarse-to-fine_decoding_for_ch.md)

</div>

<!-- RELATED:END -->

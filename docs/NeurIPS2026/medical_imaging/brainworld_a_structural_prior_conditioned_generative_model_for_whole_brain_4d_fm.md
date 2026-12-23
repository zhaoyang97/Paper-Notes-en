---
title: >-
  [Paper Note] BrainWorld: A Structural-Prior-Conditioned Generative Model for Whole-Brain 4D fMRI Dynamics
distinctions: [Oral]
description: >-
  [NeurIPS 2026][Medical Imaging][4D fMRI Generation] BrainWorld formalizes whole-brain 4D fMRI generation as a structural-prior-conditioned spatiotemporal latent diffusion process, leveraging subject-level sMRI to guide future fMRI denoising and evaluating 400-frame autoregressive rollouts with regional metrics alongside downstream representation transfer.
tags:
  - "NeurIPS 2026"
  - "Medical Imaging"
  - "4D fMRI Generation"
  - "Structural Prior Conditioning"
  - "Diffusion Transformer"
  - "Foundation Model"
  - "Multimodal Representation Learning"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/medical_imaging/brainworld_a_structural_prior_conditioned_generative_model_for_whole_brain_4d_fm/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/medical_imaging/brainworld_a_structural_prior_conditioned_generative_model_for_whole_brain_4d_fm/) for clean math rendering, diagrams, and cross-venue search.

# BrainWorld: A Structural-Prior-Conditioned Generative Model for Whole-Brain 4D fMRI Dynamics

**Conference**: NeurIPS 2026  
**arXiv**: [2606.17742](https://arxiv.org/abs/2606.17742)  
**Code**: [https://github.com/braindynamics-lab/BrainWorld](https://github.com/braindynamics-lab/BrainWorld)  
**Area**: Medical Imaging  
**Keywords**: 4D fMRI Generation, Structural Prior Conditioning, Diffusion Transformer, Foundation Model, Multimodal Representation Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/medical_imaging/brainworld_a_structural_prior_conditioned_generative_model_for_whole_brain_4d_fm/](https://en.papernotes.org/NeurIPS2026/medical_imaging/brainworld_a_structural_prior_conditioned_generative_model_for_whole_brain_4d_fm/)  

## TL;DR
BrainWorld formalizes whole-brain 4D fMRI generation as a structural-prior-conditioned spatiotemporal latent diffusion process, leveraging subject-level sMRI to guide future fMRI denoising and evaluating 400-frame autoregressive rollouts with regional metrics alongside downstream representation transfer.

## Background & Motivation
Whole-brain 4D functional magnetic resonance imaging (fMRI) non-invasively tracks blood-oxygen-level-dependent (BOLD) dynamics across space and time, offering an indispensable lens into human cognition, complex functional connectivity, and neurological pathology. However, capturing continuous, high-fidelity spatiotemporal brain activity is profoundly constrained by prohibitive acquisition expenses, participant fatigue, and motion artifacts. Particularly in specialized research domains such as rare neurological disorders, small-cohort cognitive tasks, and naturalistic movie-watching paradigms, prolonged high-quality 4D fMRI records are severely lacking, hindering comprehensive brain dynamics research.

The fundamental tension resides in how existing computational models address brain function: prevailing fMRI foundation models are predominantly engineered around discriminative proxy objectives—such as masked signal reconstruction, predictive representation learning, or contrastive pretraining—and existing generative variants remain largely restricted to coarse region-of-interest (ROI) parcellations rather than modeling continuous 4D voxel-level dynamics. Concurrently, conventional structural-functional multimodal approaches routinely treat anatomical MRI (sMRI) and functional fMRI as parallel, symmetric inputs fused via late concatenation or token bottlenecking. This setup overlooks the neurobiological reality that dynamic functional brain processes unfold strictly upon a subject's static anatomical physical scaffold, failing to utilize structural geometry as an asymmetrical inductive prior during functional trajectory generation.

Inspired by cognitive world models and modern video diffusion transformers, this paper reframes 4D fMRI synthesis as condition-aware spatiotemporal generative modeling under subject-specific anatomical constraints. **Core idea: BrainWorld introduces a two-stage latent diffusion framework that compresses 4D voxel-level fMRI via a 3D Haar wavelet-fusion VAE, and trains a conditional Diffusion Transformer (DiT) where sMRI structural priors and dynamic functional context explicitly condition the denoising trajectory, supporting window-by-window generation and a separate path for extracting representations from observed data.**

## Method

### Overall Architecture
BrainWorld predicts the next window of whole-brain voxel-level fMRI from an observed window, rather than predicting only regional averages. Stage I trains a Wavelet-Fusion VAE to compress each frame in space while retaining all 40 frames; Stage II trains a Structural-Prior-Conditioned DiT to generate the next latent window from noise, given the current latent window, past functional connectivity (FC), subject-level sMRI, and optional audiovisual stimuli. At inference, Autoregressive Rollout decodes each new window into voxels and feeds the result back into the next step. Downstream Transfer follows two independent paths: reading intermediate DiT states from observed windows and augmenting the training set with decoded predictions. The diagram shows inference and downstream paths; adding noise to a real future window is a training step.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Observed fMRI window"] --> B["Wavelet-Fusion VAE<br/>Frame-wise spatial encoding"]
    B -->|Current latent window| C["Structural-Prior-Conditioned DiT"]
    A -->|Initial past FC| C
    D["Subject-level sMRI<br/>Optional aligned audiovisual stimuli"] --> C
    N["Gaussian noise"] --> C
    C -->|Next latent window| R["Autoregressive Rollout<br/>Frozen VAE decoding"]
    R -->|Generated latent window and updated FC| C
    R --> O["Concatenated voxel-level 4D sequence"]
    C -.->|Observed-window features, no sampling| T["Downstream Transfer"]
    O -.->|Training-set augmentation only| T
```

### Key Designs

**1. Wavelet-Fusion VAE: Compress space without merging frames**

Running diffusion directly on whole-brain volumes is costly and spends much of that computation on voxels outside the brain. In MNI152 space, BrainWorld crops the standardized $96^3$ voxel grid to $80\times96\times80$. A shared 3D encoder applies three spatial downsampling stages per frame to produce a continuous latent of shape $16\times10\times12\times10$. Each window still has 40 frames, and three symmetric upsampling stages restore the cropped resolution.

To reduce the loss of spatial detail during downsampling, wavelet-fusion blocks apply a fixed 3D Haar transform to intermediate encoder and decoder features, then fuse low- and high-frequency spatial cues back into the feature stream through residual connections. The VAE preserves spatial information frame by frame; Stage II models how that information evolves across frames.

**2. Structural-Prior-Conditioned DiT: Use anatomy during denoising rather than fusing features afterward**

The DiT splits the noisy target latent into spatial patches without dropping the temporal axis and uses the current latent window as a forecasting anchor. Frozen BrainIAC extracts an anatomical embedding from T1-weighted sMRI. For past FC, the model computes pairwise Pearson correlations between Schaefer-100 regional time series from the current fMRI window and encodes them with frozen BrainMass. Naturalistic-stimulus tasks can also use video and audio clips encoded with V-JEPA 2.1 and W2v-BERT 2.0, respectively, with stimulus intervals shifted 5 seconds earlier than the corresponding BOLD intervals.

Each DiT block reads concatenated condition tokens through cross-attention. In parallel, attention fuses modality-level global vectors; the model combines this result with the diffusion timestep embedding to produce adaptive normalization and residual gates for the self-attention, cross-attention, and MLP branches. Thus sMRI influences how functional trajectories are generated. Here, “prior” means a model condition, not an explicit Bayesian prior or a causal constraint.

**3. Autoregressive Rollout: Use each generated window as the new history**

One denoising run generates only the next 40 latent frames. The frozen VAE decoder recovers the voxel window, from which the model recomputes Schaefer-100 past FC to obtain an 800-dimensional embedding for the next step. That step reuses the generated latent window, keeps the sMRI embedding fixed, and advances audiovisual conditions to the new target interval when available. For a 400-frame prediction, one real window seeds the first step, and generated windows drive the rest. Concatenating 10 generated blocks gives about 4.8 minutes at the standardized sampling interval of 0.72 seconds.

**4. Downstream Transfer: Separate observed-window representations from generated-example augmentation**

Representation extraction uses only a labeled observed window, with no future window, generated sample, or FC input. For that same latent window, the model reads DiT hidden states at diffusion timesteps $t\in\{0,50,100,150\}$ and at the sixth, fourth, second, and first layers counting backward from the end. It mean-pools over tokens and concatenates the resulting vectors across timesteps and layers. The structural-prior variant injects sMRI inside the DiT; the late-concatenation control extracts sMRI and fMRI features separately and merges them only before the downstream head.

Generated-example augmentation (GE) instead uses predicted sequences to expand the training set. They inherit the subject labels and sMRI of the real conditioning samples, while validation and test sets contain only real samples. The GE ratio is the number of generated examples divided by the number of real training examples. Label inheritance is part of the augmentation protocol, not evidence that the generated sequences are independent biological measurements.

### Loss & Training

Stage I trains the VAE with foreground-weighted absolute voxel error and three additional terms: suppressing reconstructed background amplitude, matching frame-wise 3D Haar coefficients, and regularizing the latent distribution with KL divergence.

Stage II adds noise to the real next-window latent $u_0$ using a 1000-step cosine schedule. The DiT fits the velocity target $v=\sqrt{\bar{\alpha}_t}\epsilon-\sqrt{1-\bar{\alpha}_t}u_0$ with squared error and recovers a clean latent estimate $\hat{u}_0$ from the predicted velocity for direct supervision:

$$\mathcal{L}_{\mathrm{StageII}}=\mathcal{L}_v+0.05\,\mathrm{SmoothL1}(\hat{u}_0,u_0).$$

During training, learned null embeddings replace missing or randomly dropped conditions. Mixed-state pretraining omits audiovisual conditions; fine-tuning enables them on CineBrain and StudyForrest, leaving HCP Movie out of this stage for external evaluation.

## Key Experimental Results

### Main Results
BrainWorld was pre-trained and evaluated on 22 public datasets spanning resting-state, cognitive task-evoked, naturalistic movie viewing, and clinical disease cohorts. Generative forecasting was comprehensively benchmarked against leading models (BrainMAE, BrainLM, NeuroSTORM, and a MONAI-based 3D latent diffusion baseline) across a 400-frame prediction horizon evaluating ROI-level MSE, RMSE, and Pearson correlation $R$. Downstream representation transfer was evaluated under both full fine-tuning and frozen-backbone linear probing.

**Long-Horizon 400-Frame 4D fMRI Generation Performance across Four Datasets**

| Dataset | Evaluation Setting | Metric | Ours (BrainWorld) | Best Table S4 baseline (per metric) | Gain / Relative Margin |
|---|---|---|---|---|---|
| HCP LR1 (Resting-state) | Internal | MSE ↓ | **0.185 ± 0.027** | 0.405 ± 0.024 (MONAI) | Error reduced by 54.3% |
| HCP LR1 (Resting-state) | Internal | Pearson $R$ ↑ | **0.637 ± 0.052** | 0.259 ± 0.040 (MONAI) | Correlation gained +0.378 |
| SALD (Resting-state) | External Unseen | MSE ↓ | **0.218 ± 0.082** | 0.295 ± 0.015 (MONAI) | Error reduced by 26.1% |
| SALD (Resting-state) | External Unseen | Pearson $R$ ↑ | **0.596 ± 0.155** | 0.508 ± 0.032 (MONAI) | Correlation gained +0.088 |
| CineBrain (Audiovisual) | Internal Stimulus | MSE ↓ | **0.295 ± 0.023** | 0.790 ± 0.256 (BrainLM) | Error reduced by 62.7% |
| CineBrain (Audiovisual) | Internal Stimulus | Pearson $R$ ↑ | **0.857 ± 0.011** | 0.297 ± 0.106 (BrainLM) | Correlation gained +0.560 |
| HCP Movie (Audiovisual) | External Unseen | MSE ↓ | **0.454 ± 0.020** | 0.528 ± 0.230 (MONAI) | Error reduced by 14.0% |
| HCP Movie (Audiovisual) | External Unseen | Pearson $R$ ↑ | **0.081 ± 0.037** | 0.056 ± 0.033 (MONAI) | +0.025; low absolute correlation |

**Downstream Demographic and Clinical Diagnosis Tasks under Full Fine-Tuning (Table 1 Excerpt)**

| Dataset / Task | Modality | Metric | BrainWorld (F+S-prior) | Brain Harmony (F+S) | Omni-fMRI (F) | BrainLM (F) |
|---|---|---|---|---|---|---|
| ABIDE Age Regression | F+S | MSE ↓ / $R$ ↑ | **0.062 / 0.948** | 0.373 / 0.753 | 0.427 / 0.734 | 0.907 / 0.239 |
| NKI Age Regression | F+S | MSE ↓ / $R$ ↑ | **0.083 / 0.962** | 0.171 / 0.822 | 0.088 / 0.959 | 0.503 / 0.678 |
| SALD Age Regression | F+S | MSE ↓ / $R$ ↑ | **0.107 / 0.935** | 0.188 / 0.667 | 0.182 / 0.909 | 0.677 / 0.634 |
| ABCD Gender Classif. | F+S | ACC / F1 ↑ | **80.75% / 80.75%** | 75.17% / 75.16% | 77.01% / 76.91% | 59.24% / 58.74% |
| BHRC Gender Classif. | F+S | ACC / F1 ↑ | **79.94% / 79.84%** | 69.50% / 68.74% | 75.86% / 75.96% | 57.09% / 54.69% |

### Ablation Study

**Multimodal Fusion Paradigms and Representation Routing under Frozen-Backbone Linear Probing**

| Configuration | Modality | NKI Education (ACC / F1) | ABCD Gender (ACC / F1) | SALD Age (MSE ↓ / $R$ ↑) | ADNI MCI Diagnosis (ACC / F1) |
|---|---|---|---|---|---|
| Brain-DiT Baseline | F | 62.80% / 60.26% | 55.47% / 52.37% | 0.666 / 0.495 | 47.03% / 46.94% |
| BrainIAC (Structural) | S | 63.93% / 62.97% | 65.76% / 65.69% | 0.416 / 0.750 | 73.73% / 73.56% |
| Brain Harmony (Hub Concat) | F + S | 81.48% / 80.66% | 70.13% / 69.42% | 0.386 / 0.802 | 58.33% / 58.28% |
| BrainWorld (Functional-only F) | F | 86.76% / 86.27% | 69.81% / 69.80% | 0.380 / 0.792 | 67.82% / 67.77% |
| BrainWorld (Late Concat F+S-concat) | F + S | 81.62% / 81.53% | 67.31% / 67.25% | 0.442 / 0.754 | 67.36% / 67.31% |
| **BrainWorld (Structural Prior F+S-prior)** | **F + S** | **87.67% / 87.21%** | **74.09% / 74.10%** | **0.269 / 0.830** | **76.27% / 76.26%** |

### Key Findings
- **Denoising-time sMRI conditioning transfers better than late concatenation**: In the frozen-backbone comparison with the same architecture, NKI education classification accuracy falls from 86.76% with fMRI alone to 81.62% with late concatenation, while structural conditioning reaches 87.67%. The mean results on all four tasks in the table favor this fusion strategy but do not establish a physiological causal relationship between structure and function.
- **Generated examples improved results on real test data in two tasks**: HCP-400 gender classification accuracy rose from 81.45% to 85.39% at $\text{GE}=1.0$ (+3.94 percentage points); SALD-400 age-regression Pearson correlation rose from 0.7613 to 0.8104 at $\text{GE}=0.75$ (+0.0491). Most baselines degraded as GE increased, but not every baseline failed to benefit.
- **Matching regional amplitudes does not imply matching frame-by-frame trajectories**: CineBrain is an internal evaluation dataset. Across 38 held-out runs, predicted 400-frame temporal RMS amplitudes agree with measured amplitudes across Schaefer-100 parcels ($r=0.912$ across parcels, cosine similarity 0.973, slope 0.918). That measures the spatial distribution of amplitudes. On the external HCP Movie dataset, mean regional time-series correlation is only 0.081: higher than MONAI's 0.056, but still low in absolute terms.

## Highlights & Insights
- **Asymmetric anatomical conditioning**: sMRI stays fixed during rollout and influences denoising through cross-attention and global gating. This is a modeling choice, not evidence of biological causality.
- **What the long-horizon results establish**: The model generates 400-frame voxel sequences window by window. Figure 3(a) shows one representative subject, while Table S4 compares regional time series; neither establishes general voxel-level fidelity.
- **Two downstream uses**: Generated windows inherit their conditioning samples' labels and improve real-test performance in two augmentation evaluations. A separate path reads intermediate DiT features directly from observed windows.

## Limitations & Future Work
- **Autoregressive Latent Rollout Latency**: Generating 400 frames requires 10 sequential windows, and errors can accumulate over the rollout. Appendix C.6 reports about 95.5 hours for the full evaluation pipeline, including sampling, decoding, and ROI metric computation—not the latency of generating one sequence. Hierarchical rollout or distillation could help reduce the cost.
- **Coarse External Stimulus Alignment**: Stimulus conditioning relies on fixed 5-second hemodynamic lag assumptions and frozen external audio/video backbones, which may overlook region-specific hemodynamic response function (HRF) variability.
- **Statistical Coupling vs. Biological Causality**: Current conditioning provides computational evidence for structural-functional coupling, but does not yet establish biophysical causal modeling for in-silico structural lesion intervention.

## Related Work & Insights
- **vs MONAI-based 3D Latent Diffusion**: MONAI stacks time frames along the channel axis. Figure 3(a) shows voxel error maps for one representative subject, while Table S4 reports lower regional forecast errors for BrainWorld on four datasets. The comparison changes both the architecture and conditioning inputs, so it does not isolate the effect of sMRI.
- **vs Brain Harmony**: Brain Harmony compresses sMRI and fMRI into shared 1D hub tokens for representation fusion; BrainWorld casts sMRI into an asymmetric anatomical prior that directly conditions dynamic 4D fMRI synthesis, delivering both generative rollout and stronger downstream transfer.
- **vs BrainLM / NeuroSTORM**: These methods focus primarily on masked self-supervised reconstruction or ROI-level time series; BrainWorld establishes an expressive generative world model in continuous voxel latent space, consistently outperforming them on demographic and disease classification benchmarks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering framework casting whole-brain 4D fMRI generation as a structural-prior-conditioned latent diffusion world model.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Pretrained and evaluated across 22 multi-cohort datasets covering long-horizon generation, data augmentation, and downstream transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, rigorous neurobiological and machine learning motivation, and detailed ablation analyses.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational paradigm for 4D neuroimaging generation, offering immense promise for data augmentation in rare neurological disorders and multimodal foundation modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MIRAGE: Adaptive Multimodal Gating for Whole-Brain fMRI Encoding](mirage_adaptive_multimodal_gating_for_whole_brain_fmri_encoding.md)
- [\[NeurIPS 2026\] Flow Matching with In-Context Priors for Out-of-Distribution Brain Dynamics](https://en.papernotes.org/NeurIPS2026/medical_imaging/flow_matching_with_in_context_priors_for_out_of_distribution_brain_dynamics/)
- [\[CVPR 2026\] Continual Learning for fMRI-Based Brain Disorder Diagnosis via Functional Connectivity Matrices Generative Replay](../../CVPR2026/medical_imaging/forge_continual_learning_for_fmri_based_brain_disorder_diagnosis.md)
- [\[NeurIPS 2025\] Scalable Diffusion Transformer for Conditional 4D fMRI Synthesis](../../NeurIPS2025/medical_imaging/scalable_diffusion_transformer_for_conditional_4d_fmri_synthesis.md)
- [\[NeurIPS 2026\] SPERA: Spherical Prior EEG Foundation Model with Geometry- and Frequency-Aware Latent Prediction](https://en.papernotes.org/NeurIPS2026/medical_imaging/spera_spherical_prior_eeg_foundation_model_with_geometry-_and_frequency-aware_la/)

</div>

<!-- RELATED:END -->

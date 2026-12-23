---
title: >-
  [Paper Note] BrainWideBench: Benchmarking large-scale pretraining and across-animal transfer in multi-region neural recordings
description: >-
  [ICLR 2027][Computational Biology][Neural Foundation Models] A unified benchmark on 139 mice and 276 brain regions from the IBL Brainwide Map evaluating across-animal transfer across behavior decoding, neural activity prediction, and zero-shot brain region identification.
tags:
  - ICLR 2027
  - Computational Biology
  - Neural Foundation Models
  - Across-Animal Transfer
  - Multi-Region Electrophysiology
  - Neural Decoding
date: 2026-12-19
content_hash: 24ae2f1f44fd4201
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/brainwidebench_benchmarking_large-scale_pretraining_and_across-animal_transfer_i/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/brainwidebench_benchmarking_large-scale_pretraining_and_across-animal_transfer_i/) for clean math rendering, diagrams, and cross-venue search.

# BrainWideBench: Benchmarking large-scale pretraining and across-animal transfer in multi-region neural recordings

**Conference**: ICLR 2027  
**arXiv**: [2609.22064](https://arxiv.org/abs/2609.22064)  
**OpenReview**: [https://openreview.net/forum?id=n4jJegAcQz](https://openreview.net/forum?id=n4jJegAcQz)  
**Area**: Computational Biology  
**Keywords**: neural foundation models, across-animal transfer, multi-region electrophysiology, neural decoding, benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/brainwidebench_benchmarking_large-scale_pretraining_and_across-animal_transfer_i/](https://en.papernotes.org/ICLR2027/computational_biology/brainwidebench_benchmarking_large-scale_pretraining_and_across-animal_transfer_i/)  

## TL;DR
Built on over 600 hours of single-spike recordings across 276 brain regions and 139 mice from the IBL Brainwide Map, BrainWideBench establishes a unified across-animal transfer benchmark spanning behavior decoding, neural activity prediction, and zero-shot brain region classification, revealing that pretraining beats single-session baselines yet no current method generalizes uniformly across all three axes.

## Background & Motivation
High-density electrophysiology such as Neuropixels now allows simultaneous single-cell, single-spike recordings from hundreds to thousands of neurons distributed across cortex, thalamus, hippocampus, and cerebellum. Inspired by foundation models in language and vision, a growing line of neural modeling work—including POYO+, POSSM, NDT-Stitch, MtM, and NuCLR—aims to pretrain shared representations across animals and brain regions rather than fitting isolated single-session models.

Progress toward genuinely general-purpose neural models, however, has been held back by fragmented evaluation. Prior spike-resolution benchmarks such as NLB, FALCON, and Sensorium are restricted to a handful of subjects, narrow anatomical coverage, or a single predictive objective, while individual papers routinely introduce custom splits and metrics. Building a unified brain-wide transfer benchmark was previously blocked both by cross-laboratory heterogeneity in experimental protocols, spike sorting, and histology alignment, and by conflicting quality-control and temporal splitting constraints across downstream tasks.

The release of the International Brain Laboratory (IBL) Brainwide Map removes this data bottleneck by providing 688 standardized Neuropixels insertions across 139 mice performing a common visually guided decision-making task, complete with synchronized behavioral tracking and Allen CCF anatomical registration. **Core idea: construct a strictly animal-disjoint benchmark on the IBL Brainwide Map organized around three complementary task suites—behavior decoding (TS1), neural activity prediction (TS2), and zero-shot brain region identification (TS3)—to measure whether pretrained neural representations jointly generalize across behavior, population dynamics, and anatomy.**

## Method

### Overall Architecture
BrainWideBench curates 452 quality-controlled recording sessions (over 600 hours, 276 brain regions) from 139 mice in the IBL Brainwide Map and enforces a strict animal-level partition: 126 mice (423 sessions, 274 regions) form the pretraining corpus with full behavioral and anatomical supervision, while 13 held-out mice (29 sessions, 124 regions) form the evaluation cohort. Evaluation is structured around three orthogonal task suites totaling 12 tasks: TS1 probes supervised fine-tuning for decoding eight behavioral and stimulus variables; TS2 probes spatiotemporal population dynamics through co-smoothing and forecasting; and TS3 probes whether unit-level representations recover 10 coarse Cosmos-level brain regions in a zero-shot setting without region labels from evaluation animals.

To compare heterogeneous model families on common ground, the benchmark categorizes baselines into single-session models, task-suite-supervised (TSS) pretrained models whose pretraining objective directly aligns with the downstream suite, and task-suite-unsupervised (TSU) pretrained models trained with an objective disjoint from the target suite. All sessions are distributed in standardized `torch_brain` format along with session-, probe-, and unit-level quality-control (QC) metadata and a significance-gated ranking protocol.

### Key Designs

**1. Strict Animal-Level Separation and Dual Dataset Builds: Preventing Subject Memorization while Respecting Task QC Needs**

To guarantee genuine across-animal transfer without leaking subject-specific structure, BrainWideBench first applies a two-stage QC filter (requiring passing behavior, neural signal, and probe alignment checks across all sessions of a mouse) to isolate 28 candidate animals. A seeded greedy search then selects 10 evaluation mice that each cover at least two Cosmos-level regions while minimizing discarded probes, supplemented by 3 additional mice from a curated cerebellum cohort to preserve rare cerebellar coverage, yielding 13 held-out mice (29 sessions) versus 126 pretraining mice (423 sessions).

Because pilot experiments showed that removing lower-QC units hurts behavioral decoding (as decoders can still extract signal from imperfectly sorted units) whereas neural reconstruction and anatomical localization require cleanly isolated single units, the benchmark ships two standardized builds: `all_units` (567,514 pretraining units; 19.21B spike tokens) for TS1, and `selected_units` (63,382 QC-filtered units; 3.75B spike tokens) for TS2 and TS3.

**2. Task Suite 1 (Behavior Prediction): Leakage-Free Event Windows and Causal Temporal Splits**

TS1 defines eight decoding targets over standardized 1-second windows aligned to trial events: five 50 Hz frame-level continuous regression tasks (licking rate, whisker motion energy, wheel speed, left paw speed, right paw speed) and three sequence-level classification tasks (5-way stimulus contrast, binary choice, binary reward). Windows are carefully anchored to prevent cross-phase leakage—for instance, the choice window ends at movement onset so execution signals cannot leak backward, and stimulus contrast uses only 100 ms post-stimulus (plus a 900 ms pre-stimulus baseline) to avoid confounds from reaction time or subsequent reward.

Within each evaluation session (averaging ~1.4 hours), TS1 enforces a causal, non-interleaved 40% train / 20% validation / 40% test split separated by 20-second buffers. This protocol prevents decoders from exploiting slow recording drift across interleaved trials while mirroring realistic deployment where a model is calibrated on early trials and evaluated on later activity.

**3. Task Suite 2 (Neural Activity Prediction): Interleaved 5-Minute Blocks for Drift Robustness and Poisson Deviance Metrics**

TS2 evaluates unsupervised population dynamics via two tasks over 1-second rolling windows (20 ms bins) spanning full trial intervals: co-smoothing masks a fixed held-out 10% of units per session and reconstructs their spike counts from the remaining 90%, while forecasting predicts the final 10% (200 ms) of each window from the preceding 90%.

Crucially, empirical analysis showed that applying TS1's causal split to TS2 causes severe validation-to-test drops across sessions because probe drift and spike-sorting non-stationarity make predicting fixed, indexed neurons ill-defined over long timescales. TS2 therefore adopts interleaved 5-minute blocks (`train-test-train-val-test`, 20-second gaps), with 300 s chosen near the geometric elbow trading off autocorrelation leakage against non-stationarity. Both tasks are scored under a Poisson observation model using Fraction of Deviance Explained ($D^2$) and bits per spike (bps):

$$D^2 = 1 - \frac{\mathcal{L}_{\mathrm{pred}} - \mathcal{L}_{\mathrm{sat}}}{\mathcal{L}_{\mathrm{null}} - \mathcal{L}_{\mathrm{sat}}}, \qquad \mathrm{bps} = \frac{\mathcal{L}_{\mathrm{null}} - \mathcal{L}_{\mathrm{pred}}}{N_{\mathrm{sp}}\ln 2}$$

Here $\mathcal{L}_{\mathrm{pred}}$, $\mathcal{L}_{\mathrm{sat}}$, and $\mathcal{L}_{\mathrm{null}}$ denote the Poisson negative log-likelihoods of the predicted, saturated, and mean-rate null models, and $N_{\mathrm{sp}}$ is the total spike count. Under a Gaussian observation model, $D^2$ reduces directly to $R^2$, unifying the evaluation of rate targets in TS1 and spike counts in TS2.

**4. Task Suite 3 (Neuron Identity Prediction): Zero-Shot Anatomical Probing under Inductive and Transductive Regimes**

TS3 maps all probes onto the Allen Common Coordinate Framework (CCF) and frames anatomical localization as 10-way Cosmos-level brain region classification (e.g., Isocortex, Hippocampal Formation, Thalamus, Cerebellum) evaluated by macro-averaged F1. Splits are defined over units rather than time: linear and MLP probes are fit on embeddings from the 126 pretraining mice and tested zero-shot on units from the 13 held-out mice, in both single-unit and multi-unit modes (where predictions are averaged across spatially neighboring units along probe depth).

To account for architectural differences in how models represent unseen neurons, TS3 separates two zero-shot regimes: **Inductive Zero-Shot** models (NuCLR, NEMO, ISI baseline) produce unit embeddings for unseen animals in a pure forward pass without gradient updates, whereas **Transductive Zero-Shot** models (POYO+, POSSM, NDT-Stitch, MtM) first calibrate unit embeddings on evaluation sessions using their external pretraining objectives (behavior decoding or masked neural prediction) before linear/MLP region probing.

### Loss & Training
All models are optimized with AdamW and a one-cycle learning-rate schedule (excluding embeddings, biases, and normalization scale/shift from weight decay). Single-session baselines undergo extensive per-session, per-task hyperparameter tuning via Optuna (TPE) to establish strong references, while pretrained models are trained once on the 423 pretraining sessions and fine-tuned across 5 random seeds on evaluation sessions with minimal task-specific tuning (MSE for continuous kinematics, cross-entropy for discrete trial variables, and Poisson NLL for licking rate and TS2 spike counts). Aggregate rankings across tasks use a step-down competition ranking ("1224") gated by one-sided Welch's $t$-tests ($\alpha=0.05$) within each session and task before averaging across sessions and tasks.

## Key Experimental Results

### Main Results
The table below summarizes TS1 behavior decoding across the 29 evaluation sessions (averaged over 5 seeds), comparing tuned single-session baselines against TSS (POYO+, POSSM) and TSU (NDT-Stitch, MtM) pretrained models:

| Method | Category | Licks ($D^2$) | Whisker ($R^2$) | Wheel ($R^2$) | RPaw ($R^2$) | LPaw ($R^2$) | Reward (Acc) | Choice (Acc) | Contrast (Acc) | Avg. Rank $\downarrow$ |
|--------|----------|---------------|-----------------|---------------|--------------|--------------|--------------|--------------|----------------|------------------------|
| Linear | Single-Session | 0.151 | 0.175 | 0.219 | 0.091 | 0.084 | 0.813 | 0.614 | 0.219 | 7.73 |
| GRU | Single-Session | 0.510 | 0.358 | 0.300 | 0.214 | 0.176 | 0.885 | 0.644 | 0.214 | 3.96 |
| CNN | Single-Session | 0.549 | **0.389** | 0.330 | 0.225 | 0.194 | 0.887 | 0.621 | 0.205 | 3.74 |
| NDT | Single-Session | 0.314 | 0.303 | 0.212 | 0.163 | 0.127 | 0.871 | 0.616 | 0.208 | 6.80 |
| POYO | Single-Session | 0.559 | 0.291 | 0.300 | 0.195 | 0.136 | 0.882 | 0.630 | 0.224 | 4.80 |
| POYO+ | Pretrain (TSS) | **0.678** | 0.380 | **0.362** | **0.249** | **0.200** | **0.898** | **0.689** | **0.267** | **2.53** |
| POSSM | Pretrain (TSS) | 0.661 | 0.351 | 0.355 | 0.237 | 0.175 | 0.887 | 0.662 | 0.220 | 3.18 |
| NDT-Stitch | Pretrain (TSU) | 0.525 | 0.384 | 0.310 | 0.219 | 0.172 | 0.863 | 0.674 | 0.229 | 3.58 |
| MtM | Pretrain (TSU) | 0.469 | 0.362 | 0.323 | 0.224 | 0.167 | 0.874 | 0.646 | 0.213 | 4.05 |

The table below reports TS2 neural activity prediction (co-smoothing and forecasting) averaged over the 29 evaluation sessions:

| Method | Category | Co-smoothing ($D^2$) | Co-smoothing (bps) | Forecasting ($D^2$) | Forecasting (bps) | Avg. Rank $\downarrow$ |
|--------|----------|----------------------|--------------------|---------------------|-------------------|------------------------|
| Autoencoder | Single-Session | 0.088 | 0.200 | 0.037 | 0.065 | 4.81 |
| LFADS | Single-Session | 0.176 | 0.421 | 0.144 | 0.325 | 2.34 |
| NDT | Single-Session | 0.132 | 0.304 | 0.158 | 0.343 | 2.79 |
| NDT-Stitch | Pretrain (TSU) | 0.157 | 0.369 | **0.177** | **0.384** | **1.64** |
| MtM | Pretrain (TSS) | **0.191** | **0.459** | 0.131 | 0.288 | 2.57 |

### Ablation Study
In TS3 (10-class zero-shot brain region classification, macro-F1), pretraining objective, transfer regime (transductive vs. inductive), and spatial neighborhood aggregation (single-unit vs. multi-unit) produce stark performance gaps:

| Regime | Method | Pretraining Type | Single-Unit Linear | Single-Unit MLP | Multi-Unit Linear | Multi-Unit MLP |
|--------|--------|------------------|--------------------|-----------------|-------------------|----------------|
| Transductive | POYO+ | TSU (behavior) | 0.099 | 0.120 | 0.072 | 0.132 |
| Transductive | POSSM | TSU (behavior) | 0.103 | 0.123 | 0.104 | 0.133 |
| Transductive | NDT-Stitch | TSU (temporal mask) | 0.136 | 0.167 | 0.155 | 0.187 |
| Transductive | MtM | TSU (multi-task mask) | 0.137 | 0.140 | 0.159 | 0.158 |
| Inductive | ISI Baseline | Untrained stats | 0.263 | 0.380 | 0.355 | 0.519 |
| Inductive | LOLCAT | TSS (region sup.) | 0.359 | — | 0.473 | — |
| Inductive | NEMO | TSU (multimodal SSL) | 0.447 | 0.471 | 0.579 | 0.605 |
| Inductive | NuCLR | TSU (population SSL) | **0.616** | **0.626** | **0.654** | **0.645** |

### Key Findings
- **Pretraining delivers consistent gains while amortizing tuning cost**: Matched-architecture pretraining improves POYO's TS1 average rank from 4.80 to 2.53 (POYO+) and NDT's from 6.80 to 3.58 (NDT-Stitch), and outperforms single-session latent variable baselines in TS2. Crucially, pretrained models reach these results with standardized fine-tuning, avoiding the hundreds of GPU-hours of per-session hyperparameter sweeps required by single-session baselines.
- **Transfer is highly heterogeneous and objective-dependent—no generalist exists yet**: Behavior-pretrained POYO+ and POSSM dominate TS1 but fail to preserve anatomical organization in TS3 (multi-unit F1 ~0.13), whereas unit-identity SSL models (NuCLR at 0.654 F1, NEMO at 0.605 F1) excel in TS3—even outperforming supervised LOLCAT—yet do not address decoding or dynamics. Even within TS2, objectives specialize: temporal-masking NDT-Stitch leads forecasting ($D^2=0.177$) while spatial/neuron-masking MtM leads co-smoothing ($D^2=0.191$).
- **Failure modes and multi-task synergy**: Appendix evaluations reveal that NDT2 and NEDS collapse to or below the single-session linear baseline on TS1 (e.g., NEDS achieves 0.068 $R^2$ on Wheel and 0.547 accuracy on Choice), showing that large-scale pretraining is not automatically robust under brain-wide transfer. Meanwhile, multi-task pretraining (POYO+) dramatically outperforms single-task pretraining (POYO-ST) on sparse classification targets (Reward 0.905 vs. 0.568, Choice 0.719 vs. 0.497), indicating that dense frame-level kinematics help regularize representations for sparse decision variables.

## Highlights & Insights
- **Three-axis evaluation of neural foundation models**: By jointly testing behavior decoding, spatiotemporal dynamics, and zero-shot anatomical emergence on the same brain-wide corpus, the benchmark exposes specialized biases that single-task leaderboards hide.
- **Principled handling of drift and data leakage**: Rather than forcing one split on every task, the authors empirically diagnose how probe non-stationarity breaks causal splitting in TS2 and justify the 300-second interleaved block design via an explicit elbow analysis, setting a strong methodological template for neural time-series benchmarks.
- **Actionable clue for next-generation neural pretraining**: The fact that masked neural prediction models (NDT-Stitch, MtM) retain noticeably more anatomical signal than behavior-only decoders (POYO+, POSSM), while contrastive unit-identity models (NuCLR, NEMO) dominate zero-shot localization, suggests combining unit-level contrastive invariance with population dynamics and behavioral objectives as a promising path toward true generalist models.

## Limitations & Future Work
- **Single species, modality, and task paradigm**: All recordings come from head-fixed mice performing a visually guided decision-making task measured with Neuropixels probes, leaving cross-species, cross-modality (e.g., calcium imaging, EEG), and naturalistic behavior transfer untested.
- **Small held-out animal cohort**: Balancing strict QC with broad anatomical coverage yields 13 evaluation mice (29 sessions), making broad tier comparisons reliable but fine-grained pairwise rankings within a model tier sensitive to which animals are held out.
- **No private test set and target-session calibration bottleneck**: Because the underlying IBL Brainwide Map is public and tasks require overlapping modalities, all splits are openly released without a hidden leaderboard set. Moreover, current TS1/TS2 pretrained models still require gradient-based calibration of session-specific stitchers or unit embeddings on new animals, leaving true zero-shot cross-animal decoding an open challenge.

## Related Work & Insights
- **vs NLB (Neural Latents Benchmark)**: NLB pioneered co-smoothing and bps evaluation for neural latent variable models, but spans only 1.75 hours across 4 subjects and 7 single-session datasets without cross-animal transfer; BrainWideBench scales this paradigm to 600+ hours and 139 animals across 276 regions while adding anatomical identification.
- **vs FALCON / Sensorium**: FALCON targets few-shot cross-subject motor decoding (50 hours, 6 subjects) and Sensorium/Dynamic Sensorium target visual cortex encoding in a single region; BrainWideBench unifies behavior, dynamics, and anatomy in one multi-region benchmark to evaluate generalist representations rather than narrow specialists.
- **vs POYO+ / NDT-Stitch / MtM / NuCLR**: Each prior model demonstrated gains on its own curated datasets and metrics; BrainWideBench brings them onto a single animal-disjoint split with matched QC and significance-gated rankings, clarifying where each inductive bias succeeds and where cross-suite transfer still breaks down.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First unified brain-wide, single-spike benchmark jointly testing across-animal transfer across behavior, neural dynamics, and anatomical identity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Benchmarks over a dozen single-session and pretrained baselines across 5 seeds with statistical ranking, compute breakdowns, and candid reporting of NDT2/NEDS failure modes.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, transparent justification of splitting and QC choices, and exceptionally thorough appendices.
- Value: ⭐⭐⭐⭐⭐ Provides a durable, reproducible testbed for studying scaling laws, data quality effects, and unified pretraining objectives in systems neuroscience.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Protein Fold Classification at Scale: Benchmarking and Pretraining](../../ICML2026/computational_biology/protein_fold_classification_at_scale_benchmarking_and_pretraining.md)
- [\[ICLR 2026\] Animal behavioral analysis and neural encoding with transformer-based self-supervised pretraining](../../ICLR2026/computational_biology/animal_behavioral_analysis_and_neural_encoding_with_transformer-based_self-super.md)
- [\[ICLR 2026\] Discovering heterogeneous synaptic plasticity rules via large-scale neural evolution](../../ICLR2026/computational_biology/discovering_heterogeneous_synaptic_plasticity_rules_via_large-scale_neural_evolu.md)
- [\[ICLR 2026\] Coupled Transformer Autoencoder for Disentangling Multi-Region Neural Latent Dynamics](../../ICLR2026/computational_biology/coupled_transformer_autoencoder_for_disentangling_multi-region_neural_latent_dyn.md)
- [\[ICLR 2027\] Neural Petri flows for chemical reactions](neural_petri_flows_for_chemical_reactions.md)

</div>

<!-- RELATED:END -->

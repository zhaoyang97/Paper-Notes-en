---
title: >-
  [Paper Note] TIDE: Trajectory-Informed Distillation with Hierarchical Multi-Scale Alignment for Electrolyte Property Prediction
description: >-
  [AAAI2027][Physics & Scientific Computing][Electrolyte Property Prediction] TIDE-HMS learns from molecular dynamics trajectories during pretraining and predicts five properties from static inputs alone.
tags:
  - AAAI2027
  - Physics & Scientific Computing
  - Electrolyte Property Prediction
  - Molecular Dynamics
  - Trajectory Distillation
content_hash: 4975042b8f647cf4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/physics/tide_trajectory-informed_distillation_with_hierarchical_multi-scale_alignment_fo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/physics/tide_trajectory-informed_distillation_with_hierarchical_multi-scale_alignment_fo/) for clean math rendering, diagrams, and cross-venue search.

# TIDE: Trajectory-Informed Distillation with Hierarchical Multi-Scale Alignment for Electrolyte Property Prediction

**Conference**: AAAI2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.08844](https://arxiv.org/abs/2612.08844)  
**Code**: [https://github.com/ScienceOne-AI/S1-Electrolyte](https://github.com/ScienceOne-AI/S1-Electrolyte)  
**Area**: Physics & Scientific Computing  
**Keywords**: electrolyte property prediction, molecular dynamics, trajectory distillation, hierarchical alignment, transport properties  
**Web**: [https://en.papernotes.org/AAAI2027/physics/tide_trajectory-informed_distillation_with_hierarchical_multi-scale_alignment_fo/](https://en.papernotes.org/AAAI2027/physics/tide_trajectory-informed_distillation_with_hierarchical_multi-scale_alignment_fo/)  

## TL;DR

TIDE-HMS pretrains a static electrolyte encoder on molecular dynamics trajectories, then predicts five macroscopic properties without new trajectories, reaching a mean $R^2=0.9923$ and mean MAPE of 3.12% on the SL-EDB system-level holdout.

## Background & Motivation

Static electrolyte composition tells us which molecules are present and in what proportions, but not how those molecules move or how the coordination environment around lithium ions changes. F-GCN pools component graph representations according to their proportions, while MolSets treats components as an unordered set. These models can regress properties from composition and conditions, but macroscopic labels alone give little indication of whether transport errors arise from an inadequate representation of local coordination or of collective motion.

Molecular dynamics (MD) can observe local coordination and collective motion together, but running a simulation for every new system would forfeit the cost advantage of static prediction. The authors shift the question from how to obtain dynamic inputs at test time to how static representations can benefit from dynamic information at training time. **Core Idea**: summarize each trajectory as four time series at distinct physical scales, use them to supervise matching static representations only during pretraining, and reuse the encoder to predict macroscopic properties.

## Method

### Overall Architecture

Static inputs include each component's structure, molar ratio, and role as solvent or salt, together with temperature and salt concentration. Pretraining starts with multi-scale trajectory targets: basic TIDE predicts all four sequences from a shared global representation, while TIDE-HMS uses scale-matched readouts and limits where higher-scale losses can back-propagate through gradient routing.

Property fine-tuning then discards the trajectory heads. For new inputs, the static encoder and property heads predict density, relative dielectric constant, shear viscosity, lithium-ion self-diffusion coefficient, and ionic conductivity.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["Static composition<br/>and conditions"] --> E["Static encoder"]
    MD["Training-set MD trajectories"] --> T["Multi-Scale Trajectory Targets"]
    T -. Pretraining supervision only .-> H["Scale-Matched Readouts<br/>and Gradient Routing"]
    E -->|Pretraining| H
    H -->|Transfer encoder weights| F["Trajectory-Free<br/>Property Fine-Tuning"]
    F -->|Static inputs only after fine-tuning| Y["Five macroscopic properties"]
```

### Key Designs

**1. Multi-Scale Trajectory Targets: replace raw coordinates with physically meaningful sequences**

The model does not reconstruct molecular coordinates over time. The authors sample frames uniformly and reduce each frame for a given case to four scalars with distinct meanings, then arrange each set of scalars in temporal order. The atom-level target uses the mean inverse distance between lithium ions and nearby donors to represent coordination strength. The functional-group target tracks the fraction of donors in the coordination shell that come from anions rather than solvents. These answer different questions: nearest-neighbor distances can change while the shell composition stays constant, and vice versa.

The molecule-level target measures the mean squared center-of-mass displacement of mobile molecules from the first sampled frame. The formulation-level target takes the standard deviation of those same squared displacements across molecules. The first asks how much molecules move overall; the second asks how evenly that movement is distributed. Two systems can have the same mean displacement even if only one contains a mixture of very small and very large displacements. The appendix reports 100 frames per sequence. The prediction targets here are time-varying statistics, not trajectory coordinates or final macroscopic transport coefficients.

**2. Scale-Matched Readouts and Gradient Routing: supervise the corresponding representation layer**

Basic TIDE uses one formulation vector for all four time series. The graph-based TIDE-HMS encodes each component with a graph isomorphism network with edge features (GINE) and builds readouts at different granularities from the same node embeddings. The atom readout averages within components and then pools by molar ratio. The functional-group readout applies mean and max pooling to nodes associated with donor, charged, and ring environments, then pools by ratio. A learnable molecular readout combines the global graph summary with atom and functional-group features. The formulation readout combines molecular states with component roles, ratios, and external conditions, then applies a formulation Transformer, gated pooling, and normalization. Each readout describes the same case but retains different information.

TIDE-HMS assigns each of the four trajectory targets—atom, functional group, molecule, and formulation—to a separate prediction head on a static representation of matching granularity. During pretraining, atom and functional-group losses update the shared graph encoder and their respective readouts. Molecule and formulation losses use lower-level features in the forward pass but stop gradients through those features, so they update only their matching higher-level modules. This goes beyond adding four heads: higher levels can still consume local information without using collective-motion objectives to rewrite it through that path. The Morgan-SA variant shows that coarser representations can use molecule- and formulation-level alignment, but should not be read as implementing all four levels with fingerprints.

**3. Trajectory-Free Property Fine-Tuning: transfer the encoder, not the trajectory interface**

Pretraining teaches the representation to estimate dynamic statistics from static inputs; it does not directly teach the model to compute the five macroscopic properties from trajectories. The second stage removes the trajectory heads, attaches five property-specific multilayer perceptrons (MLPs), and fine-tunes the encoder and heads on property labels. At deployment, the model regresses the properties directly from the fine-tuned representation rather than generating four proxy sequences and converting them into physical quantities. Simulation therefore remains a source of supervision, not a deployment dependency, and the final outputs cannot reconstruct the simulation process.

### A Worked Example

Consider viscosity. During pretraining, the four statistical sequences for the same system describe how local coordination, shell composition, average movement, and differences in movement evolve. The molecule readout receives separate supervision to distinguish systems with different average movement, while the formulation readout can retain differences hidden by the mean. Fine-tuning uses computed properties such as viscosity as the targets. Given a previously unseen combination of component identities, the viscosity head reads the encoded static inputs directly, without a simulated trajectory for that combination.

### Loss & Training

Graph-based pretraining uses an equally weighted sum of Huber losses over the four sequences (Eq. 11):

$$
\mathcal{L}_{\mathrm{HMS}}=\sum_{s\in\{a,g,m,f\}}\lambda_s\,\mathcal{L}_s\bigl(\hat z_i^{(s)},z_i^{(s)}\bigr).
$$

Here $z_i^{(s)}$ is the MD-derived sequence for a case at the corresponding scale, and $\hat z_i^{(s)}$ is the output of the static encoder's matching prediction head. Equal weighting refers to the scalar loss weights, not to the set of parameters each loss can update; gradient routing determines that set.

Section 4.1 reports up to 600 epochs, a learning rate of $10^{-4}$, and a batch size of 32 for both pretraining and fine-tuning. Normalization statistics for trajectories and properties are computed on the training split alone. The appendix specifies direct standardization for density, $\log(1+x)$ before standardization for dielectric constant, viscosity, and conductivity, and $\log_{10}(x)$ before standardization for diffusion. Evaluation follows inversion to physical units. These settings describe computational prediction, not laboratory measurements.

## Key Experimental Results

### Main Results

SL-EDB is an MD-based dataset; Section 4.1 reports 9,948 valid formulation records. The authors group records by unordered solvent and salt identities for a 70%/20%/10% train/validation/test split. This prevents a single set of components from appearing across splits merely by changing ratios or conditions. It is an out-of-distribution (OOD) test at the system level, not a guarantee that every test molecule is absent from training. Five external baselines are reproduced or adapted for the same task and split.

The table below draws on Table 1. Arrows mark the preferred direction, and MAPE stands for mean absolute percentage error. The comparison uses the strongest external baseline per metric and reports absolute differences.

| Dataset | Metric | Ours: TIDE-HMS | Strongest external baseline | Gain |
|---|---|---:|---|---:|
| SL-EDB | Five-property mean $R^2$ ↑ | 0.9923 | Bamboo-mixer 0.8996 | +0.0927 |
| SL-EDB | Five-property mean MAPE ↓ | 3.12% | F-GCN 5.53% | −2.41 percentage points |
| SL-EDB | Viscosity $R^2$ ↑ | 0.9843 | GeoMix 0.9493 | +0.0350 |
| SL-EDB | Viscosity MAPE ↓ | 5.46% | Bamboo-mixer 8.75% | −3.29 percentage points |

The abstract's 15.9% relative gain in mean $R^2$ and 43.6% relative reduction in mean MAPE can both be recovered using F-GCN as the reference. In Table 1, however, Bamboo-mixer rather than F-GCN has the highest external baseline mean $R^2$.

### Ablation Study

Table 4 holds the graph neural network and self-attention backbone (GNN-SA) fixed. It first compares how trajectories are paired with readouts when routing is off, then enables routing separately.

| Config | Mean $R^2$ | Mean MAPE | Note |
|---|---:|---:|---|
| TIDE | 0.9526 | 5.54% | All four sequences share the formulation readout |
| Mismatched scales, no routing | 0.9470 | 5.85% | Hierarchical readouts are not paired by physical scale |
| Matched scales, no routing | 0.9770 | 4.10% | Readouts and trajectory targets are matched |
| TIDE-HMS | 0.9923 | 3.12% | Matched readouts with routing enabled |

Table 3 removes trajectory supervision at one level at a time while keeping other settings fixed. This is different from removing an inference module.

| Config | Mean $R^2$ | Difference from full model | Viscosity $R^2$ |
|---|---:|---:|---:|
| Full model | 0.9923 | — | 0.9843 |
| Without atom-level supervision | 0.9871 | −0.0052 | 0.9795 |
| Without functional-group supervision | 0.9825 | −0.0098 | 0.9765 |
| Without molecule-level supervision | 0.9611 | −0.0312 | 0.9080 |
| Without formulation-level supervision | 0.9732 | −0.0191 | 0.9380 |

### Key Findings

- On GNN-SA, removing molecule-level supervision drops mean $R^2$ from 0.9923 to 0.9611, the largest decrease among single-scale ablations in Table 3. In this configuration, the average-displacement sequence supplies transport information that other scales do not readily replace.
- Basic TIDE improves mean metrics on all four backbones in Table 2. On Morgan-SA, TIDE-HMS further improves the averages, but viscosity MAPE rises from 10.97% to 12.21%. Scale alignment does not improve every metric for every representation.
- In Appendix Table A2, shuffling frame order yields a mean $R^2$ of 0.9273; reassigning intact sequences across cases gives 0.8660, below 0.8905 without pretraining. At 100% coverage, Table A3 reports 0.9922 / 3.19%, slightly different from 0.9923 / 3.12% in the main table. The two results are reported separately as given.
- In Appendix Table A1, the encoder is frozen and new heads are trained on the independent simulation database OEDB with a random 80%/10%/10% split. TIDE-HMS reaches a mean $R^2$ of 0.9097 across eight targets (0.8913 for TIDE). TIDE-HMS leads on all three diffusivity targets, but TIDE still performs better on conductivity. The continuous-condition analysis in Section 4.4 checks physical consistency of transport trends, not calibration against measurements.

## Highlights & Insights

- The dynamic descriptors are compact enough to predict from static inputs but still distinguish average movement from differences in movement. In other simulation surrogate tasks, one could first ask which statistics correspond to different sources of downstream error instead of requiring an encoder to reproduce all frames.
- Comparing matched and mismatched readouts is more diagnostic than toggling multitask loss alone. The appendix shuffling controls also distinguish temporal structure from case correspondence and show that mispaired auxiliary targets can cause negative transfer.

## Limitations & Future Work

- SL-EDB trajectories and properties come from simulations, and the raw data are not public. High fit does not establish accuracy on real measurements or rule out inherited biases from force fields and property estimation.
- A system-level holdout is not a holdout of unseen species or extreme conditions. OEDB is independent but still uses simulated labels and a random split. Smooth predicted trends do not guarantee reliable extrapolation.
- Future work could combine holdouts of unseen species with calibration against independent measurements, then test whether prediction intervals flag extrapolation uncertainty. That would be more informative for screening than mean goodness of fit alone.

## Related Work & Insights

- **vs GeoMix**: GeoMix explicitly represents static 3D geometry and intermolecular interactions through equivariant encoding. TIDE-HMS instead brings dynamics into encoder training without requiring a simulation for each new case.
- **vs Bamboo-mixer**: Bamboo-mixer introduces physical priors such as temperature and concentration into static mixture representations. TIDE-HMS supplies paired trajectory statistics as supervision and tests whether these signals improve joint property prediction.

## Rating

- Novelty: 4/5. Physical scale organizes the statistics, static readouts, and scope of gradient updates together.
- Experimental Thoroughness: 4/5. The study includes a system-level holdout, matched and mismatched controls, and cross-database transfer, but lacks independent measurement validation.
- Writing Quality: 4/5. The method is clearly defined; the baseline comparisons in the abstract and the main table need to be distinguished.
- Value: 4/5. The method supports repeated electrolyte property queries without online simulation.

---
title: >-
  [Paper Note] SCENT: Aligning Mass Spectra with Molecular Structure for Olfactory Perception
description: >-
  [ICLR 2027][Physics & Scientific Computing][Computational Olfaction] SCENT aligns direct EI-MS spectra with frozen molecular structure embeddings via contrastive learning, achieving 89.99% Micro-AUC on GS-LF odor prediction using only raw mass spectra at inference.
tags:
  - ICLR 2027
  - "Physics & Scientific Computing"
  - Computational Olfaction
  - Mass Spectrometry
  - Cross-Modal Contrastive Learning
date: 2026-12-19
content_hash: 461e212951d33957
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/scent_aligning_mass_spectra_with_molecular_structure_for_olfactory_perception/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/scent_aligning_mass_spectra_with_molecular_structure_for_olfactory_perception/) for clean math rendering, diagrams, and cross-venue search.

# SCENT: Aligning Mass Spectra with Molecular Structure for Olfactory Perception

**Conference**: ICLR 2027  
**arXiv**: [2605.27009](https://arxiv.org/abs/2605.27009)  
**OpenReview**: [https://openreview.net/forum?id=ADFQP64zux](https://openreview.net/forum?id=ADFQP64zux)  
**Code**: [https://github.com/Celestezzz/SCENT](https://github.com/Celestezzz/SCENT)  
**Area**: Physics & Scientific Computing  
**Keywords**: Computational Olfaction, Electron Ionization Mass Spectrometry, Cross-Modal Contrastive Learning, Molecular Representations, Odor Prediction  
**Web**: [https://en.papernotes.org/ICLR2027/physics/scent_aligning_mass_spectra_with_molecular_structure_for_olfactory_perception/](https://en.papernotes.org/ICLR2027/physics/scent_aligning_mass_spectra_with_molecular_structure_for_olfactory_perception/)  

## TL;DR
SCENT introduces a cross-modal contrastive learning framework that aligns direct electron ionization mass spectrometry (EI-MS) representations with frozen pretrained molecular structure embeddings during training, reaching 89.99% Micro-AUC on GS-LF odor descriptor prediction while requiring only rapid raw mass spectra at inference.

## Background & Motivation
Quantitative structure-odor relationship (QSOR) models have advanced computational olfaction from hand-engineered cheminformatics descriptors to end-to-end neural representations such as message-passing graph networks (POM / Open-POM) and SMILES-based chemical language models (MolFormer). Despite strong predictive accuracy, every structure-based model assumes that the exact molecular identity or explicit chemical structure is known at inference time. In real-world chemical sensing, determining an unknown odorant's structure requires chromatographic separation, analytical expertise, and hours of laboratory analysis, creating a severe gap between laboratory QSOR models and deployable olfactory sensors.

Fast sensor-side alternatives suffer from the opposite weakness. Electronic noses and gas sensor arrays acquire signals quickly, yet their outputs are non-specific and lack molecular-level chemical interpretability. Direct electron ionization mass spectrometry (direct EI-MS) with a single quadrupole offers a compelling middle ground by capturing chemically informative fragmentation fingerprints in seconds without chromatographic separation. Existing end-to-end odor predictors built on EI-MS, however, treat spectra as flat vectors through autoencoders or rely purely on intra-spectrum peak co-occurrence statistics (such as EIMS2Vec), failing to ground spectral patterns in explicit molecular structure semantics.

The central tension is clear: structural representations encode rich olfactory priors but are impractical to obtain at test time, whereas direct EI-MS is fast to measure but lacks explicit chemical grounding. Because reference spectral libraries pair thousands of EI-MS spectra with known molecular structures, structural knowledge can be distilled into a spectral encoder offline and discarded at deployment. **Core idea: use CLIP-style contrastive alignment on 148,212 paired NIST EI-MS spectra and SMILES structures to map a Transformer mass-spectrum encoder into a frozen pretrained chemical embedding space, enabling chemically grounded odor prediction from raw EI-MS alone at inference.**

## Method

### Overall Architecture
SCENT operates in two stages. During modality alignment, a learnable Transformer-based mass spectrum encoder and linear projection head are trained on 148,212 paired NIST EI-MS spectra and canonical SMILES strings to align with a frozen pretrained chemical structure encoder in a shared latent space. During downstream evaluation, the aligned mass spectrum encoder is frozen and takes only raw EI-MS spectra to power multi-label odor descriptor classification, continuous human perceptual rating regression, and real-world laboratory air-sampled spectrum testing.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["NIST EI-MS Spectra + Paired SMILES<br/>(50–300 Da, 148,212 pairs)"] --> B["Transformer Mass Spectrum Encoder<br/>Peak Co-occurrence + Power Scaling + 2-Layer Self-Attention"]
    A --> C["Frozen Chemical Structure Encoder<br/>Open-POM (256d) or MolFormer (768d)"]
    B --> D["Cross-Modal Contrastive Alignment<br/>Temperature-Scaled Symmetric InfoNCE"]
    C --> D
    D --> E["Frozen Aligned MS Encoder<br/>(Raw EI-MS Only at Inference)"]
    E -->|GS-LF Classification| F["2-Layer MLP Classifier<br/>138 Multi-Label Odor Descriptors"]
    E -->|DREAM Regression| G["Ridge Regression<br/>21 Continuous Human Ratings"]
    E -->|Lab-Measured Spectra| H["Real-World Domain Adaptation & Preprocessing<br/>m/z 50–180 + Sliding-Slope Baseline Correction"]
```

### Key Designs

**1. Transformer Mass Spectrum Encoder: Capturing Higher-Order Peak Interactions Beyond Sum Pooling**

A direct EI-MS spectrum represents a molecule as a set of discrete fragment peaks indexed by mass-to-charge ratio ($m/z$) and relative intensity. The baseline EIMS2Vec embeds each peak from library co-occurrence statistics and aggregates the spectrum by weighted sum pooling using square-root-scaled intensities. Because static summation treats peaks additively, it cannot model higher-order dependencies among co-occurring fragments that reveal underlying fragmentation pathways and functional groups.

SCENT retains EIMS2Vec center peak embeddings and power-scaled intensity weighting ($p=0.5$) to compress dynamic range, but replaces sum pooling with a 2-layer Transformer encoder using 4 self-attention heads and 500-dimensional embeddings. A learnable `[CLS]` token is prepended to the peak sequence so self-attention can contextualize interactions across all fragment peaks, and a learnable linear projection maps the final `[CLS]` representation to match the dimensionality of the target chemical structure encoder.

**2. Frozen Chemical Structure Encoders & Leakage-Controlled Alignment Corpus: Injecting Structural Priors**

To test whether olfactory supervision in the structural teacher is necessary, SCENT evaluates two frozen chemical encoders operating on non-isomeric canonical SMILES. Open-POM is a message-passing graph neural network producing 256-dimensional embeddings trained with odor supervision; to eliminate data leakage, the authors retrain Open-POM from scratch on GS-LF after removing all downstream test molecules. MolFormer is a 768-dimensional chemical foundation model self-supervised on over 1.1 billion molecules, used off-the-shelf without any olfactory labels.

For alignment pretraining, the authors filter the 2023 NIST EI-MS library (347,100 compounds) to molecular weights between 50 and 300 Da to focus on volatile odorants, yielding 184,558 compound-spectrum pairs. Canonical SMILES without stereochemistry are retrieved via PubChem and RDKit, leaving 148,212 paired entries (retaining multiple independent spectra per canonical SMILES) while excluding every spectrum matching a downstream test molecule. Keeping the chemical encoder frozen preserves its validated structural geometry and forces the spectral encoder to internalize chemical semantics.

**3. Cross-Modal Contrastive Alignment: Bridging Spectral Fingerprints and Chemical Semantics**

Increasing spectral encoder capacity alone or training end-to-end on limited odor labels fails to recover generalizable chemical priors, as shown by severe drops under masked reconstruction or direct supervised training. SCENT adopts a symmetric CLIP-style contrastive objective over mini-batches of $N$ paired spectra and structures, computing cosine similarities $s_{ij} = u_i^\top v_j$ between projected MS embeddings $u_i$ and frozen chemical embeddings $v_j$:

$$\mathcal{L}_{\text{align}} = -\frac{1}{2N}\sum_{i=1}^{N}\left(\log\frac{e^{s_{ii}/\tau}}{\sum_{j=1}^{N}e^{s_{ij}/\tau}} + \log\frac{e^{s_{ii}/\tau}}{\sum_{j=1}^{N}e^{s_{ji}/\tau}}\right)$$

The temperature $\tau$ is selected via validation grid search ($\tau = 0.03$). Without requiring any odor annotations during pretraining, this objective aligns spectral fragmentation patterns with molecular similarity in the structural latent space so that raw spectra alone support accurate downstream olfactory prediction.

**4. Real-World Domain Adaptation & Signal Preprocessing: Handling Lab-Collected Air Spectra**

Unseparated laboratory EI-MS measurements differ substantially from clean NIST reference spectra: low-$m/z$ channels are contaminated by ambient air ions, high-$m/z$ regions suffer from low-volatility background fragments, and direct sampling introduces baseline drift and trace impurities. SCENT addresses this domain gap on both the model and signal sides. First, both training and inference spectra are restricted to $m/z \in [50, 180]$, and the alignment and downstream models are retrained on the truncated NIST range to match deployment conditions.

Second, raw laboratory measurements (roughly 60 seconds total, spanning ~0.3 min background and ~0.7 min sample exposure) are converted into a total ion intensity trace over time. A 20-point sliding-slope algorithm locates the steepest rise and tailing boundaries to separate background from sample elution windows. Per-channel background mean $\mu_{\text{bg}}$ and standard deviation $\sigma_{\text{bg}}$ are then estimated to perform baseline subtraction using a threshold of $\mu_{\text{bg}} + 5\sigma_{\text{bg}}$, suppressing noise while retaining statistically significant peaks before time-averaging the sample window into a single input spectrum.

### Loss & Training
Alignment training uses Adam with batch size 512 for up to 50 epochs, learning rates of $1\times 10^{-4}$ for the MS encoder and $1\times 10^{-3}$ for the projection head, dropout 0.1, ReLU activations, and validation-loss early stopping with $\tau=0.03$; a full NIST2023 run takes roughly 1 hour on a single NVIDIA Quadro RTX 6000 (24GB).

For multi-label odor classification on GS-LF, a 2-layer MLP head (hidden ratio 0.5, batch size 64, learning rate $1\times 10^{-4}$, max 50 epochs) is trained on frozen MS embeddings with weighted binary cross-entropy loss to handle long-tailed class imbalance across 138 descriptors, using validation Micro-AUC for early stopping. Alongside Micro-AUC and Weighted-AUC, the authors report adjusted precision at $k=5$, $\mathrm{Adj.\ Precision@k} = \mathrm{hit@k} / \min(k, n_i^+)$, to normalize for molecules with fewer than $k$ ground-truth descriptors. For DREAM perceptual rating regression, ridge regression is fitted on frozen embeddings across 100 random 80/20 splits and evaluated by Pearson correlation ($r$) over 21 continuous descriptors.

## Key Experimental Results

### Main Results
On the filtered GS-LF benchmark (2,588 volatile molecules in 50–300 Da, fixed 10% iterative stratified test set and 5-fold cross-validation on the remaining 90%), both SCENT variants substantially outperform the MS-only EIMS2Vec baseline and closely approach or match structure-based upper bounds while using only EI-MS at test time:

| Model | Test Input | Micro-AUC↑ | Weighted-AUC↑ | Adj.P@5↑ |
|-------|------------|------------|---------------|----------|
| Open-POM (structure ref.) | SMILES | 89.94 ± 0.05 | **86.70 ± 0.15** | **52.22 ± 0.28** |
| MolFormer (structure ref.) | SMILES | 89.29 ± 0.20 | 84.14 ± 0.44 | 50.23 ± 0.16 |
| EIMS2Vec (MS-only baseline) | MS | 87.98 ± 0.15 | 82.29 ± 0.61 | 46.49 ± 0.53 |
| SCENT (Open-POM) | MS | 89.80 ± 0.09 (+1.82) | 85.45 ± 0.30 (+3.16) | 50.60 ± 0.53 (+4.11) |
| SCENT (MolFormer) | MS | **89.99 ± 0.18** (+2.01) | 85.71 ± 0.26 (+3.42) | 50.62 ± 0.75 (+4.13) |

On the external real-world validation set of 30 lab-measured single-molecule odorants ($m/z \in [50, 180]$, evaluated across 5 classification heads with 10,000-replicate 95% bootstrap confidence intervals), SCENT maintains clear advantages in Micro-AUC and Adj.P@5 and even surpasses EIMS2Vec evaluated on clean library spectra:

| Model | Lab Micro-AUC↑ (95% CI) | Lab Weighted-AUC↑ (95% CI) | Lab Adj.P@5↑ (95% CI) |
|-------|-------------------------|----------------------------|-----------------------|
| EIMS2Vec | 84.80 ± 0.52 ([82.63, 86.96]) | 78.46 ± 0.80 ([73.98, 82.46]) | 40.67 ± 1.80 ([33.00, 48.53]) |
| SCENT (Open-POM) | **88.67 ± 0.49** ([86.94, 90.36]) | **79.42 ± 0.49** ([75.24, 83.46]) | **51.18 ± 1.01** ([44.58, 58.27]) |
| SCENT (MolFormer) | 87.75 ± 0.67 ([85.49, 89.79]) | 78.92 ± 0.82 ([75.20, 82.28]) | 49.93 ± 1.39 ([42.17, 57.83]) |

### Ablation Study
Ablating the Transformer encoder head and the contrastive alignment objective on 5-fold GS-LF (MR = 15% masked reconstruction, S = end-to-end supervised training, C = contrastive alignment, PC = peak co-occurrence):

| Config | Transformer | Objective | Micro-AUC↑ | Weighted-AUC↑ | Adj.P@5↑ | Note |
|--------|-------------|-----------|------------|---------------|----------|------|
| SCENT (MolFormer) | ✓ | C | **89.99 ± 0.18** | **85.71 ± 0.26** | **50.62 ± 0.75** | full model |
| SCENT (Open-POM) | ✓ | C | 89.80 ± 0.09 | 85.45 ± 0.30 | 50.60 ± 0.53 | full model (Open-POM teacher) |
| w/o Transformer (MolFormer) | × | C | 88.40 ± 0.08 | 83.15 ± 0.34 | 47.42 ± 0.59 | -2.56 Weighted-AUC without Transformer |
| w/o Transformer (Open-POM) | × | C | 88.39 ± 0.12 | 83.04 ± 0.60 | 47.40 ± 0.59 | -2.41 Weighted-AUC without Transformer |
| w/o CLIP 2 | ✓ | S | 77.90 ± 0.22 | 64.60 ± 0.67 | 29.99 ± 0.10 | severe drop with end-to-end supervision |
| w/o CLIP 1 | ✓ | MR | 76.34 ± 0.03 | 55.39 ± 0.45 | 29.95 ± 0.20 | largest drop with masked reconstruction |
| EIMS2Vec | × | PC | 87.98 ± 0.15 | 82.29 ± 0.61 | 46.49 ± 0.53 | MS-only baseline |

### Key Findings
- **Contrastive structure alignment drives the bulk of the gain, complemented by the Transformer head**: Replacing contrastive alignment with masked reconstruction (w/o CLIP 1) or direct supervised odor training (w/o CLIP 2) collapses Weighted-AUC to 55.39% and 64.60%, showing that spectral pretraining or label supervision alone cannot recover chemical priors. Removing the Transformer head while keeping alignment still beats EIMS2Vec (~83.1% Weighted-AUC) but drops 2.4–2.6 points below full SCENT, confirming that peak self-attention meaningfully strengthens fragment modeling.
- **Strongest gains emerge on rare descriptors and low-data regimes**: Stratifying GS-LF labels by frequency shows consistent gains across all bins with the largest absolute improvements on low- and medium-frequency descriptors. Across 10%–100% training fractions, SCENT retains a wide margin over EIMS2Vec especially at 10%–20% data, and PCA visualizations reveal cleaner separation between coarse odor clusters (such as ethereal vs. meaty) with lower top-2 explained variance ratio, indicating richer distributed encoding.
- **General chemical foundation models transfer human perceptual geometry**: On DREAM (385 molecules, 21 continuous ratings), paired Wilcoxon signed-rank tests over per-descriptor Pearson $r$ confirm both SCENT variants significantly outperform EIMS2Vec ($p=0.002$ for MolFormer, $p=0.035$ for Open-POM). SCENT (MolFormer) matches SMILES-based MolFormer with no significant gap ($p=1.000$), whereas SCENT (Open-POM) trails odor-supervised Open-POM ($p \ll 0.001$) as expected.
- **Aligned representations are more resilient to spectral truncation**: Restricting NIST inputs to $m/z \in [50, 180]$ degrades EIMS2Vec by 4.23 Weighted-AUC and 4.63 Adj.P@5, whereas SCENT (Open-POM) drops by only 2.72 and 2.28, demonstrating greater robustness to real-world measurement constraints.

## Highlights & Insights
- **Asymmetric multimodal distillation from slow structure to fast sensing**: Treating explicit molecular structure as a training-time privileged modality and direct EI-MS as the sole test-time input resolves the long-standing trade-off between chemical interpretability and real-time deployability in artificial olfaction.
- **Self-supervised chemical teachers rival task-supervised teachers**: SCENT (MolFormer) matches SCENT (Open-POM) on GS-LF and even edges out MolFormer itself in Micro-AUC (89.99% vs. 89.29%) without any olfactory supervision during pretraining, suggesting that large-scale chemical language representations already encode perceptual geometry that complements fragmentation signatures.
- **Leakage-free protocol paired with end-to-end physical validation**: Retraining Open-POM without test molecules, deduplicating alignment spectra against test sets, and pairing library pretraining with sliding-slope segmentation plus $\mu_{\text{bg}} + 5\sigma_{\text{bg}}$ baseline subtraction offer a practical template for deploying analytical-instrument AI in noisy laboratory environments.

## Limitations & Future Work
- **Library-to-lab domain gap and small external test set**: Alignment pretraining and main benchmarks still rely on curated NIST library spectra; while 30 lab-measured odorants demonstrate promising transfer, the small sample size yields overlapping Weighted-AUC bootstrap intervals and motivates larger real-world corpora with explicit domain adaptation.
- **Single-molecule assumption**: Real-time environmental sampling typically produces composite spectra from mixtures of volatile compounds without chromatographic separation, whereas SCENT currently assumes isolated single-molecule inputs.
- **No explicit modeling of odorant concentration**: Intensity normalization and power scaling emphasize relative fragmentation patterns rather than absolute abundance, preventing the model from capturing concentration-dependent or non-linear shifts in human odor perception (and forcing DREAM evaluation to use only the highest concentration).
- **Stereochemistry blind spot**: Canonicalizing SMILES without stereochemistry discards chiral distinctions, even though enantiomers can produce nearly identical EI-MS fragmentation spectra while smelling completely different.

## Related Work & Insights
- **vs POM / Open-POM & MolFormer (structure-based QSOR)**: These models predict odor directly from molecular graphs or SMILES with strong accuracy but require slow structural identification at inference; SCENT leverages them as frozen teachers to transfer chemical semantics into fast spectral embeddings.
- **vs EIMS2Vec & autoencoder-based EI-MS predictors**: Prior MS-only approaches rely on intra-spectrum peak co-occurrence or raw signal reconstruction without structural grounding; SCENT adds Transformer peak interaction and cross-modal contrastive alignment for major gains in low-frequency, low-data, and real-world regimes.
- **vs Tandem MS-structure alignment (CMSSP, MIST-CF, JESTR)**: Existing spectrum-structure contrastive methods target MS/MS metabolite identification rather than single-quadrupole direct EI-MS perceptual modeling; SCENT adapts cross-modal alignment to rapid EI-MS and validates transfer to human olfactory perception.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Well-motivated asymmetric cross-modal alignment that bridges rapid direct EI-MS sensing and structure-informed computational olfaction.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive evaluation spanning multi-label classification, ablations, data scaling, DREAM human ratings, and 30 real-world lab spectra, though real-world validation remains small and single-molecule.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem framing, transparent leakage controls, and well-documented signal preprocessing and statistical tests.
- Value: ⭐⭐⭐⭐☆ Establishes a clean, reusable blueprint for grounding rapid analytical sensor signals in pretrained chemical foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Not Every Term Adds New Structure: Sobolev Novelty for Symbolic Regression](not_every_term_adds_new_structure_sobolev_novelty_for_symbolic_regression.md)
- [\[CVPR 2026\] NESTOR: A Nested MOE-based Neural Operator for Large-Scale PDE Pre-Training](../../CVPR2026/physics/nestor_a_nested_moe-based_neural_operator_for_large-scale_pde_pre-training.md)
- [\[CVPR 2026\] Continuous Exposure-Time Modeling for Realistic Atmospheric Turbulence Synthesis](../../CVPR2026/physics/continuous_exposure-time_modeling_for_realistic_atmospheric_turbulence_synthesis.md)
- [\[CVPR 2026\] EHETM: High-Quality and Efficient Turbulence Mitigation with Events](../../CVPR2026/physics/high-quality_and_efficient_turbulence_mitigation_with_events.md)

</div>

<!-- RELATED:END -->

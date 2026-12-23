---
title: >-
  [Paper Note] TaxoMFM: A Taxonomy-Aware Foundation Model for the Human Gut Microbiome
description: >-
  [ICLR 2027][Computational Biology][Microbiome Foundation Model] TaxoMFM embeds a four-rank taxonomic hierarchy into relation-biased encoding and hierarchical compositional decoding, outperforming microbiome foundation models across 48 tasks and zero-shot cross-cohort transfer.
tags:
  - ICLR 2027
  - Computational Biology
  - Microbiome Foundation Model
  - Taxonomic Hierarchy
  - Self-Supervised Learning
date: 2026-12-19
content_hash: 7f99fe6f22e59f4a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/taxomfm_a_taxonomy-aware_foundation_model_for_the_human_gut_microbiome/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/taxomfm_a_taxonomy-aware_foundation_model_for_the_human_gut_microbiome/) for clean math rendering, diagrams, and cross-venue search.

# TaxoMFM: A Taxonomy-Aware Foundation Model for the Human Gut Microbiome

**Conference**: ICLR 2027  
**arXiv**: [2610.39316](https://arxiv.org/abs/2610.39316)  
**OpenReview**: [https://openreview.net/forum?id=Azyz6klPCa](https://openreview.net/forum?id=Azyz6klPCa)  
**Area**: Computational Biology  
**Keywords**: Gut Microbiome Foundation Model, Taxonomic Hierarchy, Compositional Data, Self-Supervised Pretraining, Cross-Cohort Transfer  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/taxomfm_a_taxonomy-aware_foundation_model_for_the_human_gut_microbiome/](https://en.papernotes.org/ICLR2027/computational_biology/taxomfm_a_taxonomy-aware_foundation_model_for_the_human_gut_microbiome/)  

## TL;DR
TaxoMFM incorporates the species-to-order taxonomic hierarchy into both a relation-biased encoder and a top-down hierarchical compositional decoder, outperforming existing microbiome foundation models across the newly curated 100,806-profile TaxoGut-HPP benchmark and achieving zero-shot cross-cohort AUROCs of 0.838 (CRC), 0.736 (T2D), and 0.722 (IBD).

## Background & Motivation
Human gut microbiome profiles are high-dimensional, sparse, and strictly compositional, making self-supervised pretraining on large unlabeled cohorts an attractive paradigm. Recent microbiome foundation models—including Pope et al., MGM, Waypoint, BiomeGPT, GUT-FORMer, and MBEmbed—learn transferable sample representations by treating species or genera as flat tokens and relying primarily on empirical co-occurrence. Yet biologically meaningful microbiome shifts occur across multiple taxonomic scales: a phenotype may reflect the gain or loss of a single species, an expansion of an entire genus or family, or species replacement within a genus whose total abundance remains unchanged. Flat representations discard known taxonomic relationships and struggle to disentangle total lineage abundance from within-lineage composition.

Evaluation practices in the field also remain narrow, concentrating heavily on case-control disease classification across public cohorts while giving limited attention to fine-grained gastrointestinal symptoms (such as abdominal pain, bloating, and GI sensitivity) or continuous physiological traits (such as age, BMI, visceral adipose tissue mass, and liver ultrasound phenotypes). As a result, it has been unclear whether pretrained microbiome representations truly capture multi-scale community structure, generalize to unseen cohorts, and remain stable when taxonomic reference databases evolve (for example, species renaming or splitting between MetaPhlAn 3 and MetaPhlAn 4).

To address both the modeling gap and the evaluation gap, the authors construct TaxoGut-HPP—100,806 gut microbiome profiles from 231 source cohorts spanning 40 classification and 8 regression tasks—and embed taxonomic structure directly into self-supervised pretraining. **Core idea: aggregate species abundances up the known lineage into a four-rank active tree (species, genus, family, order), encode it with relation-biased self-attention, and pretrain through a top-down hierarchical compositional decoder that jointly reconstructs multiscale CLR profiles and within-parent child proportions.**

## Method

### Overall Architecture
TaxoMFM follows an encoder-decoder self-supervised pretraining design that takes a species-level relative abundance profile along with each species' taxonomic lineage and outputs a fixed-dimensional sample representation $\mathbf{z}$. First, species abundances sharing a common ancestor are summed bottom-up to compute genus, family, and order abundances, forming a sample-specific four-rank active tree. During pretraining, individual species or entire taxonomic subtrees are masked; the taxonomy-aware encoder exchanges information across active nodes via relation-biased self-attention and applies rank-wise attention pooling to produce $\mathbf{z}$. A hierarchical compositional decoder then starts from a virtual root of total abundance 1 and recursively predicts child proportions down the taxonomy to reconstruct complete four-rank abundance profiles. After pretraining, the decoder is discarded and only the encoder and $\mathbf{z}$ are transferred to downstream tasks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: species abundances + lineages<br/>Bottom-up aggregation into 4-rank active tree"] --> B["Taxonomy-Aware Encoding & Relation-Biased Attention<br/>Node embeddings + relation biases + rank-wise pooling"]
    B --> C["Sample Representation z"]
    C -->|Downstream tasks| D["Discard decoder, attach prediction head"]
    C -->|Self-supervised pretraining| E["Top-Down Hierarchical Compositional Decoding<br/>Recursive child-proportion prediction from root"]
    E --> F["Joint Multiscale CLR & Within-Parent Pretraining<br/>4-rank CLR loss + within-parent cross-entropy"]
```

### Key Designs

**1. Taxonomy-Aware Encoding & Relation-Biased Attention: encoding multi-rank nodes and guiding message passing by lineage proximity**

Flat encoders treat every taxon as an isolated unit, preventing signals from propagating cleanly between sparse species and their shared ancestral lineages. TaxoMFM aggregates detected species into genus, family, and order nodes and represents each active node by summing its learned taxon embedding, rank embedding, MLP-projected scalar abundance, and pretraining mask-state embedding (observed, masked, or partially observed):

$$\mathbf{h}_v = \mathbf{E}_{\mathrm{taxon}}[v] + \mathbf{E}_{\mathrm{rank}}[\ell_v] + \operatorname{MLP}(x_v) + \mathbf{E}_{\mathrm{state}}[s_v]$$

Inside the Transformer encoder, every ordered pair of active nodes $(u, v)$ is assigned a discrete taxonomic relation type $r_{uv}$ distinguishing self, parent, child, ancestor, descendant, cross-branch pairs sharing a lowest common ancestor at genus, family, or order, and unrelated pairs meeting only at the virtual root. Each attention head adds a learned relation-specific bias to the raw attention logit so information flow reflects biological relatedness alongside abundance co-occurrence. Finally, separate attention-pooling layers summarize each of the four taxonomic ranks, and their concatenated summaries are projected via an MLP into $\mathbf{z}$, preventing the large number of species nodes from overwhelming higher-rank summaries.

**2. Top-Down Hierarchical Compositional Decoding: enforcing exact parent-child sum consistency by construction**

Predicting abundances independently across ranks can violate compositional coherence and entangle shifts in lineage size with internal species turnover. TaxoMFM exploits the exact hierarchical factorization $x_c = x_p q_{c|p}$, where $q_{c|p} = x_c / x_p$ denotes child $c$'s relative share within parent $p$ over a fixed shared taxonomic vocabulary. Given $\mathbf{z}$, parent and child taxon embeddings, and a rank-transition edge embedding, a single shared scoring network produces logits for each parent-child pair and normalizes them with a softmax over all children $\mathcal{C}(p)$ to yield predicted conditional proportions $\hat{q}_{c|p}$.

Starting from $\hat{x}_{\mathrm{root}} = 1$, the decoder recursively computes $\hat{x}_c = \hat{x}_p \hat{q}_{c|p}$ down through order, family, genus, and species. Because predicted child proportions sum to 1 under every parent, the reconstructed child abundances automatically sum to their parent's reconstructed abundance across all four ranks without requiring any auxiliary hierarchy-consistency penalty.

**3. Joint Multiscale CLR & Within-Parent Pretraining: capturing both community-wide abundance and local compositional shifts**

Matching global profiles alone can let dominant clades mask fine-grained rearrangements within individual lineages, whereas supervising only conditional proportions ignores how total abundance is distributed across lineages. During pretraining, TaxoMFM masks either individual species or complete subtrees; ancestors whose subtrees contain both visible and masked taxa receive the visible-only sum as input and are marked partially observed. Two complementary objectives supervise reconstruction through the hierarchical decoder.

First, multiscale composition reconstruction ($\mathcal{L}_{\mathrm{rec}}$) minimizes the rank-weighted sum of smoothed centered log-ratio (CLR) mean squared distances between predicted and uncorrupted full-vocabulary profiles across species, genus, family, and order, respecting compositional geometry. Second, hierarchical composition learning ($\mathcal{L}_{\mathrm{hier}}$) directly supervises the predicted child distribution within every nonzero parent $p$ (virtual root, order, family, and genus) via weighted cross-entropy:

$$\mathcal{L}_{\mathrm{hier}} = -\sum_{p \in \mathcal{P}: x_p > 0} \omega_p \sum_{c \in \mathcal{C}(p)} q_{c \mid p} \log \hat{q}_{c \mid p}$$

Parent weights are set proportional to $\sqrt{x_p}$ and normalized within each parent rank, emphasizing abundant lineages without letting them dominate training. Together, the two objectives force $\mathbf{z}$ to retain both macro-scale clade abundances and micro-scale within-lineage proportions.

### Loss & Training
The full pretraining objective combines both losses:

$$\mathcal{L} = \lambda_{\mathrm{rec}} \mathcal{L}_{\mathrm{rec}} + \lambda_{\mathrm{hier}} \mathcal{L}_{\mathrm{hier}}$$

Gradients flow through the hierarchical decoder to train the taxonomy-aware encoder. At downstream adaptation and inference, the decoder is discarded and only the encoder's sample representation $\mathbf{z}$ is used. For zero-shot cross-cohort evaluation, a separate pretraining split excludes all 1,107 external target samples from both pretraining and downstream training to prevent leakage.

## Key Experimental Results

### Main Results
Evaluated on TaxoGut-HPP (100,806 profiles, 231 cohorts, 40 classification and 8 regression tasks), TaxoMFM is compared against classical baselines (Elastic Net, Random Forest, DeepMicro), taxonomy-aware supervised architectures (Ph-CNN, PopPhy-CNN, MDeep, DeepPhylo, DeepBiome, PhyloGCNE, MIOSTONE), and general/gut foundation models (MGM, Waypoint-45M, Pope et al., BiomeGPT, GUT-FORMer, MBEmbed). Representative classification (AUROC) and regression (Spearman $\rho$ / $R^2$) results are summarized below:

| Category | Task | Metric | Ours (TaxoMFM) | Prev. SOTA | Gain |
|----------|------|--------|----------------|------------|------|
| Disease | Colorectal cancer (CRC) | AUROC | **0.953** | 0.933 (BiomeGPT) | +0.020 |
| Disease | Type 2 diabetes (T2D) | AUROC | **0.934** | 0.917 (BiomeGPT / RF) | +0.017 |
| Disease | IBD | AUROC | **0.985** | 0.966 (GUT-FORMer) | +0.019 |
| Disease | Liver cirrhosis | AUROC | **0.996** | 0.984 (BiomeGPT) | +0.012 |
| Disease | NAFLD | AUROC | **0.986** | 0.963 (Pope et al.) | +0.023 |
| Gut health (HPP) | Current abdominal pain | AUROC | **0.776** | 0.741 (GUT-FORMer) | +0.035 |
| Gut health (HPP) | GI sensitivity | AUROC | **0.794** | 0.748 (BiomeGPT) | +0.046 |
| Gut health (HPP) | GERD | AUROC | **0.785** | 0.749 (MBEmbed) | +0.036 |
| Gut health (HPP) | Current bloating | AUROC | **0.803** | 0.789 (GUT-FORMer) | +0.014 |
| Host traits | Age | $\rho$ / $R^2$ | **0.382 / 0.173** | 0.366 / 0.134 (MBEmbed) | +0.016 / +0.039 |
| Host traits | VAT mass | $\rho$ / $R^2$ | **0.414 / 0.202** | 0.391 / 0.183 (Pope et al.) | +0.023 / +0.019 |
| Liver ultrasound | Attenuation coefficient | $\rho$ / $R^2$ | **0.347 / 0.136** | 0.329 / 0.128 (BiomeGPT) | +0.018 / +0.008 |
| Liver ultrasound | Speed of sound | $\rho$ / $R^2$ | **0.345 / 0.142** | 0.322 / 0.128 (BiomeGPT) | +0.023 / +0.014 |
| Liver ultrasound | Velocity | $\rho$ / $R^2$ | **0.287 / 0.101** | 0.258 / 0.077 (Pope et al.) | +0.029 / +0.024 |

In target-cohort zero-shot transfer—where unseen external cohorts are excluded from both pretraining and downstream training—TaxoMFM achieves larger margins:

| Target Cohort Task | Metric | Ours (TaxoMFM) | Prev. SOTA | Gain |
|--------------------|--------|----------------|------------|------|
| CRC (Yang et al., 2021, $n=194$) | AUROC | **0.838** | 0.763 (BiomeGPT) | +0.075 |
| T2D (MetaCardis, 2020, $n=783$) | AUROC | **0.736** | 0.697 (Species-only) | +0.039 |
| IBD (HMP/IBDMDB, $n=130$) | AUROC | **0.722** | 0.693 (MIOSTONE) | +0.029 |

### Ablation Study
Group means across three disease classification tasks (CRC, IBD, T2D), three gut-health tasks (abdominal pain, bloating, IBS), and three liver ultrasound regression tasks (attenuation, speed of sound, velocity):

| Config | Disease Mean (AUROC) | Gut Health Mean (AUROC) | Liver Mean ($\rho$) | Note |
|--------|----------------------|-------------------------|---------------------|------|
| TaxoMFM (full) | **0.957** | **0.775** | **0.326** | full model |
| Species-only (flat) | 0.922 | 0.739 | 0.286 | flat species input drops across all three groups |
| w/o relation bias | 0.941 | 0.756 | 0.310 | 4 ranks kept without attention bias (-0.016 to -0.019) |
| Random taxonomy | 0.906 | 0.672 | 0.196 | shuffled parent-child links; worse than flat species-only |
| w/o hierarchical composition learning | 0.939 | 0.749 | 0.313 | largest drop on gut health (-0.026) |
| w/o multiscale reconstruction | 0.933 | 0.752 | 0.301 | degrades disease (-0.024) and liver regression (-0.025) |
| w/o HPP pretraining | 0.951 | 0.747 | 0.288 | minor disease drop (-0.006), large gut/liver drop (-0.028 / -0.038) |

### Key Findings
- **Gains stem from true biological taxonomy, not extra nodes**: Shuffling parent-child assignments while preserving rank sizes and branching structure (Random taxonomy) causes the sharpest collapse (liver $\rho$ drops from 0.326 to 0.196) and underperforms the flat Species-only variant, confirming that real biological lineage relations drive the improvement.
- **Clearer separation on harder clinical phenotypes**: On public disease classification, strong foundation baselines are already near saturation, so gains are moderate (+0.012 to +0.023). Separation widens on fine-grained gut symptoms (GI sensitivity +0.046, GERD +0.036), continuous liver phenotypes, and zero-shot cross-cohort CRC transfer (+0.075).
- **Superior multiscale recovery and long-tail imputation**: Under controlled genus-level and within-genus perturbations, TaxoMFM achieves the lowest combined error (1.598), reducing error by 7.6% over Species-only, 18.1% over removing hierarchical composition learning, and 28.6% over Random taxonomy. In conditional recovery of 20%-masked species across prevalence quartiles Q1–Q4, TaxoMFM attains the lowest absolute $\log_2$-ratio error in every quartile, reducing rarest-species (Q1) error to 4.139 versus 5.881 for BiomeGPT (-29.6%).
- **Resilience to database vocabulary shifts**: On 9,044 paired MetaPhlAn 4 (current) and MetaPhlAn 3 (legacy) views, routing unmatched species to shared genus/family/order ancestors lifts legacy abundance retention from 45.79% to 81.44% and yields 86.64% bidirectional R@1 and 96.06% R@5 (versus 67.69% R@1 without ancestor routing and 1.23% R@1 with a random taxonomy).
- **Fast GPU inference**: With 18.25M parameters, TaxoMFM runs at 0.759 ms single-sample latency and 3,852 samples/s throughput in BF16 on an RTX PRO 6000 Blackwell GPU—faster in latency than MGM (3.399 ms), BiomeGPT (4.262 ms), Waypoint-45M (5.732 ms), and even the 1.22M-parameter GUT-FORMer (0.951 ms).

## Highlights & Insights
- **Exact compositional coherence by parameterization**: Factorizing abundances top-down into conditional child proportions guarantees that reconstructed child abundances sum to their parent at every rank without soft regularization terms. This cleanly decouples total clade expansion from within-clade turnover.
- **Ancestor routing solves a real-world metagenomics pain point**: Taxonomic databases regularly rename or split species/SGBs across releases; because TaxoMFM natively encodes genus, family, and order nodes, unmatched legacy abundance can be aggregated onto shared ancestors to preserve 81.44% of compositional mass and high sample-level retrieval consistency.
- **Transferable blueprint for hierarchical compositional data**: The combination of relation-biased tree attention, top-down conditional proportion decoding, and joint multiscale CLR plus within-parent cross-entropy transfers naturally to other domains where leaf proportions sum to known ancestors, such as single-cell ontology trees or functional pathway hierarchies (KEGG/MetaCyc).

## Limitations & Future Work
- **Fixed vocabulary and four-rank scope**: The hierarchical decoder relies on a fixed shared taxonomic vocabulary across species, genus, family, and order; it does not yet incorporate strain/SGB-level resolution, higher ranks (class/phylum), or continuous phylogenetic branch lengths.
- **Taxonomy-only inputs limit continuous phenotype ceiling**: Unlike GUT-FORMer, which integrates functional pathways alongside taxonomy, TaxoMFM uses only taxonomic abundance profiles; although it leads all baselines on continuous host and liver ultrasound phenotypes, $R^2$ values remain modest (0.10–0.20), indicating that functional metagenomics or host metadata may be needed for stronger quantitative prediction.
- **Broader external generalization remains to be tested**: Zero-shot transfer is evaluated on three external disease cohorts ($n=130$ to $783$); extending evaluation to cross-platform shifts (e.g., 16S rRNA vs. shotgun metagenomics), geographically diverse cohorts, and longitudinal intervention studies is a clear next step.

## Related Work & Insights
- **vs BiomeGPT / GUT-FORMer / MBEmbed**: Prior gut microbiome foundation models tokenize species or combined taxonomic-functional profiles as flat sets or sequences and learn relationships mainly from co-occurrence; TaxoMFM injects explicit four-rank taxonomic relations into attention and hierarchical compositional decoding, improving fine-grained gut health prediction, zero-shot transfer, and cross-vocabulary stability, though it does not currently use functional profiles like GUT-FORMer.
- **vs PopPhy-CNN / DeepPhylo / PhyloGCNE / MIOSTONE**: Earlier taxonomy- and phylogeny-aware neural models also exploit tree structure, but they are trained from scratch per task in a supervised regime; TaxoMFM elevates taxonomic structure into a reusable self-supervised foundation model and consistently outperforms these supervised baselines across all 48 tasks.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly integrates known biological taxonomy into relation-biased encoding, exact compositional decoding, and complementary multiscale pretraining objectives.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Introduces a 100k-sample, 48-task benchmark and backs claims with zero-shot transfer, thorough ablations, multiscale perturbation, long-tail recovery, vocabulary-shift, and efficiency analyses.
- Writing Quality: ⭐⭐⭐⭐☆ Clear and well-structured exposition, though the paper omits a direct repository URL and keeps some pretraining hyperparameter details brief.
- Value: ⭐⭐⭐⭐⭐ Establishes a strong, biologically grounded foundation model for gut microbiome modeling with practical robustness to taxonomy database updates.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] SToFM: a Multi-scale Foundation Model for Spatial Transcriptomics](../../ICML2025/computational_biology/stofm_a_multi-scale_foundation_model_for_spatial_transcriptomics.md)
- [\[CVPR 2025\] Unsupervised Foundation Model-Agnostic Slide-Level Representation Learning](../../CVPR2025/computational_biology/unsupervised_foundation_model-agnostic_slide-level_representation_learning.md)
- [\[NeurIPS 2025\] Iterative Foundation Model Fine-Tuning on Multiple Rewards](../../NeurIPS2025/computational_biology/iterative_foundation_model_fine-tuning_on_multiple_rewards.md)
- [\[ICLR 2027\] Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference](finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_.md)
- [\[NeurIPS 2025\] JanusDNA: A Powerful Bi-directional Hybrid DNA Foundation Model](../../NeurIPS2025/computational_biology/janusdna_a_powerful_bi-directional_hybrid_dna_foundation_model.md)

</div>

<!-- RELATED:END -->

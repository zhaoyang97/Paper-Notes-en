---
title: >-
  [Paper Note] Co-folding with a Soup of Representations
description: >-
  [ICLR 2027][Computational Biology][Co-folding] SOUPFOLD maps and averages pair representations across off-the-shelf co-folding models without retraining, boosting biomolecular complex structure prediction across FoldBench, molecular glues, GPCRs, and CASP16 oligomers.
tags:
  - ICLR 2027
  - Computational Biology
  - Co-folding
  - Biomolecular Structure Prediction
  - Representation Ensembling
date: 2026-12-18
content_hash: 1a10c8a6b09def34
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/co-folding_with_a_soup_of_representations/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/co-folding_with_a_soup_of_representations/) for clean math rendering, diagrams, and cross-venue search.

# Co-folding with a Soup of Representations

**Conference**: ICLR 2027  
**arXiv**: [2609.15552](https://arxiv.org/abs/2609.15552)  
**OpenReview**: [https://openreview.net/forum?id=Jn7WiQ9LtS](https://openreview.net/forum?id=Jn7WiQ9LtS)  
**Code**: [https://github.com/hsjang0/soupfold](https://github.com/hsjang0/soupfold)  
**Area**: Computational Biology  
**Keywords**: Biomolecular Co-folding, Representation Ensembling, Pair Representations, Protein Complex Structure Prediction, Diffusion Models  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/co-folding_with_a_soup_of_representations/](https://en.papernotes.org/ICLR2027/computational_biology/co-folding_with_a_soup_of_representations/)  

## TL;DR
SOUPFOLD ensembles pair representations from multiple off-the-shelf co-folding models (AlphaFold3, Protenix, ESMFold2, and OpenDDE) in a shared anchor representation space via lightweight single-layer MLPs without retraining any base model, consistently outperforming standalone models and sample-level ensembling across antibody-antigen, protein-ligand, molecular glue, GPCR, and oligomer benchmarks.

## Background & Motivation
Following AlphaFold3's expansion of structure prediction from monomers to general biomolecular complexes, a wave of co-folding models—including Boltz, Chai, Protenix, OpenFold3, ESMFold2, and OpenDDE—has rapidly emerged. Most of these models share a common two-stage blueprint in which a Pairformer-style trunk iteratively builds pair representations of the target complex and a lightweight diffusion module decodes 3D atomic coordinates conditioned on them. Because their training data mixtures, pretrained backbones, and curricula differ substantially, no single model dominates across all biomolecular systems: in active-state GPCR prediction, for instance, AlphaFold3 may nail the ligand pose while misplacing the coupled TM6 helix opening, whereas another model gets TM6 right and misses the ligand.

A natural way to harness multiple models without retraining is sample-level ensembling—pooling predicted structures from each model and picking the highest-confidence candidate. In practice, however, confidence scores are poorly calibrated across heterogeneous models, making cross-model ranking unreliable. More fundamentally, sample-level selection can only pick one existing prediction and cannot synthesize partial structural cues scattered across models; on higher-order complexes such as molecular glue ternaries, active GPCRs, or multi-chain oligomers where every standalone model solves only part of the puzzle, pooling hits a hard ceiling.

Examining the internal pair representations across co-folding models reveals two properties that make representation-level ensembling viable: pair representations are broadly aligned across models yet diverge precisely when predicted structures disagree, and unsuccessful interface predictions exhibit markedly smaller channel-wise standard deviations—meaning failures produce weak, diffuse signals rather than strong conflicting ones. **Core idea: move multi-model ensembling upstream into the pair-representation space by training lightweight single-layer MLPs on historical PDB complexes to project peer pair representations into an anchor model's space, averaging them before decoding with the anchor's frozen diffusion module.**

## Method

### Overall Architecture
Modern co-folding models decompose complex structure prediction into a trunk that runs 10 recycling iterations over sequence, MSA, and template inputs to produce a pair representation $H \in \mathbb{R}^{N \times N \times C_z}$, followed by a diffusion module that samples 3D coordinates conditioned on $H$. SOUPFOLD freezes all base models, designates one model as the anchor and the rest as peers, and runs every trunk independently at inference time. Each peer's pair representation is token-aligned to the anchor, channel-standardized, mapped into the anchor's space by a lightweight transfer network, and averaged with the anchor's representation; after de-standardization, the combined pair representation replaces the anchor's original pair tensor (leaving single representations and other inputs untouched) to condition the anchor's diffusion module.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Complex Sequence + MSA + Templates"] --> B["Frozen Trunk Forward Passes<br/>Extract Pair Representations from Anchor & Peers"]
    B --> C["Cross-Model Token Alignment & Standardization"]
    C --> D["Lightweight Pair-Representation Transfer Networks<br/>Entry-Wise 1-Layer MLPs to Anchor Space"]
    D --> E["Anchor-Space Representation Ensembling & Diffusion Decoding<br/>Weighted Average + De-Standardize → Anchor Diffusion"]
    E --> F["Output: Ensembled 3D Complex Structure"]
```

### Key Designs

**1. Cross-Model Token Alignment & Standardization: Bridging heterogeneous tokenization and channel scales**

Although AlphaFold3, Protenix, ESMFold2, and OpenDDE all construct 2D pair representations, they differ in pair channel width (128, 128, 256, and 384, respectively) and occasionally in how they tokenize or order identical complexes. To align entries strictly across models, SOUPFOLD builds normalized token fingerprints from chain identity, residue index, and representative atom to construct anchor-peer token maps, matching a pair entry $(i, j)$ only when both tokens have unambiguous correspondences and skipping unmatched entries. A handful of minimal source patches further ensure consistent tokenization—specifically retaining the glycan O1 atom in AlphaFold3 and tokenizing free amino-acid ligands per atom in Protenix and OpenDDE.

Because raw pair representations also vary widely in scale across architectures, each model's pair tensor is standardized per channel using mean and standard deviation statistics computed on the held-out transfer training set before entering the mapping network. After ensembling in the standardized anchor space, the combined representation is rescaled back via the anchor's own channel statistics so that it remains fully in-distribution for the frozen anchor diffusion module.

**2. Lightweight Pair-Representation Transfer Networks: Low-cost projection across heterogeneous latent spaces**

Empirical probing shows that pair representations from different co-folding models share a strong linear basis: pairwise linear CKA is high when models predict similar structures ($\text{DockQ} \ge 0.8$) and drops when they diverge ($\text{DockQ} \le 0.23$, separation AUC 0.73), and this selectivity persists after MLP projection (cosine similarity AUC 0.76). This indicates that cross-model transfer does not require deep geometric architectures or end-to-end structural supervision.

For every directed peer-to-anchor pair $(m \to m^\star)$, SOUPFOLD trains a single-layer MLP of width 1024, $f_{m \to m^\star}$, applied independently to each matched token pair $(i, j)$ to minimize standardized mean-squared error:

$$\mathcal{L}(f_{m \to m^\star}) = \mathbb{E}_{(H^{(m)}, H^{(m^\star)}) \in \mathcal{D}} \left[ \mathbb{E}_{(i,j)} \left\| f_{m \to m^\star}(\hat{H}^{(m)}_{ij}) - \hat{H}^{(m^\star)}_{ij} \right\|_2^2 \right]$$

Because the transfer network is trained purely on pair representations from 3,000 protein-only multi-chain complexes without touching any base model weights, it is inexpensive to fit yet generalizes cleanly across unseen interaction modalities including antibodies, small-molecule ligands, molecular glues, and GPCRs.

**3. Anchor-Space Representation Ensembling & Diffusion Decoding: Integrating complementary structural cues**

At inference time, mapped peer representations are combined with the anchor representation via a weighted average in the standardized anchor space and then de-standardized before conditioning the anchor diffusion module:

$$\hat{H} = \frac{w_{m^\star}\hat{H}^{(m^\star)} + \sum_{m \neq m^\star} w_m f_{m \to m^\star}(\tilde{\hat{H}}^{(m)})}{w_{m^\star} + \sum_{m \neq m^\star} w_m}, \qquad H' = \sigma^{(m^\star)} \odot \hat{H} + \mu^{(m^\star)}$$

By default, SOUPFOLD uses uniform weights $w_{m^\star} = w_m = 1$ (dropping unmatched peers from both numerator and denominator). Uniform averaging works remarkably well because failed interface predictions carry 1.7×–2.6× smaller channel-wise standard deviations than successful ones, allowing strong structural signals from accurate peers to naturally dominate weak signals from failing models. The authors also test complementarity-aware peer selection—ranking peers by ascending mapped CKA to the anchor and weighting by interface magnitude—which yields further gains on antibody-antigen interfaces while exposing a task-dependent trade-off on high-accuracy protein-protein predictions.

### Loss & Training
Transfer networks are trained on 3,000 structurally diverse, multi-chain protein-only complexes from the RCSB PDB deposited before September 30, 2021 (matching standard co-folding training cutoffs), deduplicated via MMseqs2 at 40% sequence identity and 80% coverage. All four models share identical ColabFold MMseqs2 paired/unpaired MSAs and pre-cutoff PDBe templates (except ESMFold2, which does not take templates), and fp32 pair representations are extracted after 10 recycles. Each 1-layer MLP is trained for 5 epochs with AdamW (learning rate $3 \times 10^{-4}$, zero weight decay, gradient clipping 1.0) on random 512-token crops. At evaluation, every model generates 25 samples (5 seeds × 5 diffusion samples) using default diffusion steps, selecting the top-confidence structure. Protenix-v1, ESMFold2, and OpenDDE each serve as anchor in turn with the remaining three as peers; AlphaFold3 participates only as a peer due to difficulties injecting external representations into its JAX-compiled graph.

## Key Experimental Results

### Main Results
On FoldBench across antibody-antigen (170 interfaces), protein-ligand (526 poses), and protein-protein (274 interfaces) benchmarks, SOUPFOLD consistently boosts all three anchor models and surpasses every standalone baseline (best-confidence-of-25 success rate %; AbAg and PP Accept/Medium/High correspond to $\text{DockQ} \ge 0.23 / 0.49 / 0.80$; PL success requires $\text{LRMSD} < 2\text{\AA}$ and $\text{lDDT-PLI} > 0.8$):

| Model | AbAg Accept | AbAg Medium | AbAg High | PL Success | PP Accept | PP Medium | PP High |
|-------|-------------|-------------|-----------|------------|-----------|-----------|---------|
| AlphaFold3 | 52.35 | 46.47 | 24.71 | 61.22 | 74.09 | 68.61 | 44.89 |
| Protenix | 47.65 | 38.24 | 22.94 | 62.74 | 74.45 | 67.15 | 44.16 |
| Protenix + SOUPFOLD | **61.76** (+14.11) | **54.12** (+15.88) | **23.53** (+0.59) | **65.97** (+3.23) | **77.74** (+3.29) | **72.99** (+5.84) | **47.08** (+2.92) |
| ESMFold2 | 52.35 | 43.53 | 24.12 | 64.26 | 75.91 | 72.63 | 44.53 |
| ESMFold2 + SOUPFOLD | **62.94** (+10.59) | **51.18** (+7.64) | 24.12 (+0.00) | **67.68** (+3.42) | **78.10** (+2.19) | 72.63 (+0.00) | **48.54** (+4.01) |
| OpenDDE | 59.41 | 52.35 | 29.41 | 55.32 | 74.09 | 62.77 | 42.34 |
| OpenDDE + SOUPFOLD | **68.24** (+8.83) | **57.06** (+4.71) | **31.76** (+2.35) | **63.69** (+8.37) | **78.47** (+4.38) | **67.52** (+4.75) | **43.07** (+0.73) |

On higher-order complexes requiring joint satisfaction of multiple structural patterns—MGBench molecular glues (88 ternaries), GPCR complexes (69 systems), and CASP16 oligomers (18 assemblies)—as well as challenging low-homology benchmarks (ARK-AB and the 0–20% similarity bin of Runs N' Poses), SOUPFOLD delivers substantial gains and outperforms best-confidence selection from 100 pooled standalone samples using only 25 samples:

| Model | MGBench PLP (%) | GPCR TM6-PL (%) | CASP16 Oligo. DockQ | ARK-AB Accept (%) | RnP Low-Sim (%) |
|-------|-----------------|-----------------|---------------------|-------------------|-----------------|
| AlphaFold3 | 31.82 | 49.28 | 0.511 | 47.66 | 28.89 |
| Pooled (100 samples) | 31.81 | 46.38 | — (TM 0.797) | 59.67 | 24.44 |
| Protenix → +SOUPFOLD | 28.41 → **36.36** | 49.28 → **56.52** | 0.488 → **0.551** | 45.94 → **56.08** | 21.11 → **25.56** |
| ESMFold2 → +SOUPFOLD | 30.68 → **39.77** | 43.48 → **50.72** | 0.450 → **0.489** | 48.68 → **60.53** | 27.78 → **28.89** |
| OpenDDE → +SOUPFOLD | 31.82 → 27.27 | 46.38 → **49.28** | 0.454 → **0.530** | 58.92 → **64.35** | 15.56 → **24.44** |

### Ablation Study
Using ESMFold2 as the anchor on FoldBench, the authors ablate complementarity-based peer selection (lowest post-mapping CKA to the anchor), interface magnitude weighting, and the transfer-network training set:

| Config (Anchor: ESMFold2) | AbAg Accept (%) | AbAg Medium (%) | AbAg High (%) | PP Accept (%) | PP High (%) | Note |
|---------------------------|-----------------|-----------------|---------------|---------------|-------------|------|
| No Peer (standalone) | 52.35 | 43.53 | 24.12 | 75.91 | 44.53 | standalone ESMFold2 |
| Equal + All (default) | 62.94 | 51.18 | 24.12 | 78.10 | 48.54 | uniform average over all 3 peers |
| Equal + Top-1 (lowest CKA) | 65.29 | 55.88 | 25.88 | 78.83 | 45.26 | single most complementary peer |
| Weighted + All | 64.12 | 54.12 | 25.88 | 77.74 | **48.91** | magnitude-weighted, best PP High |
| Weighted + Top-1 | **66.47** | **55.88** | **26.47** | **79.20** | 43.80 | best AbAg (+14.1%), slight PP High drop |
| Maps trained on FoldBench | 61.18 | 48.82 | 23.53 | 78.10 | 49.27 | slightly worse on AbAg than held-out PDB |

### Key Findings
- **Gains persist with only two successful peers and even when all standalone models fail**: Stratifying FoldBench by how many standalone models succeed shows that SOUPFOLD already improves accuracy when just two of four models succeed. Even more strikingly, on molecular glue complexes `8a65` and `8adm`, all four standalone models fail even under oracle selection over 100 samples, yet each recovers a distinct subset of native contacts whose union SOUPFOLD integrates into a top-confidence success.
- **Larger relative gains on multi-interface, higher-order assemblies**: In an entry-level evaluation on ARK-AB requiring all interfaces in a complex to exceed $\text{DockQ} > 0.23$, the margin of SOUPFOLD over OpenDDE grows steadily from 0 percentage points on 2-chain entries to +12.5 percentage points on 5- and 6-chain entries, approaching the hypothetical union upper bound of standalone models.
- **Outperforms scaling standalone compute**: When OpenDDE—the strongest standalone antibody-antigen model—is allocated 4× as many seeds to match SOUPFOLD's trunk-call budget (while receiving a larger diffusion sampling budget), SOUPFOLD still achieves higher Accept rates on antibody-antigen prediction. On Runs N' Poses low-similarity ligands, ESMFold2 + SOUPFOLD matches AlphaFold3's success rate (28.89%) while improving BiSyRMSD (10.91 Å vs. 11.27 Å).
- **Anchor sensitivity on specific tasks**: While Protenix and ESMFold2 gain +7.95 and +9.09 percentage points on MGBench ternary success, OpenDDE + SOUPFOLD drops from 31.82% to 27.27% (despite slight PP gains), showing that an anchor's diffusion module can vary in how gracefully it absorbs external pair representations on certain complex types.

## Highlights & Insights
- **Geometric explanation for why uniform averaging works**: Rather than treating representation averaging as a black-box trick, the paper ties it to a clean empirical mechanism—accurate interface predictions carry 1.7×–2.6× larger representation magnitudes than failed ones, so uniform averaging implicitly down-weights failing peers without needing calibrated confidence scores.
- **Cross-modal generalization from protein-only transfer training**: Single-layer MLPs fit solely on 3,000 pre-2021 protein-only complexes transfer cleanly to protein-ligand, molecular glue, and GPCR prediction without any ligand supervision. This suggests that co-folding pair representations encode universal geometric and interaction structure along largely alignable subspaces.
- **Broad applicability to trunk-plus-generator scientific models**: Any domain with multiple independently trained models sharing a "heavy representation trunk + lightweight conditional generator" split—such as molecular conformer generators, crystal structure predictors, or multi-backbone diffusion models—can adopt this zero-retraining representation-soup recipe to bypass cross-model score miscalibration.

## Limitations & Future Work
- **Linear inference overhead across trunks**: Running SOUPFOLD requires executing the full 10-recycle trunk of every participating model, which remains costly for high-throughput virtual screening even though it beats standalone seed scaling at matched trunk budgets.
- **Tokenization friction and closed-graph constraints**: Subtle tokenization discrepancies across codebases (e.g., glycan atoms and free amino-acid ligands) require custom fingerprinting and minor source patches, and compiled frameworks like AlphaFold3's JAX graph currently prevent using it as an anchor.
- **Static weighting leaves headroom**: Performance dips such as OpenDDE on MGBench and Weighted Top-1 on PP High indicate that uniform or global-scalar weighting is suboptimal across diverse interfaces. Future work could incorporate per-interface uncertainty for adaptive pair-wise weighting or train mixture-of-experts co-folding trunks specialized for complementary structural motifs.

## Related Work & Insights
- **vs Model Soups (weight averaging)**: Model Soups averages parameters of fine-tuned models that share an identical architecture and initialization; SOUPFOLD operates across completely heterogeneous co-folding architectures and backbones (e.g., ESMFold2's 6B protein language model vs. Protenix's AF3-style trunk) by moving the soup from parameter space to aligned pair-representation space.
- **vs Sample-Level Ensembling (Best-of-N Pooling)**: Pooling predictions across standalone models suffers from cross-model confidence miscalibration and can only select among existing complete structures; SOUPFOLD fuses complementary contact information prior to diffusion decoding, beating 100-sample pooling with 25 samples and solving cases where all standalone models fail.
- **vs AlphaLink & Pair-Representation Guidance**: Prior work injects experimental crosslink distance restraints (AlphaLink) or scales pair representations (Suzuki & Amagasa) to steer a single model's conformational sampling; SOUPFOLD generalizes representation injection so that independently trained co-folding models act as structural priors for one another.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Shifting ensembling upstream into aligned pair-representation space via lightweight single-layer MLPs is a clean, retraining-free solution to cross-model co-folding ensembling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates four major co-folding models across eight standard, higher-order, and low-homology benchmarks, backed by matched-budget scaling, multi-chain analyses, and contact-level rescue studies.
- Writing Quality: ⭐⭐⭐⭐☆ Clear progression from empirical representation observations (CKA and magnitude) to method design, with transparent reporting of edge cases and thorough implementation details.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, plug-and-play accuracy multiplier for the rapidly growing ecosystem of biomolecular co-folding models, especially on challenging higher-order complexes.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] PRISM: Enhancing Protein Inverse Folding through Fine-Grained Retrieval on Structure-Sequence Multimodal Representations](../../ICLR2026/computational_biology/prism_enhancing_protein_inverse_folding_through_fine-_grained_retrieval_on_struc.md)
- [\[ICLR 2026\] HeurekaBench: A Benchmarking Framework for AI Co-scientist](../../ICLR2026/computational_biology/heurekabench_a_benchmarking_framework_for_ai_co-scientist.md)
- [\[ICLR 2026\] SimpleFold: Folding Proteins is Simpler Than You Think](../../ICLR2026/computational_biology/simplefold_folding_proteins_is_simpler_than_you_think.md)
- [\[ICML 2026\] Demystifying Multimodal Biomolecular Co-design with Intrinsic Geodesic Coupling](../../ICML2026/computational_biology/demystifying_multimodal_biomolecular_co-design_with_intrinsic_geodesic_coupling.md)
- [\[ICML 2025\] Compositional Flows for 3D Molecule and Synthesis Pathway Co-design](../../ICML2025/computational_biology/compositional_flows_for_3d_molecule_and_synthesis_pathway_co-design.md)

</div>

<!-- RELATED:END -->

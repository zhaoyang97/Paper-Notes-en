---
title: >-
  [Paper Note] Designing Protein Structures from Natural Language
description: >-
  [ICLR 2027][Computational Biology][Protein Structure Design] Prompteina introduces a 52.4M-caption text-structure dataset and a text-conditioned all-atom flow-matching generator with text-residue alignment, leading 15/18 structural control tasks, boosting agentic binder interface confidence by 14%, and yielding 9 wet-lab GM2A binders (best apparent KD 107 nM).
tags:
  - ICLR 2027
  - Computational Biology
  - Protein Structure Design
  - Text-Conditioned Generation
  - All-Atom Flow Matching
  - Agentic Binder Design
date: 2026-12-19
content_hash: b95119b7b29421b4
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/designing_protein_structures_from_natural_language/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/designing_protein_structures_from_natural_language/) for clean math rendering, diagrams, and cross-venue search.

# Designing Protein Structures from Natural Language

**Conference**: ICLR 2027  
**arXiv**: [2610.13917](https://arxiv.org/abs/2610.13917)  
**OpenReview**: [https://openreview.net/forum?id=25Brkn2TKR](https://openreview.net/forum?id=25Brkn2TKR)  
**Area**: Computational Biology  
**Keywords**: Protein Structure Design, Text-Conditioned Generation, All-Atom Flow Matching, Text-Residue Alignment, Agentic Binder Design  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/designing_protein_structures_from_natural_language/](https://en.papernotes.org/ICLR2027/computational_biology/designing_protein_structures_from_natural_language/)  

## TL;DR
This paper introduces Prompteina-Data (1.8M structures paired with 52.4M captions) and Prompteina, the first all-atom protein structure and sequence generation model natively conditioned on natural language, outperforming baselines on 15 of 18 structural control tasks, raising agentic binder interface confidence by 14% across 20 targets, and experimentally yielding 9 binders against GM2A (strongest apparent $K_D$ of 107 nM), a target with no previously reported de novo binders.

## Background & Motivation
A central goal in de novo protein design is generating proteins that satisfy specified structural and functional constraints across scales, from global fold class and overall shape down to specific disulfide bonds, catalytic sites, and binder-target interface contacts. Although existing structure generation models—such as RFdiffusion, RFdiffusion3, Proteina, BoltzGen, and ESM3—offer programmable control, they require engineering a dedicated input representation, tokenization, or masking scheme for each property, such as discrete CATH class labels, per-residue secondary-structure tracks, or atom-pair covalent-bond matrices. Because every new design objective demands a custom conditioning pipeline or separate checkpoint, the space of properties any single model can express remains narrow.

Existing attempts to bring natural language into protein design still leave critical gaps. Chroma relies on an external structure-to-caption model to steer sampling through inference-time gradients rather than training its denoiser on text, making guidance sensitive to step size and weak on fine-grained control. Meanwhile, text-guided sequence models such as Pinal, BioMatrix, and ProteinDT emit amino-acid sequences that must be folded post hoc into 3D coordinates, preventing direct geometric control over tertiary motifs or binding interfaces. This bottleneck becomes even sharper in agentic protein design: language-model agents can research target biology and formulate rich structural hypotheses, yet they must compress those decisions into the rigid, low-bandwidth input formats supported by specialist structure generators.

Drawing inspiration from text-to-image diffusion models that unify diverse visual attributes under a single language interface, the authors aim to condition all-atom structure and sequence generation directly on free-form text so that both human designers and LLM agents can express global and residue-level intent without lossy translation. **Core idea: construct Prompteina-Data with 59 multiscale structural and functional annotations across 1.8M protein chains, extend the pretrained all-atom flow-matching model Complexa with dual global-AdaLN and token-level cross-attention text pathways, and apply supervised text-residue alignment fine-tuning for end-to-end text-to-all-atom protein generation.**

## Method

### Overall Architecture
Prompteina adapts the pretrained partially latent flow-matching model Complexa into a text-conditioned all-atom generator through three connected stages: multiscale paired dataset construction, dual-pathway text-conditioned denoising with rebalanced flow-matching training, and supervised text-residue alignment fine-tuning. Given a natural-language prompt, target chain length, and (for binder design) a fixed target structure with optional hotspot residues, two frozen language encoders extract a pooled sentence embedding and per-token hidden states that condition the Complexa denoiser as it predicts velocity fields for backbone $C_\alpha$ coordinates and per-residue side-chain latents. At inference, classifier-free guidance (CFG) steers stochastic differential equation sampling, and a frozen variational autoencoder (VAE) decodes the denoised backbone and latents into an all-atom 3D structure and amino-acid sequence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Source Structures<br/>PDB / AFDB / Teddymer"] --> B["Multiscale Paired Data Construction<br/>59 annotations -> 52.4M LLM captions"]
    B --> C["Dual-Pathway Text Conditioning<br/>Global AdaLN + Token Cross-Attention"]
    C --> D["Staged Flow-Matching & Rebalancing<br/>Rare-Fold Sampling + Uniform Backbone Noise"]
    D --> E["Supervised Text-Residue Alignment<br/>Explicit Phrase-to-Residue Grounding"]
    E --> F["CFG Sampling & Frozen VAE Decoding<br/>All-Atom Structure + Sequence"]
```

### Key Designs

**1. Multiscale Paired Data Construction: bridging the gap between high-level text and 3D residue geometry**

Prior text-protein corpora pair amino-acid sequences only with high-level functional summaries, lacking the geometric and interaction-level detail needed to train a structure generator. To close this gap, the authors curate 1.8M single-chain entries from PDB experimental chains (611K), AFDB predicted monomers (288.7K), and Teddymer synthetic dimers (903K chains), extracting up to 59 annotation types across 10 categories (59 for PDB, 26 for AFDB, 32 for Teddymer) from database fields, scientific literature, and atomic coordinates. These annotations span CATH/ECOD folds, secondary-structure counts, disulfide bonds and salt bridges, compactness and surface planarity, protein-protein interface contacts and buried surface area, ligand pockets, and literature-mined functional statements.

Because test-time prompts may specify either a single constraint or a complex combination, the pipeline samples diverse subsets of annotations per chain—randomly toggling 1-based SEQRES residue indices for 15 position-aware properties—and prompts Qwen3-235B-A22B to write natural-language captions, yielding 52.4M captions (29 per entry on average). An audit of 80 captions by Claude Opus 4.6 confirms 97.8% recall, 89.8% precision, and 95.7% factual accuracy against ground-truth annotations.

**2. Dual-Pathway Text Conditioning: coordinating global fold semantics with residue-level specificity**

Protein design prompts mix chain-wide constraints (such as fold class or elongation) with localized constraints acting on a handful of residues (such as specific disulfide staples or interface contacts). Prompteina preserves Complexa's partially latent representation (explicit $C_\alpha$ coordinates plus 8-dimensional per-residue side-chain latents) and injects text through two frozen encoders: Qwen3-Embedding-8B produces an L2-normalized 4,096-dimensional pooled embedding projected via a two-layer MLP into the conditioning vector broadcast to every residue via adaptive layer normalization (AdaLN), while Qwen3-8B supplies per-token representations averaged across all 36 transformer layers, projected via a two-layer MLP and consumed by gated cross-attention inserted before protein self-attention in every denoiser layer.

To integrate text signals smoothly without disrupting the pretrained structural prior of Complexa, each cross-attention block is modulated by a zero-initialized per-layer scalar gate $\tanh(\alpha_\ell)$:

$$\mathbf{h} \leftarrow \mathbf{h} + \tanh(\alpha_\ell)\,\mathrm{CrossAttn}(\mathbf{h}, \mathbf{c}^{\mathrm{t}}, \mathbf{c})$$

Protein queries $\mathbf{Q}$ are formed after $\mathrm{AdaLN}(\mathbf{h}, \mathbf{c})$, allowing both the global text context and the current denoising timestep to modulate how residues attend to caption tokens. Ablations confirm that combining both pathways outperforms either pooled-only or cross-attention-only conditioning across fold and secondary-structure benchmarks.

**3. Staged Flow-Matching & Rebalancing: overcoming long-tailed fold frequencies and timestep skew**

Continual pretraining directly on natural PDB/AFDB distributions suffers from two bottlenecks: a few common folds dominate the dataset, starving rare architectures of gradient signal, and Complexa's inherited backbone noise schedule $\mathrm{Beta}(1.9, 1.0)$ concentrates training near clean structures ($t \to 1$), under-weighting the intermediate noise timesteps where global topology and text conditioning exert the strongest influence.

To address class imbalance, structures are clustered by their captioned structural features and sampled with weights interpolated via $\beta \in [0, 1]$ between empirical frequency and cluster-uniform sampling (upweighting the rarest architectures by roughly an order of magnitude), cycled on a cosine schedule between natural and rare-fold-emphasized phases. To fix timestep skew, the backbone $C_\alpha$ schedule is changed to $\mathrm{Unif}(0, 1)$ while retaining $\mathrm{Beta}(1.0, 1.5)$ for side-chain latents. Following PixArt-$\alpha$, training proceeds in stages: warming up the new text projectors and cross-attention layers with the denoiser frozen (2.6K steps), unfreezing all parameters for monomer continual pretraining (816K steps), running alignment fine-tuning, and finally continuing pretraining on Teddymer and PDB dimers for binder design (465K steps, noising only the binder chain while keeping the target chain clean with optional hotspot masks).

**4. Supervised Text-Residue Alignment: grounding caption phrases to exact residue spans**

Standard flow-matching pretraining never explicitly tells the denoiser which caption tokens refer to which protein residues, leaving sparse tertiary interactions such as disulfide bonds and salt bridges under-controlled. Using the residue positions recorded in Prompteina-Data, the authors match each selected annotation back to its phrase in the generated caption via regular expressions and TF-IDF-weighted token matching, building an $N \times T$ binary alignment mask $\mathbf{M}$ where $M_{n,i} = 1$ indicates that token $i$ describes residue $n$.

After monomer pretraining, an auxiliary alignment head aggregates gated cross-attention updates across denoiser layers via learned softmax weights to form $\bar{\mathbf{h}}$, projects them with a zero-initialized matrix $\mathbf{W}_a$, and scores residue-token dot products $A_{n,i} = \langle \mathbf{W}_a \bar{\mathbf{h}}_n, \mathbf{c}^{\mathrm{t}}_i \rangle$. Because aligned pairs are sparse, supervision uses positive-upweighted binary cross-entropy with per-sample weight $w_+ = n_{\mathrm{neg}} / n_{\mathrm{pos}}$:

$$\mathcal{L}_{\mathrm{align}} = -\frac{1}{|\mathcal{V}|}\sum_{(n,i)\in\mathcal{V}}\left[w_{+} M_{n,i}\log\sigma(A_{n,i}) + (1-M_{n,i})\log\bigl(1-\sigma(A_{n,i})\bigr)\right]$$

To sharpen residue-level grounding without eroding global fold accuracy, alignment fine-tuning freezes the denoiser trunk, AdaLN layers, gates, and query/key projections, updating only the value and output projections in the last five cross-attention layers together with the text projectors and $\mathbf{W}_a$ at a small learning rate ($5.4 \times 10^{-6}$ for 10.2K steps). The alignment head is discarded at inference, adding zero sampling overhead.

### Loss & Training
- **Flow-matching objective**: During monomer and binder continual pretraining, independent timesteps $t_x, t_z \in [0, 1]$ define linear interpolants from Gaussian noise to data, and the denoiser minimizes velocity MSE $\mathcal{L}_{\mathrm{FM}} = \mathbb{E}_{t_x, t_z}[\|\mathbf{v}_\phi^x - (\mathbf{x}_1^{\mathrm{C}_\alpha} - \mathbf{x}_0^{\mathrm{C}_\alpha})\|^2 + \|\mathbf{v}_\phi^z - (\mathbf{z}_1 - \mathbf{z}_0)\|^2]$.
- **Classifier-free guidance (CFG)**: Both text embeddings are zeroed with probability $p_{\mathrm{uncond}} = 0.2$ during warmup and continual pretraining; inference runs 400 Euler-Maruyama SDE steps using $\mathbf{v}_{\mathrm{guided}} = w\mathbf{v}_{\mathrm{cond}} + (1-w)\mathbf{v}_{\mathrm{uncond}}$ (default $w = 2.0$ for monomer evaluation).
- **Optimization**: Every stage uses a 750-step linear warmup, effective batch size 128, and EMA decay 0.999, with learning rate $1.8 \times 10^{-4}$ for flow matching and $5.4 \times 10^{-6}$ for alignment fine-tuning. Final monomer and binder training consumes roughly 12,900 H100-equivalent GPU-hours (excluding ~3,700 H200 GPU-hours for caption generation).

## Key Experimental Results

### Main Results
Across 18 structural-control tasks grouped into five property families (Table 1a), Prompteina leads all text-guided and property-specific baselines on 15 of 18 tasks through a single natural-language interface. Against specialist baselines given their native structured inputs (Table 1b), Prompteina nearly matches Proteina on CATH class (96.0% vs 96.7%) while surpassing property-specific models on CATH architecture (51.1% vs 27.5%), compactness (76.7% vs 39.3%), and helix count (0.94 vs 0.87), trailing only RFdiffusion on strand and sheet counts where RFdiffusion receives per-residue secondary-structure tensors. Across 251 shared monomer test cases, Prompteina achieves 79.7% designability (scRMSD < 2 Å), far above Complexa (29.1%) and all text-guided baselines (2.4%–16.5%). On functional prompts spanning 122 protein families, Prompteina also attains the highest pLDDT-weighted ProTrek sequence and structure similarities (7.12 / 6.20 vs Pinal's 5.98 / 5.49 and BioMatrix's 3.70 / 3.20).

| Method | Fold Acc (%) | Shape Acc (%) | Secondary $\rho$ | Tertiary $\rho$ | Fold + Sec./Tert. Acc (%) / $\rho$ |
|--------|--------------|---------------|------------------|-----------------|------------------------------------|
| Prompteina | **53.1** | **62.2** | **0.82** | **0.48** | **90.2 / 0.60** |
| Chroma (text) | 10.9 | 34.2 | 0.52 | 0.35 | 33.9 / 0.33 |
| Pinal | 12.7 | 35.1 | 0.38 | 0.17 | 35.4 / 0.12 |
| BioMatrix | 9.9 | 32.7 | 0.32 | 0.18 | 31.4 / 0.15 |

For binder design, Prompteina first steers binder-target interface residue count from 8 to 30 nearly linearly across all 20 Complexa benchmark targets (Spearman $\rho = 0.994$–$1.000$, $R^2 = 0.916$–$0.996$). In agentic binder design where Claude Opus 4.6 writes 200 specifications per target for each model's supported interface (Table 3), Prompteina achieves the highest expected top-$k$ ESMFold2-Fast ipSAEmin across all three sequence conditions—generated sequence (`self`), full ProteinMPNN redesign (`MPNN`), and fixed-interface redesign (`MPNN-FI`)—outperforming every baseline on at least 13 of 20 targets and improving `self` interface confidence by ~14% over the strongest baseline (Complexa).

| Method | Agent | self ipSAEmin ($\uparrow$) | MPNN ipSAEmin ($\uparrow$) | MPNN-FI ipSAEmin ($\uparrow$) | Diversity $1-\mathrm{TM}$ ($\uparrow$) |
|--------|-------|----------------------------|----------------------------|-------------------------------|----------------------------------------|
| Prompteina | ✓ | **0.455** | **0.584** | **0.549** | 0.584 |
| Complexa | ✗ | 0.400 | 0.538 | 0.510 | 0.520 |
| BoltzGen | ✓ | 0.359 | 0.575 | 0.490 | 0.516 |
| BoltzGen | ✗ | 0.376 | 0.577 | 0.493 | 0.399 |
| RFdiffusion3 | ✓ | 0.237 | 0.559 | 0.454 | **0.587** |
| RFdiffusion3 | ✗ | 0.251 | 0.563 | 0.469 | 0.541 |

Under four-round iterative prompt optimization (50 designs per round, 200 total), Prompteina delivers the largest gains over matched-budget i.i.d. generation on the hardest 7 targets, with a top-8 ipSAEmin gain of $+0.105$ that is 57% larger than the next-best baseline BoltzGen ($+0.067$, Table 30). Finally, in a prospective 1,000-design campaign against GM2A—a therapeutic target with no previously reported de novo binders—89 expressed candidates were assayed by SPR, identifying 9 binders (including 6 sub-micromolar binders across diverse folds, a 6.7% hit rate) with the strongest binder reaching an apparent $K_D$ of 107 nM across three replicates (68.8 nM best replicate).

### Ablation Study
The table below consolidates the 20-epoch shared-parent architecture and training ablations (Table 8), the sequential alignment fine-tuning comparison after 816K monomer steps (Table 10), and the binder specification ablation (Table 4):

| Config | Metric | Note |
|--------|--------|------|
| Complete (dual path + cosine $\beta$ + uniform noise) | CATH class 92.0% / arch. 27.0% / helix $\rho$ 0.87 | full 20-epoch shared-parent model |
| Cross-attn only (w/o global AdaLN) | CATH class 86.7% / arch. 25.0% / helix $\rho$ 0.87 | drops 5.3 pp on CATH class without pooled text |
| Pooled only (w/o token cross-attention) | CATH class 68.7% / arch. 7.5% / helix $\rho$ 0.59 | severe loss in architecture and secondary-structure control |
| No $\beta$ (w/o rare-fold rebalancing) | CATH class 51.3% / arch. 22.2% / helix $\rho$ 0.87 | largest single drop (-40.7 pp), showing rebalancing is critical |
| Default noise (Beta backbone schedule) | CATH class 68.7% / arch. 18.7% / helix $\rho$ 0.88 | skewing toward clean $t \to 1$ weakens text response |
| Alignment fine-tuning (before -> after at 816K) | Disulfide $\rho$: 0.054 -> 0.294; salt bridge $\rho$: 0.566 -> 0.663 | sharpens tertiary motif control; CATH class rises to 96.0% |
| Binder spec (fold -> +shape -> +interface) | Expected top-$k$ ipSAEmin: 0.362 -> 0.364 -> 0.455 | specifying interface properties drives the main binder gain |

### Key Findings
- **Rare-fold rebalancing and token cross-attention are the primary drivers of structural controllability**: Removing $\beta$ rebalancing cuts CATH class accuracy from 92.0% to 51.3%, while removing token cross-attention collapses CATH architecture accuracy from 27.0% to 7.5%. Under matched training budgets, dual-pathway text conditioning even outperforms a dedicated hierarchical CATH-label conditioner (92.0% / 27.0% vs 66.7% / 8.5%, Table 9).
- **Text-residue alignment specifically unlocks sparse tertiary interactions**: Pure flow matching struggles to place requested disulfide counts accurately, whereas 10.2K steps of frozen-trunk alignment fine-tuning raise disulfide Spearman $\rho$ from 0.054 to 0.294 and salt-bridge $\rho$ from 0.566 to 0.663 while keeping global fold accuracy intact.
- **Specifying interface geometry and chemistry explains the agentic binder advantage**: Adding shape constraints to fold-only prompts barely moves interface confidence (0.362 -> 0.364), whereas adding interface residue count, buried surface area, and interface chemistry lifts expected top-$k$ ipSAEmin to 0.455—properties that RFdiffusion3 and BoltzGen cannot natively condition on.
- **Control generalizes across prompt wording and increases structural novelty**: Paraphrasing prompts with Claude or reversing composite property order keeps CATH class accuracy $\ge 95.0\%$ and helix-count $\rho \ge 0.912$ (Table 13), and conditioned designable structures are more novel relative to the training set than matched empty-prompt generations (mean novelty 0.230 vs 0.165, Table 15).

## Highlights & Insights
- **Moving text conditioning from inference-time guidance or sequence-only proxies to native all-atom denoising**: By adapting dual text encoders (AdaLN + cross-attention) and TokenCompose-style token grounding from text-to-image diffusion, Prompteina eliminates the need to engineer a bespoke input tensor for every new biological property.
- **Surgical alignment fine-tuning with zero inference cost**: Restricting alignment updates to the value and output projections of the last five cross-attention layers preserves the pretrained fold manifold while grounding residue-level terms, and dropping the alignment head at test time keeps sampling efficiency unchanged.
- **High-bandwidth natural language as the native interface for scientific agents**: Beyond monomer metrics, the paper demonstrates that specialist generative models become far more effective tools for LLM agents when they accept rich natural-language specifications—a design pattern directly transferable to small-molecule generation, materials discovery, and synthetic biology loops.

## Limitations & Future Work
- **Fine-grained precision still trails per-residue structured inputs on some tasks**: RFdiffusion remains stronger on strand and sheet counts due to explicit per-residue secondary-structure tensors, disulfide-count correlation (0.294) still leaves substantial headroom, and Prompteina currently generates one chain at a time up to 512 residues.
- **Synthetic caption noise and heavy compute footprint**: Roughly 10% precision loss in LLM-generated captions comes from hallucinated numerical specificity on qualitative annotations, and reproducing the full pipeline requires ~3,700 H200 GPU-hours for captioning plus ~12,900 H100 GPU-hours for training.
- **Limited wet-lab scope**: Prospective experimental validation is demonstrated on a single protein target (GM2A); extending natural-language conditioning to multi-chain symmetric assemblies, small-molecule ligand pockets, and closed-loop wet-lab feedback remains open future work.

## Related Work & Insights
- **vs Chroma (text)**: Chroma steers sampling via gradients from a separate ProCap structure captioner trained on ~45K captions, which is sensitive to guidance scale; Prompteina trains its denoiser end to end on 52.4M captions with residue alignment, vastly improving both controllability and designability (79.7% vs 2.4%).
- **vs Pinal / BioMatrix**: Both generate amino-acid sequences from text and rely on ESMFold to recover structures, limiting direct geometric and interface control; Prompteina jointly generates all-atom coordinates and sequence, leading on structural control, designability, and pLDDT-weighted functional similarity.
- **vs RFdiffusion3 / BoltzGen / Proteina**: These specialist generators achieve strong accuracy on their predefined structured inputs (hotspots, per-residue secondary structure, CATH hierarchies, or atom-level H-bond flags) but require custom representations per property; Prompteina unifies broader control in natural language and unlocks much stronger iterative gains when paired with an LLM agent.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First native text-conditioned all-atom protein structure and sequence generator, combining multiscale text-structure curation, text-residue alignment, and agentic closed-loop design.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning 18 structural tasks, 122 functional families, 20 binder targets, iterative optimization, detailed ablations, and prospective SPR wet-lab validation on GM2A.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined main narrative backed by thorough appendices covering data curation, math formulations, ablations, and experimental screening protocols.
- Value: ⭐⭐⭐⭐⭐ Establishes natural language as a practical, high-bandwidth interface between scientific LLM agents and specialist biomolecular generators, with open code, data, and weights.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] SC-Arena: A Natural Language Benchmark and Knowledge-Enhanced Evaluation for Single-Cell Reasoning](../../ICLR2026/computational_biology/sc-arena_a_natural_language_benchmark_for_single-cell_reasoning_with_knowledge-a.md)
- [\[ICLR 2027\] RAGenome: Scaling Retrieval-Based Genomic Language Models to Long Contexts](ragenome_scaling_retrieval-based_genomic_language_models_to_long_contexts.md)
- [\[ICML 2025\] Steering Protein Language Models](../../ICML2025/computational_biology/steering_protein_language_models.md)
- [\[ICCV 2025\] MolParser: End-to-end Visual Recognition of Molecule Structures in the Wild](../../ICCV2025/computational_biology/molparser_end-to-end_visual_recognition_of_molecule_structures_in_the_wild.md)
- [\[ICLR 2026\] Controlling Repetition in Protein Language Models](../../ICLR2026/computational_biology/controlling_repetition_in_protein_language_models.md)

</div>

<!-- RELATED:END -->

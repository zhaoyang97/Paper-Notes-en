---
title: >-
  [Paper Note] RAGenome: Scaling Retrieval-Based Genomic Language Models to Long Contexts
description: >-
  [ICLR 2027][Computational Biology][Genomic Language Model] RAGenome strips gap tokens from vertebrate whole-genome alignments and pairs phylogenetic budget retrieval with local/cross-attention to scale MSA-based genomic pretraining 100x to 13,312 nt, lifting gene finding MCC from 0.45 to 0.60 while keeping 0.87 AUROC on ClinVar VEP.
tags:
  - ICLR 2027
  - Computational Biology
  - Genomic Language Model
  - Retrieval-Augmented Pretraining
  - Whole-Genome Alignment
date: 2026-12-19
content_hash: 6b4a39e0e16a31e9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/ragenome_scaling_retrieval-based_genomic_language_models_to_long_contexts/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/ragenome_scaling_retrieval-based_genomic_language_models_to_long_contexts/) for clean math rendering, diagrams, and cross-venue search.

# RAGenome: Scaling Retrieval-Based Genomic Language Models to Long Contexts

**Conference**: ICLR 2027  
**arXiv**: [2610.11761](https://arxiv.org/abs/2610.11761)  
**OpenReview**: [https://openreview.net/forum?id=jIYf5Wz8b4](https://openreview.net/forum?id=jIYf5Wz8b4)  
**Code**: [https://github.com/PanosAntoniadis/RAGenome](https://github.com/PanosAntoniadis/RAGenome)  
**Area**: Computational Biology  
**Keywords**: genomic language model, retrieval-augmented pretraining, long context, whole-genome alignment, variant effect prediction  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/ragenome_scaling_retrieval-based_genomic_language_models_to_long_contexts/](https://en.papernotes.org/ICLR2027/computational_biology/ragenome_scaling_retrieval-based_genomic_language_models_to_long_contexts/)  

## TL;DR
RAGenome is the first retrieval-based genomic language model (gLM) that removes gap tokens from 100-vertebrate whole-genome alignments and combines alignment-column RoPE, phylogenetic budget sampling, and alternating local/cross-attention to scale explicit evolutionary pretraining 100x to 13,312 nt, improving BEND gene finding MCC from GPN-Star's 0.45 to 0.60 while retaining 0.87 AUROC on ClinVar pathogenic variant prioritization using only 168M parameters and 16,032 GPU hours.

## Background & Motivation
Inspired by large language models and protein language models (pLMs), genomic language models (gLMs) aim to learn general-purpose DNA representations from unlabeled genomes. Existing efforts split into two paradigms. Large-scale sequence-only gLMs such as Nucleotide Transformer (NT-MS, 2.5B parameters) and Evo2 (7B parameters trained on 9 trillion nucleotides over months on more than 2,000 GPUs) achieve long context windows, yet demand prohibitive compute and still struggle on evolution-driven tasks like pathogenic variant prioritization. Conversely, alignment-based gLMs such as GPN-MSA and GPN-Star follow AlphaFold and MSA Transformer by conditioning explicitly on multiple sequence alignments (MSAs) or whole-genome alignments (WGAs), achieving strong variant effect prediction (VEP) at a fraction of the compute.

However, current MSA-based gLMs face a fundamental scaling bottleneck. To model species depth, they process every token of the alignment matrix, including uninformative gap tokens (`-`). Analyzing the 100-vertebrate WGA used by GPN-Star, the authors find that 73% of all tokens across the full genome are gaps (and even 41% in the top 5% most conserved regions). Because compute and memory grow with both context length and species count, these models are restricted to short windows of 128–256 nucleotides and cannot capture long-range dependencies required for tasks like gene finding, where splice sites and introns span thousands of base pairs. This creates a sharp tension: sequence-only foundation models support long contexts at immense cost with weak explicit evolutionary signal, whereas MSA-based models capture strong evolutionary constraints but cannot scale to long contexts.

This paper brings retrieval-augmented pretraining from pLMs into whole-genome alignment modeling: instead of feeding a dense, gap-dominated alignment matrix verbatim, the model selectively retrieves informative homologous nucleotides and preserves alignment structure through positional and taxonomic encodings. **Core idea: strip all gap tokens from whole-genome alignments while retaining each nucleotide's original alignment column as its RoPE position, sample homologous sequences under a phylogenetically diverse token budget with hierarchical NCBI taxonomy embeddings, and train a local-plus-cross-attention Transformer via a four-stage context and coverage curriculum to unify long-range genomic understanding with explicit evolutionary modeling.**

## Method

### Overall Architecture
RAGenome takes a *Homo sapiens* query sequence of up to $L = 13,312$ nucleotides together with aligned homologous regions from a 100-vertebrate WGA (89 retrieved species after excluding the query clade). The pipeline strips gap tokens and samples species up to a fixed token budget via the phylogenetic tree, encodes each retained nucleotide with its original alignment column in RoPE and an NCBI taxonomy embedding, masks contiguous spans consistently across each clade, and processes the sequence through a 168M-parameter Transformer (12 intra-species local attention layers and 3 inter-species cross-attention layers) trained with masked language modeling (MLM) over the query species.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Human query sequence +<br/>100-vertebrate WGA"] --> B["Gap-Free WGA Retrieval &<br/>Phylogenetic Budget Sampling"]
    B --> C["Alignment-Column RoPE +<br/>Hierarchical Taxonomy Embeddings"]
    C --> D["Clade-Consistent Span Masking<br/>(3-6 nt, 15%)"]
    D --> E["Intra-Species Local +<br/>Inter-Species Cross-Attention"]
    E --> F["Four-Stage Progressive Context<br/>& Coverage Extension"]
    F --> G["Output: Masked Query MLM<br/>& Frozen Downstream Embeddings"]
```

### Key Designs

**1. Gap-Free WGA Retrieval & Phylogenetic Budget Sampling: eliminating 73% gap overhead while bounding long-context memory**

Existing MSA-based gLMs feed the full alignment matrix into the network even though distant species may align to less than 2% of the human genome and 73% of genome-wide WGA tokens are uninformative gaps. RAGenome discards every gap token `-` and concatenates only aligned nucleotides into a compact sequence. To preserve cross-species correspondence without adding an explicit alignment module, every retained nucleotide keeps its **original alignment column index** as its position in Rotary Position Embeddings (RoPE), applied consistently across both local and cross-attention layers.

Even after gap removal, keeping all 89 retrieved species grows costly at long context lengths. RAGenome therefore caps retrieval at a fixed token budget $B$ matched to GPU memory (e.g., $B = 80,000$ tokens on an H100 in the longest-context stage). Using the same phylogenetic clades as GPN-Star (excluding the query clade), each training sample shuffles clades and draws one random species per clade without replacement in repeated rounds until the token budget $B$ is reached. This round-robin sampling guarantees that every clade contributes one species before any clade contributes a second, maximizing evolutionary diversity under a strict memory cap.

**2. Hierarchical Taxonomy Embeddings: sharing evolutionary priors across related species**

Once sequences from multiple species are concatenated into a single array, the model needs to distinguish species identity and evolutionary proximity to the query. Rather than learning isolated flat species IDs, RAGenome maps each species to its 8-level NCBI taxonomic lineage (superkingdom, kingdom, phylum, class, order, family, genus, and species), learns a nominal embedding for each rank, concatenates them into a single species embedding, and adds it to every token representation of that species.

Because related species share identical sub-vectors at higher taxonomic ranks—for instance, human and mouse share embeddings from superkingdom through class and diverge only from order downward—phylogenetic structure is baked into the representation. UMAP projections in the appendix confirm that the learned taxonomy embeddings separate cleanly by class across all 100 vertebrates and by order within Mammalia.

**3. Intra-Species Local + Inter-Species Cross-Attention: scaling sequence length linearly while injecting cross-species evolutionary signals**

Full self-attention scales quadratically with sequence length and is infeasible over tens of thousands of retrieved nucleotides. RAGenome replaces standard self-attention in its 15-layer Transformer (hidden size 1,024, 16 heads, 168M parameters) with 12 **intra-species local attention** layers and 3 **inter-species cross-attention** layers placed in the middle of the network.

In each local attention layer, every species independently attends only within a sliding window $\mathcal{W}(i)=\{j:|i-j|\le w/2\}$ of size $w = 512$ over its gap-free tokens:

$$\text{LocalAttn}(h^{k})_{i}=\text{softmax}\left(\frac{q^{k}_{i}(K^{k}_{\mathcal{W}(i)})^{\top}}{\sqrt{d}}\right)V^{k}_{\mathcal{W}(i)}$$

This reduces within-species complexity to linear in sequence length while allowing the effective receptive field to grow with network depth to link distant exons, introns, and splice sites. In the middle cross-attention layers, each query-species position $i$ attends over the concatenated keys and values of all retrieved species:

$$\text{CrossAttn}(h^{0},h^{1:N})_{i}=\text{softmax}\left(\frac{q^{0}_{i}(K^{1:N})^{\top}}{\sqrt{d}}\right)V^{1:N}$$

Paired with alignment-column RoPE, query positions directly aggregate homologous conservation cues from across vertebrates, while the budget $B$ strictly bounds cross-attention memory.

**4. Four-Stage Progressive Context & Coverage Extension: stabilizing long-context pretraining from conserved to whole-genome sequences**

Training directly at $L = 13,312$ nucleotides across the entire genome increases gradient variance and exposes the model early to noisy, poorly aligned regions. RAGenome therefore extends both context length and genomic coverage across four stages, ranking sliding windows (stride $L/2$) by the 75th percentile of their PhastCons conservation scores (plus a 0.1% random sample of lower-conservation windows). Training starts with Stage 1 ($L = 1,024$, top 5% most conserved regions, $B = 24,000$), expands diversity in Stage 2 ($L = 1,024$, top 40%, $B = 24,000$), extends length in Stage 3 ($L = 4,096$, top 40%, $B = 80,000$), and finishes in Stage 4 ($L = 13,312$, full genome, $B = 80,000$). The model first learns local motifs and reliable homologous alignment patterns before scaling to full-genome gene structures.

### Loss & Training
Pretraining uses span masked language modeling over the query species (*Homo sapiens*):

$$\mathcal{L}_{\text{MLM}}=-\sum_{i\in M}\log p_{\theta}(x_{i}\mid x_{\setminus M})$$

For each sample, 15% of non-gap query positions are masked in contiguous spans of 3–6 nucleotides so the model cannot rely on trivial adjacent-base interpolation, and identical alignment positions are masked across species within the same clade. Optimization uses AdamW (learning rate $10^{-4}$, cosine schedule with 4,000 warmup steps per stage, weight decay 0.01, gradient clipping 1.0, bf16 mixed precision), effective batch sizes of 256 / 512 / 512 / 512 across Stages 1–4, and 16,032 total GPU hours (864 + 1,216 + 6,272 + 7,680).

## Key Experimental Results

### Main Results
Evaluated on BEND gene finding (9-class nucleotide classification via a 2-layer CNN on frozen embeddings, MCC) and zero-shot ClinVar variant effect prediction (log-likelihood ratio between reference and alternate alleles, AUROC):

| Model | Parameters | Max Length | MSA | ~GPU Hours | Gene Finding (MCC) | VEP (AUROC) |
|-------|------------|------------|-----|------------|--------------------|-------------|
| GPN-MSA | 86M | 128 | Yes | 20 | 0.43 | 0.90 |
| GPN-Star (V) | 200M | 128 | Yes | 1,000 | 0.45 | 0.92 |
| HyenaDNA | 7M | 1M | No | 5,376 | 0.33 | 0.51 |
| DNABERT-2 | 117M | 10,000 | No | 12,000 | 0.41 | – |
| GENA-LM | 336M | 4,500 | No | – | 0.50 | – |
| NT-MS | 2.5B | 5,994 | No | 215,000 | 0.66 | 0.57 |
| Evo2 | 7B | 1M | No | >> 1M | 0.81 | 0.80 |
| **RAGenome** | **168M** | **13,312** | **Yes** | **16,032** | **0.60** | **0.87** |

(Note: DNABERT-2 and GENA-LM are not applicable to single-nucleotide zero-shot VEP due to tokenization; GENA-LM does not report enough detail to estimate GPU hours.)

### Ablation Study
To disentangle context length from additional pretraining compute, final checkpoints from each stage are evaluated across multiple inference context lengths on BEND gene finding (Appendix Table 4):

| Train Context | Inference Context | Gene Finding (MCC) | Note |
|---------------|-------------------|--------------------|------|
| 1,024 | 1,024 | 0.47 | Stages 1–2 short-context baseline |
| 4,096 | 1,024 | 0.51 | Stage 3 checkpoint at short window |
| 4,096 | 4,096 | 0.54 | Same checkpoint at 4K window (+0.03) |
| 13,312 | 1,024 | 0.53 | Stage 4 checkpoint at short window |
| 13,312 | 4,096 | 0.57 | Same checkpoint at 4K window (+0.04) |
| 13,312 | 13,312 | 0.60 | Full long-context train & inference |

In addition, the retrieval budget ablation (Appendix A.6, varying $B$ from 0 to 80,000 at inference) shows that performance collapses at $B = 0$ (no retrieval), recovers sharply with a modest budget, saturates by $B = 40,000$ for VEP, and keeps improving slightly up to $B = 80,000$ for gene finding.

### Key Findings
- **Longer context directly drives gene finding gains without hurting VEP**: Gene finding MCC jumps sharply right after each context-extension transition (0.47 to 0.52 at 4,096 nt; 0.54 to 0.57 at 13,312 nt) and increases monotonically with inference window size at fixed checkpoints, while ClinVar VEP remains flat across all stages, showing no trade-off between long-range structure and local evolutionary conservation.
- **Stronger splice-site recognition than the 15x larger NT-MS**: Per-class confusion matrices reveal that RAGenome substantially outperforms NT-MS (2.5B) on donor and acceptor splice sites on both forward and reverse strands; NT-MS holds a higher aggregate MCC (0.66 vs. 0.60) largely because introns dominate nucleotide counts in the test set and NT-MS edges ahead on introns.
- **Best compute-to-capability balance outside Evo2's extreme regime**: Setting aside Evo2 (7B parameters, over 1M GPU hours), RAGenome is the only model in Table 1 competitive on both long-range gene finding (0.60) and evolutionary VEP (0.87), beating NT-MS by +0.30 AUROC on VEP with roughly 1/15 the parameters and 1/13 the GPU hours.

## Highlights & Insights
- **Gap removal paired with alignment-column RoPE**: Discarding the 73% gap tokens while encoding each surviving base's original WGA column directly in RoPE removes massive compute waste without requiring any extra cross-species alignment mechanism, making it a remarkably clean architectural trick.
- **Clade-balanced round-robin budget sampling**: Sampling one species per phylogenetic clade per round up to a fixed token cap $B$ strictly bounds cross-attention memory while preserving broad evolutionary coverage, a strategy readily transferable to multi-species biological sequence modeling and budget-constrained multi-document retrieval.
- **Joint conservation-and-length curriculum**: Combining sequence-length warmup with a progression from top-5% conserved windows to the full genome lets the model learn alignment reading in high-SNR regions before tackling sparse, noisy whole-genome contexts.

## Limitations & Future Work
- **Hard reliance on whole-genome alignments at inference**: As the authors note, RAGenome requires a WGA at test time and collapses when $B = 0$, preventing direct application to unaligned sequences or newly sequenced species; training with alignment dropout to support both alignment-present and alignment-free inference is an important next step.
- **Single query species and unscaled model size**: Pretraining uses only *Homo sapiens* as the query species at a single 168M scale, leaving cross-species generalization untested and leaving a gap to Evo2 (0.81 MCC) on gene finding that calls for scaling studies in model size, data, and context length.
- **Narrow downstream evaluation suite**: Experiments cover only BEND gene finding and ClinVar VEP; evaluating on broader long-range functional genomics benchmarks (e.g., enhancer-promoter regulation, chromatin accessibility, or non-coding eQTLs) would better establish general-purpose utility.

## Related Work & Insights
- **vs GPN-Star / GPN-MSA**: Both leverage the same 100-vertebrate WGA and achieve slightly higher short-range VEP (0.92 / 0.90 vs. 0.87), but retaining gap tokens restricts them to 128 nt contexts and weak gene finding (0.43–0.45); RAGenome extends context 100x to 13,312 nt and raises gene finding to 0.60.
- **vs NT-MS / Evo2**: These sequence-only models omit MSAs and rely on massive parameter counts and 215K to >1M GPU hours to learn conservation implicitly, yielding strong gene finding (0.66 / 0.81) at huge cost and poor VEP for NT-MS (0.57); RAGenome outperforms Evo2 on VEP (0.87 vs. 0.80) with orders of magnitude less compute.
- **vs E1 (retrieval-augmented protein encoders)**: RAGenome adapts E1's concatenated homologous-sequence retrieval paradigm from proteins to whole genomes, adding gap-free column RoPE, phylogenetic budget sampling, and a conservation-aware length curriculum to cope with extreme WGA gap rates and kilobase-scale sequences.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly adapts retrieval-augmented evolutionary modeling to whole genomes via gap-free alignment-column RoPE and clade-balanced budget sampling, breaking the short-context barrier of MSA gLMs.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Compares against both MSA and large sequence-only baselines with clean ablations separating context length from compute and measuring retrieval budget sensitivity, though only two downstream benchmarks are tested.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, concise exposition, well-aligned figures and equations, and candid discussion of limitations.
- Value: ⭐⭐⭐⭐☆ Offers a practical, compute-efficient blueprint for unifying explicit evolutionary modeling and long-range genomic understanding, backed by open-source code and pretrained weights.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Reverse Distillation: Consistently Scaling Protein Language Model Representations](../../ICLR2026/computational_biology/reverse_distillation_consistently_scaling_protein_language_model_representations.md)
- [\[NeurIPS 2025\] Remasking Discrete Diffusion Models with Inference-Time Scaling](../../NeurIPS2025/computational_biology/remasking_discrete_diffusion_models_with_inference-time_scaling.md)
- [\[ICLR 2027\] Designing Protein Structures from Natural Language](designing_protein_structures_from_natural_language.md)
- [\[ICLR 2026\] DriftLite: Lightweight Drift Control for Inference-Time Scaling of Diffusion Models](../../ICLR2026/computational_biology/driftlite_lightweight_drift_control_for_inference-time_scaling_of_diffusion_mode.md)
- [\[ICLR 2026\] Tokenization to Transfer: Do Genomic Foundation Models Learn Good Representations?](../../ICLR2026/computational_biology/tokenization_to_transfer_do_genomic_foundation_models_learn_good_representations.md)

</div>

<!-- RELATED:END -->

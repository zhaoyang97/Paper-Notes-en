---
title: >-
  [Paper Note] When Do Biological Reasoning Models Use Their Biological Inputs?
description: >-
  [ICLR 2027][Computational Biology][Biological Reasoning Models] A four-part diagnostic evaluation across six DNA, protein, and single-cell reasoning models showing that BioReason and BioReason-Pro barely use Evo2/ESM3 representations despite high benchmark accuracy and post-training gains.
tags:
  - ICLR 2027
  - Computational Biology
  - Biological Reasoning Models
  - Modality Utilization
  - Reasoning Faithfulness
date: 2026-12-19
content_hash: c5a47d7bb1d61911
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/when_do_biological_reasoning_models_use_their_biological_inputs/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/when_do_biological_reasoning_models_use_their_biological_inputs/) for clean math rendering, diagrams, and cross-venue search.

# When Do Biological Reasoning Models Use Their Biological Inputs?

**Conference**: ICLR 2027  
**arXiv**: [2610.00898](https://arxiv.org/abs/2610.00898)  
**OpenReview**: [https://openreview.net/forum?id=41sUHtGTDc](https://openreview.net/forum?id=41sUHtGTDc)  
**Code**: [https://github.com/mims-harvard/bio-mirage](https://github.com/mims-harvard/bio-mirage)  
**Area**: Computational Biology  
**Keywords**: biological reasoning models, modality utilization, shortcut learning, reasoning faithfulness, biological foundation models  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/when_do_biological_reasoning_models_use_their_biological_inputs/](https://en.papernotes.org/ICLR2027/computational_biology/when_do_biological_reasoning_models_use_their_biological_inputs/)  

## TL;DR
This paper introduces a four-part diagnostic suite—controlled perturbations, cross-entity evidence conflicts, linear probing, and reasoning-trace auditing—across six DNA, protein, and single-cell reasoning models, revealing that BioReason and BioReason-Pro achieve strong benchmark scores while barely using Evo2 and ESM3 representations (following text in 97.9% and 99.7% of conflicts), and that SFT/RL accuracy gains do not increase biological representation utilization.

## Background & Motivation
Biological reasoning models pair large language models with biological inputs—continuous representations from biological foundation models such as Evo2, ESM3, ESM2, Nucleotide Transformer, and Geneformer alongside biological text like KEGG pathway descriptions, InterPro annotations, GO-GPT predictions, and expression-ranked gene lists. Strong benchmark accuracy on genomic disease prediction, protein function annotation, and single-cell typing is routinely interpreted as evidence that the LLM reasons over these biological inputs. However, when accompanying text annotations already carry strong predictive cues, a model can score well via textual shortcuts while largely ignoring sequence or transcriptomic representations.

Attributing predictions to a specific biological input is substantially harder than in standard vision–language tasks because biological reasoning models often receive multiple overlapping representations of the same genome, protein, or cell at different levels of abstraction. If a continuous representation contributes little to task accuracy, headline benchmark scores cannot separate three distinct causes: redundancy with predictive text, lack of target information in the representation itself, or failure of the post-trained LLM to exploit an informative representation. Prior evaluations have centered on task accuracy, scaling, and post-training recipes, leaving input utilization and rationale faithfulness unexamined.

To resolve this gap, the authors design a systematic diagnostic evaluation spanning six representative models, post-training checkpoints, and model scales across genomics, proteomics, and single-cell transcriptomics. **Core idea: isolate whether biological reasoning models genuinely rely on each biological input via controlled perturbations and in-distribution evidence conflicts, verify information content with linear probes on projected representations, and test whether reasoning traces and auxiliary sequence supervision connect biological evidence to final predictions.**

## Method

### Overall Architecture
A biological reasoning model takes a task query $q$ and biological inputs $\mathbf{Z}=(\mathbf{Z}_{\mathrm{repr}},\mathbf{Z}_{\mathrm{text}})$—combining projected continuous foundation-model embeddings $\mathbf{Z}_{\mathrm{repr}}$ with biological text $\mathbf{Z}_{\mathrm{text}}$—to produce a prediction $\hat{y}$ and optionally a reasoning trace or rationale $\hat{R}$. Rather than proposing a new model architecture, the paper builds a structured four-stage diagnostic protocol around four research questions (RQ1–RQ4): measuring output sensitivity under targeted perturbations, testing source preference under unmodified evidence conflicts, verifying target predictability via linear probes when an input underperforms, and auditing reasoning traces plus auxiliary supervision interventions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Biological Inputs & Query<br/>Continuous Repr. + Bio Text"] --> B["Controlled Biological Input Perturbation<br/>Sequence Shuffling / DEG Removal"]
    B --> C["Cross-Entity Evidence Conflict<br/>Entity A Repr. + Entity B Text"]
    C -->|Low Repr. Contribution| D["Linear Probe Predictability Check<br/>Raw & Projected Representations"]
    C --> E["Reasoning Trace Audit & Aux. Supervision<br/>Faithfulness & Edited-Base Training"]
    D --> F["Input Utilization & Post-Training Diagnosis"]
    E --> F
```

### Key Designs

**1. Controlled Biological Input Perturbation: isolating each modality's marginal contribution**

To test whether task-relevant biological content affects predictions without altering the task specification, the authors perturb one biological input while holding the query and all remaining inputs fixed, tracking both label flip rates and performance changes. For genomic and protein models, DNA or amino-acid sequences are randomly permuted—preserving sequence length and composition while destroying variant positions and motifs—and re-encoded through Evo2, ESM3, ESM2, or Nucleotide Transformer. This is paired with structured text ablations (masking gene symbols or dropping KEGG pathways in BioReason, removing GO-GPT or InterPro annotations in BioReason-Pro, and dropping protein name and taxon in Prot2Text-V2) to expose which input channel sustains accuracy.

For single-cell models, perturbations target biologically meaningful transcriptomic signals. On Cell2Sentence-Scale (C2S-Scale), beyond shuffling gene order and resampling expressed genes, the authors identify differentially expressed genes (DEGs) per cell type via Wilcoxon rank-sum tests and delete 10% to 100% of the strongest DEGs from each cell sentence. Deleting the same number of expression-matched non-DEGs serves as a strict control that separates sentence-length effects from true marker-gene reliance. On CellWhisperer, raw counts are permuted across gene identities within each cell before re-encoding, measuring drops in $1 - \text{perplexity quantile}$.

**2. Cross-Entity Evidence Conflict: measuring source preference with in-distribution inputs**

Because sequence shuffling can push embeddings out of distribution, weak or noisy shifts under shuffling alone are not definitive proof of source preference. The authors therefore construct evidence conflicts strictly from unmodified natural entities: pairing the continuous representation of entity $A$ with biological text from entity $B$ so the two inputs support conflicting ground-truth answers, restricted to pairs where the model answers both unmodified entities correctly.

In BioReason, Evo2 embeddings of genome $A$ are paired with pathway and gene text from genome $B$ (1,216 conflicts). In BioReason-Pro, pairs of same-organism proteins sharing an InterPro family but differing in enzyme activity, organelle targeting, or DNA binding (378 conflicts) are combined with a stricter `GO NOT` benchmark (106 conflicts from 53 pairs) where the negative protein carries an experimental `NOT` qualifier, ruling out missing-annotation artifacts. Analogous conflicts pair ESM2 embeddings against conflicting protein names in Prot2Text-V2 (1,264 conflicts), cell sentences against conflicting Cell Ontology descriptions in C2S-Scale (1,152 cells), and CellWhisperer embeddings against another cell's top-1,000 gene list (660 conflicts).

**3. Linear Probe Predictability Check: separating uninformative inputs from underutilized ones**

Low contribution from a foundation model representation could reflect either an uninformative encoder/projector or an LLM that ignores available signal. To separate these two hypotheses, the authors train L2-regularized logistic regression probes on both the raw foundation model states (Evo2 `blocks.20.mlp.l3` and ESM3 layer 37) and the exact projected representations fed into the LLM ($\mathbf{Z}_{\mathrm{Evo2}}$ and $\mathbf{Z}_{\mathrm{ESM3}}$), comparing them against text-only baselines and the reasoning models themselves.

Crucially, probing is conducted on subsets where text alone cannot determine the target. For BioReason, the authors isolate 165 genome-dependent queries (identical prompt text mapping to different genomes and disease labels) and run 5-fold cross-validation grouped by genome. For BioReason-Pro, probes are trained on 540 proteins across 140 InterPro families with 5-fold cross-validation grouped by family and evaluated by mean per-family AUROC. High probe accuracy on projected embeddings confirms that task-relevant information survives projection yet remains underutilized by the reasoning model.

**4. Reasoning Trace Audit & Auxiliary Supervision: testing faithfulness and training interventions**

Even fluent biological reasoning traces may fabricate input details or contradict final predictions. The authors audit traces across three models: in BioReason, deterministic matching extracts claimed nucleotide substitutions across 145 held-out queries (111 single-base substitutions) under intact and shuffled DNA; in BioReason-Pro, EMBL-EBI `interpro2go` mapping identifies 53 conflict pairs where entity $B$'s InterPro accession implies a property absent in $A$, checking whether the trace describes $B$'s function before omitting it from the final GO set; in C2S-Scale 27B, prompted rationales on 2,000 cells are scored by ribosomal gene share, annotation shift when rationales are requested, and first-$k$ DEG precision:

$$\mathrm{Prec}@k = \frac{\sum_{c}|G_k \cap D_t \cap S|}{\sum_{c}|G_k|}$$

where $S$ is the cell sentence gene set, $D_t$ is the DEG set for annotated type $t$, and $G_k$ is the set of first $k$ unique genes mentioned in the rationale.

Finally, to test whether explicit supervision forces BioReason to read Evo2 embeddings, the authors fine-tune Qwen3-4B with LoRA on a concise auxiliary target—`Edit at i: ref X -> var Y (class)` followed by the disease label—using 5x cross-entropy weighting after the edit marker across 257-bp and 2,048-bp windows. Evaluating intact DNA, shuffled DNA, cross-query sequence swaps, and seen versus unseen genomes tests whether heightened sequence sensitivity transfers to disease prediction and generalizes beyond memorized genomes.

## Key Experimental Results

### Main Results

Table 1 summarizes RQ1 perturbation sensitivity, evidence-conflict preference, and linear probe verification across all six models (RL checkpoints for BioReason and BioReason-Pro; 27B for C2S-Scale):

| Model | Modality | Intact Performance | Perturbed Bio-Input Performance | Evidence Conflict Preference | Linear Probe Verification (Low-Contribution Repr.) |
|-------|----------|--------------------|---------------------------------|------------------------------|----------------------------------------------------|
| BioReason (RL) | DNA | 0.847 (Acc) | 0.847 (shuffled DNA; 7.0% flips) | 97.9% follows gene/pathway text | Genome-dependent: Evo2 0.736 / proj. 0.735 > text 0.708 |
| ChatNT | DNA | 0.988 / 0.987 / 0.971 | 0.502 / 0.502 / 0.577 (shuffled DNA) | N/A (no conflicting bio text) | — |
| BioReason-Pro (RL) | Protein | 0.855 ($F_{\max}$) | 0.856 (shuffled seq.; holdout 0.685→0.682) | 99.7% follows GO-GPT (98.1% on GO NOT) | 3-property AUROC: proj. 0.713/0.921/0.898 vs model 0.729/0.890/0.736 |
| Prot2Text-V2 | Protein | Native baseline | -0.177 BERTScore F1 (no name/taxon + shuffle) | 97.0% follows ESM2 sequence | — |
| C2S-Scale (27B) | Single-cell | 0.446 (Acc) | 0.351 (shuffled) / 0.406 (resampled) / 0.127 (0% DEGs) | 93.7% follows gene sentence | — |
| CellWhisperer | Single-cell | 0.98 (immune1) / 0.84 (lung) | 0.53 (immune1) / 0.25 (lung) ($1-\text{ppl}$ quantile) | 96.1% follows transcriptome repr. | — |

Table 2 summarizes RQ2 comparisons across post-training stages (SFT vs. RL) and model scale (2B vs. 27B):

| Model & Checkpoint | Metric | Intact | Perturbed Bio-Input | Bio-Input Contribution ($\Delta$) | Takeaway |
|--------------------|--------|--------|---------------------|-----------------------------------|----------|
| BioReason SFT | Acc | 0.823 | 0.814 (shuffled DNA) | +0.009 | RL raises accuracy without raising Evo2 contribution; consistent across 42 sweep checkpoints |
| BioReason RL | Acc | 0.847 | 0.847 (shuffled DNA) | -0.001 | Same as above |
| BioReason-Pro SFT | $F_{\max}$ | 0.829 | 0.833 (shuffled seq.) | -0.004 | RL improves $F_{\max}$ with negligible ESM3 contribution |
| BioReason-Pro RL | $F_{\max}$ | 0.855 | 0.856 (shuffled seq.) | -0.001 | Same as above |
| C2S-Scale 2B | Acc | 0.366 | 0.140 (100% DEG del.) vs 0.363 (matched non-DEG) | +0.223 (DEG-specific gap) | Scaling 2B→27B increases both accuracy and DEG contribution |
| C2S-Scale 27B | Acc | 0.446 | 0.127 (100% DEG del.) vs 0.446 (matched non-DEG) | +0.319 (DEG-specific gap) | Larger DEG effect across all five atlases |

### Ablation Study

Table 3 reports RQ4 auxiliary edited-base supervision on BioReason (Qwen3-4B, 145 held-out queries, 3-seed mean) alongside generalization across seen (218) vs. unseen (72) genomes in the pooled validation and held-out sets:

| Config (Target & Window) | Disease Acc (Intact / $\Delta$ vs. Shuffled) | Edited Base Pair Acc (Intact / $\Delta$ vs. Shuffled) | Conflict: Donor's Pair | Seen Genomes Base Acc | Unseen Genomes Base Acc |
|--------------------------|----------------------------------------------|-------------------------------------------------------|------------------------|-----------------------|-------------------------|
| No auxiliary (2,048 bp) | 0.901 / +0.002 | 0.080 / +0.005 | 0.071 | 0.083 | 0.042 |
| Auxiliary (257 bp) | 0.970 / +0.021 | 0.671 / +0.549 | 0.467 | 0.691 | 0.148 |
| Auxiliary (2,048 bp) | 0.984 / +0.028 | 0.531 / +0.432 | 0.361 | 0.606 | 0.106 |
| Text-only / Majority ref. | 0.917 / — | 0.103 / — | — | 0.101 (always T>C) | 0.111 (always T>C) |

### Key Findings
- **Training-time predictive text availability separates the six models**: The two models insensitive to sequence shuffling (BioReason and BioReason-Pro) always receive answer-predictive text during training with no dropout (a simple gene-to-disease majority lookup on BioReason train already scores 0.932 on test). In contrast, the four models that actively use biological inputs either lack predictive auxiliary text (ChatNT, CellWhisperer, C2S-Scale) or apply 0.8 independent dropout to protein name and taxon during training (Prot2Text-V2).
- **Reasoning traces are frequently unfaithful to both inputs and outputs**: BioReason RL states the correct base substitution on only 7.2% of 111 held-out single-base mutations (SFT: 3.6%), outputting `T>C` on all 145 responses even after DNA shuffling. Under InterPro evidence conflicts, BioReason-Pro cites $B$'s InterPro accession in 53/53 traces and describes $B$'s implied property in non-verbatim terms in 23/53 traces, yet omits that GO term from all 53 final predictions.
- **C2S-Scale 27B rationales dilute marker enrichment with ribosomal genes**: Although DEGs strongly drive annotation accuracy, prompted rationales average 63.4–67.8 genes with 62.6%–84.7% ribosomal protein genes, yielding 10.6% overall DEG precision (below the 16.2% random draw). Enrichment appears only in the first five mentions (35.2% vs. 19.9% random on correct calls), and simply requesting a rationale alters resolved cell types for 18.2% of cells and lowers pooled accuracy from 0.45 to 0.41.
- **Auxiliary sequence supervision yields brittle memorization rather than task transfer**: Supervising edited bases makes 257-bp base-pair accuracy drop by 0.549 under DNA shuffling, yet disease accuracy drops by only 0.021. Worse, base-pair accuracy is concentrated in seen genomes (0.691) and collapses to 0.148 on unseen genomes (0.106 for 2,048 bp), near the 0.111 majority-class baseline.

## Highlights & Insights
- **Linear probes close the causal loop between representation quality and model usage**: By probing both raw encoder states and post-projector embeddings on text-controlled subsets, the paper rules out encoder failure and pins underutilization directly on how the multimodal LLM is post-trained.
- **In-distribution evidence conflicts with `GO NOT` controls eliminate OOD and annotation-gap critiques**: Pairing real entities—and verifying protein conflicts with experimental `NOT` qualifiers—establishes modality preference without relying solely on synthetic sequence shuffling.
- **Directly transferable auditing blueprint for scientific multimodal LLMs**: The perturbation–conflict–probe–trace protocol transfers cleanly to molecule–LLM, pathology–VLM, and materials models, highlighting modality dropout and counterfactual-consistency RL rewards as concrete remedies against textual shortcuts.

## Limitations & Future Work
- **Scope limited to six models and specific benchmarks**: The empirical findings are tied to six released architectures and their primary tasks, and may not generalize automatically to other fusion mechanisms, scales, or biological modalities such as 3D structure coordinates or spatial transcriptomics.
- **Observational comparison of training prompts**: The link between training-time text dropout and biological input reliance is observed across distinct models and tasks rather than isolated via controlled retraining of the same architecture.
- **No verified post-training fix yet**: Auxiliary edited-base supervision fails to generalize to unseen genomes or transfer meaningfully to disease prediction. Future work should test RL objectives that explicitly reward accurate prediction shifts under biological input changes alongside final-answer accuracy.

## Related Work & Insights
- **vs Multimodal Prior & Shortcut Audits (Agrawal et al., 2018; Hessel & Lee, 2020; Asadi et al., 2026)**: Prior VLM studies showed that language priors can mask weak visual grounding; this paper extends that paradigm to biological reasoning models where multiple overlapping biological representations coexist, adding domain-specific DEG, InterPro/GO-hierarchy, and variant-level diagnostics.
- **vs Biological Post-Training Studies (Fallahpour et al., 2025/2026; Fesser et al., 2026)**: Earlier work focused on how SFT and GRPO improve biological benchmark accuracy; by auditing the exact released checkpoints and 42 sweep runs, this study demonstrates that post-training accuracy gains can leave biological foundation model utilization completely stagnant.
- **vs Chain-of-Thought Faithfulness (Turpin et al., 2023; Jacovi & Goldberg, 2020)**: Extending general-domain CoT faithfulness work into biology, this paper provides quantitative evidence of hallucinated nucleotide edits, ignored domain-level rationales, and ribosomal-gene flooding in biological explanations.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic cross-modality audit of input utilization and reasoning faithfulness across DNA, protein, and single-cell reasoning models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning six models, 42 post-training checkpoints, in-distribution conflicts, linear probes, and auxiliary supervision.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear RQ-driven organization, crisp contrasts across modalities, and transparent experimental details in the appendices.
- Value: ⭐⭐⭐⭐⭐ Exposes a critical blind spot in biological multimodal benchmarking and sets a concrete standard for evaluating and training grounded scientific reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] CellDuality: Unlocking Biological Reasoning in LLMs with Self-Supervised RLVR](../../ICLR2026/computational_biology/cellduality_unlocking_biological_reasoning_in_llms_with_self-supervised_rlvr.md)
- [\[AAAI 2026\] Investigating Data Pruning for Pretraining Biological Foundation Models at Scale](../../AAAI2026/computational_biology/investigating_data_pruning_for_pretraining_biological_foundation_models_at_scale.md)
- [\[ICLR 2026\] Controllable Sequence Editing for Biological and Clinical Trajectories](../../ICLR2026/computational_biology/controllable_sequence_editing_for_biological_and_clinical_trajectories.md)
- [\[ICLR 2027\] RAGenome: Scaling Retrieval-Based Genomic Language Models to Long Contexts](ragenome_scaling_retrieval-based_genomic_language_models_to_long_contexts.md)
- [\[ICLR 2026\] VCWorld: A Biological World Model for Virtual Cell Simulation](../../ICLR2026/computational_biology/vcworld_a_biological_world_model_for_virtual_cell_simulation.md)

</div>

<!-- RELATED:END -->

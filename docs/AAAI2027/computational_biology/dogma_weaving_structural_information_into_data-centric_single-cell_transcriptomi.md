---
title: >-
  [Paper Note] DOGMA: Weaving Structural Information into Data-centric Single-cell Transcriptomics Analysis
description: >-
  [AAAI 2027][Computational Biology][Single-cell Transcriptomics] DOGMA organizes existing expression profiles into reusable directed cell graphs and improves zero-shot grouping on three benchmarks.
tags:
  - AAAI 2027
  - Computational Biology
  - Single-cell Transcriptomics
  - Cell Graphs
  - Zero-shot Grouping
content_hash: cd3e1bbc3d3b9186
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/computational_biology/dogma_weaving_structural_information_into_data-centric_single-cell_transcriptomi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/computational_biology/dogma_weaving_structural_information_into_data-centric_single-cell_transcriptomi/) for clean math rendering, diagrams, and cross-venue search.

# DOGMA: Weaving Structural Information into Data-centric Single-cell Transcriptomics Analysis

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2602.01839](https://arxiv.org/abs/2602.01839)  
**Code**: [https://github.com/starrynight517/DOGMA](https://github.com/starrynight517/DOGMA)  
**Area**: Computational Biology  
**Keywords**: single-cell transcriptomics, cell graphs, Gene Ontology, zero-shot grouping, posterior uncertainty  
**Web**: [https://en.papernotes.org/AAAI2027/computational_biology/dogma_weaving_structural_information_into_data-centric_single-cell_transcriptomi/](https://en.papernotes.org/AAAI2027/computational_biology/dogma_weaving_structural_information_into_data-centric_single-cell_transcriptomi/)  

This note draws on the main text and appendix of arXiv:2602.01839v3. That version is headed *DOGMA: Weaving Graph Topology into Data-centric Single-cell Transcriptomics Analysis*; this page retains the catalog title.

## TL;DR

DOGMA combines existing single-cell expression profiles with biological priors that serve distinct roles in a reusable directed cell graph, attaining the highest zero-shot grouping ARI point estimate on all three benchmarks and beating the strongest Brain baseline by 31.22 percentage points.

## Background & Motivation

A single-cell RNA sequencing (scRNA-seq) expression matrix stores each cell in a separate row. This format lets models such as scGPT extract representations from individual profiles, but it does not explicitly identify which cells should provide context for one another. When profiles are sparse or technical differences between batches are large, a model must both interpret the current cell and recover intercellular relationships from noisy observations. Building a nearest-neighbor graph directly in expression space is one option, but local distances can shift with the batch. Representing both cells and genes as nodes can instead make broadly expressed genes into hubs that connect otherwise distinct cells.

Functional annotations and cell-type hierarchies can complement expression, but they answer different questions. Gene Ontology describes the functions associated with a profile, Cell Ontology describes semantic proximity between known labels, and species divergence time provides only coarse compatibility. Folding them into one distance makes it harder to audit the evidence behind an edge and can turn missing annotations into apparent evidence against a connection. **Core Idea: separate functional representations from candidate edges, calibrate edge evidence by source, and freeze the resulting graph for multiple downstream tasks.**

## Method

### Overall Architecture

DOGMA takes an expression matrix, non-target domain metadata, and the available priors. Knowledge-Enhanced Node Features preserve expression and functional views. Multi-Source Candidate Topology establishes which pairs are eligible as neighbors. Reliability-Weighted Posterior Fusion assigns source-specific weights, sparsifies the graph, and exports it as a frozen artifact.
Visible cell-type labels from training references feed the restricted ontology step and, where applicable, downstream supervision. Validation and test profiles may inform graph construction, but their type labels do not determine edges or weights.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Expression matrix and domains"] --> B["Knowledge-Enhanced<br/>Node Features"]
    B -->|PCA geometry| C["Multi-Source<br/>Candidate Topology"]
    R["Training reference labels"] -.->|Ontology for reference pairs only| C
    C --> D["Reliability-Weighted<br/>Posterior Fusion"]
    D --> E["Frozen cell graph"]
    B -->|PCA and GO attributes| E
    E --> F["Annotation, grouping, clustering"]
```

### Key Designs

**1. Knowledge-Enhanced Node Features: keep functional annotations on the attribute side**

After library-size normalization and a log transform, the paper represents expression variation with 100 principal component analysis (PCA) coordinates. A separate branch selects highly variable genes by species and maps them to Gene Ontology (GO). Each selected term is represented by the mean expression of its associated genes. Standardization yields a 200-dimensional functional block, which is concatenated with PCA to form 300-dimensional node attributes.

Within-domain expression neighbors are retrieved in PCA coordinates alone, without the GO block. Functional annotations can therefore enrich downstream representations without changing the expression distance used to retrieve candidates. Cross-domain retrieval uses a separate shared-gene space rather than directly comparing species-specific GO coordinates.

**2. Multi-Source Candidate Topology: separate eligibility from reliability**

DOGMA forms each cell's candidate set from the union of within-domain expression neighbors, cross-domain neighbors in shared-gene space, and Cell Ontology neighbors subject to label visibility. Within-domain scoring considers cosine similarity and neighbor rank. Cross-domain alignment jointly standardizes the shared genes of two domains, applies PCA, and retrieves matches in both directions. Reciprocal matches receive higher reliability, but one-way matches can remain. Cross-domain budget annotations distinguish preferred core edges from other eligible bridge edges, which are passed to posterior reweighting rather than discarded outright.

Cell Ontology (CL) compatibility is measured by undirected shortest-path distance. An ontology candidate can be proposed, or ontology evidence attached to an existing candidate, only if both endpoints are label-visible training references in the same domain. Divergence time supplies symmetric compatibility for existing cross-species candidates. Where available, weak pseudotime supplies a directional cue for existing candidates only; it is derived from expression, not physical time. Missing evidence channels are omitted from fusion.

**3. Reliability-Weighted Posterior Fusion: estimate directed weights on fixed candidates**

Different sources provide similarity scores $s_{ij}^{(q)}$, but equal scores need not be equally reliable. DOGMA draws channel reliability $\rho_{ij}^{(q,\ell)}$ from a Beta distribution and uses it as an exponent so that low reliability makes an evidence score less discriminative. It mixes in the neutral value $1/2$ with outlier prior $\epsilon_q$ and normalizes over each source cell's candidate set $Q_i$ (Appendix C.4, Eq. 16):

$$
P_{ij}^{(\ell)}=\operatorname{softmax}_{j\in Q_i}\!\left(T^{-1}\sum_{q\in A_{ij}}\log\!\left[(1-\epsilon_q)(s_{ij}^{(q)})^{\rho_{ij}^{(q,\ell)}}+\epsilon_q/2\right]\right).
$$

Here $A_{ij}$ contains the evidence channels available for that candidate. By default, the method adds the log contributions rather than averaging the raw scores. It uses 96 draws and a temperature of 0.7. Edges are sorted by mean weight, and the shortest prefix covering 99.5% of posterior mass is retained, with a configured minimum out-degree of 3. It renormalizes each retained draw and exports the mean and the 5th and 95th percentiles. The reverse edge is estimated from a separate row, so even symmetric priors need not produce symmetric weights. The interval reflects reliability uncertainty conditional on fixed candidate support; it does not assign probabilities to pairs outside that support.

### A Worked Example

Consider a test cell with no visible type label. It finds a neighbor in its own domain's PCA space and a one-way match in another domain's shared-gene space. Both pairs can enter the candidate set, but the test cell cannot receive CL evidence even if it happens to belong to a known type. If the cross-domain match is also cross-species, divergence time can modulate compatibility without determining direction. Both candidates compete against any other candidates in the test cell's outgoing row, independently of whether either reverse edge exists.

### Loss & Training

Graph construction is not an optimization variable of the downstream loss. A supervised readout can use a two-layer graph convolutional network (GCN) or weighted GraphSAGE over the frozen graph. The main-table zero-shot readout instead initializes class scores from same-domain seen training neighbors, diffuses them over the frozen graph with locked hyperparameters, and takes the index of the largest component as the group ID. Direct clustering takes the maximum of the two directed weights to form an undirected graph and applies weighted Leiden, with no neural training for that readout.

## Key Experimental Results

### Main Results

Brain covers one organ across species, Human covers multiple human organs, and Multi spans both species and organs. Each contains 10,000 cells. The paper uses an approximately 50% / 20% / 30% stratified training, validation, and test split. Strict zero-shot evaluation holds out 40% of cell types and draws supervision only from seen-type training cells. Diffusion hyperparameters are selected on validation grouping; this does not mean target-domain inputs are absent from the test graph.

The table selects point estimates and 95% confidence-interval half-widths from the paper's Table 1 (0–100 scale); gains are computed from the point estimates. The adjusted Rand index (ARI) measures agreement between partitions after correcting for chance, not whether the model can name unseen types. Methods retain their own readouts, so the gaps cannot be attributed to graph structure alone.

| Dataset | Metric | DOGMA | Strongest baseline | Gain (pp) |
|---|---|---:|---|---:|
| Brain | Cell-type accuracy | 95.92 ± 0.18 | KNN 95.81 ± 0.13 | +0.11 |
| Human | Cell-type accuracy | 87.01 ± 0.07 | scGPT 86.79 ± 0.05 | +0.22 |
| Multi | Cell-type accuracy | 89.96 ± 0.13 | KNN 89.79 ± 0.15 | +0.17 |
| Brain | Zero-shot ARI | 72.66 ± 4.36 | SATURN 41.44 ± 2.05 | +31.22 |
| Human | Zero-shot ARI | 64.50 ± 2.42 | scPriorGraph 60.46 ± 1.65 | +4.04 |
| Multi | Zero-shot ARI | 78.86 ± 2.19 | scPriorGraph 61.81 ± 0.51 | +17.05 |
| Brain | Clustering ARI | 87.74 ± 0.44 | KNN 67.02 ± 0.42 | +20.72 |
| Human | Clustering ARI | 58.20 ± 0.23 | scMoGNN 56.48 ± 2.62 | +1.72 |
| Multi | Clustering ARI | 72.96 ± 0.15 | scMoGNN 69.29 ± 1.93 | +3.67 |

### Ablation Study

The paper's Table 4 fixes candidate support, sets one channel's scores to 0.5 or permutes them within the audited stratum, and reruns posterior fusion. The former tests loss of information; the latter preserves the score distribution while breaking the correspondence between cell pairs and scores. GO is a node attribute, not an edge-evidence channel in this ablation.

| Dataset | Channel | Full clustering ARI | Neutralized delta (pp) | Permuted delta (pp) |
|---|---|---:|---:|---:|
| Brain | Divergence time | 87.74 | +1.07 | +0.60 |
| Human | Within-domain expression | 58.20 | −1.00 | −0.50 |
| Human | Cell Ontology | 58.20 | −0.99 | −0.53 |
| Multi | Within-domain expression | 72.96 | −2.13 | −1.01 |
| Multi | Divergence time | 72.96 | −5.40 | −6.83 |
| Multi | Weak pseudotime | 72.96 | −1.44 | −1.48 |

### Key Findings

- Brain leads by 31.22 percentage points in main-table zero-shot ARI, but with identical features and matched shallow GNN readouts, the DOGMA graph trails KNN by 6.17 and 7.14 percentage points, respectively (Table 3). The main-table advantage does not carry over to every readout.
- Divergence time matters more for Multi edge weights, and misassigned scores hurt more than neutralization. This does not contradict Figure 3: its progressive masking audit uses embeddings trained with seen-type supervision, starts at 88.24, and ranges from 87.86 to 88.64 across masking levels up to 80%. Those scores are not comparable to the direct clustering baseline in Table 4.
- In Table 2, the strongest baseline with a prior adapter is scGPT+GO at 52.58 mean zero-shot ARI, versus 72.01 for DOGMA. This is a prior-access control with native readouts, not a causal decomposition under a common readout.
- The 0.601 ms and 90.2 MiB figures refer to a prepared forward pass on 10,000 cells and exclude graph construction. A separate end-to-end measurement for construction and first prediction at that size takes 276.0 s (Appendix F, Tables 14–15). The speed benefit depends on reusing the graph.

## Highlights & Insights

- Functional annotations enrich nodes without driving within-domain neighbor retrieval. This separation makes it possible to ask whether representations improved or topology improved; the controlled reuse experiment in Table 3 is better suited to the latter question than the main table.
- Normalizing each direction separately makes a directed weight interpretable without assuming that one cell type appeared before another. Pseudotime adds only a limited directional cue where supported pairs have coverage.
- The exported intervals can flag message-passing relations that are sensitive to reliability settings. On fixed candidate support, Appendix C.6 reports comparable zero-shot ARI for Monte Carlo and deterministic fusion. The distinct output of sampling is an interval, not a demonstrated grouping gain.

## Limitations & Future Work

- Prior coverage and accuracy vary, and species divergence time is only a coarse compatibility signal. Static expression snapshots and limited weak pseudotime do not establish true cell transitions, causal relationships, or physical velocity.
- Because candidate support is fixed, the intervals do not capture all the uncertainty from limited shared-gene coverage or missed neighbors. Repeating offline evaluations across candidate sets could separate candidate stability from weight stability.
- Strict zero-shot here means label-strict transductive grouping, not inductive annotation of a wholly unseen cohort. Main-table sampling stratified by type need not match deployment prevalence. A stronger test would use an external cohort withheld from graph construction and tuning and report construction costs separately.

## Related Work & Insights

- **vs MNN**: MNN centers cross-batch matching on reciprocal neighbors. DOGMA instead uses reciprocity as a reliability cue and retains one-way matches so that the posterior can determine their relative weight.
- **vs SATURN**: SATURN primarily aligns species in representation space, whereas DOGMA produces a cell graph that can be frozen. The former provides a cross-species embedding baseline; the latter supports topology comparisons with fixed node attributes.
- **vs scPriorGraph**: Both build graphs with biological knowledge. DOGMA separates GO node attributes, CL reference edges, and divergence-time compatibility, and attaches intervals to edge weights on fixed support.

## Rating

- Novelty: 4/5. The contribution combines role-specific priors with conditional edge-weight uncertainty; neither nearest-neighbor graphs nor Beta sampling is novel in isolation.
- Experimental Thoroughness: 4/5. The main table, controlled readouts, perturbations, and resource measurements complement each other, but external-cohort and stricter inductive evaluations are lacking.
- Writing Quality: 4/5. The main text and appendix explain construction and evaluation together, although direct clustering, embedding clustering, and timing scopes require careful distinction.
- Value: 4/5. For repeated annotation and grouping on an existing expression dataset, a frozen graph provides a reusable, auditable intermediate artifact.

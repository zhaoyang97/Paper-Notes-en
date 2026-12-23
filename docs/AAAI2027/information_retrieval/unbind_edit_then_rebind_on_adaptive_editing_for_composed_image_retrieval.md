---
title: >-
  [Paper Note] Unbind, Edit, Then Rebind: On Adaptive Editing for Composed Image Retrieval
description: >-
  [AAAI 2027][Others][Composed Image Retrieval] REBIND applies selective edits in a latent component space and returns to a holistic space for retrieval, improving aggregate recall over the reported baselines on Fashion-IQ and CIRR.
tags:
  - AAAI 2027
  - Others
  - Composed Image Retrieval
  - Partial Optimal Transport
  - Invertible Mapping
content_hash: 9f515f84c51e9ce1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/information_retrieval/unbind_edit_then_rebind_on_adaptive_editing_for_composed_image_retrieval/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/information_retrieval/unbind_edit_then_rebind_on_adaptive_editing_for_composed_image_retrieval/) for clean math rendering, diagrams, and cross-venue search.

# Unbind, Edit, Then Rebind: On Adaptive Editing for Composed Image Retrieval

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.08640](https://arxiv.org/abs/2612.08640)  
**Code**: [https://github.com/9rz9rz/AAAI27-REBIND](https://github.com/9rz9rz/AAAI27-REBIND)  
**Area**: Information Retrieval & RAG  
**Keywords**: composed image retrieval, partial optimal transport, invertible mapping, adaptive editing  
**Web**: [https://en.papernotes.org/AAAI2027/information_retrieval/unbind_edit_then_rebind_on_adaptive_editing_for_composed_image_retrieval/](https://en.papernotes.org/AAAI2027/information_retrieval/unbind_edit_then_rebind_on_adaptive_editing_for_composed_image_retrieval/)  

## TL;DR

REBIND decomposes a holistic reference-image vector into latent components, edits them selectively using text, and recombines them for retrieval, reporting higher aggregate recall scores than the listed baselines on Fashion-IQ and CIRR.

## Background & Motivation

Composed image retrieval (CIR) starts with a reference image and a relative modification instruction, and looks for the target in an existing gallery. A user might ask for a different cut without asking for a different color. Methods such as CoPE and HUG model the composed query holistically, preserving context but providing no explicit path for carrying over unchanged information. Training only identifies the target image, so it remains up to the model to infer which information the text should change.

Using component matching for retrieval creates the opposite problem: local agreement does not necessarily mean a candidate meets the overall intent. A color and a shape might both match without belonging to the correct object. Component-level search also requires storing multiple representations per candidate and comparing them. The training triplets already offer a clue about what to keep: some components of the reference and target have low-cost correspondences, while others are better left unmatched.

**Core Idea**: Infer what to preserve from training image pairs, apply text-guided edits in component space, and return to the holistic visual space to rank the gallery.

## Method

### Overall Architecture

The reference image is encoded and split into latent components by Invertible Unbinding; the encoded text conditions Adaptive Component Editing. Holistic Rebinding returns the edited query to the visual encoder's representation space, so inference outputs candidate images ranked by similarity rather than newly generated pixels. Only training uses target components for Partial Transport Matching and constrains rebound representations with Swap Consistency.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    R["Reference image features"] --> U["Invertible Unbinding"]
    U --> E["Adaptive Component Editing"]
    U -.-> P["Partial Transport Matching"]
    G["Target components<br/>Training only"] -.-> P
    P -.->|Training only| E
    T["Modification text features"] --> E
    E --> B["Holistic Rebinding<br/>and Swap Consistency"]
    B --> O["Gallery ranking"]
    C["Candidate image features"] --> O
    P -.->|Training only: soft target mask| B
    G -.->|Training only| B
```

### Key Designs

**1. Invertible Unbinding: turn a holistic representation into editable components**

The Invertible Component Mapper (ICM) splits a $D$-dimensional visual vector into $N$ equal-length blocks, each with its own learnable matrix. Subtracting the transpose of each parameter matrix produces a skew-symmetric matrix $A$, which is then passed through the Cayley transform:

$$
Q=(I-A)(I+A)^{-1}.
$$

Unbinding right-multiplies each block by its corresponding $Q$. Theorem 1 guarantees orthogonality, so the inverse simply right-multiplies by the transposes and concatenates the blocks, without needing a reconstruction loss to approximate the inverse. A within-block rotation cannot freely redistribute channels between blocks and does not guarantee that each block is a nameable attribute. Invertibility guarantees a lossless round trip for unedited representations; downstream training determines how the components are used for editing.

**2. Partial Transport Matching: leave components unmatched when needed**

At training time, ICM also unbinds the target image. Each reference–target component pair receives a cost of one minus cosine similarity. Partial optimal transport (POT) allocates only a total mass of $\rho$, caps each row and column at its uniform marginal capacity, and uses entropy regularization to obtain a soft match. Full OT must allocate all the mass; POT can concentrate it at low-cost entries and leave mass unassigned for components that may have been replaced. Unlike bipartite matching, a row or column can have nonzero mass at multiple entries.

Given the transport plan $\pi^\star$, the reference preservation labels are row sums multiplied by $N$, and the target labels are column sums multiplied by $N$. This normalizes by each component's uniform capacity. The authors solve for the plan with Sinkhorn and gradient tracking disabled, so the current image pair supplies the labels without back-propagation through this branch. Those row sums cannot serve directly as inference masks, because the target image is unknown at test time.

**3. Adaptive Component Editing: learn to predict preservation without a paired target**

A lightweight mask predictor uses cross-attention from reference components to the text features to estimate each preservation probability $a_i$. Binary cross-entropy supervises the predictions with the reference-side POT soft labels. At test time, the predictor can therefore estimate what to preserve from just the reference and text. A separate cross-attention editor processes the reference components scaled by the complementary weights:

$$
\hat Z_q^i=a_i\odot Z_r^i+\operatorname{Edit}[(1-a_i)\odot Z_r^i,F_m].
$$

The first term carries forward existing information and the second produces a text-conditioned edit. This is a soft allocation rather than a hard assignment of each block to “change” or “keep.” The complementary weight scales the editor's input, not its output.

**4. Holistic Rebinding and Swap Consistency: edit components, compare whole images**

The model maps the edited components back into the holistic visual space and ranks candidates there. The main retrieval loss compares the rebound query and the holistic target features; adding the preserved and active parts of the target recovers the unbound target representation exactly. Ordinary retrieval therefore needs neither a per-candidate transport plan nor component-by-component matching against each candidate.

The Semantic Consistency Loss (SCL) exchanges preserved portions before rebinding: one side combines the preserved reference portion with the active target portion, and the other combines the preserved target portion with the edited active reference portion. If the preserved portions represent shared information, the two should still align after the swap. Constraining them in holistic space checks whether the swap disrupts whole-image semantics. This is training supervision, not a reranking step at inference time.

### A Worked Example

Consider the dress illustration in Figure 1, where the instruction asks for a pencil dress. During training, if red-related information in the reference and target can match at low cost, the corresponding components can receive high preservation weights; shape differences can leave mass unmatched. At test time, there is no target dress to match against. The editor predicts preservation from the reference dress and the instruction, and the rebound query searches the gallery for a compatible dress. Color and cut explain the process in human terms, not as fixed attribute slots for every dress query.

### Loss & Training

Training combines the main retrieval loss, binary cross-entropy for the preservation mask, and semantic consistency after swapping:

$$
\mathcal L=\mathcal L_{\mathrm{main}}+\lambda_{\mathrm{bce}}\mathcal L_{\mathrm{bce}}+\lambda_{\mathrm{sc}}\mathcal L_{\mathrm{sc}}.
$$

Retrieval and consistency share a robust contrastive loss: it applies a row-wise softmax to within-batch query–target dot products and weights off-diagonal terms with triplet-cleanliness pseudo-labels fitted by a Gaussian mixture model (Eqs. 13–16). The experiments use a BLIP-2 backbone, PyTorch, and AdamW, with batch size 128 on one A100-40G GPU.

## Key Experimental Results

### Main Results

Fashion-IQ uses 18,000 training triplets for learning apparel edits and 6,016 validation triplets spanning 15,536 candidate images. CIRR contains 36,554 triplets from 21,552 real-world images. Recall@K measures the fraction of queries whose target appears in the first $K$ results; CIRR subset recall ranks only within a subset containing hard negatives. Fashion-IQ Avg. averages R@10 and R@50 across all three apparel categories; the CIRR aggregate is $(R@5+R_s@1)/2$.

| Dataset | Metric | REBIND (mean ± standard deviation) | Best listed baseline | Gap (percentage points) |
|---|---|---:|---|---:|
| Fashion-IQ | Mean R@10 | 55.79 ± 0.12 | TME 55.16 | +0.63 |
| Fashion-IQ | Avg. | 65.49 ± 0.08 | TME 65.09 | +0.40 |
| CIRR | R@1 | 53.86 ± 0.18 | TME 53.42 | +0.44 |
| CIRR | R@10 | 91.08 ± 0.11 | HUG 92.03 | −0.95 |
| CIRR | R@50 | 98.01 ± 0.04 | Air-Know 98.25 | −0.24 |
| CIRR | Subset R@1 | 81.20 ± 0.07 | TME 81.04 | +0.16 |
| CIRR | Aggregate | 82.54 ± 0.08 | TME 82.02 | +0.52 |

REBIND scores 65.49 and 82.54 on the Fashion-IQ and CIRR aggregates, respectively, but does not lead on CIRR R@10 or R@50. The comparison is limited to the methods and protocols reported in Tables 1–2; a difference between means is not a test of statistical significance.

### Ablation Study

The selected columns from Table 3 show Fashion-IQ Avg. over three runs. All gaps are relative to the full model.

| Config | Avg. | Gap (percentage points) | Note |
|---|---:|---:|---|
| Full model | 65.49 | 0.00 | Invertible mapping, POT, and swap consistency |
| Without ICM | 63.98 | −1.51 | Edit and retrieve only in holistic space |
| Without rebinding | 63.89 | −1.60 | Retrieve in component space |
| Linear replacement | 64.18 | −1.31 | Replace the Cayley mapping |
| Regular OT | 64.15 | −1.34 | No mass left unmatched |
| Bipartite matching | 59.35 | −6.14 | Hard one-to-one assignment |
| Pairwise component similarity | 58.02 | −7.47 | No soft transport plan |
| Without mask cross-entropy | 64.03 | −1.46 | Remove POT supervision for the preservation mask |
| All components active | 63.70 | −1.79 | No preservation branch |
| Without Semantic Consistency Loss | 63.58 | −1.91 | No swap supervision |
| Component-space Semantic Consistency Loss | 63.75 | −1.74 | Retain swapping but change the alignment space |

### Key Findings

- Replacing POT with pairwise similarity gives the largest drop: Fashion-IQ Avg. falls by 7.47 percentage points. The smaller 1.34-point gap with regular OT helps distinguish the value of the soft matching design from the value of leaving mass unmatched.
- The examples in Figures 3–5 show less mass assigned to mismatched components under partial transport and higher target similarity for preserved components. Retrieval with preserved components alone tends to recover unchanged properties but need not find the modified target.
- The discussion of Figure 6 reports limited sensitivity to the loss weights in the tested range. Too little transport mass can miss shared information, while too much can match unrelated components. Decompositions that are too coarse or too fine can also hurt performance.
- In the CIRR measurements in Table 4, the full model takes 110.84 seconds per training epoch, versus 99.87 seconds without POT; per-query times are 2.56 and 2.57 ms, respectively. The overhead is mainly in training; these timings are not a guarantee for galleries of arbitrary size.

## Highlights & Insights

- The target image is both a retrieval label and a source of weak supervision for which information to retain. The model uses that stronger signal in training but needs only the reference and text at inference time.
- The bijection guarantees an exact round trip, while swap consistency constrains the semantic compatibility of what comes back. Distinguishing those roles is more informative than treating local similarity alone as evidence of whole-image agreement.
- The same paired-training, query-only inference approach could be tested in composed video retrieval. For example, training video pairs could indicate stable background features while the text predicts changes to action-related features, though temporal dependencies would need separate validation.

## Limitations & Future Work

- The authors show component neighbors for color and sleeve type, but those examples do not prove that each latent block represents a stable attribute or that the editor can select the right object in complex multi-object instructions.
- The experiments cover supervised retrieval on two benchmarks; the main paper does not verify cross-domain zero-shot retrieval or large-gallery performance. Apparel differences are not equivalent to changes in occlusion or spatial relations in open scenes.
- POT uses a given mass budget in each solve, but queries vary in how much they ask to change. A future study could predict the budget per example and use attribute annotations or controlled image pairs to distinguish genuinely preserved features from coincidentally similar ones.
- This note relies on the cached main text and tables. Exact plot values that cannot be recovered from the text are not transcribed.

## Related Work & Insights

- **vs HUG**: HUG models uncertainty in the holistic query; REBIND estimates what to retain at the latent component level. HUG still has higher CIRR R@10, so the aggregate improvement does not carry over to every cutoff.
- **vs ENCODER**: ENCODER mines entities and modification relations; REBIND does not preassign blocks to explicit entities and does not perform final alignment in component space. Its components are harder to name, but it can represent each candidate with a single holistic vector.
- **vs TME**: REBIND reuses the noisy-triplet robust objective exemplified by TME. Its contribution is pairing-based supervision for preservation and editing, not a different scheme for estimating triplet noise.

## Rating

- Novelty: 4/5 — Invertible mapping, partial matching, and holistic retrieval serve distinct roles in the training pipeline.
- Experimental Thoroughness: 4/5 — Includes main results, ablations, visualizations, and efficiency comparisons, but not cross-domain validation.
- Writing Quality: 4/5 — The diagrams and ablations map clearly onto the method, though the evidence for component interpretability is mostly illustrative.
- Value: 4/5 — Offers a reusable way to combine selective editing with single-vector gallery retrieval.

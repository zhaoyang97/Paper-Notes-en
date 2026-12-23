---
title: >-
  [Paper Note] HaarSAE: A Concept Is a Neighbourhood, Not an Atom
description: >-
  [AAAI2027][Interpretability][Sparse Autoencoders] A training-only Haar regularizer organizes co-responsive dictionary atoms into semantically aligned tree neighbourhoods with little change in reconstruction error.
tags:
  - AAAI2027
  - Interpretability
  - Sparse Autoencoders
  - Concept Neighbourhoods
  - Haar Regularization
content_hash: 92e373d59d03790c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/interpretability/haarsae_a_concept_is_a_neighbourhood_not_an_atom/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/interpretability/haarsae_a_concept_is_a_neighbourhood_not_an_atom/) for clean math rendering, diagrams, and cross-venue search.

# HaarSAE: A Concept Is a Neighbourhood, Not an Atom

**Conference**: AAAI2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.07792](https://arxiv.org/abs/2612.07792)  
**Code**: [https://github.com/gmum/HaarSAE](https://github.com/gmum/HaarSAE)  
**Area**: Interpretability  
**Keywords**: sparse autoencoders, concept neighbourhoods, Haar regularization, semantic locality  
**Web**: [https://en.papernotes.org/AAAI2027/interpretability/haarsae_a_concept_is_a_neighbourhood_not_an_atom/](https://en.papernotes.org/AAAI2027/interpretability/haarsae_a_concept_is_a_neighbourhood_not_an_atom/)  

## TL;DR

HaarSAE uses a Haar penalty that fades out during training to organize co-responsive atoms on a fixed binary tree, yielding more semantically aligned local neighbourhoods than post-hoc clustering with little change in reconstruction error on frozen ImageNet features.

## Background & Motivation

A sparse autoencoder (SAE) decomposes dense activations from a frozen model into a small number of readable dictionary directions. A standard top-$k$ SAE reconstructs the input from the strongest responding atoms, whose indices have no intrinsic meaning. As the dictionary widens, a concept once represented by one atom can split into several related features, and broad responses can be absorbed by narrower ones. Two images with similar content can therefore activate different atoms. Comparing indices alone can make variants of the same concept look unrelated.

Grouping atoms is easy; establishing what a grouping captures beyond co-activation is harder. Giving every level a decoder changes the reconstruction objective, whereas clustering an already trained flat dictionary is enough to place co-responsive atoms together. HaarSAE separates these issues: it keeps the top-$k$ path and budget fixed, changes only the constraints during dictionary learning, and uses post-hoc clustering to distinguish readily recoverable groups from groups whose members are more closely aligned in meaning.

**Core Idea**: Use fixed tree addresses as a temporary training prior, encouraging siblings to respond similarly to the same inputs while keeping the interpretive readout separate from reconstruction.

## Method

### Overall Architecture

The input is a frozen vision-backbone activation. The standard encoder produces ReLU responses, and the original top-$k$ path outputs sparse atoms and a reconstruction. During training, the same ReLU responses feed the Fixed Tree and Haar Proximity Loss, which Reverse Annealing gradually removes from the objective. For analysis, the Multiscale Subtree Readout lets analysts choose a level without changing the decoding path.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Frozen vision activations"] --> B["Encoder and ReLU"]
    B --> C["Top-k and decoding"]
    B -->|Training only| D["Fixed Tree and<br/>Haar Proximity Loss"]
    C --> F["Sparse atoms and reconstruction"]
    C -->|Reconstruction loss| E["Reverse Annealing"]
    D -->|Structure loss| E
    B -->|Interpretive analysis| G["Multiscale Subtree Readout"]
```

### Key Designs

**1. Fixed Tree and Haar Proximity Loss: organize atoms by response, not weights**

HaarSAE assigns atoms to the leaves of a complete binary tree by fixed index and penalizes differences in sibling response profiles at every scale. At depth $d$ the tree has $n_{\mathrm{leaf}}=2^d$ leaves. On a batch of size $B$, a leaf profile records the response of that atom to each input after ReLU but before top-$k$ selection. A parent averages its two children's profiles, and the recursion continues to the root. Writing $\phi_j^{(h)}$ for the profile of node $j$ at depth $h$, the penalty is:

$$
\mathcal L_{\mathrm{Haar}}=\frac{1}{(n_{\mathrm{leaf}}-1)B}
\sum_{h=1}^{d}\sum_{j=0}^{2^{h-1}-1}
\left\|\phi_{2j}^{(h)}-\phi_{2j+1}^{(h)}\right\|_2^2.
$$

This branch sees positive responses that did not win a top-$k$ slot, not just those the decoder uses. The penalty acts on behavior over the same inputs: it does not force encoder or decoder directions together in parameter space or explicitly repel distant nodes. Each sibling pair has equal weight, but fine levels have more pairs and contribute more. Appendix §I.6 explains why orthonormal Haar weights would instead measure total spread around the global leaf mean, making the energy insensitive to leaf order. The averages and differences reuse the existing response matrix, adding $O(Bn_{\mathrm{leaf}})$ work and no parameters.

**2. Reverse Annealing: establish neighbourhoods first, end on reconstruction alone**

The training objective is $\mathcal L=\mathcal L_{\mathrm{recon}}+\lambda\mathcal L_{\mathrm{Haar}}$, with the reconstruction term coming from the unchanged sparse decoder. The weight $\lambda$ decreases linearly from 4 to 0 over training. Early on, while the dictionary is still taking shape, the penalty encourages co-response. Reconstruction gradually takes over and is the only term at the endpoint. Matching the endpoint objective does not imply matching parameters: a different training path can leave local structure behind. Conversely, first fitting a flat SAE and imposing sibling similarity late can yield stronger sibling correlation while worsening semantic alignment and reconstruction.

**3. Multiscale Subtree Readout: compare leaf addresses at a chosen granularity**

In a balanced tree, recursive averaging is equivalent to directly averaging all leaf responses under a node. Analysts can therefore choose a depth and assign separately active leaves in the same subtree one shared address without fitting internal nodes. The semantic evaluation uses subtree means of dense responses; the linear probe uses subtree sums, equivalent at a fixed depth up to a common scale. The stability test instead maps hard top-$k$ indices to that depth and compares the resulting sets. Averaging does not make the parent a more general concept, nor does it replace sparse decoding.

Semantic lift is not classification accuracy. For each node under comparison, the authors average its responses by class and take the 20 strongest classes. They weight the classes' CLIP text embeddings by those mean activations to form a semantic centroid. Each class embedding is first centered by subtracting the mean over all classes. Semantic lift is the mean cosine similarity of sibling centroids minus that of random pairs at the same level, so it measures a relative semantic advantage rather than absolute similarity.

### A Worked Example

The depth-13 dictionary places leaves 2008–2015 under one depth-10 node. Suppose two images hit only leaves 2008 and 2015, respectively, in this region. Their leaf indices do not overlap there, but projection gives them the same address. This pair is illustrative, not an experiment. The paper shows the 9 highest-activating validation images for each of the 8 leaves; these depict retriever-shaped dogs with differences such as fur color (Appendix §B.2, Fig. S4).

### Loss & Training

The main setup uses frozen ViT-S/16 `[CLS]` vectors on ImageNet-1k: dimension 384, with 1,281,167 training vectors and 50,000 held-out validation vectors. SAE training does not use class labels; the backbone itself is not necessarily label-free. The vectors are cached once. Training uses AdamW with learning rate $10^{-3}$, batch size 4096, and 800 epochs; decoder columns are normalized to unit norm after each step. The dictionary has 8192 leaves, with $k=32$. The matched flat baseline uses $\lambda\equiv0$ (Appendix §A).

## Key Experimental Results

### Main Results

Table 1 defines fraction of variance unexplained (FVU) as the mean squared reconstruction error divided by the mean squared deviation of input vectors from their global mean on the held-out set. Lower is better. The cross-backbone comparison in §4.6 uses a per-sample convention, so its values are not mixed with Table 1 here. The last four rows below compare HaarSAE with the post-hoc correlation-clustered flat dictionary over five seeds (Appendix Tables S4–S5); paired differences are reported as means with 95% confidence-interval half-widths.

| Comparison (source) | Metric | HaarSAE | Control | Difference or protocol |
|---|---:|---:|---:|---|
| Reverse-anneal endpoint vs. flat (Table 1) | FVU | 0.209 | 0.208 | +0.001; 0.97% training wall-clock overhead |
| Five seeds vs. post-hoc clustered flat (Tables S4–S5) | Centered leaf CLIP semantic lift | +0.621 | +0.524 | $+0.097\pm0.017$ |
| Same comparison | Uncentered leaf CLIP semantic lift | +0.079 | +0.061 | $+0.019\pm0.002$ |
| Same comparison | Jaccard lift at $h=4$ | +0.024 | +0.076 | $-0.052\pm0.003$ |
| Same comparison | Ablation selectivity ratio at $h=10$ | 8.08 | 9.83 | $-1.75\pm1.06$; shared random control |

Jaccard lift is the mean projected-set Jaccard overlap for same-class image pairs minus that for different-class pairs. The ablation selectivity ratio divides the accuracy drop from removing the dominant subtree's active atoms by the drop from removing an equal number of random active atoms. The stricter control in §4.5, Fig. 4, and Table S3 samples only from the rest of the top-32. At $h=10$ it removes 2.9 atoms on average and gives a selectivity of $6.05\pm0.08$ times (three-seed mean and standard deviation), not directly comparable with the shared-control ratio above.

### Ablation Study

The values below come from §§4.1–4.4 and Appendix Table S1. A dash means the metric is not listed here. Centered CLIP lift at $s=0$ compares sibling leaves; $s=1$ compares sibling nodes one level above them.

| Config | FVU | Sibling ReLU Pearson | CLIP $s=0$ | CLIP $s=1$ |
|---|---:|---:|---:|---:|
| Reverse annealing $4\to0$ | 0.209 | +0.260 | +0.623 | +0.412 |
| Forward annealing $0\to4$ | 0.229 | +0.309 | +0.404 | +0.135 |
| Fixed $\lambda=3$ | 0.224 | +0.493 | +0.757 | — |
| Reverse annealing at epoch 280, $\lambda\approx2.6$ | 0.223 | +0.493 | — | — |

Sibling correlation alone favors forward annealing; adding multilevel semantic alignment and reconstruction reverses that judgment. Likewise, the intermediate checkpoint that preserves more structure and the final checkpoint with better reconstruction are not interchangeable. The terminal weight alone does not capture the training history.

### Key Findings

- The five-seed paired control shows that HaarSAE retains stronger leaf-level semantic alignment than the post-hoc clustered flat SAE, but coarse stability and subtree-ablation selectivity are not unique to HaarSAE.
- The 256-feature subtree-sum probe scores 0.732 versus 0.733 for random equal-size pooling; these columns do not summarize seeds the same way. Over five paired seeds, the differences at 16 and 64 features are $+0.077\pm0.007$ and $+0.061\pm0.005$, respectively (95% confidence intervals), versus $-0.002\pm0.001$ at 256 features. The benefit is concentrated at coarse scales, not a general advantage of pooling (§4.5, Table S9).
- In the headline setting, raw same-class Jaccard rises from 0.092 at the leaves to 0.704 at $h=4$, but a random tree reaches about 0.79 at that depth. Coarsening itself increases overlap; the cross-class difference and post-hoc clustering control are more discriminating (§4.5, Tables S2 and S4).
- In the single-run comparison across six backbones in §4.6, HaarSAE differs from the flat SAE by at most 0.002 in per-sample FVU. This supports a reconstruction trend across visual backbones, not a cross-task semantic or causal guarantee.

## Highlights & Insights

- Dictionary-index symmetry becomes an interpretability interface. The original SAE does not care what atoms are called, but analysts care about which ones to read together. Changing only the training objective tests that interface without changing model capacity.
- Co-activation, semantic similarity, and class evidence are distinct measurements. The annealing-direction and clustering controls show why higher correlation cannot stand in for semantic evaluation. Ablation shows that the model uses joint evidence, not that every subtree is a causal concept.
- For an existing SAE, compare tree and random groupings at the same training budget and dictionary size, then use an external semantic measure applicable to both. If the goal is only a smaller probe, random pooling should be a default control.

## Limitations & Future Work

- The evidence is limited to vision backbones, with the main experiments using global `[CLS]` features. It remains open whether patch tokens or language model latents form equally useful neighbourhoods. A fixed, balanced binary tree also does not imply semantic subsumption between parent and child nodes.
- Across five seeds, $1129\pm102$ atoms (13.8%) never enter the validation top-32 on average; this differs from never responding after ReLU. The sparse semantic analysis omits never-selected atoms, so subtracting the dense and sparse lifts does not tell which code is semantically stronger.
- Structure fades with continued reconstruction-only training, and the original tree on Places365 need not beat a flat SAE reclustered on target images (Appendix §§I.5, I.7). A follow-up could build the tree on an independent calibration set, evaluate on unseen inputs, and report atom usage alongside reconstruction and semantic lift.

## Related Work & Insights

- **vs Gao et al.'s top-$k$ SAE**: The encoder, sparse selection, and decoder are shared; the difference is whether training constrains response similarity between fixed indices. Arbitrary flat ordering and a post-hoc clustered tree are distinct baselines: one asks whether there is structure, and the other asks whether training with the penalty is necessary.
- **vs Matryoshka CLIP SAE**: Matryoshka trains nested prefixes to reconstruct, whereas HaarSAE groups responses across the whole dictionary. Measuring binary-sibling locality does not treat the native prefix structure symmetrically. A random control that also pools the whole dictionary is important when comparing coarse probes.

## Rating

- Novelty: 4/5. The structural signal and readout are separate from the original SAE forward pass.
- Experimental Thoroughness: 4/5. The paired clustering control is informative, though cross-modal evidence is still missing.
- Writing Quality: 4/5. The paper scopes its main claim carefully, but multiple FVU and random-control conventions require referring to the appendix.
- Value: 4/5. The work provides concrete tests for treating dictionary neighbourhoods as units of interpretation.

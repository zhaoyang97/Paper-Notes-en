---
title: >-
  [Paper Note] GeoPaRa: Closed-Form Optimal Merging of Projection Adapters on the Grassmannian
description: >-
  [AAAI 2027 (acceptance author-reported, not independently verified)][Model Compression][projection adapters] GeoPaRa merges multiple PaRa adapters within a fixed rank budget using the leading eigenspace of a weighted sum of projectors; it guarantees optimality for the subspace objective and often improves the weakest concept's visual identity in the reported tests, without guaranteeing that every concept survives.
tags:
  - "AAAI 2027 (acceptance author-reported, not independently verified)"
  - "Model Compression"
  - "projection adapters"
  - "adapter merging"
  - "Grassmann manifold"
  - "rank budget"
  - "multi-concept personalization"
content_hash: 3056ca37e628df1e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/model_compression/geopara_closed-form_optimal_merging_of_projection_adapters_on_the_grassmannian/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/model_compression/geopara_closed-form_optimal_merging_of_projection_adapters_on_the_grassmannian/) for clean math rendering, diagrams, and cross-venue search.

# GeoPaRa: Closed-Form Optimal Merging of Projection Adapters on the Grassmannian

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.10761](https://arxiv.org/abs/2612.10761)  
**Code**: [https://github.com/CCRobert1997/geopara-research](https://github.com/CCRobert1997/geopara-research)  
**Area**: Model Compression  
**Keywords**: projection adapters, adapter merging, Grassmann manifold, rank budget, multi-concept personalization  
**Web**: [https://en.papernotes.org/AAAI2027/model_compression/geopara_closed-form_optimal_merging_of_projection_adapters_on_the_grassmannian/](https://en.papernotes.org/AAAI2027/model_compression/geopara_closed-form_optimal_merging_of_projection_adapters_on_the_grassmannian/)  

## TL;DR

GeoPaRa merges multiple PaRa adapters within a fixed rank budget using the leading eigenspace of a weighted sum of projectors; it guarantees optimality for the subspace objective and often improves the weakest concept's visual identity in the reported tests, without guaranteeing that every concept survives.

## Background & Motivation

Text-to-image diffusion models can learn a separate parameter-efficient fine-tuning (PEFT) adapter for each object or style and then merge those adapters. LoRA adds a low-rank update to the frozen weights. PaRa does the opposite: it learns a subspace and subtracts from each column of the frozen weight the component that lies in that subspace. This operation only depends on the subspace, not on its choice of basis. Two adapters that encode the same subspace in different bases therefore impose the same restriction on the generator.

With enough rank, concatenating the bases and applying QR orthogonalization removes the joint span of the concept subspaces at once. Under a smaller budget, concatenation followed by truncation prioritizes the directions of the first few bases. In these experiments, independently initialized concept subspaces are nearly orthogonal, with a mean pairwise overlap of only 0.014; the directions retained early in the stack thus cover little of the concepts that come later. The merging problem is not how to learn more directions, but how to choose which directions to remove from the backbone under the budget.

**Core idea: represent each concept as a basis-independent orthogonal projector, then choose the subspace that captures the most weighted projection energy at the target rank.**

## Method

### Overall Architecture

The inputs are independently trained concept adapters for the same diffusion backbone, plus each layer's target rank and concept weights. Merging applies **Weighted Projector Aggregation** followed by **Fixed-Rank Spectral Truncation**, yielding one projection adapter that can be installed in the same backbone. The merge fits no new images and requires no further training for individual combinations. At inference time, the diffusion model uses the merged weights to render a prompt.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Trained concept bases<br/>Weights and target rank"] --> B["Weighted Projector Aggregation"]
    B --> C["Fixed-Rank Spectral Truncation"]
    C --> D["Merged projection adapter"]
    D --> E["Diffusion image generation<br/>Prompt at inference time"]
```

### Key Designs

**1. Weighted Projector Aggregation: merge concept subspaces rather than basis columns**

For each adapted linear layer, suppose the frozen weight has $d$ rows and the $i$th adapter represents the $r_i$-dimensional subspace to remove with a column-orthonormal $Q_i$. The adapted layer is $(I-P_i)W_0$, where $P_i=Q_iQ_i^\top$. Right-multiplying $Q_i$ by an orthogonal matrix only changes the basis, not $P_i$. Converting the bases to projectors before summing them therefore removes basis ambiguity and makes aggregation independent of input order.

$$
M=\sum_{i=1}^{k}w_iP_i,\qquad w_i>0.
$$

The default weight $w_i=\|P_iW_0\|_F$ measures how much of the frozen weight that concept removes; users can also specify weights directly. A direction shared by multiple concepts receives several weighted contributions. A direction unique to one concept can also make the cut, but must compete with the other directions in the spectrum. Increasing a weight emphasizes the corresponding concept in the objective; it does not guarantee a monotonic improvement in visual similarity. In Appendix R, captured energy for dog rises with its weight, but CLIP-I does not rise monotonically.

**2. Fixed-Rank Spectral Truncation: rank directions globally rather than truncating in input order**

For each layer, GeoMerge takes the leading $r'$ eigenvectors of the weighted projector sum and constructs an orthogonal projector for the merged adapter. With those vectors forming $U_{r'}$, this choice solves the fixed-rank projection-distance problem:

$$
P_\star=U_{r'}U_{r'}^\top\in\operatorname*{arg\,min}_{P^2=P=P^\top,\;\operatorname{rank}(P)=r'}\sum_{i=1}^{k}w_i\|P-P_i\|_F^2.
$$

Expanding the squared distance gives two self-terms, $r'$ and $r_i$, which do not vary with the candidate subspace. The remaining cross term reduces the problem to maximizing $\operatorname{tr}(PM)$. Ky Fan's maximum principle gives the sum of the leading $r'$ eigenvalues as the maximum. At equal ranks, the squared distance is twice the sum of squared sines of the principal angles. This gives an extrinsic chordal mean, not an intrinsic geodesic Karcher mean. In practice, a singular value decomposition of the thin weighted basis matrix $[\sqrt{w_1}Q_1,\ldots,\sqrt{w_k}Q_k]$ yields the needed left singular vectors without explicitly forming the dense matrix $M$.

A strict eigengap $\lambda_{r'}>\lambda_{r'+1}$ makes the projector unique (for $r'<d$), even though its basis can still rotate. If the budget equals the true dimension of the joint span, positive weights ensure that the nonzero eigenspace is precisely that span, giving the same output as concatenation and QR without truncation. When inputs overlap, this dimension need not equal the sum of their ranks. The rules differ at smaller budgets: spectral truncation allocates rank across all input directions jointly, rather than keeping early basis columns. It optimizes weighted total energy, not the energy of the weakest concept. At a tie across the cutoff, different selections among tied directions can retain different concepts.

### A Worked Example

Figure 1 illustrates the difference with three rank-4 concept adapters and $r'=4$. If the first adapter's basis uses all of the available rank, concatenation and truncated QR leave only its subspace, with no new directions from the other two. GeoMerge first sums the three projectors and then selects the four directions with the highest total score. Even if the spaces are nearly orthogonal and no direction is shared by all three, spectral competition can allocate different shares to the three concepts. The retention illustrated in the figure is not a theorem.

Consider the extreme case in which the three spaces are exactly orthogonal and their weights are equal. All twelve directions in the joint span have the same eigenvalue. Picking four directions from the first concept alone or distributing them across all three gives the same objective value. In contrast, if only the first concept's weight increases, all four leading directions belong to it and the merged projector is unique. Neither order independence nor spectral optimality therefore implies concept balance.

### Loss & Training

When training a single adapter, standard PaRa learns a full-column-rank factor $B$ and extracts its orthogonal QR factor in the forward pass. Right-multiplication of $B$ by any invertible matrix preserves its span; the $dr$ scalars therefore encode only $r(d-r)$ degrees of freedom, with $r^2$ left as gauge redundancy. Corresponding Hessian null directions can occur at critical points, but the result does not extend to every training step. The zero matrix is not a valid starting point in the full-rank domain.

The optional Stiefel parameterization keeps the columns of $Q$ orthogonal, takes only the component of the gradient that changes its column space, $(I-QQ^\top)G$, and uses QR retraction (the paper also discusses a Cayley transform) to bring the updated basis back to the constraint. The paper uses Riemannian Adam without changing the denoiser layer's forward map or the set of representable adapters. The closed-form merge does not depend on this training route; it also accepts the orthogonal bases from standard PaRa.

## Key Experimental Results

### Main Results

The study trains adapters for six DreamBooth objects and two styles on Stable Diffusion 1.5, and repeats the evaluation with six concepts on SDXL 1.0. CLIP-I measures image similarity, DINO-I measures object identity, and CLIP-T measures text–image alignment. All-present is the fraction of seeds in a combination for which a CLIP-based presence proxy detects every concept. The captured energy for concept $i$ is $\|Q_\star^\top Q_i\|_F^2/r_i$, the fraction of its own subspace covered by the merged space. Worst-concept metrics take the minimum concept score within the same combination.

| Setting | Metric | GeoMerge | Comparator | Difference or note |
|---|---|---:|---:|---|
| SD1.5, 4 concepts, $r'=16$, 4 seeds | Worst DINO-I | 0.516 | 0.364 (γ-cap) | +0.152; backpack is the weakest for both methods |
| Same | Best DINO-I | 0.667 | 0.831 (γ-cap) | −0.164; maxima are for sunglasses and dog, respectively |
| Same | Mean DINO-I | 0.592 | 0.604 (γ-cap) | −0.012 |
| SD1.5, $r'=4$, 12 combinations × 12 seeds | Worst DINO-I | 0.413 | Stronger balanced in-family baseline per combination | +0.043, 95% CI [+0.029, +0.056], 11/12 wins |
| Same | All-present | 0.778 | Stronger balanced in-family baseline per combination | +0.035, 95% CI [−0.055, +0.118], 5/12 wins |
| SDXL, single-concept adapter rank 16, 4 concepts | Worst DINO-I | 0.477 | 0.366 (γ-cap) | +0.111 |

Sources: §6.3 Table 1, Appendix FF Table 35, and Appendix BB/Table 38. The main text reports −0.164 for the best concept alongside dog's change from 0.831 to 0.645. In Table 1, dog itself drops by 0.186; −0.164 is the difference between the two methods' respective maxima. The balanced in-family comparator takes the better of proportional allocation and round-robin greedy for each combination, so the paired difference cannot be recovered from the two baselines' separate overall means.

### Ablation Study

These controls distinguish picking directions inside the joint input span, optimizing the specific spectral objective, and balancing captured energy across concepts.

| Setting | Control | Metric | Result and interpretation |
|---|---|---|---|
| SD1.5, $r'=4$, 12 combinations × 12 seeds | Random subspace within the joint span | Worst captured energy / worst DINO-I | Random 0.183 / 0.361; GeoMerge 0.254 / 0.413 |
| Same | Maximize minimum per-concept captured energy | Worst DINO-I | 0.408 vs. 0.413; the paper treats this as a tie at the observed resolution |
| Same | Projection error weighted by the frozen weights | Worst DINO-I difference (alternative objective minus GeoMerge) | −0.006, 95% CI [−0.023, +0.010]; mean principal angle 42.6°, so the spaces differ without a significant image-level difference |
| SD1.5, objects only, adapter rank 16, 3 seeds | γ-cap, at 4 / 6 concepts | Worst DINO-I difference (GeoMerge minus γ-cap) | +0.045 / −0.047; the gain reverses as concept count rises |
| SDXL, rank 32, learning rate $10^{-3}$, 2 seeds | Standard PaRa vs. Stiefel parameterization | Basis-factor condition number / final training loss | Standard 1.90 / 0.096; Stiefel 1.00 / 0.105; better conditioning did not reduce the loss |

Sources: §6.3, §6.6, Appendix GG, Appendix Z Table 27, Appendix EE Table 34, and Additional Controls. The prose in Appendix FF gives approximate captured-energy values that differ from §6.3. The GeoMerge value here is the one shared by the controls and §6.3; values from different summaries are not mixed. The six-concept difference uses the reported value in Table 27; subtracting the displayed three-decimal scores gives approximately −0.048.

### Key Findings

- At fixed rank and weights, the spectral solution is globally optimal for the weighted projection objective. Numerical checks covered 72 configurations; it beat concatenation and truncation in all 66 compressive configurations, and the maximum relative error was $2.7\times10^{-5}$. This is not an image-metric win rate.
- With the same backbone, trained adapters, and rank budget, GeoMerge improved worst-concept DINO-I by 0.043 over the strongest balanced baseline selected per combination, but the all-present difference was not statistically significant.
- In the preregistered breadth study with 24 combinations × 24 seeds, all-present improved by an average of 0.082 over γ-cap (95% CI [+0.016, +0.148]), but GeoMerge won only 14/24 (58%), missing the above-60% threshold. A separate CustomConcept101 subset yielded 26/40 (65%) wins without changing the outcome of the original test.
- In the SDXL comparison on four pairs, concept dropout was observed only for naive LoRA summation on dog+sunglasses. Neither Orthogonal Adaptation nor the ZipLoRA reimplementation evaluated on the two content–style pairs dropped concepts. This supports comparable performance, not superiority over additive methods across the board.

## Highlights & Insights

- Averaging projectors instead of parameters removes ambiguity from the choice of basis. The same check applies to other adapters that restrict weights or activations through a subspace: verify that changing the basis leaves the forward map invariant before deciding what to average.
- Selecting directions within a layer and composing concepts in images are two different problems. Random-subspace and max–min controls help separate them, so improvement on the spectral objective is not mistaken for sufficient evidence of improved generation quality.
- Recovery of the existing solution at the no-truncation boundary makes a useful implementation test. Another is to use equal-weight orthogonal inputs and verify that the output attains the optimal objective under repeated eigenvalues, without requiring any particular basis.

## Limitations & Future Work

- The exact guarantee applies to the specified weights, rank budget, and squared chordal distance. To preserve the weakest concept, direct comparisons with max–min allocation or minimum-coverage constraints would be appropriate. It also remains open whether perceptual weights can be learned effectively.
- The backbone can render a generic object even without its adaptation directions, so a large gain in captured energy need not translate to identity or all-present. An object identity metric is also a limited proxy for style. A larger set of combinations, stratification by objects and styles, and blinded evaluation would characterize failure modes better than a single mean.
- Cross-family tests match per-concept training steps but not parameter counts, and ZipLoRA uses extra merge optimization. This note uses the paper text and appendix tables; it does not independently reproduce the experiments or verify the rendered images.

## Related Work & Insights

- **vs PaRa**: Both use the same kind of projection restriction for a single concept; the difference is how they truncate under a compressive budget. The paper's γ-cap operationalizes PaRa's per-layer rank limit. It does not imply the original PaRa paper specified a unique truncation order.
- **vs the flag mean and Karcher mean**: Equal weights recover the existing flag mean. The contribution is not a new eigenvalue theorem, but the application of a classic extrinsic-distance solution to deployable restriction adapters. An intrinsic mean generally requires iteration and optimizes a different distance.
- **vs ZipLoRA / Orthogonal Adaptation**: Both merge additive updates and do not share a directly comparable projection-rank budget. GeoMerge fits no per-combination coefficients, but neither does Orthogonal Adaptation; the absence of per-pair tuning is not an exclusive advantage over all additive methods.

## Rating

- Novelty: 4/5. The mathematics is classical, but the rank-budget formulation for projection adapters is useful and distinctive.
- Experimental Thoroughness: 4/5. Two backbones, strong baselines, and counterexamples; composition breadth and cross-family comparisons remain limited.
- Writing Quality: 4/5. The paper distinguishes theory from generation outcomes, though some figures require checking against the tables.
- Value: 4/5. A clear objective, closed-form solution, and testable boundaries for systems that need to combine multiple PaRa concepts.

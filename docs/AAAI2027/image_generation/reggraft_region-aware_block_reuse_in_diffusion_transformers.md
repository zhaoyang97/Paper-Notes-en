---
title: >-
  [Paper Note] RegGraft: Region-Aware Block Reuse in Diffusion Transformers
description: >-
  [AAAI 2027][Image Generation][Diffusion Transformers] RegGraft selects contiguous donor blocks by representation similarity and reuses them at initialization, lowering early target-stage FID on ImageNet.
tags:
  - AAAI 2027
  - Image Generation
  - Diffusion Transformers
  - Block Reuse
  - Parameter Initialization
content_hash: 6d967671f0d80c60
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_generation/reggraft_region-aware_block_reuse_in_diffusion_transformers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_generation/reggraft_region-aware_block_reuse_in_diffusion_transformers/) for clean math rendering, diagrams, and cross-venue search.

# RegGraft: Region-Aware Block Reuse in Diffusion Transformers

**Conference**: AAAI 2027 (acceptance self-reported by the authors, not independently verified)  
**arXiv**: [2612.10774](https://arxiv.org/abs/2612.10774)  
**Area**: Image Generation  
**Keywords**: diffusion Transformers, block reuse, centered kernel alignment, parameter initialization, cross-domain transfer  
**Web**: [https://en.papernotes.org/AAAI2027/image_generation/reggraft_region-aware_block_reuse_in_diffusion_transformers/](https://en.papernotes.org/AAAI2027/image_generation/reggraft_region-aware_block_reuse_in_diffusion_transformers/)  

## TL;DR
RegGraft uses representation similarity within a donor to select a contiguous middle region, then initializes a target diffusion Transformer by copying whole blocks or overlapping tensor slices, reducing ImageNet FID for SiT-XL/2 from 17.97 to 10.47 at 80 target epochs, excluding donor pretraining.

## Background & Motivation
Diffusion Transformers (DiTs) use repeated Transformer blocks to process noisy samples, and generation quality depends heavily on the training budget. Fine-tuning a complete compatible checkpoint is often the natural choice, but it does not address the setting where only a fixed number of blocks can be retained or where the input interface, conditioning, and prediction head are incompatible with the old task. Picking apparently independent layers may break up a sequence of computations coupled by residual connections, normalization, and conditioning.

Two questions need separate answers: which span of donor depth is worth retaining, and whether its weights fit the target blocks. Representation alignment can constrain the target throughout training, but RegGraft asks whether a one-time initialization can help without changing the target's generative training procedure. A broad region of high representation similarity within the donor suggests a candidate, but the heatmap alone does not establish that the layers are interchangeable or that the boundaries are optimal.

**Core idea: use centered kernel alignment within the donor to propose a contiguous set of blocks, then decide separately how to copy their parameters, limiting transfer to initialization.**

## Method

### Overall Architecture
The inputs are a pretrained donor, noisy inputs sampled in the donor's original task, and a target DiT initialized according to its native recipe. Donor region selection identifies a candidate middle region; block correspondence pairs the blocks in order; parameter grafting puts the donor weights into the target. Native task training uses the grafted target for denoising predictions, and sampling follows the original procedure without loading the donor again.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained donor<br/>Noisy native-domain inputs"] --> B["Donor region selection"]
    B --> C["Block correspondence"]
    T["Natively initialized target"] --> C
    C --> D["Parameter grafting<br/>Whole block or overlap"]
    D --> E["Native task training"]
    E -->|After training| F["Original sampling procedure"]
```

### Key Designs

**1. Donor region selection: use representation similarity to find a contiguous middle region**

Centered kernel alignment (CKA) compares representations of the same observations across blocks, not their weights directly. RegGraft takes 128 native-domain inputs by default and shares inputs, diffusion timesteps, noise, and conditions across layers. It excludes conditioning tokens, flattens the remaining tokens across samples and positions, and linearly subsamples to at most 512 observations without token-average pooling. For the block representations $X,Y$ centered along the observation axis, linear CKA is:

$$
\operatorname{CKA}(X,Y)=\frac{\lVert X^\top Y\rVert_F^2}{\lVert X^\top X\rVert_F\,\lVert Y^\top Y\rVert_F}.
$$

The authors inspect transitions between similar regions on the converged donor's block-pair heatmap and fix the region before inspecting target results. The three candidate regions in SiT-XL/2 span blocks 1–6, 7–22, and 23–28; the reused span, 7–22, is also the geometric middle. The CKA middle windows for RDT-1B and AudioX span blocks 10–23 and 5–15, respectively, and differ from their geometric middles. In Appendix A, both endpoints match exactly in 4/5 batches per donor under the reference setting. The recurring broad region is therefore more reliable than an exact endpoint. CKA is always estimated within a single donor and does not require matching samples across modalities.

**2. Block correspondence: separate the donor window from target placement**

RegGraft places the donor's contiguous middle region into an equal-length target window in the original order, using the same block indices by default. When the start indices differ, the block at each offset in the target window is paired with the block at that offset in the donor window. Tensor shapes only determine what can be copied later; they do not choose the placement. Comparisons among donor windows fix target positions and the number of reused blocks, distinguishing the choice of source weights from the choice of where to put them.

This design assumes comparable donor and target depths. Matching indices does not prove that the blocks perform the same function. Large depth differences can make the same absolute indices correspond to different relative depths. Appendix B separately fixes the donor window and varies target placement; same-index placement works best in the three tested configurations, not necessarily in other networks.

**3. Parameter grafting: copy whole blocks when possible and overlapping coordinates otherwise**

Shape-compatible reuse requires matching parameter keys and shapes in paired blocks and copies the full parameter dictionary. Heterogeneous reuse starts from the native target initialization, splits fused QKV tensors, and separately copies the prefix rectangle shared along the input and output axes for Q, K, V, the attention output, and both feed-forward projections. When biases are present, the shared output prefix is copied. Entries outside that rectangle, unselected blocks, and task-specific interfaces retain their native initialization. This avoids narrowing the target or training adapters for weights from other modalities.

The heterogeneous experiments also set every attention and feed-forward residual-gate entry of adaptive layer normalization (adaLN) in grafted blocks to $\gamma=0.1$, leaving ungrafted gates native. The gate controls how much the grafted branch initially contributes to the residual stream, so the full gain cannot be attributed to pretrained weights alone. Coordinate copying is not functional alignment: even if a coordinated channel or head permutation preserves the donor's function, it changes which values the target receives at those coordinates. The permutation controls in Appendix C show that the original order is useful for the tested pairs.

**4. Native task training: use grafted weights as initial values, not as a teacher**

After assembly, both copied and uncopied target DiT parameters are optimized with the original generative objective. There is no loss aligning representations to the donor at each step and no added frozen teacher; the frozen vision-language encoder shared across robotics variants is a native conditioning component. Training can thus adjust both the grafted region and its neighboring blocks rather than requiring the target to keep matching the donor. Inference uses the trained target without reducing its parameter count or changing its sampling graph.

### A Worked Example
To reuse the robot-action donor RDT-1B for an ImageNet target, estimate CKA in the robotics domain and select the 14 blocks at indices 10–23; no pairing of images and robot observations is needed. Match those blocks in order to blocks 10–23 in SiT-XL/2. Write donor weights only into overlapping projection coordinates, set the grafted residual gates, and retain SiT's native input interface and prediction head. Train the whole target on ImageNet. Sampling still yields images, not the robot actions generated by the donor.

## Key Experimental Results

### Main Results
Tables 2 and 7 report results on ImageNet-1K ($256\times256$, 50K generated samples, 250-step ODE sampling, no classifier-free guidance or CFG) and AudioCaps, respectively. All RegGraft rows below use shape-compatible donors. Lower is better for both FID and Fréchet Audio Distance (FAD). The budget counts only target training, not donor pretraining; scores are not comparable across datasets.

| Dataset / target | Target training budget | Metric | From scratch | LayerSync | RegGraft |
|---|---:|---|---:|---:|---:|
| ImageNet / SiT-B/2 | 80 epochs | FID | 36.19 | 30.00 | 26.42 |
| ImageNet / SiT-L/2 | 80 epochs | FID | 21.41 | 14.83 | 12.76 |
| ImageNet / SiT-XL/2 | 80 epochs | FID | 17.97 | 11.24 | 10.47 |
| ImageNet / SiT-XL/2 | 200 epochs | FID | 12.18 | 8.28 | 8.25 |
| ImageNet / SiT-XL/2 | 400 epochs | FID | 10.11 | 6.94 | 8.13 |
| AudioCaps / AudioX | 50K steps | FAD | 4.92 | Not reported | 3.28 |

Robotics also benefits more from an in-domain donor. In Table 5, RoboTwin 2.0 Bottle Hard success rises from 13.8% with scratch initialization to 27.4% with in-domain RDT-1B reuse; heterogeneous SiT-XL reuse reaches 14.6%. The corresponding real-world stacking counts are 0/20, 2/20, and 0/20. With only 20 trials per task, these results cannot establish a general benefit. The full pretrained models are references, not equal-initialization-budget baselines for robotics or audio.

### Ablation Study
Tables 1 and 4 and Appendix Table 9 compare source windows while holding the reuse count and target positions fixed within each donor. All values below are FID for the SiT-XL/2 target at 80 epochs. Reuse counts differ across donors, so these rows should not be used to compare the contribution per block.

| Donor | Reused blocks | CKA window / FID | Geometric middle / FID | Comparison and evidence |
|---|---:|---|---|---|
| SiT-XL/2 | 16 | 7–22 / 10.47 | 7–22 / 10.47 | Ranks 1st of 13 windows; runner-up 8–23 reaches 11.32 |
| RDT-1B | 14 | 10–23 / 16.29 | 8–21 / 16.91 | Ranks 1st of 15 windows; paired 95% interval [−0.66, −0.58] |
| AudioX | 11 | 5–15 / 17.02 | 7–17 / 17.45 | Ranks 1st of 14 windows; paired 95% interval [−0.46, −0.40] |

Table 6 separates gates from weights in heterogeneous grafting at fixed target positions. The random tensors match the copied mask and initialization scale. Means are over 5 runs; standard deviations for the random-weight row are 1.08 and 1.22, respectively.

| Initialization | RDT-1B to SiT FID | AudioX to SiT FID |
|---|---:|---:|
| Native target initialization | 17.97 | 17.97 |
| Gate only, $\gamma=0.1$ | 17.58 | 17.63 |
| Random-weight graft, $\gamma=0.1$ | 17.75 | 17.81 |
| Donor-weight graft, native gates | 17.12 | 17.34 |
| Donor-weight graft, $\gamma=0.1$ | 16.29 | 17.02 |

### Key Findings
- With block count and target placement held fixed, the CKA middle windows for RDT-1B and AudioX outperform their geometric middles by 0.62 and 0.43 mean FID, respectively. Unlike the in-domain SiT experiment, these comparisons test whether CKA contributes information beyond geometric depth.
- Changing the residual gates alone improves FID, but not as much as combining the donor weights with the gate change. Opening the gates further does not necessarily help: in Appendix C, both heterogeneous grafts trail their gate-only controls at $\gamma=1.0$.
- Gains on SiT-XL/2 are concentrated early: RegGraft is close to LayerSync at 200 epochs and trails it by 400. Combining the methods in Table 8 lowers LayerSync's FID from 11.24 and 8.28 to 10.17 and 8.01 at 80 and 200 epochs, respectively. The later gap is smaller and lacks per-seed uncertainty estimates.

## Highlights & Insights
- Separating region selection from tensor copying makes it possible to test donor windows without moving their target positions. This makes the source of the gain easier to isolate than a comparison between generators that differ from input to output.
- Preserving target widths and interfaces distinguishes a donor's inability to perform the target task from its weights' inability to help target training. Mask-matched random weights and gate controls also improve attribution of the initialization benefit.

## Limitations & Future Work
- A fixed block budget simulates partial access to donor weights. Results do not compare end-to-end costs from scratch; if a compatible full checkpoint is available and reuse is unrestricted, the paper still favors full-model reuse.
- The image donor's CKA window coincides with the geometric middle. The cross-domain scans that distinguish the rules cover only two pairs with 5 paired seeds each. Future studies could preregister a contiguous segmentation rule and compare it with geometric and visually selected windows across more donors.
- Coordinate overlap depends on channel and head order, and default placement assumes comparable depths. Testing relative-depth placement separately from explicit channel alignment would clarify when either warrants its added cost.

## Related Work & Insights
- **vs REPA and LayerSync**: REPA uses external representations and LayerSync aligns intermediate layers during training. RegGraft transfers initial values rather than alignment targets. Combining it with LayerSync shows that the approaches can coexist, not that they improve results at every budget.
- **vs Net2Net and model stitching**: Function-preserving growth aims to keep the network function unchanged after the transformation; model stitching can learn an interface between segments. RegGraft neither seeks functional equivalence nor learns an interface, instead testing which existing parameters help the target start training under a restricted reuse budget.

## Rating
- Novelty: 4/5. Combines donor-side representation segmentation with heterogeneous initialization; coordinate copying remains a heuristic.
- Experimental Thoroughness: 4/5. Strong window scans and gate controls, but limited cross-domain pairs and real-world robotics trials.
- Writing Quality: 4/5. Separates target-stage budgets from donor costs; visual segmentation still limits reproducibility.
- Value: 4/5. Provides a concrete selection and evaluation procedure when only part of a donor can be reused and early target progress matters.

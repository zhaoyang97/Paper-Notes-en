---
title: >-
  [Paper Note] PIAD: Prior-Internalized Adaptive Decomposition of Motion-Semantic Layers in X-ray Coronary Angiography Videos
description: >-
  [AAAI 2027][Medical Imaging][Coronary Angiography] PIAD separates overlapping motion layers in coronary angiograms, improving downstream vessel segmentation on XACV.
tags:
  - AAAI 2027
  - Medical Imaging
  - Coronary Angiography
  - Video Decomposition
  - Vessel Segmentation
content_hash: 062409f92295a2f3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/medical_imaging/piad_prior-internalized_adaptive_decomposition_of_motion-semantic_layers_in_x-ra/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/medical_imaging/piad_prior-internalized_adaptive_decomposition_of_motion-semantic_layers_in_x-ra/) for clean math rendering, diagrams, and cross-venue search.

# PIAD: Prior-Internalized Adaptive Decomposition of Motion-Semantic Layers in X-ray Coronary Angiography Videos

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.04932](https://arxiv.org/abs/2612.04932)  
**Code**: [https://github.com/bigOrange123456789/PIAD](https://github.com/bigOrange123456789/PIAD)  
**Area**: Medical Imaging  
**Keywords**: coronary angiography, video decomposition, implicit neural representation, vessel segmentation, capacity adaptation  
**Web**: [https://en.papernotes.org/AAAI2027/medical_imaging/piad_prior-internalized_adaptive_decomposition_of_motion-semantic_layers_in_x-ra/](https://en.papernotes.org/AAAI2027/medical_imaging/piad_prior-internalized_adaptive_decomposition_of_motion-semantic_layers_in_x-ra/)  

## TL;DR

PIAD decomposes X-ray coronary angiography videos by motion mechanism and constrains per-video fitting with a vascular prior and learnable network widths; on XACV, feeding background-suppressed images to SSCVS raises clDice from 74.15% to 76.86%.

## Background & Motivation

In a two-dimensional coronary angiogram, vessels outlined by contrast agent, anatomical structures moving together, and deforming soft tissue can project onto the same pixel. A thin branch may be visible in only a few frames, and an edge that moves over time need not come from the contrast agent. An exclusive foreground–background partition does not readily explain overlapping contributions at one pixel.

One option is to use a vascular mask to prompt layer generation or to compose the outputs. Yet weak filling is exactly where a mask can miss branches. Multiplying the output by such a mask can erase a missed structure outright. At the other extreme, reconstruction error over the video alone is insufficient: two expressive branches can trade responsibility for structures as long as their product still approximates the observation.

PIAD distinguishes latent layers by how they move, without assigning each pixel exclusively to one layer. **Core Idea**: use the vascular prior to decide which errors can update each branch during fitting, then allocate effective width according to its reconstruction benefit, rather than letting a mask select the final pixels.

## Method

### Overall Architecture

Given a normalized X-ray coronary angiography (XCA) video, Rigid–Soft–Fluid Decomposition (RSF) produces three overlapping spatiotemporal fields for rigid structures, soft tissue, and fluid. Spatial Prior Internalization (SPI) routes reconstruction gradients by vascular region, while Differentiable Capacity Adaptation (DCA) is optimized alongside the branch weights. After fitting, PIAD divides the input video by the rigid layer with a numerical stabilizer to produce background-suppressed pseudo digital subtraction angiography (pseudo DSA) for downstream segmentation.

Solid arrows show image and layer readout; dashed arrows show supervision and updates during per-video fitting. The prior is refreshed only within the fitting loop.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Normalized angiography video"] --> B["Rigid–Soft–Fluid<br/>Decomposition"]
    B --> C["Three spatiotemporal fields"]
    A --> E["Pseudo DSA:<br/>input divided by rigid layer"]
    C -->|Rigid layer| E
    E --> F["Downstream vessel segmentation"]
    A -. Observation target .-> G["Spatial Prior<br/>Internalization"]
    C -. Multiplicative reconstruction .-> G
    E -. Prior refresh during fitting .-> G
    G -. Reconstruction gradients .-> H["Differentiable Capacity<br/>Adaptation"]
    G -. Branch gradients .-> B
    H -. Effective width updates .-> B
```

### Key Designs

**1. Rigid–Soft–Fluid Decomposition: distinguish three sources of variation in one projection**

RSF reconstructs the normalized observation $Y$ as the element-wise product of three latent layers:

$$
\widehat{Y}=R\odot S\odot F.
$$

This models transmission imaging rather than treating layers as exclusive object masks or simply adding pixel intensities. The rigid branch separates texture from motion: the motion subnetwork $g_R$ takes only time as input and supplies a rigid transformation that maps the current frame's pixel coordinates to canonical coordinates, where the texture subnetwork $f_R$ queries intensity. This lets frames share one canonical texture rather than separately memorizing structures that move coherently. The soft-tissue subnetwork $f_S$ and fluid subnetwork $f_F$ instead query space and time directly to represent local deformation and changing contrast-agent distribution. Coordinate inputs alone do not distinguish their roles; the losses supply that distinction.

**2. Spatial Prior Internalization: give each branch different gradients from the same reconstruction**

All three reconstruction terms see the same product on the forward pass, but each sends gradients only to its intended branch; the other two factors contribute their values with gradients stopped. For the fluid term, for example, $R\odot S$ is treated as fixed, and only the $F$ side is updated. The rigid term computes mean squared error over the whole sequence, the soft-tissue term weights it by $1-M$, and the fluid term uses $M$, where $M$ is the vascular prior. Weighted error is normalized by the sum of weights plus a stabilizer. The fluid term also takes the logarithm of both the stabilized reconstruction and the stabilized observation. This emphasizes relative differences, preventing strong responses from overwhelming weak changes in the original intensity domain.

The prior is not fixed throughout fitting. In §3.3, the segmenter initializes it from the reconstructed sequence, then updates it from the current pseudo DSA during fitting. Background suppression may make a branch easier to recover, and the refreshed prior changes the weighting of the next reconstruction step. The final readout does not use a mask to crop or blend layers. Inference without an external mask does not mean that no pretrained segmenter or per-video optimization is needed.

**3. Differentiable Capacity Adaptation: let reconstruction benefit determine how many channels each subnetwork uses**

Each of the four subnetworks has a continuous width fraction $k_i$ in $[0,1]$. Given maximum width $N_i$, DCA applies smooth gates over channel indices, with the transition moving with $N_i k_i$. At each layer, gates modulate the input features and the output of the sinusoidal activation. This gives reconstruction error a gradient with respect to the width fraction without switching between fixed settings. The authors approximate enabled capacity by the squared width of dense layers, using the penalty:

$$
\mathcal{L}_{\mathrm{Reg}}=\frac{\sum_i (N_i k_i)^2}{\sum_i N_i^2}.
$$

If a subnetwork has yet to learn useful structure, reducing its width mainly lowers the penalty. Once widening it improves reconstruction, the reconstruction term can push its width back up. This is the authors' explanation for several early U-shaped trajectories in Fig. 3, not a rule that all subnetworks must follow. Algorithm 1 also adjusts a search interval according to the recent width trend and makes a midpoint jump every 5 iterations, interleaved with ordinary gradient updates. This is an acceleration heuristic, not a global optimality guarantee, and the capacity penalty is not a measured runtime cost.

### A Worked Example

Consider a normalized angiography clip in which a faint vessel overlaps a moving rib shadow. The rigid branch can explain coherent motion through a shared texture and frame-specific transformations. If the initial prior assigns low vascular weight to the thin branch, fluid supervision there will also be weak. After division by the estimated rigid layer suppresses some background, the segmenter may increase the branch's weight in the next round, strengthening local fluid supervision. If the branch does not become clearer, the feedback need not correct the miss. This illustrates the mechanism rather than a separately measured case.

### Loss & Training

PIAD refits the decomposition for each test video, using sinusoidal implicit neural representations (SIREN) for all four subnetworks. The objective sums the three branch-specific reconstruction losses and adds the capacity penalty with weight $\lambda=5$. The spatial prior comes from SSCVS pretrained without XACV data. Per-video fitting uses no manual pixel annotations; the XACV annotations are used only for downstream evaluation. Here, decomposition training means fitting the current test video, not training a feed-forward decomposer on XACV labels.

## Key Experimental Results

### Main Results

The paper compares images from XACV, CADICA, and an in-house dataset, but only XACV has pixel-level reference annotations for quantitative evaluation (111 videos, 221 frames with vessel masks, §4.1). The table selects means from Table 1. clDice evaluates vascular skeleton topology, NSD measures boundary agreement, IoU and Dice measure region overlap, AUPRC summarizes precision–recall performance, and specificity is the proportion of background pixels classified correctly.

| XACV metric (%) | SSCVS | SSCVS + PIAD | Change (percentage points) |
|---|---:|---:|---:|
| clDice | 74.15 | 76.86 | +2.71 |
| NSD | 86.69 | 88.98 | +2.29 |
| IoU | 64.56 | 66.75 | +2.19 |
| Dice | 77.78 | 79.54 | +1.76 |
| AUPRC | 80.77 | 82.72 | +1.95 |
| Specificity | 97.63 | 97.67 | +0.04 |

On XACV, adding PIAD to SSCVS yields clDice, NSD, IoU, and Dice of 76.86%, 88.98%, 66.75%, and 79.54%, respectively. The combination has the highest mean on eight of nine metrics in Table 1; specificity is the exception, with Hessian at 99.10%.

### Ablation Study

The table lists means as reported in Table 4, using Table 1 for the full model. The full model and ablation rows use different decimal precision. Some parenthesized changes in Table 4 cannot be reproduced from the displayed means alone, so they are not recalculated here.

| Config | clDice (%) | NSD (%) | IoU (%) | Dice (%) |
|---|---:|---:|---:|---:|
| Full model | 76.86 | 88.98 | 66.75 | 79.54 |
| Without RSF | 74.2 | 86.7 | 64.6 | 77.8 |
| Without SPI | 75.6 | 87.7 | 65.1 | 78.3 |
| Without DCA | 75.4 | 87.9 | 65.8 | 78.8 |
| Without prior refresh | 76.5 | 88.9 | 66.4 | 79.2 |
| Fluid loss in the original intensity domain | 75.8 | 87.8 | 65.2 | 78.4 |
| Without width jump updates | 75.7 | 88.1 | 66.0 | 78.9 |
| Hard clipping instead of smooth gates | 76.7 | 88.9 | 66.6 | 79.4 |

### Key Findings

- Removing RSF causes the largest drops across the four metrics, but this ablation disables background suppression and falls back to SSCVS rather than replacing only the rigid parameterization. Without dynamic prior refresh, the NSD change is not significant. Removing the fluid term's logarithmic transform lowers all four scores, suggesting that log-domain error matters more than prior refresh in this setup.
- In Table 2, PIAD improves all four topology, boundary, and overlap metrics over each of the SSVS, DARL, and SSCVS baselines. However, SSVS with DIP scores higher than SSVS with PIAD on all four. Gains across segmenters do not make every pairing the best.
- In Table 3, mean fitting time per video is 7.73 minutes with DCA, 9.26 minutes with DSN, and 21.64 minutes with three-level joint training (SN). This shows faster fitting for continuous capacity adaptation in the reported setup, not real-time processing.

## Highlights & Insights

- Stopping gradients leaves the forward reconstruction unchanged but determines which branch can encode a structure in response to each error term. This is better suited to overlapping projections than treating the vascular mask as a pixel selector: background signal can still be present inside a vascular region.
- Capacity control is intended to keep branches from redundantly explaining the same signal, not merely to compress the model. Replacing smooth gates with hard clipping produced no significant accuracy change; the evidence supports smooth gating as a differentiable optimization path rather than as a demonstrated accuracy improvement.

## Limitations & Future Work

- The main text provides no layer-level ground truth, so improved segmentation does not show that the recovered layers are unique or physically exact. Weak filling on CADICA and unfavorable angles in the in-house dataset are supported only by qualitative examples, not quantitative cross-dataset evidence.
- The segmenter generates the prior, so the feedback loop could reinforce persistent false positives. Background motion outside the rigid approximation can also leave residuals after division. Deliberately perturbing priors and testing synthetic clips with known layers could isolate these two errors. This note covers the preprint's main text; appendices and the code implementation were not verified.

## Related Work & Insights

- **vs DeNVeR**: DeNVeR uses directional consistency between contrast propagation and vessels to recover vascular trajectories. PIAD explicitly separates overlapping motion layers and feeds background-suppressed images to a segmenter. The former focuses on representing vessels, the latter on removing interference from the observation.
- **vs Dynamic Slimmable Network**: DSN switches among predefined width levels. PIAD uses reconstruction gradients to adjust each subnetwork's enabled fraction continuously, allocating capacity for layer separation rather than only selecting a global setting.

## Rating

- Novelty: 4/5. Imaging-layer decomposition, branch-specific gradient isolation, and capacity constraints jointly target interference between layers.
- Experimental Thoroughness: 3/5. Comparisons across segmenters and module ablations are available, but only one dataset provides quantitative evidence.
- Writing Quality: 4/5. The method, losses, and ablations map clearly onto one another, although some table precision and naming choices complicate verification.
- Value: 4/5. The method provides a plug-in background suppression stage for overlapping projection videos at the cost of per-video fitting.

---
title: >-
  [Paper Note] Structural Priors Enhance Gait Recognition with Large Vision Models
description: >-
  [AAAI 2027][Human Understanding][Gait Representation] SupGait uses silhouette and part supervision to shape RGB gait representations, improving mean Rank-1 in the reported four-benchmark comparison.
tags:
  - AAAI 2027
  - Human Understanding
  - Gait Representation
  - Structural Priors
  - Feature Alignment
content_hash: 86f1fa4966c928cc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/human_understanding/structural_priors_enhance_gait_recognition_with_large_vision_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/human_understanding/structural_priors_enhance_gait_recognition_with_large_vision_models/) for clean math rendering, diagrams, and cross-venue search.

# Structural Priors Enhance Gait Recognition with Large Vision Models

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.08814](https://arxiv.org/abs/2612.08814)  
**Code**: [https://github.com/ShiqiYu/OpenGait](https://github.com/ShiqiYu/OpenGait)  
**Area**: Human Understanding  
**Keywords**: gait representation, structural priors, large vision models, feature alignment  
**Web**: [https://en.papernotes.org/AAAI2027/human_understanding/structural_priors_enhance_gait_recognition_with_large_vision_models/](https://en.papernotes.org/AAAI2027/human_understanding/structural_priors_enhance_gait_recognition_with_large_vision_models/)  

## TL;DR

SupGait supervises intermediate features of a large vision model with body silhouettes and part parsing, produces gait embeddings from RGB sequences alone, and raises mean Rank-1 from BiggerGait*'s 66.5% to 68.9% across four public benchmarks when trained on CCPG.

## Background & Motivation

Gait representations should reflect how the body moves rather than depend primarily on cues such as clothing texture that happen to be stable in a dataset. Silhouette-based methods such as GaitBase discard much of that texture, but also lose some useful appearance detail. Part parsing describes the body's layout more precisely, but using parsing maps at inference time makes the gait encoder depend on the quality of an upstream parser. Neither structural input is equivalent to ground-truth body geometry: clothing can alter the visible silhouette, and parsers make mistakes.

BigGait and BiggerGait extract general pretrained features from RGB sequences and retain more information, but sequence-level gait supervision does not tell the model which spatial locations encode body structure. If appearance alone separates training examples, the encoder need not learn a representation that remains stable when appearance changes. **Core Idea**: move silhouettes and parsing maps from inference inputs to training targets so the RGB representation retains body shape, part semantics, and general visual information together.

## Method

### Overall Architecture

An RGB walking sequence passes through a frozen large vision model (LVM), and **Interval Layer Grouping** organizes the features from multiple depths. **Structural Prior Injection** (SPI) derives shape and part-semantic representations from those grouped features while retaining an appearance branch. External silhouettes and parsing maps supervise pretraining, after which SPI is frozen. At inference time, **Foreground Gating and Fusion** uses an internally predicted foreground mask to restrict all three branches before sequence encoding and concatenation into a single gait embedding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["RGB walking sequence"] --> B["Frozen vision model"]
    B --> C["Interval Layer Grouping"]
    C --> D["Structural Prior Injection"]
    S["Silhouette and parsing labels"] -.->|Pretraining supervision only| D
    C -->|Appearance features| E["Foreground Gating and Fusion"]
    D -->|Structural features and mask| E
    E --> F["Gait embedding"]
```

### Key Designs

**1. Interval Layer Grouping: span multiple backbone depths in each group**

Using only the backbone's final layer discards detail retained at shallower depths. Directly concatenating all layers, on the other hand, feeds every depth into the same set of transformations at once. SupGait follows BiggerGait*'s grouping approach: it interleaves layers along the depth axis, concatenates features within each group, and derives structural representations independently across groups. The groups are formed from Transformer layers, not body parts or video frames, so this changes the organization of visual features rather than the temporal sampling of walking sequences.

Multiple layer groups also give several predictions of the same structure. Groups predict probability maps independently, and these maps are averaged within each modality before selecting the pixel classes (Appendix §A.4). Aggregation therefore precedes hard class decisions. Appendix Table A3 compares grouping with direct all-layer concatenation and favors grouping in this setting, without establishing that the same grouping is optimal for other backbones.

**2. Structural Prior Injection: make body structure readable without drifting far from general features**

Structural Prior Injection uses silhouettes and part parsing maps to supervise intermediate features during training rather than as inputs at inference time. Structural Supervision (StS) derives two lightweight branches from shared features: the shape branch must predict the foreground silhouette, and the semantic branch must distinguish body parts. The former constrains the overall spatial extent of the body, while the latter distinguishes regions that lie within the same silhouette. Both heads learn with pixel-wise cross-entropy, which constrains spatial layout more directly than sequence-level labels do.

Accurate map predictions alone do not ensure that the branches retain useful information from their original visual features. Gait Feature Alignment (GFA) therefore projects both structural branches back to the original feature dimension and compares them as in Eq. (8). Here, $F_{\mathrm{shp}}$ and $F_{\mathrm{sem}}$ are the projected shape and semantic features, and $F_{\mathrm{lvm}}$ is the appearance reference.

$$
\mathcal{L}_{\mathrm{align}}=\lVert F_{\mathrm{shp}}-F_{\mathrm{lvm}}\rVert_1+\lVert F_{\mathrm{sem}}-F_{\mathrm{lvm}}\rVert_1.
$$

This loss does not update the appearance reference, and Appendix §A.2 also states that alignment gradients do not update the prior prediction head. Pixel supervision and alignment are not interchangeable: the former specifies what should be readable, and the latter limits how far the structural representations drift to make it readable. Alignment neither removes the appearance branch nor guarantees an appearance-invariant embedding.

**3. Foreground Gating and Fusion: encode complementary signals in the same body region**

Even when the structural branches learn to predict silhouettes and parts during training, simply concatenating all features would still let the appearance branch pass responses from the entire frame to the sequence encoder. SupGait projects the appearance, shape, and part-semantic features separately, restricts them with the foreground mask produced inside SPI, and applies separate GaitBase-style encoders to aggregate sequence and spatial information. Neither silhouette nor parsing is supplied externally, and the discrete predicted class map is not itself the gait embedding. The mask specifies which locations to retain, while the continuous features still carry different information.

The three sequence embeddings are concatenated. The shape branch can emphasize overall body geometry, the semantic branch can emphasize part layout, and the appearance branch preserves visual information not explicitly described by either structural target. Keeping one branch and combining multiple branches answer different ablation questions: the former tests stand-alone performance, while the latter tests complementarity.

### Loss & Training

In the first stage, SupGait pretrains SPI on the CCPG training split with externally estimated silhouette and body parsing maps used only as targets. The two pixel-wise cross-entropy losses and the GFA alignment loss each have a default weight of 1.0 (§3.2 and Appendix §A.3). The second stage freezes the pretrained SPI and trains the remaining trainable components that produce sequence embeddings from RGB. The paper assigns equal weights of 1.0 to triplet loss and cross-entropy (§3.1). Figure 2 also marks the DINOv2-S backbone as frozen. The model still computes its internal foreground mask: what disappears at inference time is external structural estimation, not all structure-related computation.

## Key Experimental Results

### Main Results

The selection below from Table 1 compares SupGait with the grouped variant BiggerGait*. Rank-1 is the proportion of cases in which the correct benchmark label comes first; Rank-5 counts it anywhere in the top five. Evaluation on the training dataset is within-domain; evaluation on a different benchmark is cross-domain. Differences are in percentage points. The four-dataset mean uses the paper's aggregation convention, rather than counting the four CCPG conditions as separate datasets.

| Training Dataset | Dataset / Condition | Metric | Ours | BiggerGait* | Difference |
|---|---|---|---:|---:|---:|
| CCPG | CCPG / CL | Rank-1 | 91.9% | 89.0% | +2.9 |
| CCPG | CCPG / UP | Rank-1 | 93.8% | 91.9% | +1.9 |
| CCPG | CCGR_MINI | Rank-1 | 14.8% | 14.5% | +0.3 |
| CCPG | SUSTech1K / all conditions | Rank-1 | 82.2% | 80.4% | +1.8 |
| CCPG | SUSTech1K / CL | Rank-1 | 68.0% | 69.5% | −1.5 |
| CCPG | CASIA-B* / CL | Rank-1 | 63.8% | 54.7% | +9.1 |
| CCPG | Four-dataset mean | Rank-1 | 68.9% | 66.5% | +2.4 |
| CCGR_MINI | CCGR_MINI | Rank-1 | 89.1% | 87.8% | +1.3 |
| CCGR_MINI | CCGR_MINI | Rank-5 | 95.9% | 95.8% | +0.1 |
| CCGR_MINI | CCPG / UP | Rank-1 | 55.7% | 44.9% | +10.8 |
| CCGR_MINI | CASIA-B* / BG | Rank-1 | 95.7% | 96.3% | −0.6 |
| CCGR_MINI | Four-dataset mean | Rank-1 | 81.9% | 78.5% | +3.4 |

### Ablation Study

The selected Table 2 results are Rank-1 scores with CCPG training. The direct multimodal variant tests using structural maps as inputs, not merely turning off one loss. The variant without pretraining keeps the recognition architecture but removes SPI structural pretraining.

| Config | CCPG CL | CCPG UP | SUSTech1K All Conditions | CASIA-B* CL | Four-Dataset Mean |
|---|---:|---:|---:|---:|---:|
| full model | 91.9% | 93.8% | 82.2% | 63.8% | 68.9% |
| Direct RGB + silhouette + parsing inputs, no SPI | 91.5% | 94.0% | 76.8% | 52.0% | 64.4% |
| Without SPI pretraining | 80.2% | 85.5% | 76.6% | 26.7% | 56.5% |
| Without GFA | 91.1% | 94.0% | 77.8% | 62.7% | 67.1% |

### Key Findings

- In the Table 2 comparison, removing SPI pretraining reduces mean Rank-1 across four datasets from 68.9% to 56.5%, whereas removing GFA reduces it to 67.1%. The direct multimodal and no-GFA variants both score slightly higher than the full model on UP, so the mean gain does not imply gains in every condition.
- In Table 3, the appearance-only branch scores 85.9% on CCPG CL. Adding the shape or semantic branch raises the score to 90.7% or 91.4%, respectively, and combining all three reaches 91.9%. Section 4.5 describes structural priors as improving on the appearance baseline, but the stand-alone shape and semantic rows both score below appearance alone. The combined configurations are the ones that support complementarity.
- Within-domain Rank-1 improves on CCGR_MINI, but its 95.9% Rank-5 ties BigGait (Table 1). Despite a higher mean, CCPG-to-CCGR_MINI transfer still reaches only 14.8% Rank-1; the relative improvement does not show that the domain gap is resolved.
- In Appendix Table A3, three groups beat direct all-layer concatenation by 2.9 points on the four-dataset mean (68.9% versus 66.0%). Appendix Table A1 reports identical mask-quality metrics across alignment losses when cross-entropy supervision is held fixed, yet CCPG CL performance changes. Mask quality alone is not a sufficient proxy for embedding quality.

## Highlights & Insights

- The most useful role for structure here is not to add another input, but to change what an intermediate representation must explain. Auxiliary signals available during training can constrain the representation while leaving inference inputs unchanged; part labels could similarly supervise non-identity human action analysis.
- SPI's mask and its continuous structural features serve different purposes: the mask restricts the encoding region, while the features retain information beyond discrete class maps. Figure 4 and Appendix Figure A4 illustrate behavior consistent with this distinction, but activation maps can only suggest where the model responds; they cannot rule out appearance shortcuts.
- The 22.9 GFLOPs in Table 4 belong to BigGait-SPI, not SupGait itself. Full SupGait uses 45.2 GFLOPs, versus 29.8 GFLOPs for BiggerGait*. Removing the need for external preprocessing does not make it cheaper than every RGB baseline.

## Limitations & Future Work

- Errors in external structural estimation have moved from inference inputs to training targets, not disappeared. In Appendix Table A7, eroding the structural labels reduces CCPG CL from 91.9% to 86.8%, indicating a material dependence on label quality.
- Silhouettes and parsing primarily constrain spatial structure within frames; the sequence encoder must still represent change over time. The appendix already compares skeletons and optical flow as alternative targets. A more discriminating follow-up would test whether explicit dynamic supervision improves temporal features beyond spatial supervision in non-identity movement benchmarks.
- The scores come from fixed public benchmarks. They do not establish reliability, fairness, or privacy in real-world settings, and this note does not extrapolate them to identifying people in practice.

## Related Work & Insights

- **vs BiggerGait**: BiggerGait shows that general visual features at different depths can represent gait. SupGait retains its grouping approach and additionally requires intermediate features to encode readable body structure. The no-pretraining comparison in Table 2 supports a benefit from that supervision rather than from additional branches alone.
- **vs XGait**: XGait uses silhouettes and parsing maps as explicit modalities, while SupGait uses them to constrain RGB feature learning. The distinction reaches the model interface: in the paper's benchmark inference, XGait takes structural maps as inputs, while SupGait takes only RGB sequences.

## Rating

- Novelty: 4/5, for moving structural modalities from external inference inputs to training constraints and combining them with feature alignment.
- Experimental Thoroughness: 4/5, for covering multiple benchmarks, source domains, and structural ablations, with conclusions still tied to fixed protocols.
- Writing Quality: 4/5, as the paper and appendix explain the division of labor clearly, although some trend statements need to be qualified against the tables.
- Value: 4/5, for providing comparative evidence on structural supervision for RGB human movement representations.

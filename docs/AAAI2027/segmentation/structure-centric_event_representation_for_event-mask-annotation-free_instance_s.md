---
title: >-
  [Paper Note] Structure-Centric Event Representation for Event-Mask-Annotation-Free Instance Segmentation
description: >-
  [AAAI 2027][Segmentation][Event Cameras] High-frequency RGB supervision and sparse token alignment adapt frozen SAM to event-only inference, reaching 0.45 mIoU on clear RGBE without manual event masks in training.
tags:
  - AAAI 2027
  - Segmentation
  - Event Cameras
  - Instance Segmentation
  - Knowledge Distillation
content_hash: dd025fe97376beea
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/segmentation/structure-centric_event_representation_for_event-mask-annotation-free_instance_s/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/segmentation/structure-centric_event_representation_for_event-mask-annotation-free_instance_s/) for clean math rendering, diagrams, and cross-venue search.

# Structure-Centric Event Representation for Event-Mask-Annotation-Free Instance Segmentation

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.03261](https://arxiv.org/abs/2612.03261)  
**Area**: Segmentation  
**Keywords**: event cameras, instance segmentation, knowledge distillation, structural representation, SAM  
**Web**: [https://en.papernotes.org/AAAI2027/segmentation/structure-centric_event_representation_for_event-mask-annotation-free_instance_s/](https://en.papernotes.org/AAAI2027/segmentation/structure-centric_event_representation_for_event-mask-annotation-free_instance_s/)  

## TL;DR

High-frequency structure from paired RGB images and sparsely aligned teacher features train an event-based SAM without manual event masks, improving overall mIoU from the strongest baseline's 0.41 to 0.45 on the clear RGBE test split.

## Background & Motivation

An event camera reports changes in pixel brightness rather than recording a complete image at fixed intervals. The edges of an object in motion may trigger clear events, but static or low-contrast regions often yield little signal, making entire instances harder to annotate than in RGB images. Existing systems either recover intensity images with methods such as E2VID before applying an image model, or adapt directly to event voxels as ESAM does. Reconstruction can smooth away weak boundaries or fill in texture unsupported by the events; direct adaptation retains sparsity but leaves the model to handle the statistical gap between RGB and event inputs.

There are two distinct gaps: what form the events should take before entering the pretrained Segment Anything Model (SAM), and what features the student should imitate once they are encoded. The motivating observation in Figure 2 is that SAM still produces structured intermediate features from an edge map. This does not imply that it relies on contours alone, but it does suggest that full appearance recovery is unnecessary. Even with a more edge-like input, aligning all RGB tokens one-to-one would still require the student to reproduce texture and background that the events do not reveal.

**Core Idea**: first learn to retain contours useful for segmentation, then use attention on the event side to select which structures to learn from the RGB teacher.

## Method

### Overall Architecture

The Structural Representation module P converts an event window into a three-channel structural map; Spatial Prior Adaptation H injects multiscale information from that map into the frozen SAM encoder. During training, high-frequency maps from paired RGB images directly supervise P, and a frozen RGB teacher encoder supplies features to Sparse Token Alignment A for distillation into the event tokens. At inference time, only P, the encoder with H, and the frozen SAM mask decoder remain; fixed grid prompts produce two-dimensional instance masks in the image plane.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    E["Event window"] --> P["Structural Representation"]
    P --> H["Spatial Prior Adaptation<br/>with frozen encoder"]
    H --> S["Event tokens"]
    S --> D["Frozen decoder<br/>Fixed grid prompts"]
    D --> O["2D instance masks"]
    R["Paired RGB<br/>Training only"] -. "High-frequency supervision" .-> P
    R --> T["Frozen encoder<br/>RGB teacher tokens"]
    T --> A["Sparse Token Alignment"]
    H -. "Event self-attention" .-> A
    A -. "Distillation target" .-> S
```

### Key Designs

**1. Structural Representation: recalibrate event responses instead of recovering intensity**

P divides an event window into 3 temporal bins, accumulates signed polarities per bin, and stacks the maps into a three-channel input $X_E$. The channels represent temporal slices, not colors: they match SAM's input shape without assuming the events contain color information. Lightweight spatial convolutions extract local structure from each slice, a gated recurrent unit (GRU) integrates short-term variation, and a modulation head predicts a scale $S$ and bias $\beta$ for each channel at each pixel. This step is given by supplementary Eq. (14):

$$
R_E = S \odot X_E + \beta.
$$

This input design retains a direct path from the original events: the network can amplify or suppress a response and correct it with a bias instead of synthesizing all pixels from scratch. A fast Fourier transform (FFT) high-pass filter extracts structure from the paired RGB image, and a projection matches the structural map's number of channels and value range. Training against that target rather than raw RGB does not require the event branch to match slowly varying intensity. High frequencies are not exclusive to object boundaries, however, and the filtering-radius study shows that stronger filtering is not necessarily better.

**2. Spatial Prior Adaptation: let frozen SAM tokens query event structure**

The three-channel structural map still differs from natural images; many patches, for example, contain only a few active pixels. H extracts spatial priors at $1/8$, $1/16$, and $1/32$ of the input resolution, projects them to 768 dimensions, and injects them into SAM-B blocks 2, 5, 8, and 11 (using the paper's indices). RGB does not fill in missing events at this stage: the event-side SAM tokens supply queries, and the multiscale priors from the event structural map supply keys and values. Multiscale deformable attention samples and aggregates local evidence at different scales using normalized token-grid coordinates as reference points.

The resulting update is projected and added to the original token rather than replacing it. The residual coefficient in supplementary Eq. (17) starts at 0, so training begins with the encoder unaffected by the residual and learns which structures to emphasize. P defines the input representation; H corrects the residual mismatch in intermediate features without changing the SAM weights. Keeping the mask decoder frozen also retains SAM's learned mask generation capability.

**3. Sparse Token Alignment: restrict teacher aggregation without dropping student tokens**

A uses self-attention from selected event-side SAM blocks, not the deformable attention within H. It averages the self-attention maps across layers and heads, producing one row of relevance scores per event query. It keeps only the top $k$ locations in each row and applies softmax over those locations. The resulting matrix $M_E$ left-multiplies the frozen RGB encoder's teacher tokens $\Phi_I$; the projected features are then compared with the event tokens:

$$
\tilde{\Phi}_I = M_E \Phi_I.
$$

The supplement specifies a $32 \times 32$ grid after resizing, yielding 1024 positions. By default, each row mixes only 64 teacher positions, yet the output still contains 1024 tokens. Sparsity concerns the range of teacher information used for each target, not the spatial grid. Nor does A speed up inference: it is training-only. The event branch chooses which teacher features to use without requiring separately annotated event edges or a hand-designed correspondence rule.

### A Worked Example

Consider a passing car: the front and wheel boundaries may produce strong events, while the flat body panels provide little signal. P adjusts the input using short-term polarity changes, and H lets tokens near a wheel query local contours as well as car-body structure at coarser scales. During training, A mixes just the 64 RGB teacher positions selected by a given event query instead of asking the event branch to match the RGB appearance at the same position. At inference time, there is no RGB input or A; the frozen decoder uses only event tokens and fixed grid prompts to produce masks. This illustrates the mechanism, not a measured result for a single example or tracking across time windows.

### Loss & Training

Training uses synchronized RGB–event pairs without event mask supervision. The structural loss is squared error between the event structural map and the projected high-frequency RGB map. The alignment loss is squared error between the sparsely projected teacher features and student features, normalized by token count (Eqs. (2), (5), and (10), and supplementary Eq. (20)). The former targets the input representation and the latter the SAM features. The paper weights the two with $\lambda$:

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{align}} + \lambda \mathcal{L}_{\mathrm{struct}}.
$$

The SAM encoder and decoder remain frozen, the teacher tokens are detached, and A has no learnable parameters. The supplement reports 15.7K parameters for P and 3.1M for H. RGBE supplies 64,957 clear pairs for training and another 1,000 clear pairs for testing. The reference masks for the clear images and the manual masks for the degraded images are used only for evaluation. The approach removes the need for event masks in training, not for paired data or evaluation annotations.

## Key Experimental Results

### Main Results

The table draws on Tables 1, 2, and 6; gains are absolute differences on the reported scale. Mean intersection over union (mIoU) is the paper's primary metric; aIoU is retained as reported. MVSEC is not used for training. The 200 degraded RGBE samples have masks manually traced on event-voxel visualizations.

| Dataset / split | Metric | Ours | Strongest baseline for this row | Gain |
| --- | --- | ---: | --- | ---: |
| Clear RGBE / All | mIoU | 0.45 | ESAM, EvRepSL+FT: 0.41 | +0.04 |
| Clear RGBE / All | aIoU | 0.59 | ESAM, EvRepSL+FT: 0.55 | +0.04 |
| Clear RGBE / Hard | mIoU | 0.42 | EvRepSL+FT: 0.35 | +0.07 |
| MVSEC / Indoor | mIoU | 0.43 | ESAM: 0.38 | +0.05 |
| MVSEC / Outdoor | mIoU | 0.48 | ESAM: 0.42 | +0.06 |
| Degraded RGBE | mIoU | 0.42 | E2VID+FT: 0.40 | +0.02 |

### Ablation Study

The RGBE module ablation is from Table 3. A “Yes” indicates that the module is enabled.

| Config | P | H | A | mIoU | aIoU |
| --- | --- | --- | --- | ---: | ---: |
| (a) | No | No | No | 0.26 | 0.43 |
| (b) | Yes | No | No | 0.30 | 0.41 |
| (c) | No | Yes | No | 0.34 | 0.47 |
| (d) | Yes | No | Yes | 0.38 | 0.50 |
| (e) full model | Yes | Yes | Yes | 0.45 | 0.59 |

### Key Findings

- On the Hard RGBE split, the method reaches 0.42 mIoU versus 0.35 for the strongest baseline. On Easy, it ties ESAM at 0.49 (Table 1). The benefit is concentrated in harder scenes rather than uniform across splits.
- P alone raises mIoU from 0.26 to 0.30 but lowers aIoU from 0.43 to 0.41. Adding A on top of P raises mIoU and aIoU by 0.08 and 0.09, respectively; adding H to that configuration raises them by another 0.07 and 0.09. Table 3 is not a full factorial experiment, so it cannot rank all modules by independent contribution.
- Configuration (d) in Table 3 enables A without H, but the supplement's default A reads self-attention from ViT blocks that also serve as H injection points. The paper does not separately describe how the maps were collected for (d). The results can be compared without assuming implementation details.
- In Table 4, filtering radii of $0$, $1/8$, and $1/2$ yield mIoU of 0.41, 0.45, and 0.30, respectively. In Table 5's shared framework, 15.7K counts only P's representation parameters, while 94.9 ms is the reported latency for the entire segmentation pipeline in that row. A small input module does not imply a small end-to-end cost.

## Highlights & Insights

- RGB serves separately as a source of structural targets and as a feature teacher, addressing input form and intermediate features. A representation can be swapped while retaining the frozen backbone and shared decoder in the controlled setting, making the comparisons in Tables 5 and 7 easier to interpret.
- Letting the student select teacher features does not make the student's predictions ground truth. The idea could transfer to other sparse-input distillation problems, but attention should be independently checked to see whether it locates observable structure.
- The supplement offers smoothing in reconstruction and attention dilution under sparse inputs as mechanistic explanations. The boundary-gradient relation is explicitly a heuristic, not a strict bound. The attention argument shows that inactive locations still enter the normalization, not that they always take substantial attention mass.

## Limitations & Future Work

- P aggregates short-term information within a window, but independent window inference cannot guarantee consistent instance IDs across frames. Supplementary Figure 14 shows mask colors switching. Cross-window mask propagation or lightweight memory could be tested for temporal consistency without introducing event masks in training.
- Training still needs synchronized RGB–event pairs. Reweighting teacher features cannot create evidence for objects whose contours are barely visible in the events. Stratifying evaluation by event density and synchronization error could identify where the method fails.
- The supplement provides qualitative visualizations for DSEC and DDD17, not quantified evidence of cross-resolution gains. The degraded test set has only 200 manually annotated samples, and noise can make boundaries ambiguous.

## Related Work & Insights

- **vs E2VID**: E2VID generates intensity images; this method learns a structural map for SAM. Table 5 fine-tunes the two representations in the same framework, making it a comparison of segmentation and representation cost, not a ranking of image reconstruction quality.
- **vs ESAM**: ESAM reuses SAM on events through weighted adaptation of pivotal tokens. This method redesigns the input first, then uses multiscale residuals for feature adaptation and sparse teacher projection for distillation. Table 7 also shows a benefit from changing only the input under the ESAM adaptation strategy, so gains are not limited to the combination of H and A.

## Rating

- Novelty: 4/5. Combines high-frequency structural supervision and event-driven teacher projection in one transfer pipeline.
- Experimental Thoroughness: 4/5. Reports main comparisons, module ablations, and cross-dataset tests, although some transfer evidence is qualitative only.
- Writing Quality: 4/5. The main text and supplement clarify the roles of the three modules but leave some ablation details unspecified.
- Value: 4/5. Enables event instance segmentation without manual training masks but does not yet maintain stable instance IDs across frames.

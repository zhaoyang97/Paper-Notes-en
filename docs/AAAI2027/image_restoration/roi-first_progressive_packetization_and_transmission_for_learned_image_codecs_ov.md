---
title: >-
  [Paper Note] ROI-First Progressive Packetization and Transmission for Learned Image Codecs over Erasure Channels
description: >-
  [AAAI 2027][Interpretability][Learned image compression] PASG uses deterministic replay to send regions of interest first without retraining, gaining 2.72 dB in high-saliency ROI PSNR halfway through the main protected LoRa trial.
tags:
  - AAAI 2027
  - Interpretability
  - Learned image compression
  - Progressive transmission
  - Deterministic replay
date: 2026-12-10
content_hash: eb088bcf6f794d48
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_restoration/roi-first_progressive_packetization_and_transmission_for_learned_image_codecs_ov/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_restoration/roi-first_progressive_packetization_and_transmission_for_learned_image_codecs_ov/) for clean math rendering, diagrams, and cross-venue search.

# ROI-First Progressive Packetization and Transmission for Learned Image Codecs over Erasure Channels

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.09786](https://arxiv.org/abs/2612.09786)  
**Code**: [https://github.com/aalance/PASG](https://github.com/aalance/PASG)  
**Area**: Image Restoration  
**Keywords**: learned image compression, region of interest, progressive transmission, deterministic replay, unequal error protection  
**Web**: [https://en.papernotes.org/AAAI2027/image_restoration/roi-first_progressive_packetization_and_transmission_for_learned_image_codecs_ov/](https://en.papernotes.org/AAAI2027/image_restoration/roi-first_progressive_packetization_and_transmission_for_learned_image_codecs_ov/)  

## TL;DR

PASG uses deterministic replay to align entropy-coding contexts after reordering, letting a frozen image codec recover the region of interest (ROI) first; in the principal LoRa campaign, it gained 2.72 dB in high-saliency ROI PSNR at half airtime when both delivery orders used windowed unequal error protection.

## Background & Motivation

Learned image codecs commonly use a hyperprior to supply a coarse latent distribution and then refine it with previously decoded latents. The more useful that autoregressive context is, the harder it is to cut the entropy stream at arbitrary points: if the receiver misses a predecessor symbol, it may not be able to reproduce the sender's integer probability tables, even if the later bytes arrive. A packet loss can therefore make later data undecodable rather than merely removing some image detail.

DPICT and CTC deliver a whole-image preview early and refine the whole image with later data. In narrowband monitoring, however, the receiver may prefer to see the object clearly before improving the background. Moving already coded bytes for that region to the front of the queue does not work because they were coded against their original context. This paper instead changes how a frozen codec's stream is packaged, without training a new ROI representation.

**Core idea: re-encode each group using only state that the receiver can reconstruct, then send groups in saliency order and protect the packets whose loss would block further decoding.**

## Method

### Overall Architecture

A frozen encoder turns an image into a hyperprior and main latents. The pipeline applies ROI-first grouping, deterministic replay packetization, unequal error protection, and prefix reconstruction: it orders the groups, creates a separate entropy stream for each, and feeds the certified prefix plus estimates for the missing positions to the frozen synthesis decoder. All arrows below represent inference or transmission, not training supervision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image and encoded latents"] --> B["ROI-first grouping"]
    B --> C["Deterministic replay packetization"]
    C --> D["Unequal error protection"]
    D -->|Frames arriving over an erasure channel| E["Prefix reconstruction"]
    E --> F["Progressively reconstructed image"]
```

### Key Designs

**1. ROI-first grouping: reach full slice depth in the high-saliency region first**

MDSAM supplies the saliency map. The TCM analysis transform downsamples by a factor of 16, so a tile of $4\times4$ latent grid positions covers $64\times64$ image pixels. The sender averages saliency over each tile, ranks the tiles, and divides them into high-, mid-, and low-priority regions in a $3:5:8$ ratio. The serialized priority map is 35 bytes in the default configuration. Inaccurate saliency spends early budget on the wrong locations but does not desynchronize entropy decoding as long as both sides have the same priority map.

TCM uses 5 channel-autoregressive slices. Spatial symbols within the same region and slice form one group, yielding 15 data groups. The control streams—the header, priority map, and hyperprior—go first, followed by the high-, mid-, and low-priority regions, each in increasing slice order starting at 0. Every schedule prefix therefore covers a contiguous run of slices starting at 0 for each tile. That does not imply that all ground-truth predecessors across tiles have arrived: replay fills those gaps, and slice contiguity is not closure under the full dependency graph.

**2. Deterministic replay packetization: never use uncommitted values to build the coding context**

The sender makes a separate rANS stream for each group, but independent framing does not make entropy contexts independent. The endpoints start from committed groups and the same quantized hyperprior, then construct the pre-group replay tensor in a fixed topological order over the acyclic dependency graph. Committed symbols keep their decoded values; other positions are filled recursively with quantized conditional means given their replayed parents. The endpoints derive finite-precision integer cumulative distribution function (CDF) tables from that pre-group tensor. Even true symbols in the current group are excluded from context construction until the receiver decodes and commits the complete group. Mean quantization, CDF conversion, traversal order, and symbol order must match.

Theorem 1 starts the induction with an empty committed set at both endpoints. A shared hyperprior and an identical committed state give the same pre-group replay tensor and hence the same ordered integer CDF tables. A complete, independently framed rANS stream recovers the symbols written by the sender, establishing the shared state for the next group. The theorem guarantees bit-exact recovery of PASG's encoded symbols in a replay-valid prefix. It neither allows skipping a gap to decode any received group nor guarantees elementwise equality with the stock TCM reconstruction.

**3. Unequal error protection: protect the packets that gate the prefix within a fixed airtime budget**

Independent frames do not eliminate inter-group dependencies: an early missing frame can block later groups that arrived in full. The highest-priority class contains the control streams and slice 0 of each region; subsequent slices in the high-, mid-, and low-priority regions form the other three classes. The good, medium, and bad protection profiles cap the total number of sends for the four classes at $(1,1,1,1)$, $(3,3,2,1)$, and $(4,4,2,1)$, respectively, including the first send.

Eligible missing frames are retried within a window. The protocol pays for those retries by dropping unsent low-priority tail frames rather than increasing the protected scheme's airtime budget. It gives up some late refinement for a better chance of retaining a longer decodable prefix. Stronger protection changes the allocation of limited airtime; it does not guarantee delivery.

**4. Prefix reconstruction: synthesize jointly from decoded values and estimates**

The receiver discards frames that fail the cyclic redundancy check (CRC), checks the control data and group descriptors, and accepts only the longest valid prefix before the first incomplete group. It commits decoded values after each group, fills the remaining positions by the replay rule, and passes the resulting full-shape latent tensor to the frozen decoder. Joint synthesis avoids having to stitch decoded and estimated regions in pixel space.

Given the replay context, the unquantized conditional mean minimizes conditional squared error for an individual latent. The method uses its deterministically quantized counterpart. This motivates the completion rule without implying that it optimizes whole-image PSNR after nonlinear decoding or that PSNR rises monotonically with the number of groups.

### A Worked Example

Suppose the control streams and high-saliency slices 0 and 1 are complete, but slice 2 is missing a frame. Even if slice 3 is complete, the receiver holds it back. It replays from an empty committed state to decode the first group and uses that group's true values to replay the next context. Only two high-saliency slices then use decoded values; other positions still use conditional means. Once slice 2 is complete, the prefix can extend through slice 3. This illustrates the protocol rather than reporting an experimental case.

## Key Experimental Results

### Main Results

Clean-channel experiments cover Kodak-24, DIV2K-valid (100 images), and CLIC2020-valid (102 images). Primary erasure comparisons use the mean one-send TCM session airtime $R_0$ for each image and channel, with paired erasure traces and the same absolute airtime budget. $Q_{\mathrm{gray}}$ is high-saliency ROI PSNR with a common gray reconstruction on failures; $Q_{\mathrm{succ}}$ scores successful trials only. $T_{28}$ is the smallest tested budget at which the former reaches 28 dB.

This subset of Table 3 covers Kodak-24, 100 trials per image and channel, and the bad protection profile; quality columns are at $1.0R_0$. Full-stream sizes and endpoint quality vary by codec, so this measures usefulness at fixed transmission budget rather than ranking endpoints at equal bitrate.

| Method | PER 0.15: $T_{28}/R_0$ | PER 0.15: $Q_{\mathrm{gray}}$ (dB) | Severe Gilbert–Elliott: $T_{28}/R_0$ | Severe Gilbert–Elliott: $Q_{\mathrm{gray}}$ (dB) |
|---|---:|---:|---:|---:|
| TCM uniform | 1.3 | 23.25 | 1.3 | 23.61 |
| DPICT | 0.5 | 29.88 | 0.5 | 29.45 |
| CTC | 0.7 | 30.87 | 0.7 | 30.62 |
| VaM-PIC (oracle upper bound for non-nested streams) | 0.7 | 31.76 | 0.7 | 31.23 |
| PASG | 0.5 | 34.97 | 0.5 | 34.28 |

In the principal real LoRa campaign on Kodak-24, using windowed unequal error protection for both orders raised halfway high-saliency ROI PSNR from 25.41 dB for uniform delivery to 28.13 dB for ROI-first delivery. The paired gain was 2.72 dB (95% confidence interval [+1.99, +3.40] dB), and both ended at 29.41 dB. Table 4 uses half of each session's own airtime and handles failures differently from the common-gray simulation protocol.

### Ablation Study

Table 2 keeps the decoded groups fixed and changes only how missing latents are filled before synthesis. These are whole-image PSNR values (dB) on Kodak-24, not comparisons of re-encoding or transmission protection.

| Completion Rule | High-Saliency Slice 0 | Full High-Saliency Region | Full High- and Mid-Saliency Regions |
|---|---:|---:|---:|
| Zero filling | 13.75 | 14.75 | 17.14 |
| Global mean | 16.53 | 14.86 | 17.62 |
| Neighbor filling | 17.69 | 15.87 | 19.50 |
| Quantized conditional mean | 22.86 | 23.41 | 26.89 |

### Key Findings

- In Figure 3, compared with uniform delivery on the same frozen TCM codec, PASG gains 6.1–7.1 dB in clean-channel high-saliency ROI BD-PSNR at a cost of 2.0–2.5 dB in whole-image BD-PSNR. The schedules prioritize different regions; the whole-image rate–distortion curve does not shift uniformly upward.
- The gains do not hold in all erasure settings. In Appendix Table S7, under PER 0.30 with medium protection at $1.0R_0$, the PASG–CTC difference in $Q_{\mathrm{gray}}$ is −0.07 dB, with a 95% confidence interval of [−1.31, +1.00] dB.
- Table 7 scores human-annotated COCO boxes not used by the scheduler: at 25% airtime on the clean channel, ROI PSNR is 4.65 dB higher than with uniform delivery. Main-text Table 6 describes DeepGaze IIE as an alternative scoring ruler, but Appendix Table S18 explicitly uses it for both scheduling and scoring. The appendix test does not isolate a change of scoring masks with scheduling held fixed.

## Highlights & Insights

- Entropy-coder synchronization, prefix completeness, and image usefulness are separate questions. Received symbols are decoded exactly, while missing positions are estimated; this distinction makes it possible to say what a retry buys.
- Group granularity determines how much received data can become a decodable prefix. Appendix Table S17 compares against Tier under identical transmission conditions, where a region must arrive in full to be certified. Per-slice certification gains 3.05–3.18 dB in high-saliency ROI quality across 4 paired settings.

## Limitations & Future Work

- The method needs exposed acyclic entropy dependencies, an interface for independent framing or re-encoding, and a common numerical protocol. TCM has complete validation; MLIC++ requires interface adaptation, WACNN removes support attention from the entropy network, and HPCM is tested only at the root rather than fully integrated.
- On Kodak-24, Table 1 reports a 0.88% coding overhead from grouping and the map (excluding physical-frame headers and other transmission costs), and full A100 decoding rises from 0.15 s to 0.32 s. Appendix Table S11 also notes that replay means and native-context means differ, changing mean-relative quantization. Similar rate–distortion endpoints do not imply identical pixels.
- Useful follow-up tests would check integer CDF consistency across devices and identify which task-specific ROIs and channel conditions make fixed protection profiles fail. The very weak link in Appendix Run C does not match airtime across policies, so it cannot serve as a fixed-budget causal comparison.

## Related Work & Insights

- **vs DPICT / CTC**: These codecs progressively refine the image through trit-planes in purpose-trained streams. PASG rearranges spatial content from a frozen codec to prioritize the target region, at the cost of lower whole-image quality at some prefixes.
- **vs conventional layered unequal error protection**: Conventional schemes assign redundancy to existing layers. PASG must first synchronize entropy contexts for the new groups so that protected, complete prefixes can actually be decoded.

## Rating

- Novelty: 4/5. Shared conditional-mean completion serves as entropy-coding state rather than only receiver-side filling.
- Experimental Thoroughness: 4/5. Includes paired simulation, real-link validation, and completion controls, but full cross-backbone erasure evidence remains limited.
- Writing Quality: 4/5. The synchronization theorem has a clear scope, but the independent saliency-scoring protocol could be stated more clearly.
- Value: 4/5. Relevant to image delivery systems that can re-encode, need the target region before its background, and are costly to retrain.

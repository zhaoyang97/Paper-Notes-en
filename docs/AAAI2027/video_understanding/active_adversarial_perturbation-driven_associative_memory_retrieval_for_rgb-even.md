---
title: >-
  [Paper Note] Active Adversarial Perturbation-driven Associative Memory Retrieval for RGB-Event Visual Object Tracking
description: >-
  [AAAI 2027][Video Understanding][Single-Object Tracking] APRTrack separates sensor loss from local occlusion in training and selectively retrieves historical features, leading center precision among the reported comparisons on four RGB-event benchmarks.
tags:
  - AAAI 2027
  - Video Understanding
  - Single-Object Tracking
  - RGB-Event Vision
  - Associative Memory
content_hash: f70be46243d16111
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/video_understanding/active_adversarial_perturbation-driven_associative_memory_retrieval_for_rgb-even/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/video_understanding/active_adversarial_perturbation-driven_associative_memory_retrieval_for_rgb-even/) for clean math rendering, diagrams, and cross-venue search.

# Active Adversarial Perturbation-driven Associative Memory Retrieval for RGB-Event Visual Object Tracking

**Conference**: AAAI 2027 (acceptance reported by the authors)  
**arXiv**: [2606.26455](https://arxiv.org/abs/2606.26455)  
**Area**: Video Understanding  
**Keywords**: single-object tracking, RGB-event vision, missing modalities, associative memory, Hopfield retrieval  
**Web**: [https://en.papernotes.org/AAAI2027/video_understanding/active_adversarial_perturbation-driven_associative_memory_retrieval_for_rgb-even/](https://en.papernotes.org/AAAI2027/video_understanding/active_adversarial_perturbation-driven_associative_memory_retrieval_for_rgb-even/)  

## TL;DR

APRTrack trains separately for whole-modality loss and local occlusion, selectively supplements target evidence with historical frames during tracking, and achieves the highest reported center precision (PR) on all four RGB-event benchmarks in the comparison.

## Background & Motivation

Single-object tracking starts from a box in the first frame and follows that same instance through later frames. RGB provides color and texture but suffers in low light, overexposure, or motion blur. Event cameras record brightness changes and capture fine motion cues, but a stationary or slow target may yield very few events. Connecting both streams does not guarantee that each frame contains useful evidence in both.

Incomplete observations take different forms. If an entire modality becomes unreliable, the remaining stream must support localization on its own. If only part of the target is occluded, visible structure may still identify the instance and make its history useful. Routinely stacking both degradations in training can remove the very cues that would let the tracker find a useful past observation. At the other extreme, unconditional retrieval can mistake background or outdated appearances for the current target.

**Core Idea**: Train for the two types of missing evidence on separate paths, then use history as a target-constrained supplement whose influence depends on the match, rather than as a replacement for the current frame.

## Method

### Overall Architecture

APRTrack receives template and current search regions from both RGB and event inputs. Events are stacked over a fixed time window to form images, then converted to patch tokens with positional information as in the RGB branch. During training, Hierarchical Missing-Data Routing organizes the search tokens, and the local-missing branch learns to use history through Footprint-Guided Retrieval and Gated Residual Fusion. At inference, the training degradations are disabled, but the two compensation steps remain active. A shared Transformer models template–search relationships; after the streams are fused, the tracking head predicts current target responses and a bounding box.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["RGB and event tokens"] -->|Training| B["Hierarchical<br/>Missing-Data Routing"]
    B -->|Local missing data| C["Footprint-Guided<br/>Retrieval"]
    B -->|Clean or modality branch| E["Shared encoder<br/>and tracking head"]
    A -->|Inference: current search| C
    M["Past search-frame memory"] --> C
    C --> D["Gated Residual Fusion"]
    D --> E
    A -->|Template| E
    E --> F["Current target box"]
```

### Key Designs

**1. Hierarchical Missing-Data Routing: Assign training samples by the extent of missing evidence**

Routing operates on search samples, not entire sequences. The clean branch keeps current features as a reference for ordinary template matching. The modality branch models the loss of an entire stream but leaves at least one stream available, so the objective is still to locate the specified instance from current evidence. The spatial branch models a contiguous missing region rather than scattered gaps across the image: the missing area should be spatially coherent while leaving some recognizable target structure. “Adversarial perturbation” here refers to an internal representation-learning mechanism that increases training difficulty.

Routing also controls access to history. The clean and modality branches do not use historical compensation, so the modality branch cannot sidestep its single-stream localization objective by relying on memory. The spatial branch learns to supplement missing local evidence from earlier frames. The modality branch progresses from mild degradation to full training strength so the shared backbone first learns useful matching. Inference neither applies the training degradations nor requires an input label for the type of missing data.

**2. Footprint-Guided Retrieval: Inspect the match distribution before reading cross-modal history**

The memory stores paired RGB and event tokens for past frames, together with soft masks derived from target boxes. To supplement RGB, current event tokens are compared with historical event keys to find corresponding locations, and the values come from RGB features at those same locations. The direction is reversed to supplement events. This separates the stream used to find a match from the information read back, without assuming that RGB texture and event responses are directly comparable under the same similarity function.

Before calibration, the model estimates a distribution of match probabilities over the historical keys: the association footprint. Normalized entropy describes the spread of the distribution, while the maximum probability measures the strongest match. A sharp peak need not be the target, and its height alone does not describe the other candidates. The two statistics jointly reweight the query channels; the footprint itself does not read the memory values. Let $\widetilde Q$ denote the calibrated query, $K$ the historical keys from the same modality, and $V$ the paired historical values from the other modality. The actual read is:

$$
\widehat X = \operatorname{Softmax}\!\left(\beta\widetilde QK^\top+B_{\mathrm{roi}}\right)V.
$$

Here $\beta$ controls the sharpness of the association distribution. The region-of-interest bias $B_{\mathrm{roi}}$ is derived from the historical soft masks: entries near the target have a bias close to zero, while background entries receive a negative bias. Channel calibration changes which features determine the match; the region bias changes which historical locations are likely to be read. The bias is not a hard crop and cannot guarantee that the mask is correct.

**3. Gated Residual Fusion: Distinguish the history found from the history worth using**

Even a match to the correct past appearance may be unsuitable after a change in pose or scale. FCHR estimates a gate for each token from the current token, the difference between the retrieved and current features, and their interactions. When retrieval is inconsistent with the current state, the gate limits the historical correction instead of letting it overwrite the observation.

$$
Y = X + \Omega(X,\widehat X)\odot(\widehat X-X).
$$

Here $X$ is the current token and $\Omega$ is the fusion gate. When the gate is near zero, the output stays close to the observation; regions that need compensation can rely more heavily on history. This does not duplicate the association footprint: the footprint adjusts matching before the read, whereas the gate controls the correction afterward.

### A Worked Example

Consider a toy car moving behind a foreground object. Part of the car is hidden, but its visible outline still generates events. To supplement RGB, the tracker can use those responses to match locations in earlier event observations, while downweighting historical background with the target mask. It reads back the paired RGB features, not the event outline itself, and can retain more of the current observation where the car remains clear. The fused representation is used to locate the car's box, not to produce a deoccluded image. This illustrates the mechanism; it is not a separate measurement from the paper.

### Loss & Training

The head follows OSTrack's prediction setup and optimizes L1 and GIoU box losses and a focal loss for target responses, weighted 5.0, 2.0, and 1.0, respectively. Training and testing are conducted separately for each benchmark. The shared backbone is HiViT-B with MAE initialization, and the new modules are randomly initialized. Hierarchical Missing-Data Routing is used during training; among the added mechanisms, only memory updates and compensation remain active at inference. The ablation on the number of training search frames is therefore not a direct ablation of inference memory capacity.

## Key Experimental Results

### Main Results

Each metric is compared with the strongest result listed for that metric, which need not come from the same tracker. SR measures box overlap quality, PR measures center localization accuracy, and NPR uses normalized center errors to account for target scale. Differences are in points.

| Dataset | Metric | Ours | Strongest listed comparison | Difference |
|---|---|---:|---|---:|
| FE108 (Table I) | SR / PR | 65.1 / 97.0 | MamTrack 66.4 / AMTTrack 95.9 | −1.3 / +1.1 |
| COESOT (Table II) | SR / PR | 68.3 / 84.0 | AMTTrack 68.8 / AMTTrack 82.9 | −0.5 / +1.1 |
| VisEvent (Table III) | SR / PR | 60.0 / 79.4 | SEATrack 60.3 / AMTTrack 78.1 | −0.3 / +1.3 |
| FELT (Table IV) | SR / PR / NPR | 55.3 / 70.1 / 66.6 | SUTrack and XTrack 55.1 / AQATrack 69.1 / AMTTrack 65.7 | +0.2 / +1.0 / +0.9 |

On FE108, COESOT, and VisEvent, APRTrack improves center precision without exceeding the strongest listed result for box overlap (SR). It leads on all three FELT metrics. Against AMTTrack alone, the FELT differences are +0.5, +2.2, and +0.9 points, distinct from comparing with the strongest result for each metric individually.

### Ablation Study

The table reorganizes the COESOT results in Table V. MPL and SPL are the modality and spatial degradation layers, respectively; HR is Hopfield retrieval and FC is footprint-guided channel calibration. Parameter counts are for training, whereas FLOPs are for inference.

| Config | SR | PR | NPR | Training parameters | Inference FLOPs |
|---|---:|---:|---:|---:|---:|
| Baseline | 66.3 | 81.2 | 79.4 | 70.65M | 56.87G |
| MPL only | 67.8 | 83.3 | 81.4 | 70.79M | 56.87G |
| SPL only | 66.2 | 82.0 | 79.9 | 70.66M | 56.87G |
| SPL + HR | 66.5 | 82.5 | 80.7 | 80.65M | 78.22G |
| SPL + HR + FC | 67.5 | 83.6 | 81.7 | 81.73M | 78.50G |
| Full model | 68.3 | 84.0 | 82.0 | 81.86M | 78.50G |

| COESOT routing configuration (Table VIII) | SR | PR | NPR |
|---|---:|---:|---:|
| Both degradations on the same samples | 64.0 | 80.5 | 79.4 |
| Hierarchical routing without clean branch | 67.6 | 83.4 | 81.5 |
| Hierarchical routing with clean branch, no progressive schedule | 68.2 | 83.6 | 81.7 |
| Hierarchical routing with clean branch and progressive schedule | 68.3 | 84.0 | 82.0 |

### Key Findings

- SPL alone raises PR by 0.8 points but lowers SR by 0.1 points. Adding FC to SPL + HR raises SR, PR, and NPR by 1.0, 1.1, and 1.0 points, respectively. These increments are conditional on the comparison configuration and are not independently additive component gains.
- In Table VIII, hierarchical routing without a clean branch still improves on stacking by 3.6, 2.9, and 2.1 points on the three metrics. The combination of a clean branch and progressive scheduling scores highest.
- In the training-history comparison in Table VII, 3 search frames (the current frame and two earlier frames) achieve 83.6 PR, versus 82.6, 82.2, and 82.2 with 2, 4, and 5 frames. This result applies to the tested training contexts and does not imply that smaller online memory is necessarily better.
- The event branch has a higher mean fusion gate than the RGB branch in Figure 4. Gate magnitudes do not establish that retrieved features are more accurate; the authors interpret the trend as a greater need for compensation when event signals are sparse under weak motion.

## Highlights & Insights

- Whole-stream loss requires the remaining modality to work alone, whereas partial loss leaves structure that can be used to find history. Training the two capabilities separately is more targeted than treating every degradation as the same regularizer.
- The historical region bias, channel calibration, and residual gate control candidate locations, how they match, and the magnitude of the correction, respectively. For other tasks with paired temporal sensors, these decisions warrant separate evaluation rather than an all-or-nothing comparison of memory usage.

## Limitations & Future Work

- Aggregate benchmark results do not isolate natural occlusion, whole-stream loss, or their co-occurrence. Training separately on each dataset also leaves cross-dataset zero-shot performance untested. SR, PR, and recovery from drift could be reported by annotated visibility and sensor availability.
- The region-of-interest bias depends on historical target boxes. Persistent drift can yield a low-entropy match to the wrong instance; temporal consistency or reliability flags could help determine when to skip a memory update.
- Inference cost rises from 56.87G to 78.50G FLOPs, and the paper reports 31 FPS on FELT on an RTX 2080 Ti. Throughput on one device does not substitute for memory use on long sequences or latency on edge hardware.

## Related Work & Insights

- **vs AMTTrack**: Both use associative memory to exploit earlier frames, but APRTrack emphasizes whether memory can be accessed reliably from incomplete current observations and how much of a match should be used.
- **vs MamTrack**: MamTrack encodes long-term context using a state-space model. APRTrack explicitly associates a current query with historical locations and reads the paired modality from those locations. The two methods lead on different metrics in Table I, showing that center accuracy and box overlap need not improve together.
- **vs OSTrack**: APRTrack retains template–search relation modeling and the localization output format. Its additions precede the shared backbone and change the search representation, not the definition of the single-object tracking output.

## Rating

- Novelty: 4/5. Combining missing-data routing with constrained cross-modal memory addresses specific failure modes in tracking.
- Experimental Thoroughness: 4/5. Four benchmarks and component and routing analyses are useful, but evaluation is not broken down by natural missing-data type.
- Writing Quality: 4/5. The method is easy to relate to the ablations, although online memory update boundaries are not fully explained.
- Value: 4/5. Separating relevant history from history worth using can inform other temporal fusion tasks.

---
title: >-
  [Paper Note] TRACE: Training-Free Visual Anomaly Detection and Root-Cause Explanation for Multivariate Time Series
description: >-
  [AAAI2027][Time Series][Multivariate Time Series] TRACE renders joint states as trajectories, scores them against normal references, and ranks variables for investigation, achieving 0.436 VUS-PR on TSB-AD-M.
tags:
  - AAAI2027
  - "Time Series"
  - Multivariate Time Series
  - Trajectory Rendering
  - Root-Cause Explanation
content_hash: 973dce4d89c756cf
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/time_series/trace_training-free_visual_anomaly_detection_and_root-cause_explanation_for_mult/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/time_series/trace_training-free_visual_anomaly_detection_and_root-cause_explanation_for_mult/) for clean math rendering, diagrams, and cross-venue search.

# TRACE: Training-Free Visual Anomaly Detection and Root-Cause Explanation for Multivariate Time Series

**Conference**: AAAI2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.10987](https://arxiv.org/abs/2612.10987)  
**Code**: [https://github.com/dfki-av/TRACE](https://github.com/dfki-av/TRACE)  
**Area**: Time Series  
**Keywords**: multivariate time series, anomaly detection, trajectory rendering, normal-reference retrieval, root-cause explanation  
**Web**: [https://en.papernotes.org/AAAI2027/time_series/trace_training-free_visual_anomaly_detection_and_root-cause_explanation_for_mult/](https://en.papernotes.org/AAAI2027/time_series/trace_training-free_visual_anomaly_detection_and_root-cause_explanation_for_mult/)  

## TL;DR

TRACE renders multivariate windows as bundles of joint-state polylines, detects anomalies by comparing them with normal references using a frozen vision encoder, and uses a frozen vision-language model to rank variables in flagged windows, reaching 0.436 VUS-PR on TSB-AD-M.

## Background & Motivation

In routine equipment monitoring, every sensor reading can fall within its usual range even when the readings taken together depart from normal operation. Per-channel plots reveal individual changes but leave the reader to reconstruct dependencies across separate views. MLLM4TS combines channel plots and fine-tunes a multimodal model; TRACE asks whether those dependencies can instead be drawn directly so a pretrained vision encoder can compare normal and anomalous behavior without adaptation.

That choice introduces a second problem: placing related variables side by side makes a joint anomaly visible as a change in the trace bundle, but it becomes harder to assign a high-scoring image region to any one variable. Detection asks whether the readings deviate jointly; diagnosis asks which readings to inspect first. The evidence needed for the two tasks has different granularity.

**Core idea**: Detect anomalies using joint geometry, then retrieve a similar normal window for each alarm and combine paired images for whole-window context with per-variable statistics for named leads.

## Method

### Overall Architecture

The inputs are multivariate sliding windows and reference windows from normal operation. Dependency-Aware Rendering turns both sets of windows into comparable images, and Nearest-Patch Scoring produces per-timestep anomaly scores. Alarms that exceed the deployment threshold proceed to Reference-Based Explanation, which ranks variables for investigation; the detection benchmark evaluates continuous scores without that threshold.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Test and normal windows"] --> B["Dependency-Aware Rendering"]
    B --> C["Nearest-Patch Scoring"]
    C --> D["Per-timestep anomaly scores"]
    C -->|Flagged windows| E["Reference-Based Explanation"]
    B -->|Whole-window images| E
    E --> F["Ranked variables to investigate"]
```

### Key Designs

**1. Dependency-Aware Rendering: make variable relationships visible between adjacent axes**

The horizontal axis indexes variables, not time. The readings at each timestep form one polyline across the variables; the window's polylines are overlaid in one partially transparent color to show the joint states. Each channel is scaled with the minimum and maximum from normal references and clipped to the unit interval. Values beyond the normal range reach the edge of the image, but the rendering cannot show how far beyond it they went. If there are more than 96 variables, the lowest-variance channels are dropped, potentially discarding information from those channels.

Axis order is determined by relationships in the normal data: $1-|\rho|$ converts Pearson correlation to a dissimilarity, and the renderer uses the leaf order of an average-linkage hierarchical clustering. Both strongly positive and strongly negative correlations can thus place variables close together, making their joint states visible in segments between adjacent axes. The order of the axes is not causal. The uniform overlay does not preserve the order of timesteps within the window; it preserves the joint states visited and the geometry of their overlap.

**2. Nearest-Patch Scoring: aggregate local deviations into per-timestep scores**

Frozen CLIP ViT-L/14 produces 256 patch embeddings per $224\times224$ image. All normal windows are rendered and encoded in the same way, and their $\ell_2$-normalized patch embeddings go into memory without coreset subsampling. For a normalized test patch $\hat p_i$, the method finds the highest cosine similarity in the normal patch bank $\mathcal M$ and measures deviation from normal geometry as follows:

$$
a_i = \frac{1-\max_{\hat q\in\mathcal M}\hat p_i^{\top}\hat q}{2}.
$$

Different patches from the same test window can match different normal windows, unlike the explanation stage, which retrieves one whole-window reference. The window score averages patch scores rather than taking their maximum, because trace bundles can change across many image regions at once. Averaging the scores from windows covering each timestep maps the image-level deviations back to the timeline. Localization comes from overlapping windows, not from recovering within-window order from the image.

**3. Reference-Based Explanation: retrieve by whole-window similarity and attribute using variable-level evidence**

Instead of assigning variables scores directly from the patch heatmap, the explanation stage uses global CLS embeddings from the same encoder to find the normal window with the highest cosine similarity. This reference is a visually similar normal observation, not a counterfactual generated by an intervention. The evidence packet contains the test and reference images, variable means and standard deviations and their signed differences, and the top 20 variables by standardized shift. Let $\Delta_c$ be the test mean minus the reference mean for variable $c$, $\sigma_c^\star$ its reference standard deviation, and $\epsilon$ a floor that prevents a near-zero denominator. The shortlist is ordered by:

$$
z_c = \frac{|\Delta_c|}{\max(\sigma_c^\star,\epsilon)}.
$$

The method compares window-level statistics rather than aligning the two windows timestep by timestep. A change in dispersion remains available even when the mean barely moves. Frozen Qwen2.5-VL-32B reads the packet and returns a variable ranking in constrained JSON. The shortlist is a cue rather than a hard filter in the full-evidence setting. The images convey the extent and shape of the deviation, while the numbers link deviations to named variables. The result guides investigation; it does not prove that the top-ranked variables caused the anomaly.

### A Worked Example

Consider two temperature probes that normally respond together to the same equipment load. Each temperature remains in its normal reference range, but their paired values no longer resemble a normal operating state. The deviation is subtle in separate line charts but changes the shape of the bundle between adjacent axes. If that geometry lacks close matches in the normal patch bank, the window's anomaly score rises.

If the window triggers an alarm, the second stage retrieves a normal window whose whole-window image looks similar. It then compares each probe's mean and dispersion with its reference. If one probe becomes more variable without a change in mean, a ranking based only on standardized mean shift could put it far down the list. The packet preserves the dispersion change for the model to weigh alongside other evidence; that still does not establish a probe fault. This example illustrates the pipeline rather than reproducing an experimental sample.

### Loss & Training

Neither stage updates model weights. What the system needs from the target task is normal reference data and a configuration. The final window length is 100 and stride is 50. The authors report using labels only on the official TSB-AD-M tuning split to compute VUS-PR for configuration selection, and carrying the selected configuration over to SWaT and MSDS. Training-free does not mean reference-free or tuning-free.

## Key Experimental Results

### Main Results

The official TSB-AD-M evaluation covers 180 signals across six domains. The table shows overall detection performance and localization on known events in two datasets. R@3 averages, over events, the fraction of true responsible variables found in the predicted top 3. Localization uses the highest-scoring window within each annotated event and does not account for missed events or false alarms.

| Dataset | Metric | TRACE | Comparator in the paper | TRACE minus comparator |
| --- | --- | ---: | --- | ---: |
| TSB-AD-M | VUS-PR | 0.436 | MMPAD 0.354 | +0.082 |
| TSB-AD-M | VUS-PR | 0.436 | MLLM4TS 0.349 | +0.087 |
| SWaT (32 events) | R@3 | 0.510 | CondAttr-VAE 0.537 | −0.027 |
| MSDS (13 events) | R@3 | 0.961 | CondAttr-UMAP 0.956 | +0.005 |

Tables 1–2 and Sections 4.2–4.3 report TRACE's bootstrap 95% confidence intervals: TSB-AD-M [0.384, 0.491], SWaT [0.344, 0.672], and MSDS [0.885, 1.000]. Both localization intervals contain the listed comparison point estimates, so these results do not establish which method localizes better.

### Ablation Study

| Config | Metric | Result | Note |
| --- | --- | ---: | --- |
| Joint trajectories with dependency ordering | TSB-AD-M VUS-PR | 0.436 | Full detection configuration in Table 3 |
| Joint trajectories with original variable order | TSB-AD-M VUS-PR | 0.415 | Keeps joint trajectories, removes dependency ordering |
| Per-channel line grid | TSB-AD-M VUS-PR | 0.382 | Changes the representation in the same frozen detection pipeline |
| Max pooling | TSB-AD-M VUS-PR | 0.377 | Replaces the window mean with the highest patch score |
| Direct ranking by standardized shift | SWaT R@3 | 0.281 | Table 4; no vision-language model call |
| Model with numeric evidence only | SWaT R@3 | 0.286 | Removes both trajectory images |
| Model with visual evidence only | SWaT R@3 | 0.094 | Removes per-variable statistics and shortlist |
| Model with full evidence packet | SWaT R@3 | 0.510 | Images, per-variable statistics, and shortlist together |

### Key Findings

- With encoding, memory retrieval, and scoring fixed in the ablation, dependency-ordered joint trajectories exceed the per-channel line grid by 0.054 VUS-PR. Joint trajectories in the original order also beat the grid, but ordering the axes by dependency improves the overall result further.
- TRACE has the highest overall detection score but does not win any individual domain. It ranks in the top two in Sensor, Facility, and Medical, the three largest domains. Its overall advantage comes from consistent performance across those domains rather than a sweep.
- On SWaT, attributing variables directly by patch column reaches only 0.220 R@3 (Section 4.5): 51 variable positions share 16 patch columns. The full packet outperforms visual-only and numeric-only inputs. With the candidate space matched, numeric evidence alone still reaches only 0.312 compared with 0.510 for the full packet (Section 4.4, Table S12).

## Highlights & Insights

- Adjacent axes in parallel coordinates turn joint monitoring states into local shapes a vision encoder can compare. The encoder does not need to be retrained to recognize sensors, but the same axis order has to be maintained across test and normal windows.
- Alarm evidence and diagnostic evidence need not share the same granularity. A whole-window normal reference gives operators a concrete comparison, while variable-level statistics let them check whether the ranking agrees with the readings.

## Limitations & Future Work

- Normal references define the scaling, axis order, and patch bank, and also supply the explanation comparator. Poor coverage or changes in operating conditions can make the comparison unrepresentative. False alarms and ranking stability should be tested separately across normal operating regimes.
- Permuting timesteps leaves the joint image unchanged, so the representation does not directly capture anomalies defined solely by event order. A complementary view that preserves time could be tested against those anomalies rather than assuming that another view will always help.
- Explanation quality depends on the frozen vision-language model, and the reported localization assumes known events. Deployment evaluation should measure false alarms, missed events, localization hit rates, and explanation latency in the same alarm pipeline.

## Related Work & Insights

- **vs MLLM4TS**: MLLM4TS fine-tunes a multimodal model on stacked channel plots. TRACE keeps models frozen and uses explicit joint trajectories and normal-reference retrieval. The system comparison cannot assign the gain to freezing alone; the controlled representation ablation is more informative.
- **vs CondAttr**: Both approaches use a similar normal state to help rank anomalous variables. CondAttr draws its references from learned latent spaces; TRACE retrieves with frozen image embeddings and combines visual and numeric evidence. Neither ranking by itself identifies causes.

## Rating

- Novelty: 4/5. Parallel coordinates and patch neighbors are established; the contribution is dependency-based ordering that exposes joint structure and a separate evidence path for explanation.
- Experimental Thoroughness: 4/5. Detection coverage and ablations are substantial, but localization uses few events and does not test the complete alert pipeline.
- Writing Quality: 4/5. Equations, pipeline, and evidence ablations connect clearly, and conditional localization is distinguished from thresholded deployment.
- Value: 4/5. A useful training-free baseline for monitoring tasks with normal recordings but scarce fault labels.

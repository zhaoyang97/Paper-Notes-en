---
title: >-
  [Paper Note] DREP: Diffusion Response and Evolution Profiles for Multivariate Time Series Anomaly Detection
description: >-
  [AAAI 2027][Time Series][Multivariate Time Series] DREP scores timestamps by their diffusion trajectory profiles and reports a mean point-adjusted F1 of 94.95% across five benchmarks.
tags:
  - AAAI 2027
  - "Time Series"
  - Multivariate Time Series
  - Diffusion Inversion
  - Trajectory Profiles
date: 2026-12-09
content_hash: f0ffca11a888f79d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/time_series/drep_diffusion_response_and_evolution_profiles_for_multivariate_time_series_anom/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/time_series/drep_diffusion_response_and_evolution_profiles_for_multivariate_time_series_anom/) for clean math rendering, diagrams, and cross-venue search.

# DREP: Diffusion Response and Evolution Profiles for Multivariate Time Series Anomaly Detection

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.05681](https://arxiv.org/abs/2612.05681)  
**Area**: Time Series  
**Keywords**: multivariate time series, diffusion inversion, trajectory responses, point-wise anomaly scoring  
**Web**: [https://en.papernotes.org/AAAI2027/time_series/drep_diffusion_response_and_evolution_profiles_for_multivariate_time_series_anom/](https://en.papernotes.org/AAAI2027/time_series/drep_diffusion_response_and_evolution_profiles_for_multivariate_time_series_anom/)  

## TL;DR

Instead of scoring multivariate time series by reconstruction error, DREP judges whether responses and their changes along a deterministic diffusion path are normal at each timestamp, reporting a mean point-adjusted F1 of 94.95% across five benchmarks.

## Background & Motivation

Anomalies in multivariate monitoring data need not be large excursions in individual sensors. They can also occur when several variables stop moving together as expected. Forecasting methods such as GDN use prediction discrepancies, reconstruction methods such as OmniAnomaly use reconstruction discrepancies, and ImDiffusion judges anomalies from imputed values. They estimate different quantities, but each interprets an estimation discrepancy as a degree of abnormality. A model that estimates anomalous observations accurately may miss them, while complex but normal behavior may also be difficult to estimate.

A diffusion model makes it possible to query the same input at several noise levels. Figure 1 projects windows from one SMD entity onto a shared coordinate across diffusion states. Normal and anomalous groups already overlap substantially at the last state shown, even though their intermediate paths differ. This example does not prove that all paths can be separated, but suggests that the model's response along the path may provide evidence beyond the reconstruction endpoint. **Core idea**: record model responses and adjacent-state changes along a deterministic inversion path, then score how rare those statistics are at each timestamp under a normal reference distribution.

## Method

### Overall Architecture

The model is trained only on anomaly-free multivariate sliding windows. Once frozen, it performs deterministic trajectory sampling on both normal training windows and test windows. The trajectory response profile and trajectory evolution profile summarize noise predictions and adjacent-state prediction differences, respectively, at each window timestamp. Point-wise normality modeling learns a reference distribution from training descriptors; at inference, scores at retained window positions are mapped back to the original series to produce a score per timestamp, not a label per window or a direct identification of the anomalous variable.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multivariate window"] --> B["Deterministic<br/>Trajectory Sampling"]
    T["Training: normal windows<br/>Learn noise prediction"] -.->|Frozen predictor| B
    B --> C["Trajectory<br/>Response Profile"]
    B --> D["Trajectory<br/>Evolution Profile"]
    C --> E["Point-wise<br/>Normality Modeling"]
    D --> E
    E -->|Test scoring and remapping| F["Point-wise anomaly scores"]
```

### Key Designs

**1. Deterministic Trajectory Sampling: generate reproducible responses for a given window**

Independently drawing noise at successive levels would yield multiple states, but not a fixed route for the same window. DREP uses denoising diffusion implicit model (DDIM) inversion to move from the clean window toward noisier states at increasing diffusion indices. At index zero, the cumulative signal coefficient is close to, but need not equal, one; the paper uses the clean window directly as the numerical initialization. At each step, the frozen model predicts the noise, and the current state and that prediction give an estimate of the clean window. The same prediction is mixed back in with that clean estimate using the next step's coefficients, without drawing additional noise.

In the rescaled coordinates of Eq. (6), the displacement at each step is the current noise prediction times the change in noise scale. The recorded prediction thus describes a local direction proposed by the model, not an estimation error. Each sampled state, including the last one, contributes a response matrix the same shape as the input window. Stacking the matrices gives a response field of shape $K\times W\times C$, where $K$ is the number of sampled states, $W$ the window length, and $C$ the number of variables.

**2. Trajectory Response Profile: summarize responses across states without losing timestamps**

At each window position, the trajectory response profile (TRP) sums the first, second, and third powers of the responses across states and variables. The first-power sum captures the net signed response, the sum of squares measures overall response strength without sign cancellation, and the sum of cubes emphasizes large responses while retaining signs, so cancellation is still possible. These are power sums, not derivatives or central moments. The sums span only diffusion states and variables, so neighboring timestamps are not collapsed into a common representation.

**3. Trajectory Evolution Profile: use adjacent differences to capture how responses change**

Power sums over the response values do not reveal how those values are ordered along the path. The trajectory evolution profile (TEP) first takes prediction differences between adjacent sampled states and then forms the same three power sums, excluding the first state because it has no predecessor. For a fixed window and timestamp, let $E_c^{(k)}$ be the response of variable $c$ at sampled state $k$. The three statistics are:

$$
V^{(p)}=\sum_{k=1}^{K-1}\sum_{c=1}^{C}\left[K\left(E_c^{(k)}-E_c^{(k-1)}\right)\right]^p,\qquad p\in\{1,2,3\}.
$$

The factor $K$ comes from the uniform index coordinate $u_k=k/K$. The differences approximate change with respect to that coordinate, not a second derivative directly with respect to the actual noise scale. The first-power sum telescopes along the sampled states, leaving only the net change between first and last responses. The squared and cubed differences can capture changes along paths whose endpoints are similar, without differentiating the predictor.

**4. Point-wise Normality Modeling: score by normal density rather than response size**

DREP pools only over diffusion states and variables, concatenating the trajectory response and evolution profiles into a six-dimensional descriptor per timestamp. A window therefore produces $W$ rows of descriptors rather than a single global vector. The dimensions can have different scales, so each is standardized with the mean and standard deviation of normal training descriptors. A Gaussian mixture model (GMM) is then fitted to the standardized normal descriptors, allowing for more than one typical response pattern.

For a standardized test descriptor $\tilde h$, the local anomaly score is $-\log p_N(\tilde h)$, where $p_N$ is the learned normal density. The score asks whether the combination of all six statistics is rare under normal conditions; it does not require each statistic to be large and is not an anomaly probability. The retained valid window positions are finally mapped back to the original series. The main text does not specify exactly how overlapping positions are combined, so simple averaging should not be assumed.

### A Worked Example

Consider an SMD window under the paper's default configuration: it has 100 timestamps and 38 variables per timestamp. The 10 sampled states form a $10\times100\times38$ response field. At a single timestamp, the trajectory response profile uses its 10 sets of variable responses and the trajectory evolution profile uses its 9 sets of adjacent differences. Concatenation produces just one six-dimensional row for this position. A descriptor with low normal density receives a high score at that position, not across the whole window. This example illustrates the dimensions implied by the reported configuration; it is not a separate experiment.

### Loss & Training

The noise predictor uses the standard DDPM training objective: sample a diffusion index at random, add known Gaussian noise to a normal window, and minimize squared error between the predicted and injected noise. This error is a training signal, not the test-time anomaly score. The experiments use Adam with learning rate $10^{-3}$, batch size 12, window length 100, and stride 50. The diffusion schedule has $T=50$ indices and the default trajectory uses $K=10$ sampled states. After diffusion training, the predictor is frozen and normal descriptors are used to estimate the standardization parameters and fit the GMM.

## Key Experimental Results

### Main Results

The table selects point-adjusted F1 results from Table 2, comparing each dataset with its strongest baseline and the mean with the highest-mean baseline. The paper compares 12 baselines and reports means over three runs. Point adjustment counts an anomalous segment as detected once at least one of its timestamps is identified, so the scores do not establish unadjusted point-wise localization accuracy.

| Dataset | Metric | Ours | Best Baseline | Gap (percentage points) |
|---|---|---:|---|---:|
| SMD | Point-adjusted F1 | 91.68% | ImDiffusion 94.47% | −2.79 |
| PSM | Point-adjusted F1 | 98.45% | ImDiffusion 97.51% | +0.94 |
| MSL | Point-adjusted F1 | 92.14% | DiffAD 92.60% | −0.46 |
| SMAP | Point-adjusted F1 | 95.16% | DiffAD 96.22% | −1.06 |
| SWaT | Point-adjusted F1 | 97.34% | KAN-AD 93.78% | +3.56 |
| Five-dataset mean | Point-adjusted F1 | 94.95% | ImDiffusion 92.12% | +2.83 |

### Ablation Study

Table 3 compares different anomaly criteria and descriptors. The selection below shows the overall score and the SMD and PSM columns, which illustrate when the two profiles do and do not complement one another. All values are point-adjusted F1.

| Config | Mean | SMD | PSM | Note |
|---|---:|---:|---:|---|
| Final reconstruction error | 89.04% | 82.65% | 94.72% | Does not score trajectory descriptors |
| Global temporal aggregation | 71.97% | 59.92% | 87.76% | Averages six-dimensional descriptors over time |
| First-power statistics only | 92.95% | 91.79% | 97.99% | Keeps only the first-power sum from each profile |
| TRP only | 93.47% | 87.57% | 98.81% | Drops response-difference statistics |
| TEP only | 93.47% | 92.71% | 98.59% | Drops state-response statistics |
| Full model | 94.95% | 91.68% | 98.45% | Keeps both profiles at every timestamp |

### Key Findings

- In Table 3, averaging the six-dimensional descriptors across timestamps lowers mean point-adjusted F1 from 94.95% to 71.97%. This is the largest mean drop among the tested ablations: keeping the same types of path statistics does not recover point-wise evidence once temporal positions are pooled away.
- The full model beats final reconstruction error by 5.91 percentage points and first-power statistics alone by 2.00 percentage points. Both single profiles average 93.47%, but combining them does not help on every dataset: TEP alone scores higher on SMD, and both single profiles score higher on PSM.
- With $T=50$ fixed, Figure 3 compares $K\in\{5,10,25,50\}$. Increasing the count to 25 or 50 does not consistently improve performance. On the two SMD events in Figure 4, DREP detects both, ImDiffusion detects one, and final reconstruction error detects neither. This illustrates the mechanism rather than estimating general recall.

## Highlights & Insights

- **The change is in the criterion, not just the backbone.** The same predictor can produce reconstructions and expose internal responses at different states. Comparing those scoring options helps isolate whether the intermediate evidence is useful.
- **The two axes are not interchangeable.** The diffusion step controls the scale at which the model probes the input, while the original series position tells the reader where the alert belongs. Aggregating the former without removing the latter is what makes point-wise detection possible.

## Limitations & Future Work

- Point adjustment can reward a single hit within a segment and does not directly describe boundary localization, alert latency, or point-wise false alarms. Unadjusted point-wise metrics and event latency would better assess monitoring quality.
- Power sums discard the identities of states and variables. They cannot directly attribute an anomaly to a variable or a particular diffusion state. Future tests could assess whether grouping descriptors by variable improves attribution without inflating feature dimensions or alert noise.
- The method assumes anomaly-free training data. Normal operating drift or training contamination could shift the density reference. The available cache contains the main text and references, not the cited supplementary material; overlapping-window handling, the threshold protocol, and mixture component selection could not be verified.

## Related Work & Insights

- **vs ImDiffusion**: ImDiffusion aggregates multi-step imputations, whereas DREP models noise predictions and their adjacent changes. Both use intermediate steps, but those outputs enter scoring differently, and ImDiffusion still leads on SMD.
- **vs DiffPath**: Both examine changes along diffusion paths. DiffPath targets out-of-distribution samples, whereas DREP retains path statistics for each timestamp within a window and builds a point-wise normal-density reference.

## Rating

- Novelty: 4/5. Turning diffusion-path evidence into point-wise descriptors is more direct than adding another reconstruction branch.
- Experimental Thoroughness: 3/5. Five benchmarks and multiple ablations support the findings, but point-adjusted evaluation does not establish fine-grained localization.
- Writing Quality: 4/5. The main text distinguishes diffusion states, responses, and timestamps, while leaving some reproduction details to the supplement.
- Value: 4/5. The scoring criterion is a testable alternative for existing diffusion-based detectors.

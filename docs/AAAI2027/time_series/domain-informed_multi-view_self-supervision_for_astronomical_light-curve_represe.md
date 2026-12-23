---
title: >-
  [Paper Note] Domain-Informed Multi-View Self-Supervision for Astronomical Light-Curve Representation Learning with JEPA
description: >-
  [AAAI 2027][Time Series][Light Curves] Three astronomical views support self-supervised representations that beat hand-crafted features on 15 of 16 StarEmbed classification metrics.
tags:
  - AAAI 2027
  - Time Series
  - Irregular Time Series
  - Light Curves
  - Self-Supervised Learning
content_hash: 0b31a1e55dd7f328
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/time_series/domain-informed_multi-view_self-supervision_for_astronomical_light-curve_represe/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/time_series/domain-informed_multi-view_self-supervision_for_astronomical_light-curve_represe/) for clean math rendering, diagrams, and cross-venue search.

# Domain-Informed Multi-View Self-Supervision for Astronomical Light-Curve Representation Learning with JEPA

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2606.28446](https://arxiv.org/abs/2606.28446)  
**Code**: [https://github.com/ruiyicheng/domain-informed-lightcurve-jepa](https://github.com/ruiyicheng/domain-informed-lightcurve-jepa)  
**Area**: Time Series  
**Keywords**: irregular time series, astronomical light curves, self-supervised learning, periodograms, measurement uncertainty  
**Web**: [https://en.papernotes.org/AAAI2027/time_series/domain-informed_multi-view_self-supervision_for_astronomical_light-curve_represe/](https://en.papernotes.org/AAAI2027/time_series/domain-informed_multi-view_self-supervision_for_astronomical_light-curve_represe/)  

## TL;DR

The paper jointly encodes the observations, periodogram, and folded shape of each astronomical light curve to learn a global representation without reconstructing the observations; on the authors' unrounded StarEmbed scores, the full model beats hand-crafted features on 15 of 16 classification metrics.

## Background & Motivation

Ground-based telescopes do not record brightness at a fixed cadence. Daylight, seasonal visibility, and observing schedules all introduce gaps, so adjacent measurements may be minutes or months apart. The measurement error also changes from point to point and can swamp the signal for faint sources. Treating a light curve as a regularly spaced series and asking the model to predict or reconstruct individual readings can conflate sampling patterns, measurement noise, and the behavior of the source.

On StarEmbed, hand-crafted features outperform many general-purpose time-series representations for classification. This is not just a matter of data volume: variable-star taxonomy itself depends on period and shape. Long-term changes are easiest to see on the observed time axis, candidate periods show up in the periodogram, and the rise and fall within a cycle is easier to distinguish on a phase axis. Any one coordinate system can hide structure that is visible in another.

**Core Idea: derive three physically complementary views of the same light curve, align their embeddings to learn shared structure, and explicitly encode irregular coordinates and measurement errors.**

## Method

### Overall Architecture

The input is a single-band light curve whose observations carry a time, magnitude, and measurement error. Domain-informed view construction produces three numeric sequences. Each goes through uncertainty-aware numeric embedding and continuous-coordinate attention, followed by masked mean pooling over valid tokens and a linear output map. Cross-view embedding alignment supplies supervision only at training time; at inference time, the three view vectors are concatenated for use by a classifier, retrieval system, or regression probe.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Single-band light curve"] --> B["Domain-informed view construction<br/>Raw / periodogram / phase-folded"]
    B --> C["Uncertainty-aware numeric embedding"]
    C --> D["Continuous-coordinate attention"]
    D --> E["Pooling and linear output"]
    E -.->|Training supervision| F["Cross-view embedding alignment"]
    E -->|Inference| G["Concatenate into a global representation"]
```

### Key Designs

**1. Domain-informed view construction: separate long-term changes, candidate periods, and within-cycle shape**

The model encodes the raw observations, the GLS periodogram, and the curve folded on the strongest GLS period separately. The raw branch preserves observation order and spacing, helping to capture amplitude, overall trends, and long-timescale quasi-periodicity. The generalized Lomb–Scargle (GLS) periodogram fits a sinusoid with a constant offset at each trial period, weights residuals by inverse measurement variance, and measures power through the improvement over a constant fit. Appendix A uses a logarithmic grid of one million trial periods from 20 minutes to 2,000 days. It passes the 500 most significant points and 500 other randomly sampled points to the encoder rather than applying attention to the full grid.

Phase folding takes the strongest peak's period $P_0$ and maps each observation to the fractional part of $t_i/P_0$, keeping its magnitude and uncertainty. Measurements separated by many cycles can then be compared at similar phases without assuming a regular cadence. This does not create new measurements, nor is it independent evidence from GLS: an alias or harmonic at the strongest peak can change the folded shape. The periodogram keeps multiple candidate peaks, whereas the folded branch reveals the shape conditional on one selected period.

**2. Uncertainty-aware numeric embedding: let error bars determine how neighboring embeddings are mixed**

Assigning every magnitude to one quantization bin can give nearly identical values very different embeddings when they fall on opposite sides of a boundary. Error-Aware Numeric Embedding (EANE) treats the measured magnitude $m_i$ as a Gaussian center and the reported error $e_i$ as its standard deviation, then takes the expected quantized embedding:

$$
z_i=\mathbb{E}_{\epsilon\sim\mathcal{N}(0,1)}\big[\operatorname{Emb}(Q(m_i+e_i\epsilon))\big].
$$

The implementation estimates Gaussian weights at nearby bin centers and normalizes their weighted sum. Small errors approach single-bin lookup; larger errors spread weight across nearby bins within the local window. This supplies precision at the input, rather than asking the embedding to infer a noise model. The raw and phase-folded branches use this mechanism. The GLS branch encodes log power without propagating uncertainty in the power itself, even though measurement errors are used as weights when constructing GLS.

**3. Continuous-coordinate attention: distinguish actual gaps, not just differences in index**

Adjacent sequence indices are always one unit apart, regardless of whether the underlying observations are minutes or an observing season apart. Continuous Rotary Positional Embeddings (C-RoPE) multiply the actual coordinate by the rotation frequency of each dimension pair, then rotate the attention queries and keys. The positional term in their dot product depends on the coordinate difference, so a common shift of all coordinates does not change the relative rotation in this step. The three branches use observation time, the base-ten logarithm of period, and normalized phase, respectively.

The three independently parameterized Transformers each have 4 layers, width 256, and 4 attention heads. Pooling over valid tokens followed by the linear map gives a 128-dimensional embedding per view. The main model uses neither an extra projection head nor a group-fusion branch. The three views give 384 features per band; StarEmbed encodes the $g$ and $r$ bands separately and concatenates them into 768 features. Concatenation lets the downstream head access each branch rather than consuming only an average of the aligned views.

**4. Cross-view embedding alignment: bring views of the same source together without collapsing different sources**

Here the Joint-Embedding Predictive Architecture (JEPA) does not reconstruct brightness or designate a fixed teacher view. The LeJEPA alignment term pulls the three vectors for each object toward their centroid, averaging squared deviations over the batch, views, and embedding coordinates. This term alone admits a constant embedding with zero error. SIGReg therefore regularizes each view's distribution across the minibatch separately.

SIGReg projects embeddings onto random unit directions and compares the empirical characteristic function of each set of projections with that of a standard Gaussian. It aggregates deviations across directions, integration nodes, and views. The regularizer acts across the minibatch within a view, not on the cross-view centroids of individual objects. Appendix H uses 256 fixed directions and 17 numerical integration nodes, and preserves gradients when gathering embeddings across devices. The alignment thus encourages shared structure without making branches interchangeable at test time.

### A Worked Example

Figure 4 uses an RRc variable star as a query. After encoding and concatenating the observations, periodograms, and folded shapes in both bands, retrieval finds the nearest vector in the StarEmbed test set by Euclidean distance. The neighbor is also an RRc star and has a similar folded shape, but the main periods shown are about 0.351 and 0.2693 days. This illustrates that retrieval is not simply a nearest-period lookup; a single example does not establish overall retrieval accuracy.

### Loss & Training

The main model optimizes $(1-\lambda)\mathcal{L}_{\mathrm{inv}}+\lambda\mathcal{L}_{\mathrm{SIGReg}}$ with $\lambda=0.02$. It does not use CLIP loss or back-propagate gradients from labeled probes into the backbone. The authors excluded overlapping LEAVES and StarEmbed sources using Gaia source identifiers and a 2-arcsecond positional match. Appendix B reports 1,056,785 curves in the filtered pretraining manifest. The main training run used AdamW with a learning rate of $2\times10^{-4}$, a global batch size of 1,024, and 10,000 steps.

PYRREGULAR is not a zero-shot classification study with the astronomy model. The authors start from the LEAVES weights and adapt on each dataset for 10 epochs. The domain-adapted variant also fuses four pooling summaries—attention-weighted features, mean, standard deviation, and maximum—and adds symmetric CLIP terms between the raw view and each of the periodogram and phase-folded views. Downstream extraction uses only the raw branch, encoding each channel as a univariate irregular sequence and averaging the channel embeddings.

## Key Experimental Results

### Main Results

StarEmbed compares MLP, k-NN, logistic regression, and random forest on frozen two-band representations. The table shows test macro-F1 (%) from Table 1. The 15-of-16 count covers accuracy, macro recall, macro precision, and macro-F1 for each head and uses the authors' unrounded scores. At one decimal place, k-NN macro precision is 81.1 for both the full model and hand-crafted features, while random forest macro precision is 85.0 versus 86.4 for hand-crafted features.

| Representation | MLP | k-NN | Logistic regression | Random forest |
|---|---:|---:|---:|---:|
| Hand-crafted features | 71.9 | 72.3 | 67.7 | 74.4 |
| Chronos-2 | 63.1 | 62.8 | 62.7 | 61.6 |
| Astromer-2 (re-pretrained) | 52.4 | 45.2 | 49.4 | 47.6 |
| FALCO (author reproduction, pretrained) | 59.8 | 52.8 | 60.8 | 55.5 |
| Full model | 74.1 | 77.6 | 74.4 | 77.4 |

Few-shot linear probes use 1, 5, 20, or 100 labels per class, with 2,000, 400, 100, or 20 resamples, respectively, and always evaluate on the full test set. At one label per class, macro-F1 is 42.56 ± 7.21% versus 30.28 ± 5.94% for hand-crafted features; at 100 labels, it is 63.58 ± 1.20% versus 62.39 ± 1.70% (Table 2 and Appendix F). The variability is across draws of labeled examples, not backbone pretraining runs.

### Ablation Study

The results below are test macro-F1 (%) for the retrained ablations in Table 1. These numbers are not pooled with the fixed-head-setting analyses in Appendix F.

| Config | MLP | k-NN | Logistic regression | Random forest |
|---|---:|---:|---:|---:|
| Full model | 74.1 | 77.6 | 74.4 | 77.4 |
| Replace C-RoPE with index-based rotation | 71.2 | 70.8 | 73.1 | 72.7 |
| Replace EANE with single-bin lookup | 71.6 | 73.4 | 71.2 | 72.2 |
| Remove raw view | 72.3 | 77.1 | 73.4 | 77.8 |
| Remove phase-folded view | 71.5 | 72.7 | 72.0 | 71.1 |
| Remove GLS encoder | 65.5 | 68.7 | 63.9 | 68.9 |
| Use symmetric CLIP loss instead | 74.2 | 76.6 | 74.0 | 73.7 |

### Key Findings

- Among the view ablations in Table 1, removing the GLS encoder caused the largest macro-F1 drop for all four heads, but the period used for folding still came from GLS. A separate control in Appendix F removes GLS entirely, replacing the domain views with the raw sequence and a contiguous 80% crop. The full model leads by 7.52 to 9.30 percentage points, but the inputs and number of encoders differ, so the gap cannot be attributed to one component.
- With the three-view backbone held fixed, the GLS embedding alone is not strong: random forest macro-F1 is 65.61% for GLS, 78.01% for GLS plus phase folding, and 77.39% for full concatenation (Table 11). The results show that downstream performance depends on which views are available together, but these point estimates do not establish significance.
- For a synthetic sinusoid injection, the linear probe obtains test $R^2$ of 0.812, 0.994, and 0.001 for period, amplitude, and absolute phase, respectively (Figure 5). For injected step changes in the photometric zero point, F1 is 0.8292 for the full model and 0.7845 without EANE at 0.05–0.10 magnitudes (Table 3). The latter does not validate all forms of drift in real surveys.
- On PYRREGULAR, the astronomy configuration matches or exceeds the previous best result on 3 of 12 datasets, versus 5 for the domain-adapted variant. Macro-F1 rises from 0.37 to 0.55 on ABF but falls from 0.84 to 0.64 on VE (Appendix E, Table 6). Broader coverage does not mean uniformly better performance.

## Highlights & Insights

- A domain prior can be expressed by changing the input coordinates rather than adding a term to the loss function. The raw observations, periodogram, and folded shape expose structure in the same object at different analytical scales.
- Reported error bars directly shape the numeric tokens rather than merely weighting reconstruction residuals. The same idea is worth testing on sensors that report per-measurement calibration errors, provided that those reports reflect actual uncertainty.

## Limitations & Future Work

- GLS is sensitive to the period range, sampling window, and aliases; its strongest peak need not be the true period. For tasks requiring absolute phase, an explicit reference epoch alongside relative coordinates could be tested as a way to retain phase information.
- Appendix G measures two-band, batch-one requests on one V100: the mean latency is 26.80 ms with all views cached and 457.17 ms with fresh GLS. A cached best period alone is not enough. This latency gap cannot be extrapolated directly to other hardware or actual survey throughput.
- The classification evidence centers on StarEmbed's variable stars. The GLS-derived views fit this taxonomy well, but generalization still needs checks on independent surveys, nonperiodic transients, and unreliable error estimates. The local sensitivity study uses only one pretraining seed per regularization weight.

## Related Work & Insights

- **vs Astromer-2 / FALCO**: Astromer-2 uses masked reconstruction and FALCO uses an autoregressive objective. This paper aligns global embeddings of complementary views instead of reconstructing observations. Sharing a pretraining manifest reduces data-source confounding but does not erase differences in objectives, input views, or total parameter counts.
- **vs TS-JEPA / LeJEPA**: TS-JEPA learns time-series representations through EMA teacher–student self-distillation. This paper borrows the distribution regularizer from LeJEPA and builds the supervision around three domain-informed views of one light curve.

## Rating

- Novelty: 4/5 — Combines continuous coordinates, error bars, and period diagnostics in a self-supervised representation; the main novelty is the domain-informed combination.
- Experimental Thoroughness: 4/5 — Includes multiple heads, few-shot evaluation, frozen and retrained controls, and latency measurements; cross-survey evidence remains limited.
- Writing Quality: 4/5 — The main text and appendices clarify the key comparisons when read together, though several results use different head protocols.
- Value: 4/5 — Provides reusable design ideas for irregular, noisy periodic series.

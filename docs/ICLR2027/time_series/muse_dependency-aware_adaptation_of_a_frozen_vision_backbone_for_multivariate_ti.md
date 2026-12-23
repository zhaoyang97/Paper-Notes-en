---
title: >-
  [Paper Note] MUSE: Dependency-Aware Adaptation of a Frozen Vision Backbone for Multivariate Time Series Forecasting
description: >-
  [ICLR 2027][Time Series][Time Series Forecasting] MUSE adapts a fully frozen pretrained MAE for multivariate time series forecasting via parallel Variable Context Refinement (VCR) and Temporal-Periodic Refinement (TPR) modules fused by a prediction-level gate, ranking first on 9 MSE and 8 MAE metrics across 10 datasets.
tags:
  - ICLR 2027
  - Time Series
  - Time Series Forecasting
  - Frozen Vision Backbone
  - Masked Autoencoder
date: 2026-12-19
content_hash: 4de8d662fac7633a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/time_series/muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/time_series/muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti/) for clean math rendering, diagrams, and cross-venue search.

# MUSE: Dependency-Aware Adaptation of a Frozen Vision Backbone for Multivariate Time Series Forecasting

**Conference**: ICLR 2027  
**arXiv**: [2609.24441](https://arxiv.org/abs/2609.24441)  
**OpenReview**: [https://openreview.net/forum?id=TwkBJRhg4H](https://openreview.net/forum?id=TwkBJRhg4H)  
**Code**: [https://github.com/decisionintelligence/MUSE](https://github.com/decisionintelligence/MUSE)  
**Area**: Time Series  
**Keywords**: Multivariate Time Series Forecasting, Frozen Vision Backbone, Masked Autoencoder, Cross-Variable Dependency, Temporal-Periodic Adaptation  
**Web**: [https://en.papernotes.org/ICLR2027/time_series/muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti/](https://en.papernotes.org/ICLR2027/time_series/muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti/)  

## TL;DR
MUSE adapts a completely frozen pretrained MAE to multivariate time series forecasting through two parallel dependency-aware modules—Variable Context Refinement (VCR) and Temporal-Periodic Refinement (TPR)—whose independent forecasts are combined via a learnable prediction-level gate, achieving 9 first-place MSE and 8 first-place MAE scores across 10 benchmarks.

## Background & Motivation
Large vision models (LVMs) have recently emerged as a compelling vehicle for cross-domain transfer in time series forecasting. VisionTS reframes forecasting as masked image reconstruction using an ImageNet-pretrained Masked Autoencoder (MAE), demonstrating competitive zero-shot accuracy without numerical-domain fine-tuning, and follow-up works such as DMMV and VisionTS++ push this paradigm further. Yet moving to multivariate forecasting exposes a sharp trade-off in how variables are laid out visually. Variable-wise visual modeling (e.g., VisionTS, ViTime, DMMV) renders each variable into its own image, preserving full representational capacity per channel at the cost of isolating variables from one another. Joint visual modeling (e.g., Time-VLM, VisionTS++) packs multiple variables into a single canvas to enable interaction, but forces all channels to compete for a fixed, limited spatial budget.

A second obstacle is the structural semantic mismatch between natural images and period-folded time series images. Both axes of a natural image encode homogeneous 2D spatial coordinates, whereas a time series image assigns distinct temporal roles to its two dimensions: one axis tracks temporal progression across historical periods, while the other encodes periodic phase structure within each period. An MAE pretrained on natural images models generic 2D spatial correlations without distinguishing these two axes, limiting its ability to capture cross-period evolution and wrap-around intra-period continuity when transferred directly.

To resolve both bottlenecks without unfreezing the visual backbone or eroding its pretrained priors, this paper decouples visual capacity from cross-variable interaction while injecting explicit temporal-periodic structure into the frozen encoder. **Core idea: keep per-variable 2D imaging and the pretrained MAE fully frozen, and attach two parallel lightweight branches—VCR to aggregate intra-variable patterns and exchange cross-variable context at the token level, and TPR to refine across-period temporal and circular within-period periodic dependencies across encoder depths—fused through a learnable prediction-level gate.**

## Method

### Overall Architecture
MUSE follows the period-based forward imaging pipeline of VisionTS: each variable in the historical look-back window is normalized, padded to align with periodicity, folded into a 2D matrix, resized to the MAE image resolution, zero-padded on the future side, and replicated to three channels. Passing these per-variable images through the frozen Patch Embedding and a deterministic mask yields visible historical patch tokens. These tokens are then routed in parallel to two complementary adaptation branches—Variable Context Refinement (VCR) and Temporal-Periodic Refinement (TPR)—each generating its own forecast via the shared frozen MAE Decoder before a learnable prediction-level gate fuses the two outputs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Historical Multivariate Series"] --> B["Period-Based Imaging &<br/>Frozen Patch Embedding"]
    B --> C["Variable Context Refinement (VCR)<br/>Intra-Variable Summary + Inter-Variable Attention + Frozen MAE"]
    B --> D["Temporal-Periodic Refinement (TPR)<br/>Common-Component Removal + Axial Attention + Frozen MAE"]
    C --> E["Prediction-Level Gated Fusion<br/>Learnable Scalar Gate"]
    D --> E
    E --> F["Final Multivariate Forecast"]
```

### Key Designs

**1. Variable Context Refinement (VCR): injecting cross-variable context without sacrificing independent visual capacity**

Independent per-variable imaging avoids visual crowding, but leaves every variable's patch tokens blind to correlated channels. Inspired by TimeXer, VCR first projects the visible historical tokens into a compact feature space (default dimension 192) to form a patch memory while keeping the original MAE embeddings intact for residual refinement. A shared learnable channel token is replicated for each variable, prepended to that variable's patch memory, and updated via intra-variable multi-head self-attention (with parameters shared across variables) so that each channel token distills the shared temporal patterns across its historical patches into a single variable-level summary.

Next, VCR stacks all variable summaries into a sequence along the variable axis and applies inter-variable multi-head self-attention, allowing every channel token to absorb contextual signals from correlated variables. A trainable write-back projection maps each context-enriched channel token back into the MAE embedding dimension, and the resulting variable-specific correction is broadcast and added residually to all historical patches of that variable. After prepending the frozen CLS token, the refined tokens pass through the frozen MAE Encoder and Decoder to produce the VCR forecast. Because inter-variable communication occurs purely on compact summaries and writes back via residual broadcasting, each variable retains its dedicated high-resolution visual space and local patch structure.

**2. Temporal-Periodic Refinement (TPR): adapting frozen encoder depths to across-period and within-period semantics**

Because a frozen ImageNet MAE treats all patch tokens as generic 2D spatial tiles, it does not distinguish across-period progression from within-period phase relationships. Operating directly on the original historical tokens in a channel-independent manner, TPR draws on AdaptFormer-style bottlenecks to refine representations across the 12 frozen MAE Encoder Blocks, grouping them into three depth stages (Blocks 1–4, 5–8, and 9–12), each sharing one lightweight Temporal-Periodic Adapter.

After each frozen Encoder Block, TPR leaves the CLS token untouched, restores the historical patch tokens to their 2D period-by-history grid, and applies **Patch-Common Component Removal (PCR)**—subtracting each variable's mean token representation across all historical patches so that temporal and periodic variations stand out rather than being masked by a shared baseline. The centered grid is down-projected into a compact bottleneck space (default dimension 64) and processed sequentially by two axial multi-head self-attention layers. Temporal Attention runs along the historical period columns for each fixed phase row using a directional relative-position bias, while Periodic Attention runs along the phase rows within each historical column using a circular modulo relative-position bias that preserves wrap-around continuity between the end and start of a period. With row indices $r_i, r_j$, column indices $c_i, c_j$, and grid size $G$, the attention logits for head $h$ are:

$$\ell_{ij}^{t,(h)}=\frac{\langle \mathbf{q}_{i}^{t,(h)}, \mathbf{k}_{j}^{t,(h)}\rangle}{\sqrt{d_h}}+\mathbf{B}_t^{(h)}[c_i-c_j], \qquad \ell_{ij}^{p,(h)}=\frac{\langle \mathbf{q}_{i}^{p,(h)}, \mathbf{k}_{j}^{p,(h)}\rangle}{\sqrt{d_h}}+\mathbf{B}_p^{(h)}[(r_i-r_j)\bmod G]$$

The refined bottleneck features are projected back to the MAE embedding dimension, scaled by a per-layer learnable gate $\operatorname{Sigmoid}(s_l)$, and residually added to the uncentered 2D block output before being flattened and reunited with the CLS token for the next encoder block. Passing the final encoder output through the shared frozen MAE Decoder yields the TPR forecast.

**3. Prediction-Level Gated Fusion: balancing cross-variable context and temporal-periodic refinement per dataset**

Real-world forecasting datasets vary widely in whether accuracy depends more on inter-variable coupling or on fine-grained intra-variable periodicity. Rather than forcing VCR and TPR to compete in a shared intermediate feature space, MUSE lets each branch generate an independent forecast ($\widehat{\mathbf{Y}}_{\mathrm{vcr}}$ and $\widehat{\mathbf{Y}}_{\mathrm{tpr}}$) and combines them via a global learnable scalar $a$ with gate $g = \operatorname{Sigmoid}(a)$:

$$\widehat{\mathbf{Y}}=g\,\widehat{\mathbf{Y}}_{\mathrm{vcr}}+(1-g)\,\widehat{\mathbf{Y}}_{\mathrm{tpr}}$$

This clean separation allows both branches to specialize during training while letting the model adaptively weight their contributions for each target dataset.

### Loss & Training
MUSE keeps the entire pretrained MAE frozen and optimizes only VCR, TPR, the layer-wise injection scales $s_l$, and the prediction-level gate using Adam with MSE losses. The total training objective equally weights three MSE terms:

$$\mathcal{L}=\mathcal{L}_{\mathrm{vcr}}+\mathcal{L}_{\mathrm{tpr}}+\mathcal{L}_{\mathrm{gate}}$$

Crucially, $\mathcal{L}_{\mathrm{gate}}$ is computed on **detached** branch predictions so that gate updates optimize the blend without distorting the gradients of VCR or TPR. For stable initialization near the pretrained visual prior, VCR's write-back mapping is zero-initialized, TPR's up-projection uses Xavier uniform initialization with initial layer-wise injection strength $\operatorname{Sigmoid}(s_l)=0.05$, and the prediction gate starts at $g=0.5$ with an independent parameter group set to $10\times$ the main learning rate. Evaluation follows the TFB protocol without the "Drop Last" trick.

## Key Experimental Results

### Main Results
MUSE is evaluated on 10 multivariate benchmarks from TFB across four horizons $H \in \{96, 192, 336, 720\}$ (lower MSE/MAE is better). The table below summarizes average performance against representative multimodal/LVM, LLM, and numerical baselines:

| Dataset | Metric | Ours (MUSE) | DMMV-A | VisionTS | GPT4TS | PatchTST | DLinear | Gain vs. Best Baseline |
|---------|--------|-------------|--------|----------|--------|----------|---------|------------------------|
| ETTh1 | MSE / MAE | **0.384** / **0.405** | 0.395 / 0.414 | 0.388 / 0.414 | 0.418 / 0.421 | 0.413 / 0.431 | 0.423 / 0.437 | MSE -1.0% / MAE -2.2% |
| ETTh2 | MSE / MAE | **0.325** / **0.372** | 0.337 / 0.388 | 0.339 / 0.384 | 0.354 / 0.389 | 0.330 / 0.379 | 0.431 / 0.447 | MSE -1.5% / MAE -1.8% |
| ETTm1 | MSE / MAE | **0.330** / **0.362** | 0.340 / 0.371 | 0.338 / 0.367 | 0.363 / 0.378 | 0.351 / 0.381 | 0.357 / 0.379 | MSE -2.4% / MAE -1.4% |
| ETTm2 | MSE / MAE | **0.245** / **0.309** | 0.256 / 0.317 | 0.265 / 0.324 | 0.254 / 0.311 | 0.255 / 0.315 | 0.267 / 0.334 | MSE -3.5% / MAE -0.6% |
| Electricity | MSE / MAE | **0.157** / 0.251 | 0.158 / **0.248** | 0.164 / 0.257 | 0.170 / 0.263 | 0.162 / 0.253 | 0.166 / 0.264 | MSE -0.6% / MAE +1.2% |
| Wind | MSE / MAE | **1.018** / **0.735** | 1.140 / 0.751 | 1.121 / 0.760 | 1.220 / 0.768 | 1.120 / 0.765 | 1.077 / **0.735** | MSE -5.5% / MAE tied |
| Weather | MSE / MAE | **0.216** / 0.261 | 0.217 / 0.256 | 0.262 / 0.293 | 0.227 / **0.255** | 0.226 / 0.264 | 0.249 / 0.300 | MSE -0.5% / MAE +2.4% |
| AQWan | MSE / MAE | 0.805 / **0.494** | 0.804 / 0.528 | 0.826 / 0.507 | 0.819 / **0.494** | 0.812 / 0.499 | 0.818 / 0.512 | MSE +0.6% (vs. Time-LLM 0.800) / MAE tied |
| ZafNoo | MSE / MAE | **0.494** / **0.432** | 0.507 / 0.450 | 0.538 / 0.452 | 0.547 / 0.456 | 0.512 / 0.465 | 0.496 / 0.451 | MSE -0.4% / MAE -4.2% |
| CzeLan | MSE / MAE | **0.211** / **0.264** | 0.226 / 0.294 | 0.241 / 0.290 | 0.248 / 0.271 | 0.227 / 0.290 | 0.285 / 0.343 | MSE -5.8% (vs. TimesNet 0.224) / MAE -2.6% |
| **1st Count** | MSE / MAE | **9 / 8** | 0 / 1 | 0 / 0 | 0 / 2 | 0 / 0 | 0 / 1 | 34/40 MSE & 32/40 MAE 1st across all horizons |

### Ablation Study
Ablation results at $H = 720$ across four representative datasets (MSE / MAE, lower is better):

| Config | ETTh2 | Weather | AQWan | ZafNoo | Average (MSE / MAE) | Note |
|--------|-------|---------|-------|--------|---------------------|------|
| Full Model | **0.373 / 0.416** | **0.299 / 0.326** | **0.883 / 0.526** | **0.564 / 0.468** | **0.530 / 0.434** | Best on every dataset |
| w/o VCR | 0.380 / 0.422 | 0.309 / 0.330 | 0.899 / 0.535 | 0.571 / 0.471 | 0.540 / 0.440 | Largest average MSE drop (+0.010) |
| w/o TPR | 0.378 / 0.423 | 0.300 / 0.331 | 0.893 / 0.535 | 0.575 / 0.473 | 0.537 / 0.441 | Largest average MAE drop (+0.007) |
| w/o PCR | 0.374 / 0.418 | 0.300 / 0.328 | 0.888 / 0.532 | 0.565 / 0.469 | 0.532 / 0.437 | Consistent degradation without patch centering |
| Replace TP Attention | 0.388 / 0.430 | 0.301 / 0.327 | 0.887 / 0.529 | 0.565 / 0.470 | 0.535 / 0.439 | Axis-wise mean pooling hurts ETTh2 sharply |

### Key Findings
- VCR and TPR provide complementary gains: removing VCR causes the largest average MSE degradation (0.530 to 0.540), especially on strongly correlated datasets like Weather and AQWan, whereas removing TPR yields the largest average MAE drop (0.434 to 0.441), with pronounced degradation on ZafNoo.
- Both PCR and adaptive axial attention matter: dropping Patch-Common Component Removal worsens average error across all four datasets (0.530/0.434 to 0.532/0.437), and replacing Temporal-Periodic Attention with axis-wise mean pooling increases ETTh2 MSE by 0.015, confirming that non-uniform dependency weighting outperforms uniform aggregation.
- Adaptation bottleneck sizes are robust while look-back length is dataset-dependent: accuracy varies little across VCR dimension $D \in \{64, 128, 192, 256\}$ (default 192 optimal) and TPR bottleneck $D_{\mathrm{tp}} \in \{16, 32, 64, 128\}$ (default 64 optimal), whereas look-back length $L$ behaves non-monotonically because longer histories pack more time steps into a fixed visual grid.

## Highlights & Insights
- **Summary-level cross-variable exchange breaks the capacity-vs-interaction dilemma**: By compressing each variable's independent visual tokens into a single channel token, interacting across variables, and broadcasting the correction residually, VCR captures multivariate dependencies without crowding multiple channels onto one image. This pattern transfers cleanly to any multi-channel sensor or biomedical pipeline that images channels individually.
- **Circular relative-position bias for periodic grids**: Defining periodic attention offsets as $(r_i - r_j) \bmod G$ embeds wrap-around phase continuity directly into lightweight adapters rather than inheriting natural-image linear distances. The same inductive bias is useful whenever frozen vision models are adapted to non-natural 2D structures such as spectrograms or seasonal matrices.
- **Near-identity initialization protects frozen visual priors**: Zero-initializing VCR's write-back, starting TPR's layer-wise injection at 0.05, and training the detached prediction gate at $10\times$ learning rate let optimization begin close to the pretrained MAE's zero-shot solution without corrupting frozen representations.

## Limitations & Future Work
- **Higher memory and latency from dual MAE passes**: As the authors acknowledge in Appendix C.1, running VCR and TPR independently through the frozen MAE Encoder and Decoder roughly doubles memory usage and inference latency; future work should explore single-pass shared encoding or tighter coupling of the two adaptations.
- **Limited interpretability and efficiency profiling**: The paper does not visualize the learned inter-variable attention patterns, depth-wise injection weights $s_l$, or final gate values $g$, nor does it report concrete parameter counts or wall-clock inference times against baselines.
- **Reliance on fixed-period folding**: The forward imaging stage depends on a predefined fixed periodicity $F$ mapped to a static image grid, which can struggle with multi-scale seasonalities, non-stationary period drift, or irregular sampling; extending TPR toward multi-scale or dynamic periodic modeling is a natural next step.

## Related Work & Insights
- **vs VisionTS (ICML 2025)**: VisionTS established zero-shot forecasting with a frozen MAE via per-variable imaging, preserving visual capacity but lacking cross-variable modeling and temporal-periodic adaptation; MUSE keeps the backbone frozen while adding VCR and TPR, outperforming VisionTS on all 10 benchmarks.
- **vs DMMV (NeurIPS 2025)**: DMMV augments VisionTS with a separate numerical forecasting branch to improve accuracy; MUSE stays entirely within the frozen visual representation space through lightweight structural adapters, beating DMMV-A in MSE on 9 of 10 datasets while trailing slightly in MAE on Electricity and Weather.
- **vs Time-VLM / VisionTS++**: Both pack multiple variables into a single image to capture inter-variable relations, diluting per-variable visual resolution; MUSE keeps independent per-variable images and performs cross-variable interaction at the summary token level, retaining both high capacity and multivariate context.

## Rating
- Novelty: ⭐⭐⭐⭐ Clearly diagnoses the two core bottlenecks of frozen-MAE time series forecasting and addresses them with clean, well-motivated parallel adapters.
- Experimental Thoroughness: ⭐⭐⭐⭐ Comprehensive evaluation across 10 diverse TFB datasets and 4 horizons with solid ablations, though missing runtime/memory benchmarks and qualitative visualizations of learned dependencies.
- Writing Quality: ⭐⭐⭐⭐ Well-structured motivation and clear methodology, supported by complete implementation details and forward-module pseudocode in the appendix.
- Value: ⭐⭐⭐⭐ Establishes a strong, parameter-efficient blueprint for adapting frozen vision foundation models to multivariate time series forecasting.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] TimeVista: Exploring and Exploiting Vision-Language Models as Judges for Time Series Forecasting](timevista_exploring_and_exploiting_vision-language_models_as_judges_for_time_ser.md)
- [\[ICLR 2027\] WhatIf-Bench: Benchmarking Intervention-Aware Time Series Forecasting](whatif-bench_benchmarking_intervention-aware_time_series_forecasting.md)
- [\[ICLR 2026\] COSA: Context-aware Output-Space Adapter for Test-Time Adaptation in Time Series Forecasting](../../ICLR2026/time_series/cosa_context-aware_output-space_adapter_for_test-time_adaptation_in_time_series_.md)
- [\[ICML 2025\] TimePro: Efficient Multivariate Long-term Time Series Forecasting with Variable- and Time-Aware Hyper-state](../../ICML2025/time_series/timepro_efficient_multivariate_long-term_time_series_forecasting_with_variable-_.md)
- [\[CVPR 2026\] Towards Uncertainty-aware Unsupervised Domain Adaptation for Videos and Time-Series with Causal Optimal Transport](../../CVPR2026/time_series/towards_uncertainty-aware_unsupervised_domain_adaptation_for_videos_and_time-ser.md)

</div>

<!-- RELATED:END -->

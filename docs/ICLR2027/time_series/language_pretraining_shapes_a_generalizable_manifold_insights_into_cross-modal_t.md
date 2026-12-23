---
title: >-
  [Paper Note] Language Pretraining Shapes a Generalizable Manifold: Insights into Cross-Modal Transfer to Time Series
description: >-
  [ICLR 2027][Time Series][Cross-Modal Transfer] Language pretraining organizes transformer representations into a reusable sequential manifold, enabling fast, low-rank adaptation to time series forecasting via coherent gradients and shared middle-layer temporal primitives.
tags:
  - ICLR 2027
  - Time Series
  - Cross-Modal Transfer
  - Representation Geometry
  - Mechanistic Interpretability
date: 2026-12-19
content_hash: 508d609051f973d7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/time_series/language_pretraining_shapes_a_generalizable_manifold_insights_into_cross-modal_t/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/time_series/language_pretraining_shapes_a_generalizable_manifold_insights_into_cross-modal_t/) for clean math rendering, diagrams, and cross-venue search.

# Language Pretraining Shapes a Generalizable Manifold: Insights into Cross-Modal Transfer to Time Series

**Conference**: ICLR 2027  
**arXiv**: [2605.20449](https://arxiv.org/abs/2605.20449)  
**OpenReview**: [https://openreview.net/forum?id=4C7KaZ5JSA](https://openreview.net/forum?id=4C7KaZ5JSA)  
**Area**: Time Series  
**Keywords**: cross-modal transfer, representation geometry, time series forecasting, language pretraining, mechanistic interpretability  
**Web**: [https://en.papernotes.org/ICLR2027/time_series/language_pretraining_shapes_a_generalizable_manifold_insights_into_cross-modal_t/](https://en.papernotes.org/ICLR2027/time_series/language_pretraining_shapes_a_generalizable_manifold_insights_into_cross-modal_t/)  

## TL;DR
This paper demonstrates that language-pretrained transformers transfer to time-series forecasting through representational geometry rather than semantics: autoregressive language pretraining already carves a reusable temporal manifold that yields coherent gradients and allows low-rank alignment to converge far faster than training from scratch.

## Background & Motivation
Large language models (LLMs) have been widely repurposed for time-series forecasting through input reprogramming (e.g., Time-LLM), zero-shot digitized prompting (e.g., LLMTime), parameter-efficient fine-tuning (e.g., One Fits All), and discretized next-token prediction (e.g., Chronos). Yet empirical findings across the literature remain sharply divided: several studies argue that language pretraining offers little genuine advantage beyond transformer architectural biases or tokenization choices, while others report substantial gains under low-data, cross-domain, and distribution-shift conditions.

This contradiction persists because prior work largely compares end-to-end forecasting errors without dissecting what is actually transferred or how internal representations evolve during adaptation. If cross-modal transfer depended on linguistic semantics, stripping away natural-language word meanings by mapping continuous signals onto raw numerical bin indices should erase any benefit from pretraining. Empirically, however, language-pretrained weights still converge dramatically faster than identical randomly initialized transformers, and updating only low-rank attention adapters closely tracks full fine-tuning.

The authors reframe the problem from semantics to optimization and representation geometry: natural language exhibits rich sequential regularities—repetition, periodicity, trends, and long-range dependencies—which autoregressive pretraining organizes into a latent manifold encoding temporal dynamics. **Core idea: language pretraining transfers to time series by supplying a generalizable geometric manifold and coherent optimization gradients, turning forecasting fine-tuning into low-dimensional direction alignment and middle-layer capacity redistribution rather than learning temporal structure from scratch.**

## Method

### Overall Architecture
Using Qwen3-0.6B as a controlled backbone, the paper builds a four-stage investigative pipeline that progresses from behavioral transfer to mechanistic attribution. First, it casts probabilistic time-series forecasting on GiftEval as next-token prediction over uniformly binned values and benchmarks language-pretrained initialization against random initialization across four parameter-adaptation regimes. Second, it probes completely frozen pretrained hidden states using an unpaired EM-style linear map and a zero-training retrieval forecaster to verify that temporal dynamics already reside in the pretrained manifold. Third, it tracks per-sample gradient cosine alignment and layerwise covariance effective rank across training checkpoints to characterize optimization advantages and capacity redistribution. Finally, it contrasts synthetic waveform geometries via PCA and CKA, trains per-layer sparse crosscoders, and conducts zero-ablation circuit sweeps to isolate shared cross-modal features and causal periodicity circuits.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["GiftEval Time Series +<br/>WikiText-103 Passages"] --> B["Discretized Binning & Four Adaptation Regimes<br/>Quantile loss training vs. random init"]
    B --> C["Unpaired EM Linear Probe & Retrieval Forecast<br/>Test latent temporal structure in frozen states"]
    C --> D["Gradient Alignment & Effective Rank Dynamics<br/>Track optimization prior & layerwise capacity"]
    D --> E["Synthetic Geometry, Crosscoders & Causal Ablation<br/>Isolate shared primitives & periodicity circuits"]
    E --> F["Geometric Account of Cross-Modal Transfer"]
```

### Key Designs

**1. Discretized Binning & Four Adaptation Regimes: Isolating Pretraining from Architecture and Semantics**

To separate the effect of language pretraining from model architecture and tokenization, the authors repurpose Qwen3-0.6B into a probabilistic forecaster over sliding windows of context length 512 and horizon 64. Each series is z-score normalized using context statistics, clipped to $[-5, 5]$, and uniformly discretized into 1,024 bins mapped directly to the first 1,024 vocabulary positions (retaining special tokens without EOS). Assigning bins to arbitrary leading vocabulary indices removes lexical semantics, ensuring that any transfer gain must arise from pretrained internal structure.

Four adaptation regimes differing strictly in trainable parameters are compared against randomly initialized twins: Full Finetune (all weights), IO Only (frozen 28-layer transformer backbone, trainable input embeddings and output head), LoRA Attn (low-rank adapters exclusively on attention projections), and LoRA Attn+IO. Transfer efficiency is quantified via effective data transfer $D_T(\ell) = \mathcal{L}_R^{-1}(\ell) - \mathcal{L}_P^{-1}(\ell)$, measuring how many times more training steps random initialization needs to reach the same validation loss $\ell$, directly testing whether adaptation requires global representation rewriting or low-dimensional specialization.

**2. Unpaired EM Linear Probe & Retrieval Forecast: Testing Latent Temporal Structure Before Fine-Tuning**

If language pretraining natively shapes a time-series-compatible manifold, realistic temporal trajectories should be linearly decodable from frozen LLM activations without any time-series fine-tuning. The authors pass 1,920 WikiText-103 passages (512 tokens each) through frozen Qwen3-0.6B, concatenate hidden states across all 28 layers into 28,672-dimensional vectors, and apply a single shared linear projection $\hat{y}_{i,t} = \mathbf{w}^\top \mathbf{h}_{i,t} + b$ independently at every timestep followed by z-score normalization. Because no ground-truth pairing exists between text and numerical series, the probe is trained with an EM-style objective: at each step, every decoded sequence is matched to its lowest-MSE neighbor among 128 candidates sampled from a bank of 10,000 real GiftEval series, regularized by a power spectral density (PSD) cosine diversity penalty to prevent mode collapse:

$$\mathcal{L} = \frac{1}{B}\sum_{i=1}^{B}\frac{1}{T}\|\hat{\mathbf{y}}_i - \mathbf{Y}_{j_i^*}\|^2 + \lambda \frac{1}{|\mathcal{P}|}\sum_{(i,j)\in\mathcal{P}}\cos\bigl(|\mathrm{FFT}(\hat{\mathbf{y}}_i)|^2, |\mathrm{FFT}(\hat{\mathbf{y}}_j)|^2\bigr)$$

To confirm that decoded signals carry genuine predictive continuation dynamics rather than superficial shape overlap, the authors evaluate retrieval-based forecasting on 500 GiftEval series: given only the first 256 timesteps, they retrieve the WikiText projection with the smallest prefix MSE among 10,000 candidates and use its trailing 256 steps as the forecast against a last-value carry-forward baseline. A $2 \times 2$ ablation crossing pretrained vs. random weights with WikiText vs. random tokens cleanly decouples architectural bias, input regularity, and learned weights.

**3. Gradient Alignment & Effective Rank Dynamics: Explaining Early Convergence and Capacity Redistribution**

To understand why pretrained models descend the loss curve immediately while randomly initialized models stall, the authors draw on the zero-sum learning perspective of conflicting per-example gradients. Across checkpoints on a fixed held-out batch of 32 time series, they compute per-sample parameter gradients and measure gradient alignment as the mean off-diagonal pairwise cosine similarity. High initial alignment indicates that diverse series push parameters in mutually reinforcing directions from step one, bypassing the destructive interference phase that random initialization must first resolve.

In parallel, representational evolution is tracked by accumulating centered hidden-state covariance matrices $\Sigma$ across 10,000 GiftEval validation windows (and 10,000 WikiText sequences, excluding position 0 to avoid attention-sink artifacts) for all 28 layers and computing the effective rank:

$$\mathrm{erank}(\Sigma) = \exp\Bigl(-\sum_i p_i \log p_i\Bigr), \quad p_i = \frac{\lambda_i}{\sum_j \lambda_j}$$

Comparing global and per-layer log-ratios of effective rank cleanly separates random initialization's uniform collapse from near-isotropy against language initialization's selective redistribution, which preserves and expands middle-layer capacity while compressing peripheral layers and forgetting text-specific directions.

**4. Synthetic Geometry, Crosscoders & Causal Ablation: Pinpointing Reused Features and Circuits**

To inspect whether pretrained and randomly initialized models arrive at identical or distinct internal geometries, the authors feed five synthetic waveforms of length 512 (sine, square, sawtooth, two-frequency sum, and linear trend plus oscillation) into Base, LangInit, and RandInit models. They compare 2D PCA explained variance across layers, CKA alignment at layer 13, and full-space phase coherence defined as the ratio of mean Euclidean distance between same-phase positions to the mean distance over all pairs.

To determine whether reused directions correspond to interpretable cross-modal primitives, one sparse linear crosscoder is trained per layer with a shared encoder mapping both pretrained activations on decimal-string time series and fine-tuned activations on binned time series into a 4,096-dimensional Top-$K$ ($K=64$) latent space, paired with separate domain decoders. Balanced cross-domain features are then inspected via their top-activating time-series windows and WikiText passages. Finally, because IO Only shares identical 28-layer transformer weights with the pretrained LLM, the authors zero-ablate all 476 components (448 attention heads and 28 MLPs) individually and cumulatively on periodic vs. non-periodic synthetic controls, ranking components by periodicity selectivity and testing the resulting core circuit directly on pretrained WikiText language modeling.

### Loss & Training
Forecasting models are trained with a Chronos-Bolt-style weighted quantile (pinball) loss over nine quantile levels $\mathcal{Q} = \{0.1, 0.2, \dots, 0.9\}$:

$$\mathcal{L} = \frac{1}{T\cdot|\mathcal{Q}|}\sum_{t=1}^{T}\sum_{\tau\in\mathcal{Q}}\rho_\tau(y_t - \hat{q}_{t,\tau}), \quad \rho_\tau(u) = u\cdot(\tau - \mathbf{1}[u < 0])$$

Output logits pass through a temperature-scaled softmax ($10^{-2}$) to form a categorical distribution over ordered bins, defining a discrete CDF inverted in a single forward pass for non-crossing probabilistic forecasts. All runs train on GiftEval Pretrain (152 sub-datasets, stride 600) with AdamW, 3% linear warmup plus cosine decay, effective batch size 128, bf16 precision, and random seed 420 (~12 hours on 8 A100 GPUs per model). LoRA adapters target `q_proj, k_proj, v_proj, o_proj` ($r \in \{4, 8\}$, $\alpha \in \{16, 32\}$, dropout 0.05). The linear probe trains with Adam ($\eta=10^{-3}$, $\lambda=0.5$, batch size 32) for 100 epochs; crosscoders optimize summed dual-domain MSE with AuxK dead-feature recovery for up to 10,000 steps.

## Key Experimental Results

### Main Results
Evaluated on 1,000 held-out GiftEval windows, language-pretrained models converge substantially faster than randomly initialized counterparts across every adaptation regime. At training step 128 (Table below), pretrained LoRA Attn reaches $h=1$ CRPS of 20.10 versus 154.5 for random LoRA Attn, while pretrained Full Finetune achieves 49.51 versus 151.8. By step 4,096, both initializations converge to comparable error levels competitive with Chronos and ARIMA, confirming that pretraining primarily accelerates optimization. Quantified via effective data transfer, Full Finetune achieves $D_T = 6.8$, LoRA Attn retains $D_T = 5.2$, LoRA Attn+IO reaches $D_T = 3.4$, and IO Only reaches $D_T = 2.3$.

| Model / Regime (Step 128) | $h=1$ CRPS↓ | $h=1$ MSE↓ | $h=1$ MASE↓ | $h=64$ CRPS↓ | $h=64$ MSE↓ |
|------|------|------|------|------|------|
| **Pretrained — Full Finetune** | 49.51 | 10,461 | **1.561** | **119.0** | 271,341 |
| **Pretrained — IO Only** | 59.56 | 84,846 | 3.430 | 141.5 | 319,226 |
| **Pretrained — LoRA Attn** | **20.10** | **8,818** | 1.607 | 137.2 | **259,652** |
| **Pretrained — LoRA Attn+IO** | 22.54 | 11,220 | 1.702 | 138.8 | 265,546 |
| Random Init — Full Finetune | 151.8 | 415,339 | 7.819 | 168.9 | 583,696 |
| Random Init — IO Only | 111.6 | 280,932 | 6.565 | 141.3 | 445,540 |
| Random Init — LoRA Attn | 154.5 | 430,387 | 7.872 | 171.4 | 592,435 |
| Random Init — LoRA Attn+IO | 50.68 | 59,864 | 3.438 | 137.9 | 346,961 |
| Chronos-Bolt (Baseline) | 14.94 | 5,409 | 0.934 | 101.9 | 251,450 |
| Chronos-2 (Baseline) | 10.89 | 2,886 | 0.830 | 102.4 | 255,127 |
| ARIMA (Baseline) | 11.94 | 3,327 | 0.805 | 116.6 | 345,041 |
| Qwen3 Text Zero-Shot (Baseline) | 213.5 | 2.6M | 376,667 | 489.1 | 213.1M |

In the frozen linear probe experiment, 1,920 decoded WikiText sequences map to 686 distinct real GiftEval series (36% unique coverage) and generalize smoothly to 1,000 unseen WikiText passages (mean nearest-neighbor MSE 0.72 vs. 0.67 on training text). In zero-training retrieval forecasting across 500 GiftEval queries, retrieved WikiText projections achieve MSE 1.91 compared to 2.27 for last-value carry-forward (16% lower); although retrieval wins on 37% of queries, its wins yield a median $4\times$ lower MSE by capturing trends and level shifts.

| Top-$K$ Unique Matches | Text + PT (MSE↓) | Text + RandInit (MSE↓) | Rand Tokens + PT (MSE↓) | Rand Tokens + RandInit (MSE↓) |
|------|------|------|------|------|
| $K = 4$ | **0.254** | 0.383 | 0.330 | 0.412 |
| $K = 54$ | **0.350** | 0.721 | — | 0.755 |
| $K = 99$ | **0.383** | 0.825 | — | 0.862 |
| $K = 200$ | **0.441** | 0.971 | — | 1.004 |
| $K = 686$ | **0.639** | — | — | — |

### Ablation Study
The $2 \times 2$ probe ablation above confirms that neither transformer architecture nor text input alone suffices: random weights drop unique coverage to 2.8% (54 distinct matches), while feeding random tokens into pretrained weights collapses coverage to 0.2% (4 matches). The table below summarizes zero-ablation and cumulative ablation results over all 476 components of the IO Only model, isolating a strongly superadditive periodicity circuit in Layer 1.

| Ablation Config | $\Delta\mathcal{L}_{\text{periodic}}$ | $\sum \Delta\mathcal{L}_{\text{indiv.}}$ | Superadditivity $\rho$ | $\Delta\mathcal{L}_{\text{control}}$ | Note |
|------|------|------|------|------|------|
| Single: MLPL1 | 5.75 | 5.75 | — | 2.31 | Largest individual impact; selectivity 3.44 |
| Single: Head L1H4 | 4.50 | 4.50 | — | 0.69 | Highest selectivity in Layer 1 (3.81) |
| Single: Head L20H0 | 3.40 | 3.40 | — | 0.13 | Minimal control impact; selectivity 3.28 |
| Pair: Head L1H4 + MLPL1 | 15.50 | 10.25 | **1.51** | 2.38 | Only pair among 28 exceeding $\rho > 1.2$ |
| Top-3 (+ Head L20H0) | 18.55 | 13.65 | **1.36** | 3.69 | Remains superadditive; core circuit saturates |
| Top-5 (+ L21H8, L23H6) | 18.55 | 17.50 | 1.06 | 3.00 | Marginal gain flattens; WikiText mean $\Delta\mathcal{L}=4.53$ nats |
| All Top-8 | 18.30 | 23.65 | 0.77 | 3.13 | Enters subadditive regime due to compensation |

### Key Findings
- **Low-rank updates preserve most transfer benefits**: Attention-only LoRA achieves $D_T = 5.2$ (compared to 6.8 for full fine-tuning) and reaches $h=1$ CRPS 20.10 at step 128 versus 49.51 for full fine-tuning, supporting the view that transfer primarily selects and aligns pre-existing directions.
- **Coherent gradients drive early optimization**: Pretrained models exhibit high per-sample gradient cosine alignment from step 1 and reduce CRPS immediately, whereas randomly initialized models hover near zero alignment until steps 64–256 (with a sharp phase transition around step 300 on sine waves) before loss begins to fall.
- **Effective rank exposes middle-layer reuse and language forgetting**: On time series, RandInit collapses uniformly from near-isotropic ($\sim 440$) to $\sim 10$ within 500 steps; LangInit declines smoothly from $\sim 50$ to $\sim 27$ while redistributing capacity—shrinking early and late layers while expanding middle layers ($\sim 8$–$17$). Concurrently, LangInit's text effective rank drops from $\sim 165$ to $\sim 25$ (an 85% drop) alongside rising perplexity, confirming catastrophic forgetting of language-specific directions.
- **Reuse vs. reinvention yields distinct global geometry with equivalent local structure**: On sine waves, RandInit learns clean, homogeneous 2D arcs across all 28 layers (67–79% variance in 2 PCs; 72–73% at layers 8/13/18), whereas LangInit preserves complex, layer-varying loops (17–49% across all layers; 25–41% at layers 8/13/18). Yet layer-13 CKA between LangInit and RandInit reaches 0.855–0.988 across synthetic waveforms, showing that both encode the same relational phase structure via different geometric paths.
- **Shared crosscoder features and causal circuits bridge modalities**: Shared PT–FT features cluster in layers 7–10, linking magnitude jumps/plateaus to measurements and unit conversions (L10 F1712), volatile regime switches to tropical cyclone narratives (L9 F2469), isolated spikes to timestamped naval battles (L7 F3888), and NaN windows to `<unk>` and incomplete references (L8 F2567). Ablating the top-5 periodicity circuit on pretrained WikiText raises mean cross-entropy by 4.53 nats (two orders of magnitude above any single head's $\le 0.04$), degrading repetitive enumerations and parallel templates most ($\Delta\mathcal{L} = 8$–$9$) while barely affecting dense non-repetitive prose ($\Delta\mathcal{L} < 2$).

## Highlights & Insights
- **Unpaired EM linear probing with spectral diversity regularization**: Because natural language and numerical series lack paired supervision, combining nearest-neighbor EM matching with a PSD cosine diversity penalty offers an elegant way to demonstrate latent cross-modal manifold compatibility directly on frozen weights.
- **A unifying geometric resolution to conflicting LLM-for-TS findings**: The paper cleanly reconciles why some benchmarks report null gains while others find large improvements—given ample data and steps, random initialization invents a simpler low-dimensional geometry that catches up, whereas in low-data, early-training, or shifted regimes, pretrained manifolds provide immediate coherent gradients and reusable temporal primitives.
- **An end-to-end diagnostic suite transferable across modalities**: Linking effective data transfer, gradient alignment, layerwise effective rank, synthetic PCA/CKA, sparse crosscoders, and superadditive circuit ablations provides a reusable template for studying transfer from language models to audio, biological sequences, or robotic control trajectories.

## Limitations & Future Work
- **Single backbone, corpus, and tokenization scheme**: All experiments rely on Qwen3-0.6B, GiftEval, and 1,024-bin uniform discretization; verifying whether the same geometric mechanism holds at larger scales (7B+) or with continuous patch-based tokenizers remains open.
- **Manifold compatibility does not imply optimality**: Linear probing proves that pretrained states contain time-series-compatible directions, not that this subspace is optimal for forecasting; indeed, after 4,096 steps pretrained initialization converges to roughly the same error floor as random initialization and trails specialized Chronos-2 at early checkpoints.
- **Preliminary separation of gradient causes and causal circuits**: The authors note that initial gradient coherence has not yet been fully disentangled between manifold geometry and pretrained weight statistics. Likewise, crosscoder inspection covers only a subset of middle-layer features, and not every degraded WikiText passage in the circuit ablation displays obvious repetition, motivating finer-grained activation or path patching in future work.

## Related Work & Insights
- **vs Tan et al. (2024) / Zheng et al. (2025)**: Prior critical studies argued that LLM backbones add little value to time-series forecasting beyond architecture or tokenization. Holding architecture and tokenization strictly fixed, this paper shows that while asymptotic accuracy converges, language pretraining yields up to $6.8\times$ effective data transfer early in training and operates through a fundamentally different representational geometry.
- **vs Chronos (Ansari et al., 2024) / Time-LLM (Jin et al., 2023)**: Chronos popularized discretized next-token forecasting and Time-LLM aligned frozen LLMs via text prototypes. This work adopts tokenized quantile forecasting not to chase benchmark leadership, but to strip out lexical semantics and explain why even parameter-efficient LoRA succeeds via direction alignment.
- **vs The Platonic Representation Hypothesis (Huh et al., 2024) / Li et al. (2025)**: Building on universal cross-modal geometry and representation-phase dynamics, this paper supplies concrete mechanistic evidence—from frozen manifolds and middle-layer rank expansion to shared crosscoder motifs and Layer-1 circuits—suggesting that any rich autoregressive sequence model may support similar geometric transfer.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframes LLM-to-time-series transfer from semantics to representational geometry with an inventive unpaired EM probe and cross-modal circuit attribution.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Tightly connects forecasting curves, probing, retrieval, gradient alignment, effective rank, crosscoders, and causal ablations, limited mainly by using one 0.6B backbone and one binning scheme.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, well-paced narrative with clear figures and candid discussion of limitations.
- Value: ⭐⭐⭐⭐⭐ Reconciles a central empirical debate in time-series foundation models and establishes a practical diagnostic blueprint for cross-modal transfer.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] TimeVista: Exploring and Exploiting Vision-Language Models as Judges for Time Series Forecasting](timevista_exploring_and_exploiting_vision-language_models_as_judges_for_time_ser.md)
- [\[ACL 2025\] CTPD: Cross-Modal Temporal Pattern Discovery for Enhanced Multimodal Electronic Health Records Analysis](../../ACL2025/time_series/ctpd_cross-modal_temporal_pattern_discovery_for_enhanced_multimodal_electronic_h.md)
- [\[ICML 2025\] Learning Soft Sparse Shapes for Efficient Time-Series Classification](../../ICML2025/time_series/learning_soft_sparse_shapes_for_efficient_time-series_classification.md)
- [\[ICLR 2026\] Repurposing Foundation Model for Generalizable Medical Time Series Classification](../../ICLR2026/time_series/repurposing_foundation_model_for_generalizable_medical_time_series_classificatio.md)
- [\[ICML 2026\] Mix, Don't Pick: Why Synthetic Corpus Composition Matters for Time Series Foundation Model Pretraining](../../ICML2026/time_series/mix_dont_pick_why_synthetic_corpus_composition_matters_for_time_series_foundatio.md)

</div>

<!-- RELATED:END -->

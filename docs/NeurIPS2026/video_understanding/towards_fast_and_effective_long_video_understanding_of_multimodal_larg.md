---
title: >-
  [Paper Note] Towards Fast and Effective Long Video Understanding of Multimodal Large Language Models via Adaptive Quasi-Gaussian Sampling
description: >-
  [NeurIPS 2026][others][Long Video Understanding] Proposes AdaQ, a training-free adaptive Quasi-Gaussian sampling framework that adjusts sampling temperature and 3-sigma confidence intervals using query-frame similarity variance, outperforming SOTA keyframe selection across four benchmarks.
tags:
  - NeurIPS 2026
  - others
  - Multimodal Large Language Models
  - Long Video Understanding
  - Keyframe Selection
  - Quasi-Gaussian Sampling
date: 2026-11-01
content_hash: b847f314f4c657b2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/towards_fast_and_effective_long_video_understanding_of_multimodal_larg/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/towards_fast_and_effective_long_video_understanding_of_multimodal_larg/) for clean math rendering, diagrams, and cross-venue search.

# Towards Fast and Effective Long Video Understanding of Multimodal Large Language Models via Adaptive Quasi-Gaussian Sampling

**Conference**: NeurIPS 2026  
**arXiv**: [2606.24187](https://arxiv.org/abs/2606.24187)  
**Code**: [https://github.com/Zkayovo-xmu/AdaQ](https://github.com/Zkayovo-xmu/AdaQ)  
**Area**: Video Understanding  
**Keywords**: Multimodal Large Language Models, Long Video Understanding, Keyframe Selection, Quasi-Gaussian Distribution, 3-Sigma Rule  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/towards_fast_and_effective_long_video_understanding_of_multimodal_larg/](https://en.papernotes.org/NeurIPS2026/video_understanding/towards_fast_and_effective_long_video_understanding_of_multimodal_larg/)  

## TL;DR

To overcome the lack of flexibility and noise susceptibility in hard keyframe selection for long video understanding, this paper proposes AdaQ, a training-free adaptive Quasi-Gaussian sampling approach that dynamically modulates the sampling temperature and $3\text{-}\sigma$ interval via query-frame similarity variance, delivering substantial efficiency gains and outperforming existing keyframe selection methods and uniform sampling baselines across four MLLMs.

## Background & Motivation

Multimodal Large Language Models (MLLMs) have achieved remarkable breakthroughs across diverse vision-language reasoning benchmarks, yet long video understanding remains a daunting computational bottleneck. When processing an hour-long video with 1,000 candidate frames, advanced foundation models such as Qwen3-VL-8B demand roughly 58GB of GPU memory and require over 3.28 minutes for a single inference pass. Such exorbitant computation and memory footprints severely constrain the real-world deployment of MLLMs in latency-critical and resource-constrained environments.

To alleviate this burden, keyframe selection inspired by LLM retrieval-augmented generation (RAG) paradigms has emerged as a natural remedy. Typically, an external, lightweight vision-language embedding model (e.g., CLIP, LongCLIP, or BLIP) computes cosine similarities between individual video frames and user queries to pick a compact subset of Top-K frames. However, existing keyframe selection schemes suffer from two fundamental weaknesses: first, an acute lack of flexibility across diverse video query types. Hard Top-K filtering concentrates heavily on isolated, high-similarity snippets. While effective for localized Needle-in-a-Haystack (NIH) questions, it severely harms global, holistic video comprehension tasks (such as event summarization and video-level reasoning), where uniform frame sampling often provides a much broader and superior temporal receptive field. Second, severe sensitivity to similarity noise. Small vision-language embedding models are predominantly pretrained on static image-caption pairs, exhibiting pronounced domain shifts and noisy score fluctuations on continuous dynamic video streams. Hard truncation readily selects spurious outlier frames while discarding indispensable surrounding context. Furthermore, naively normalizing similarity scores into a standard Softmax probability distribution fails because the vast number of candidate frames dilutes probability mass, rendering the resulting distribution overly smooth and incapable of separating critical clues from background noise.

A key empirical observation resolves this dilemma: different query types exhibit starkly contrasting similarity variance signatures. Localized needle queries evoke sharp responses on only a tiny fraction of frames, yielding small similarity variance; conversely, global understanding queries trigger diffuse contextual correlations across multiple video segments, producing substantially larger variance. **Core idea: formulate long-video keyframe selection as an adaptive Quasi-Gaussian sampling process governed by the 3-sigma confidence principle, using sample-level similarity variance to dynamically scale the sampling temperature and reshape the 3-sigma candidate window for robust, training-free weighted frame sampling.**

## Method

### Overall Architecture

Given an untrimmed long video $V$ (represented by $T$ candidate frames uniformly extracted at 1 FPS) and a user instruction $Q$, the objective of AdaQ is to extract an ordered subset of $K$ salient keyframes $V_{\text{key}}$ without updating any model parameters. The end-to-end framework operates across four sequential stages: First, a frozen pretrained vision-language embedding model extracts cross-modal similarity scores between each candidate frame and the textual query. Second, a variance-driven adaptive temperature module computes the sample variance across normalized similarity scores to determine an instance-specific temperature $\tau$. Third, a discrete Quasi-Gaussian probability distribution is formed around the peak similarity frame, and candidate frames falling outside the bounded $3\text{-}\sigma$ confidence interval are suppressed to zero probability. Fourth, probability-weighted sampling without replacement selects $K$ keyframes from the valid candidate subset, which are re-sorted according to their original timestamps and forwarded to the downstream MLLM.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Long Video & Query<br/>Uniformly sample T frames at 1 FPS"] --> B["Feature Similarity Computation<br/>Compute VL embedding cosine scores"]
    B --> C["Variance-Driven Adaptive Temperature<br/>Dynamically scale temperature by similarity variance"]
    C --> D["Quasi-Gaussian 3-sigma Interval Truncation<br/>Define high-confidence candidate set and suppress noise"]
    D --> E["Weighted Probability Sampling & Timestamp Re-sorting<br/>Draw K keyframes without replacement"]
    E --> F["Downstream MLLM Inference & Answer Generation"]
```

### Key Designs

**1. Variance-Driven Adaptive Temperature: Resolving Distribution Flatness and Task Disparity**

Standard Softmax normalization applied over hundreds or thousands of candidate frames results in an overly smooth probability landscape, where subtle differences between critical frames and ordinary backgrounds are blurred. AdaQ leverages the empirical insight that task difficulty and temporal evidence distribution are reflected directly in the similarity variance. To dynamically modulate distribution sharpness, AdaQ applies Min-Max normalization to the raw cosine similarity scores $s_i$ to yield $\tilde{s}_i \in [0, 1]$, computes the mean $\mu = \frac{1}{T}\sum_{i=1}^{T}\tilde{s}_i$, and sets the temperature parameter $\tau$ proportional to the sample variance:

$$\tau = \gamma \cdot \frac{1}{T}\sum_{i=1}^{T}(\tilde{s}_i - \mu)^2$$

where $\gamma$ is the sole hyper-parameter governing the variance scaling (empirically set to a robust default of 0.5 across almost all benchmarks and backbone models). For needle-in-a-haystack queries where relevant cues are localized, the similarity scores exhibit low variance, generating a small $\tau$ that exponentiates peak probability mass and sharpens the distribution. For global summarization queries with diffuse relevance, the larger variance increases $\tau$, softening the probability curve to ensure broad temporal coverage.

**2. Quasi-Gaussian Distribution and 3-Sigma Interval Truncation: Bounded Noise Suppression**

Sampling directly from an unconstrained probability distribution over all candidate frames inevitably allows spurious background frames in the long tail to accumulate non-negligible sampling probability. Conversely, rigid Top-K selection completely discards probabilistic uncertainty. Inspired by the $3\text{-}\sigma$ rule of Gaussian distributions—where approximately 99.73% of probability mass resides within $|X - \mu| \le 3\sigma$ and outside samples are considered abnormal—AdaQ formalizes discrete Quasi-Gaussian sampling centered at the peak probability index $\hat{\mu} = \arg\max_j p_j$:

$$p_i = \frac{\exp(s_i / \tau)}{\sum_{j=1}^{T} \exp(s_j / \tau)}$$

By ordering candidate frame indices $\mathcal{I}$ based on similarity distances from $\hat{\mu}$, AdaQ identifies a valid high-probability subset $Z \subseteq \mathcal{I}$ satisfying cumulative threshold $\theta$:

$$P(\hat{\mu} - 3\hat{\sigma} \le i \le \hat{\mu} + 3\hat{\sigma}) = \sum_{i \in Z} p_i = p_{\hat{\mu}} \sum_{i \in Z} \exp\left(-\frac{s_{\hat{\mu}} - s_i}{\tau}\right) = \theta$$

Because the effective candidate set size $|Z|$ is positively correlated with temperature ($|Z| \propto \tau$), smaller temperatures for local queries contract $|Z|$ into a compact temporal neighborhood, whereas higher temperatures for global queries expand $|Z|$ across the full video span. All frames outside the $3\text{-}\sigma$ interval are strictly pruned from receiving probability mass, providing robust immunity against embedding noise.

**3. Weighted Probability Sampling and Temporal Re-sorting: Balancing Saliency and Diversity**

Even within the high-confidence set $Z$, deterministic top-ranked selection frequently collects temporally adjacent, redundant frames that duplicate visual information while missing secondary cues. To preserve both semantic relevance and temporal diversity, AdaQ renormalizes the probabilities over valid subset $Z$ into $P_Z$, and conducts probability-weighted sampling without replacement using Tillé's algorithm to retrieve $K$ distinct frames:

$$V_{\text{key}} \sim \mathrm{Sample}(\{V_i\}_{i \in Z}, P_Z, K)$$

Each frame in $Z$ is selected with probability proportional to its adjusted Quasi-Gaussian weight, allowing prominent frames a dominant chance of inclusion while maintaining exploration opportunities for informative lower-probability moments. Finally, the sampled $K$ frames are sorted chronologically by their original video timestamps, guaranteeing that temporal sequentiality is preserved when visual tokens enter the MLLM.

## Key Experimental Results

### Main Results

The authors evaluate AdaQ on four established long-video benchmarks: LongVideoBench (LVB), Video-MME, LVBench, and MLVU. AdaQ is implemented across four MLLM backbones (LLaVA-OneVision-7B, LLaVA-Video-7B, Qwen2.5-VL-7B, Qwen3-VL-8B) with three vision-language embedding extractors (CLIP, BLIP, LongCLIP). The primary results under standard frame allocations are summarized below:

| Backbone Model | Sampling Method | Embedding Extractor | Frames | LongVideoBench | Video-MME | LVBench | MLVU | Avg. Rel. Gain vs. Uniform |
|---|---|---|---|---|---|---|---|---|
| LLaVA-OneVision-7B | Uniform (Baseline) | - | 32 | 56.8 | 58.3 | 38.6 | 63.7 | - |
| LLaVA-OneVision-7B | Top-K | CLIP | 32 | 58.3 (+1.5) | 58.9 (+0.6) | 43.8 (+5.2) | 66.9 (+3.2) | +5.5% |
| LLaVA-OneVision-7B | AKS | BLIP | 32 | 59.3 (+2.6) | 58.4 (+0.1) | 43.5 (+4.9) | 66.8 (+3.1) | +5.5% |
| LLaVA-OneVision-7B | Q-Frame | LongCLIP | 32 | 59.4 (+2.6) | 58.4 (+0.1) | 44.3 (+5.7) | 68.5 (+4.8) | +6.8% |
| LLaVA-OneVision-7B | **AdaQ (Ours)** | CLIP | 32 | 59.8 (+3.0) | 59.3 (+1.0) | 44.3 (+5.7) | 68.5 (+4.8) | **+7.3%** |
| LLaVA-OneVision-7B | **AdaQ (Ours)** | LongCLIP | 32 | 60.0 (+3.2) | 59.5 (+1.2) | 44.8 (+6.2) | 69.4 (+5.7) | **+8.2%** |
| LLaVA-Video-7B | Uniform (Baseline) | - | 64 | 58.9 | 64.2 | 41.9 | 69.5 | - |
| LLaVA-Video-7B | Top-K | CLIP | 64 | 59.5 (+0.6) | 64.4 (+0.2) | 46.9 (+5.0) | 71.2 (+1.7) | +3.9% |
| LLaVA-Video-7B | OneClip-RAG | CLIP | 64 | 62.5 (+3.6) | 65.2 (+1.0) | 48.2 (+6.3) | 71.2 (+1.7) | +6.3% |
| LLaVA-Video-7B | AKS | BLIP | 64 | 62.7 (+3.8) | 65.3 (+1.1) | 47.6 (+5.7) | 71.8 (+2.3) | +6.3% |
| LLaVA-Video-7B | Q-Frame | LongCLIP | 64 | 61.5 (+2.6) | 64.7 (+0.5) | 47.1 (+5.2) | 72.4 (+2.9) | +5.4% |
| LLaVA-Video-7B | **AdaQ (Ours)** | CLIP | 64 | 63.1 (+4.2) | 66.0 (+1.8) | 48.5 (+6.6) | 72.6 (+3.1) | **+7.5%** |
| LLaVA-Video-7B | **AdaQ (Ours)** | LongCLIP | 64 | 63.2 (+4.3) | 65.3 (+1.1) | 49.1 (+7.2) | 74.2 (+4.7) | **+8.2%** |
| Qwen3-VL-8B | Uniform (Baseline) | - | 64 | 62.2 | 67.6 | 43.6 | 71.0 | - |
| Qwen3-VL-8B | Top-K | CLIP | 64 | 64.1 (+1.9) | 67.7 (+0.1) | 49.2 (+5.6) | 73.2 (+2.2) | +4.8% |
| Qwen3-VL-8B | AKS | BLIP | 64 | 65.2 (+2.4) | 68.6 (+1.0) | 49.0 (+5.6) | 74.2 (+3.2) | +5.8% |
| Qwen3-VL-8B | Q-Frame | LongCLIP | 64 | 65.0 (+2.8) | 67.9 (+0.3) | 50.2 (+6.6) | 74.7 (+3.7) | +6.3% |
| Qwen3-VL-8B | **AdaQ (Ours)** | CLIP | 64 | 66.5 (+4.3) | 69.8 (+2.2) | 50.6 (+7.0) | 75.0 (+4.0) | **+8.0%** |
| Qwen3-VL-8B | **AdaQ (Ours)** | LongCLIP | 64 | 66.9 (+4.7) | 69.6 (+2.0) | 51.4 (+7.8) | 76.4 (+5.4) | **+9.0%** |

Remarkably, equipped with AdaQ and using only 64 frames, Qwen3-VL-8B achieves scores of 66.9 on LVB, 69.4 on Video-MME, 51.4 on LVBench, and 76.4 on MLVU, outperforming commercial GPT-4o (256 frames, 0.5 FPS: 66.7, 71.9, 34.7, 64.6) by an average margin of 15.8%. Scaling to Qwen3-VL-30B with AdaQ (64 frames) pushes benchmarks to 70.2 on LVB, 71.1 on Video-MME, 52.4 on LVBench, and 77.8 on MLVU.

### Ablation Study

**1. Probability Adjustment and Confidence Truncation Intervals (Qwen3-VL-8B, 64 Frames)**

| Configuration | Probability Formulation | Sampling Scope | LongVideoBench | Video-MME | LVBench | MLVU | Avg. Rel. Gain |
|---|---|---|---|---|---|---|---|
| Uniform (Baseline) | None (uniform sampling) | Full Video (All) | 62.2 | 67.6 | 43.6 | 71.0 | - |
| Probs-Ori | Raw Softmax Probabilities | All Candidate Frames | 62.5 (+0.3) | 68.0 (+0.4) | 44.1 (+0.5) | 70.8 (-0.2) | +0.5% |
| Probs-Adjusted | Variance-Scaled Temperature | All Candidate Frames | 66.0 (+3.8) | 69.4 (+1.8) | 50.0 (+6.4) | 74.8 (+3.8) | +7.2% |
| AdaQ ($2\text{-}\sigma$) | Variance-Scaled Temperature | $2\text{-}\sigma$ Bounded Interval | 65.7 (+3.5) | 69.1 (+1.5) | 51.9 (+8.3) | 74.6 (+3.6) | +8.0% |
| **AdaQ ($3\text{-}\sigma$)** | **Variance-Scaled Temperature** | **$3\text{-}\sigma$ Standard Interval** | **66.5 (+4.3)** | **69.8 (+2.2)** | **50.6 (+7.0)** | **75.0 (+4.0)** | **+8.0%** |

**2. Number of Sampled Keyframes (Qwen3-VL-8B with CLIP)**

| Frame Budget $K$ | Uniform Baseline | Top-K Selection | AdaQ (Ours) | AdaQ Net Gain vs. Uniform | Top-K Net Gain vs. Uniform |
|---|---|---|---|---|---|
| 32 frames | 58.0 (mean) | 60.5 (+4.6%) | **62.6 (+8.6%)** | +4.6 | +2.5 |
| 64 frames | 60.9 (mean) | 63.7 (+5.2%) | **65.5 (+8.2%)** | +4.6 | +2.8 |
| 128 frames | 64.3 (mean) | 66.0 (+3.2%) | **66.7 (+4.3%)** | +2.4 | +1.7 |
| 256 frames | 66.3 (mean) | 67.4 (+1.8%) | **67.9 (+2.7%)** | +1.6 | +1.1 |

### Key Findings

- **Similarity variance is the key driver of adaptive accuracy**: Merely sampling from raw Softmax probabilities (Probs-Ori) produces a negligible +0.5% average gain over uniform sampling. In contrast, dynamically scaling the temperature via similarity variance (Probs-Adjusted) unlocks a +7.2% average gain, proving that reshaping probability sharpness in response to query semantics is essential.
- **$3\text{-}\sigma$ truncation suppresses destructive outlier noise**: Bounding candidate selection to the $3\text{-}\sigma$ interval boosts performance across LongVideoBench and Video-MME. For needle-in-a-haystack tasks in LVBench, the tighter $2\text{-}\sigma$ window yields an impressive +8.3% boost, while $3\text{-}\sigma$ offers the most versatile and robust performance across diverse video genres.
- **Reaching performance saturation with extreme token savings**: Under constrained budgets of 32 or 64 frames, AdaQ achieves substantial relative gains (+8.6% and +8.2%), enabling 64-frame models to match or surpass the accuracy of 128-frame or 256-frame uniform and Top-K baselines.

## Highlights & Insights

- **Statistical Confidence Principle for Cross-Modal Retrieval**: Unlike heuristic thresholding or ad-hoc top-p sampling, AdaQ grounds keyframe selection in the classical $3\text{-}\sigma$ rule of Gaussian distributions. By treating frame selection as sampling from a structured confidence band, it naturally bridges hard deterministic selection and unconstrained soft sampling.
- **Unsupervised Task Differentiation via Score Variance**: The framework captures the statistical variance divergence between local needle-finding and global holistic video queries. It operates with zero prompt engineering and requires tuning only a single hyper-parameter ($\gamma=0.5$), making it exceptionally practical and generalizable.
- **Seamless Training-Free Plug-and-Play Integration**: AdaQ requires no gradient backpropagation or parameter adaptation. Operating entirely via lightweight vector operations on CPU/GPU memory, it plugs directly into any combination of visual embedders and downstream multimodal LLMs.

## Limitations & Future Work

- **Dependence on Vision-Language Pretrained Embedding Geometry**: While AdaQ mitigates similarity noise, its initial sampling distribution is still bounded by the cross-modal alignment quality of the embedding model. When long video reasoning involves complex causal logic or temporal multi-hop reasoning that static frame embedders fail to capture, the Quasi-Gaussian distribution may center around false positives.
- **Unimodal Assumption under Multi-Event Compound Queries**: The current formulation models a Quasi-Gaussian distribution anchored to a single global maximum peak $\hat{\mu}$. If a compound query specifies multiple parallel events occurring at distant timestamps, a single Quasi-Gaussian envelope may under-sample secondary event peaks.
- **Future Directions**: Extending the architecture to a Gaussian Mixture Sampling (GMS) model that automatically discovers multiple temporal centroid peaks based on similarity spectral clustering could provide better coverage for multi-event long-form video comprehension.

## Related Work & Insights

- **vs Hard Top-K Keyframe Selection (Baseline)**: Deterministic Top-K filtering suffers from severe temporal clustering and catastrophic degradation on global understanding tasks; AdaQ uses variance-adaptive temperatures to automatically expand or contract temporal coverage while employing weighted sampling to preserve temporal diversity.
- **vs Q-Frame (Zhang et al., 2025)**: Q-Frame introduces Gumbel noise to perturb Softmax probabilities before taking hard argmax choices; AdaQ instead models a continuous confidence boundary around a Quasi-Gaussian distribution, retaining formal mathematical bounds and superior noise resilience.
- **vs BOLT (Liu et al., 2025a)**: BOLT utilizes empirical CDFs and inverse transform sampling but lacks instance-level adaptability to query types; AdaQ dynamically recalibrates the sampling temperature based on query-frame similarity variance, providing superior flexibility across diverse question domains.

## Rating

- Novelty: ⭐⭐⭐⭐☆ Translates statistical $3\text{-}\sigma$ theory and score variance into an elegant, training-free long-video keyframe selection framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations spanning four advanced MLLMs, three vision-language embedders, and four long-video benchmarks with thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical rationale, rigorous mathematical formulations, and compelling narrative flow.
- Value: ⭐⭐⭐⭐☆ High engineering and practical value for lowering memory and compute overheads in production multimodal video understanding pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICCV 2025\] Aligning Effective Tokens with Video Anomaly in Large Language Models](../../ICCV2025/video_understanding/aligning_effective_tokens_with_video_anomaly_in_large_language_models.md)
- [\[NeurIPS 2026\] VideoSTF: Stress-Testing Output Repetition in Video Large Language Models](https://en.papernotes.org/NeurIPS2026/video_understanding/videostf_stress-testing_output_repetition_in_video_large_language_models/)
- [\[NeurIPS 2026\] LookWhen? Fast Video Recognition by Learning When, Where, and What to Compute](https://en.papernotes.org/NeurIPS2026/video_understanding/lookwhen_fast_video_recognition_by_learning_when_where_and_what_to_compute/)
- [\[AAAI 2026\] MambaMia: State-Space Hierarchical Compression for Hour-Long Video Understanding in Large Multimodal Models](../../AAAI2026/video_understanding/state-space_hierarchical_compression_with_gated_attention_an.md)
- [\[NeurIPS 2026\] iCATS: Fast Video Generation via Interaction-Aware Sparse Attention and Timestep-Adaptive Sparsity](https://en.papernotes.org/NeurIPS2026/video_understanding/icats_fast_video_generation_via_interaction-aware_sparse_attention_and_timestep-/)

</div>

<!-- RELATED:END -->

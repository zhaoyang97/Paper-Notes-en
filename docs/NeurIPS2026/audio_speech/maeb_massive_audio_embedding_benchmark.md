---
title: >-
  [Paper Note] MAEB: Massive Audio Embedding Benchmark
description: >-
  [NeurIPS 2026][Audio & Speech][Audio Embedding Benchmark] Comprehensive audio embedding benchmark covering 30 tasks across speech, music, environmental sounds, and cross-modal audio-text reasoning in 100+ languages with 53 evaluated models.
tags:
  - Audio & Speech
  - Audio & Speech
  - Audio Embedding Benchmark
  - Multilingual Audio Evaluation
  - Cross-Modal Retrieval
date: 2026-10-27
content_hash: bbc3f77dcaab2559
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/maeb_massive_audio_embedding_benchmark/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/maeb_massive_audio_embedding_benchmark/) for clean math rendering, diagrams, and cross-venue search.

# MAEB: Massive Audio Embedding Benchmark

**Conference**: NeurIPS 2026  
**arXiv**: [2602.16008](https://arxiv.org/abs/2602.16008)  
**OpenReview**: [https://openreview.net/forum?id=nm06bgkKGH](https://openreview.net/forum?id=nm06bgkKGH)  
**Code**: [https://github.com/embeddings-benchmark/mteb](https://github.com/embeddings-benchmark/mteb)  
**Area**: Audio & Speech
**Keywords**: Audio Representation Benchmark, Multi-Task Audio Evaluation, Cross-Modal Retrieval, Audio Clustering, Representation Trade-Off  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/maeb_massive_audio_embedding_benchmark/](https://en.papernotes.org/NeurIPS2026/audio_speech/maeb_massive_audio_embedding_benchmark/)  

## TL;DR
The Massive Audio Embedding Benchmark (MAEB) establishes a unified, compute-efficient evaluation standard across 30 tasks in 100+ languages, evaluating 53 foundation encoders to uncover fundamental acoustic-linguistic trade-offs, pervasive clustering failures, and predictive alignment with downstream Audio LLMs.

## Background & Motivation
General-purpose audio and speech representation learning forms the foundation for modern speech recognition, music recommendation, acoustic event monitoring, and multimodal conversational agents. However, evaluation protocols in the audio domain have historically suffered from severe fragmentation. Automatic speech recognition models are typically assessed via word error rate or phonetic classification; acoustic event models focus narrowly on isolated environmental benchmarks such as ESC-50; and contrastive audio-text models are evaluated almost exclusively on isolated audio caption retrieval datasets. This lack of a unified evaluation framework prevents the community from comparing encoders systematically or tracking true cross-domain representation transfer across diverse acoustic environments.

The barrier is further amplified by severe coverage gaps and computational bottlenecks. Existing benchmarks largely ignore multilingual speech understanding, long-context audio encoding, and zero-shot cross-modal retrieval across low-resource languages. Meanwhile, naively assembling an exhaustive multi-task battery creates prohibitive evaluation costs—scaling to hundreds of GPU hours per checkpoint—which severely hinders active community development and open leaderboard maintenance.

Drawing inspiration from the proven success of MTEB, MMTEB, and MIEB in text and image representation learning, this paper extends the standardized benchmarking paradigm to the audio modality. **The core idea is to establish MAEB, a standardized, multi-domain, multilingual benchmark covering speech, music, environmental sound, and bioacoustics within the MTEB ecosystem, reducing evaluation cost via principled redundancy removal to approximately 2 GPU hours while rigorously auditing the acoustic-linguistic representation trade-offs and downstream Audio LLM predictive power.**

## Method

### Overall Architecture
MAEB provides a comprehensive, reproducible, and extensible evaluation protocol covering four acoustic domains (speech, music, environmental sound, bioacoustics) across more than 100 languages. Starting from an unfiltered curation of 98 tasks (MAEB+), the benchmark applies five formal selection criteria—semantic validity, unique domain coverage, linguistic breadth, pairwise ranking correlation filtering (Spearman $\rho > 0.8$), and computational efficiency—to yield a core 30-task benchmark alongside an audio-only subset of 19 tasks (MAEB audio). Encoders undergo standardized audio preprocessing (truncation to 30s, domain-specific resampling, native pooling) and are evaluated across seven distinct task paradigms ranging from few-shot probing to zero-shot cross-modal retrieval, with aggregate rankings determined via rank-based Borda count.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Multi-Domain Datasets<br/>Speech, Music, Sound, Bioacoustics (98 Tasks in MAEB+)"] --> B["Principled Selection & Pruning<br/>Spearman Rank Correlation (ρ > 0.8) & Runtime Filtering"]
    B --> C["MAEB Compact Suite<br/>30 Core Tasks across 100+ Languages"]
    C --> D["Standardized Preprocessing & Extraction<br/>30s Truncation / Target Resampling / Native Pooling"]
    D --> E["Unified Seven Evaluation Paradigms<br/>Probing, Zero-Shot, Clustering, Pair Clf, Retrieval, Reranking"]
    E --> F["Borda Count & Diagnostic Evaluation<br/>Acoustic-Linguistic Trade-Offs & Audio LLM Correlation"]
```

### Key Designs

**1. Principled Task Selection and High-Fidelity Compression: Achieving 3x Evaluation Speedup without Signal Degradation**

Evaluating large collections of audio tasks imposes prohibitive computational barriers for academic research teams. MAEB resolves this by applying a five-stage hierarchical curation pipeline to the initial 98-task pool (MAEB+). Directional tasks are filtered to preserve semantically natural query-target relationships (e.g., text-to-audio retrieval over audio-to-text); unique coverage tasks (such as the sole bioacoustics clustering task) are strictly retained; and linguistically rich variants are prioritized. Most crucially, pairwise model ranking correlation matrices are computed: whenever two candidate tasks exhibit a Spearman rank correlation $\rho > 0.8$, the redundant task with narrower language coverage or higher execution cost is pruned. This distills the intermediate 89-task collection down to a compact 30-task suite, achieving a 2.2x to 3.3x wall-clock speedup (e.g., reducing YAMNet runtime from 6.02 to 2.01 GPU hours, and wav2vec2-xls-r-2b from 45.62 to 26.93 GPU hours) while maintaining an exceptional Pearson score correlation of $r = 0.981$ and Spearman rank correlation of $\rho = 0.912$.

**2. Seven Standardized Evaluation Protocols: Auditing Linear, Geometric, and Cross-Modal Capabilities**

To avoid the computational burden and vulnerability to overfitting inherent to end-to-end fine-tuning, MAEB standardizes lightweight, probe-based, and metric-based evaluation protocols:
- **Classification**: Evaluated via 8-shot linear probing using Logistic Regression trained on frozen embeddings, measuring linear separability under data-constrained regimes.
- **Zero-Shot Classification**: Directly measures semantic alignment between audio embeddings and natural language label prompts (e.g., "This is a sound of dog bark") via cosine similarity.
- **Semantic Clustering**: Measures the unsupervised geometric organization of embedding spaces using MiniBatchKMeans ($k$ set to the ground-truth class count), scored via the conditional entropy metric V-measure.
- **Retrieval & Reranking**: Measures cross-modal (text-to-audio, audio-to-text) and unimodal (audio-to-audio) nearest-neighbor search using cosine similarity, reporting CV Recall@5 and NDCG@10 for retrieval, and MAP@1000 across candidate pools with hard negatives for reranking.
- **Pair Classification**: Evaluates binary verification (e.g., speaker or sound event matching) via cosine similarity scored by Average Precision.

**3. Multilingual and Multi-Domain Representation Stress Testing: Auditing Non-English and Cross-Domain Generalization**

MAEB breaks the prevailing reliance on English-centric read speech by integrating multilingual corpora covering over 100 languages, including FLEURS (102 languages), SIB-FLEURS (94 languages), MInDS-14 (14 languages), CommonVoice (43 languages), and VoxPopuli (5 languages). By assessing both unimodal acoustic classification and cross-lingual text-audio retrieval across high-resource, low-resource, and indigenous languages, the benchmark exposes generalization boundaries that single-corpus evaluations completely overlook.

**4. Borda Count Metric Aggregation: Scale-Invariant and Outlier-Robust Model Ranking**

Aggregating raw arithmetic means across heterogeneous task suites causes models to overfit tasks with artificially high baseline scales (such as reranking tasks scoring 80%+) while underweighting challenging low-scale tasks (such as clustering scoring under 20%). MAEB adopts the Borda count ranking scheme from MTEB and MMTEB: each individual task acts as a preference voter over the evaluated models. Points are awarded based on rank order within each task, producing an outlier-robust aggregate ranking that rewards consistent, balanced performance across diverse domains.

## Key Experimental Results

### Main Results
The benchmark evaluates 53 representative audio models spanning four architectural paradigms: self-supervised/acoustic encoders, sequence-to-sequence speech models, contrastive audio-text alignment models, and large audio-language models (Audio LLMs).

| Model | Paradigm | Params | MAEB Rank | Audio-Only Rank | All Tasks Mean (%) | Clf Mean (%) | Clustering Mean (%) | Reranking Mean (%) | Cross Retrieval (%) | Zero-Shot Clf (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| LCO-Embedding-Omni-7B | Large Audio-LLM | 7B | **1** | 5 | **52.2** | 58.0 | 1.7 | 78.7 | **50.3** | **64.5** |
| Qwen2-Audio-7B | Large Audio-LLM | 7B | 2 | **1** | 33.7 | 62.7 | 12.7 | **80.8** | 1.6 | 12.4 |
| Whisper-medium | Seq2Seq | 769M | 3 | 2 | 46.7 | 57.5 | 5.0 | 67.6 | - | - |
| larger_clap_general | Contrastive | 630M | 4 | 3 | 32.2 | 51.7 | 6.6 | 66.8 | 9.8 | 14.9 |
| LCO-Embedding-Omni-3B | Large Audio-LLM | 3B | 5 | 11 | 50.7 | 56.4 | 1.3 | 75.4 | **50.3** | 62.2 |
| larger_clap_music_and_speech | Contrastive | 630M | 6 | 4 | 31.9 | 51.3 | 7.7 | 65.6 | 9.3 | 13.2 |
| Whisper-base | Seq2Seq | 74M | 8 | 6 | 42.7 | 53.0 | 5.0 | 65.0 | - | - |
| CLAP-htsat-fused | Contrastive | 194M | 10 | 14 | 30.7 | 44.5 | **22.7** | 61.3 | 9.2 | 13.2 |
| AST-AudioSet | Audio Encoder | 86M | 15 | 15 | 44.2 | 48.9 | 6.9 | 77.6 | - | - |
| WavLM-large | Audio Encoder | 317M | 18 | 18 | 37.9 | 43.9 | 2.4 | 68.8 | - | - |
| YAMNet | Audio Encoder | 3.7M | 21 | 20 | 38.0 | 40.1 | 1.6 | 81.7 | - | - |
| wav2vec2-xls-r-2b | Audio Encoder | 2B | 24 | 23 | 38.7 | 48.4 | 1.4 | 62.9 | - | - |

### Ablation Study & Detailed Analyses
The table below highlights benchmark efficiency, acoustic versus linguistic feature trade-offs, and cross-modal multilingual failure modes:

| Diagnostic Dimension / Setup | Representative Model / Setting | Evaluated Metric | Quantitative Result & Observation |
|---|---|---|---|
| Benchmark Pruning (Extended $\rightarrow$ MAEB) | YAMNet | A100 GPU Hours | Reduced from 6.02h to 2.01h (3.0x speedup, Pearson $r=0.981$) |
| Benchmark Pruning (Extended $\rightarrow$ MAEB) | CLAP-htsat-fused | A100 GPU Hours | Reduced from 35.35h to 13.03h (2.7x speedup, Spearman $\rho=0.912$) |
| Acoustic vs. Linguistic Trade-Off (VoxPopuli) | CLAP-htsat-unfused | Gender ID vs. Language ID Acc | Gender 94.4% vs. Language 30.0% (retains acoustic timbre, loses linguistic identity) |
| Acoustic vs. Linguistic Trade-Off (VoxPopuli) | Whisper-medium | Gender ID vs. Language ID Acc | Gender 59.2% vs. Language 99.4% (captures linguistic content, suppresses acoustic timbre) |
| Multilingual Cross-Modal Collapse (FLEURS 102) | Most CLAP Variants | Multilingual T2A Recall@5 | Drops below 3% for most languages ($<1\%$ on low-resource pairs) |
| Multilingual Cross-Modal Alignment (FLEURS 102) | LCO-Embedding-Omni-7B | Multilingual T2A Recall@5 | Sustains 50%+ accuracy across 100+ languages via omnimodal alignment |
| Semantic Clustering Failure (All Domains) | Best Model (CLAP-htsat-fused) | Average V-measure | Peaks at only 22.7% (top overall LCO achieves 1.7%, revealing geometric cluster collapse) |

### Key Findings
- **No Universal Audio Encoder Exists**: Speech-pretrained models (Whisper, SeamlessM4T) degrade significantly on music and sound classification, while contrastive audio-text models (CLAP) score below 15% on intent classification (MInDS-14), hovering near random guessing. Across the five acoustic subdomains in MAEB+, no single model approaches the universal target score of 80; leaders are completely fragmented across domain boundaries.
- **Inherent Tension Between Acoustic and Linguistic Representations**: Low-level acoustic properties (timbre, speaker identity) and high-level linguistic semantics (phonetics, language ID, transcription) act as competing objectives in current architectures. Optimizing for timbre yields 94.4% on gender ID but drops to 30.0% on language ID (CLAP), whereas optimizing for transcription yields 99.4% on language ID but degrades gender ID to 59.2% (Whisper).
- **Multilingual Cross-Modal Alignment Collapses**: While unimodal audio-to-audio matching transfers across languages, contrastive audio-text alignment is heavily overfitted to English. On 102-language FLEURS retrieval, standard CLAP models collapse below 1% to 3% accuracy, whereas omnimodal aligned models (LCO-Embedding-Omni-7B) maintain 50%+ retrieval accuracy.
- **Unsupervised Semantic Clustering Remains Catastrophic**: All 53 models perform poorly on clustering tasks, with the highest V-measure reaching only 22.7% and leading models frequently scoring between 1% and 5%. While supervised probing demonstrates linear separability, frozen embedding spaces lack the intrinsic geometric cohesion required for unsupervised semantic grouping.
- **Strong Predictive Value for Audio LLMs**: Linear performance of audio backbones across 26 MAEB+ classification tasks exhibits a strong positive correlation ($R^2 = 0.86, p = 0.072, n = 4$) with end-to-end Audio LLM reasoning on MMAU, establishing MAEB as an efficient predictive proxy for downstream multimodal foundation model performance.

## Highlights & Insights
- **Completing the MTEB Modality Ecosystem**: Seamlessly integrates the audio domain into the established MTEB, MMTEB, and MIEB infrastructure, delivering standardized metrics, automated submissions, and public leaderboards.
- **Principled Redundancy Pruning**: Employs mathematical rank-correlation filtering ($\rho > 0.8$) to compress evaluation runtime by ~3x while preserving an exceptional 0.981 score correlation with the full suite, making rigorous evaluation practical on a single GPU.
- **Quantitative Predictor for Multimodal LLMs**: Establishes the first systematic empirical link demonstrating that general audio embedding quality directly translates to generative reasoning capabilities in downstream Audio LLMs.

## Limitations & Future Work
- **Fixed Input Duration**: Enforces a 30-second audio truncation window due to GPU memory constraints, preventing the evaluation of long-context temporal reasoning in podcasts or full-length musical compositions.
- **Ecological Validity and Clean Audio Bias**: Benchmark datasets predominantly comprise studio-quality or clean recordings, underrepresenting real-world acoustic degradation such as reverberation, extreme background noise, and severe compression artifacts.
- **Exclusion of Generative and Streaming Tasks**: MAEB focuses exclusively on embedding representation quality, leaving audio generation fidelity, low-latency streaming processing, and source separation outside its scope.

## Related Work & Insights
- **vs. HEAR (Turian et al., 2022)**: HEAR was an early milestone testing 19 tasks using MLP probe classifiers. MAEB substantially broadens coverage to 30 core / 98 full tasks, incorporates cross-modal retrieval, zero-shot prompting, and multilingual evaluation, and relies on standardized non-parametric or few-shot linear probes.
- **vs. MTEB / MMTEB / MIEB**: Adopts the same community-driven modular codebase, Borda count rank aggregation, and multi-task rigor, filling the critical audio gap in the multimodal embedding ecosystem.
- **vs. MMAU & AudioBench**: While MMAU and AudioBench evaluate end-to-end instruction-following in generative Audio LLMs, MAEB targets the foundational representation geometry of audio encoders, providing complementary upstream insights.

## Rating
- Novelty: ⭐⭐⭐⭐ [Extends the MTEB paradigm to the audio modality with principled correlation-based pruning and comprehensive task coverage]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluates 53 models across 100+ languages and 30/98 tasks, verifying acoustic trade-offs and Audio LLM correlations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exemplary clarity, coherent narrative structure, comprehensive visualizations, and rigorous analytical depth]
- Value: ⭐⭐⭐⭐⭐ [Delivers an essential, community-maintained open benchmark that unifies audio representation learning]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] MMSU: A Massive Multi-task Spoken Language Understanding and Reasoning Benchmark](../../ICLR2026/audio_speech/mmsu_a_massive_multi-task_spoken_language_understanding_and_reasoning_benchmark.md)
- [\[ECCV 2026\] MJEPA: A Simple and Scalable Joint-Embedding Predictive Architecture for Audio-Visual Learning](https://en.papernotes.org/ECCV2026/audio_speech/mjepa_a_simple_and_scalable_joint-embedding_predictive_architecture_for_audio-vi/)
- [\[NeurIPS 2026\] RAIL: Rethinking Auditory Intelligence in Large Audio-Language Models with a CHC-Grounded Benchmark](https://en.papernotes.org/NeurIPS2026/audio_speech/rail_rethinking_auditory_intelligence_in_large_audio-language_models_with_a_chc-/)
- [\[ACL 2026\] HCFD: A Benchmark for Audio Deepfake Detection in Healthcare](../../ACL2026/audio_speech/hcfd_a_benchmark_for_audio_deepfake_detection_in_healthcare.md)
- [\[ICLR 2026\] TASTE: Text-Aligned Speech Tokenization and Embedding for Spoken Language Modeling](../../ICLR2026/audio_speech/taste_text-aligned_speech_tokenization_and_embedding_for_spoken_language_modelin.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] WnW: Waxing-and-Waning KV Cache for Long-Form Speech LLMs
distinctions: [Oral]
description: >-
  [EMNLP 2026][Others][Speech LLMs] Proposes WnW, a reversible hierarchical KV cache management framework that classifies KV heads into anchor, tidal, and fixed roles, using anchor-head decode attention to drive dynamic CPU-GPU chunk swapping and preserving full-cache accuracy at 20% GPU retention.
tags:
  - EMNLP 2026
  - Others
  - Speech LLMs
  - KV Cache Compression
  - Dynamic Memory Hierarchy
date: 2026-11-19
content_hash: 062d581083eca5ea
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/audio_speech/wnw_waxing-and-waning_kv_cache_for_long-form_speech_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/audio_speech/wnw_waxing-and-waning_kv_cache_for_long-form_speech_llms/) for clean math rendering, diagrams, and cross-venue search.

# WnW: Waxing-and-Waning KV Cache for Long-Form Speech LLMs

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1076/)  
**Code**: [https://github.com/XMUDeepLIT/WnW](https://github.com/XMUDeepLIT/WnW)  
**Area**: Audio & Speech  
**Keywords**: Speech LLMs, KV Cache Compression, Long-Form Audio, Dynamic Memory Hierarchy, Attention Mismatch  
**Web**: [https://en.papernotes.org/EMNLP2026/audio_speech/wnw_waxing-and-waning_kv_cache_for_long-form_speech_llms/](https://en.papernotes.org/EMNLP2026/audio_speech/wnw_waxing-and-waning_kv_cache_for_long-form_speech_llms/)  

## TL;DR
Addressing the severe attention mismatch between prefill and decode phases in long-form speech LLMs, WnW introduces a reversible hierarchical KV cache framework that partitions KV heads into anchor, tidal, and fixed roles via offline calibration, achieving near-full-cache transcription accuracy while retaining only 20% audio KV on GPU.

## Background & Motivation
Speech Large Language Models (Speech LLMs, such as Voxtral and Qwen2.5-Omni) accept raw audio waveforms directly and generate free-form text, demonstrating impressive capabilities in transcribing multi-party meetings, academic lectures, and simultaneous speech translation. However, long-form audio makes the Key-Value (KV) cache the dominant bottleneck during inference rather than model parameters. At high frame rates of 12.5 to 25 audio tokens per second, hours-long speech translates into hundreds of thousands of KV positions, with audio tokens accounting for 70% to 80% of the total context cache. Compressing the on-GPU audio KV footprint is thus essential for deploying speech LLMs under realistic hardware constraints and maximizing batch throughput.

Existing KV cache compression methods—whether inherited from text LLMs (e.g., H2O, SnapKV, Ada-KV) or adapted for speech (e.g., AudioKV)—rely on a shared foundational premise: that attention patterns computed during the prefill phase over prompt or audio tokens reliably forecast which audio positions will be queried during the autoregressive decode phase. Under this assumption, conventional techniques evaluate positional importance once at prefill completion and permanently evict low-ranked tokens. However, speech fundamentally differs from text: audio signals possess strict physical temporal ordering, yet global perception during prefill sharply diverges from word-by-word autoregressive decoding.

Empirical investigation exposes a fatal breakdown of this irreversible static paradigm on long-form audio. On the LibriSpeech-Long benchmark, prefill attention exhibits a pronounced attention-sink effect, with the initial 10% of audio positions absorbing 47.9% of the total attention mass and the first half absorbing 69.3%. Conversely, cumulative attention across the entire decoding phase distributes almost uniformly across the timeline (47.7% vs. 52.3% between the two halves). The Jaccard overlap between top-$K$ positions selected at prefill versus decoding is only 0.187 at $K=100$. Irreversible static compression irrevocably discards positions essential for subsequent generation; under aggressive compression budgets, generation collapses into pathology and infinite repetition, with word error rates (WER) ballooning past 100%. **The core idea is to transform one-way cache eviction into a reversible memory hierarchy called WnW, which triages KV heads into anchor, tidal, and fixed roles via offline calibration, using fully retained anchor heads as decode-time observers to drive on-demand CPU-GPU dynamic chunk swapping for tidal heads.**

## Method

### Overall Architecture
WnW (Waxing-and-Waning KV Cache) converts static pruning into a dynamic, two-tier GPU-CPU collaborative cache management system. Given a long audio waveform and text instructions, the model generates transcription autoregressively. During prefill, offline-calibrated voice-grounding and loss-sensitivity metrics partition all KV heads into three functional categories: a small set of "anchor heads" are kept 100% resident on GPU as decode-time importance observers; quality-critical "tidal heads" retain a proportional base on GPU while offloading complementary unselected tokens to host CPU; and the remaining "fixed heads" retain a static top-$k$ quota on GPU while permanently discarding the rest. During decoding, anchor heads aggregate per-step attention over audio positions to identify the currently active temporal chunk, triggering on-demand bidirectional chunk swaps between CPU and GPU for tidal heads, ensuring the decoder always accesses complete acoustic context at the generation frontier.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long Audio Input & Text Prompt"] --> B["Offline Head Triage via Calibration<br/>Voice Score Grounding x Gradient Head Sensitivity"]
    B --> C["Hierarchical Initial Cache Allocation<br/>Anchor (GPU Resident) / Tidal (CPU Backup) / Fixed (Static Pruned)"]
    C --> D["Autoregressive Decode Forward Step"]
    D --> E["Anchor-Head Decode Step Score Aggregation<br/>Multi-layer multi-head soft attention tracking generation frontier"]
    E --> F["Dynamic Audio Chunk Swap<br/>Active chunks fetched to GPU / inactive chunks evicted with lag"]
    F --> G["Generated Text Output"]
```

### Key Designs

**1. Offline Head Triage via Calibration: Disentangling audio-grounding capability from loss sensitivity**  
Rather than applying uniform budgets across all attention heads, empirical analysis reveals functional specialization: certain heads reliably align generated tokens with physical audio timestamps (audio grounding), while others disproportionately dictate output token loss. WnW quantifies these behaviors using two metrics on a held-out set: a Voice Score ($\text{VS}_{l,k}$) measuring the hit ratio of top-attended positions falling within WhisperX word-level alignment intervals $[a_t, b_t]$, and a Head Sensitivity ($\text{HS}_{l,k}$) measuring the $\ell_2$-norm of answer-token cross-entropy loss gradients with respect to audio Key vectors:
$$S^{\text{key}}_{l,k,\tau} = \left\| \frac{\partial \mathcal{L}}{\partial K_{l,k,\tau}} \right\|_2, \quad \text{HS}_{l,k} = \mathbb{E}_{\mathcal{D}} \mathbb{E}_t \left[ \text{mean}_{\tau \in \text{audio}} S^{\text{key}}_{l,k,\tau} \right]$$
Ranking heads by the product $\text{VS}_{l,k} \times \text{HS}_{l,k}$ enables a three-way functional split: the top $n_{\text{anchor}}=5$ heads serve as anchor heads with 100% GPU residence; the subsequent top $n_{\text{voice}}$ heads are designated tidal heads with CPU complement backup; and the remaining heads are assigned fixed roles subject to irreversible static pruning.

**2. Uniformly Covered Per-Segment Prefill Compression: Preventing temporal feature blackouts from attention sinks**  
Due to the intense attention sink at the audio start, naively ranking all audio tokens globally would starve the second half of the audio, evicting entire segments before decoding reaches them. To guarantee uniform temporal coverage across hours of audio, WnW partitions audio sequences into overlapping chunks of window size $W_c=4\,\text{s}$ and stride $W_s=2\,\text{s}$, with each chunk comprising two contiguous segments of length $n_s = \lceil W_s \cdot r_{\text{tok}} \rceil$. For both tidal and fixed heads, the retention fraction scales with normalized importance $\text{retention}_i = \min(\tilde{s}_i \cdot \lambda, 1.0)$, and pruning is strictly enforced per segment by retaining the top $\max(1, \lfloor \text{retention}_{l,k} \cdot n_s \rfloor)$ tokens. This guarantees that every temporal segment maintains representative acoustic anchors on GPU, providing a stable foundation for subsequent chunk recall.

**3. Anchor-Head Decode Step Score Aggregation: Tracking the generation frontier without historical accumulation bias**  
During decode step $s$, conventional text-retrieval eviction methods (e.g., ArkVale, Quest) compute query-to-digest similarities across all evicted pages, incurring substantial search overhead. In contrast, WnW leverages the 5 GPU-resident anchor heads as natural real-time temporal radars: when the model transcribes a word, anchor attention naturally concentrates on the corresponding acoustic time window. At each step, WnW aggregates softmax weights across all anchor query-head pairs:
$$A^{(s)}_\tau = \sum_{(l,h) \in \text{anchor}} \text{softmax}_{\tau \in \text{audio}} \left( \frac{q^{(s)}_{l,h} K_{l,h}^\top}{\sqrt{d}} \right)_\tau$$
Crucially, this accumulator is reset to zero at the conclusion of every decoding step without accumulating running sums. This prevents historical audio segments from dominating attention scores, allowing the signal to dynamically track the generation frontier as decoding advances.

**4. Dynamic Audio Chunk Swap with Hysteresis Lag: Near-zero overhead on-demand paging**  
Based on aggregated step scores, WnW computes the mean score for each audio chunk $\bar{A}^{(s)}_c = \text{mean}_{\tau \in c} A^{(s)}_\tau$ and selects the top-$k$ ($k=3$) active chunks. For all tidal heads, their prefill base tokens remain on GPU, while the CPU-stored complements of newly selected chunks are fetched onto GPU via asynchronous/synchronous DMA pipelines. To prevent cache thrashing caused by attention fluttering along chunk boundaries, WnW introduces an eviction hysteresis lag $\delta=3$: a resident complement is dropped from GPU only after remaining unselected for 3 consecutive decode steps (while its CPU copy persists permanently). This mechanism bounds CPU-GPU transfer to an imperceptible $\le 1.04$ MB/step, resulting in less than 5% decode latency variance and near-zero runtime overhead.

## Key Experimental Results

### Main Results
On the LibriSpeech-Long benchmark (merged audio recordings up to 4 minutes), WnW is evaluated against Full Cache, Ada-KV, AudioKV, and ArkVale across two 3B speech foundation models: Voxtral-Mini-3B and Qwen2.5-Omni-3B. Evaluation metrics report truncated Word Error Rate (WER ↓, ratio 1.2) after light text normalization.

| Backbone Model | Compression Method | Paradigm | Target $r_{\text{GPU}}$ | Measured $r_{\text{GPU}}$ | Combined $r_{\text{GPU+CPU}}$ | test-clean WER (↓) | test-other WER (↓) |
|---|---|---|---|---|---|---|---|
| Voxtral-Mini-3B | Full Cache | Uncompressed Upper Bound | 100% | 100% | 100% | 6.79 | 8.86 |
| Voxtral-Mini-3B | Ada-KV | Static Irreversible | 20% | ~20% | ~20% | 199.24 | 198.55 |
| Voxtral-Mini-3B | AudioKV | Static Speech-Tuned | 20% | ~20% | ~20% | 192.58 | 195.53 |
| Voxtral-Mini-3B | ArkVale | Page Recallable | 20% | ~20% | 100% | 11.74 | 14.75 |
| Voxtral-Mini-3B | **WnW (Ours)** | **Hierarchical Tidal** | **20%** | **22.25%** | **41.52%** | **6.23** | **8.87** |
| Qwen2.5-Omni-3B | Full Cache | Uncompressed Upper Bound | 100% | 100% | 100% | 13.87 | 16.80 |
| Qwen2.5-Omni-3B | Ada-KV | Static Irreversible | 20% | ~20% | ~20% | 116.04 | 119.86 |
| Qwen2.5-Omni-3B | AudioKV | Static Speech-Tuned | 20% | ~20% | ~20% | 131.30 | 128.27 |
| Qwen2.5-Omni-3B | ArkVale | Page Recallable | 20% | ~20% | 100% | 16.99 | 21.16 |
| Qwen2.5-Omni-3B | **WnW (Ours)** | **Hierarchical Tidal** | **20%** | **21.78%** | **41.81%** | **15.31** | **18.42** |

### Ablation Study & Cross-Domain Robustness
Ablation experiments on LibriSpeech-Long test-clean investigate tidal pool capacity, prefill selection granularity, and triage signals, alongside generalization tests on French ASR (LongSpeech asr-fr), English-to-French speech translation (LongSpeech en2fr sacreBLEU ↑), and out-of-domain medical consultations (PriMock57).

| Evaluation Category | Configuration / Component | Setting | Metric & Score | Note / Empirical Takeaway |
|---|---|---|---|---|
| Triage Signal Ablation | VS × HS (Full Model) | $n_{\text{voice}}=30, r_{\text{GPU}}=0.1$ | WER: **9.78** | Joint grounding and sensitivity balance |
| Triage Signal Ablation | HS Only (Head Sensitivity) | $n_{\text{voice}}=30, r_{\text{GPU}}=0.1$ | WER: 36.41 | Lacks temporal grounding, picks irrelevant heads |
| Triage Signal Ablation | VS Only (Voice Score) | $n_{\text{voice}}=30, r_{\text{GPU}}=0.1$ | WER: 124.66 | Promotes non-loss-critical heads, causing collapse |
| Prefill Pruning Granularity | Per-Segment Top-$k$ (Ours) | $n_{\text{voice}}=30, r_{\text{GPU}}=0.1$ | WER: **9.78** | Prevents temporal feature voids across long audio |
| Prefill Pruning Granularity | Global Top-$k$ | $n_{\text{voice}}=30, r_{\text{GPU}}=0.1$ | WER: 13.11 | Evicts entire late segments due to sink bias |
| Multilingual Generalization | French ASR (LongSpeech asr-fr) | $r_{\text{GPU}} \approx 20\%$ | WER: **22.68** (Full: 20.42) | Baselines collapse (>100 WER); WnW drops only 2.26 |
| Cross-Task Generalization | Speech Translation (LongSpeech en2fr) | $r_{\text{GPU}} \approx 20\%$ | BLEU: **38.21** (Full: 38.48) | Preserves near-full-cache translation fidelity |
| Out-of-Domain Generalization | Medical Dialogue (PriMock57) | $r_{\text{GPU}} \approx 20\%$ | WER: **24.23** (Full: 23.47) | Within 0.76 WER of uncompressed upper bound |

### Key Findings
- Static irreversible pruning suffers from an eviction cliff: below 40% retention, Ada-KV and AudioKV suffer catastrophic degradation (WER > 100%) as irreversible eviction strips crucial acoustic history, trapping the decoder in infinite repetition loops.
- Tidal head allocation is critical under aggressive budgets: at $r_{\text{GPU}}=0.1$, expanding tidal heads $n_{\text{voice}}$ from 10 to 70 lowers WER from 51.92% to 6.31%. In contrast, ArkVale's full CPU mirror lacks audio-aware temporal steering and degrades noticeably.
- Offline triage exhibits strong out-of-domain transfer: head partitions calibrated on English LibriSpeech transfer seamlessly to French ASR, speech translation, and clinical dialogues without recalibration; recalibrating on French data preserves 76 of 85 tidal heads, shifting English WER by only 0.04.

## Highlights & Insights
- First to quantify the prefill-decode attention mismatch in speech LLMs: shows that prefill attention sinks concentrate 47.9% of mass in the first 10% of audio, whereas decode attention is uniformly distributed, disproving the foundational assumption of static one-way pruning.
- Repurposing inherent model heads as dynamic hardware sensors: rather than maintaining complex external vector indices, 5 resident anchor heads naturally track the spoken word boundary, driving on-demand chunk swaps with zero external indexing cost.
- Negligible decode-time overhead: CPU-to-GPU dynamic transfer is bounded under 1.04 MB per step, introducing less than 5% decode latency variation on an A100 GPU and demonstrating high practical viability for high-throughput serving.

## Limitations & Future Work
- Synchronous memory transfers: the current prototype issues chunk-swap DMA transfers synchronously; overlapping CPU-GPU memory copies with preceding attention layers using CUDA streams represents a natural next engineering optimization.
- Architectural dependency on full self-attention: WnW requires a shared autoregressive audio KV cache and does not directly transfer to cross-attention encoder-decoder models (e.g., standard Whisper), Transducers, or state-space models (SSMs) lacking long KV histories.
- Streaming speech translation: the present implementation focuses on offline speech files; adapting the dynamic chunk swap to streaming architectures with monotonically growing audio buffers requires rolling window buffer management.

## Related Work & Insights
- **vs AudioKV**: AudioKV uses FFT smoothing and voice scores to allocate static budgets per head, but remains committed to irreversible prefill eviction; WnW leverages joint sensitivity-grounding triage and introduces dynamic decode-time chunk swapping, completely resolving low-budget repetition collapse.
- **vs ArkVale**: ArkVale targets text LLMs by clustering KV pages and querying bounding-volume summaries, which incurs high CPU memory overhead and retrieval latency; WnW leverages speech temporal continuity, using anchor attention to page audio chunks directly without digest lookups.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Discovers the prefill-decode attention mismatch in long audio and introduces an elegant anchor-guided dynamic hierarchical cache.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 3B and 24B backbones across multilingual ASR, speech translation, and out-of-domain medical dialogue with rigorous ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual framing, clear mathematical formulation, and compelling narrative flow from problem discovery to engineering solution.
- Value: ⭐⭐⭐⭐⭐ Provides a highly practical and foundational blueprint for scaling long-form audio LLM serving under constrained GPU memory.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Comprehensive Benchmarking of Long-Form Speech Generation in Diverse Scenarios](../../ACL2026/audio_speech/comprehensive_benchmarking_of_long-form_speech_generation_in_diverse_scenarios.md)
- [\[ICML 2025\] Long-Form Speech Generation with Spoken Language Models](../../ICML2025/audio_speech/long-form_speech_generation_with_spoken_language_models.md)
- [\[AAAI 2026\] End-to-end Contrastive Language-Speech Pretraining Model For Long-form Spoken Question Answering](../../AAAI2026/audio_speech/end-to-end_contrastive_language-speech_pretraining_model_for_long-form_spoken_qu.md)

</div>

<!-- RELATED:END -->

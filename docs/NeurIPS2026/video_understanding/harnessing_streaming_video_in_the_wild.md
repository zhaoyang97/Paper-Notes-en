---
title: >-
  [Paper Note] Harnessing Streaming Video in the Wild
description: >-
  [NeurIPS 2026][Video Understanding][Streaming Video Understanding] This paper introduces an end-to-end stack—Streaming-Train-248K dataset with asymmetric control loss, the StreamingHarness inference framework supporting 12-hour context with sub-second latency, and the Streaming-Eval benchmark—establishing state-of-the-art performance across in-the-wild streaming video tasks.
tags:
  - "NeurIPS 2026"
  - "Video Understanding"
  - "Streaming Video Understanding"
  - "Vision-Language Models"
  - "Proactive Interaction"
  - "Long-Horizon Memory"
  - "Real-Time Inference"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/harnessing_streaming_video_in_the_wild/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/harnessing_streaming_video_in_the_wild/) for clean math rendering, diagrams, and cross-venue search.

# Harnessing Streaming Video in the Wild

**Conference**: NeurIPS 2026  
**arXiv**: [2606.08615](https://arxiv.org/abs/2606.08615)  
**Code**: [https://github.com/yaodingyu/StreamingHarness](https://github.com/yaodingyu/StreamingHarness)  
**Area**: Video Understanding  
**Keywords**: Streaming Video Understanding, Vision-Language Models, Proactive Interaction, Long-Horizon Memory, Real-Time Inference  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/harnessing_streaming_video_in_the_wild/](https://en.papernotes.org/NeurIPS2026/video_understanding/harnessing_streaming_video_in_the_wild/)  

## TL;DR
This paper introduces an end-to-end stack—Streaming-Train-248K dataset with asymmetric control loss, the StreamingHarness inference framework supporting 12-hour context with sub-second latency, and the Streaming-Eval benchmark—establishing state-of-the-art performance across in-the-wild streaming video tasks.

## Background & Motivation
Vision-Language Models (VLMs) have achieved remarkable success on offline video understanding benchmarks, such as video question answering, temporal grounding, and long-form captioning. However, this established paradigm hinges on an idealized premise: the model is granted access to the entire pre-recorded video clip upfront and delivers a single-shot response. In real-world applications—including live video-call assistants, real-time sports commentary, continuous video surveillance, and embodied robotics—video frames arrive causally as an unbounded stream. Under this setting, the model must process incoming segments chronologically without any foreknowledge of future frames, all while adhering to strict real-time latency budgets.

An ideal streaming system must satisfy four core pillars: a versatile multimodal backbone, proactive interaction to autonomously decide when to speak or remain silent, long-horizon memory capable of recalling distant evidence over hours, and real-time inference synchronized with the video stream. Existing methodologies tackle only a subset of these demands in isolation. Fixed sliding windows truncate distant history and cannot recall past events; custom memory networks or dynamic token pruning break contiguous sequence prefixes and fail to leverage prefix-caching optimizations in modern inference engines (such as vLLM and SGLang), resulting in unacceptable multi-second delays. Furthermore, mainstream benchmarks reduce evaluation to single-turn offline queries over brief clips, failing to evaluate deferred responses, cross-turn state dependencies, and proactive silence.

To bridge this gap, this paper establishes a comprehensive full-stack solution across training, deployment, and evaluation. **Core idea: train a streaming-native VLM using the per-second aligned Streaming-Train-248K dataset with an asymmetric control-token loss, deploy any VLM through a plug-and-play three-tier memory and prefix-aware KV cache harness supporting 12-hour context with sub-second latency, and evaluate models using the dual-axis Streaming-Eval benchmark under a timeliness-weighted metric.**

## Method

### Overall Architecture
StreamingHarness is designed to adapt any offline VLM into a production-grade streaming intelligence system supporting proactive interaction, 12-hour context retention, and sub-second latency. The system operates on an online clock cycle (defaulting to 1 FPS), running a foreground perception-decision pipeline in parallel with an asynchronous background memory consolidation pipeline.

In the foreground pipeline, the system ingests a one-second video segment and any concurrent user query at each step, appending them to the active chunk context. The online VLM determines whether to generate an explicit verbal response or emit a silence control token. If substantive evidence is observed, the model streams its output immediately; otherwise, it remains silent and defers to the next tick. In the background pipeline, a three-tier memory hierarchy progressively compresses raw visual tokens from a short-term buffer into structured mid-term event summaries, which are subsequently consolidated into long-term causal timelines. All compressed historical memories are prefilled once per chunk as static Memory Text, enabling complete prefix KV cache reuse throughout the chunk and keeping end-to-end response times strictly below one second.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    In["Streaming Video Input (1 FPS) + User Query"] --> Mainline["Online VLM Per-Second Forward Pass"]
    subgraph MemTier["Three-Tier Memory Management"]
        direction TB
        Short["Short-Term Memory<br/>Retains recent Ts seconds raw vision tokens"] -->|Buffer full| Mid["Mid-Term Memory Agent<br/>Condenses frames to text summaries"]
        Mid -->|Accumulate M summaries| Long["Long-Term Memory Agent<br/>Causal deduplication and timeline consolidation"]
    end
    MemTier -->|One-time Prefill at chunk boundary| PrefixKV["Prefix-Aware KV Cache Reuse"]
    PrefixKV --> Mainline
    Mainline --> Trig["Event-Driven Response Triggering"]
    Trig -->|Insufficient evidence / event pending| Sil["Emit </silence> to continue monitoring"]
    Trig -->|Sufficient evidence / event observed| Resp["Emit </response> with real-time answer"]
```

### Key Designs

**1. Three-Tier Progressive Memory Management: Bounded compute for 12-hour horizon**
Retaining all raw vision tokens over unbounded video streams causes linear memory explosion and quadratic attention overhead, while naive sliding windows result in catastrophic forgetting of earlier facts. StreamingHarness resolves this via a three-tier memory hierarchy: short-term, mid-term, and long-term. The short-term tier buffers the most recent $T_s$ seconds (default 200 s) of uncompressed vision tokens, preserving fine-grained spatio-temporal cues. When this buffer fills, an asynchronous mid-term memory agent condenses the $T_s$-second visual chunk into a structured textual summary detailing per-frame semantics, entity states, and key actions. Storing text tokens instead of vision tokens achieves dramatic space compression across up to $M$ summaries covering $T_m = M \cdot T_s$ seconds (default 1,000 s). Once $M$ mid-term summaries accumulate, a long-term memory agent merges overlapping details, resolves redundancies, and aligns causal events into a coherent global timeline, retaining up to $L$ blocks covering $T_l = L \cdot M \cdot T_s$ seconds (default 42,000 s) managed via FIFO eviction. The total temporal capacity is governed by:

$$T_{\text{total}} = T_s + T_m + T_l = T_s (1 + M + L \cdot M)$$

Under the default configuration ($T_s=200\text{ s}, M=5, L=42$), total context coverage spans roughly 12.05 hours. Because memory condensation agents execute asynchronously in the background, memory maintenance latency is completely decoupled from foreground inference.

**2. Prefix-Aware KV Cache Reuse: Enabling native engine compatibility for sub-second latency**
In streaming environments, each step's response must finish within the 1-second inter-frame budget to prevent cascading queues. While dynamic token pruning and sliding windows constrain context length, their shifting attention spans alter the prompt prefix at every step, disrupting prefix caching mechanisms in modern serving engines like vLLM. Consequently, every step requires a full prefill over thousands of tokens, driving end-to-end latency to 3–4 seconds. StreamingHarness structures its context around prefix invariance. At the onset of each chunk, the aggregated Memory Text is prefilled once to populate its KV cache. During subsequent steps within that chunk, new incoming frames and preceding responses are simply appended to the sequence. The engine reuses the immutable Memory Text and earlier intra-chunk KV states without recomputation, confining per-step computation to the newly appended tokens and maintaining sub-second Time-to-First-Token (TTFT) and end-to-end latency throughout multi-hour streams.

**3. Event-Driven Response Triggering & SW-F1 Metric: Balancing accuracy and punctuality**
Streaming interaction requires models to refrain from answering prematurely when evidence has not yet materialized. For general VLMs lacking native streaming fine-tuning, StreamingHarness introduces a four-stage state machine (query triggering, frame-by-frame judgment, timely response, monitoring resumption) guided by structured system prompts that defer generation until sufficient evidence appears. To rigorously evaluate streaming models, conventional accuracy metrics fail because they neither penalize premature guessing nor reward timely silence, and can be gamed by an "always-respond" policy. The authors introduce Streaming Weighted F1 (SW-F1):

$$\text{SW-F1} = \frac{w_{\text{TP}} \cdot \text{TP}}{w_{\text{TP}} \cdot \text{TP} + w_{\text{FP}} \cdot \text{FP} + w_{\text{FN}} \cdot \text{FN}}$$

For each query with a ground-truth time window $W$, an exact match within $W$ is a True Positive (TP); any non-silence output outside $W$ is a False Positive (FP); and failing to answer correctly within $W$ is a False Negative (FN). Setting $w_{\text{TP}} = 2.0, w_{\text{FN}} = 2.0, w_{\text{FP}} = 0.2$ heavily prioritizes correct and punctual answers while penalizing indiscriminate spamming without overly punishing minor timing offsets.

### Loss & Training
In continuous streaming data, silence segments drastically outnumber active response segments. In standard supervised fine-tuning, the assistant token distribution is heavily skewed toward `</silence>`, diluting the training signal and biasing gradients toward indefinite silence.

To overcome this silence-response imbalance, the authors introduce a role-aware weighted cross-entropy loss. Letting $\mathcal{A}$ denote supervised assistant token positions and $\mathcal{C} = \{c_i\}_{i=1}^M \subseteq \mathcal{A}$ denote control tokens with $y_{c_i} \in \{\texttt{</silence>}, \texttt{</response>}\}$, the loss weight for each supervised token $j \in \mathcal{A}$ is defined as:

$$w_j = \begin{cases} w_{\text{silence}}^{\text{first}}, & y_{c_i} = \texttt{</silence>}, y_{c_{i-1}} \neq \texttt{</silence>} \\ w_{\text{silence}}^{\text{repeated}}, & y_{c_i} = \texttt{</silence>}, y_{c_{i-1}} = \texttt{</silence>} \\ w_{\text{response}}, & y_{c_i} = \texttt{</response>} \\ 1, & \text{otherwise} \end{cases}$$

The training adopts $w_{\text{silence}}^{\text{first}} = 1.0$, down-weights consecutive silence tokens with $w_{\text{silence}}^{\text{repeated}} = 0.8$, and boosts response onsets with $w_{\text{response}} = 1.5$. The global objective normalizes over total supervised positions:

$$\mathcal{L}(\theta) = -\frac{1}{|\mathcal{A}|} \sum_{j \in \mathcal{A}} w_j \log p_\theta(y_j \mid y_{<j})$$

Trained on Qwen3-VL-8B-Instruct with frozen vision encoders and fully fine-tuned connectors and LLMs on Streaming-Train-248K at 1 FPS, max frame resolution 131,072 pixels, and context window 48K tokens using a learning rate of $1 \times 10^{-5}$ across ~4,096 H200 GPU hours.

## Key Experimental Results

### Main Results
The primary evaluation tests streaming QA on Streaming-Eval, spanning Answer-Invariant queries (Backward, Present, Forward) and Answer-Variant queries (Objective-Fact Changing OFC, Question-Changing with inter-question dependency OC w/ IQD, and without dependency OC w/o IQD) across models adapted to the streaming harness ($\dagger$):

| Method | Backward | Present | Forward | OFC | OC w/ IQD | OC w/o IQD | Avg. SW-F1 |
|---|---|---|---|---|---|---|---|
| Claude Opus 4.6 Thinking $\dagger$ | 12.5 | 6.1 | 10.3 | 8.6 | 11.1 | 8.4 | 9.5 |
| GPT 5.4 (High) $\dagger$ | 26.0 | 17.4 | 15.1 | 9.9 | 20.2 | 21.0 | 18.3 |
| Gemini 3.1 Pro (High) $\dagger$ | 17.0 | 8.2 | 16.9 | 11.9 | 14.7 | 14.2 | 13.8 |
| Doubao Seed 2.0 Pro $\dagger$ | 14.6 | 9.7 | 17.9 | 13.2 | 13.1 | 11.3 | 13.3 |
| Qwen3-VL-8B $\dagger$ | 16.2 | 5.7 | 13.7 | 7.0 | 10.2 | 12.0 | 10.8 |
| Qwen3-VL-32B $\dagger$ | 17.0 | 8.0 | 15.2 | 6.8 | 10.4 | 13.8 | 11.9 |
| Qwen3.5-VL-9B (Thinking) $\dagger$ | 0.0 | 0.0 | 0.1 | 0.0 | 0.2 | 0.3 | 0.1 |
| **StreamingHarness-8B** $\dagger$ | **54.2** | **21.0** | **48.9** | **32.5** | **61.9** | **56.3** | **45.8** |

In live sports narration evaluation (LiveSports3K-CC, pairwise blind review via Claude Sonnet 4.6 against ASR references):
- StreamingHarness-8B $\dagger$: **61.4%** average win rate (71.5% vs. Doubao Seed 2.0 Pro, 65.0% vs. Claude Opus 4.6 Thinking, 65.0% vs. GPT 5.4 High)
- Gemini 3.1 Pro (High) $\dagger$: 59.1%
- GPT 5.4 (High) $\dagger$: 31.8%
- Claude Opus 4.6 Thinking $\dagger$: 15.3%
- Doubao Seed 2.0 Pro $\dagger$: 12.0%
- Qwen3-VL-8B $\dagger$: 3.6%

### Ablation Study
The effects of varying the repeated-silence loss weight $w_{\text{silence}}^{\text{repeated}}$ and equipping closed-source models with StreamingHarness on Backward tasks are summarized below:

| Configuration | QA Avg. SW-F1 | Narration Win Rate (%) | Note |
|---|---|---|---|
| Loss Ablation: $w_{\text{silence}}^{\text{repeated}} = 0.8$ (Default) | **45.8** | **61.4** | Optimal balance between proactive triggering and silence |
| Loss Ablation: $w_{\text{silence}}^{\text{repeated}} = 0.5$ | 42.1 | 54.3 | Moderate silence penalty; occasional premature triggers |
| Loss Ablation: $w_{\text{silence}}^{\text{repeated}} = 0.2$ | 37.8 | 46.2 | Excessive suppression of silence; prone to noisy spamming |
| Harness Ablation: GPT 5.4 w/ StreamingHarness | **26.0** | - | Backward recall accuracy with multi-tier memory |
| Harness Ablation: GPT 5.4 w/o StreamingHarness | 8.4 | - | Truncated to recent $T_s$ seconds; distant history lost |
| Harness Ablation: Claude Opus 4.6 w/ StreamingHarness | **12.5** | - | Recalls distant evidence through structured text memory |
| Harness Ablation: Claude Opus 4.6 w/o StreamingHarness | 3.1 | - | Severe performance collapse on long-term recall |

### Key Findings
- **Streaming-native tuning is vital for future-dependent tasks**: On Forward tasks where answers depend on upcoming events, baseline models scored below 18.0 due to premature hallucinated answers. StreamingHarness-8B achieved 48.9, proving that explicit supervision on transition boundaries enables models to wait patiently for evidence.
- **Three-tier memory prevents catastrophic recall failure**: Removing StreamingHarness and relying purely on sliding windows caused Backward scores to collapse across all closed-source models (GPT 5.4 dropping from 26.0 to 8.4), showing that hierarchical text condensation is essential for long-horizon memory.
- **Prefix invariance preserves real-time budgets**: Over a 2-hour sports broadcast, standard sliding windows broke prefix caching and stabilized at ~4-second latency, exceeding real-time budgets. StreamingHarness kept TTFT and end-to-end latency below 1 second continuously.

## Highlights & Insights
- **Progressive visual-to-textual memory compaction**: Retaining raw visual tokens exhausts VRAM in minutes. Converting past visual tokens into dense semantic summaries and structured causal timelines expands the effective context to 12 hours on standard hardware.
- **Production-ready inference via prefix preservation**: By freezing the Memory Text at chunk boundaries and only appending new step tokens, the system works natively with vLLM's prefix caching without modifying attention operators.
- **Asymmetric control-token loss formulation**: Differentially penalizing the transition into silence versus continued silence prevents the model from lapsing into passive muteness.

## Limitations & Future Work
- **Lack of audio modality**: The system operates exclusively on visual and textual streams, omitting ambient auditory cues (e.g., referee whistles, crowd roar, speech) that carry vital information in live scenarios.
- **Fixed frame rate trade-off**: Operating at a fixed 1 FPS is insufficient for capturing high-speed sports motions or brief facial expressions. Future work should investigate dynamic adaptive frame sampling.

## Related Work & Insights
- **vs. VideoLLM-online / Dispider**: VideoLLM-online uses EOS tokens for online interaction, and Dispider decouples perception and reaction; however, both are restricted to brief clips. StreamingHarness scales to 12-hour streams with hierarchical memory and sub-second latency.
- **vs. StreamingVLM / TimeChat-Online**: StreamingVLM uses fixed sliding windows that discard past events, while TimeChat-Online applies dynamic token pruning that invalidates vLLM prefix caching. StreamingHarness retains distant context while preserving engine-level caching.

## Rating
- Novelty: ⭐⭐⭐⭐☆ [Unified stack bridging streaming-native training, 12-hour hierarchical memory, and vLLM-compatible caching]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive benchmark covering dual-axis six-task evaluations, 2-hour latency profiling, and blind human/LLM judging]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear problem formulation, well-structured system design, and rigorous engineering insights]
- Value: ⭐⭐⭐⭐⭐ [Open-sourced 248K dataset, inference harness, and benchmark accelerating real-time VLM deployment]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Don’t Pause! Every prediction matters in a streaming video](dont_pause_every_prediction_matters_in_a_streaming_video.md)
- [\[NeurIPS 2026\] StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering](streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo.md)
- [\[NeurIPS 2026\] FreshMem: Brain-Inspired Frequency-Space Hybrid Memory for Streaming Video Understanding](https://en.papernotes.org/NeurIPS2026/video_understanding/freshmem_brain_inspired_frequency_space_hybrid_memory_for_streaming_video_unders/)
- [\[NeurIPS 2026\] MedHorizon: Towards Long-context Medical Video Understanding in the Wild](medhorizon_towards_long_context_medical_video_understanding_in_the_wild.md)
- [\[NeurIPS 2026\] CoRDS: Coreset-based Representative and Diverse Selection for Streaming Video Understanding](https://en.papernotes.org/NeurIPS2026/video_understanding/cords_coreset_based_representative_and_diverse_selection_for_streaming_video_und/)

</div>

<!-- RELATED:END -->

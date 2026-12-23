---
title: >-
  [Paper Note] OneStreamer: Unifying Perception, Memory, and Proactive Response in Streaming Video Interaction
description: >-
  [ICLR 2027][Video Understanding][Streaming Video LLM] OneStreamer unifies query-independent hierarchical caption memory, selective state-transition learning, and evidence-calibrated streaming data in a single 4B model, achieving state-of-the-art results across eight online video benchmarks.
tags:
  - ICLR 2027
  - Video Understanding
  - Streaming Video LLM
  - Proactive Interaction
  - Hierarchical Caption Memory
date: 2026-12-19
content_hash: 7b832aff91b4cee8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_understanding/onestreamer_unifying_perception_memory_and_proactive_response_in_streaming_video/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_understanding/onestreamer_unifying_perception_memory_and_proactive_response_in_streaming_video/) for clean math rendering, diagrams, and cross-venue search.

# OneStreamer: Unifying Perception, Memory, and Proactive Response in Streaming Video Interaction

**Conference**: ICLR 2027  
**arXiv**: [2610.01762](https://arxiv.org/abs/2610.01762)  
**OpenReview**: [https://openreview.net/forum?id=K9GXRUMM70](https://openreview.net/forum?id=K9GXRUMM70)  
**Paper**: [Project Page](https://mcg-nju.github.io/OneStreamer)  
**Area**: Video Understanding  
**Keywords**: streaming video LLM, proactive interaction, hierarchical caption memory, state transition learning, response-time calibration  
**Web**: [https://en.papernotes.org/ICLR2027/video_understanding/onestreamer_unifying_perception_memory_and_proactive_response_in_streaming_video/](https://en.papernotes.org/ICLR2027/video_understanding/onestreamer_unifying_perception_memory_and_proactive_response_in_streaming_video/)  

## TL;DR
OneStreamer unifies query-independent evidence recording and task response through a shared proactive generation interface—combining Proactive Hierarchical Caption Memory (PHCM), Proactive State Transition Learning (PSTL), and the evidence-aligned OneStreamer-1M corpus—enabling a single 4B model to achieve the best results across all eight online video understanding and proactive-response benchmarks.

## Background & Motivation
In live-stream assistants, wearable agents, and security monitoring, video arrives as an open-ended stream where a model must interpret incoming frames without knowing which observations will matter to future queries. An event that looks mundane at first may become decisive after its frames exit the model's visual window, yet any user-facing response must also be grounded in currently available evidence and delivered before the relevant moment passes.

Existing streaming video LLMs struggle to reconcile long-range memory, real-time perception, and response timing. Visual memory systems such as Flash-VStream, CurveStream, and StreamForest compress or retrieve distant visual tokens, but retained historical features compete with recent frames inside a bounded context window and can degrade real-time perception. Conversely, strict sliding-window models like StreamingVLM preserve current visual fidelity at the cost of discarding distant events. Streaming thinking methods such as Think-as-you-see and Video Streaming Thinking maintain evolving reasoning traces, yet task-specific reasoning chains do not automatically form reusable, time-grounded factual records. Meanwhile, generative response-control models like VideoLLM-Online and Streamo suffer from severe label imbalance under dense state-token supervision, where repeated silence tokens overwhelm sparse response decisions.

Rather than treating memory compression and response triggering as separate subsystems, this paper reframes proactive generation as a shared interface for both internal factual recording and user-visible replies within a single causal visual-language sequence. **Core idea: pair a Recent-N sliding visual window with proactively generated two-scale textual records (PHCM), train control states via anchor-quota selective supervision of both state transitions and state persistence (PSTL), and supervise the model on a million-scale streaming corpus whose captions and response timestamps are calibrated to evidence sufficiency.**

## Method

### Overall Architecture
OneStreamer operates as a single causal multimodal LLM (initialized from Qwen3-VL-4B-Instruct) that ingests temporally ordered video clips incrementally. A vision encoder and multimodal projector convert incoming frames into visual tokens, while a Recent-N FIFO sliding window retains only the latest $N$ observed frames. These recent visual tokens are interleaved in chronological order with a text history containing accumulated caption records and dialogue, forming a strictly causal context from which the LLM predicts task-specific control tokens and generates associated text whenever an output state is triggered.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Live Video Stream + User Instruction"] --> B["Vision Encoding &<br/>Recent-N FIFO Window"]
    B --> C["Proactive Hierarchical Caption Memory (PHCM)<br/>Interleave Recent Vision & Two-Scale Records"]
    F["Evidence-Aligned Streaming Data Synthesis<br/>(OneStreamer-1M Offline Pipeline)"] -.->|Causal Sequences & Calibrated Timestamps| D
    C --> D["Proactive State Transition Learning (PSTL)<br/>Causal LLM Predicts Control Tokens & Text"]
    D -->|"</Observe> / </Summary>"| C
    D -->|"</Silence> / </Standby>"| B
    D -->|"</Response>"| E["User-Visible Task Response"]
```

Five task-specific control tokens govern the interaction loop: `</Observe>` initiates dense local-detail captions, `</Summary>` initiates coarser summaries of completed events, `</Standby>` signals in proactive QA that relevant evidence is emerging but not yet sufficient, `</Response>` initiates user-visible answers, and `</Silence>` is shared across tasks to continue observing without emitting text.

### Key Designs

**1. Proactive Hierarchical Caption Memory (PHCM): replacing distant visual tokens with compact two-scale textual facts**

Retaining full visual history saturates context capacity and interferes with fine-grained current perception, whereas a Recent-N visual window alone forgets earlier events. PHCM resolves this tension with a heterogeneous representation that keeps the Recent-N original-resolution visual window untouched while extending historical reach through time-aligned textual records. Outside user-facing answer generation, the model proactively predicts `</Observe>` to log fine-grained local facts (objects, actions, on-screen text, and state changes over short intervals) and `</Summary>` to consolidate completed events or segments at a coarser semantic granularity.

This design couples perception learning at training time with query-independent memory reuse at inference. During training, causal streaming caption targets supervise fine-grained interpretation of observed video prefixes. At inference, every generated `</Observe>` and `</Summary>` record is appended to the text history in chronological order and persists after its source frames leave the FIFO visual window. Later queries draw directly on both recent frames and accumulated textual records without external retrievers, auxiliary memory encoders, or revisiting discarded visual features.

**2. Proactive State Transition Learning (PSTL): anchor-quota sampling of transitions and persistence to curb silence dominance**

In streaming interaction, repeated `</Silence>` tokens vastly outnumber output-initiating tokens. Dense cross-entropy loss lets waiting states dominate gradients, whereas supervising only state-change positions strips away direct supervision for when the current state should persist (such as remaining silent during irrelevant segments or emitting consecutive `</Observe>` captions for distinct local events).

PSTL groups annotated control states within each training sequence by transition type $X \rightarrow Y$ from the preceding control state to the current one. Using the task's output-anchor set $\mathcal{A}_\tau$ (`</Observe>` and `</Summary>` for PHCM; `</Response>` for proactive QA and interaction), it sets a single sequence-level supervision quota equal to the largest group targeting an output anchor and uniformly subsamples every transition group without replacement up to that quota:

$$q = \max_{X} \max_{a \in \mathcal{A}_\tau} n_{X \rightarrow a}, \qquad |\mathcal{I}_{X \rightarrow Y}| = \min(n_{X \rightarrow Y}, q)$$

Only state tokens in $\mathcal{I} = \bigcup_{X,Y} \mathcal{I}_{X \rightarrow Y}$ enter the state loss. All output-initiating positions receive 100% supervision, while high-frequency persistence groups such as `</Silence> -> </Silence>` are capped to match the scale of output anchors. Crucially, unselected state tokens remain intact in the teacher-forced causal sequence so attention and conditioning are unaltered, and all caption and answer text retains full next-token supervision. At inference, PSTL is removed and the model decodes control tokens directly from its learned conditional distribution without external transition rules.

**3. Evidence-Aligned Streaming Data Synthesis: decoupling coarse evidence localization from fine-grained response-time calibration**

Open-source streaming QA corpora often misalign response timestamps—assigning answers before sufficient visual evidence appears (encouraging hallucination) or delaying them until the end of a long grounding span. To address this, the authors build a two-branch offline-to-streaming synthesis pipeline and merge the output with cleaned, source-video-decontaminated open-source streaming datasets (Streamo, JoyAI-VL-Interaction, MMDuet2, ViSpeak, StreamForest, VideoChat-OL, Seeker, and VST) into OneStreamer-1M (1,160,004 records across four task families).

In the caption branch, event-rich videos are filtered via semantic retrieval, scene detection, and visual-richness checks, then annotated at frame/clip, segment, and video levels using Gemini3.1Pro and Seed2.1Pro, verified against the source video, and converted into causal sequences that release `</Observe>` and `</Summary>` only after their supporting intervals end (with video-level summaries placed after an end-of-stream instruction as `</Response>` targets). In the QA branch, synthesized QA pairs first undergo coarse evidence interval localization and restricted-clip answerability verification with Qwen3.5-397B-A17B. Within each verified interval, candidate integer seconds are scored at 1-second steps using 4 fps prefix windows: Qwen3.5-9B computes the geometric mean conditional token probability (inverse perplexity) of the reference answer over a 4-second window for reasoning QA, while WeMM-Embedding-9B computes cosine similarity between a 2-second window and the event description for perception tasks. After 3-point median smoothing, the earliest candidate within 0.04 of the peak score is selected and re-verified for prefix answerability by Qwen3.5-9B. This calibration advances response timestamps by 13.72 s on average (86.62% of records shift earlier) and cleanly partitions each sequence into `</Silence>`, `</Standby>`, and `</Response>`.

### A Worked Example
Two qualitative cases in the paper illustrate how the unified interface behaves online. In an indoor walkthrough, as the camera passes an upstairs room, the model proactively triggers `</Observe>` to log a small yellow table with books and `</Summary>` to capture room-level context; a minute later, long after those frames have left the Recent-16 visual window, the user asks where the children can go to read, and OneStreamer immediately emits `</Response>` ("The small yellow table upstairs") from its accumulated text history. In an active counting task, the model stays in `</Silence>` between target events, transitions into `</Standby>` as a new occurrence develops, and fires `</Response>` as soon as evidence confirms each increment from one to three before returning to silence.

### Loss & Training
Control states are supervised with standard cross-entropy restricted to the PSTL-selected index set $\mathcal{I}$, while all generated text following `</Observe>`, `</Summary>`, and `</Response>` receives full next-token cross-entropy supervision:

$$\mathcal{L}_{\mathrm{state}} = -\frac{1}{|\mathcal{I}|} \sum_{i \in \mathcal{I}} \log p_\theta(z_i \mid c_i)$$

where $z_i$ is the ground-truth control token at position $i$ and $c_i$ is its causal visual-text prefix. OneStreamer is initialized from Qwen3-VL-4B-Instruct with newly registered control tokens, freezing the vision encoder and fine-tuning the multimodal projector and LLM in a single SFT stage. Combining OneStreamer-1M with offline samples from LLaVA-Video yields 991,773 loaded examples, soft-packed into 150,261 sequences of up to 131,072 tokens. Training runs for 1 epoch (1,174 steps) on 32 NVIDIA H200 GPUs using PyTorch FSDP, FlashAttention-2, BF16 precision, and full activation recomputation, with global batch size 128, AdamW, peak/min learning rate $1 \times 10^{-5} / 1 \times 10^{-6}$ (3% linear warmup + cosine decay), and dynamic 1–4 FPS sampling (up to 2,048 frames).

## Key Experimental Results

### Main Results
With 4B parameters, OneStreamer achieves the highest score on all four perception-and-memory benchmarks and all four proactive-response benchmarks, averaging a 25.0% relative gain over the size-matched Qwen3-VL-4B baseline and a 6.1% relative gain over the strongest competing method on each benchmark, while outperforming the 11B MOSS-VL-Realtime across the board.

| Method | Size | OVOBench (Overall) | StreamingBench (RT) | OVBench (Avg.) | ODVBench (Overall) | ProactiveVQA (Avg.) | OmniMMI (Avg.) | OVO-Timing (Avg. F1) | ViSpeak (Avg.) |
|--------|------|--------------------|---------------------|----------------|--------------------|---------------------|----------------|----------------------|----------------|
| StreamForest | 7B | 55.6 | 77.3 | 65.4 | 59.9 | - | - | - | - |
| VideoChat3 | 4B | 58.5 | 81.9 | 62.5 | 70.8 | 37.6 | 24.6 | 33.6 | 1.05 |
| JoyAI-VL-Interaction | 8B | 59.1 | 82.7 | 62.3 | 68.6 | 29.6 | 17.8 | 20.0 | 2.16 |
| AURA | 8B | 65.3 | 83.2 | 58.3 | 58.8 | 30.8 | 25.4 | 11.1 | 0.87 |
| MOSS-VL-Realtime | 11B | 70.2 | 82.9 | 53.7 | 63.9 | 47.2 | 32.7 | 38.5 | 2.48 |
| Qwen3-VL (base) | 4B | 58.8 | 81.8 | 55.4 | 57.6 | 34.3 | 29.4 | 29.4 | 2.41 |
| **OneStreamer (Ours)** | **4B** | **72.1** | **86.9** | **66.8** | **71.3** | **48.7** | **36.6** | **41.6** | **2.87** |

### Ablation Study

The first table compares visual-history variants (same checkpoint, Recent-16 visual window) on accuracy and answer-stage efficiency measured on a 360 s OVOBench sample on a single NVIDIA H200:

| Config | Visual Context | Caption Memory | OVOBench ASI | OVOBench EPM | OVOBench RT | OVOBench Overall | StreamingBench RT | GPU Mem (GB) ↓ | Context Tokens ↓ | TTFT (s) ↓ |
|--------|----------------|----------------|--------------|--------------|-------------|------------------|-------------------|----------------|------------------|------------|
| Full | Full History | × | 67.6 | **63.0** | 70.9 | 70.9 | 80.5 | 25.18 | 62,094 | 4.560 |
| FIFO | Recent-16 | × | 63.5 | 62.0 | 80.9 | 70.1 | 86.3 | **9.69** | **3,036** | **0.094** |
| **PHCM (Ours)** | **Recent-16** | **✓** | **71.6** | 62.6 | **81.4** | **72.1** | **86.9** | 9.98 | 4,308 | 0.124 |

The second table compares state-token supervision strategies under identical data, input sequences, and text supervision:

| State Selection | State Loss | Supervision Ratio | ProactiveVQA (Avg) | OmniMMI (Avg) | OVO-Timing (Avg F1) | Note |
|-----------------|------------|-------------------|--------------------|---------------|---------------------|------|
| All state tokens | CE | 100.0% | 26.1 | 30.8 | 1.5 | Severe degradation from repeated silence dominance |
| All state tokens | Focal | 100.0% | 47.0 | 32.8 | 26.5 | Frequency-balanced focal loss helps but lags clearly |
| Random Sparse | CE | 27.5% | 26.6 | 27.4 | 1.4 | Ratio-matched random sparsity fails to recover timing |
| Transition Only | CE | 18.1% | 46.7 | 27.4 | 15.3 | Missing persistence supervision hurts timing and OmniMMI |
| **PSTL (Ours)** | **CE** | **27.5%** | **48.7** | **36.6** | **41.6** | Best on all three benchmarks with 27.5% state supervision |

### Key Findings
- **PHCM improves both perception and memory rather than trading one off**: Adding PHCM to the same Recent-16 FIFO window boosts OVOBench-Backward ASI from 63.5 to 71.6 (+8.1) while also raising real-time perception on OVOBench RT (80.9 → 81.4) and StreamingBench RT (86.3 → 86.9). Relative to Full visual history, PHCM surpasses ASI by 4.0 points while cutting context tokens by 93.1%, GPU memory by 60.4%, and TTFT from 4.560 s to 0.124 s.
- **Both caption granularities contribute and require dedicated training supervision**: Keeping only `</Observe>` reaches 71.7 on OVOBench Overall and keeping only `</Summary>` reaches 71.2, whereas combining both achieves 72.1. Removing the 60K proactive caption training records causes inference-time memory prompting (via `</Response>`) to drop OVOBench Overall by 0.1 points relative to FIFO (70.0 → 69.9), and even degrades visual-only evaluation across all six settings.
- **Online memory construction stays within real-time budgets**: Replaying a 360 s StreamingBench clip at one update per second with a 32 s (128-frame @ 4 FPS) window on a single H200, PHCM averages 0.636 s per update (generating 26 `</Observe>` and 2 `</Summary>` records) with 10.327 GiB peak memory—well below the 1 s real-time threshold—whereas Full averages 4.013 s per update and 29.754 GiB.
- **Timing calibration yields the largest data-efficiency jump**: In progressive data ablations, the CQTC stage adds zero new training samples and only applies content verification and response-time calibration, yet raises OVO-Timing from 33.0 to 42.0 (+9.0) and lifts the five-benchmark average from 53.4 to 55.6.
- **Structured transition-and-persistence balancing drives PSTL's gains**: At the identical 27.5% supervision ratio, Random Sparse collapses to 1.4 on OVO-Timing compared with PSTL's 41.6, while Transition Only drops sharply on OmniMMI (27.4 vs. 36.6) and OVO-Timing (15.3 vs. 41.6), confirming that both state changes and state persistence need supervision.

## Highlights & Insights
- **Reframing proactive generation as a unified perception-memory-response interface**: Instead of bolting a visual memory compressor onto a separate trigger module, OneStreamer uses the exact same control-token generation mechanism to write internal factual records and emit user-facing answers, eliminating external retrievers and memory encoders.
- **Lightweight sequence-level quota sampling in PSTL**: Without changing the architecture, loss family (plain CE), or causal sequence tokens, capping each state-transition group by the largest output-anchor transition group outperforms dense frequency-balanced focal loss using just 27.5% of state tokens. This mechanism transfers naturally to long-stream event detection, full-duplex voice interruption control, and robotic action triggering.
- **Clean separation of evidence localization and earliest sufficient response time**: Verifying coarse clip answerability before running sliding-window likelihood/embedding calibration with median smoothing shifts triggers earlier by 13.72 s on average without inviting premature hallucinations, offering a reusable recipe for streaming multimodal data curation.
- **Practical efficiency of heterogeneous memory**: On a 6-minute video, PHCM adds only 1,272 context tokens, 0.29 GB of GPU memory, and 0.030 s of TTFT over a pure FIFO baseline while surpassing full visual history on historical QA.

## Limitations & Future Work
- **Fine-grained action misinterpretation without self-correction**: Appendix F.3 shows a failure case where the model mislabels opening a printer cover as "closing the printer" at 00:10 and then outputs `</Silence>` over 00:11–00:13 despite clear visual evidence of the open interior; adding an explicit revision control state or memory-correction mechanism remains open.
- **Unbounded text accumulation over multi-hour streams**: While text records remain compact over several-minute clips (around 28 records and 1,272 extra tokens for 360 s), continuous hours-long wearable streams will eventually require higher-level periodic consolidation or forgetting.
- **Potential loss of unrecorded visual details**: On OVOBench EPM, PHCM (62.6) still trails full visual history (63.0) slightly, reflecting an inherent bottleneck when a query targets an obscure visual detail omitted from earlier captions.
- **Reliance on proprietary teachers and single-stage SFT**: Caption synthesis and coarse localization rely heavily on Gemini3.1Pro, Seed2.1Pro, and Qwen3.5-397B-A17B, and the model is trained purely with SFT; online reinforcement learning with timing-sensitive rewards could further sharpen response boundaries.

## Related Work & Insights
- **vs Streamo / VideoLLM-Online**: Both use generative control tokens for online responses, but focus on user-visible replies and rely on dense supervision or frequency-balanced focal loss; OneStreamer extends the same interface to query-independent caption memory and replaces dense state loss with PSTL, gaining +15.1 F1 on OVO-Timing over focal loss (41.6 vs. 26.5).
- **vs Flash-VStream / StreamForest / CurveStream**: These approaches retain compressed or hierarchical visual history tokens, which compete with recent visual tokens under tight context budgets and incur higher memory cost; OneStreamer keeps a lossless recent visual window plus compact textual records, beating 7B StreamForest on OVBench and ODVBench with only 4B parameters.
- **vs Video Streaming Thinking / Think-as-you-see**: Streaming reasoning models maintain continuous internal thoughts, but reasoning traces are task-conditioned rather than reusable factual logs; PHCM explicitly supervises time-grounded local facts and completed-event summaries so past observations remain useful for unforeseen queries.
- **vs StreamingVLM**: StreamingVLM sustains low-latency throughput via a fixed sliding window but loses distant history; OneStreamer preserves near-FIFO latency (+0.030 s TTFT) while recovering long-range recall.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Unifying memory writing and proactive response under one control-token interface—backed by anchor-quota PSTL and two-stage timing calibration—is cohesive and well motivated.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers eight benchmarks across 4B–11B baselines with fair re-evaluation, plus thorough ablations on memory hierarchy, state supervision, data staging, and real-time throughput.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing backed by complete implementation, data-decontamination, evaluation-protocol, and failure-case details in the appendix.
- Value: ⭐⭐⭐⭐⭐ Demonstrates that a compact 4B model with recent pixels plus hierarchical textual memory can lead streaming video interaction with strong practical deployment appeal.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering](../../NeurIPS2026/video_understanding/streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo.md)
- [\[ICLR 2026\] QueryStream: Advancing Streaming Video Understanding with Query-Aware Pruning and Proactive Response](../../ICLR2026/video_understanding/querystream_advancing_streaming_video_understanding_with_query-aware_pruning_and.md)
- [\[ICLR 2026\] Memento: Toward an All-Day Proactive Assistant for Ultra-Long Streaming Video](../../ICLR2026/video_understanding/memento_toward_an_all-day_proactive_assistant_for_ultra-long_streaming_video.md)
- [\[ICLR 2027\] SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking](sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking.md)
- [\[EMNLP 2026\] LongSpace: Exploring Long-Horizon Spatial Memory from Perception to Recall in Video](../../EMNLP2026/video_understanding/longspace_exploring_long_horizon_spatial_memory_from_perception_to_recall_in_vid.md)

</div>

<!-- RELATED:END -->

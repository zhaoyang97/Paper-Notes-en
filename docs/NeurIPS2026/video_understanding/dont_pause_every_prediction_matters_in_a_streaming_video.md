---
title: >-
  [Paper Note] Don’t Pause! Every prediction matters in a streaming video
description: >-
  [NeurIPS 2026][Video Understanding][Streaming Video Understanding] Addressing the flaw where current streaming benchmarks rely on retrospective "pause-ask-play" setups and overlook idle dead-time, this paper introduces SPOT-Bench—the first benchmark for continuous proactive streaming prediction—along with a time-sensitive metric Timeliness-F1, and proposes AsynKV, an asynchronous training-free KV cache adaptation that suppresses response echoing by utilizing dead-time.
tags:
  - "NeurIPS 2026"
  - "Video Understanding"
  - "Streaming Video Understanding"
  - "Proactive VideoQA"
  - "SPOT-Bench"
  - "Timeliness-F1"
  - "AsynKV"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/dont_pause_every_prediction_matters_in_a_streaming_video/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/dont_pause_every_prediction_matters_in_a_streaming_video/) for clean math rendering, diagrams, and cross-venue search.

# Don’t Pause! Every prediction matters in a streaming video

**Conference**: NeurIPS 2026  
**arXiv**: [2604.24317](https://arxiv.org/abs/2604.24317)  
**Paper**: [Project Page](https://arxiv.org/abs/2604.24317)  
**Area**: Video Understanding  
**Keywords**: Streaming Video Understanding, Proactive VideoQA, SPOT-Bench, Timeliness-F1, AsynKV  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/dont_pause_every_prediction_matters_in_a_streaming_video/](https://en.papernotes.org/NeurIPS2026/video_understanding/dont_pause_every_prediction_matters_in_a_streaming_video/)  

## TL;DR
Addressing the flaw where current streaming benchmarks rely on retrospective "pause-ask-play" setups and overlook idle dead-time, this paper introduces SPOT-Bench—the first benchmark for continuous proactive streaming prediction—along with a time-sensitive metric Timeliness-F1, and proposes AsynKV, an asynchronous training-free KV cache adaptation that suppresses response echoing by utilizing dead-time.

## Background & Motivation
Streaming Video Large Language Models (VideoLLMs) have gained rapid prominence for real-time video question answering, aiming to ingest long continuous video feeds incrementally at low latency and memory footprints. However, an always-on, real-time assistant must do far more than passively answer retrospective questions—it must actively intervene precisely as critical events unfold. Consider assisting a visually impaired person unknowingly reaching toward a boiling stove, or alerting an aircraft crew member about an overlooked pre-flight checklist item: in these split-second situations, timely proactive intervention prevents catastrophe. Yet, mainstream online VideoQA benchmarks (such as StreamingBench and OVO-Bench) remain fundamentally retrospective. They operate under a rigid "pause-ask-play" paradigm: the video is paused at predetermined timestamps, a query about current or past events is posed, the model responds, and playback resumes. Evaluating solely at discrete pause points completely exempts predictions at all other frames from evaluation, leaving delayed responses, complete misses, or unprompted response spamming entirely unpenalized.

A diagnostic analysis reveals that existing benchmarks fail to incentivize true streaming perception. Single query frames or just four recent frames processed by offline multimodal LLMs readily outperform complex streaming-tailored architectures, and multiple-choice language priors allow blind models to guess correct answers without vision. When strong offline MLLMs (like Qwen2.5-VL) are naively adapted to streaming frame-by-frame inference, their stateless query processing causes severe response echoing—once an event is recognized, the visual evidence lingering in the context window triggers identical unprompted predictions across subsequent frames, generating a flood of false positives (FPs). Conversely, post-training models with a silence objective (e.g., emitting a special silence token) reduces false alarms but renders models over-conservative, causing false negatives (FNs) to surge.

Crucially, continuous streaming evaluation reveals a structural phenomenon: across real-world video streams, over 52% of the frames require zero model response, forming extended periods of "dead-time." **Core Idea: Establish SPOT-Bench, the first multi-turn, multi-response proactive streaming benchmark spanning detection, interaction, and intervention tasks, evaluated continuously via Timeliness-F1, and introduce AsynKV—a training-free architecture that leverages dead-time for asynchronous episodic summarization and CPU-GPU hierarchical memory management while tracking persistent query states to suppress redundant echoing.**

## Method

### Overall Architecture
The core challenge in streaming assistance lies in balancing persistent awareness over long histories with disciplined restraint during quiescent periods, all without stalling frame-by-frame visual ingestion on the critical inference path. The model continuously receives streaming frames $V_{\leq t}$ and proactive queries $q_\tau$ ($\tau \le t$). To eliminate repetitive unprompted echoing from offline MLLMs and capitalize on the 52% dead-time in streaming video, AsynKV establishes a decoupled dual-tier memory pipeline driven by explicit query state management. The GPU hosts a lightweight sliding window for low-latency causal reasoning, while background CPU worker threads asynchronously handle KV offloading, cross-frame retrieval scoring, and redundant memory pruning. During dead-time windows where no active response is required, a lightweight decoding pass summarizes episodic context into timestamped memory prefixes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Streaming Video Frames & Queries<br/>Input causal frames Vt and queries qτ"] --> B["Persistent Query State Tracking<br/>Tag query state & inject latest response"]
    B --> C["Decoupled Long-Short Term KV<br/>GPU sliding window + CPU retrieved prefix"]
    C --> D{"Frame Prediction & Inference<br/>Does current frame trigger an event?"}
    D -->|Event Detected| E["Real-Time Precision Response<br/>Emit prediction & update answer memory"]
    D -->|Quiescent Dead-Time| F["Dead-Time Asynchronous Compute<br/>Episodic summary decode + CPU memory pruning"]
    E --> G["Output Stream & Next Frame Update"]
    F --> G
```

### Key Designs

**1. Persistent Query State Tracking: Suppressing Redundant Response Echoing**
When deployed in a streaming regime, offline MLLMs lack internal state tracking across consecutive frames. Once an event is detected, its visual evidence remains in the context window, causing the model to repeatedly re-predict the same answer at subsequent timestamps and flooding the stream with false positives. AsynKV resolves this by assigning every active query a unique tag $[Q_n]$ and arrival timestamp $[t=\tau]$. Once the model produces a non-silent response $r_{t_1}$ at time $t_1$, this response is explicitly formatted as $[t=t_1][Q_n]r_{t_1}$ and prepended to the visual prefix in the context window (answer memory). In subsequent frame forward passes, the attention mechanism observes that the query was already answered at an immediately prior timestamp, natively suppressing redundant outputs. Queries automatically expire after 120 seconds, and multiple concurrent active queries are processed in first-in, first-out (FIFO) order.

**2. Decoupled Long-Short Term KV Memory: Bounded Memory with Extended Horizons**
To support unbounded video streams on a single GPU without out-of-memory crashes, AsynKV partitions KV states into two temporal tiers. Short-term memory retains a sliding window of the most recent $N_S=16$ frames on the GPU for instant causal decoding. Long-term memory offloads up to $N_L=256$ historical frame KVs asynchronously onto host CPU memory. All keys and values are retained in pre-RoPE representation, with 3D contiguous MRoPE dynamically applied during online decoding. When an active query arrives, the top-$K$ ($K=4$) most relevant historical frame KVs are retrieved via cosine similarity from CPU memory and inserted before the short-term working window:
$$\underbrace{\text{[sys]}}_{\text{sink}}\;\underbrace{[t_{1}\text{:}\,\widetilde{s}_{1}]\cdots[t_{k}\text{:}\,\widetilde{s}_{k}]}_{\text{episodic memory}}\;\underbrace{[\mathbf{F}^{Q_{1}}_{1:K}]\,[\mathbf{F}^{Q_{2}}_{1:K}]}_{\text{retrieved KV}}\;\underbrace{[t^{\prime},Q_{n}\text{:}\,r_{t^{\prime}}]}_{\text{answer memory}}\;\underbrace{[\mathbf{F}_{t-N_{S}:t}]}_{\text{short-term KV}}\;\underbrace{[t,Q_{1}]\,[t,Q_{2}]}_{\text{active queries}}\Rightarrow\text{LLM}$$
This hierarchical design preserves temporal causal ordering while extending temporal reasoning over thousands of frames under strict VRAM bounds.

**3. Scaling Dead-Time Asynchronous Compute: Exploiting Idle Latency Windows**
In streaming video, approximately 52% of all frames require no active response from the model—an interval termed dead-time. Rather than leaving compute cycles idle, AsynKV exploits dead-time off the critical path. On the GPU, every $N_S$ frames during dead-time, a background pass decodes a concise episodic summary of the short-term window (taking ~0.3s without dropping incoming 1 fps frames), accumulating up to 5 non-overlapping summaries $[t_i:\widetilde{s}_i]$ behind the sink token. Simultaneously on the CPU, a background worker thread calculates cosine similarity between adjacent cached frames, pruning the older frame whenever cosine similarity exceeds 0.95. Because these memory management routines execute off the critical path during quiescent periods, AsynKV scales its effective compute by nearly 3x while bounding end-to-end inference latency strictly within 0.51s.

**4. Timeliness-F1 Streaming Evaluation Metric: Continuous Calibration Across the Full Horizon**
Because discrete accuracy fails to capture mistimed, missed, or spammy responses, the authors calibrated task-specific human preference gold intervals $[t_s, t_e]$ through controlled human studies. Predictions falling inside $[t_s, t_e]$ receive a score of 1.0, while predictions falling outside decay smoothly with asymmetric Gaussian tails:
$$\mathcal{T}(\tau;t_{s},t_{e})=\begin{cases}\exp\!\left(-\dfrac{(\tau-t_{s})^{2}}{2\sigma_{\text{early}}^{2}}\right),&\tau<t_{s},\\[6.0pt] 1,&t_{s}\leq\tau\leq t_{e},\\[6.0pt] \exp\!\left(-\dfrac{(\tau-t_{e})^{2}}{2\sigma_{\text{late}}^{2}}\right),&\tau>t_{e}.\end{cases}$$
The early variance $\sigma_{\text{early}}$ is configured wider than $\sigma_{\text{late}}$, reflecting the real-world utility of early anticipation over delayed reactive alerts. In continuous evaluation, each gold interval is treated as an independent slot. Predictions with non-zero $\mathcal{T}$ that pass semantic verification are greedily matched to the temporally closest available slot as weighted true positives (xTP). Unmatched predictions count as false positives (FPs), while unfilled slots count as false negatives (FNs). Precision, recall, and their harmonic mean Timeliness-F1 penalize both over-responding spam and unresponsive silence across the entire video.

## Key Experimental Results

### Main Results
SPOT-Bench evaluates continuous streaming performance across 940 videos (68 hours). All streaming models are built upon Qwen2.5-VL backbones and evaluated with Timeliness-score@5 / Timeliness-F1@5 (higher is better).

| Category | Model | Model Size | Action Boundary Detection (ABD) | Point-of-No-Return (PNR) | Streaming QA (SQA) | Procedure Guidance (SPG) | Solicited Intervention (SI) | Unsolicited Intervention (UI) | Overall Avg. |
|---|---|---|---|---|---|---|---|---|---|
| Blind Baseline | Qwen2.5-VL (0 frames) | 7B | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Offline Streaming | Qwen2.5-VL (1 frame) | 7B | 44.9 / 12.0 | 31.3 / 7.4 | 3.6 / 1.5 | 2.2 / 0.8 | 0.0 / 0.0 | 0.0 / 0.0 | 13.7 / 3.6 |
| Offline Streaming | Qwen2.5-VL (4 frames) | 7B | 49.3 / 10.0 | 44.7 / 6.2 | 16.9 / 3.6 | 3.2 / 1.2 | 0.0 / 0.0 | 0.0 / 0.0 | 19.0 / 3.5 |
| Offline Streaming | Qwen2.5-VL (16 frames) | 7B | 49.5 / 8.3 | 49.4 / 5.4 | 27.5 / 2.9 | 4.0 / 1.2 | 0.0 / 0.0 | 0.0 / 0.0 | 21.7 / 3.0 |
| Streaming VideoLLM | StreamingVLM | 7B | 8.2 / 4.8 | 5.5 / 2.1 | 31.6 / 0.9 | 1.2 / 0.3 | 3.2 / 0.7 | 2.4 / 0.5 | 8.7 / 1.6 |
| Streaming VideoLLM | MMDuet2 + KVflush | 3B | 6.2 / 7.5 | 3.5 / 4.8 | 37.8 / 5.3 | 2.6 / 3.0 | 0.0 / 0.0 | 0.0 / 0.0 | 8.4 / 3.4 |
| Streaming VideoLLM | MMDuet2 + StreamingVLM | 3B | 1.0 / 1.7 | 4.9 / 6.6 | 31.0 / 4.0 | 1.0 / 2.2 | 0.0 / 0.0 | 0.0 / 0.0 | 6.3 / 2.4 |
| **Ours** | **AsynKV** | **7B** | **40.2 / 22.6** | **36.8 / 19.5** | **30.8 / 18.0** | **1.2 / 1.0** | **0.0 / 0.0** | **0.0 / 0.0** | **18.2 / 10.2** |

On standard retrospective benchmarks (StreamingBench and OVO-Bench Real-time split), AsynKV outperforms prior specialized streaming models without requiring any fine-tuning:

| Model | StreamingBench Real-time | OVO-Bench Real-time | Architecture Paradigm |
|---|---|---|---|
| Dispider | 67.6 | 54.6 | Streaming Instruction Tuning |
| StreamAgent | 74.3 | 61.3 | External Agentic Memory |
| TimeChat-online | 75.4 | 61.9 | Online Sliding Window |
| StreamingVLM | - | 62.0 | Infinite Context Training |
| StreamForest | 77.3 | 61.2 | Hierarchical Token Tree |
| StreamBridge | 77.0 | 71.3 | Dual-LLM Coordination |
| **AsynKV (Ours)** | **79.9** | **71.6** | **Training-Free Asynchronous Cache** |

### Ablation Study
A component ablation on a single NVIDIA H100 GPU measures how each memory module impacts streaming perception, computational cost, and inference latency:

| Config | ABD (T-F1@5) | PNR (T-F1@5) | GFLOPs (per video) | Latency (s / frame) | Note |
|---|---|---|---|---|---|
| StreamingVLM | 4.8 | 2.1 | 1301 | 0.26 | Prompted silence token; frequent hallucinations |
| Offline Qwen2.5-VL (16 frames, no cache) | - | - | 1254 | 2.56 | Stateless per-frame re-encoding; high latency & OOM risk |
| AsynKV (Short-term KV only, $N_S=16$) | 19.1 | 17.6 | 1640 | 0.22 | Persistent query state tracking curbs echoing |
| + Long-term KV ($N_L=256$, Top-4 retrieval) | 21.9 | 19.0 | 2708 | 0.46 | CPU asynchronous retrieval expands temporal context |
| + Episodic Summarization (Full AsynKV) | **22.6** | **19.5** | **3660** | **0.51** | Scales compute 3x during dead-time; latency remains <1s |

### Key Findings
- **Offline MLLMs possess strong perception, but suffer from catastrophic output echoing**: Scaling input context from 1 to 16 frames on offline Qwen2.5-VL improves raw perception score $\mathcal{T}$-score from 13.7% to 21.7%, but degrades Timeliness-F1 from 3.6% down to 3.0%. The model repeatedly predicts previous events because past visual evidence lingers in the prompt, creating excessive false alarms.
- **Post-training for silence trades over-response for severe unresponsiveness**: Streaming models post-trained on silence tokens (e.g., MMDuet2) show improved T-F1 over $\mathcal{T}$-score, but suffer heavy degradation in raw event detection sensitivity (overall $\mathcal{T}$-score drops to 6.3% - 8.4%), missing critical fleeting triggers.
- **Dead-time compute scaling is a free lunch for streaming inference**: Harnessing the 52% idle dead-time to run asynchronous episodic summarization and CPU cache pruning increases effective compute by ~3x while maintaining sub-second inference latency (0.51s vs. 2.56s on naive offline baselines).

## Highlights & Insights
- **From Retrospective VideoQA to Proactive Streaming Intervention**: Exposes the fundamental pitfall of existing online VideoQA benchmarks that pause video feeds and score only discrete past frames, formulating the first continuous proactive streaming benchmark and evaluation metric.
- **Capitalizing on Structural Dead-Time**: Identifies that over half of streaming frames require zero response, reframing idle intervals into an asynchronous computational asset for episodic consolidation and memory management off the critical latency path.
- **Training-Free Architectural Adaptation**: Avoids the steep costs and unintended perception degradation of streaming fine-tuning, demonstrating that stateful query tagging and hierarchical KV cache dispatching allow frozen offline models to dominate both proactive and retrospective streaming leaderboards.

## Limitations & Future Work
- **Severe open-source collapse on complex intervention and guidance tasks**: On difficult procedural tasks (SPG, SI, and UI) requiring long-context rule following or subtle safety intervention, all open-source models (including AsynKV and specialized streaming baselines) score near zero, trailing frontier closed-source models (GPT-5 achieves 41.3% and Gemini-3-Flash scores 33.3%).
- **Heuristic silence prompting**: AsynKV relies on a static "no" token prompt to indicate silence, lacking calibrated confidence thresholding or learned adaptive silence generation under high visual ambiguity.
- **Future Directions**: Targeted curation of safety-critical procedural intervention datasets for streaming instruction tuning, alongside RL-based dynamic dead-time compute scheduling.

## Related Work & Insights
- **vs StreamingBench & OVO-Bench**: Prior benchmarks employ retrospective multiple-choice questions evaluated at pre-paused frames without penalizing out-of-turn spamming; SPOT-Bench requires autonomous proactive response timing across full continuous videos evaluated with Timeliness-F1.
- **vs MMDuet2 & StreamingVLM**: Specialized streaming architectures either suffer from context explosion or dull their perceptual acuity through aggressive silence tuning; AsynKV preserves pristine offline visual representations while governing output frequency via training-free KV state management.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Discovers streaming dead-time, formulates the proactive SPOT-Bench benchmark with Timeliness-F1, and proposes training-free AsynKV]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [940 videos, 68 hours of continuous footage, comprehensive evaluation across leading closed, open, and streaming models with fine-grained ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Crystal-clear motivation, rigorous mathematical formulation of timeliness metrics, and deep diagnostic insights]
- Value: ⭐⭐⭐⭐⭐ [Provides a crucial paradigm shift from passive retrospective QA toward real-time proactive AI assistance]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Harnessing Streaming Video in the Wild](harnessing_streaming_video_in_the_wild.md)
- [\[CVPR 2026\] Matching Every Pair to Track Every Point: PairFormer for All-Pairs Tracking and Video Trajectory Fields](../../CVPR2026/video_understanding/matching_every_pair_to_track_every_point_pairformer_for_all-pairs_tracking_and_v.md)
- [\[NeurIPS 2026\] FreshMem: Brain-Inspired Frequency-Space Hybrid Memory for Streaming Video Understanding](https://en.papernotes.org/NeurIPS2026/video_understanding/freshmem_brain_inspired_frequency_space_hybrid_memory_for_streaming_video_unders/)
- [\[NeurIPS 2026\] CoRDS: Coreset-based Representative and Diverse Selection for Streaming Video Understanding](https://en.papernotes.org/NeurIPS2026/video_understanding/cords_coreset_based_representative_and_diverse_selection_for_streaming_video_und/)
- [\[NeurIPS 2026\] StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering](streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] IPIBench: Evaluating Interactive Proactive Intelligence of MLLMs under Continuous Streams
description: >-
  [NeurIPS 2026][Multimodal VLM][Continuous Video Streams] This paper introduces IPIBench, the first benchmark for evaluating the interactive proactive intelligence of MLLMs under streaming video settings, and presents IPI-Agent, a training-free framework featuring an interaction-control policy and a temporal-gating mechanism that significantly enhances proactive triggering stability and multi-turn coordination.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Continuous Video Streams"
  - "Proactive Intelligence"
  - "Interactive Evaluation"
  - "Interaction-Control Policy"
  - "Temporal-Gating Mechanism"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/ipibench_evaluating_interactive_proactive_intelligence_of_mllms_under_continuous/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/ipibench_evaluating_interactive_proactive_intelligence_of_mllms_under_continuous/) for clean math rendering, diagrams, and cross-venue search.

# IPIBench: Evaluating Interactive Proactive Intelligence of MLLMs under Continuous Streams

**Conference**: NeurIPS 2026  
**arXiv**: [2605.27074](https://arxiv.org/abs/2605.27074)  
**Paper**: [https://arxiv.org/abs/2605.27074](https://arxiv.org/abs/2605.27074)  
**Code**: [https://lijinzhao30.github.io/IPIBench/](https://lijinzhao30.github.io/IPIBench/)  
**Area**: Multimodal VLM  
**Keywords**: Continuous Video Streams, Proactive Intelligence, Interactive Evaluation, Interaction-Control Policy, Temporal-Gating Mechanism  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/ipibench_evaluating_interactive_proactive_intelligence_of_mllms_under_continuous/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/ipibench_evaluating_interactive_proactive_intelligence_of_mllms_under_continuous/)  

## TL;DR
This paper introduces IPIBench, the first benchmark for evaluating the interactive proactive intelligence of MLLMs under streaming video settings, and presents IPI-Agent, a training-free framework featuring an interaction-control policy and a temporal-gating mechanism that significantly enhances proactive triggering stability and multi-turn coordination.

## Background & Motivation
Multimodal Large Language Models (MLLMs) such as GPT-4o, Gemini 2.5/3 Pro, and Qwen2.5/3-VL have achieved remarkable capabilities in reactive visual question answering (VQA), excelling at generating responses conditioned on explicit user instructions. However, the rise of always-on multimodal applications—such as smart glasses and home assistive robotics—demands autonomous agents capable of proactively reasoning over continuous perceptual streams to offer timely assistance without waiting for passive queries. While recent streaming video benchmarks and online models have begun exploring proactive emission, they predominantly confine proactive behavior to isolated, single-turn triggering setups where tasks and goals remain static throughout playback.

In realistic streaming environments, user interactions are inherently dynamic and multi-turn: a user may adjust an ongoing monitoring objective halfway through the stream, cancel active tasks when situations change, or interleave reactive queries that require immediate answers while a proactive task remains active. Existing streaming benchmarks overlook this dynamic lifecycle, and prevailing MLLMs lack a unified interaction policy to coordinate reactive answering, proactive tracking, and task lifecycle management, leading to frequent premature triggers, missed critical events, and catastrophic multi-turn goal forgetting.

To bridge this gap, this paper introduces IPIBench, a comprehensive benchmark that systematically evaluates interactive proactive intelligence across proactive monitoring, proactive task management, and interleaved reactive–proactive scenarios. **Core idea: systematically benchmark interactive proactive intelligence via IPIBench to expose MLLM bottlenecks in triggering stability and multi-turn coordination, and resolve these failures using IPI-Agent, a training-free agentic framework combining an Interaction-Control Policy (Intent Router + Dual Memory) with a dual-threshold Temporal-Gating Mechanism.**

## Method

### Overall Architecture
IPI-Agent is a training-free agentic framework designed to stabilize streaming inference and coordinate multi-turn dialogue over 1 FPS continuous video streams. The system operates via two synchronized workflows: Query Arrival and Continuous Monitoring. When user input arrives, an Interaction-Control Policy parses user intent and routes state changes into structured memory. During continuous video observation, a Temporal-Gating Mechanism monitors embedding similarity differentials between active task proposals and sliding-window visual features, dynamically suppressing premature false triggers and recovering missed detections.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Continuous Streaming Inputs<br/>Sliding-window Video Frames + User Query"] --> B["Interaction-Control Policy<br/>Intent Routing & Dual-Memory Tracking"]
    B -->|Reactive Query| C["Response Tool<br/>Immediate Output via Interaction Memory"]
    B -->|Management Query| D["Proactive Memory Update<br/>Task Modification / Cancellation"]
    B -->|Proactive Query| E["Proposal Generation<br/>Extract Candidate Textual Prompts"]
    E --> F["Temporal-Gating Mechanism<br/>Cross-modal Similarity Gradient Check"]
    F -->|Threshold Triggered| G["Proactive Response Emission<br/>Suppress Early Alarm & Recover Misses"]
```

### Key Designs

**1. Interaction-Control Policy: Dual-Memory Multi-turn Intent Coordination**
To resolve the vulnerability of standard MLLMs to instruction drift and goal forgetting during multi-turn streaming interactions, IPI-Agent incorporates a dedicated Intent Router and Memory Tool. The memory architecture explicitly disentangles tracking states into two structures:
- **Proactive Memory**: Tracks the active pool of forward-looking monitoring tasks $\mathcal{T}_t = \{\tau_1, \tau_2, \dots, \tau_N\}$, encapsulating condition descriptors and lifecycle parameters.
- **Interaction Memory**: Maintains chronological conversation turns and contextual references, enabling the system to disambiguate elliptical expressions (e.g., "replace it with the previous item") and grounded follow-ups.

Upon receiving a user input, the Intent Router classifies it into one of three execution branches: reactive queries immediately pull relevant history from the Interaction Memory and call the Response Tool over recent video frames; proactive instructions are compiled into structured task specifications and registered into the Proactive Memory; and management instructions modify or cancel existing targets in the Proactive Memory. This ensures long-running proactive objectives persist across long video streams without interference from interleaved short-turn conversations.

**2. Temporal-Gating Mechanism: Dual-Threshold Trigger Stabilization**
Vanilla MLLMs operating on streaming frames frequently exhibit erratic temporal triggering: large models tend to fire prematurely upon encountering partial cues, while smaller models often miss fleeting moments entirely. IPI-Agent mitigates this using a cross-modal temporal difference filter. For each active task $\tau_i$, the agent unpacks the objective into $M$ candidate textual proposals $\mathcal{P}_i = \{p_i^1, \dots, p_i^M\}$ and encodes them into embeddings $\mathbf{e}_i^m = E(p_i^m)$. At each second $t$, the visual embedding $\mathbf{v}_t = E(\mathbf{x}_{t-K:t})$ of the sliding-window frames is extracted. Proposal-vision cosine similarities $s_{i,t}^m = \text{sim}(\mathbf{e}_i^m, \mathbf{v}_t)$ and their single-step temporal variations $\Delta s_{i,t}^m = s_{i,t}^m - s_{i,t-1}^m$ are computed, yielding the aggregate task variation score via max pooling:

$$\Delta_i(t) = \max_{m} \left( s_{i,t}^m - s_{i,t-1}^m \right)$$

Letting $r_i(t) \in \{0, 1\}$ denote the binary trigger decision emitted by the base MLLM response tool, the Gating Tool regulates emission via two calibration thresholds $[\theta_{\text{low}}, \theta_{\text{high}}]$:
- **Early Trigger Suppression**: If $r_i(t) = 1$ but the temporal variation score $\Delta_i(t) < \theta_{\text{low}}$, the scene has not experienced a meaningful state change. The response is actively silenced to prevent premature false alarms.
- **Delayed Trigger Recovery**: If $r_i(t) = 0$ but the visual embedding differential surges past the ceiling $\Delta_i(t) > \theta_{\text{high}}$, indicating strong visual emergence of the target action, the Gating Tool forces activation to retrieve delayed or omitted responses.

## Key Experimental Results

### Main Results
IPIBench encompasses 1,831 videos and 3,738 QA instances spanning egocentric and exocentric domains. Evaluated under a 1 FPS streaming protocol where triggers within $[t^* - 1, t^* + 1]$ are counted as correct, the performance comparison between proprietary models, open-source baselines, and IPI-Agent is summarized below (accuracy in %):

| Model | Proactive Monitoring (Timing) | Proactive Monitoring (Under.) | Proactive Monitoring (Repeat.) | Monitoring Avg. | Task Management (Cancel) | Task Management (Modify) | Task Management (Multi) | Management Avg. | Interleaved (R2P) | Interleaved (RuP) | Interleaved (RaP) | Interleaved Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Human Level | 98.00 | 94.00 | 92.00 | 94.67 | 98.00 | 92.00 | 98.00 | 96.00 | 96.00 | 96.00 | 98.00 | 96.67 |
| Gemini 3 Pro (Base) | 43.49 | 24.90 | 18.40 | 28.93 | 19.44 | 21.84 | 19.39 | 20.22 | 24.76 | 17.68 | 26.69 | 23.04 |
| GPT-5.4 (Base) | 54.64 | 23.52 | 8.96 | 29.04 | 38.43 | 24.50 | 7.57 | 23.50 | 27.04 | 15.06 | 29.28 | 23.79 |
| Qwen3.5-Plus (Base) | 35.25 | 24.35 | 7.89 | 22.50 | 12.96 | 31.54 | 10.87 | 18.46 | 32.25 | 22.01 | 30.57 | 28.28 |
| Qwen3-VL-8B (Base) | 43.12 | 24.51 | 4.25 | 23.96 | 1.39 | 17.45 | 9.22 | 9.35 | 24.43 | 19.75 | 23.05 | 22.41 |
| VideoLLM-online-8B | 14.63 | 0.14 | 1.82 | 5.53 | 7.87 | 1.68 | 6.62 | 5.39 | 0.00 | 1.10 | 1.55 | 0.88 |
| **IPI-Agent (Gemini 3 Pro)** | **56.27** | **35.67** | **28.30** | **40.08** | **51.85** | **35.23** | **29.08** | **38.72** | **30.62** | **22.38** | **29.53** | **27.51** |
| **IPI-Agent (Qwen3-VL-8B)** | 46.62 | 25.37 | 15.09 | 29.03 | 44.91 | 23.49 | 11.82 | 26.74 | 27.36 | 23.62 | 30.57 | 27.18 |

### Ablation Study
Ablation experiments conducted on the Qwen3-VL-8B base model analyze the independent contributions of the core modules:

| Config | Monitoring Avg. | Cancel Accuracy | Modify Accuracy | Management Avg. | Interleaved Avg. | Note |
|---|---|---|---|---|---|---|
| **Full IPI-Agent** | **29.03** | **44.91** | **23.49** | **26.74** | **27.18** | Complete agentic architecture |
| w/o Interaction Control | 29.03 | 3.96 (-40.95) | 18.79 (-4.70) | 11.20 (-15.54) | 25.36 (-1.82) | Loss of structured memory leads to severe task management failure |
| w/o Temporal Gating | 23.96 (-5.07) | 37.96 (-6.95) | 18.12 (-5.37) | 22.08 (-4.66) | 25.13 (-2.05) | Removing gradient gating degrades timing accuracy |
| Pure Similarity Baseline | 15.62 (-13.41) | - | - | - | - | Embedding similarity alone lacks high-level reasoning |

### Key Findings
- **Divergent Error Modalities Across Scales**: Failure analysis on the Proactive Timing task shows that large proprietary models suffer predominantly from premature triggering (92.66% early triggers for Gemini 3 Pro; 93.42% for Qwen3.5-Plus). Conversely, smaller open-source models fail primarily due to omission or tardiness (91.61% late triggers for LLaVA-OneVision-7B; 70.18% for InternVL3-8B).
- **Vulnerability to Task Cancellation**: Unaugmented MLLMs struggle catastrophically when asked to cancel an ongoing objective (e.g., Qwen3-VL-8B achieves only 1.39% on Cancel), hallucinating continued detections for invalidated tasks. The explicit memory tool of IPI-Agent lifts Cancel performance to 44.91%–51.85%, delivering over a 40-point absolute gain.
- **Context Dilution from Interleaved Queries**: On Reactive-under-Proactive (RuP) interactions, introducing a simple post-query reminder prompt improves accuracy by up to 4.8 percentage points, proving that unmanaged single-window attention is severely disrupted by interleaved conversational turns.

## Highlights & Insights
- **From Static Spotting to Dynamic Lifecycle Operations**: IPIBench is the first benchmark to formalize the entire lifecycle of proactive assistance (creation, modification, cancellation, multi-goal concurrency, and interleaved interruptions) under continuous video streams.
- **Lightweight Dual-Threshold Derivative Filter**: Coupling high-level MLLM reasoning with the first temporal derivative $\Delta_i(t)$ of cross-modal embeddings successfully suppresses over 90% of aggressive early alarms while salvaging missed events without requiring model fine-tuning.
- **Training-Free Modular Extensibility**: By orchestrating memory routing and embedding-based verification around frozen base models, IPI-Agent outperforms native streaming-tuned architectures (e.g., VideoLLM-online) by wide margins while retaining standard VQA reasoning prowess.

## Limitations & Future Work
- **Context Constraints from Sliding Windows**: Because standard MLLMs lack native streaming KV caches, both the benchmark evaluation and agent implementation rely on a 16-frame sliding window, requiring reliance on text summaries for minute-scale dependencies.
- **Proposal Sensitivity in Abstract Tasks**: The temporal gating module relies on expanding monitoring goals into multiple text proposals; ambiguous or abstract user requests may degrade the signal-to-noise ratio of the similarity derivative $\Delta_i(t)$.
- **Future Directions**: End-to-end training of streaming architectures equipped with native proactive action heads and dedicated hardware-accelerated memory slots to achieve sub-second real-time responsiveness.

## Related Work & Insights
- **vs StreamingBench / OVO-Bench**: While prior benchmarks examine single-turn reactive QA or isolated proactive trigger stamps, IPIBench introduces complex multi-turn state modifications (modification, cancellation, and reactive interleaving) over evolving video streams.
- **vs VideoLLM-online / Dispider**: Existing streaming models hardcode trigger actions into specific output heads or token separators, struggling to adapt when user instructions change dynamically mid-stream. IPI-Agent proves that decoupled agentic orchestration offers superior flexibility and robustness.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first benchmark for multi-turn interactive proactive intelligence in continuous streaming video.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across 11 video domains, 3,738 instances, and extensive evaluations of proprietary, open-source, and online models.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, well-structured taxonomy, and rigorous mathematical definitions.
- Value: ⭐⭐⭐⭐⭐ Provides vital evaluation tooling and actionable architecture insights for wearable AI assistants and embodied robots.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SynDORBench: Evaluating LVLM Perceptual Robustness Under Physically Constrained Visibility Conditions](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/syndorbench_evaluating_lvlm_perceptual_robustness_under_physically_constrained_v/)
- [\[NeurIPS 2026\] VisualWorldBench: A Fine-Grained Multi-Task Benchmark for Evaluating Visual World Knowledge in MLLMs](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visualworldbench_a_fine-grained_multi-task_benchmark_for_evaluating_visual_world/)
- [\[NeurIPS 2025\] Towards Evaluating Proactive Risk Awareness of Multimodal Language Models](../../NeurIPS2025/multimodal_vlm/towards_evaluating_proactive_risk_awareness_of_multimodal_language_models.md)
- [\[ICLR 2026\] On the Generalization Capacities of MLLMs for Spatial Intelligence](../../ICLR2026/multimodal_vlm/on_the_generalization_capacities_of_mllms_for_spatial_intelligence.md)
- [\[NeurIPS 2026\] EgoBench: An Interactive Egocentric Multimodal Benchmark for Tool-Using Agents](egobench_an_interactive_egocentric_multimodal_benchmark_for_tool_using_agents.md)

</div>

<!-- RELATED:END -->

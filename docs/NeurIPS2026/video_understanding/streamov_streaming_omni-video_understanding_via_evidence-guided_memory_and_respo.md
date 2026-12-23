---
title: >-
  [Paper Note] StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering
description: >-
  [NeurIPS 2026][Video Understanding][Streaming Omni-Video] StreamOV enables bounded-memory online audio-visual reasoning and proactive response triggering via multimodal evidence routing, long-short term memory, and prefix hidden-state probing without explicit silence tokens.
tags:
  - NeurIPS 2026
  - Video Understanding
  - Streaming Omni-Video
  - Multimodal Memory
  - Proactive Interaction
date: 2026-10-30
content_hash: b8d4a961e72f04c1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo/) for clean math rendering, diagrams, and cross-venue search.

# StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering

**Conference**: NeurIPS 2026  
**arXiv**: [2605.25621](https://arxiv.org/abs/2605.25621)  
**OpenReview**: [https://openreview.net/forum?id=kzU6tZ4CEa](https://openreview.net/forum?id=kzU6tZ4CEa)  
**Code**: Pending Release  
**Area**: Video Understanding  
**Keywords**: Streaming Video Understanding, Omni-modal Reasoning, Audio-Visual Aligned Memory, Intrinsic Response Triggering, Proactive Interaction  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo/](https://en.papernotes.org/NeurIPS2026/video_understanding/streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo/)  

## TL;DR
StreamOV addresses the failure of offline omni-modal models in continuous streaming interactions by introducing dual-perspective decoupled multimodal evidence routing, a budget-constrained long-short term memory, and an intrinsic prefix hidden-state response trigger that eliminates auto-regressive silence tokens while setting new state-of-the-art results across streaming and offline benchmarks.

## Background & Motivation
As video understanding evolves from passive offline perception toward proactive, human-centric online interactions, multimodal foundation models face a fundamental paradigm shift. In practical streaming scenarios—such as continuous multimedia broadcasting, smart wearable glasses, and embodied robotic assistants—a model cannot assume access to complete, pre-sampled video sequences prior to inference. Instead, it must continuously perceive incoming visual frames and synchronized acoustic streams with minimal latency, maintain a compact yet informative historical context under strict computational budgets, and autonomously determine whether accumulated evidence is sufficient to trigger an immediate response. This interactive setting is formally defined as Streaming Omni-Video Understanding (SOVU).

However, existing omni-modal large models and streaming video architectures suffer from two fundamental bottlenecks. First, mainstream omni-modal architectures (e.g., Qwen-Omni series) are inherently developed for offline batch execution; naively feeding unbounded continuous streams into these models triggers an exponential expansion of contextual KV caches, leading to catastrophic out-of-memory errors and prohibitive latency. Second, existing streaming methods remain predominantly visual-centric, neglecting synchronized audio cues. When deciding "when to respond", prior works either rely on auto-regressive generation of specialized `<silence>` tokens—which inevitably corrupts the pretrained linguistic distribution—or deploy lightweight external routers, whose limited multimodal reasoning capacity routinely fails on complex audio-visual queries. Furthermore, existing benchmarks lack systematic evaluation for online multi-turn audio-visual dialogues and operational proactivity (deciding between responding and intentional silence).

The core tension lies in the stark mismatch between unbounded multimodal stream accumulation and strictly bounded inference budgets, coupled with the dilemma between an MLLM's internal cognitive confidence and the heavy overhead of external or generative decision mechanisms. StreamOV overcomes this challenge by converting the MLLM itself into an intrinsic decision maker and structuring a decoupled multimodal memory hierarchy. **Core idea: condense streaming audio-visual signals into decoupled physical and semantic multimodal evidence under a fixed memory budget, and directly probe the prefix hidden states from the frozen MLLM's prefilling stage to make autonomous respond-or-wait decisions without explicit silence tokens or external routers.**

## Method

### Overall Architecture
The overall pipeline of StreamOV processes continuous, synchronized visual and acoustic streams while maintaining high-density multimodal evidence within bounded memory. At each streaming step $t$, the system receives incoming observations $x_t = \{v_t, a_t\}$ alongside a task query $q_t$. A dual-perspective analyzer evaluates intrinsic stream dynamics and query-aware semantic relevance, routing observations into visual-only, audio-only, and audio-visual-aligned evidence. Next, a long-short term memory manager updates a dense local sliding window alongside a sparse historical memory bank under a fixed frame budget. Finally, the serialized memory and query are fed into the frozen omni-modal backbone (Qwen3-Omni-30B-A3B), where a lightweight hidden-state trigger inspects the prefilling representation to decide whether to respond or wait, initiating auto-regressive decoding only when evidence is sufficient.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Continuous Stream xt = {vt, at} & Query qt"] --> B["Multimodal Evidence Routing<br/>Dual-perspective Dynamics & Semantic Decoupling"]
    B --> C["Long-Short Term Memory Update<br/>Dense Local Window + Sparse Global Bank"]
    C --> D["Frozen Omni-Modal Backbone (Qwen3-Omni Prefilling)"]
    D --> E["Hidden-State-Driven Response Trigger<br/>Prefix Hidden-State Probing / Respond vs Wait"]
    E -->|Wait: Insufficient Evidence| F["Silent Truncation / Await Subsequent Streams"]
    E -->|Respond: Sufficient Evidence| G["Auto-Regressive Response Generation yt"]
```

### Key Designs

**1. Multimodal Evidence Routing: Eliminating Streaming Redundancy and Modality Entanglement**

Continuous video streaming exhibits severe temporal redundancy, and acoustic semantic matching is notoriously susceptible to environmental background noise. To reliably extract critical moments under a limited budget, StreamOV introduces a dual-perspective evidence construction mechanism. On the query-agnostic side, it computes frame differencing $S_v$, acoustic peak energy $S_a$, and audio-visual co-bursts $S_{cob}$. On the query-aware side, pretrained visual and audio encoders measure semantic relevance $S_{qv}$ and $S_{qa}$. To harmonize these heterogeneous indicators across modalities, rank normalization ($S = r / r_{max}$) is applied within the local temporal window, transforming absolute values into scale-invariant relative importance scores.

To prevent background noise from polluting audio semantic matching, an acoustic energy gating function refines the raw score into $\hat{S}_{qa} = S_{qa} \cdot \max(S_a, S_{cob})$, ensuring audio relevance is activated only when accompanied by physical acoustic salience or synchronized cross-modal bursts. Preliminary modality scores are established as $E_v = \max(S_{qv}, S_v)$ and $E_a = \max(\hat{S}_{qa}, S_a)$. Audio-visual aligned evidence $E_{av}$ is then synthesized from semantic consensus and event-level co-bursts:
$$E_{av} = \max\left(\min(S_{qv}, \hat{S}_{qa}),\; \min(E_v, E_a, S_{cob})\right)$$
To avoid assigning duplicate synchronized evidence across modality branches, non-negative residual decoupling isolates visual-only evidence $\hat{E}_v = [E_v - E_{av}]_+$ and audio-only evidence $\hat{E}_a = [E_a - E_{av}]_+$, routing observations into three disentangled representations.

**2. Long-Short Term Memory Update: Balancing Dense Immediate Context and Sparse Global History**

Streaming reasoning requires preserving fine-grained temporal motions in the immediate vicinity while retaining sparse, landmark events from the distant past. StreamOV instantiates a dual-tier bounded memory structure. For each incoming observation $x_t$, a base evidence score is assigned from the maximum of the routed evidence types:
$$B(t) = \max\left(\hat{E}_v(t),\, \hat{E}_a(t),\, E_{av}(t)\right)$$
Since $B(t)$ originates from rank-normalized metrics, it inherently serves as a local importance sampling weight, making historical and recent evidence globally comparable.

The memory state $M_t$ is split into a short-term buffer $\mathcal{M}_t^S$ and a long-term buffer $\mathcal{M}_t^L$. The short-term buffer maintains the top-$K_S$ densest observations within the sliding temporal window. The long-term buffer maintains a fixed top-$K_L$ global budget. As the stream advances, outgoing observations from the short-term window enter a candidate pool with existing long-term entries, dynamically competing based on $B(t)$ so that only globally significant multimodal events persist. The final input context is the deduplicated union $M_t = \mathcal{M}_t^S \cup \mathcal{M}_t^L$, serialized chronologically in an interleaved audio-visual format, enabling long-range reasoning within a strict 32 or 64 frame budget.

**3. Hidden-State-Driven Response Trigger: Mitigating Token Distribution Shift and Router Bottlenecks**

Knowing when to speak is just as vital as knowing what to say in proactive streaming dialogue. Conventional methods force language models to output `<silence>` tokens—disrupting their natural text generation distribution—or rely on small auxiliary routers that lack sufficient capacity for nuanced multimodal reasoning. StreamOV posits that an MLLM's internal cognitive readiness to answer is already encoded within its deep representations upon finishing prompt prefilling.

StreamOV adopts an "MLLM-as-a-Trigger" paradigm by appending an ultra-lightweight Cross-Attention Trigger module (18.9M parameters, parameterized by $\theta_{tr}$) directly behind the final decoder layer. Instead of executing auto-regressive token sampling, the trigger inspects the prefix hidden state $h_{t,0} \in \mathbb{R}^D$ at the final prefilling position. A learnable query vector $Q_{tr} \in \mathbb{R}^{1 \times D}$ attends to $h_{t,0}$ and feeds an MLP classification head:
$$z_t = \text{Softmax}\left(\frac{Q_{tr} h_{t,0}^T}{\sqrt{D}}\right) h_{t,0},\quad p_t = \text{MLP}(z_t; \theta_{tr})$$
The trigger outputs binary decision logits $p_t$ between `Respond` and `Wait`. If evidence is insufficient, `Wait` triggers immediate execution truncation at zero decoding cost; if `Respond` is triggered, full auto-regressive generation commences. This achieves optimal operational proactivity while fully preserving the backbone's conversational abilities.

### Loss & Training
During training, the base model Qwen3-Omni-30B-A3B is kept entirely frozen, and only the 18.9M trigger parameters $\theta_{tr}$ are optimized. The training dataset consists of 5,000 video segments mined from FineVideo metadata (2,500 positive response samples and 2,500 negative silence samples). Negative samples undergo rigorous multi-dimensional feasibility filtering to eliminate ambiguous persistent visual cues, compelling the model to learn true intentional silence. The trigger is trained via standard binary cross-entropy:
$$\mathcal{L}_{tr} = -\left[y_t^* \log p_t(\text{Respond}) + (1 - y_t^*) \log p_t(\text{Wait})\right]$$
The module is optimized using AdamW with a learning rate of $3 \times 10^{-4}$ and batch size of 32 across 8 $\times$ NVIDIA H100 GPUs.

## Key Experimental Results

### Main Results
Evaluation was conducted on the proposed SOVBench (featuring continuous comprehension SOVBench-O across Real-Time, Recall, and Proactive paradigms, and operational triggering benchmark SOVBench-T), as well as StreamingBench and OVO-Bench. In SOVBench, offline models consumed 1 FPS inputs (spanning hundreds of frames), whereas StreamOV operated under a strict streaming budget of 64 frames.

| Model | Audio Input | Frame Budget | SOVBench-O (Real-Time) | SOVBench-O (Recall) | SOVBench-O (Proactive) | SOVBench-O (Avg.) | SOVBench-T (F1) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | ✗ | 1 fps (offline) | 59.7% | 60.8% | 36.0% | 46.8% | - |
| Qwen2.5-Omni-7B | ✓ | 1 fps (offline) | 78.4% | 75.3% | 52.1% | 63.9% | - |
| Qwen3-VL-30B-A3B | ✗ | 1 fps (offline) | 69.5% | 67.0% | 42.3% | 54.5% | - |
| Qwen3-Omni-30B-A3B | ✓ | 1 fps (offline) | 85.3% | 77.3% | 64.8% | 73.7% | - |
| ROMA-7B | ✓ | 1 fps (online) | 78.0% | 73.2% | 46.3% | 60.4% | 52.2 |
| **StreamOV (Ours)** | ✓ | **64 frames (online)** | **86.9%** | **73.2%** | **78.6%** | **81.6%** | **90.5** |
| *Gemini 2.5 Flash* | ✓ | Offline Proprietary | 87.0% | 80.4% | 66.8% | 75.6% | - |
| *Gemini 3.0 Flash* | ✓ | Offline Proprietary | 89.5% | 87.6% | 82.6% | 85.6% | - |

When prior conversational dialogue turns are included, StreamOV's average accuracy increases to **83.8%** (Real-Time 86.7%, Recall 80.4%, Proactive 82.1%), consistently outperforming the unconstrained offline baseline Qwen3-Omni-30B (79.9%). On StreamingBench, StreamOV achieves 68.6% on the Audio-Visual QA subset (+7.6% over Qwen3-Omni and +22.5% over online SOTA ROMA-7B) and 86.2% on the Visual-Only QA subset (+8.3% over Qwen3-Omni).

### Ablation Study
The contribution of each core component (Query-Aware semantics, Query-Agnostic dynamics, and Long-Term memory) was ablated on the SOVBench-O benchmark:

| Configuration | Query-Aware (Q-Aw) | Query-Agnostic (Q-Ag) | Long-Term Memory (L-Mem) | Average Accuracy (%) | Gain |
|---|---|---|---|---|---|
| Baseline Model | ✗ | ✗ | ✗ | 73.7% | Ref |
| Q-Aware Only | ✓ | ✗ | ✗ | 80.0% | +6.3% |
| Q-Agnostic Only | ✗ | ✓ | ✗ | 78.0% | +4.3% |
| Dual-Perspective Routing | ✓ | ✓ | ✗ | 80.4% | +6.7% |
| **StreamOV Full Model** | ✓ | ✓ | ✓ | **81.6%** | **+7.9%** |

In the trigger design ablation (Table 6), using solely the prefilling hidden state $h_{t,0}$ (Hidden Num = 1) yields an F1 score of 90.5 (Precision-1 86.1, Recall-1 98.3, Precision-0 97.8, Recall-0 82.1). Adding the first auto-regressive step $h_{t,1}$ (Hidden Num = 2) provides only a negligible +0.2 F1 improvement (90.7) while incurring significant decoding computational overhead, confirming $h_{t,0}$ as the optimal efficiency-accuracy trade-off.

### Key Findings
- **Long-term memory is decisive for proactive reasoning**: Detailed ablation demonstrates that query-aware scoring primarily enhances immediate perception (Real-Time accuracy climbs to 88.57%), while long-term memory governs historical recall and proactive multi-turn interactions (reaching 77.86% on Proactive tasks).
- **Prefix hidden states capture high-purity intent**: Training the trigger head on top of the MLLM's internal representation boosts triggering F1 from 81.4 (Qwen3-Omni baseline) to 90.5, achieving 97.8% precision on negative samples, effectively suppressing conversational hallucinations and premature interruptions.
- **Compact budgeted memory outperforms brute-force offline context**: Operating under a strict 64-frame limit, StreamOV's 81.6% accuracy surpasses the offline baseline (73.7%) utilizing unconstrained 1 FPS full-video frames, demonstrating that structured evidence routing removes noisy distractors.

## Highlights & Insights
- **MLLM-as-a-Trigger Paradigm**: By repurposing internal cognitive representations rather than generating explicit control tokens or training external routing networks, StreamOV achieves proactive decision-making at zero autoregressive cost, preserving the underlying language model distribution.
- **Decoupled Audio-Visual Evidence Routing**: Incorporating physical energy gating into semantic relevance filters out acoustic noise and cleanly disentangles visual-only, audio-only, and synchronized cues.
- **Unified Scale via Rank Normalization**: Using temporal rank normalization within sliding windows eliminates scale discrepancies across different sensors, enabling seamless global dynamic memory competition.

## Limitations & Future Work
- **Degradation under extreme feature sparsity**: As noted in Appendix J, when both visual and acoustic signals are exceptionally faint or masked by overwhelming noise, the trigger may suffer from false alarms due to the perceptual limits of the base MLLM.
- **Heuristic memory eviction rules**: The current memory management relies on hand-crafted scoring formulas; exploring agentic memory policies that dynamically plan storage and retrieval based on conversational goals remains an open frontier.
- **Binary trigger granularity**: The decision space is restricted to Respond vs. Wait; expanding this to active clarification, delayed confirmation, or sensor repointing would enrich interactive capabilities.

## Related Work & Insights
- **vs. VideoLLM-online / StreamMind**: Earlier streaming models inject `<silence>` tokens into the vocabulary, altering the generation distribution and expending decoding steps; StreamOV probes prefilling hidden states with a lightweight MLP head, achieving instant zero-decoding decisions.
- **vs. Dispider / StreamReady**: These frameworks employ small external routers that lack deep audio-visual reasoning; StreamOV directly inherits the 30B backbone's internal cognition, increasing trigger F1 significantly.
- **vs. ROMA**: ROMA is a concurrent online assistant that lacks long-short term memory balance and intentional silence evaluation; StreamOV outperforms ROMA by 22.5% on StreamingBench Audio-Visual QA.

## Rating
- Novelty: ⭐⭐⭐⭐☆ (Pioneering MLLM-as-a-trigger and dual-perspective evidence decoupling for streaming omni-video.)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Introduces SOVBench-O/T, comprehensive cross-benchmark validation on StreamingBench, OVO-Bench, Video-MME, and deep ablations.)
- Writing Quality: ⭐⭐⭐⭐⭐ (Exemplary clarity, rigorous mathematical formulations, and seamless narrative motivation.)
- Value: ⭐⭐⭐⭐⭐ (Provides an efficient, practical blueprint for streaming multimodal assistants, AR smart glasses, and interactive robotics.)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] FreshMem: Brain-Inspired Frequency-Space Hybrid Memory for Streaming Video Understanding](https://en.papernotes.org/NeurIPS2026/video_understanding/freshmem_brain_inspired_frequency_space_hybrid_memory_for_streaming_video_unders/)
- [\[CVPR 2026\] Color When It Counts: Grayscale-Guided Online Triggering for Always-On Streaming Video Sensing](../../CVPR2026/video_understanding/color_when_it_counts_grayscale-guided_online_triggering_for_always-on_streaming_.md)
- [\[NeurIPS 2026\] Harnessing Streaming Video in the Wild](harnessing_streaming_video_in_the_wild.md)
- [\[ICLR 2026\] QueryStream: Advancing Streaming Video Understanding with Query-Aware Pruning and Proactive Response](../../ICLR2026/video_understanding/querystream_advancing_streaming_video_understanding_with_query-aware_pruning_and.md)
- [\[NeurIPS 2026\] EgoStream: A Diagnostic Benchmark for Streaming Episodic Memory in Egocentric Vision](egostream_a_diagnostic_benchmark_for_streaming_episodic_memory_in_egocentric_vis.md)

</div>

<!-- RELATED:END -->

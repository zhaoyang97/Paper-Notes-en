---
title: >-
  [Paper Note] LongSpace: Exploring Long-Horizon Spatial Memory from Perception to Recall in Video
description: >-
  [EMNLP 2026][Video Understanding][Spatial Memory] Addressing the dilution of sparse spatial evidence in long videos, this paper introduces the LongSpace framework and LongSpace-Bench (covering seconds to hours of indoor tours), combining 3D geometry perception and hierarchical KV memory for efficient spatial reasoning and recall.
tags:
  - EMNLP 2026
  - Video Understanding
  - Spatial Memory
  - 3D Geometry
  - Long Video Understanding
date: 2026-11-08
content_hash: 1ffd619182441597
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/video_understanding/longspace_exploring_long_horizon_spatial_memory_from_perception_to_recall_in_vid/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/video_understanding/longspace_exploring_long_horizon_spatial_memory_from_perception_to_recall_in_vid/) for clean math rendering, diagrams, and cross-venue search.

# LongSpace: Exploring Long-Horizon Spatial Memory from Perception to Recall in Video

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.227/)  
**Area**: Video Understanding  
**Keywords**: spatial memory, long video understanding, 3D geometric prior, hierarchical KV memory, spatial reasoning  
**Web**: [https://en.papernotes.org/EMNLP2026/video_understanding/longspace_exploring_long_horizon_spatial_memory_from_perception_to_recall_in_vid/](https://en.papernotes.org/EMNLP2026/video_understanding/longspace_exploring_long_horizon_spatial_memory_from_perception_to_recall_in_vid/)  

## TL;DR
To tackle the challenge of sparse, scattered spatial cues being diluted by redundant visual tokens in long videos, this paper proposes LongSpace—a unified framework combining 3D Spatial Structure Perception (SSP) and Hierarchical KV Memory (HKM)—alongside LongSpace-Bench, a benchmark spanning seconds to hours of indoor room tours, setting strong state-of-the-art results in long-horizon spatial recall.

## Background & Motivation
Multimodal Large Language Models (MLLMs) have achieved rapid progress in static image and short-video understanding. However, extending these models to long-horizon real-world domains—such as embodied robotics, autonomous navigation, and intelligent assistance—demands an evolution from transient perception to persistent spatial memory. Unlike generic video understanding where narrative and temporal causality dominate, spatial evidence possesses structural persistence: 3D topological room layouts, relative object orientations, camera navigation paths, and state transitions are scattered across distant video segments and frequently vanish from the current visual field.

Current paradigms typically rely on brute-force context window scaling or global uniform frame sampling. Merely expanding context length introduces massive sequences of redundant 2D visual tokens that dilute critical, sparse spatial anchors and skyrocket computational costs; uniform downsampling, conversely, easily drops transient geometric transitions such as doorway traversals or state alterations. Existing spatial benchmarks (such as VSI-Bench, STI-Bench, and MMSI-Video-Bench) feature short video clips averaging between 36 seconds and 1.6 minutes, failing to capture the retention, organization, and query-guided retrieval of spatial memory over prolonged horizons.

To overcome the twin barriers of inaccurate 2D geometric reasoning and unbounded memory growth across extended durations, the core idea is to **decouple long-horizon spatial reasoning into early-stage 3D geometry injection and role-conditioned hierarchical KV memory organization with question-guided retrieval, infusing 3D structural priors into early decoder layers via dual-branch residual modulation and distilling chunked observations into bounded sensory, working, and long-term memory banks for low-overhead question recall.**

## Method

### Overall Architecture
The LongSpace framework consists of two complementary components: **Spatial Structure Perception (SSP)**, which enriches visual tokens with explicit 3D geometry, and **Hierarchical KV Memory (HKM)**, which retains and compresses cross-segment evidence under fixed budgets. LongSpace processes an input video as a temporal sequence of chunks (1 fps, 32 frames per chunk with a 4-frame overlap).

Within the Transformer decoder, the first 8 layers are designated as sensory layers that receive 3D spatial priors from a frozen $\pi_3$ geometry encoder, updating the visual hidden states via low-rank modulation and depthwise structural residuals. Across all 36 decoder layers, attention states are categorized into sensory layers (layers 1–8), working layers (layers 9–24), and long-memory layers (layers 25–36). Each category applies role-conditioned scoring (salience, state change, temporal coverage, and recency) to compress and update an offline KV memory bank. During inference, a user question guides sparse top-k and coarse-to-fine retrieval across memory layers, injecting the retrieved states as a frozen prefix to attend alongside the autoregressive cache.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long Video Input<br/>1 fps / 32 frames per chunk (4-frame overlap)"] --> B["3D Geometry & 2D Visual Encoding<br/>Frozen π3 encoder + 2D visual encoder"]
    B --> C["Spatial Structure Perception (SSP)<br/>Low-rank modulation + structural residual branches"]
    C --> D["Hierarchical KV Memory Writing (HKM)<br/>Sensory / Working / Long memory routing & compression"]
    D --> E["Question-Guided Memory Retrieval<br/>Sensory/working top-k + long-memory coarse-to-fine read"]
    E --> F["Frozen Prefix Attention Decoding<br/>Concatenate memory prefix KV + autoregressive generation"]
```

### Key Designs

**1. Spatial Structure Perception (SSP): Bounded Dual-Branch 3D Geometric Injection in Early Decoder Layers**
Standard vision-language backbones rely on 2D visual tokens that lack explicit 3D inductive biases such as depth, camera orientation, and spatial layout; naively appending 3D tokens directly into input embeddings risks disrupting the language foundation's semantic space. SSP extracts 3D spatial features using a frozen $\pi_3$ encoder and aligns them to match the number of visual tokens $n_v$ via pooling and projection:
$$G = \text{Align}(\psi_\theta(\Phi_{3d}(X)), n_v)$$
Instead of a single-step input merge, SSP preserves $G$ as an independent stream penetrating the first 8 decoder layers. At each early layer, SSP applies a visual mask so that only visual token positions are updated. It concatenates visual hidden states $H_\Omega^l$ with $G$ and predicts token-wise scale $\gamma^l$, shift $\beta^l$, and a sigmoid gate $\alpha^l$ through a low-rank bottleneck:
$$\tilde{H}_\Omega^l = \alpha^l \odot (\gamma^l \odot H_\Omega^l + \beta^l)$$
In parallel, a depthwise and pointwise convolutional branch extracts structural residuals from pooled geometry features, yielding a bounded additive update $H_\Omega^l \leftarrow H_\Omega^l + \Delta^l(H_\Omega^l, G)$. Restricting this update strictly to visual tokens allows subsequent self-attention layers to propagate spatial structure to text representations naturally without degrading linguistic capability.

**2. Hierarchical KV Memory (HKM): Multi-Level Role Routing and Budget-Constrained Compression**
Retaining all visual KV caches across hour-long videos causes memory consumption to scale linearly with duration, while a flat compression policy fails to balance high-frequency local details against macro-level room topologies. LongSpace divides the 36-layer decoder into three distinct memory roles based on layer abstraction depth:
- **Sensory Memory (layers 1–8)**: Dedicated to preserving fine-grained spatial cues, object visibility, and prompt geometry. Bank capacity is capped at 512 entries, with a read budget of 256.
- **Working Memory (layers 9–24)**: Serves as an intra-chunk workspace tracking local pairwise spatial relations, viewpoint changes, and recent updates. Bank capacity is capped at 1024 entries, with a read budget of 512.
- **Long Memory (layers 25–36)**: Distills cross-chunk room transitions, stable temporal anchors, and global layout summaries. Bank capacity is capped at 1536 entries, with a read budget of 768, and at most 64 entries are contributed per video chunk.

Memory entries are scored via a unified four-dimensional normalized evaluation metric:
$$s_i^{\rho(l)} = w_{\rho(l)}^T [\hat{\sigma}_i, \hat{\delta}_i, \hat{\kappa}_i, \hat{r}_i]$$
where $\hat{\sigma}_i$ reflects feature norm salience, $\hat{\delta}_i$ measures adjacent feature state changes, $\hat{\kappa}_i$ evaluates temporal coverage, and $\hat{r}_i$ indicates temporal recency. Each role uses tailored weights: sensory memory prioritizes recency and salience (weights 0.45 and 0.35); working memory balances all factors (0.35, 0.30, 0.20, 0.15); and long memory relies heavily on temporal coverage and state changes (0.45 and 0.30) to anchor global room layouts. Position indices are strictly retained during budget compression to preserve original temporal ordering.

**3. Question-Guided Dual-Stage Retrieval and Prefix Decoding: Training-Free Reusable Memory**
Once all video chunks are processed, the hierarchical memory bank is materialized. Given a downstream spatial query $q$, LongSpace encodes it into a query vector $e_q$. For sensory and working layers, it executes a sparse top-k read based on joint semantic relevance and entry importance scores. For long-memory layers, it employs a **coarse-to-fine two-stage retrieval**: $e_q$ is first matched against segment-level summaries and spatial prototypes to identify relevant chunks, after which compact KV entries are fetched.

The retrieved KV states $(K_{\text{mem}}^l, V_{\text{mem}}^l)$ are injected into the decoder as a frozen prefix prepended to the autoregressive cache:
$$\text{Attention}(Q, [K_{\text{mem}}^l; K_{\text{Cache}}^l], [V_{\text{mem}}^l; V_{\text{Cache}}^l])$$
This mechanism leaves the attention operator and pre-trained weights unmodified, introducing zero auxiliary fine-tuning objectives. Crucially, memory construction is fully decoupled from question answering: an hour-long video is encoded into memory exactly once, and multiple subsequent spatial queries can be answered rapidly by querying the pre-built memory bank.

### A Worked Example
Consider an extended indoor walkthrough video (40 minutes across entryway, kitchen, living room, basement, primary suite, and second-floor bedrooms). A user asks a complex trajectory recall question: "After leaving the master bedroom suite, what is the sequence of distinct areas the camera passes through before reaching the second floor?"
1. **Chunk Processing & SSP Injection**: The video is streamed in 32-frame chunks. As the camera traverses doorways and corridors, $\pi_3$ geometric features are injected into layers 1–8, resolving doorway types, opening transitions, and hallway orientations.
2. **Hierarchical Memory Archival**:
    - Immediate hallway frames are captured in sensory memory due to high recency and salience;
    - As the camera navigates the transition from the primary suite, working memory binds the local layout connecting the laundry hallway, kitchen, and foyer;
    - 30 minutes later, when the camera reaches the second floor, long memory retains the global sequence anchors ("master bedroom → laundry hallway → kitchen → main hallway → stairs") driven by high coverage ($\hat{\kappa}_i$) and state-change ($\hat{\delta}_i$) scores.
3. **Retrieval & Answer Generation**:
    - The question embedding $e_q$ performs coarse long-memory retrieval, isolating the 3 chunks covering the transition from the suite to the stairs;
    - Fine-grained working memory retrieves the exact navigational order entries;
    - The decoder directly outputs the correct route sequence ("laundry room hallway, the kitchen, and the main hallway") without ever needing to re-attend to all 2,400 raw frames.

### Loss & Training
LongSpace is built upon Qwen3-VL-8B-Instruct, incorporating a frozen $\pi_3$ geometry encoder with patch size 14. SSP modules are inserted exclusively into the first 8 decoder layers. Training data combines VSI-590K (video spatial instructions), VLM-3R (monocular 3D reconstruction and reasoning), and SPAR-234K (sampled from SPAR-7M), totaling ~1.18M spatial instruction tuning samples.
The language backbone, SSP module, multimodal projector, and language head are jointly optimized for 1 epoch with a global batch size of 64 using AdamW. The learning rate is set to $1 \times 10^{-5}$ with a cosine schedule and a 0.03 warmup ratio. Video training samples are capped at 32 frames. All training runs were conducted on 8 NVIDIA A100 80GB GPUs.

## Key Experimental Results

### Main Results
LongSpace was evaluated on **LongSpace-Bench** (445 room-tour videos, 159 hours, 4,073 QA pairs) against proprietary frontiers, general open-source MLLMs, and spatial-centric baselines, as well as on the standard **VSI-Bench**.

| Model | Size | Scene Percep. (Obj./Scn./Cons.) | Spatial Rel. (Rel.Dist./Rel.Ori.) | Spatial Memory (App.Ord./St.Chg./Ego./Rt.Plan/Rt.Rec.) | LongSpace-Bench Overall |
|---|---|---|---|---|---|
| GPT-5 | - | 38.7 / 49.0 / 52.0 | 46.8 / 39.5 | 41.4 / 41.1 / 43.7 / 47.1 / 41.4 | 43.5 |
| Gemini-3-Pro | - | 20.3 / 64.0 / 59.2 | 49.9 / 43.6 | 37.2 / 34.7 / 50.8 / 58.7 / 48.0 | 45.3 |
| LongVA-7B | 7B | 14.5 / 46.0 / 42.1 | 40.1 / 30.2 | 28.8 / 35.4 / 29.9 / 43.0 / 31.0 | 32.7 |
| LLaVA-OneVision-1.5-8B | 8B | 22.3 / 48.8 / 44.2 | 40.1 / 31.6 | 36.8 / 32.3 / 34.4 / 49.5 / 39.5 | 37.0 |
| Qwen2.5-VL-72B | 72B | 33.1 / 59.7 / 57.3 | 44.7 / 46.7 | 42.8 / 44.2 / 45.4 / 50.2 / 46.7 | 44.2 |
| Qwen3-VL-8B | 8B | 31.5 / 46.3 / 38.6 | 27.1 / 28.9 | 30.5 / 28.4 / 26.4 / 46.4 / 31.6 | 32.9 |
| Qwen3-VL-32B | 32B | 36.5 / 55.0 / 54.5 | 43.4 / 37.8 | 41.2 / 42.1 / 39.0 / 48.5 / 44.8 | 46.5 |
| Cambrian-S-7B | 7B | 43.4 / 48.5 / 43.9 | 40.8 / 39.7 | 31.7 / 42.1 / 41.6 / 47.1 / 33.0 | 40.5 |
| VLM-3R-7B | 7B | 37.1 / 42.8 / 45.3 | 42.0 / 36.7 | 38.6 / 42.7 / 40.9 / 41.6 / 39.1 | 40.2 |
| **LongSpace-9B (Ours)** | **9B** | **38.6 / 61.0 / 58.6** | **45.0 / 46.7** | **52.5 / 44.9 / 45.6 / 50.9 / 51.8** | **49.2** |

Performance on the standard short/multi-view spatial benchmark **VSI-Bench**:

| Model | Category | Obj.Count | Abs.Dist. | Obj.Size | Room Size | Rel.Dist. | Rel.Dir. | Route Plan | Appr.Order | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| GPT-5 | Proprietary | 53.3 | 34.4 | 73.3 | 47.5 | 63.7 | 48.6 | 50.2 | 68.9 | 55.0 |
| Gemini-3-Pro | Proprietary | 49.0 | 42.8 | 71.5 | 41.8 | 56.6 | 57.5 | 61.9 | 60.0 | 56.0 |
| Qwen3-VL-8B | Open-source | 67.5 | 47.0 | 76.3 | 61.9 | 58.0 | 50.9 | 35.0 | 66.3 | 57.9 |
| Cambrian-S-7B | Spatial-centric | 68.2 | 45.8 | 72.5 | 67.6 | 66.8 | 69.6 | 39.2 | 73.8 | 62.9 |
| VLM-3R-7B | Spatial-centric | 70.2 | 49.4 | 69.2 | 67.1 | 65.4 | 80.5 | 45.4 | 40.1 | 60.9 |
| **LongSpace-9B (Ours)** | **Spatial-centric** | **73.8** | **57.6** | **77.4** | **74.4** | **72.4** | **84.3** | **47.4** | **78.8** | **70.8** |

### Ablation Study

**1. Effect of the Number of Geometry-Injection Layers (VSI-Bench / CV-Bench / SPAR-Bench)**

| Number of Layers | VSI-Bench | CV-Bench | SPAR-Bench | Avg. |
|---|---|---|---|---|
| 6 Layers | 63.6 | 86.5 | 65.5 | 71.9 |
| **8 Layers (Default)** | **65.0** | **86.8** | 65.3 | **72.4** |
| 12 Layers | 65.0 | 86.4 | 65.4 | 72.3 |
| 24 Layers | 61.3 | 85.2 | **67.3** | 71.3 |
| 36 Layers (All) | 64.9 | 86.1 | 65.3 | 72.1 |

**2. Component-wise Ablation of Layer-Aware Memory and Role Design (LongSpace-Bench)**

| Configuration | Scene Perception | Spatial Relation | Spatial Memory | Overall | Note |
|---|---|---|---|---|---|
| **Layer-aware HKM (Full)** | **50.9** | **46.0** | **49.5** | **49.2** | Full hierarchical role routing |
| Layer-agnostic | 38.5 | 42.7 | 43.1 | 41.8 | -7.4 drop without role specialization |
| Read cap. ×0.5 | 36.7 | 35.7 | 35.6 | 35.9 | Insufficient retrieved items causes severe degradation |
| Bank cap. ×0.5 | 37.0 | 35.4 | 35.2 | 35.8 | Halving storage prunes crucial early anchors |
| w/o working role | 36.0 | 36.5 | 35.4 | 35.8 | Breaks local intra-chunk spatial tracking |
| w/o long role | 34.5 | 35.9 | 34.6 | 34.8 | -14.4 drop due to lost global cross-chunk anchors |

### Key Findings
- **Unrivaled Gains in Long-Horizon Memory**: LongSpace-9B achieves an overall score of 49.2 on LongSpace-Bench, comfortably outperforming Gemini-3-Pro (45.3) and Qwen3-VL-32B (46.5). Gains are most pronounced in temporal memory retrieval tasks: Appearance Order hits 52.5 (+15.3 over Gemini-3-Pro's 37.2) and Route Recall reaches 51.8 (+3.8 over Gemini's 48.0).
- **Restrained Geometry Injection is Optimal**: Injecting 3D geometry into only the first 8 layers delivers the highest average score (72.4). Expanding injection across 24 or all 36 layers harms general visual-spatial reasoning (VSI-Bench drops from 65.0 to 61.3), verifying that isolating geometry to early layers prevents interference with deep cross-modal reasoning.
- **Constant Memory Footprint with Multiplied Input Frames**: Compared to the standard Uniform-32 baseline, LongSpace consumes 989.5 frames on average (a >30× frame increase) while per-query latency increases by only 28% (1.058s to 1.360s). Peak GPU memory actually drops slightly from 22.67 GiB to 22.05 GiB, demonstrating that bounded HKM scales effectively to hour-long visual sequences.

## Highlights & Insights
- **Dual-Branch Visual-Only Modulation**: Injecting 3D geometry exclusively into visual hidden states using low-rank scaling, shifting, and depthwise convolution preserves language instruction tuning while imparting strong spatial inductive bias.
- **Cognitively-Inspired Multi-Tier Memory Roles**: Mapping Transformer layers to sensory, working, and long-term memory banks mirrors human spatial navigation, allocating distinct storage budgets and read priorities to maintain long-range spatial fidelity.
- **Decoupled One-Time Encoding for Arbitrary QA**: Video memory is constructed and stored once, enabling arbitrary downstream queries to retrieve relevant spatial evidence in milliseconds without re-encoding the video.

## Limitations & Future Work
- **Indoor Real Estate Bias**: LongSpace-Bench is primarily derived from indoor room tours; evaluation in complex outdoor driving environments or dynamic scenes with extreme weather remains unaddressed.
- **Passive Video vs. Active Exploration**: The framework operates on pre-recorded passive video streams. Active embodied navigation requiring real-time action decisions, obstacle avoidance, and dynamic camera steering is not yet supported.
- **Future Directions**: Integrating LongSpace's hierarchical KV memory as a topological semantic memory substrate for embodied agent policies.

## Related Work & Insights
- **vs Cambrian-S / VLM-3R**: While Cambrian-S and VLM-3R enhance local 3D perception via point clouds or instruction-aligned reconstruction, they are fundamentally bounded by context window limits over long videos. LongSpace combines local 3D perception with scalable hierarchical KV memory to excel over both short and hour-long horizons.
- **vs 3D-Mem / 3DLLM-Mem**: Traditional embodied memory systems rely on heavy 3D voxelization or explicit spatial scene graphs that are computationally demanding and difficult to integrate natively into LLMs. LongSpace maintains native KV states directly within Transformer decoder layers, offering a reconstruction-free, end-to-end memory pipeline.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces the first dedicated long-horizon spatial memory benchmark alongside a decoupled 3D-perception and hierarchical KV memory architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 445 videos and 4,073 QA pairs, comparing proprietary models (GPT-5, Gemini-3-Pro) and open-source models with extensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative flow, well-structured mathematical formulations, and tightly aligned diagrams and tables.
- Value: ⭐⭐⭐⭐⭐ Provides a highly practical, memory-efficient blueprint for long-video spatial reasoning in multimodal foundation models and embodied AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] VideoSeek: Long-Horizon Video Agent with Tool-Guided Seeking](../../CVPR2026/video_understanding/videoseek_long-horizon_video_agent_with_tool-guided_seeking.md)

</div>

<!-- RELATED:END -->

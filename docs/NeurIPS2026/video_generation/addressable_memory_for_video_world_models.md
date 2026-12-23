---
title: >-
  [Paper Note] Addressable Memory for Video World Models
description: >-
  [NeurIPS 2026][Video Generation][Video World Models] A training-free KV cache memory framework assigning in-distribution virtual RoPE positions to addressable summary slots and compressing canonical keys for long-horizon visual persistence.
tags:
  - Video Generation
  - Video Generation
  - Video World Models
  - KV Cache Compression
  - Rotary Position Embedding
date: 2026-10-29
content_hash: e24028f0dc32dbba
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/addressable_memory_for_video_world_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/addressable_memory_for_video_world_models/) for clean math rendering, diagrams, and cross-venue search.

# Addressable Memory for Video World Models

**Conference**: NeurIPS 2026  
**arXiv**: [2608.07408](https://arxiv.org/abs/2608.07408)  
**Paper**: [https://arxiv.org/abs/2608.07408](https://arxiv.org/abs/2608.07408)  
**Code**: [https://research.nvidia.com/labs/sil/projects/WorldTrace/](https://research.nvidia.com/labs/sil/projects/WorldTrace/)  
**Area**: Video Generation  
**Keywords**: Video World Models, KV Cache Compression, Rotary Position Embedding, Visual Persistence, Episodic Recall  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/addressable_memory_for_video_world_models/](https://en.papernotes.org/NeurIPS2026/video_generation/addressable_memory_for_video_world_models/)  

## TL;DR
Addressing the dual failure modes of out-of-distribution temporal RoPE offsets and phase cancellation during cache compression in autoregressive video world models, this paper introduces WorldTrace, a training-free memory framework that maintains long-horizon visual persistence and episodic recall under a bounded cache budget by assigning in-distribution virtual positions to summary slots and manipulating keys in canonical space.

## Background & Motivation
A central goal of interactive video world models is visual persistence: when an exploring agent navigates through an open virtual world and eventually returns to a previously visited location, the model must faithfully recreate the original appearance rather than fabricating plausible yet inconsistent hallucinations. Modern autoregressive video world models pursue this vision by generating scenes chunk-by-chunk while attending over a Key-Value (KV) cache of past context. However, maintaining an unbounded KV cache incurs linearly growing memory and computational footprints, rendering cache compression into a bounded window matching the training context length practically essential.

In practice, visual persistence degrades rapidly once generation extends beyond the training horizon. This paper uncovers that the core bottleneck is not merely whether past visual information is physically retained in the cache, but whether it remains *addressable* and *how* it is compressed. Autoregressive video backbones rely on temporal Rotary Position Embeddings (RoPE). Once generation rollouts exceed the training context length $\Delta t_{\mathrm{train}}$, query-key relative offsets $\delta_{q,k}$ fall outside the distribution seen during training; high-frequency components undergo severe phase wrapping into positional noise, causing attention retrieval to fail. Concurrently, naively compressing historical keys in the RoPE-rotated feature space causes vectors from disparate timestamps to cancel each other out, destroying the critical low-frequency signals that summaries are intended to convey.

Existing methods tackle either position re-indexing or token compression in isolation. Truncating offsets via block-relative re-indexing forces all compressed summary slots to collapse onto the same boundary position, rendering them mutually indistinguishable, while dual-rate smoothing or token merging in rotated space remains corrupted by phase cancellation. Addressable slots are useless if compression destroys their signals, and informative summaries cannot help if queries cannot attend to them. **Core idea: introduce WorldTrace, a training-free memory framework that partitions the KV cache into a recent verbatim window and addressable summary slots, assigns each summary slot a distinct in-distribution virtual RoPE position via slot-rank indexing, and operates in canonical (unrotated) space to enable both smooth field-level temporal coherence (WorldTrace-Field) and lossless episodic scene recall (WorldTrace-Landmark).**

## Method

### Overall Architecture
WorldTrace is a completely training-free inference-time cache management system that maintains the KV cache strictly within the pre-trained local attention window $L_{\mathrm{attn}}$ without modifying model parameters or introducing external memory retrieval banks. The local cache is partitioned into two dedicated segments: a recent window $\mathcal{R}$ consisting of $N_r$ verbatim latent frames, and a summary cache $\mathcal{S}$ consisting of $N_s$ slots allocated for compressed historical representations, satisfying $N_s + N_r = L_{\mathrm{attn}}$.

As autoregressive generation proceeds and new chunks push older frames out of the recent window, evicted keys are transformed into canonical space by inverting their temporal RoPE rotations. Depending on whether the generation task requires smooth temporal continuity or sparse episodic recall, WorldTrace deploys two complementary memory writers: WorldTrace-Field groups historical frames into temporal buckets and averages their canonical keys to capture coarse temporal dynamics; WorldTrace-Landmark monitors cosine distances between consecutive canonical keys to detect scene-entry transitions and freezes verbatim landmark keys. Finally, during attention score calculation, each summary slot is dynamically rotated to a designated virtual position determined solely by its slot rank, ensuring that all historical summary tokens remain individually addressable and strictly in-distribution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Query Frame and Generated Latent Chunks"] --> B["Cache Partitioning Mechanism<br/>Recent Window R and Summary Cache S"]
    B --> C["Canonical Space Un-rotation<br/>Strip Source RoPE Phase via Inverse Rotation"]
    C --> D{"Memory Writer Selection"}
    D -->|Smooth Continuous Dynamics| E["Canonical Key Field Averaging<br/>WorldTrace-Field Uniform Grouping"]
    D -->|Scene Transition Spikes| F["Frozen Landmark Key Storage<br/>WorldTrace-Landmark Transition Capture"]
    E --> G["Slot-Rank Virtual Position Assignment<br/>Inject In-Distribution Virtual Timestamps"]
    F --> G
    G --> H["Addressable Attention and Visually Persistent Generation"]
```

### Key Designs

**1. Slot-Rank Virtual Position Assignment: Resolving Out-of-Distribution Offsets and Slot Collapse**

This design directly resolves the addressability failure where temporal RoPE offsets between the current query and distant historical tokens exceed the maximum training horizon $\Delta t_{\mathrm{train}}$, degrading attention into positional noise. While prior block-relative re-indexing caps offsets at $\Delta t_{\mathrm{train}}$, it causes all compressed summary slots spanning history beyond the training boundary to collapse onto the exact same virtual position, stripping attention of any ability to discriminate between distinct historical slots.

WorldTrace establishes a virtual position assignment scheme anchored strictly to slot rank. For a query at absolute timestamp $q$ attending over an attention window of length $L_{\mathrm{attn}} = \Delta t_{\mathrm{train}} + 1$ with $N_s$ summary slots, the virtual position assigned to slot $s \in \{0, \dots, N_s - 1\}$ (where $s=0$ denotes the oldest slot) is formulated as:
$$t_s^v = q - (L_{\mathrm{attn}} - 1 - s)$$
By construction, every assigned virtual position satisfies $t_s^v \in [q - \Delta t_{\mathrm{train}}, q - N_r]$ at any arbitrary rollout horizon $N$. The relative offset $(L_{\mathrm{attn}} - 1 - s)$ depends exclusively on the slot's physical index $s$ rather than the absolute generation step count $N$. Consequently, summary slots remain permanently bounded within the model's trained distribution while retaining mutually distinct, linearly ordered positional identities that the attention mechanism can reliably address.

**2. Canonical Key Field Averaging: Eliminating Phase Cancellation for Temporal Coherence**

This design targets the corruption of compressed summaries when historical keys are averaged in the RoPE-rotated domain. When key vectors carrying disparate rotation angles $\theta_f t_m$ are summed directly, orthogonal or opposing phase orientations lead to destructive phase cancellation, disproportionately degrading low-frequency temporal information and nullifying the semantic representation of the summary.

WorldTrace-Field operates in the canonical (unrotated) feature space. Evicted frames outside the recent window are segmented into $N_s$ contiguous temporal groups, each containing $M \approx T / N_s$ frames. For each frequency pair $f$, keys are first un-rotated by multiplying by $R(-\theta_f t_m)$ to extract their canonical representations $K_m^f$, averaged across the $M$ source frames within the group, and subsequently rotated to the target virtual position $t^v$ prior to attention:
$$K_{\mathrm{field}}^f(t^v) = R(\theta_f t^v) \frac{1}{M} \sum_{m=1}^M R(-\theta_f t_m) K_{t_m}^f$$
This operator satisfies the Mean Attention Preservation property: the inner product between any query and the compressed key $K_{\mathrm{field}}^f(t^v)$ exactly reproduces the arithmetic mean of the attention scores that the $M$ source keys would individually produce if each were relocated to the virtual position $t^v$, completely preventing phase cancellation and attention score attenuation.

**3. Frozen Landmark Key Storage: Lossless Episodic Scene Recall**

This design tackles the failure of averaged summaries during episodic scene revisits. While field averaging suits smooth, continuous trajectory evolutions where attention spreads broadly, returning to a previously visited scene demands precise retrieval of verbatim appearance details from that specific entry event. Furthermore, repeatedly un-rotating and re-rotating cached keys across sequential autoregressive shifts accumulates catastrophic floating-point rounding errors under bfloat16 numerical precision.

WorldTrace-Landmark introduces scene-entry detection coupled with frozen canonical storage. The system tracks the cosine distance between consecutive canonical keys; whenever this metric exceeds a calibrated threshold $\tau$, a scene-entry event is flagged. The canonical key of the identified landmark frame $R(-\theta_f t_{\ell^*}) K_{t_{\ell^*}}^f$ is copied into the summary cache and frozen, avoiding repeated numerical transformations. When attention is evaluated at step $q$, a single fresh rotation maps the frozen key to its assigned slot-rank position:
$$K_{\mathrm{land}}^f(t_s^v) = R(\theta_f t_s^v) R(-\theta_f t_{\ell^*}) K_{t_{\ell^*}}^f$$
When more than $N_s$ landmarks are detected over prolonged rollouts, the oldest landmark is evicted in a first-in-first-out manner. By preserving verbatim historical snapshots without numerical drift, WorldTrace-Landmark provides sharp, non-decaying visual anchors for long-horizon loops.

### A Worked Example
Consider an interactive navigation rollout executing an $A \to B \to A$ loop under cache budget $L_{\mathrm{attn}}=6$ ($N_s=4$ summary slots, $N_r=2$ recent slots, 3 latent frames per chunk):
1. **Initial Visit (Scene A)**: At chunk $n=1$, the agent observes scene A. The canonical key cosine distance spikes past threshold $\tau$, prompting the system to store and freeze the canonical key of scene A into summary slot $\mathcal{S}[0]$.
2. **Extended Detour (Exploring B)**: Over chunks $n=2$ to $n=15$, the agent wanders through novel territory B. The recent window $\mathcal{R}$ updates with current local frames. Due to slot-rank indexing, slot $\mathcal{S}[0]$ is consistently assigned virtual position $t_0^v = q - 5$, remaining strictly within the trained RoPE boundary despite 15 elapsed chunks.
3. **Closed-Loop Return (Revisiting A)**: At chunk $n=16$, the agent maneuvers back to the coordinate of scene A. The current query attends to the cache; slot $\mathcal{S}[0]$, dynamically rotated to in-distribution offset $q-5$, exhibits strong query-key affinity with the query, successfully retrieving the frozen canonical features of scene A. The model faithfully reconstructs the initial architectural layout and textures, completely overcoming the structural collapse of sliding-window baselines.

## Key Experimental Results

### Main Results
Evaluation is conducted on Matrix-Game-2 (MG2-1.3B, distilled autoregressive video world model, 3D-RoPE, $\Delta t_{\mathrm{train}}=5$) and evaluated across long-horizon open-ended rollouts and LoopBench, a benchmark featuring controlled revisit topologies (ABA linear reversal, ABCA triangular detour, ABCDA square loop). Evaluation metrics include TempSSIM (SSIM between adjacent decoded frames, measuring temporal coherence) and Position-Aligned CLIP (PAC, cosine similarity between geometrically paired revisit and forward-leg frames, measuring episodic recall).

The main performance comparisons are summarized below:

| Task / Configuration | Metric | Sliding Window Baseline | WorldTrace (Ours) | Relative Gain / Note |
|---|---|---|---|---|
| Open Rollout $N=32$ chunks | TempSSIM (↑) | 0.571 | **0.613** (Field) | +7.4% temporal coherence |
| Open Rollout $N=48$ chunks | TempSSIM (↑) | 0.472 | **0.545** (Field) | +15.5% temporal coherence |
| Open Rollout $N=48$ chunks | Scene Drift (↓) | 0.0305 | **0.0295** (Field) | Lowest scene drift |
| LoopBench ABA ($N=16$) | PAC / TempSSIM | 0.723 / 0.761 | **0.864** / **0.786** (Landmark) | PAC gain +19.5% |
| LoopBench ABCA ($N=17$) | PAC / TempSSIM | 0.673 / 0.740 | **0.792** / **0.758** (Landmark) | PAC gain +17.7% |
| LoopBench ABCDA ($N=16$) | PAC / TempSSIM | 0.666 / 0.748 | **0.799** / **0.771** (Landmark) | PAC gain +20.0% |

### Ablation Study

**1. Position Assignment and Key Compression Space Ablation (ABA Protocol, Fixed Uniform Key Averaging)**

| Position Scheme | Key Compression Domain | TempSSIM ($N=8$) ↑ | TempSSIM ($N=16$) ↑ | TempSSIM ($N=48$) ↑ | PAC ($N=64$) ↑ |
|---|---|---|---|---|---|
| Block-relative | Naive (RoPE-rotated average) | 0.390 | 0.530 | - | 0.443 |
| Block-relative | Canonical (unrotated average) | 0.390 | 0.530 | 0.530 | 0.412 |
| Centroid-linear | Canonical (unrotated average) | 0.377 | 0.479 | 0.479 | - |
| **WorldTrace (Slot-Rank)** | **Canonical (unrotated average)** | **0.413** | **0.545** | **0.545** | **0.442** |

**2. Phase Cancellation: Naive vs. Canonical Key Averaging (LatentDiff Reconstruction Error, Lower is Better, $N=16$)**

| Summary Slots $N_s$ | Naive Averaging (LatentDiff ↓) | Canonical Averaging (LatentDiff ↓) | Relative Error Reduction |
|---|---|---|---|
| 1 | 0.257 | **0.224** | -12.8% |
| 2 | 0.261 | **0.257** | -1.5% |
| 4 | 0.312 | **0.233** | -25.3% |

### Key Findings
- **Addressability is the Binding Constraint**: With content compression held constant (canonical key averaging), using Block-relative positioning degrades performance to baseline sliding-window levels because distant slots collapse onto a single saturated index. Centroid-linear positioning varies with rollout length $N$, eventually sliding out-of-distribution. Only WorldTrace's horizon-independent slot-rank assignment preserves distinct addressability.
- **Canonical Averaging Overcomes Phase Cancellation**: In naive RoPE-space averaging, LatentDiff worsens from 0.257 to 0.312 as summary slots $N_s$ expand from 1 to 4 due to severe phase cancellation across wide temporal spreads. Conversely, canonical averaging prevents phase interference, driving LatentDiff down to 0.233 at $N_s=4$ (-25.3%).
- **Sustained Long-Horizon Episodic Recall**: Under an extended sweep out to $N=256$ chunks (several minutes of video), compression-only caches achieve PAC scores of only 0.4~0.6, while WorldTrace-Landmark maintains a PAC score of 0.989, proving that verbatim frozen keys are indispensable for non-smooth scene revisits.

## Highlights & Insights
- **Decoupling Addressability from Informativeness**: The paper diagnoses that long-horizon degradation in autoregressive world models stems from the failure of queries to address distant keys under out-of-distribution RoPE offsets, rather than a lack of physical cache storage.
- **Strictly Training-Free with Negligible Overhead**: By operating purely as an inference-time interceptor of KV cache read/write operations, WorldTrace incurs no gradient fine-tuning costs, requires zero additional GPU memory, and adds less than 5% wall-clock latency.
- **Unified Structured Sparse Attention Formulation**: It mathematically grounds memory compression as a low-rank non-negative matrix factorization (NMF) of full attention distributions, demonstrating that continuous field averaging and sparse landmark selection represent optimal dual solutions under distinct query distributions.

## Limitations & Future Work
- **Bound by Base Model Generation Capabilities**: As a cache-level intervention, WorldTrace cannot overcome fundamental flaws in the pre-trained backbone, such as single-frame motion blur, physics violations, or poor action conditioning.
- **Landmark Capacity Bottleneck and FIFO Eviction**: Under complex exploration paths visiting numerous waypoints, the fixed budget of $N_s$ landmark slots forces the eviction of older scenes via FIFO, precluding returns to early environments after many intermediate visits. Future work should integrate adaptive revisit prediction policies.
- **Heuristic Scene-Entry Trigger**: Relying strictly on canonical-key cosine distance thresholds may lead to false positives under fast camera rotations or missed detections in visually uniform corridors; incorporating explicit 3D camera pose and geometric SLAM priors could enhance robustness.

## Related Work & Insights
- **vs. Block-relative RoPE (Infinity-RoPE)**: Infinity-RoPE caps offsets to keep continuous rollouts in-distribution, but collapses multiple summary slots onto identical boundary positions; WorldTrace enforces rank-based discrete offsets to keep every summary slot distinct and addressable.
- **vs. MemRoPE**: MemRoPE relies on dual-rate EMA streams limited to 2 tokens; WorldTrace accommodates an arbitrary number of $N_s$ slots and introduces frozen landmark selection tailored for episodic recall.
- **vs. Matrix-Game-3**: MG3 retrains the generator with pose-conditioned retrieval; WorldTrace operates training-free on frozen checkpoints, offering an accessible drop-in solution for existing open-source backbones.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the coupled problem of positional out-of-distribution addressability and RoPE phase cancellation, introducing slot-rank virtual indexing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across extensive horizons, multiple LoopBench topological geometries, multi-axis ablations, and cross-architecture setups (MG2-1.3B and LingBot-World 14B).
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivations, clear physical motivation, and transparent presentation of trade-offs.
- Value: ⭐⭐⭐⭐⭐ Provides a vital plug-and-play foundation for long-horizon visual persistence in interactive world simulators and embodied AI environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Persistent Planar Memory for Video World Models](persistent_planar_memory_for_video_world_models.md)
- [\[ECCV 2026\] MemLearner: Learning to Query Context Memory for Video World Models](https://en.papernotes.org/ECCV2026/video_generation/memlearner_learning_to_query_context_memory_for_video_world_models/)
- [\[ICLR 2026\] DrivingGen: A Comprehensive Benchmark for Generative Video World Models in Autonomous Driving](../../ICLR2026/video_generation/drivinggen_a_comprehensive_benchmark_for_generative_video_world_models_in_autono.md)
- [\[CVPR 2026\] Captain Safari: A World Engine with Pose-Aligned 3D Memory](../../CVPR2026/video_generation/captain_safari_a_world_engine_with_pose-aligned_3d_memory.md)
- [\[NeurIPS 2026\] RoboAlign-R1: Distilled Multimodal Reward Alignment for Robot Video World Models](roboalign-r1_distilled_multimodal_reward_alignment_for_robot_video_world_models.md)

</div>

<!-- RELATED:END -->

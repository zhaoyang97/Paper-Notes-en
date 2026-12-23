---
title: >-
  [Paper Note] Advancing Narrative Long Video Generation via Training-Free Identity-Aware Memory
description: >-
  [NeurIPS 2026][Video Generation][Long Video Generation] IAMFlow introduces a training-free framework establishing explicit global entity registries, asynchronous VLM verification, and adaptive prompt transitions to achieve consistent long video generation with 1.69x speedup.
tags:
  - Video Generation
  - Video Generation
  - Long Video Generation
  - Identity Consistency
  - Autoregressive Video Diffusion
date: 2026-10-29
content_hash: ea79a3baa169f036
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/advancing_narrative_long_video_generation_via_training-free_identity-aware_memor/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/advancing_narrative_long_video_generation_via_training-free_identity-aware_memor/) for clean math rendering, diagrams, and cross-venue search.

# Advancing Narrative Long Video Generation via Training-Free Identity-Aware Memory

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18733](https://arxiv.org/abs/2605.18733)  
**Code**: [https://github.com/Eddie0521/IAMFlow](https://github.com/Eddie0521/IAMFlow)  
**Area**: Video Generation  
**Keywords**: Narrative Long Video Generation, Autoregressive Video Generation, Identity-Aware Memory, Streaming Prompt Transition, Training-Free Acceleration  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/advancing_narrative_long_video_generation_via_training-free_identity-aware_memor/](https://en.papernotes.org/NeurIPS2026/video_generation/advancing_narrative_long_video_generation_via_training-free_identity-aware_memor/)  

## TL;DR
IAMFlow introduces a training-free autoregressive long video generation framework that constructs an explicit global entity registry to track persistent character identities across evolving multi-prompt streams, combining attention-key greedy retrieval, adaptive prompt transitions, and asynchronous visual verification to achieve superior consistency while accelerating inference by 1.69×.

## Background & Motivation
Recent breakthroughs in video generation have been largely spearheaded by Diffusion Transformer (DiT) architectures. While these bidirectional diffusion models excel at producing short video clips with remarkable visual fidelity, their full spatio-temporal attention scales quadratically with sequence length, making them computationally prohibitive for multi-minute generation. This scalability bottleneck has catalyzed the rise of autoregressive (AR) video generation models, which formulate extended video synthesis as causal next-chunk prediction conditioned on historical context. Despite their promise for interactive, streaming narratives driven by continuous user prompts, current AR video generation systems suffer from severe memory degradation over long horizons: bounded local causal windows inevitably discard earlier context, leading to frequent identity drift, unnatural character duplication, and the progressive loss of fine-grained visual attributes across scene transitions.

Existing long-video memory designs fail to handle evolving narratives because they rely on coarse, implicit representations. On the one hand, positional anchoring approaches such as LongLive preserve the very first video chunk as persistent sink tokens to stabilize generation; however, this static anchor completely discards all dynamic context and character states accumulated in subsequent scenes. On the other hand, dynamic retrieval schemes like MemFlow query a memory bank using prompt-level token similarity, but lack explicit entity modeling. When a narrative involves multiple visually similar characters or when a character reappears after an extended absence through ambiguous pronouns or partial references, implicit feature matching frequently results in identity conflation. Furthermore, typical multi-prompt AR setups incur heavy latency overhead by executing a full KV-recache pass across context frames at every prompt switch boundary.

These collective failures underscore a foundational limitation: current video generation models lack an explicit state variable for persistent entity identities. **The core idea of this paper is to reframe long-video consistency as training-free, identity-aware memory management, leveraging an LLM to build a global entity registry for discrete character tracking, retrieving memory keyframes via attention-key compatibility under greedy set-cover, and smoothing cross-attention transitions to eliminate KV recaching while verifying attributes asynchronously with a VLM.**

## Method

### Overall Architecture
IAMFlow operates on top of pre-trained causal autoregressive video diffusion backbones (specifically using the weights of MemFlow backed by Wan2.1) without modifying or fine-tuning any diffusion model parameters. Given a continuous stream of narrative prompts $\{p_t\}_{t=1}^T$ and initial latent noise, the system synthesizes a cohesive, minute-long narrative across six consecutive prompt segments. The end-to-end framework coordinates four principal stages: first, at each prompt switch, a lightweight LLM parses stable physical attributes and links them to unique global entity IDs; second, an attention-key scoring metric evaluates candidate frames, and a submodular greedy solver selects a compact set of memory frames covering all active characters; third, an adaptive prompt transition strategy smoothly blends cross-attention keys and values between adjacent segments; fourth, evicted chunks are asynchronously decoded by a dedicated background TinyVAE worker and audited by a VLM to correct attribute drift and update the registry in a closed-loop fashion.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Streaming Narrative Prompts<br/>{p_t} and Initial Latent Noise"] --> B["Explicit Entity Registry and Global ID Tracking<br/>LLM Attribute Extraction and Pronoun Disambiguation"]
    B --> C["Identity-Aware Keyframe Scoring and Greedy Retrieval<br/>Attention-Key Inner Product and Maximum Coverage"]
    C --> D["Adaptive Prompt Transition<br/>Cross-Attention KV Cosine Interpolation"]
    D --> E["Autoregressive DiT Chunk Denoising<br/>Conditioned on Sinks, Local Window, and Retrieved Memory"]
    E --> F["Asynchronous Visual Verification and Correction<br/>Background TinyVAE Decoding and VLM Audit"]
    F -->|Correct Attributes and Update Registry| B
    E --> G["Consistent Narrative Video Output<br/>60s Seamless Multi-Scene Video"]
```

### Key Designs

**1. Explicit Entity Registry and Global ID Tracking: Resolving Reference Ambiguity and Drift**
Prior memory mechanisms treat historical context as an undifferentiated stream of tokens or latent frames, leaving the model blind to whether a prompt refers to a familiar character or introduces a new figure. To establish persistent identity addresses, IAMFlow invokes an instruction-tuned LLM (Qwen3-4B-Instruct) at the first chunk of each prompt segment $p_t$. The LLM decomposes the prompt into structured entity descriptors $\mathcal{E}_t = \{(e_j, \mathbf{a}_j)\}$, strictly extracting permanent visual attributes (e.g., clothing, hair color, glasses, build) while explicitly discarding transient behavioral actions or momentary moods. It then aligns these descriptors with a global registry $\mathcal{R} = \{g_k: (\text{name}_k, \mathbf{A}_k)\}$. If explicit novelty phrases (e.g., "another man", "a second person") are detected, a new global ID is immediately assigned; otherwise, the LLM compares the current attribute set $\mathbf{a}_j$ against accumulated historical profiles $\{\mathbf{A}_k\}$ to resolve pronouns ("he", "she", "the protagonist"). Confident matches bind the segment entity to an existing global ID and merge newly observed attributes, transforming ambiguous linguistic mentions into stable identity pointers.

**2. Identity-Aware Keyframe Scoring and Greedy Retrieval: Guaranteed Multi-Entity Recall**
Under strict memory budgets $B$ (typically 2 to 4 frames), the memory bank must preserve representative frames that best maintain the visual identity of all active characters. When an older latent chunk exits the sliding local window (size $N_{\text{loc}}=9$), IAMFlow evaluates its constituent frames. It constructs a prompt-level entity-token weight vector $\tilde{\bm{\omega}} \in \mathbb{R}^S$, elevating weights to 2.5 for character and attribute spans while attenuating background tokens. By directly reusing the key vectors from an early DiT cross-attention layer, the system computes the multi-head inner product between the weighted text-key anchor $\bar{\mathbf{r}}_{\text{id},h}$ and the candidate visual frame keys $\bar{\mathbf{k}}_{f,h}$:
$$s_{\text{entity}}(f) = \frac{1}{H}\sum_{h=1}^H \frac{\langle \bar{\mathbf{r}}_{\text{id},h}, \bar{\mathbf{k}}_{f,h} \rangle}{\sqrt{d}}$$
This internal compatibility score is normalized and fused with a VLM visual fidelity score as $s(f) = (1-\lambda)\hat{s}_{\text{entity}}(f) + \lambda s_{\text{visual}}(f)$ ($\lambda=0.3$). The top-scoring frame and its KV cache are archived into $\mathcal{F}$. During segment transitions, retrieving optimal frames is formulated as a maximum coverage problem under budget $B$. Exploiting the submodularity of the objective, a greedy approximation selects the frame covering the largest number of uncovered active IDs at each step, ensuring that multi-person scenes maintain visual anchors for every interacting protagonist without identity collapse.

**3. Asynchronous Visual Verification and Correction: Latency Hiding and Error Suppression**
In autoregressive synthesis, subtle visual corruptions compound over successive rollout steps, eventually distorting faces and degrading garment consistency. Inserting synchronous frame decoding and vision-language model evaluations directly into the denoising loop would cause crippling latency. IAMFlow exploits the natural temporal eviction lag of the sliding window (a 3-chunk buffer, roughly covering the time required for subsequent generation) to decouple verification into an asynchronous worker pipeline. Once a chunk is evicted, a background process decodes it using a customized TinyVAE and samples three frames to be scored by Qwen3-VL-2B-Instruct. The VLM provides a visual score $s_{\text{visual}}(f) \in [0, 1]$; critically, on the first chunk of each segment, it audits the rendered pixels against the registered attribute descriptions. Any detected attribute drift (e.g., jacket color shift) triggers an in-place correction within the global registry $\mathcal{R}$, establishing an asynchronous closed-loop feedback mechanism that prevents visual hallucination from cascading across prompt transitions.

**4. Adaptive Prompt Transition: Eliminating Full KV Recaching and Boundary Artifacts**
Conventional multi-prompt AR video generation encounters a severe computational bottleneck at segment transitions: to align the causal history with a new prompt, the generator must re-encode the entire local context through the DiT under the new text condition (full KV-recache). Furthermore, abrupt prompt switches induce severe boundary flickering and unnatural character morphing. IAMFlow introduces Adaptive Prompt Transition (APT) to smooth conditions directly within the cross-attention key-value space. Instead of recalculating past context, the system freezes the outgoing cross-attention states $(\mathbf{K}_{\text{old}}, \mathbf{V}_{\text{old}})$ and blends them with the incoming states over a transition window:
$$\mathbf{K}_{\tau} = (1-\alpha_{\tau})\mathbf{K}_{\text{old}} + \alpha_{\tau}\mathbf{K}_{\text{new}}, \quad \mathbf{V}_{\tau} = (1-\alpha_{\tau})\mathbf{V}_{\text{old}} + \alpha_{\tau}\mathbf{V}_{\text{new}}$$
where $\alpha_{\tau}$ follows a smooth half-cosine schedule over $W_{\text{apt}}$ chunks. Crucially, $W_{\text{apt}} \in [3, 15]$ is dynamically scaled by the cosine distance between the text embeddings of adjacent prompts: minor action adjustments trigger short blending periods, whereas dramatic narrative pivots receive longer transition windows. This continuous trajectory redirection suppresses transition flicker while completely bypassing the expensive KV-recache pass.

### A Worked Example
Consider generating a continuous 60-second narrative with reappearing characters:
1. **Segment 1 (Introduction)**: Prompt: *"A young man wearing a red jacket and black-rimmed glasses sits in a modern cafe."* The LLM extracts `{"entity": "young man", "attrs": ["red jacket", "black-rimmed glasses"]}` and registers global ID `g1`. The best frame from the evicted chunk is saved into archive $\mathcal{F}$.
2. **Segment 2 (Co-star Entrance)**: Prompt: *"A woman in a beige trench coat enters and sits across from him."* The LLM allocates `g2` to the new character. Active entities become `{g1, g2}`.
3. **Segment 3 (Solo Scene)**: Prompt: *"The woman sips her espresso thoughtfully, looking out the rain-streaked window."* Active entity is only `g2`. The greedy retriever loads historical frames tied to `g2`.
4. **Segment 4 (Long-Range Callback)**: Prompt: *"He returns to the table holding two fresh mugs of coffee."* Without repeating explicit clothing descriptions, the LLM uses pronoun resolution to link *"He"* back to `g1`. Greedy coverage retrieves the optimal frame from Segment 1 alongside the current `g2` frame, injecting both into the active memory buffer $m_t^{\text{id}}$.
5. **Denoising and Verification**: APT smoothly interpolates cross-attention KV tensors from Segment 3 to Segment 4, avoiding abrupt cuts. The asynchronous VLM verifies that the man's red jacket matches the initial appearance, preserving `g1`'s identity seamlessly after his prolonged absence.

## Key Experimental Results

### Main Results
To evaluate streaming narrative video generation under evolving prompts, the authors introduce **NarraStream-Bench**, comprising 324 narrative scripts spanning 60 seconds (6 consecutive 10-second segments) across six challenge dimensions. Evaluating 11 metrics grouped into Visual Quality (VQ), Temporal Consistency (TC), and Instruction Compliance (IC), scaled to [0, 100]:

| Model | Training-Free | Visual Quality ↑ | Boundary Smoothness (BS) ↑ | Cond. Adjacent Cons. (CAC) ↑ | Cond. Long-range Cons. (CLC) ↑ | VLM Alignment ↑ | Overall Score ↑ |
|---|---|---|---|---|---|---|---|
| Self Forcing [19] | No | 67.09 | 60.25 | 50.57 | 39.54 | 50.96 | 56.71 |
| Rolling Forcing [27] | No | 69.72 | 61.19 | 68.83 | 62.18 | 52.03 | 63.14 |
| Deep Forcing [47] | Yes | 79.23 | 48.10 | 80.09 | 77.28 | 59.35 | 69.57 |
| LongLive [45] | No | 82.80 | 49.19 | 83.06 | 89.97 | 62.22 | 73.17 |
| MemFlow [22] | No | 82.77 | 47.06 | 83.92 | 89.71 | 60.85 | 72.88 |
| **IAMFlow (Ours)** | **Yes** | **83.34** | **65.03** | **86.07** | **91.25** | **62.61** | **75.73** |

*Note: In detailed metrics, IAMFlow leads across Subject Consistency (SC: 95.88), Background Consistency (BC: 93.43), Temporal Flickering (TF: 90.36), and Motion Smoothness (MS: 59.49), with particularly striking gains in Boundary Smoothness (65.03 vs 47.06 for MemFlow) and Long-range Consistency (91.25 vs 89.71).*

### Ablation Study
Comprehensive ablations on NarraStream-Bench isolate the impact of each core component in IAMFlow:

| Config | Overall ↑ | Visual Quality (VQ) ↑ | Temporal Consistency (TC) ↑ | Instruction Compliance (IC) ↑ | Note |
|---|---|---|---|---|---|
| **IAMFlow (Full)** | **75.73** | **83.34** | **80.78** | **63.07** | Full proposed system with all components |
| w/o ID Memory | 74.28 | 82.74 | 77.85 | 62.25 | Disabling entity memory causes severe TC degradation (-2.93) |
| w/o LLM Planning | 75.26 | 83.09 | 80.12 | 62.58 | Heuristic text matching fails on pronouns and aliases |
| w/o VLM Verification | 75.41 | 83.17 | 80.22 | 62.83 | Removing visual auditing increases attribute drift |
| Visual-Only Retrieval | 71.35 | 80.94 | 71.08 | 62.04 | Implicit visual matching misidentifies characters |
| Semantic-Only Retrieval | 73.49 | 82.70 | 74.85 | 62.91 | Neglects visual frame quality and clarity |
| Random Retrieval | 73.10 | 82.39 | 73.89 | 63.02 | Uninformed context selection hurts consistency |
| Full KV Recache | 75.27 | 83.12 | 79.71 | 62.97 | High compute latency without improving boundary smoothness |
| No Transition | 75.10 | 83.01 | 79.42 | 62.88 | Hard condition switches cause visual flicker |

### End-to-End Inference Efficiency Comparison
Benchmarked on two NVIDIA H20 GPUs for 60-second video synthesis at $832 \times 480$ resolution:

| Method | Training-Free | E2E Latency (s) ↓ | Speedup ↑ | Generation FPS ↑ |
|---|---|---|---|---|
| Self Forcing [19] | No | 264.86 | 1.00× | 4.72 |
| Rolling Forcing [27] | No | 312.11 | 0.85× | 4.03 |
| Deep Forcing [47] | Yes | 250.62 | 1.06× | 5.11 |
| LongLive [45] | No | 218.43 | 1.21× | 6.14 |
| MemFlow [22] | No | 241.76 | 1.10× | 5.36 |
| **IAMFlow (Ours)** | **Yes** | **156.69** | **1.69×** | **6.20** |

### Key Findings
- **Explicit entity identity tracking is indispensable for long-term consistency**: Removing the identity-aware memory bank results in a dramatic decline in Temporal Consistency (from 80.78 to 77.85), proving that local attention windows alone cannot prevent character forgetting across extended narratives.
- **Continuous cross-attention interpolation boosts both stability and throughput**: Adaptive Prompt Transition (APT) elevates Boundary Smoothness by 17.97 points over standard prompt switching while eliminating the costly KV recache pass, driving a 1.69× end-to-end acceleration over baseline generators.
- **Asynchronous pipelining hides agent overhead completely**: By overlapping TinyVAE decoding and VLM visual verification with DiT chunk denoising during the 3-chunk eviction window, IAMFlow integrates rich multimodal reasoning without introducing blocking stalls into the generation pipeline.

## Highlights & Insights
- **Symbolic entity memory meets continuous diffusion**: Decoupling consistency into high-level symbolic character registries (handled by LLMs) and low-level KV cache injection bridges the gap between discrete linguistic reasoning and continuous visual synthesis.
- **Attention-key inner products as a lightweight proxy**: Reusing native DiT cross-attention keys eliminates the need for external visual retrieval encoders, achieving accurate entity-guided keyframe selection at negligible compute cost.
- **Smooth condition blending replaces brutal recaching**: Demonstrating that soft cross-attention KV interpolation along a cosine trajectory resolves prompt transition flickering while saving extensive recomputation provides a valuable design template for interactive video generation systems.

## Limitations & Future Work
- **Inertia vs. responsiveness trade-off**: Overly strong identity priors can make the model conservative when prompts demand abrupt, dramatic character transformations (e.g., sudden costume changes, severe facial disfigurement) or rapid action sequences, causing slight response lag.
- **Scope restricted to human characters**: The current prompt parsing and verification templates are tailored to human subjects, leaving non-human entities (e.g., stylized mascots, dynamic vehicles, magical creatures) outside the explicit tracking registry.
- **Future directions**: Incorporating adaptive memory decay or dynamic gating based on prompt action intensity could balance identity preservation with prompt compliance, alongside extending the registry to generic multi-modal objects.

## Related Work & Insights
- **vs LongLive [45]**: LongLive enforces persistence by anchoring attention sinks to the initial chunk and requires complex streaming fine-tuning. IAMFlow is completely training-free and maintains dynamic, entity-centric memory that adapts as the story progresses.
- **vs MemFlow [22]**: MemFlow retrieves history using coarse token-level similarity, which confuses characters in multi-person interactions. IAMFlow explicitly binds visual frames to discrete global IDs, solving identity collapse via greedy set coverage.
- **vs Deep Forcing [47]**: Deep Forcing relies on deep sinks and participative context compression without semantic tracking. IAMFlow introduces structured LLM/VLM agent supervision, outperforming it on narrative-driven benchmarks by a wide margin (+6.16 Overall).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ An elegant framework pioneering explicit global entity registries and asynchronous multimodal verification in training-free autoregressive long video generation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive validation on the custom 324-script NarraStream-Bench, complete with detailed ablations, cross-judge evaluator robustness checks, and human correlation studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual formulation, lucid pipeline exposition, and comprehensive appendix implementation details.
- Value: ⭐⭐⭐⭐⭐ Training-free, highly efficient, and easily adaptable to modern open-source DiT backbones, charting a practical course for real-world long-form video creation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] OmniMem: Scalable and Adaptive Memory Retrieval for Long Video Generation](omnimem_scalable_and_adaptive_memory_retrieval_for_long_video_generation.md)
- [\[NeurIPS 2026\] LongScape: Advancing Long-Horizon Embodied World Models with Context-Aware MoE](longscape_advancing_long-horizon_embodied_world_models_with_context-aware_moe.md)
- [\[ICLR 2026\] NarrLV: Towards a Comprehensive Narrative-Centric Evaluation for Long Video Generation](../../ICLR2026/video_generation/narrlv_towards_a_comprehensive_narrative-centric_evaluation_for_long_video_gener.md)
- [\[CVPR 2025\] LongDiff: Training-Free Long Video Generation in One Go](../../CVPR2025/video_generation/longdiff_training-free_long_video_generation_in_one_go.md)
- [\[ECCV 2026\] MemRoPE: Training-Free Infinite Video Generation via Evolving Memory Tokens](https://en.papernotes.org/ECCV2026/video_generation/memrope_training-free_infinite_video_generation_via_evolving_memory_tokens/)

</div>

<!-- RELATED:END -->

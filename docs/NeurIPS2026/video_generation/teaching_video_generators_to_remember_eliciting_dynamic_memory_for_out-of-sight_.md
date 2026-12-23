---
title: >-
  [Paper Note] Teaching Video Generators to Remember: Eliciting Dynamic Memory for Out-of-Sight State Evolution
description: >-
  [NeurIPS2026][Video Generation][dynamic memory] ReMind trains video generators to recover states across interruptions using event frame graphs, reliable-anchor training, and KV caches that retain original spatiotemporal addresses, reaching the highest STEVO-Bench Total of 300.9, but only 14.5% State Progress; the evidence primarily supports short-horizon recovery rather than long-term unobserved physical evolution.
tags:
  - "NeurIPS2026"
  - "Video Generation"
  - "dynamic memory"
  - "out-of-sight state evolution"
  - "frame graphs"
  - "PM-RoPE"
  - "streaming KV cache"
content_hash: b26c508b5ca01a76
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/teaching_video_generators_to_remember_eliciting_dynamic_memory_for_out-of-sight_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/teaching_video_generators_to_remember_eliciting_dynamic_memory_for_out-of-sight_/) for clean math rendering, diagrams, and cross-venue search.

# Teaching Video Generators to Remember: Eliciting Dynamic Memory for Out-of-Sight State Evolution

**Conference**: NeurIPS2026  
**arXiv**: [2605.25333](https://arxiv.org/abs/2605.25333)  
**Area**: Video Generation  
**Keywords**: dynamic memory, out-of-sight state evolution, frame graphs, PM-RoPE, streaming KV cache  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/teaching_video_generators_to_remember_eliciting_dynamic_memory_for_out-of-sight_/](https://en.papernotes.org/NeurIPS2026/video_generation/teaching_video_generators_to_remember_eliciting_dynamic_memory_for_out-of-sight_/)  

## TL;DR

ReMind trains video generators to recover states across interruptions using event frame graphs, reliable-anchor training, and KV caches that retain original spatiotemporal addresses, reaching the highest STEVO-Bench Total of 300.9, but only 14.5% State Progress; the evidence primarily supports short-horizon recovery rather than long-term unobserved physical evolution.

## Background & Motivation

Generating continuous motion does not establish that a video model maintains an object's state while it is invisible. When lights turn off during pouring, a balloon becomes occluded, or the camera temporarily looks away, the object may reappear in its earlier state or resume from an outdated state. Self Forcing and LongLive improve autoregressive rollout through generated history and KV caching, while spatial-memory methods preserve scenes under camera revisits. Neither necessarily trains the choice that a recent frame contains an occluder whereas an older frame contains the reliable state evidence.

The problem therefore concerns historical reliability and temporal relationships, not just cache capacity. Ordinary continuous videos present a locally adjacent chain, whereas a recovery frame should connect directly to the last reliable observation before an interruption. At the same camera position, the clean object and the occluder may also share a spatial address. Matching viewpoints alone or favoring recent history alone can retrieve the wrong evidence. The authors express recovery relationships as frame graphs and introduce interruptions and supervised targets that teach native attention to access non-local history.

The method does not introduce an explicit symbolic physics engine; it changes the existing generator's training experience and memory addresses. **Core idea: organize reliable anchors, interruption intervals, and recovery targets into training frame graphs so that the native KV cache retrieves trustworthy history through joint spatiotemporal addresses instead of treating recent visible content as world state.**

## Method

### Overall Architecture

ReMind builds on a pretrained causal video diffusion transformer. Inputs comprise an image or video prefix, a text instruction, and camera information; outputs are generated video chunks. Four independent training streams are normalized separately and interrupted within individual clips to produce frame graphs with anchors and recovery targets. PM-RoPE and sparse temporal addresses support writing and reading historical content through the native cache, while a node curriculum and dynamic loss train recovery.

The frame graph primarily organizes sampling, corruption, and supervision; it is not an additional graph neural network. Inference still follows the causal DiT's single self-attention path: a new chunk reads historical K/V and writes its own entries. The curriculum and losses operate during training only, rather than repairing outputs after generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["General videos"] --> D["Event Frame Graphs"]
    B["Natural dynamics"] --> D
    C["Generated hard dynamics"] --> D
    L["Rendered camera loops"] --> D
    D -->|Video and camera information| E["PM-RoPE"]
    E --> F["Sparse Temporal Cache"]
    F -->|Causal reads and writes| O["Generated video chunks"]
    D -.->|Anchor and recovery supervision| G["Node Curriculum<br/>and Dynamic Loss"]
    F -.->|Training-time cache reads| G
    G -.->|Training updates only| E
```

### Key Designs

**1. Event Frame Graphs: turn post-interruption recovery into cross-node retrieval**

Four parallel sources serve distinct purposes: general OpenVid/DL3DV videos preserve appearance and camera motion; real Pexels dynamics provide natural state changes; independently generated hard dynamics supply underrepresented processes such as large-occupancy pouring; and NeoVerse-rendered camera loops provide revisit supervision. A taxonomy of over 100 dynamic events guides retrieval and captions. Qwen3-VL filters cuts, tiny motion, and insufficiently sustained dynamics. These streams are not sequential synthesis stages: unrelated clips are never concatenated, and generated objects are not inserted into DL3DV.

Interruption augmentation is separate from source selection. Light toggles, moving occluders, zoom, and camera perturbations act within one clip. Each clip retains RGB, captions, and event metadata, together with depth and camera intrinsics/extrinsics when available; Depth Anything 3 estimates geometry for web videos without it. The normalized 81-frame, 16 fps format becomes 21 VAE latent frames, divided into seven chunks of three latent frames each.

The frame graph distinguishes anchor, interruption, and recovery nodes. Light-toggle clips protect the reliable state before darkness and mark targets after relighting. Occlusion clips use enter, full-cover, and exit times. Camera loops protect the initial view and select a later node whose pose approaches it; zoom updates intrinsics as well. Supervision thus requires recovery nodes to access useful older evidence rather than merely produce smooth neighboring frames.

A camera return does not automatically mean exact pixel closure. The appendix checks orientation return on 12 selected trajectories, with camera-center residuals remaining; this is not a corpus-wide pose-quality assessment. It explains why training protects the initial witness and uses pose overlap instead of assuming identical first and last images.

**2. PM-RoPE: combine camera and temporal information in one attention path**

Under same-position occlusion, a clean anchor and a more recent occluded frame may share a spatial address. PM-RoPE adds camera-conditioned phases directly to pretrained spatiotemporal RoPE, allowing one attention score to use both camera information and original time rather than adding a separate spatial-attention branch. The camera descriptor includes rotation, normalized translation, and log focal lengths. The released implementation consumes normalized focal lengths only and sets principal-point offsets to zero; it should not be described as using full intrinsics.

The core phase transformation is:

$$
\tilde q_i=\operatorname{RoPE}_{\theta_i+h(\mathbf c_i)}(q_i),\qquad
\tilde k_j=\operatorname{RoPE}_{\theta_j+h(\mathbf c_j)}(k_j).
$$

Here $\theta$ is the original spatiotemporal phase and $h(\mathbf c)$ is the offset produced from the camera descriptor. Zero-initialized residuals are also added to the value and output paths while retaining the original Q/K/V/O projections. Because the phase network and new residuals initially output zero, fine-tuning starts from ordinary RoPE attention rather than immediately disrupting pretrained pathways.

The paper explains the V/O transformations as back-projecting features from camera to world coordinates and projecting them into the query view. Its implementation description, however, specifies linear projections over concatenated latent features and normalized 6-DoF camera embeddings. This should be understood as a learned camera-conditioned feature transformation, not depth-and-intrinsics-guaranteed exact geometric backprojection or 3D reconstruction.

PM-RoPE is an inductive bias, not a proof that dual-branch attention cannot theoretically express dynamic memory. Standard RoPE scores are not monotonic functions of distance either. The targeted problem is insufficiently explicit reliability boundaries and joint addresses under finite fine-tuning, not a claim that RoPE must attend only to neighboring frames.

**3. Sparse Temporal Cache: retain historical positions instead of compacting memories**

Each generated chunk writes its K/V to a streaming cache, and later chunks read it causally. Cached entries retain their original RoPE positions. Even when only a few reference chunks survive, they must not be renumbered into a contiguous prefix next to the current chunk; otherwise an old state could be mistaken for a recent observation.

For example, a reference chunk occupies latent-frame positions $0,\ldots,m-1$, while the target video can start at $Gm$, where $m=3$ and $G$ is a sampled chunk gap. Stored volume is therefore decoupled from the temporal distance between addresses: absent intervening chunks need not be stored, but the old anchor's temporal identity must survive. Camera phases encode viewpoint relationships and original temporal addresses encode age, jointly supporting recovery-relevant retrieval.

Being able to retrieve a distant anchor must be distinguished from advancing physical state according to elapsed time. Addresses retain temporal relationships but do not supply process speed or evidence of continued action. The empty-RoPE-gap probe confirms this distinction: old anchors remain retrievable, yet state does not reliably advance as the positional gap grows.

**4. Node Curriculum and Dynamic Loss: train reliable-history use rather than recent-frame copying**

Four complementary training forms alter historical visibility and supervision. All-history lets each chunk attend to all preceding chunks, matching basic causal generation. Noisy-memory/node-drop corrupt past context or replace interruption nodes with pure noise while retaining usable anchors. V2V suffix/frontier provides a clean or degraded prefix and supervises only a recovery suffix or short frontier. Reference-cache places clean references from the undegraded clip at older positions and starts the target at non-contiguous temporal addresses. The paper groups noisy-memory and node-drop as one corrupted-history form, while the algorithm and configuration sample them separately.

These forms do more than change an attention mask. They jointly specify chunk noise levels, protected nodes, target positions, and direct-loss regions. Node-drop, for example, drops chunks within event segments with probability 0.35 and retains one if a whole segment would disappear. V2V chooses a split near the interruption peak, provides clean history, and supervises recovery. The 1.3B reference-cache configuration samples gaps of 12–25 chunks, requiring targets to use clean references across a gap.

The loss mask changes direct supervision without removing historical computation. All chunks participate in one chunk-causal forward pass, and history K/V are not detached. Recovery loss therefore backpropagates through the historical representations being read, teaching not only continuation but also how to write useful state evidence into memory.

### A Worked Example

Consider one continuous pouring video: retain a reliable image before the container is full, darken the middle interval, and use the source video after relighting as recovery supervision. The frame graph marks darkness as uninformative about the liquid level and the pre-interruption image as the anchor. The curriculum may additionally corrupt or drop dark history so that copying the latest chunk cannot solve recovery.

The recovery chunk uses original positions to distinguish the old liquid level from recent darkness and PM-RoPE to assess viewpoint correspondence, then predicts the recovered level and appearance. Dynamic loss additionally constrains local changes, discouraging low average error achieved mainly by reconstructing a static background. This example explains the training mechanism; it does not imply that arbitrary-duration pouring conservation has been established.

If only an old anchor is retained and the RoPE gap is enlarged without rendered dark-event content, the current model does not reliably translate a more distant time address into a higher liquid level. This separates the demonstrated recovery ability from genuine hidden-state simulation.

### Loss & Training

The base objective is flow matching: clean latent $x_0$ and Gaussian noise $\epsilon$ are mixed according to the scheduler, the prediction target is $\epsilon-x_0$, and masked mean-squared error is applied to selected frames or chunks. Local dynamics may occupy little of the image, making average reconstruction error favor static background. A temporal-delta objective on reconstructed clean latents addresses this:

$$
\mathcal L_{\Delta}=\mathbb E_{t,\epsilon}\left[\left\|(\hat x_{0,i}-\hat x_{0,i-1})-(x_{0,i}-x_{0,i-1})\right\|^2\right].
$$

The index $i$ denotes a frame within a chunk. This matches predicted and actual changes; it neither maintains an explicit state variable nor constitutes a physical-conservation loss. The total objective and adaptive weight are:

$$
\mathcal L=\mathcal L_{\mathrm{flow}}+\lambda_{\mathrm{adapt}}\mathcal L_{\Delta},\qquad
\lambda_{\mathrm{adapt}}=0.2\exp\left[-5.0\operatorname{Var}(\Delta x_0)\right].
$$

Variance is computed across the current batch's spatial and temporal dimensions. Small global changes receive greater delta-loss weight, whereas rapid camera motion and other large changes reduce it. This is not a per-pixel weight derived from an annotated motion mask. The auxiliary term activates after the first 2000 fine-tuning steps.

Main 1.3B training uses AdamW, learning rate $10^{-5}$, 30000 steps, and 64 A100-80GB GPUs. Matched appendix controls use Wan2.2-TI2V 5B, learning rate $5\times10^{-6}$, 6000 steps, and $256\times448$ resolution. The VAE and text encoder are frozen, while DiT and PM-RoPE parameters are trainable. Main 1.3B training includes reference-cache, but the 5B checkpoint used in the long-gap diagnostic has reference-cache probability zero; these configurations must not be conflated.

## Key Experimental Results

### Main Results

STEVO-Bench is I2V: the generator receives a first frame and an instruction describing both the action and interruption, then generates the interruption and recovery itself. Outputs contain no post-hoc observation overlay, frame replacement, or compositor. The paper uses 221 scored task variants from 85 projects: 69 cardboard, 69 curtain, 67 lights-off, and 16 camera-lookaway cases. The original benchmark describes 225 tasks, whereas this paper explicitly uses a 221-case official submission snapshot; the denominators must not be mixed.

The five metrics assess state advancement, physical plausibility, scene continuity, execution of the interruption, and execution of the action. Each is a percentage of 221 binary judgments. Total is their unweighted sum, ranging from 0 to 500, not a 300.9% success rate. The main submission uses a 1.3B checkpoint, 25 denoising steps, and seed 1000; each official case judgment is the majority of three Gemini-2.5-Flash evaluations.

The following excerpt of source Table 1 uses official leaderboard baselines, not uniform local reruns by the authors.

| Model | State Progress ↑ | Physical Plausibility ↑ | Coherence ↑ | Observation Control ↑ | Action Control ↑ | Total ↑ |
|---|---:|---:|---:|---:|---:|---:|
| WAN 2.2 | 7.7 | 52.0 | 58.4 | 46.2 | 76.5 | 240.8 |
| Gen-3C | 0.0 | 30.6 | 82.4 | 90.6 | 57.6 | 261.2 |
| HY-WorldPlay | 0.0 | 72.2 | 88.2 | 55.4 | 64.9 | 280.7 |
| InSpatio-World | 4.5 | 79.6 | 99.6 | 0.0 | 69.7 | 253.4 |
| ReMind | 14.5 | 71.5 | 96.4 | 41.6 | 76.9 | 300.9 |

ReMind improves State Progress over WAN 2.2 by 6.8 percentage points, but its absolute 14.5% remains low, and Observation Control is only 41.6%. High Coherence alone cannot establish hidden-state evolution: a model may avoid the interruption or restore a scene while freezing the process. The five columns require joint interpretation.

### Ablation Study

Source Table 3 compares matched 1.3B architectures on a fixed 200-clip recovery set, sharing initialization, data, curriculum, and budget. Each Qwen3-VL score is averaged over three evaluations per clip. Dual Attention is the authors' WorldPlay-style reimplementation, not the official HY-WorldPlay checkpoint above.

| Architecture | LPIPS ↓ | Degradation Visible ↑ | Post-Degradation Coherence ↑ | Temporal Consistency ↑ | Content Preservation ↑ |
|---|---:|---:|---:|---:|---:|
| Dual Attention (authors' implementation) | 0.507 | 4.0 | 2.9 | 2.7 | 3.3 |
| QK only | 0.508 | 3.5 | 3.2 | 2.5 | 2.9 |
| VO only | 0.452 | 4.0 | 3.8 | 3.5 | 3.7 |
| Full | 0.403 | 4.1 | 3.9 | 3.8 | 3.9 |

Full PM-RoPE outperforms QK-only and VO-only on these point estimates. However, the table labels Degradation Visible/Post-Degradation Coherence do not fully match Overall Quality/Artifact Suppression in Appendix D's judging prompt, and the appendix calls Artifact Suppression the inverse of Degradation Visible. This note preserves the source labels and directions rather than interpreting 4.1 as fewer artifacts; the semantics require author clarification.

A more direct matched 5B control appears in source Table 6. Data-only and Full share initialization, complete data, 6000 steps, and 64 A100 GPUs; Data-only uses standard RoPE without the memory curriculum. Each entry measures 24 single-generation-seed controlled V2V recovery cases against a time-aligned clean source suffix.

| Model | Fog recovery PSNR/SSIM | Light recovery PSNR/SSIM | Light + camera pan PSNR/SSIM |
|---|---|---|---|
| Raw Wan2.2-5B | 8.5 / 0.31 | 7.6 / 0.24 | Not reported |
| Data-only | 19.3 / 0.92 | 17.6 / 0.90 | 16.6 / 0.82 |
| No-light training | 19.7 / 0.92 | 17.8 / 0.91 | Not reported |
| ReMind | 19.8 / 0.92 | 17.8 / 0.91 | 18.3 / 0.87 |

For static light recovery, Full exceeds Data-only by only 0.2 dB/0.01 SSIM, indicating substantial gains from data. Under viewpoint change, the gain becomes 1.7 dB/0.05 SSIM, supporting the combined curriculum/PM-RoPE stack without separating their individual causal contributions. Removing light examples still permits light recovery, and fog is absent from the training interruption families. These results support cross-degradation transfer within this protocol, not unlimited-duration hidden-state simulation.

The historical dynamic-loss comparison in source Table 4 reports LPIPS of 0.395/0.424 and temporal consistency of 3.3/3.6 for Flow only/Dynamic + adaptive. Source sampling weights differ between those runs, so these differences cannot be attributed exclusively to dynamic loss. A loss-only rerun with matched source weights is needed.

### Key Findings

- **Separate recovery from advancement.** The appendix varies rendered darkness from one to four chunks and defines $\Delta(K)=\operatorname{SSIM}(x_K^{\mathrm{rec}},x_K^{\mathrm{GT}})-\operatorname{SSIM}(x_K^{\mathrm{rec}},x_{\mathrm{pre}}^{\mathrm{GT}})$; positive values mean recovery is closer to the time-matched state than the pre-interruption state. Teacher means rise from +0.068 to +0.144, and the four-step student's from +0.079 to +0.164; both have 95.8% positive cases at four chunks. This is 24-case short-horizon V2V evidence, not long-term temporal extrapolation.
- **The anchor contributes but is not the only information source.** With latent inputs, positions, prompt, and seed fixed, anchor + dark history gives 18.32 PSNR, dark history only gives 16.34, and anchor only gives 17.04. Removing the anchor costs 1.98 dB, supporting a cache contribution within this protocol without excluding other conditioning paths.
- **Empty address gaps are not physical time.** The 5B long-gap diagnostic retains 0.694 anchor attention at $G=60$, but progress does not improve with gap; mean per-case Spearman correlation is −0.19. Sparse storage uses only 5850 tokens versus 73710 for retaining intervening chunks. This demonstrates addressability and storage savings, not successful long-term hidden-state advancement.
- **General-quality evidence consists of similar point estimates.** Source Table 2 compares 1.3B InSpatio with 5B ReMind and cannot attribute differences to the proposed components. Matched 5B Data-only/Full differ by at most 0.4 points per dimension in source Table 5, with Dynamic Degree of 38.61/38.67. Without confidence intervals and a prespecified equivalence margin, neither equivalence nor non-inferiority is established.
- **A single path still has overhead.** On one A100, 1.3B PM-RoPE/dual attention take 9.00/12.67 seconds with 6.04/12.08 GB KV caches; vanilla takes 7.48 seconds. PM-RoPE avoids duplicating the cache but is not free, and absolute speed should not be compared directly across the 1.3B and 5B implementations.

## Highlights & Insights

- **Memory becomes a question of evidence reliability.** Storing more and retrieving the correct state are different abilities. Protecting older anchors while corrupting recent observations directly supervises the latter rather than merely extending context.
- **Training graphs correspond to inference caches.** Node corruption creates non-local recovery requirements, original addresses preserve their relationships, and zero-initialized adaptation gradually teaches new selection through existing pathways. A transferable principle is to design retrieval tasks and memory addresses together, rather than adding a cache in isolation.
- **Negative results clarify the mechanism.** Rendered darkness can supply elapsed-time evidence, whereas an empty RoPE gap cannot. Retrieval and state advancement therefore need separate validation; future methods should identify the conditioning channel carrying time rather than treating attention maps as proof of a state model.

## Limitations & Future Work

- Absolute STEVO-Bench State Progress remains low. Camera-lookaway/return has only 16 tasks and weaker control/progress, while selected 20-second darkness examples and success galleries cannot replace long-duration, stratified evaluation.
- The 24-case V2V probes use one generation seed, and main ablations report point estimates without sufficient uncertainty analysis. Short-horizon matching to a same-source suffix does not establish physical evolution over arbitrary hidden durations.
- Data, curriculum, and architecture are not fully disentangled. The historical loss comparison is confounded by source weights, while cumulative data mixtures cannot isolate NeoVerse or any individual source.
- Camera/depth errors affect address supervision, and focal-only implementation plus learned V/O transformations do not replace exact geometry. Separate real/rendered loop evaluation and corpus-wide pose-quality auditing are needed.
- Realized unique training-video counts, hours, and source-exposure logs are not frozen. The 1419331 public manifest rows do not imply that many unique training videos. Several training/evaluation artifacts remain planned for the archival package, so reproducibility must be checked against what is actually released.
- More informative next steps would independently disable curriculum, PM-RoPE, and dynamic loss under matched data and compute, then test multiple seeds, long interruptions, and directly measurable physical state instead of adding selected visual examples.

## Related Work & Insights

- **vs Self Forcing / LongLive**: These primarily reduce autoregressive train–deployment mismatch and improve long-video quality. ReMind trains retrieval of older states when recent context is unreliable; the goals can be complementary.
- **vs WorldPlay**: WorldPlay-style spatial pathways emphasize geometric revisits. ReMind preserves original time and injects camera phases into one attention path. The matched dual-branch ablation and official HY-WorldPlay leaderboard entry are different comparison targets.
- **vs InSpatio-World / NeoVerse / MosaicMem**: These provide representations or retrieval tools for spatial/spatiotemporal consistency, whereas ReMind emphasizes dynamic recovery after interruption. NeoVerse also supplies rendered-loop training data here, so cumulative-mixture comparisons cannot isolate its contribution.
- **Research direction**: Treat reliable-anchor retrieval and duration-conditioned state advancement as separate objectives, test them with cache knockout and elapsed-time-evidence interventions, and then assess whether combining them genuinely improves hidden evolution.

## Rating

- Novelty: 4/5 — Event-graph curricula and pretraining-compatible joint addresses form a coherent approach without an explicit new physical-state mechanism.
- Experimental Thoroughness: 3/5 — Matched controls and negative probes are useful, but small samples, one seed, loss confounding, and long-duration failures remain.
- Writing Quality: 4/5 — Version 3 distinguishes protocols and causal boundaries clearly, although VLM column correspondence is inconsistent.
- Value: 4/5 — The work offers reusable dynamic-memory training and diagnostics for video models, with limited demonstrated state advancement.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] Out of Sight, Out of Mind? Evaluating State Evolution in Video World Models](https://en.papernotes.org/ECCV2026/video_generation/out_of_sight_out_of_mind_evaluating_state_evolution_in_video_world_models/)
- [\[NeurIPS 2026\] DynaTokens: Teaching Dynamics to Camera-Controlled Video Models at Test Time](https://en.papernotes.org/NeurIPS2026/video_generation/dynatokens_teaching_dynamics_to_camera_controlled_video_models_at_test_time/)
- [\[NeurIPS 2026\] RISE-Video: Can Video Generators Decode Implicit World Rules?](rise-video_can_video_generators_decode_implicit_world_rules.md)
- [\[NeurIPS 2026\] Addressable Memory for Video World Models](addressable_memory_for_video_world_models.md)
- [\[NeurIPS 2026\] OmniMem: Scalable and Adaptive Memory Retrieval for Long Video Generation](omnimem_scalable_and_adaptive_memory_retrieval_for_long_video_generation.md)

</div>

<!-- RELATED:END -->

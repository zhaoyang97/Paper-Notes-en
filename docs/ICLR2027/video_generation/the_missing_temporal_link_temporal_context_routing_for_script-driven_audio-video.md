---
title: >-
  [Paper Note] The Missing Temporal Link: Temporal Context Routing for Script-Driven Audio-Video Generation
description: >-
  [ICLR 2027][Video Generation][Temporal Context Routing] Parameter-free additive cross-attention temporal routing and a 0.1 s coarse-to-fine script pipeline cut Shot Boundary MAE by 96% (1.11 s to 0.042 s) and raise Dialogue Acc@0.5s from 28.3% to 84.1% on LTX-2.3.
tags:
  - ICLR 2027
  - Video Generation
  - Temporal Context Routing
  - Joint Audio-Video Generation
  - Script-Driven Generation
date: 2026-12-19
content_hash: b409dd4761169d77
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video/) for clean math rendering, diagrams, and cross-venue search.

# The Missing Temporal Link: Temporal Context Routing for Script-Driven Audio-Video Generation

**Conference**: ICLR 2027  
**arXiv**: [2609.02367](https://arxiv.org/abs/2609.02367)  
**OpenReview**: [https://openreview.net/forum?id=c0FkT35ydc](https://openreview.net/forum?id=c0FkT35ydc)  
**Area**: Video Generation  
**Keywords**: joint audio-video generation, script-driven generation, temporal context routing, multi-shot generation, cross-attention bias  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video/](https://en.papernotes.org/ICLR2027/video_generation/the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video/)  

## TL;DR
This paper introduces Temporal Context Routing (TCR), a parameter-free, duration-normalized additive cross-attention bias paired with a coarse-to-fine 0.1 s script-refinement pipeline, mapping shot and dialogue timestamps directly onto the shared audio-video timeline to reduce Shot Boundary MAE by 96% (from 1.11 s to 0.042 s) and raise Dialogue Acc@0.5s from 28.3% to 84.1% over LTX-2.3 on 200 test scripts.

## Background & Motivation
Joint audio-video generation has advanced rapidly, moving from early dual-denoiser designs like MM-Diffusion and AV-DiT to large interacting-stream models such as JavisDiT, Ovi, JoyAI-Echo, and LTX-2 that synthesize visually compelling, lip-synced clips from text. As base quality matures, real-world production workflows such as short-form drama and advertising increasingly demand script-driven generation: rather than a monolithic caption, the model receives a structured screenplay decomposed into timed shots, spoken dialogue lines, recurring entity references, and clip-wide global context.

Existing joint generators, however, suffer from a subtle temporal gap when conditioned on structured scripts. Although their video and audio towers are aligned to each other on a shared temporal axis through audio-video cross-attention, the shot boundaries and dialogue intervals specified in the script are serialized purely as text tokens without any explicit binding to either modality's latent time coordinates. As a result, generated video and audio can remain mutually synchronized while jointly drifting off the script timeline—missing or delaying shot cuts and speaking dialogue at the wrong times. Meanwhile, prior localized or multi-shot temporal controllers (e.g., Presto, ShotAdapter, MultiShotMaster, TIE) operate only on the visual stream and cannot independently route overlapping shot descriptions and dialogue lines that span across shot cuts.

Closing this gap requires solving three coupled constraints: shot and dialogue prompts overlap freely and therefore cannot share a single rigid temporal partition; accurate timing supervision cannot be taken directly from coarse LLM annotations; and injecting temporal control must not distort the pretrained text, query, or key geometry that underpins visual fidelity and audio-visual sync. The authors extend temporal alignment from two parties (video and audio) to three (video, audio, and script) via a lightweight logit-level operator. **Core idea: strip explicit timestamps out of the text encoder, compute a parameter-free, duration-normalized Gaussian routing bias from each token's parent prompt interval, and add it directly to both video-text and audio-text cross-attention logits while training with LoRA on multi-shot drama clips refined to a 0.1 s grid via PySceneDetect and WhisperX.**

## Method

### Overall Architecture
TCR is built on top of LTX-2.3, a 22B-parameter joint audio-video foundation model whose video and audio towers exchange information through audio-video cross-attention and consume text via separate video-text and audio-text cross-attention modules. Given a structured script of target duration $T$, a temporal compiler removes all numeric timing fields from the text stream and compiles a token-level interval map aligned with the shared text representation. During both LoRA fine-tuning and inference, TCR evaluates a duration-normalized routing bias at the physical timestamps (in seconds) of video and audio latent queries and adds it to the semantic cross-attention logits in both towers, leaving self-attention, audio-video cross-attention, and pretrained query/key projections intact.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Structured Script<br/>(Reference / Shot / Event / Global + time_range)"] --> B["Structured Script & Temporal Compilation<br/>Strip time fields and align intervals to tokens"]
    B --> C["Shared Text Encoding<br/>(Semantic tokens only)"]
    B --> D["Token Timing Map<br/>(Start/end seconds; sentinel for special tokens)"]
    D --> E["Temporal Context Routing (TCR)<br/>Duration-normalized additive Gaussian bias"]
    C --> F["Video-Text & Audio-Text Cross-Attention<br/>Semantic logits + routing bias + padding mask"]
    E --> F
    F --> G["LTX-2.3 Dual-Tower Denoising & AV Sync<br/>(LoRA-only fine-tuning, flow matching)"]
    H["Coarse-to-Fine Data Construction<br/>Silence slicing -> Gemini schema -> 0.1s refinement"] -->|Fine-grained temporal supervision| G
    G --> I["Timeline-Aligned Synchronized Audio-Video"]
```

### Key Designs

**1. Structured Script & Temporal Compilation: decouple timestamps from text encoding and align them per token**

Leaving numeric ranges such as `[0.0, 2.3]` inside the prompt forces the text encoder to convey timing implicitly, which breaks down whenever multiple shots and cross-boundary dialogue lines coexist. Adapting the MTSS schema, the authors structure every clip into four conditioning streams—Reference (recurring people, scenes, objects), Shot (visual action and camera attributes), Event (temporally localized audio events, focusing on spoken dialogue), and Global (clip-wide scene, style, and audio context)—while omitting the Subtitle stream so burned-in text transcriptions do not leak into generation. Before text encoding, a deterministic compiler strips all `time_range` fields and uses character-to-token offsets to assign each token the interval of its parent prompt.

Interval assignment follows narrative scope: Shot and dialogue Event prompts keep their script intervals, Global covers $[0, T]$, and Reference intervals are compiled from the shots in which each entity appears, with repeated identifiers independently inheriting the interval of their local shot. Padding, tokenizer special tokens, and connector register slots receive a sentinel $(-1, -1)$ and zero routing bias. This guarantees that TCR receives the exact same semantic and timing information as text-serialized baselines while changing only how timing enters the conditioning pathway.

**2. Temporal Context Routing (TCR): parameter-free, duration-normalized additive bias for both modalities**

Although the video and audio towers operate on different latent grids, every latent query has a well-defined physical timestamp in seconds relative to the clip start (midpoints of temporal latent cells for video; hop-length and sample-rate patch positions for audio). For text token $j$ with interval $I_j = [s_j, e_j]$, TCR computes its center $c_j = (s_j + e_j)/2$ and radius $r_j = \max((e_j - s_j)/2, \epsilon)$ (with $\epsilon = 10^{-4}\text{ s}$ for degenerate spans), then adds a duration-normalized routing score to the cross-attention logits of modality $m \in \{v, a\}$:

$$
B_{ij}^m = -\beta \frac{(t_i^m - c_j)^2}{2 r_j^2}, \qquad L_{ij}^m = \frac{(\mathbf{q}_i^m)^\top \mathbf{k}_j^m}{\sqrt{d_m}} + B_{ij}^m + M_j
$$

where $M_j$ is the standard padding mask and sentinel tokens have $B_{ij}^m = 0$. Because $\exp(S_{ij}^m + B_{ij}^m) = \exp(S_{ij}^m)\exp(B_{ij}^m)$, TCR multiplicatively reweights unnormalized semantic attention weights without altering text embeddings or query-key geometry. Compared to hard interval masks that abruptly cut off context at boundaries or Interval RoPE that entangles duration into rotary query-key geometry, this additive formulation brings three advantages: overlapping shot and dialogue prompts are routed independently per token; normalizing by $r_j$ gives short and long intervals the exact same relative attenuation profile ($0$ at the center and $-\beta/2$ at either endpoint); and setting the endpoint retention ratio to $\varepsilon = \exp(-\beta/2) = 0.1$ analytically yields $\beta = 2\ln 10 \approx 4.605$, rounded to a single fixed $\beta = 5$ (8.2% endpoint retention) shared across all blocks, heads, and modalities with zero learnable parameters. Routing both Shot and dialogue prompts to both towers—rather than isolating them per modality—further strengthens cross-modal timing and lip sync.

**3. Coarse-to-Fine Data Construction: refine LLM scripts to a 0.1 s grid using visual cuts and word-level speech alignment**

An exact routing operator cannot compensate for noisy timing labels during training. The authors build a three-stage pipeline to produce multi-shot supervision with cross-cut dialogue. First, clip boundaries are placed inside speech-band silence regions while preserving internal visual shot transitions, ensuring clips naturally contain multiple shots and dialogue spanning across cuts.

Second, Gemini (Gemini 3.1 Pro) annotates each clip under the predefined schema to generate Reference, Shot, Event, and Global descriptions along with coarse timestamps, preserving original spoken languages and stripping burned-in subtitles. Third, temporal refinement replaces coarse timestamps with localized measurements: PySceneDetect independently detects visual cuts, filtering out clips whose detected shot count disagrees with Gemini's count and substituting the detected boundaries in temporal order; WhisperX extracts word-level speech timestamps, monotonically aligning annotated dialogue lines to update their start/end times and resolving adjacent overlaps without forcing dialogue to align with shot boundaries. All refined timestamps are rounded to a $0.1\text{ s}$ grid, yielding 57,022 training examples from two short-drama collections.

### A Worked Example
Consider the two-shot clip of duration $T = 5.0\text{ s}$ in Appendix I: `SHOT_1` spans $[0.0, 2.3]\text{ s}$ ("`[PERSON_1]` turns to the door"), `SHOT_2` spans $[2.3, 5.0]\text{ s}$, and `DIALOGUE_1` spans $[1.7, 3.1]\text{ s}$ directly across the cut. After compilation, numeric time ranges are removed from text while tokens retain their parent intervals (`Global` spans $[0.0, 5.0]$). At $t = 2.0\text{ s}$, both `SHOT_1` ($c = 1.15\text{ s}, r = 1.15\text{ s}$) and `DIALOGUE_1` ($c = 2.4\text{ s}, r = 0.7\text{ s}$) receive strong routing weights in both towers, whereas `SHOT_2` ($c = 3.65\text{ s}, r = 1.35\text{ s}$) is heavily attenuated; once generation crosses the cut to $t = 2.4\text{ s}$, `SHOT_2` smoothly takes over visual guidance while `DIALOGUE_1` reaches its exact peak ($B = 0$), keeping speech continuous across the shot transition.

### Loss & Training
Because TCR adds no trainable parameters, training optimizes only LoRA adapters (rank 128, scale 128) on LTX-2.3 under the original joint audio-video flow-matching objective with an audio loss weight of 1. Optimization uses learning rate $10^{-4}$, 500 warm-up steps, cosine decay, and first-frame conditioning with probability 0.5 during training. Main results use the 7,000-step checkpoint (with 3k, 5k, and 9k checkpoints also evaluated in Appendix C). Inference runs without first-frame conditioning for 30 sampling steps, CFG scale 4.0 (using LTX-2.3's native conditional/unconditional branches with no extra CFG parameters), spatiotemporal guidance 1.0 at block 29, and $704 \times 1280$ resolution at 24 fps.

## Key Experimental Results

Evaluation is conducted on 200 held-out test scripts (640 Shot prompts and 441 dialogue prompts) with zero source-media ID or caption-hash overlap with training data. Metrics cover visual quality (VBench Imaging Quality IQ and Aesthetic Quality AES), shot timing (Shot Boundary MAE, Shot IoU, Exact Shot-Count Accuracy), dialogue timing (Dialogue Acc@0.5s), speech fidelity (Whisper-large-v3 WER), and audio-visual sync (SyncNet Sync-C and 1-frame Offset Accuracy at 24 fps).

### Main Results
Table 1 compares TCR end-to-end against open-source video and joint audio-video generators on the 200 test scripts (all baselines receive timing serialized in text, without first-frame conditioning):

| Method | IQ ↑ | AES ↑ | Shot B-MAE (s) ↓ | Shot IoU ↑ | Shot Count Acc (%) ↑ | Dialogue Acc@0.5s (%) ↑ | WER (%) ↓ | Sync-C ↑ | Off. Acc (%) ↑ |
|--------|------|-------|------------------|------------|----------------------|-------------------------|-----------|----------|----------------|
| Wan2.2 (video only) | 0.6820 | 0.5150 | 2.31 | 0.422 | 9.0 | - | - | - | - |
| OVI | 0.6640 | **0.5602** | 1.84 | 0.457 | 17.0 | 8.6 | 56.9 | 2.37 | 17.2 |
| JoyAI-Echo | 0.6680 | 0.5167 | 1.81 | 0.464 | 15.5 | 23.2 | 11.9 | 2.71 | 7.3 |
| LTX-2.3 (backbone) | 0.6819 | 0.5354 | 1.11 | 0.532 | 36.0 | 28.3 | 14.0 | 2.55 | **31.2** |
| **TCR (ours)** | **0.7032** | 0.5477 | **0.042** | **0.957** | **93.0** | **84.1** | **8.48** | **2.78** | 30.5 |

In Appendix B, TCR is also compared against three specialized silent multi-shot video generators via deterministic prompt adapters on all 200 test scripts: TCR (0.042 s B-MAE, 0.957 Shot IoU, 93.0% Count Acc) outperforms MultiShotMaster (0.054 s, 0.945, 79.0%), HoloCine (0.139 s, 0.859, 75.0%), and CineTrans (0.278 s, 0.849, 62.0%) on every temporal metric while ranking second on IQ/AES. In a blinded pairwise human evaluation (28 participants, 16 sampled cases, ties in denominator), TCR wins on all five dimensions—shot timing, dialogue timing, script fidelity, audio-visual sync, and overall preference—earning 72.3% overall preference against LTX-2.3 and 83.9% against JoyAI-Echo.

### Ablation Study
Table 2 isolates the temporal operator under the same LTX-2.3 backbone, refined dataset, and LoRA training recipe, alongside ablations on prompt sharing and temporal refinement:

| Config | IQ ↑ | AES ↑ | Shot B-MAE (s) ↓ | Shot IoU ↑ | Shot Count Acc (%) ↑ | Dialogue Acc@0.5s (%) ↑ | WER (%) ↓ | Sync-C ↑ | Off. Acc (%) ↑ |
|--------|------|-------|------------------|------------|----------------------|-------------------------|-----------|----------|----------------|
| Intervals as text (auxiliary ref.) | 0.7010 | 0.5548 | 0.601 | 0.629 | 83.0 | 43.8 | 9.38 | 2.86 | 33.7 |
| Gaussian Interval RoPE | 0.6931 | 0.5450 | 0.113 | 0.915 | 92.0 | 82.8 | 10.64 | 2.67 | 24.5 |
| Hard interval mask | 0.7005 | 0.5510 | 0.108 | 0.902 | 92.0 | 83.7 | 9.32 | 2.71 | 26.0 |
| **TCR (full model)** | 0.7032 | 0.5477 | **0.042** | **0.957** | **93.0** | **84.1** | **8.48** | **2.78** | **30.5** |
| w/ separate A/V prompts | 0.7067 | 0.5548 | 0.047 | 0.953 | 91.5 | 82.1 | 8.86 | 2.71 | 29.3 |
| w/o refinement (coarse timing) | 0.7086 | 0.5460 | 0.375 | 0.715 | 83.0 | 37.6 | 9.22 | 2.67 | 30.4 |

### Key Findings
- **Smooth additive routing outperforms both text fine-tuning and alternative attention operators**: Even when fine-tuned on refined data, `Intervals as text` still suffers 0.601 s Shot B-MAE and 43.8% Dialogue Acc@0.5s. Among matched attention-level operators, TCR cuts Shot B-MAE by over 60% compared to Hard interval mask (0.108 s) and Gaussian Interval RoPE (0.113 s) down to 0.042 s (~1 frame at 24 fps), while also achieving the best WER (8.48%), Sync-C (2.78), and Offset Acc (30.5%)—showing that preserving pretrained Q/K geometry and smooth boundary decay matters for both timing and speech/sync quality.
- **Temporal refinement is the single largest supervision lever**: Replacing refined 0.1 s timestamps with coarse Gemini timestamps (`w/o refinement`) inflates Shot B-MAE nearly 9x (0.042 s to 0.375 s) and cuts Dialogue Acc@0.5s by more than half (84.1% to 37.6%), while leaving IQ/AES virtually unchanged.
- **Cross-branch prompt sharing improves audio-visual coordination**: Restricting Shot prompts to the video branch and dialogue prompts to the audio branch (`w/ separate A/V prompts`) barely affects shot B-MAE (0.047 s) but degrades Dialogue Acc@0.5s (-2.0 pp), WER, Sync-C, and Offset Acc, confirming that video needs dialogue timing for facial/lip cues and audio benefits from visual shot context.
- **Fast convergence with negligible quality trade-off**: TCR leads all matched operators on Shot B-MAE and Shot IoU across every evaluated checkpoint (3k, 5k, 7k, 9k steps), and relative variation in IQ/AES stays under 2.5% across all matched runs and ablations.

## Highlights & Insights
- **Zero-parameter logit routing for overlapping multimodal intervals**: Stripping timestamps from text and injecting a duration-normalized Gaussian bias directly into video-text and audio-text cross-attention logits avoids perturbing pretrained representations while allowing shots and cross-cut dialogue to overlap freely.
- **Principled derivation of routing strength $\beta$**: Rather than tuning $\beta$ heuristically per prompt, the authors parameterize it via an interpretable endpoint retention ratio $\varepsilon = 0.1$, yielding $\beta = 2\ln(1/\varepsilon) \approx 5$ that scales automatically across short and long intervals through radius normalization.
- **Broadly transferable operator and data recipe**: Both the timing-map additive bias and the silence-sliced, detector-and-aligner-refined annotation pipeline are architecture-agnostic and can be transplanted directly to Foley/music event control, talking-avatar choreography, or multi-stage embodied instruction following.

## Limitations & Future Work
- **Narrow audio-event scope**: While the structured script schema supports general audio Events, experiments focus almost exclusively on spoken dialogue in short-form dramas; overlapping multi-speaker interruptions, timed non-speech Foley effects, and beat-locked music cues remain untested.
- **Fixed symmetric Gaussian envelope**: Applying a single symmetric $\beta = 5$ profile across all prompt types and layers cannot distinguish crisp hard cuts from gradual cross-fades or ambient audio lead-ins; prompt-type-aware or asymmetric routing profiles are a natural next step.
- **Detector-filtered clips and long-horizon scaling**: Test scripts are filtered for Gemini-detector shot-count consistency, and absolute 1-frame Offset Acc (30.5%) remains bounded by the LTX-2.3 backbone (31.2%); extending to minute-long scripts with strict multi-character identity persistence remains open.

## Related Work & Insights
- **vs LTX-2 / OVI / JoyAI-Echo / JavisDiT**: Prior joint audio-video models focus on synchronizing the video and audio streams with each other while leaving script timestamps inside plain text; TCR closes the missing script-to-AV alignment link without altering audio-video cross-attention, slashing Shot Boundary MAE by 96%.
- **vs Presto / ShotAdapter / MultiShotMaster / CineTrans / HoloCine**: Existing multi-shot or localized temporal controllers target silent video streams and cannot independently route overlapping dialogue across cuts; TCR routes both modalities and still surpasses specialized multi-shot video generators on shot-timing accuracy.
- **vs Gaussian Interval RoPE / Hard Interval Mask / MTSS**: MTSS factorizes audio-visual scripts into Reference/Shot/Event/Global streams without a cross-modal routing operator, while hard masks create abrupt cutoffs and Interval RoPE perturbs Q/K geometry; TCR's additive logit bias outperforms both under controlled training.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pinpoints a genuine blind spot in script-driven joint audio-video generation and solves it with a remarkably clean, parameter-free routing bias.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning end-to-end AV models, specialized multi-shot video baselines, controlled operator comparisons, data/prompt ablations, and a 28-rater blinded user study.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, clear mathematical intuition for $\beta$, and transparent appendix documentation of schemas, metrics, and training trajectories.
- Value: ⭐⭐⭐⭐⭐ Directly actionable for controllable AI short dramas, advertising, and narrative video production, with both the routing operator and 0.1 s data-refinement pipeline easy to adopt.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] JavisDiT: Joint Audio-Video Diffusion Transformer with Hierarchical Spatio-Temporal Prior Synchronization](../../ICLR2026/video_generation/javisdit_joint_audio-video_diffusion_transformer_with_hierarchical_spatio-tempor.md)
- [\[ICLR 2027\] Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation](geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c.md)
- [\[ICLR 2027\] WeLike2Party! In-Context Motion Transfer for Multi-Human Image Animation](welike2party_in-context_motion_transfer_for_multi-human_image_animation.md)
- [\[ICCV 2025\] EfficientMT: Efficient Temporal Adaptation for Motion Transfer in Text-to-Video Diffusion Models](../../ICCV2025/video_generation/efficientmt_efficient_temporal_adaptation_for_motion_transfer_in_text-to-video_d.md)
- [\[ICLR 2026\] TPDiff: Temporal Pyramid Video Diffusion Model](../../ICLR2026/video_generation/tpdiff_temporal_pyramid_video_diffusion_model.md)

</div>

<!-- RELATED:END -->

---
date: 2026-10-29
content_hash: 6b8d0e4abce77a54
description: '[NeurIPS 2026][Video Generation][Streaming Video Generation] AdaState
  eliminates the frozen scene problem in streaming video diffusion by replacing static
  first-frame attention sinks with an adaptive latent state that is jointly denoised
  but never rendered, casting iterative denoising into an implicit recurrence carried
  by the KV cache to break the consistency-dynamics tradeoff.'
tags:
- NeurIPS 2026
- Video Generation
- Streaming Video Generation
- Autoregressive Diffusion
- Adaptive Latent State
- Attention Sinks
- Horizon-Weighted Distillation
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/adastate_self-evolving_anchors_for_streaming_video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/adastate_self-evolving_anchors_for_streaming_video_generation/) for clean math rendering, diagrams, and cross-venue search.

# AdaState: Self-Evolving Anchors for Streaming Video Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30349](https://arxiv.org/abs/2605.30349)  
**OpenReview**: [https://openreview.net/forum?id=elLf1P8oAQ](https://openreview.net/forum?id=elLf1P8oAQ)  
**Code**: [https://adastate.github.io](https://adastate.github.io)  
**Area**: Video Generation  
**Keywords**: Streaming Video Generation, Autoregressive Diffusion, Adaptive Latent State, Attention Sinks, Horizon-Weighted Distillation  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/adastate_self-evolving_anchors_for_streaming_video_generation/](https://en.papernotes.org/NeurIPS2026/video_generation/adastate_self-evolving_anchors_for_streaming_video_generation/)  

## TL;DR
AdaState eliminates the frozen scene problem in streaming video diffusion by replacing static first-frame attention sinks with an adaptive latent state that is jointly denoised but never rendered, casting iterative denoising into an implicit recurrence carried by the KV cache to break the consistency-dynamics tradeoff.

## Background & Motivation
Autoregressive video diffusion models generate continuous streaming video by sequentially producing chunks of frames, conditioning each chunk on previously generated content stored in a KV cache. In long-horizon generation, causal softmax naturally concentrates disproportionate attention mass onto the initial token positions—the widely documented attention sink phenomenon. Mainstream autoregressive frameworks, such as LongLive and Rolling Forcing, exploit this mechanism by permanently pinning the first frame's KV representation at position zero as a global scene reference. However, because this static anchor is the cleanest and most error-free entry in the cache, it attracts excessive attention throughout generation. As a consequence, scene composition and camera perspective remain locked to the initial viewpoint, systematically suppressing natural camera motion, environmental progression, and dynamic subject action in favor of static consistency.

Existing attempts to refresh the anchor fail to address this structural cause. Methods relying on exponential moving averages (EMA) over evicted frames, such as Reward Forcing and MemRoPE, progressively blur out high-frequency detail into an uninformative mean. Heuristic token replacement techniques like Rolling Sink periodically substitute raw cached frames into the sink slot, biasing the generator toward repeating past frames rather than developing novel visual content. Meanwhile, block-relativistic positional encodings such as Infinity-RoPE make token coordinates relative within sliding windows, yet retaining a static first frame leaves an absolute fixed point at position zero. All these approaches either preserve the frozen anchor or modify it through external, content-agnostic operations detached from the diffusion backbone's own generative distribution.

The core insight of this paper is that position zero should not be occupied by an unyielding visual snapshot, but by a recurrent latent variable that evolves dynamically with the video content under the diffusion model's own refinement process. **The core idea is to replace the static anchor with an adaptive latent state that is jointly denoised alongside content at each chunk but never decoded into pixels, turning multi-step denoising into an implicit recurrent transition function carried silently by the KV cache, optimized via horizon-weighted Distribution Matching Distillation (DMD).**

## Method

### Overall Architecture
AdaState is built upon a causal autoregressive video diffusion student (Wan2.1-T2V-1.3B) distilled from a bidirectional teacher (Wan2.1-T2V-14B) via DMD. At each generation step, the model takes a composite noise latent containing both $F$ content frames and $F_s$ hidden state frames ($F_s=1$), and denoises them jointly conditioned on a visible KV cache. Following multi-step flow matching denoising, the generated content frames are decoded by the VAE into output video frames and entered into a short-term sliding window, while the clean latent state is never rendered. Instead, its clean KV representation overwrites position zero in the cache, serving as the evolving scene anchor for subsequent chunks.

Because positions in the cache are indexed via block-relativistic RoPE, the entire sequence operates on relative time coordinates, removing any privileged time-zero anchor. Denoising itself acts as the state transition function and the KV cache acts as the state carrier, achieving recurrent long-horizon memory without requiring any external gating networks, SSM modules, or test-time backpropagation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Context: Previous State KV(s_{n-1}) & Sliding Content KV(x_c^{past})"] --> Joint["Joint State & Content Denoising<br/>Full cross-attention between noisy latents and visible KV cache"]
    Joint --> Split{"Denoised Output Routing"}
    Split -->|"Content Frames x̂_c^(n)"| Decode["VAE Decode to Video Frames<br/>Slide clean content KV into local window"]
    Split -->|"Adaptive State s_n (Unrendered)"| StateRec["State Recurrence & Cache Overwrite<br/>Write clean KV to position 0 as next-chunk anchor"]
    Decode --> Loss["Horizon-Weighted DMD Optimization<br/>Ramp loss weights across rollout to shape latent via content gradients"]
    StateRec --> Loss
```

### Key Designs

**1. Joint State & Content Denoising: Relativistic Context Modeling Without Distribution Shift**

To resolve the attention lock caused by static anchors without causing out-of-distribution artifacts, AdaState introduces an unrendered hidden latent $s \in \mathbb{R}^{F_s \times H \times W \times C}$ alongside content frames. For chunk $n$, the complete visible KV context $\mathbf{h}_n$ unifies clean past tokens and noisy live tokens across four distinct segments:

$$\mathbf{h}_{n} = \big[\;\underbrace{\mathrm{KV}(s_{n-1})}_{F_{s}}\;;\;\underbrace{\tilde{s}_{n}}_{F_{s}}\;;\;\underbrace{\mathrm{KV}(\hat{\mathbf{x}}_{c}^{(\text{past})})}_{W_{p}}\;;\;\underbrace{\mathbf{x}_{c}^{(n)}}_{F}\;\big]$$

Here, the cached state $\mathrm{KV}(s_{n-1})$ sits at position zero, followed by the live noisy state $\tilde{s}_n$, cached past content spanning $W_p$ frames, and the live noisy content $\mathbf{x}_c^{(n)}$ spanning $F$ frames. This configuration ensures that cached elements are entirely clean ($\sigma=0$) while live elements share identical diffusion noise levels, matching the pre-trained DiT's exact input assumptions. In conjunction with block-relativistic RoPE, the positional structure remains identical across all chunks, eliminating the artificial discontinuity where an absolute static frame was previously forced into a relative coordinate system.

**2. State Recurrence & Cache Overwrite: Repurposing Denoising as an Implicit Recurrent Transition**

To propagate evolving visual semantics without external state-space or RNN gating architectures, AdaState executes a joint flow-matching denoising step:

$$[s_{n},\,\hat{\mathbf{x}}_{c}^{(n)}] = G_{\theta}\big([\boldsymbol{\epsilon}_{s},\,\boldsymbol{\epsilon}_{c}]\,;\;\mathbf{h}_{n}\big),\quad \boldsymbol{\epsilon}_{s},\boldsymbol{\epsilon}_{c} \sim \mathcal{N}(0,I)$$

Once denoising finishes, content $\hat{\mathbf{x}}_c^{(n)}$ is decoded into displayable frames and pushed into the short-term cache window, whereas $s_n$ is carried forward silently by overwriting position zero:

$$\mathbf{h}^{(s)}_{n+1} = \mathrm{KV}(s_{n}),\qquad \mathrm{KV}(\hat{\mathbf{x}}_{c}^{(\text{past})}) = \mathrm{KV}(\hat{\mathbf{x}}_{c}^{(n-W_{p}+1:n)})$$

During cross-token attention, live content queries attend to position zero to recover long-range global scene context that has dropped out of the local sliding window. Concurrently, live state queries attend to the current content tokens, absorbing new visual developments (such as emerging lighting, terrain shifts, or new subjects) into the state. Because the state begins from pure independent Gaussian noise at each chunk, scene identity and progression must be actively synthesized through attention rather than passively copied, establishing a genuine recurrence where denoising acts as the transition operator.

**3. Horizon-Weighted DMD Optimization: Guiding Hidden Latents via Tail-Frame Gradient Concentration**

Because the adaptive state is never decoded, it receives no direct pixel reconstruction supervision or auxiliary loss. Under conventional uniform regression losses, early frames in an autoregressive rollout dominate the gradient updates because their inputs are relatively clean and easy to fit. However, as the rollout progresses, accumulated drift makes later frames increasingly dependent on the cached adaptive state at position zero. To align optimization pressure with state dependency, AdaState incorporates a linear ramp weight into the DMD distillation objective:

$$\mathcal{L} = \frac{1}{2}\sum_{i=0}^{N-1}w_{i}\left\|\hat{\mathbf{x}}_{i}-\left(\hat{\mathbf{x}}_{i}-\frac{S_{\text{fake}}(\hat{\mathbf{x}}_{i,t},t)-S_{\text{real}}(\hat{\mathbf{x}}_{i,t},t)}{\gamma}\right)_{\!\text{sg}}\right\|^{2},\quad w_{i}=1+\alpha\cdot\frac{i}{N-1}$$

where $\hat{\mathbf{x}}_i$ is the predicted clean frame, $S_{\text{real}}$ and $S_{\text{fake}}$ represent the teacher and critic networks, and $\alpha$ dictates the ramp slope. By scaling up the gradient weight on downstream frames, the optimizer forces the model to shape the latent state $s_n$ specifically to support long-range continuity where eviction has removed the original prompt anchors. Gradients across chunk state boundaries are detached during training to maintain numerical stability and modular optimization.

### Loss & Training
Fine-tuning initializes from the Self-Forcing DMD checkpoint on Wan2.1-T2V-1.3B with a 14B teacher. Training executes full autoregressive rollouts of 21 frames (7 chunks of $F=3$ frames with $F_s=1$ state frame and $W_p=3$ cached frames) over 1000 iterations using AdamW on two H200 GPUs. The generator learning rate is $2 \times 10^{-6}$ and the critic learning rate is $4 \times 10^{-7}$. The loss slope $\alpha$ is configured based on the deployment regime: $\alpha=2$ for standard within-horizon generation (5 seconds) and $\alpha=4$ for extreme long-horizon rollouts (30 seconds, 120 frames), where penalizing tail drift preserves visual integrity.

## Key Experimental Results

### Main Results
AdaState is evaluated against baseline paradigms spanning: no persistent anchor (Self-Forcing, CausVid, Causal Forcing), static anchor (LongLive, Rolling Forcing, Infinity-RoPE), and EMA/heuristic anchor updates (Reward Forcing, MemRoPE, Rolling Sink) on MovieGenBench prompts at 5s (21 frames, within horizon) and 30s (120 frames, $6\times$ horizon extrapolation):

| Anchor Paradigm | Method | 5s Dyn.↑ | 5s Total↑ | 5s VR(×10)↑ | 30s Subj.↑ | 30s Dyn.↑ | 30s Total↑ | 30s Consist.↑ |
|---|---|---|---|---|---|---|---|---|
| Non-autoregressive | Wan 2.1-1.3B | 0.609 | 0.823 | 0.664 | – | – | – | – |
| No persistent anchor | Self-Forcing | 0.635 | 0.832 | 0.806 | 0.972 | 0.392 | 0.794 | 0.224 |
| No persistent anchor | CausVid | 0.547 | 0.819 | 0.620 | 0.986 | 0.096 | 0.761 | 0.213 |
| No persistent anchor | Causal Forcing | 0.747 | 0.851 | 0.774 | 0.944 | **0.933** | 0.843 | 0.194 |
| Static anchor | LongLive | 0.393 | 0.806 | 0.840 | 0.983 | 0.373 | 0.801 | 0.255 |
| Static anchor | Rolling Forcing | 0.367 | 0.804 | 0.864 | **0.991** | 0.042 | 0.769 | 0.254 |
| Static anchor | Infinity-RoPE | 0.628 | 0.832 | 0.820 | 0.986 | 0.267 | 0.788 | 0.237 |
| EMA / Heuristic | Reward Forcing | 0.643 | 0.838 | 0.791 | 0.979 | 0.607 | 0.837 | 0.252 |
| EMA / Heuristic | MemRoPE | 0.622 | 0.836 | 0.798 | 0.974 | 0.718 | 0.848 | 0.249 |
| EMA / Heuristic | Rolling Sink | 0.508 | 0.822 | 0.812 | 0.977 | 0.402 | 0.807 | 0.252 |
| Adaptive (Ours) | **AdaState** | **0.828** | **0.860** | **0.868** | 0.959 | <u>0.922</u> | **0.865** | **0.259** |

### Ablation Study
Ablations on state size $F_s$, content window $W_p+F$, horizon weight slope $\alpha$, and the retention of a static sink at 5s (21 frames) demonstrate key architectural dynamics (Table 2):

| Configuration | Static Sink | $F_s$ | $W_p+F$ | $\alpha$ | Subj.↑ | BG↑ | Smooth↑ | Dyn.↑ | Aesth.↑ | Total Avg.↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| Multi-state, wide window | – | 3 | 9 | – | 0.971 | 0.964 | 0.984 | 0.602 | 0.623 | 0.811 |
| Single-state, wide window | – | 1 | 9 | – | 0.962 | 0.959 | 0.980 | 0.581 | 0.631 | 0.802 |
| Single-state, tight window | – | 1 | 6 | – | 0.965 | 0.956 | 0.981 | 0.734 | 0.627 | 0.829 |
| **AdaState (In-horizon)** | – | 1 | 6 | 2 | 0.961 | 0.953 | 0.980 | **0.828** | **0.630** | **0.842** |
| AdaState (Long-horizon) | – | 1 | 6 | 4 | 0.971 | 0.961 | 0.984 | 0.688 | 0.628 | 0.824 |
| Hybrid Sink + State | ✓ | 1 | 6 | 4 | **0.977** | **0.966** | **0.986** | 0.570 | 0.629 | 0.805 |

### Key Findings
- **Escaping the Consistency-Dynamics Tradeoff**: Existing baselines follow a strict diagonal: static anchors freeze camera and motion (Rolling Forcing drops to 0.042 dynamic degree at 30s), while anchor-free methods achieve motion at the expense of severe hallucination and context drift (Causal Forcing drops to 0.194 text consistency). AdaState is the only model populating the upper-right quadrant, achieving 0.922 dynamic degree while posting the highest overall consistency (0.259) and VBench total (0.865) at 30 seconds.
- **Proportional Design Rule**: Dynamics do not scale with absolute latent capacity. Expanding $F_s$ from 1 to 3 frames spreads attention mass over multiple slots and dilutes the singular anchor effect (dropping dynamics from 0.734 to 0.602). A compact content window ($W_p+F=6$) paired with a single state frame ($F_s=1$) concentrates attention mass at position zero most effectively.
- **Exclusion of the Static Sink**: Retaining a static sink alongside the adaptive state immediately drags dynamic degree down to 0.570. Softmax attention takes the path of least resistance by shortcutting to the pristine static reference, proving that eliminating the frozen anchor entirely is vital for dynamic scene evolution.

## Highlights & Insights
- **Repurposing Denoising as State Recurrence**: Rather than bolting external recurrent cells, SSM layers, or test-time training modules onto the architecture, AdaState discovers that pre-trained multi-step diffusion denoising inherently functions as a non-linear state transition operator when routed back through the KV cache.
- **Surfacing Accumulated Errors at the Anchor**: Static anchors serve as artificial shelters that absorb drifted context silently, preventing diffusion distillations from adapting to imperfect rollout conditions. Surfacing an evolving, imperfect latent at position zero forces the generator to build resilience against compound distribution shift.
- **Gradient Routing Without Explicit Supervision**: By applying a linear horizon ramp to the distillation loss, gradients propagating back from downstream frames naturally sculpt the unrendered state latent, training it to compress only the historical cues essential for future video progression.

## Limitations & Future Work
- **Single-Frame Latent Bottleneck**: The adaptive state capacity is currently restricted to $F_s=1$. While optimal for 30-second continuous rollouts, this narrow slot may face representational bottlenecks in complex multi-character narratives or drastic multi-scene story transitions.
- **Absence of Long-Term Explicit Memory**: Because the state continuously self-evolves, scenes that transition away and subsequently return to the initial location after long intervals may suffer from forgotten initial details, highlighting a promising avenue for combining adaptive anchors with structured external key-value stores.

## Related Work & Insights
- **vs. LongLive / Rolling Forcing**: Static anchor models preserve first-frame KV tokens permanently to avoid rollout collapse, sacrificing motion dynamics; AdaState preserves the attention sink mechanism at position zero while swapping its payload for a dynamic latent, preserving stability while unlocking camera and subject progression.
- **vs. MemRoPE / Reward Forcing**: Heuristic EMA averaging over evicted tokens causes high-frequency semantic blurring; AdaState reconstructs and denoises its state via the model's own generative parameters at every chunk.
- **vs. Thinking Tokens / CODI**: Unlike reasoning tokens in LLMs that persist only within a single forward pass, AdaState's unrendered latents persist across autoregressive generation chunks through physical KV cache overwriting.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant reformulation of attention sinks and multi-step diffusion denoising into a self-contained recurrent state machine.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 5s and 30s evaluations, detailed 10-dimension VBench breakdown, fine-grained ablation studies, and 40-annotator blind user studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous motivation, coherent mathematical derivations, and crystal-clear narrative structure.
- Value: ⭐⭐⭐⭐⭐ Completely open-source, highly lightweight fine-tuning (1000 steps on 2 H200 GPUs), and directly deployable across streaming video backbones.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SPIRAL: Self-Evolving Action-Conditioned Video Generation via Reflective Planning](https://en.papernotes.org/NeurIPS2026/video_generation/spiral_self-evolving_action-conditioned_video_generation_via_reflective_planning/)
- [\[ECCV 2026\] MemRoPE: Training-Free Infinite Video Generation via Evolving Memory Tokens](https://en.papernotes.org/ECCV2026/video_generation/memrope_training-free_infinite_video_generation_via_evolving_memory_tokens/)
- [\[NeurIPS 2026\] Ultra Flash: Scaling Real-Time Streaming Video Generation to High Resolutions](ultra_flash_scaling_real-time_streaming_video_generatio.md)
- [\[ICLR 2026\] Streaming Autoregressive Video Generation via Diagonal Distillation](../../ICLR2026/video_generation/streaming_autoregressive_video_generation_via_diagonal_distillation.md)
- [\[NeurIPS 2026\] LaMo: Self-Supervised Latent Motion Priors for Physical Realism in Video Generation](https://en.papernotes.org/NeurIPS2026/video_generation/lamo_self_supervised_latent_motion_priors_for_physical_realism_in_video_generati/)

</div>

<!-- RELATED:END -->

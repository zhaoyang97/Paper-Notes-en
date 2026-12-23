---
title: >-
  [Paper Note] Long-WAM: Scaling the Context of World-Action Models
description: >-
  [ICLR 2027][Robotics & Embodied AI][World-Action Models] Long-WAM pairs robot-domain autoregressive video pretraining with causal-to-causal IDM adaptation, streaming VAE, and NVFP4 edge acceleration, scaling RoboCasa GR-1 success from 63.3% to 78.7% at 19.2 s context while running at 107.4 ms on RTX 5090.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - World-Action Models
  - Context Scaling
  - Autoregressive Video Pretraining
date: 2026-12-19
content_hash: 18de505ebd417c0f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/long-wam_scaling_the_context_of_world-action_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/long-wam_scaling_the_context_of_world-action_models/) for clean math rendering, diagrams, and cross-venue search.

# Long-WAM: Scaling the Context of World-Action Models

**Conference**: ICLR 2027  
**arXiv**: [2610.10528](https://arxiv.org/abs/2610.10528)  
**OpenReview**: [https://openreview.net/forum?id=woSV2K2ZBG](https://openreview.net/forum?id=woSV2K2ZBG)  
**Area**: Robotics & Embodied AI  
**Keywords**: World-Action Models, Context Scaling, Autoregressive Video Pretraining, Asynchronous Real-Time Control, Edge Quantization Acceleration  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/long-wam_scaling_the_context_of_world-action_models/](https://en.papernotes.org/ICLR2027/robotics/long-wam_scaling_the_context_of_world-action_models/)  

## TL;DR
Long-WAM is a model-system framework for scaling the visual history of causal World-Action Models under real-time control budgets, pairing robot-domain autoregressive video pretraining and causal-to-causal IDM adaptation with streaming causal VAE encoding and NVFP4 edge acceleration to boost RoboCasa GR-1 success from 63.3% to 78.7% (0.0 to 19.2 s context) while achieving 107.4 ms end-to-end chunk latency on RTX 5090.

## Background & Motivation
Responsive robotic manipulation depends on perceiving how the physical scene evolves over time: a single image captures instantaneous object pose, yet leaves velocity, contact state, and multi-stage task progress ambiguous. World-Action Models (WAMs) bring generative video priors into closed-loop control, making visual history a natural conditioning signal, and recent systems such as DreamZero, LingBot-VA, and MemoryWAM expose historical frames via causal caches or memory modules. In practice, however, scaling history runs into a dual bottleneck: encoding and attending over longer prefixes increases inference latency and delays closed-loop reaction, while naively adapting bidirectionally pretrained video generators into causal WAMs does not guarantee that the policy can actually exploit longer context.

The underlying tension is twofold: **having access to historical frames is not the same as knowing how to predict the future from them, and conditioning on longer histories directly competes with real-time action handoff deadlines**. When a video backbone is pretrained bidirectionally (e.g., Wan2.2), causal temporal factorization must be learned from scratch during action adaptation, causing long-context gains to stall. Conversely, dropping test-time future video prediction to save latency (e.g., Fast-WAM) sacrifices foresight and temporal continuity during high-speed interception and asynchronous chunk transitions.

Long-WAM tackles both halves jointly: it first learns history-to-future dynamics via large-scale action-free autoregressive (AR) video pretraining on robot and egocentric videos, preserves that exact causal structure during action adaptation, and co-designs streaming observation encoding, pure asynchronous execution, and low-bit edge kernels to keep future-conditioned inference inside real-time limits. **Core idea: pretrain a robot-domain autoregressive video foundation (LongLive2.0-Robot) to supply a native causal dynamics prior, adapt it via predict-then-act inverse dynamics modeling (IDM), and pair streaming causal VAE with NVFP4 edge acceleration for real-time long-context closed-loop control.**

## Method

### Overall Architecture
Long-WAM co-designs a two-stage generative control pipeline with a real-time edge deployment stack. On the modeling side, it first continues autoregressive video pretraining on roughly 10,000 window-equivalent hours of robot and egocentric footage (LongLive2.0-Robot) to capture up to 30-second motion and interaction dynamics without requiring action labels; it then couples video and action experts asymmetrically so each control step first denoises future visual latents from observed history and then reuses their KV cache to denoise an action chunk. On the deployment side, a streaming causal VAE encodes incoming observations while the robot executes the previous chunk, pure asynchronous switching hands off chunks without blending, and W4A4 NVFP4 quantization plus device-specific kernel tuning accelerates inference on RTX 5090, DGX Spark, and Jetson AGX Thor.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Visual History + Instruction + Robot State"] --> B["Robot-Domain AR Video Pretraining<br/>LongLive2.0-Robot Causal Dynamics Prior"]
    B --> C["Causal-to-Causal World-Action Adaptation<br/>Partial Video Rollout (IDM) → Visual KV Reuse → Action Denoising"]
    C --> D["Streaming Causal VAE & Pure Async Execution<br/>Online Prefix Encoding + Blending-Free Handoff"]
    D --> E["NVFP4 Quantization & Edge Co-Acceleration<br/>W4A4 Video Expert + Online Softmax + Device Kernel Tuning"]
    E --> F["Real-Time Closed-Loop Robot Action Chunks"]
```

### Key Designs

**1. Robot-Domain AR Video Pretraining (LongLive2.0-Robot): Learning History-to-Future Dynamics Before Action Adaptation**

Bidirectionally pretrained video backbones provide strong appearance priors but never learn causal history-to-future factorization during pretraining, leaving downstream causal WAMs unable to capitalize on extended prefixes. LongLive2.0-Robot continues training from LongLive-2.0's 16-second AR checkpoint on 2,294,889 text-and-image-to-video samples (roughly 10,000 window-equivalent hours) drawn from RoVid-X, AgiBot World, EgoDex, EgoVerse, and VITRA, extending sequence length up to 30 seconds. Because supervision is purely video-based, the model aggregates physical interaction priors across diverse robot embodiments and human egocentric views without requiring a unified action space.

Pretraining uses sequence-parallel block-causal teacher forcing so every noisy target chunk is supervised in parallel conditioned on its ground-truth prefix while the initial conditioning frame stays clean and outside the loss. To counter rollout drift over long horizons, the authors retain SVI-style error recycling: buffered model errors are injected into the historical context, target latent, and sampled noise, while the flow-matching velocity target remains anchored to the uncorrupted target latent $z_i$:

$$\mathcal{L}_{\mathrm{TF\text{-}AR}}=\mathbb{E}\!\left[w(\sigma_{i})\left\|v_{\theta}(x_{i}^{\sigma_{i}},\sigma_{i}\mid h_{<i},c)-(\bar{\epsilon}_{i}-z_{i})\right\|_{2}^{2}\right]$$

where $x_i^{\sigma_i}=(1-\sigma_i)\bar{z}_i+\sigma_i\bar{\epsilon}_i$ is the perturbed noisy input, $h_{<i}$ is the perturbed history prefix, and $c$ is the language prompt. This objective trains the foundation to self-correct rollout errors, enabling coherent task-conditioned predictions of grasping, drawer pulling, pouring, and cloth folding from a single image and instruction.

**2. Causal-to-Causal World-Action Adaptation (IDM): Conditioning Actions on Partially Denoised Future Latents**

To preserve pretrained causal visual dependencies while grounding control in both past motion and anticipated outcomes, Long-WAM couples video and action experts asymmetrically in an inverse dynamics modeling (IDM) interface. Video queries attend only to their own and earlier visual blocks (never to action tokens), whereas action queries attend to clean observed history $Z_t^-$, predicted future latents $\widetilde{Z}_t^+$, and the entire noisy action chunk. At control step $t$, the video expert runs 4 flow-matching steps (V4) from Gaussian noise but **stops at noise level $\sigma_\star=0.9$ without decoding to pixels**, prefilling a layer-wise visual KV cache $\mathcal{K}_t$ that the action expert reuses across all action-denoising steps to output an $H$-step action chunk $\widehat{\mathbf{A}}_t$:

$$\widetilde{Z}_{t}^{+}=\operatorname{Rollout}_{\theta,\sigma_{\star}}(\epsilon^{v}\mid Z_{t}^{-},c,q_{t}),\quad \mathcal{K}_{t}=\operatorname{Prefill}_{\theta}(Z_{t}^{-},\widetilde{Z}_{t}^{+};c,q_{t},\sigma_{\star}),\quad \widehat{\mathbf{A}}_{t}=\operatorname{Denoise}_{\psi}(\epsilon^{a}\mid \mathcal{K}_{t},c,q_{t})$$

Compared with omitting future prediction (w/o V) or joint video-action co-denoising (CoD), IDM supplies an explicit future interaction representation before action generation while avoiding pixel synthesis and redundant visual computation. Because the latest proprioceptive state $q_t$ is appended to conditioning tokens in both experts and influences visual features across layers, Long-WAM restricts visual KV reuse to within a single decision solve rather than carrying stale caches across decisions.

**3. Streaming Causal VAE & Pure Asynchronous Execution: Cutting Post-Trigger Latency Without Losing Continuity**

Long visual history helps only if the controller meets its handoff deadline. Long-WAM overlaps inference with robot execution: each chunk predicts $H$ steps, executes up to $R$ steps, and triggers the next solve at stride $S$, leaving an overlap window of $O=R-S$ steps and requiring $T_{\mathrm{ready}} \le O\Delta t$. Unlike prior asynchronous controllers that rely on trajectory blending or prefix guidance to prevent discontinuities, Long-WAM's consecutive chunks naturally agree over the overlap thanks to temporally smooth LongLive2.0-Robot forecasts, allowing direct suffix switching with virtually no performance drop.

Shortening the overlap from 12 to 8 control steps reduces overlap RMSE roughly fourfold and jerk nearly threefold, but tightens the handoff deadline. To support later triggers without stalling the robot, Long-WAM replaces full-window re-encoding with a streaming causal VAE that encodes incoming observation frame groups while the robot executes. Once triggered, only the few remaining frames need encoding before concatenation and latent normalization, preserving the freshest observation while eliminating accumulated idle time.

**4. NVFP4 Quantization & Edge Co-Acceleration: Keeping Visual Imagination Under a 100 ms-Class Budget**

To make video-first IDM practical on edge hardware, Long-WAM layers shared optimizations with device-specific kernel tuning. Across all platforms, video-expert linear layers use W4A4 NVFP4 (4-bit weights and activations) for both generation and KV prefill, whereas action computation and KV storage stay in BF16 to protect control precision. Because NVFP4 introduces small quantization kernels whose launch overhead can erase compute gains, it is paired with CUDA Graph replay and `torch.compile` (keeping stateful streaming VAE updates outside graph capture). Within each call, the runtime reuses denoising-invariant text/state KV, observed-video KV, and FP32 RoPE tables, quantizes shared Q/K/V inputs once, and merges attention over separate video and action KV buffers via online softmax without buffer concatenation:

$$m=\max(m_{v},m_{a}),\qquad \operatorname{Attn}=\frac{e^{m_{v}-m}u_{v}+e^{m_{a}-m}u_{a}}{e^{m_{v}-m}\ell_{v}+e^{m_{a}-m}\ell_{a}}$$

Device-specific tuning then adapts Quant/GEMM tile sizes, warps per block, pipeline stages, and VAE/attention backends to hardware limits: shape-specific dispatch on RTX 5090, compact buffers and single-wave SM occupancy on DGX Spark, and larger shared-memory GEMM tiles with smaller epilogue tiles to avoid register spills on Jetson AGX Thor. Together, these optimizations deliver 3.2×–4.1× end-to-end speedups over BF16 eager execution.

### Loss & Training
Pretraining LongLive2.0-Robot takes roughly 30,720 GPU-hours on 64 NVIDIA H100 GPUs. Downstream WAM adaptation trains on 16 GB200 GPUs using AdamW (peak learning rate $10^{-4}$, cosine decay, 5% warmup, BF16 precision, gradient clipping at 1.0). Adaptation runs two forward passes: a video flow-matching pass supervising noisy future latents conditioned on clean history, followed by an action flow-matching pass conditioned on a **detached** visual KV cache built from clean history and ground-truth future latents forward-noised to $\sigma_\star=0.9$, updating only the action expert and shared proprioceptive adapter under $\mathcal{L}=\lambda_v\mathcal{L}_{\mathrm{video}}+\lambda_a\mathcal{L}_{\mathrm{action}}$ with temporal validity masking over padded steps. In context-scaling sweeps, each context window is trained and evaluated as its own model, repeating the initial frame for missing early-episode history.

## Key Experimental Results

### Main Results

Summary of Long-WAM (IDM; up to 2.4 s context on LIBERO, RoboTwin 2.0, and DOMINO, and 19.2 s on RoboCasa GR-1) across four simulation benchmarks:

| Dataset | Metric | Ours (Long-WAM) | Prev. SOTA | Gain |
|---------|--------|-----------------|------------|------|
| LIBERO (4-suite Avg. / Long) | SR (%) ↑ | **99.5** / **99.5** | 98.5 / 98.5 (LingBot-VA) | +1.0 / +1.0 |
| RoboTwin 2.0 (Clean / Rand. / Avg.) | SR (%) ↑ | **94.7** / **94.2** / **94.4** | 94.0 / 94.2 / 94.1 (ABot-M0.5) | +0.7 / 0.0 / +0.3 |
| DOMINO (dynamic moving objects) | SR (%) / MS ↑ | **34.9** / **45.1** | 19.9 (Fast-WAM) / 35.0 (PUMA) | +15.0 SR / +10.1 MS |
| RoboCasa GR-1 Tabletop | SR (%) ↑ | **78.7** (19.2 s) | 67.1 (Cosmos Policy) | +11.6 |

Real-robot deployment and hierarchical planning results:

| Setting | Metric | Long-WAM | Baselines | Note |
|---------|--------|----------|-----------|------|
| Unitree G1 conveyor grasping (3.0→7.5 cm/s) | SR (%) ↑ | **100 / 100 / 95 / 90** | Fast-WAM: 75→0; $\pi_{0.5}$: 15→0 | Both baselines drop to 0% at 7.5 cm/s |
| Unitree G1 dynamic cup stacking (3 cm/s) | SR (%) ↑ | **95.0** (19/20) | Fast-WAM: 0/20; $\pi_{0.5}$: 0/20 | Requires interception, alignment, and nesting |
| YAM long-horizon tasks (>40 s, 3-task Avg.) | SR (%) ↑ | **81.7** (80/80/85) | — | Brick sorting, dumpling placement, bowl stacking |
| RoboCasa365 hierarchical control (50 tasks) | SR (%) ↑ | **54.4** (+GPT-6 Astra) | 30.5 ($\pi_{0.5}$+planner) / 25.2 (planner only) | Unchanged policy weights; +23.0 pt planner gain |

### Ablation Study

**Context length, video pretraining initialization, denoising strategy, and asynchronous execution:**

| Ablation Config | Metric | Note |
|-----------------|--------|------|
| GR-1 context sweep (LongLive2.0-Robot) | 0.0 s: 63.3% → 2.4 s: 66.3% → **19.2 s: 78.7%** → 38.4 s: 75.2% | +15.4 pts from 0→19.2 s; 38.4 s drops as mean training episode is 12.1 s (80.4% padding) |
| GR-1 video initialization (19.2 s) | LongLive2.0-Robot **78.7%** vs LongLive-2.0 76.7% vs Wan2.2 61.6% | Bidirectional Wan2.2 gains nothing from 2.4 s (61.7%) to 19.2 s (61.6%); AR lead widens to +17.1 pts |
| LIBERO-Long context & denoising mode | w/o V: 94.5% / CoD: 95.8% / **IDM (2.4 s): 99.5%** (0.0 s: 94.5%) | Explicit future latent prediction (IDM) beats w/o V by +5.0 pts |
| RoboTwin 2.0 sync vs pure async ($S=12, R=24$) | Long-WAM IDM: 94.4%→**94.2%** (RMSE 0.0246) | Fast-WAM drops 15.4 pts to 76.4%; LingBot-VA drops 45.5 pts to 46.7%; Long-WAM hits 95.0% at $S=16$ |

**Cumulative end-to-end latency acceleration across edge devices (V4/A4, including full observation VAE):**

| Optimization Stage | RTX 5090 (ms / Speedup) | DGX Spark (ms / Speedup) | Jetson AGX Thor (ms / Speedup) |
|--------------------|-------------------------|--------------------------|--------------------------------|
| BF16 eager baseline | 356.0 (1.0×) | 1342.8 (1.0×) | 1215.2 (1.0×) |
| + NVFP4 + CUDA Graph + compile | 172.4 (2.1×) | 686.4 (2.0×) | 762.4 (1.6×) |
| + Denoising-invariant reuse + shared input quant + online softmax | 126.9 (2.8×) | 419.9 (3.2×) | 468.2 (2.6×) |
| + Device-specific Quant/GEMM tuning + backend selection | **107.4 (3.3×)** | **328.2 (4.1×)** | **378.7 (3.2×)** |

### Key Findings
- **AR pretraining unlocks long-context scaling**: Under identical causal WAM adaptation, bidirectionally pretrained Wan2.2 shows zero net gain from 2.4 s to 19.2 s on GR-1, whereas robot-domain AR pretraining (LongLive2.0-Robot) gains +15.4 points from 0.0 to 19.2 s and expands its lead over Wan2.2 from +3.3 points (no history) to +17.1 points (19.2 s).
- **Optimal context length is task-dependent and bounded by data coverage**: LIBERO-Long saturates at 2.4 s (99.5%), while multi-stage GR-1 peaks at 19.2 s (78.7%); the dip at 38.4 s (75.2%) coincides with sparse real history where 80.4% of sampled frames are padding.
- **Explicit future latents improve both accuracy and asynchronous smoothness**: IDM not only leads on LIBERO-Long and dynamic interception (DOMINO and moving conveyors), it also keeps pure asynchronous execution within 0.2 points of synchronous control. With edge optimizations, V4/A4 runs in 107.4 ms on RTX 5090 (93.5% SR, 2.3× faster than Fast-WAM's 244.1 ms despite predicting video), and V2/A2 drops to 81.8 ms (92.5% SR).
- **Stronger memory-informed execution amplifies high-level planning**: Pairing an unchanged Long-WAM checkpoint with GPT-6 Astra on RoboCasa365 lifts Overall success by +23.0 points (31.4%→54.4%), outpacing the +13.6-point gain for $\pi_{0.5}$ (16.9%→30.5%), including 35.0% on Composite-Unseen tasks.

## Highlights & Insights
- **Separating history access from history utilization**: Controlled comparisons across three video initializations cleanly prove that causal attention masks alone do not yield long-context gains—autoregressive video pretraining is what teaches the model to turn longer histories into predictive control signals.
- **Using undecoded noisy latents ($\sigma_\star=0.9$) as an intermediate control representation**: Stopping video rollout at 4 steps without pixel decoding preserves the dynamics needed for dynamic interception and smooth async handoffs while running faster than video-free baselines, resolving the perceived speed-versus-imagination trade-off.
- **Full-stack algorithm-to-edge co-design**: Streaming causal VAE, W4A4 video / BF16 action precision partitioning, online-softmax KV merging, and per-device kernel tuning form a directly transferable deployment recipe for diffusion and flow-matching VLA/WAM policies.

## Limitations & Future Work
- **Fixed per-window models rather than test-time adaptive context**: Each context length is currently trained as a separate checkpoint, and scaling history 8× (2.4 s→19.2 s) increases RTX 5090 latency 3.2× (107.4→341.0 ms); a single policy that dynamically allocates context length at test time is a key next step.
- **Train-test future conditioning gap and long-episode data scarcity**: Action adaptation conditions on ground-truth future latents forward-noised to $\sigma_\star=0.9$ (retaining a small ground-truth residual) rather than model-generated rollouts, and the 38.4 s drop reflects the short 12.1 s average episode length in current datasets.
- **Systematic real-robot context-length sweeps remain open**: While real-world experiments validate dynamic interception and >40 s execution, full context-window sweeps (0–38.4 s) were conducted in simulation and remain to be profiled on physical hardware.

## Related Work & Insights
- **vs DreamZero / LingBot-VA**: Both adapt bidirectionally pretrained video backbones to causal control; Long-WAM shows that robot-domain AR video pretraining first yields substantially stronger long-context scaling and far better asynchronous stability (-0.2 vs -45.5 points on RoboTwin 2.0 compared with LingBot-VA).
- **vs Fast-WAM**: Fast-WAM drops test-time future video imagination for speed; Long-WAM keeps future latent prediction (IDM) yet runs 2.3× faster on RTX 5090 (107.4 vs 244.1 ms) via streaming VAE and NVFP4 acceleration, while achieving 95% vs 0% on dynamic cup stacking.
- **vs LingBot-VA 2.0**: LingBot-VA 2.0 jointly pretrains causal video and latent actions; Long-WAM decouples action-free cross-embodiment AR video pretraining from embodiment-specific action adaptation, making it easier to scale across heterogeneous human and robot video corpora.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pinpoints why long visual context fails in bidirectionally initialized WAMs and bridges predictive pretraining with real-time edge systems.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 4 simulation suites, RoboCasa365 hierarchical planning, two real robots, and three edge hardware platforms.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, tight model-system narrative, and transparent appendix analyses of training approximations, cache scope, and overlap trade-offs.
- Value: ⭐⭐⭐⭐⭐ Establishes an actionable pretraining and low-latency deployment blueprint for real-world long-context World-Action Models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] OpenWAM: An Open, Modular Exploration Towards Systematic World–Action Model Pretraining](openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai.md)
- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)
- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)
- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)
- [\[ICLR 2027\] CogWAM: Aligning Semantic Cognition with World Action Modeling via Event-Driven Interfaces](cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i.md)

</div>

<!-- RELATED:END -->

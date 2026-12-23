---
title: >-
  [Paper Note] Can Video World Models Track Unobserved World States?
description: >-
  [ICLR 2027][Video Generation][Video World Models] Uses an action-conditioned visual Shell Game (S5 analogue) to show standard pixel-supervised video backbones fail to extrapolate unobserved state tracking, and identifies negative-eigenvalue linear attention and nonlinear TTT fast weights as two working mechanisms.
tags:
  - ICLR 2027
  - Video Generation
  - Video World Models
  - State Tracking
  - Test-Time Training
date: 2026-12-19
content_hash: 9f1215759226fe3f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/can_video_world_models_track_unobserved_world_states/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/can_video_world_models_track_unobserved_world_states/) for clean math rendering, diagrams, and cross-venue search.

# Can Video World Models Track Unobserved World States?

**Conference**: ICLR 2027  
**arXiv**: [2608.30692](https://arxiv.org/abs/2608.30692)  
**OpenReview**: [https://openreview.net/forum?id=10hgMQcDFl](https://openreview.net/forum?id=10hgMQcDFl)  
**Area**: Video Generation  
**Keywords**: video world models, hidden state tracking, length extrapolation, linear attention, test-time training  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/can_video_world_models_track_unobserved_world_states/](https://en.papernotes.org/ICLR2027/video_generation/can_video_world_models_track_unobserved_world_states/)  

## TL;DR
By rendering the $S_5$ permutation word problem as an action-conditioned visual Shell Game, this paper shows that standard pixel-supervised video backbones fail to extrapolate unobserved world-state tracking, and identifies two mechanisms with a revisable carried state and expressive updates that succeed: negative-eigenvalue linear attention (GDN-neg reaching 95% accuracy at 30 swaps) and nonlinear test-time training fast weights (LaCT8 reaching 98% at 20 swaps).

## Background & Motivation
Recent video world models (such as Genie, Cosmos, and Matrix-Game) generate visually compelling rollouts, yet visual plausibility alone is insufficient for simulation and agentic planning. Real environments are partially observable: occluded object locations, out-of-view dynamics, and latent velocities determine future observations even when the current frame looks identical. In language modeling, state-tracking theory establishes that fixed-depth Transformers, standard state-space models (SSMs), and nonnegative-eigenvalue linear attention fall inside $\mathrm{TC}^0$ under log-precision assumptions and cannot solve the $\mathrm{NC}^1$-complete $S_5$ permutation composition problem at arbitrary lengths; LLMs circumvent this either through free-form chain-of-thought (CoT) tokens that expand serial depth or via recurrent transitions expressive enough to compose group elements.

Translating this to video world models exposes a sharper tension: standard diffusion and flow-matching objectives supervise only visible pixels. When identical cups are swapped over a hidden ball, the reconstruction loss gives output frames no reason to encode the ball's unseen position, preventing generated video chunks from acting as a CoT scratchpad. Meanwhile, a causal Transformer's KV cache is an append-only visual history that is never revised in place; reading and applying each swap consumes another layer of depth, so any fixed-depth backbone fails to generalize to longer chains. Increasing denoising steps does not help either, as iterative denoising adds no serial depth across chunks.

To decouple visual rendering from unobserved state composition, the authors introduce an action-conditioned visual Shell Game as a controlled visual analogue of swap-only $S_5$ state tracking and evaluate ~200M-parameter Wan-style video diffusion backbones trained solely with pixel-level supervision. **Core idea: reliable length extrapolation of unobserved world states under pixel supervision requires an in-place revisable state carried across chunks, an update rule expressive enough to compose hidden transitions (such as negative-eigenvalue Householder reflections in linear attention or online nonlinear feature-map updates in TTT fast weights), and an end-to-end gradient path from state writes to later reads.**

## Method

### Overall Architecture
The study evaluates sequence-mixing architectures on a shared ~200M-parameter action-conditioned latent video diffusion scaffold (width $D=1152$, frozen Wan 2.1 VAE with $8\times$ spatial and $4\times$ temporal compression) using length extrapolation ($N=5 \to 30$ swaps) and fixed random probe banks. Recurrent variants stack a temporal mixer, sliding-window softmax attention with 3D RoPE (SWA1 by default), and an FFN as residual sublayers with AdaLN conditioning on actions and diffusion timesteps, while pure-attention DiT baselines omit the temporal mixer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: initial reveal + action stream<br/>(200M Wan-style DiT + frozen VAE)"] --> B["Visual Shell Game & Evaluation Protocol<br/>1 swap = 1 chunk (5 latents / 960 tokens)"]
    B -->|linear recurrence branch| C["Negative-Eigenvalue Linear Attention<br/>widen β_t∈[0,2] for reflection updates"]
    B -->|test-time training branch| D["Nonlinear Fast Weights with Evolving Feature Maps<br/>LaCT SwiGLU updating W_0, W_2"]
    B -->|control & harder worlds| E["Explicit Scratchpad Control & Beyond-Action Extensions<br/>additive memory tokens / Maze & Block World"]
    C --> F["Final Reveal & Fixed-Bank Readout Probing<br/>length extrapolation N=5→30 & hidden-ball accuracy"]
    D --> F
    E --> F
```

### Key Designs

**1. Visual Shell Game & Evaluation Protocol: Decoupling rendering from $\mathrm{NC}^1$-complete state tracking**

Existing video benchmarks conflate visual fidelity with hidden-state reasoning, allowing models to achieve high PSNR via short-horizon shortcuts. The authors build a five-cup action-conditioned Shell Game ($256 \times 192$, Three.js/WebGL) with 13 discrete controls: $\binom{5}{2}=10$ pairwise swaps plus lift, lower, and no-op. Because the cups are identical and the camera is fixed, rendering cup motion does not require knowing where the ball is; the ball appears only in the opening reveal and final reveal. Each swap aligns with one autoregressive chunk of 5 latent frames ($960$ tokens), so an $N$-swap episode spans $N+3$ chunks ($20N+57$ pixel frames).

With $5 \times 10^N$ possible trajectories at length $N$, memorization is impossible. Models train from scratch only on $N=5$ swaps (8 chunks, 157 frames) and are evaluated on $N=5$ through $N=30$ (33 chunks, 657 frames) using a red-pixel detector on the final reveal frame (chance accuracy 0.20). To inspect whether internal states actually encode the hidden ball rather than merely storing visual history, the authors probe carried states with a fixed bank of $B=16$ shared random Gaussian vectors $p_m$—querying the KV cache via $\mathrm{Attn}(p_m, K_{\le t}, V_{\le t})$, reading matrix states via $S_t^\top p_m$, or evaluating fast weights via $f_{W_t}(p_m)$—and train linear classifiers to decode the hidden ball position across swap chunks.

**2. Negative-Eigenvalue Linear Attention: Unlocking Householder reflections for swap composition**

DeltaNet-style linear-attention layers—including Gated DeltaNet (GDN), GDN2, Gated Delta Product (GDP), and Kimi Delta Attention (KDA)—already maintain an in-place revisable matrix state $S_t$ updated via a generalized Householder transition:

$$S_t = (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$$

With unit-norm keys $k_t$, the transition $I - \beta_t k_t k_t^\top$ has a single non-identity eigenvalue $1 - \beta_t$. Conventional parameterizations restrict $\beta_t \in [0, 1]$, confining eigenvalues to $[0, 1]$ so the layer can erase and overwrite but cannot reflect, which prevents composing $S_5$ swaps at arbitrary lengths.

Widening the write strength to $\beta_t \in [0, 2]$ (denoted with `-neg`) spans the full eigenvalue range $[-1, 1]$, turning the transition at $\beta_t=2$ into an exact Householder reflection that implements a swap in one layer. Combined with spatial block-wise scanning across 8 layers (block sizes $[1,1,1,1,2,2,4,4]$) for parallelism and larger effective state, this single change enables linear-attention video backbones to learn permutation tracking purely from pixel supervision.

**3. Nonlinear Fast Weights with Evolving Feature Maps: History-dependent kernels via LaCT**

For autoregressive Transformers, the paper adopts LaCT, a large-chunk test-time training (TTT-KVB) layer that stores persistent per-layer state in the weights $W=(W_0, W_1, W_2)$ of a bias-free SwiGLU inner network updated once per clean chunk $\mathcal{C}_t$ and read by the next noisy chunk:

$$\phi_t(x) = \operatorname{silu}(W_{0,t} x) \odot (W_{2,t} x), \qquad f_{W_t}(x) = W_{1,t}\phi_t(x)$$

By default, LaCT updates its fast weights with a negative dot-product KV-binding loss $\ell_t^{\mathrm{dot}} = -\sum_{i \in \mathcal{C}_t}\langle f_W(k_i), v_i\rangle$ and row-wise weight normalization. Controlled ablations isolate three reasons this works. First, state tracking depends on updating $(W_0, W_2)$ to evolve the nonlinear feature map $\phi_t(x)$ and induce a history-dependent kernel: freezing $W_1$ retains almost full extrapolation, whereas freezing $(W_0, W_2)$ or replacing SwiGLU with a 1-layer linear MLP collapses to static-kernel additive linear attention and fails past $N=5$. Second, multi-head factorization matters more than raw state size: increasing the head count $H$ at fixed width $D$ shrinks total per-layer state ($3rD^2/H$) yet lets heads specialize between visual rendering and state tracking ($H=1,2$ fail; $H\ge 4$ extrapolate; $H=8$ is default). Third, the dot-product loss with weight normalization yields a stable, weakly constrained write space that outer training organizes around the hidden state, whereas chunked MSE (over 960 tokens) introduces a chunk-size-amplified multiplicative transition and ties fast weights too tightly to visible-frame reconstruction, failing even at $N=5$.

**4. Explicit Scratchpad Control & Beyond-Action Extensions: Testing normalization limits and observation-driven worlds**

To test whether the carried state must reside in weights, the authors evaluate an explicit token-space scratchpad of $M$ persistent memory tokens per layer updated additively across chunks ($M \leftarrow M + \Delta M$) via shared self-attention. Even $M=1$ lifts the at-chance SWA1 baseline to perfect $N=5$ accuracy and extrapolates to $N=10$, but every count from $M=1$ to $M=1024$ collapses to chance by $N=20$ as additive updates cause memory norms to explode—highlighting the regularization role of LaCT's weight normalization and bounded linear-attention transitions.

Beyond pure action-driven permutations, the paper explores two harder settings where state cannot be inferred from actions alone: a deterministic Memory Maze (where collision-free pose tracking reduces to an iterated sum in a virtually abelian subgroup of $\mathrm{SE}(2)$ in $\mathrm{TC}^0$, closing the local-action vs. global-pose gap, whereas enabling wall collisions forces visual correction of blocked moves) and Textured 3D Block World (using a framewise FloWM MAE-ViT VAE with no temporal compression, where blocks keep moving while the camera faces away, testing unactioned out-of-view dynamics).

### Loss & Training
All Shell Game models are trained from scratch for 200K steps on 30,000 five-swap episodes (8 chunks, 157 frames) using diffusion forcing and flow matching (shift $s=3$) with independent per-chunk noise levels and zero auxiliary supervision on the hidden ball. Optimization uses NorMuon (orthogonalized updates scaled by $0.2\sqrt{\max(d_{\mathrm{in}}, d_{\mathrm{out}})}\eta$ for linear matrices and AdamW for other parameters, base lr $\eta=2\times 10^{-4}$, batch size 16), which converges noticeably faster than AdamW. Attention, SSM, RNN, and linear-attention models use prefix context mixing with probability 0.5, while LaCT and scratchpad models interleave clean and noisy copies of each chunk so clean chunk $t$ updates the carried state read by noisy chunk $t+1$, preserving the gradient path from writes to later reads.

## Key Experimental Results

### Main Results
On the Shell Game, standard backbones (other than SWA1–SWA4) reach 1.00 accuracy at $N=5$ and maintain high visual fidelity, yet collapse toward chance (0.20) on longer chains; only negative-eigenvalue linear attention and multi-head nonlinear fast weights extrapolate. The table below summarizes the headline Shell Game extrapolation and fixed-bank probing results (Sections 4–5 and Appendix G) alongside the local-action Memory Maze and Block World benchmarks (Tables A4 and A5).

| Benchmark | Backbone | Key Metric 1 | Key Metric 2 | Note |
|---|---|---|---|---|
| Shell Game (extrapolation acc) | RNN / GRU / LSTM + SWA1 | $N=5$: 0.22 / 1.00 / 1.00 | $N=30$: 0.22 / 0.25 / 0.22 | Solve toy $S_5$ in 1 layer, fail to extrapolate in video |
| Shell Game (extrapolation acc) | Causal DiT (SWA7) / Mamba2 / GDN | $N=5$: 1.00 | $N=20\text{--}30$: near chance (0.20) | High PSNR despite failing hidden-state tracking |
| Shell Game (extrapolation acc) | GDN-neg + SWA1 | $N=5$: 1.00 | $N=30$: **0.95** | Negative eigenvalues unlock reflections, nearly solving task |
| Shell Game (extrapolation acc) | LaCT8 + SWA1 | $N=5/10$: **1.00 / 1.00** | $N=20/30$: **0.98 / 0.69** | Nonlinear fast weights; hits 1.00 at $N=10$ in 4 steps |
| Shell Game (probe $B=16$) | LaCT8 / GDN-neg | $N=5$: **0.87** / 0.70 | $N=10$: **0.78** / 0.46 | Well above other backbones, showing dedicated hidden state |
| Det. Memory Maze (collision, local 800F) | Causal DiT / Mamba2 / GDN | PSNR: 24.84 / 24.54 / 26.39 | SSIM: 0.884 / 0.863 / 0.878 | Blocked moves require visual correction; local action drops |
| Det. Memory Maze (collision, local 800F) | GDN-neg / LaCT8 (+ SWA1) | PSNR: **28.24** / **28.24** | SSIM: 0.895 / **0.906** | LaCT8 strongest overall (lowest LPIPS at 0.116) |
| 3D Block World (local 320F) | Causal DiT / Mamba2 / GDN / GDN-neg (SWA1) | PSNR: 20.21 / 21.32 / 21.52 / 21.36 | LPIPS: 0.1284 / 0.1060 / 0.1067 / 0.1037 | Standard SWA1 recurrent models drift on unseen objects |
| 3D Block World (local 320F) | LaCT8 + SWA1 | PSNR: **29.36** | LPIPS: **0.0288** | Large gain under SWA1 (SSIM 0.9791) |

### Ablation Study
Table 1 ablates LaCT8's inner architecture, trainable fast-weight subset, and inner binding objective on Shell Game state accuracy ($\mathrm{acc}@N$):

| Config (LaCT8 Variant) | $N=5$ | $N=10$ | $N=20$ | $N=30$ | Note |
|---|---|---|---|---|---|
| LaCT8 baseline | **1.00** | **1.00** | **0.98** | 0.69 | Full SwiGLU fast weights + negative dot-product loss |
| + 1-layer MLP | 1.00 | 0.23 | 0.23 | 0.13 | Collapses to static-kernel linear attention; no extrapolation |
| + Freeze $W_0, W_2$ | 1.00 | 0.14 | 0.30 | 0.16 | Updating readout $W_1$ alone fails completely past $N=5$ |
| + Freeze $W_1$ | 1.00 | 1.00 | 0.97 | 0.64 | Updating feature map $(W_0, W_2)$ preserves nearly full tracking |
| + Gradient ascent | 1.00 | 1.00 | 0.95 | **0.72** | Sign reversal absorbed by outer end-to-end training |
| + MSE loss | 0.22 | 0.16 | 0.22 | 0.22 | Chunked MSE unstable and overly tied to visible targets |

### Key Findings
- **Visual fidelity is decoupled from hidden-state tracking**: Sweeping diffusion sampling from 4 to 50 steps at $N=10$ leaves failing backbones near chance while maintaining high PSNR, confirming that iterative denoising does not add cross-chunk serial depth.
- **Evolving feature maps power LaCT's state tracking**: Freezing $(W_0, W_2)$ drops $N=10$ accuracy from 1.00 to 0.14, whereas freezing $W_1$ preserves 1.00 (and 0.97 at $N=20$), demonstrating that history-dependent kernel updates—not readout writes—enable $\mathrm{NC}^1$-hard tracking.
- **Formal expressivity does not guarantee learnability**: Vanilla RNN, GRU, and LSTM solve symbolic $S_5$ in a single layer through $N=1000$ yet fail to extrapolate inside the video diffusion stack; likewise, LaCT1 carries the largest state (~7.96M scalars/layer) and fails, while LaCT8 carries 8$\times$ less state (~0.99M scalars/layer) and extrapolates, pointing to head factorization and optimization dynamics over raw capacity.
- **Negative eigenvalues are not a universal fix**: On Memory Maze and 3D Block World, GDN-neg yields no consistent gain over GDN, indicating that observation-corrected transitions and unactioned out-of-view dynamics do not share the permutation-group structure of the Shell Game. On 3D Block World, widening local attention (Mamba2+SWA10 reaching 32.29 PSNR; Causal DiT SWA5 reaching 37.60 PSNR at 320F) has a larger impact than changing the recurrent update because abrupt 90-degree turns make recent frames less redundant.

## Highlights & Insights
- **A razor-sharp diagnostic benchmark**: Mapping $\mathrm{NC}^1$-complete swap-only $S_5$ onto a five-cup visual Shell Game eliminates visual shortcuts (identical cups) and memorization ($5 \times 10^N$ trajectories), cleanly separating "renders plausibly" from "tracks hidden state."
- **Surgical dissection of TTT-KVB mechanics**: Separately freezing $(W_0, W_2)$ versus $W_1$, flipping the inner gradient sign, and comparing dot-product against MSE losses provides rare mechanistic clarity on why nonlinear fast weights outperform static-kernel linear attention.
- **Fixed-bank probing for implicit memory**: Reading carried matrix states and fast weights with a shared bank of random Gaussian probes avoids interference from frame-rendering queries and offers a reusable diagnostic for any recurrent or fast-weight video model.
- **Honest scoping beyond algebraic permutations**: Testing deterministic/collision Memory Maze and Textured 3D Block World exposes where permutation-inspired linear-attention fixes stop helping and where visual state correction remains open.

## Limitations & Future Work
- **Synthetic tasks and single scale**: All experiments run at ~200M parameters with one flow-matching recipe on three synthetic 3D benchmarks; whether these mechanisms hold in billion-scale real-world video world models remains untested.
- **Training overhead and chunk-size tradeoff**: LaCT and explicit scratchpad models train markedly slower than attention or linear-attention baselines because clean/noisy interleaving doubles sequence length and fast-weight updates serialize across chunks without fused parallel kernels; larger chunks also push intra-chunk swap composition back onto fixed backbone depth.
- **General observation-corrected world states remain open**: Real environments require correcting state drift from visual observations (e.g., MuJoCo dynamics and wall collisions) and evolving unseen objects without actions, likely demanding advances in tokenization, full-rollout gradient paths, or objectives beyond visible-pixel reconstruction.

## Related Work & Insights
- **vs Merrill et al. (2024) & Grazzi et al. (2024) (state-tracking theory in sequence models)**: Prior work established $\mathrm{TC}^0$ limits on $S_5$ and negative-eigenvalue fixes for linear RNNs on symbolic inputs; this paper brings that lens to pixel-supervised video diffusion models, revealing both the absence of a visual CoT scratchpad and the learnability gap where nonlinear RNNs fail despite theoretical expressivity.
- **vs LaCT (Zhang et al., 2025a) & Liu et al. (2026b) (TTT-KVB analysis)**: LaCT introduced chunked nonlinear fast weights for long-video efficiency and Liu et al. connected linear TTT-KVB to linear attention; this work trains a TTT-KVB video model from scratch for the first time and proves via ablation that updating the nonlinear feature map $(W_0, W_2)$ is what unlocks $\mathrm{NC}^1$-hard tracking.
- **vs Self Forcing (Huang et al., 2025b) & Cosmos 3 (Aditi et al., 2026)**: Self Forcing trains on model-generated rollouts but detaches cached earlier chunks, cutting the gradient path needed to teach hidden-state retention; Cosmos 3 delegates reasoning to a separate autoregressive tower before diffusion rendering, whereas this paper probes the limits of keeping world state inside the video backbone itself.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic study bringing $S_5$ state-tracking theory to pixel-supervised video world models and cleanly separating rendering from hidden-state composition.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough coverage across 10+ backbones, fixed-bank state probing, surgical LaCT ablations, and three distinct world-modeling benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, disciplined exposition that honestly analyzes negative results (nonlinear RNNs, chunked MSE, collision mazes) alongside successes.
- Value: ⭐⭐⭐⭐⭐ Directly informs architecture, memory, and objective design for next-generation stateful video world models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Addressable Memory for Video World Models](../../NeurIPS2026/video_generation/addressable_memory_for_video_world_models.md)
- [\[ICLR 2027\] L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory](l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory.md)
- [\[ICLR 2027\] Learning the 4D World through Point Trajectory Forecasting](learning_the_4d_world_through_point_trajectory_forecasting.md)
- [\[ICLR 2027\] PhiZero: A World Model Built Around Physical Language](phizero_a_world_model_built_around_physical_language.md)
- [\[ICLR 2027\] Orbia: Do Generated Videos Form a Consistent 3D World?](orbia_do_generated_videos_form_a_consistent_3d_world.md)

</div>

<!-- RELATED:END -->

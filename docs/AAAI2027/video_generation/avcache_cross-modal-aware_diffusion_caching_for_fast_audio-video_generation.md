---
title: >-
  [Paper Note] AVCache: Cross-Modal-Aware Diffusion Caching for Fast Audio-Video Generation
description: >-
  [AAAI2027][Video Generation][Joint Audio-Video Generation] AVCache runs audio at every step and selectively refreshes video to accelerate LTX-2 by 2.28× and Ovi by 2.46×.
tags:
  - AAAI2027
  - Video Generation
  - Joint Audio-Video Generation
  - Diffusion Caching
  - Cross-Modal Attention
content_hash: a48c9f42f502fee1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/video_generation/avcache_cross-modal-aware_diffusion_caching_for_fast_audio-video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/video_generation/avcache_cross-modal-aware_diffusion_caching_for_fast_audio-video_generation/) for clean math rendering, diagrams, and cross-venue search.

# AVCache: Cross-Modal-Aware Diffusion Caching for Fast Audio-Video Generation

**Conference**: AAAI2027 (acceptance reported by the authors; not verified against an official list)  
**arXiv**: [2612.11383](https://arxiv.org/abs/2612.11383)  
**Area**: Video Generation  
**Keywords**: joint audio-video generation, diffusion caching, cross-modal attention, Kalman filtering, token selection  
**Web**: [https://en.papernotes.org/AAAI2027/video_generation/avcache_cross-modal-aware_diffusion_caching_for_fast_audio-video_generation/](https://en.papernotes.org/AAAI2027/video_generation/avcache_cross-modal-aware_diffusion_caching_for_fast_audio-video_generation/)  

## TL;DR

AVCache computes audio at every step, gates video recomputation on cross-modal drift, and refreshes only critical video tokens on some compute steps, speeding up LTX-2 and Ovi sampling by 2.28× and 2.46× on 600 JavisBench prompts while keeping synchronization scores close to those of the uncached models.

## Background & Motivation

LTX-2 and Ovi generate video and audio jointly with dual-stream diffusion transformers. The two sets of latents advance along the same denoising schedule, but their streams are not independent: cross-attention inside the blocks sends visual information to audio and sends sound information to video. Diffusion caching methods such as TeaCache and MagCache reuse slowly changing features across neighboring denoising steps. In a dual-stream network, however, stale features around a mouth or an instrument can reach the audio stream even when the global video output barely changes, putting sound and motion out of sync. Independent unimodal skip rules do not account for errors caused by exchanging those features.

The streams differ in both cost and dynamics. In the breakdown in Figure 1, the audio stream accounts for only 4.4% and 1.3% of per-step latency on LTX-2 and Ovi, respectively. Video is relatively stable in the middle of denoising, while audio continues to change. Early steps establish the scene and the structure of audio events; late steps refine the details. Neither end is well suited to the caching used in the middle. **Core Idea**: Run the inexpensive but rapidly changing audio stream at every step, use cross-modal risk to decide when to refresh the expensive video stream, and prioritize video tokens that matter to sound or are changing quickly.

## Method

### Overall Architecture

The model starts with independently sampled audio and video noise, predicts velocities for both streams along a shared schedule, and passes those velocities to the solver to update the latents before producing video with synchronized audio. AVCache changes neither the backbone weights nor the denoising schedule: it retains full computation at both ends, uses a coupling-preserving asynchronous schedule to keep audio and its visual conditioning active in the middle, and uses a cross-modal skip gate to decide whether to recompute video. When recomputation is triggered, selective critical-token compute schedules dense and partial updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Text and two noise streams<br/>Full warm-up compute"] --> B["Coupling-Preserving Asynchronous Schedule<br/>Compute audio at every step"]
    B --> C{"Cross-Modal Skip Gate"}
    C -->|Reuse| D["Reuse video and<br/>per-layer V2A residuals"]
    C -->|Recompute| E["Selective Critical-Token Compute<br/>Alternate dense and partial updates"]
    D --> F["Solver updates both latents"]
    E --> F
    F -->|Next middle-stage step| B
    F -->|End of middle stage| G["Full refinement compute<br/>Output video and audio"]
```

The diagram shows the sampling path. The gate also reads offline calibration tables, which are not training supervision. The gate uses the current audio output; the diagram indicates dependencies and branches, not the precise within-step call order for audio computation, gating, and recomputation.

### Key Designs

**1. Coupling-Preserving Asynchronous Schedule: Skip the video forward pass without cutting the audio-video link**

The warm-up covers the first 20% of steps, and refinement covers the last two. Both stages compute both streams in full; the coupling-preserving asynchronous schedule (CAS) only applies in the middle. A video reuse step skips the video network forward pass and approximates the current velocity output by adding the stored video residual to the current input. The solver still advances the video latent rather than freezing the entire stream at its anchor. The audio stream runs at every step because it is inexpensive and varies more over the trajectory.

Without fresh video features, the audio blocks cannot compute video-to-audio (V2A) cross-attention as usual. On video compute steps, AVCache stores the V2A output residual $\delta_l$ for each block. On a video reuse step it adds the stored residual to the current audio hidden state at each layer. This residual is the increment that attention contributes to the audio stream, not the full audio velocity or the video keys and values. Compared with storing stale video keys and values and recomputing attention with the current audio queries, this also avoids the attention computation itself. It preserves the route for visual conditioning but cannot update the stale visual information, which is the risk the gate needs to account for.

**2. Cross-Modal Skip Gate: Estimate both video drift and the cost of stale visual conditioning**

When the video network does not run, its true current output is unavailable, but the change in its input between consecutive steps can be measured. Figure 3 shows that the ratio of the $L_1$ norm of the output change to the $L_1$ norm of the input change evolves smoothly over short intervals. The Kalman filter models this ratio as a random walk: during warm-up, it resets the mean to the latest observation and the variance to 1. In the middle stage it carries the mean forward and increases the variance without an observation, then adjusts the mean by the Kalman gain when a dense step provides an observation. Multiplying the predicted ratio by the current input change and normalizing by the video output magnitude gives the one-step video drift estimate $E_t$. Appendix A introduces a forced full computation when the filter goes without observations for too long, and Appendix H.1 also specifies a cap of 5 consecutive reuse steps. Partial token updates do not serve as true filter observations.

Calibration uses different measurements for audio-to-video (A2V) and V2A. For A2V, the probe holds the previous step's video latent and timestep fixed, changes only the audio latent along the solver step, and divides the resulting $L_1$ video output difference by the total adjacent-step video output change to obtain $S_t^{\mathrm{a2v}}$. For V2A, the probe compares stale and fresh visual conditioning at the same step after a video compute anchor, divides the $L_1$ audio output difference by the total audio output change from the anchor, and averages the ratios over the 5 reuse ages following that anchor to obtain $S_t^{\mathrm{v2a}}$. Absolute changes depend on the prompt, but both ratios follow approximately stable timestep profiles in the middle and late stages for the tested backbones. The authors call this cross-modal coupling invariance and build the tables offline per backbone using 8 prompts disjoint from the evaluation set. No per-prompt perturbation probe is needed at sampling time.

Let $t_1$ be the most recent video compute step and $t_2$ the current step. The gate sums video drift and A2V risk over steps, and estimates V2A risk once from the change in audio output from the anchor to the current step (Equation 6):

$$
\mathcal{E}_{\mathrm{acc}} = \sum_{t\in(t_1,t_2]} (1+S_t^{\mathrm{a2v}}) E_t
+ \lambda_{\mathrm{v2a}} S_{t_1}^{\mathrm{v2a}}
\frac{\lVert O^a_{t_2}-O^a_{t_1}\rVert_1}{\lVert O^a_{t_1}\rVert_1}.
$$

Reuse is allowed only below the threshold $\tau$ and remains subject to forced refreshes. Here $O^a$ denotes the audio stream output, not decoded audio. Running the audio stream at every step makes the difference measurable. A2V uses a table lookup at each summed step; V2A uses the anchor's coefficient so that the audio drift already measured from the anchor is not counted repeatedly. The weight $\lambda_{\mathrm{v2a}}=1.5$ aligns the scales of the two normalized drifts. Appendix D sets it from the ratio of mean relative video and audio changes on the calibration trajectories, not by training the model.

**3. Selective Critical-Token Compute: Refresh sound-source regions and rapidly changing tokens first**

A video compute step need not run every token through the full stack. On the final warm-up step, the authors read V2A attention from empirically chosen middle layers, using audio queries and video keys. The audiovisual criticality score $C_i$ is the attention received by each video token, averaged over audio queries and selected layers (Equation 7). The map remains fixed throughout the middle stage. The other score, $A_i$, is the token's adjacent-step $L_1$ velocity-output difference divided by the previous velocity output's $L_1$ norm. This protects rapidly changing positions even if they receive little audio attention.

Normalize each score to sum to 1 across video tokens and take the larger of the two normalized scores as each token's recompute priority. Sort tokens from lowest to highest priority, reuse the longest prefix whose cumulative priority does not exceed a fraction $\rho$ of the total priority, and recompute the remaining tokens. Since each reused token contributes equally to the count, the cheapest prefix maximizes the number of reused tokens under the constraint (Equation 8). Thus $\rho=0.5$ caps the priority mass of the reused set; it does not prescribe reuse of half the tokens.

On partial updates, the active video queries attend to freshly computed active keys and values along with cached inactive ones in video self-attention. The old keys already have rotary position encoding (RoPE) applied at their original positions, so matched key-value pairs can be concatenated without restoring their original order. Text and cross-modal attention use only the active video tokens, which also refresh the per-layer V2A residuals. Inactive positions reuse cached outputs. The video self-attention KV cache is distinct from the cross-modal KV cache avoided in Design 1. Because the old KVs grow stale and the Kalman filter needs observations from full video output, ordinarily triggered compute steps alternate between dense and partial updates. Dense steps refresh the video KVs and provide observations to the filter.

### A Worked Example

Consider the two characters who take turns speaking in Figure 5 as an illustration of the sampling process, not a measured step-by-step trace. In the 40-step LTX-2 setting, the first 8 steps are dense, with V2A attention from middle layers recorded on the last warm-up step. On a later middle-stage step, if the risk stays below 0.25 and no mandatory refresh is due, AVCache approximates video velocity with the cached residual while the audio blocks still run and receive the stored visual increment.

If subsequent speech increases the audio output difference from the anchor, the V2A term consumes more of the risk budget. When the gate triggers a partial update, mouth tokens that receive audio attention or tokens with rapidly changing velocities are more likely to enter the active set, while stable background positions can be reused. A dense refresh restores full video computation. The final two steps compute both streams in full again to refine local details.

## Key Experimental Results

### Main Results

Selected columns from Table 1. The 600 JavisBench prompts are sampled uniformly across categories, and latency is measured on a single B300. Fidelity metrics compare cached samples with the uncached output of the corresponding backbone rather than with real paired audio and video. JavisScore measures temporal synchronization. The adapted TeaCache and MagCache baselines share a schedule for both streams gated by video error. TaylorSeer keeps separate caches but uses the same skip intervals; ToCa caches only video tokens.

| Backbone and config | Latency (s) ↓ | Speedup ↑ | PSNR ↑ | LPIPS ↓ | Mel distance ↓ | JavisScore ↑ |
|---|---:|---:|---:|---:|---:|---:|
| LTX-2 uncached | 26.41 | 1.00× | — | — | — | 0.203 |
| LTX-2 + MagCache | 11.80 | 2.24× | 23.25 | 0.178 | 2.075 | 0.186 |
| LTX-2 + AVCache | 11.58 | 2.28× | 25.84 | 0.119 | 0.719 | 0.196 |
| Ovi uncached | 129.8 | 1.00× | — | — | — | 0.200 |
| Ovi + MagCache | 53.9 | 2.41× | 26.02 | 0.113 | 1.285 | 0.197 |
| Ovi + AVCache | 52.8 | 2.46× | 29.06 | 0.084 | 0.551 | 0.201 |

Across 600 JavisBench prompts, AVCache reaches 2.28× and 2.46× speedups on LTX-2 and Ovi, with JavisScores of 0.196 and 0.201 versus 0.203 and 0.200 for the respective uncached backbones. Latencies are close to but not exactly matched with MagCache on either backbone. In supplementary Table S6, results on JavisDiT are interpolated to a matched 2.35× speedup: AVCache scores 0.197 on JavisScore versus 0.190 for MagCache. ToCa is omitted because it is incompatible with factored video attention.

### Ablation Study

Selected columns from the LTX-2 ablation in Table 2. The variants without the V2A residual, with a replacement for Kalman filtering, and without the coupling terms are tuned to match the full model's speedup. The other variants are not exactly speed-matched.

| Config | Speedup ↑ | PSNR ↑ | LPIPS ↓ | Mel distance ↓ | JavisScore ↑ |
|---|---:|---:|---:|---:|---:|
| Full model | 2.28× | 25.84 | 0.119 | 0.719 | 0.196 |
| Synchronous audio skipping | 2.30× | 24.06 | 0.166 | 1.091 | 0.189 |
| Without V2A residual | 2.28× | 25.02 | 0.128 | 1.693 | 0.186 |
| Recompute attention with stale V2A KVs | 2.17× | 25.88 | 0.119 | 0.709 | 0.196 |
| Replace Kalman filter with EasyCache-style estimator | 2.28× | 24.32 | 0.151 | 1.012 | 0.191 |
| Remove both coupling terms from the gate | 2.28× | 25.09 | 0.137 | 0.901 | 0.190 |
| Without interleaved dense refresh | 2.81× | 19.97 | 0.342 | 2.013 | 0.180 |
| Without partial token recomputation | 2.03× | 25.95 | 0.112 | 0.712 | 0.197 |

### Key Findings

- Removing the per-layer V2A residuals does not increase the reported speedup, but Mel distance grows from 0.719 to 1.693. Under an identical video schedule, supplementary Table S3 shows that recomputing attention with stale V2A KVs lowers Mel distance to 0.709 but adds 4.8 GB of peak memory and reduces speedup to 2.17×.
- Dense refreshes and partial updates play different roles. With only partial updates, the 2.81× speedup comes with substantial distortion in both streams. Without partial updates, fidelity is slightly better, but speedup falls to 2.03×. Table 3(a) also shows that at 2.28×, removing the attention score hurts PSNR more than removing the velocity score, while removing the velocity score hurts Mel distance and JavisScore more.
- On LTX-2, increasing $\tau$ from 0.25 to 0.40 raises speedup from 2.28× to 2.59× and reduces PSNR from 25.84 to 23.87. In Table 3(b), increasing $\rho$ from 0.5 to 0.9 adds only 0.05× to the speedup and lowers PSNR to 24.96, so relaxing the budget does not yield a free gain.

## Highlights & Insights

- The method caches the message passed between streams rather than replacing an entire stream with stale state. The inexpensive receiver still works on the current input, while the expensive sender is recomputed when the previous message is no longer reliable enough.
- Expressing the cross-stream perturbation relative to the total output change, rather than as an absolute magnitude, allows the tables to transfer across prompts. In the LTX-2 one-factor perturbations in supplementary Table S2, recalibrated curves retain a shape correlation of at least 0.97. This supports reuse within the tested settings, not sharing one table across backbones.
- A priority-mass budget is more informative than a fixed token fraction: if a small set accounts for most of the priority, many background tokens can be reused; when priority is diffuse, the same budget requires denser computation.

## Limitations & Future Work

- Training-free does not mean calibration-free. Each backbone needs offline trajectories and a choice of middle layers; the thresholds for LTX-2 and Ovi are 0.25 and 0.15, respectively. Evidence for stability across sampling settings comes primarily from a limited set of one-factor perturbations on LTX-2.
- Appendix E reports that LTX-2 peak memory rises from 40.8 GB without caching to 48.9 GB with AVCache, or 41.6 GB with partial recomputation disabled. The timing gains on a B300 cannot be directly extrapolated to devices with tighter memory or comparatively higher sparse indexing overhead.
- Appendix F reports that across eight clips, rank correlation between the frozen saliency map and the running mean of later probes declines from 0.90 at step 16 to 0.74 at step 32. Dense refreshes could detect shifting sound sources and re-estimate saliency on demand; longer clips with multiple sources would test whether this improves synchronization.

## Related Work & Insights

- **vs TeaCache / MagCache**: Their skip rules primarily reflect single-stream denoising redundancy. AVCache uses two directional coupling risks to redistribute recomputation, so stale visual conditioning in audio can trigger a video refresh even when the global video change is small.
- **vs TaylorSeer**: TaylorSeer forecasts future features from historical features. AVCache's Kalman filter forecasts a drift ratio for gating; it does not predict features to replace video tokens or attention outputs.
- **vs ToCa / ClusCa**: Token-wise caches also exploit spatial redundancy, but AVCache explicitly protects visual positions receiving more attention from audio queries. Its score targets audio-video alignment rather than selecting positions only from visual redundancy.

## Rating

- Novelty: 4/5. Combines modality asymmetry, bidirectional coupling estimates, and cross-stream residual caching in a single sampler.
- Experimental Thoroughness: 4/5. Three backbones and controlled ablations support the findings, but evidence on other hardware and longer multi-source scenes is limited.
- Writing Quality: 4/5. Calibration, gating, and partial compute are distinguishable; the exact ordering of within-step audio measurement and triggered recomputation could be clearer.
- Value: 4/5. Relevant to dual-stream generators dominated by video compute, subject to memory and calibration costs.

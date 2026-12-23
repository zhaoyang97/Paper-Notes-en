---
title: >-
  [Paper Note] Training-Free Hidden-State Refinement for Flow-Matching Image Generators
description: >-
  [AAAI 2027 (acceptance self-reported by the authors, not independently verified)][Image Generation][flow matching] Recomputing selected Transformer layers inside frozen flow-matching generators at chosen stages of sampling, with optional guidance along the resulting prediction difference, raises GenEval and DPG-Bench scores on the tested RAE generators, but the gains do not reliably carry over to VAE generators or the harder GenEval2 benchmark.
tags:
  - "AAAI 2027 (acceptance self-reported by the authors, not independently verified)"
  - "Image Generation"
  - "flow matching"
  - "text-to-image"
  - "hidden-state refinement"
  - "test-time compute"
  - "Loop Guidance"
content_hash: 4262577e819dba0f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_generation/training-free_hidden-state_refinement_for_flow-matching_image_generators/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_generation/training-free_hidden-state_refinement_for_flow-matching_image_generators/) for clean math rendering, diagrams, and cross-venue search.

# Training-Free Hidden-State Refinement for Flow-Matching Image Generators

**Conference**: AAAI 2027 (acceptance self-reported by the authors, not independently verified)  
**arXiv**: [2608.29160](https://arxiv.org/abs/2608.29160)  
**Area**: Image Generation  
**Keywords**: flow matching, text-to-image, hidden-state refinement, test-time compute, Loop Guidance  
**Web**: [https://en.papernotes.org/AAAI2027/image_generation/training-free_hidden-state_refinement_for_flow-matching_image_generators/](https://en.papernotes.org/AAAI2027/image_generation/training-free_hidden-state_refinement_for_flow-matching_image_generators/)  

## TL;DR

Recomputing selected Transformer layers inside frozen flow-matching generators at chosen stages of sampling, with optional guidance along the resulting prediction difference, raises GenEval and DPG-Bench scores on the tested RAE generators, but the gains do not reliably carry over to VAE generators or the harder GenEval2 benchmark.

## Background & Motivation

A flow-matching generator starts from noise and repeatedly asks the denoiser which way to move the current image latent. A finer outer sampling schedule asks that question more often but reruns the entire Transformer each time. Even if extra compute mainly improves object shape or attribute binding, adding outer steps cannot direct that compute to the layers or sampling stages responsible for those improvements. Guidance can amplify a direction in prediction space, but it first needs a useful reference direction.

Looped Transformers offer a different way to allocate that compute: hold the current latent, flow time, and text condition fixed, and let a layer read the hidden state it just updated. Reapplying the full residual can move the state too far, however, and recomputing every token at every depth and time is expensive. The important distinction is not simply running more forward operations; it is letting the same layer take a small step and then decide what to do next from the changed state.

**Core idea: recompute small residual updates in selected frozen denoiser layers during high-noise stages, and optionally use the difference between ordinary and looped predictions from the same model as a guidance direction.**

## Method

### Overall Architecture

The model takes random noise and a text prompt, not a degraded image to restore, and outputs a newly synthesized image. In each denoising call, Sampling-Progress Gating first checks whether the selected layer range should loop. Within active layers, Dense Token Loop recomputes all tokens, whereas Sparse Token Loop recomputes only selected tokens. Without Loop Guidance, the chosen path supplies the velocity directly; with guidance, its prediction is combined with the ordinary prediction before the same outer sampler advances the latent.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Latent + time + text"] --> G["Sampling-Progress Gating"]
    G -->|Active: choose one| D["Dense Token Loop"]
    G -->|Active: choose one| S["Sparse Token Loop"]
    A -->|Inactive or guidance reference| B["Ordinary velocity prediction"]
    D -->|Guidance on| L["Loop Guidance"]
    S -->|Guidance on| L
    B -->|Guidance reference| L
    D -->|No guidance| O["Original sampler advances"]
    S -->|No guidance| O
    B -->|Inactive| O
    L --> O
    O -->|At endpoint| I["Decode image"]
```

### Key Designs

**1. Sampling-Progress Gating: choose which calls and layers receive extra compute**

The gate uses the call index, not flow time: $s_i=i/(N-1)$, where $N$ is the number of denoising calls, $s_i=0$ is the noise endpoint, and $s_i=1$ is the data endpoint. This does not calibrate noise levels across schedules. The default window runs from the noise endpoint to progress $0.5$: high-noise stages exert more influence over subjects and layout, while later stages mainly remove residual noise and sharpen details. An inactive call follows the ordinary path; in an active call, only the contiguous layer range $[a,b]$ is looped.

The time window and layer range are independent controls. One determines where along the sampling trajectory to intervene; the other determines which features within a forward pass are changed. Scale-RAE uses inclusive layers $[12,27]$ by default, while the 615M proxy uses $[15,22]$. Those numerical indices are not a transferable rule across backbones.

**2. Dense Token Loop: replace one full residual update with several fresh estimates**

Let $R_j(Z;t,c)$ be layer $j$'s output minus its input $Z$, with $t$ and $c$ denoting the current flow time and text condition. Within one denoising call, the method first completes $K$ updates at the current layer and then passes the result to the next layer. It does not replay the entire layer range $K$ times:

$$
Z^{(r)}=Z^{(r-1)}+\frac{\lambda_{\mathrm{loop}}}{K}R_j(Z^{(r-1)};t,c),\qquad r=1,\ldots,K.
$$

The experiments set the total strength to $\lambda_{\mathrm{loop}}=1$, in which case $K=1$ recovers the ordinary layer. For $K>1$, the substeps do not just copy the initial residual: attention and the subsequent residual computation see the updated state at every round, so the resulting direction can change as well. The appendix interprets this as finite-time forward Euler integration of a per-layer residual dynamical system at fixed $t,c$. This inner integration uses a different time variable from outer sampling and does not require convergence to a fixed point.

**3. Sparse Token Loop: recompute selected tokens without freezing the others at initialization**

In every active call, each selected layer partitions the eligible tokens. The default samples uniformly, rounding up the selected fraction times the number of eligible tokens, and reuses the partition across that layer's rounds. Before looping, the complement residual is computed once. Each round recomputes the selected-token residual using the current sequence, adds the cached residual to the complement at the same step size, and merges the two groups in their original order.

The complement is thus neither removed nor left at its round-zero state. Attention for selected tokens constructs only their queries, but still obtains keys and values from the full updated context. This avoids repeated complement query, attention-output, and MLP computation, but not full-sequence key and value recomputation. The residual cache belongs to the current call, layer, and partition; it does not reuse features across denoising timesteps.

**4. Loop Guidance: amplify what looping changes in prediction space**

The ordinary and looped paths use the same latent, flow time, and condition, returning $v_{\mathrm{base}}$ and $v_{\mathrm{loop}}$. Loop Guidance (LG) treats their difference as a correction direction without modifying the hidden-state update itself:

$$
v_{\mathrm{lg}}=v_{\mathrm{base}}+g_{\mathrm{lg}}(v_{\mathrm{loop}}-v_{\mathrm{base}}).
$$

$g_{\mathrm{lg}}=0$ and $g_{\mathrm{lg}}=1$ recover the ordinary and direct looped predictions, respectively. A scale above $1$ extrapolates along the difference and can also amplify unfavorable components. Actual guidance requires both predictions and costs more than the looped path alone. Unlike classifier-free guidance (CFG), which compares conditional and unconditional predictions, LG compares ordinary and looped computation under the same condition. The two forms of guidance can be combined.

### A Worked Example

Under the default DiT2.4B loop policy, the first 13 of 25 calls activate looping. In one active call, the ordinary prefix runs up to layer 12, which takes four quarter-strength updates before passing its state to layer 13. This continues through layer 27, after which ordinary layers produce the velocity. With the main-table sparse path, each looped layer recomputes the selected 70% of tokens and applies a fixed residual to the others each round. The outer sampler receives only the final velocity: it does not insert four additional sampling steps. Calls past the gate endpoint return to the ordinary forward pass.

### Loss & Training

The evaluated method adds no training loss and updates neither the Transformer, the text-conditioning module, nor the latent autoencoder. The appendix separately describes an optional distillation pilot in which a frozen dense-loop teacher supplies target velocities on the student's own trajectory. It reports no quality or speed results for this pilot, so it is not evidence for the training-free method.

## Key Experimental Results

### Main Results

The table selects the two primary metrics from Tables 1–2. GenEval checks text alignment for objects and properties such as attributes, counts, and relations; DPG-Bench uses visual question answering to test fine-grained prompt requirements. Quality scores for DiT2.4B and the 615M proxy average seeds 42, 43, and 44; DiT9.8B uses matched seed 42 only. The 615M model is a DiffusionBench RAE-SigLIP2-B/DDT proxy, not the unreleased official RAEv2 text-to-image checkpoint.

| Model | Config | GenEval ↑ | DPG-Bench ↑ | Seconds/image ↓ |
|---|---|---:|---:|---:|
| Scale-RAE DiT2.4B | No loop | 0.4622 | 0.7727 | 1.2719 |
| Scale-RAE DiT2.4B | Dense Token Loop | 0.5582 | 0.8023 | 2.1331 |
| Scale-RAE DiT2.4B | Sparse Token Loop | 0.5426 | 0.7981 | 1.9043 |
| Scale-RAE DiT2.4B | Dense + LG (2.8) | 0.5732 | 0.8039 | 3.2343 |
| Scale-RAE DiT9.8B | No loop | 0.5321 | 0.8003 | 1.5609 |
| Scale-RAE DiT9.8B | Dense Token Loop | 0.5977 | 0.8178 | 2.6177 |
| Scale-RAE DiT9.8B | Sparse Token Loop | 0.5857 | 0.8206 | 2.2566 |
| Scale-RAE DiT9.8B | Dense + LG (6.0) | 0.6432 | 0.8264 | 3.9644 |
| 615M proxy | No loop | 0.3599 | 0.7220 | 0.8184 |
| 615M proxy | Dense Token Loop | 0.3759 | 0.7290 | 1.1273 |
| 615M proxy | Sparse Token Loop | 0.3653 | 0.7260 | 1.2203 |
| 615M proxy | Dense + LG (9.0) | 0.4384 | 0.7456 | 1.5187 |
| 615M proxy | Sparse + LG (6.0) | 0.4126 | 0.7394 | 1.6151 |

On DiT2.4B, dense Loop Guidance raises the three-seed mean GenEval score from 0.4622 to 0.5732 and DPG-Bench from 0.7727 to 0.8039, while increasing generation-call time from 1.2719 to 3.2343 seconds per image. Times are batch-1 H100 means that include the text model and sampling but exclude loading, tokenization, decoding, and writing. They are not end-to-end user latency.

A different comparison asks where to spend the compute budget rather than which method is faster at equal steps. In the separate single-seed results in Figure 1, 25-step DiT2.4B dense looping over $[12,19]$ reaches 0.5113 / 0.7942 in 1.7189 seconds, versus 0.4742 / 0.7738 in 2.3401 seconds for 50 steps without looping. This supports moving compute inside the denoiser in that setting; it does not make the main-table loop variants faster than their equal-step baseline.

### Ablation Study

This selection from Tables 3 and 9 uses DiT2.4B at seed 42, with 25 outer steps and layers $[12,27]$ fixed. Only the gate or loop count changes. Do not mix these baseline scores or timings with the three-seed main comparison.

| Config | GenEval ↑ | DPG-Bench ↑ | Seconds/image ↓ |
|---|---:|---:|---:|
| No loop (equivalent to $K=1$) | 0.4471 | 0.7656 | 1.3054 |
| Full schedule, $K=4$ | 0.5597 | 0.7987 | 2.9957 |
| First half, $K=2$ | 0.5180 | 0.7977 | 1.5949 |
| First half, $K=4$ | 0.5422 | 0.8007 | 2.1812 |
| First half, $K=8$ | 0.5376 | 0.8037 | 3.3537 |

### Key Findings

- Gating the first half reduces time relative to full-schedule looping, with slightly lower GenEval and slightly higher DPG-Bench. Increasing $K$ from 4 to 8 also improves only one primary metric. Table 10 likewise finds mid-to-late layers generally better than early layers on this backbone, but the two metrics do not share an optimal range.
- Sparse looping is faster than dense looping on both Scale-RAE models but slower on the 615M proxy. Gather/scatter, memory traffic, kernel launches, and synchronization can offset its arithmetic savings. The condition-aware and attention-aware selectors in Table 4 do not consistently beat random selection either.
- Comparisons at different CFG scales need separate baselines. In Table 18, DiT2.4B without looping at CFG 3 is faster and scores higher on both primary metrics than dense Loop Guidance at CFG 1. This does not negate same-CFG gains, but it makes tuning existing guidance an important baseline.

## Highlights & Insights

- Separating outer sampling calls from inner residual reevaluation makes it possible to test whether the budget of another whole forward pass is better spent at selected depths and sampling stages.
- The sparse path preserves global attention context while repeatedly computing full residuals for only a subset of tokens. This keeps both groups progressing through the loop rather than freezing unselected tokens, while making clear which work cannot be removed.
- In Appendix Table 20, recurrence outperforms single-pass residual scaling, layer skipping, and noise controls on both three-seed means, although the tuning budgets differ. That supports the value of reevaluation but does not show that it beats all single-pass interventions.

## Limitations & Future Work

- Transfer is mixed. Neither PixArt-alpha nor FLUX.2 improves both primary metrics with guidance in Table 5. On DiT9.8B in Table 14, GenEval2 falls from 0.1801 without looping to 0.1736 with dense looping and 0.1441 with Loop Guidance. Better-formed objects do not necessarily fix harder counting and spatial relations.
- Holding the latent fixed, Appendix Table 19 measures the cosine similarity between the loop correction and the conditional prediction minus its reference. The mean is positive on the tested RAE backbones and negative on the two VAE backbones. This diagnostic is not an image-quality metric and cannot attribute the difference to the autoencoder family: weights, architecture, precision, and schedules also differ.
- Settings come from exploratory benchmark sweeps, not held-out tuning. The larger model's main results use one seed, and evaluation emphasizes prompt alignment and learned preference. Future work could calibrate guidance on separate prompts, add distributional coverage and human evaluation, and benchmark both paths with matched fused kernels.

## Related Work & Insights

- **vs Training-Free Looped Transformers**: Both reuse frozen layer weights. This paper additionally asks where to place loops along a generation trajectory and how to use two predictions from the same generator for guidance.
- **vs Autoguidance and PAG**: Autoguidance uses a weaker prediction as a reference, while PAG constructs its reference through attention perturbation. Loop Guidance takes the same model's ordinary path as its reference and produces the difference through hidden-state reevaluation. The paper does not report a matched PAG comparison.
- **vs ToCa / SeaCache**: Those methods reuse features across outer timesteps to save computation. This cache operates within one layer of one call to make the added loop cheaper, not to replace the next denoising call.

## Rating

- Novelty: 4/5, for combining depth- and time-selective looping with prediction-space guidance.
- Experimental Thoroughness: 4/5, for covering schedules, runtime, transfer failures, and single-pass controls, with limited held-out tuning and seed coverage.
- Writing Quality: 4/5, for clearly distinguishing outer sampling from inner updates, although the main comparisons and historical sweeps need to be read with the appendix.
- Value: 4/5, for offering another way to spend inference compute in frozen generators and documenting where it does not generalize.

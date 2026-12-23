---
title: >-
  [Paper Note] Refinement Is Inherently Editable: Training-Free Prompt-to-Prompt Image Editing with Generative Refinement Network
description: >-
  [ICLR 2027][Image Generation][Training-Free Image Editing] RefineEdit adapts Generative Refinement Networks to training-free prompt-to-prompt image editing via source-anchored bit routing, adaptive spatial freezing, and finite bit locking, achieving top background preservation and CLIP alignment on PIE-Bench.
tags:
  - ICLR 2027
  - Image Generation
  - Training-Free Image Editing
  - Generative Refinement Network
  - Prompt-to-Prompt Editing
date: 2026-12-19
content_hash: cba2565ca1bd606a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/refinement_is_inherently_editable_training-free_prompt-to-prompt_image_editing_w/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/refinement_is_inherently_editable_training-free_prompt-to-prompt_image_editing_w/) for clean math rendering, diagrams, and cross-venue search.

# Refinement Is Inherently Editable: Training-Free Prompt-to-Prompt Image Editing with Generative Refinement Network

**Conference**: ICLR 2027  
**arXiv**: [2609.20633](https://arxiv.org/abs/2609.20633)  
**Code**: [https://github.com/mura1n/RefineEdit](https://github.com/mura1n/RefineEdit)  
**Area**: Image Generation  
**Keywords**: Training-Free Image Editing, Generative Refinement Network, Prompt-to-Prompt Editing, Bit Routing, Mask Stabilization  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/refinement_is_inherently_editable_training-free_prompt-to-prompt_image_editing_w/](https://en.papernotes.org/ICLR2027/image_generation/refinement_is_inherently_editable_training-free_prompt-to-prompt_image_editing_w/)  

## TL;DR
This paper introduces RefineEdit, the first training-free prompt-to-prompt image editing framework built on Generative Refinement Networks (GRNs), coupling edit localization with content generation via signed bit-probability differences, adaptive spatial freezing, and finite bit locking to achieve leading background preservation and CLIP alignment across nine PIE-Bench categories.

## Background & Motivation
Text-guided image editing must execute prompt-specified changes while leaving unrelated source regions intact. In training-free settings, diffusion editors (such as P2P, MasaCtrl, PnP, and LEDits++) typically graft external spatial controls—explicit masks, attention manipulation, or intermediate feature injection—onto a pretrained generator, while flow-based editors (such as FlowEdit and RF-Inversion) construct transport trajectories with implicit editable support. When these spatial controls fail to track evolving semantics accurately, overly narrow regions leave edits incomplete, whereas overly broad regions corrupt unrelated background content.

Discrete autoregressive editors attempt to localize changes from token-distribution discrepancies, but their fixed causal decoding order (next-token or next-scale) makes early generation or editing decisions difficult to revise later. This raises a natural question: can the evolving generation process itself continuously supply and refine the evidence needed for edit localization? The Generative Refinement Network (GRN) offers a direct structural match. GRN represents images with Hierarchical Binary Quantization (HBQ) codes whose spatial and channel coordinates align across branches, and it repeatedly re-predicts all binary coordinates in parallel from random noise to coarse layout and fine detail, allowing intermediate layouts to be reused and revised globally.

Building on this property, the paper advances the central observation that refinement is inherently editable. **Core idea: branch an editing trajectory from an intermediate source refinement state in a frozen GRN, derive dynamic spatial and bitwise editing masks from signed probability differences on source-sampled bits, anchor unselected bits to the evolving source trajectory, and stabilize localization and bitwise refinement with adaptive spatial freezing and finite bit locking.**

## Method

### Overall Architecture
RefineEdit operates on a frozen pretrained GRN-2B and HBQ tokenizer without additional training, external editing masks, or attention control. Across 50 global refinement steps ($t=0,\dots,49$), the source branch first runs alone until the switch step $t_s$ to establish a reusable coarse layout. At $t_s$, the editing branch clones the current source state and continues refining in parallel under the editing prompt while sharing the same fixed initial random binary code and refinement schedule; at every editing step, aligned bit-probability differences produce editing masks that are stabilized by spatial freezing and temporal locking before routing each coordinate to either the editing proposal or the evolving source state, with final-step clean decoding yielding both the source and edited images.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Random Binary Code Z + Prompts<br/>(Source-only refinement for 0 ~ t_s-1)"] --> B["Dual-Branch Alignment & Editing Evidence<br/>Branch at t_s and compute signed prob diff"]
    B --> C["Adaptive Spatial Freezing<br/>Freeze or dynamically update spatial mask"]
    C --> D["Finite Bit Locking<br/>Keep bit permission via K-step logical OR"]
    D --> E["Source-Anchored Bit Routing<br/>Route selected bits to edit, rest to source"]
    E -->|"t < T-1 continue parallel refinement"| B
    E -->|"t = T-1 final routed decode"| F["HBQ Decoder Output<br/>Source & Edited Images"]
```

### Key Designs

**1. Dual-Branch Alignment & Editing Evidence: Coupling Localization with Refinement via Signed Bit Differences**

Conventional diffusion and autoregressive editors rely on external attention maps or irreversible early token decisions that cannot adapt cleanly as visual content evolves. RefineEdit initializes the editing branch from the source state at the switch step $t_s$, and thereafter runs both branches in parallel with the same fixed random binary code and cosine prediction-retention schedule. Because GRN's HBQ codes align coordinate-by-coordinate across branches, the model can directly evaluate how strongly the two branches disagree on the exact bit $\widehat{y}_{t,n,d}$ sampled from the source branch at each coordinate $(n, d)$:

$$
\Delta_{t,n,d} = P_t^s(n, d, \widehat{y}_{t,n,d}) - P_t^e(n, d, \widehat{y}_{t,n,d})
$$

A positive $\Delta_{t,n,d}$ indicates that the editing branch assigns lower probability to retaining the source-sampled bit, providing direct evidence that this coordinate should change. Averaging $\Delta_{t,n,d}$ across all $D$ bits at spatial position $n$ gives a spatial score $q_{t,n}$, which is thresholded by $\tau_{\mathrm{spa}}$ and $\tau_{\mathrm{pow}}$ to form instantaneous spatial and bitwise masks. Once the two branches diverge after $t_s$, subsequent probability differences reflect both prompt conflicts and evolving visual states, coupling edit localization with content generation.

**2. Adaptive Spatial Freezing (AdaSF): Preventing Unwanted Mask Expansion into Background Regions**

As the editing branch introduces new semantics, surrounding contextual features shift as well; recomputing the spatial mask unconditionally at every step can cause the editable region to creep outward into unrelated background structures. Conversely, freezing the initial mask blindly for every sample risks under-editing cases where the initial signal at $t_s$ is still weak.

AdaSF resolves this with a one-time, sample-adaptive decision at the switch step $t_s$. Given the initially selected positions $\Omega$, it computes their mean excess score above the spatial threshold as the initial editing response:

$$
r = \frac{\sum_{n \in \Omega} (q_{t_s, n} - \tau_{\mathrm{spa}})}{\max(1, |\Omega|)}
$$

If $r \ge \tau_{\mathrm{frz}}$ (with $\tau_{\mathrm{frz}} = 2\tau_{\mathrm{spa}}$ by default), the initial localization signal is deemed sufficiently strong and the spatial mask is frozen at $a_{t_s}$ for all remaining steps; otherwise, the spatial mask stays dynamic. Freezing restricts only which spatial positions may participate, while bitwise selection and content refinement continue to evolve inside the active region.

**3. Finite Bit Locking (FBL): Sustaining Bitwise Refinement Across Temporary Probability Fluctuations**

Even within a well-localized spatial region, GRN's stochastic resampling introduces step-to-step probability fluctuations. A bit that is mid-transition from source appearance to target semantics can briefly fall below $\tau_{\mathrm{pow}}$; immediately revoking its editing permission snaps it back to the source trajectory and leaves fine details (such as fingers or local textures) incompletely edited.

FBL replaces the instantaneous bitwise mask with a sliding temporal window of length $K$ (default $K=4$), retaining editing permission for any bit that passed the instantaneous spatial and bitwise tests at least once in the latest $K$ editing steps:

$$
m_{t,n,d} = \max_{\max(t_s, t-K+1) \le j \le t} \left\{ a_{j,n} \, \mathbf{1}[\Delta_{j,n,d} > \tau_{\mathrm{pow}}] \right\}
$$

Crucially, FBL locks editing permission rather than the binary value itself. Locked bits continue to undergo global prediction and random refinement, giving them a short uninterrupted window to converge while still releasing permission automatically after $K$ consecutive inactive steps.

**4. Source-Anchored Bit Routing: Hard Native-Coordinate Preservation Under Global Refinement**

Using the stabilized bitwise mask $m_t$, both branches independently perform standard GRN mixing with the fixed random code to obtain the next source state $Y_{t+1}^s$ and an editing proposal $\widetilde{Y}_{t+1}^e$. Source-anchored bit routing then constructs the next editing state directly in binary code space:

$$
Y_{t+1}^e = m_t \odot \widetilde{Y}_{t+1}^e + (1 - m_t) \odot Y_{t+1}^s
$$

Selected coordinates adopt updates from the editing proposal while all unselected coordinates copy the evolving source state at the same refinement step. Both branches thus retain full global GRN refinement without breaking cross-region context, yet unrelated regions stay tightly anchored to the source. At the final step ($t = T-1$), the model routes the sampled predictions directly without mixing in random noise and decodes the resulting HBQ codes into the output images.

### A Worked Example
Consider a PIE-Bench object replacement task turning a crouching Spiderman on a roof into a robot. At $1024 \times 1024$ resolution, GRN-2B operates on a $64 \times 64$ spatial grid with 256 bits per position over $T=50$ steps, using the object-replacement configuration $t_s=15, \tau_{\mathrm{spa}}=0.013, \tau_{\mathrm{pow}}=0.20, K=4, \tau_{\mathrm{frz}}=0.026$:
1. **Source layout formation ($t=0 \sim 14$)**: Only the source branch refines from the random binary code $Z$ under the cosine retention schedule, establishing the crouching pose and roof geometry by step 15.
2. **Branching and freezing check ($t=15$)**: The editing branch copies $Y_{15}^s$, and both branches predict bit probabilities under the source and editing prompts. Coordinates on Spiderman exhibit positive signed differences exceeding $\tau_{\mathrm{spa}}$; because the initial response satisfies $r \ge 0.026$, AdaSF freezes the spatial mask immediately so later steps do not spill onto the surrounding roof.
3. **Stabilized bitwise refinement ($t=16 \sim 48$)**: Roof and background coordinates copy the evolving source state at every step via bit routing, while robot torso and finger bits stay editable across brief probability dips under FBL's 4-step window.
4. **Final clean decoding ($t=49$)**: The final sampled predictions are routed once more without noise mixing and passed through the HBQ decoder, producing a $1024 \times 1024$ robot that preserves the original crouching pose and roof background.

## Key Experimental Results

### Main Results
Evaluations follow a unified generation-to-editing protocol on PIE-Bench (nine editing categories, 560 prompt pairs): GRN generates a $1024 \times 1024$ source image per source prompt, all baselines edit this identical source image, and outputs are resized to $512 \times 512$ for evaluation using Grounded-SAM reference masks (used strictly for metric computation, never provided to RefineEdit). Cross-dataset generalization is further tested on EditEval v2 (seven categories, 150 prompt pairs) by reusing the PIE-Bench category configurations without retuning.

| Method | Backbone | Struct. Dist.↓ | PSNR↑ | LPIPS↓ | MSE↓ | SSIM↑ | CLIP Whole↑ | CLIP Edited↑ |
|--------|----------|----------------|-------|--------|------|-------|-------------|--------------|
| P2P | SD 1.4 | 0.0572 | 19.02 | 0.149 | 0.0172 | 0.771 | 24.88 | 22.26 |
| MasaCtrl | SD 1.4 | 0.0297 | 22.25 | 0.092 | 0.0088 | 0.838 | 24.30 | 21.78 |
| Pix2Pix-Zero | SD 1.4 | 0.0798 | 19.45 | 0.170 | 0.0184 | 0.771 | 23.94 | 21.92 |
| PnP | SD 1.5 | 0.0271 | 22.80 | 0.091 | 0.0074 | 0.842 | 25.51 | 22.74 |
| PnP-DirectInv | SD 1.5 | 0.0229 | 23.37 | 0.081 | 0.0064 | 0.852 | 25.57 | 22.77 |
| LEDits++ | SD 1.5 | 0.0414 | 20.59 | 0.100 | 0.0120 | 0.820 | 26.22 | 23.29 |
| ChordEdit | SD-Turbo | 0.0266 | 23.02 | 0.097 | 0.0071 | 0.812 | 24.94 | 22.41 |
| FlowEdit | FLUX.1-dev | **0.0162** | 25.03 | 0.062 | 0.0046 | 0.902 | 24.85 | 21.95 |
| RF-Inversion | FLUX.1-dev | 0.0484 | 19.73 | 0.176 | 0.0148 | 0.711 | 25.04 | 22.44 |
| **RefineEdit (Ours)** | **GRN** | 0.0266 | **30.36** | **0.032** | **0.0045** | **0.950** | **26.59** | **23.44** |

On EditEval v2 without retuning, RefineEdit again achieves the best PSNR (24.60 vs. FlowEdit's 22.06), LPIPS (0.065 vs. 0.092), and SSIM (0.892 vs. 0.843), while ranking second in both whole-image CLIP (25.12) and edited-region CLIP (21.19), behind only LEDits++ whose background preservation is substantially weaker. On a single NVIDIA A100 at $1024 \times 1024$, RefineEdit averages 26.77 s per edit—comparable to FlowEdit (27.15 s), faster than RF-Inversion (32.05 s), and roughly 3x faster than PnP / PnP-DirectInv (~79.7 s). A 20-participant user study (400 votes across 20 sets) also favors RefineEdit over LEDits++, FlowEdit, and ChordEdit.

### Ablation Study
The table below reports leave-one-out mechanism ablations on the PIE-Bench object-replacement subset with all other settings fixed:

| Config | Struct. Dist.↓ | PSNR↑ | LPIPS↓ | SSIM↑ | CLIP Whole↑ | CLIP Edited↑ | Note |
|--------|----------------|-------|--------|-------|-------------|--------------|------|
| Full model | **0.028** | 30.04 | 0.044 | 0.932 | 26.48 | 23.17 | full model balancing preservation and edit fidelity |
| w/o FBL | **0.028** | **31.04** | **0.041** | **0.938** | 26.34 | 23.01 | removing bit locking ($K=1$) raises background slightly but weakens edits |
| w/o AdaSF | 0.033 | 28.76 | 0.050 | 0.920 | **26.59** | **23.44** | removing spatial freezing leaks edits into background and hurts structure |

### Key Findings
- **AdaSF and FBL play strictly complementary roles**: Disabling AdaSF slightly raises CLIP scores but drops PSNR by 1.28 dB and worsens Structure Distance from 0.028 to 0.033 as edits bleed into surrounding background; disabling FBL modestly improves background metrics at the expense of both CLIP scores, leaving fine regions such as fingers under-edited.
- **Monotonic, interpretable trade-offs across the three core hyperparameters**: In controlled sweeps, delaying the switch step $t_s$ ($15 \to 18 \to 20$) raises PSNR from 26.08 to 31.14 while lowering edited-region CLIP from 20.12 to 18.57; increasing $\tau_{\mathrm{spa}}$ ($0.010 \to 0.020$) or $\tau_{\mathrm{pow}}$ ($0.09 \to 0.16$) similarly trades stronger background preservation for weaker semantic modification.
- **Clear paradigm trade-offs**: RefineEdit leads all four background-preservation metrics on PIE-Bench (outperforming second-best FlowEdit by +5.33 dB PSNR) while also topping both CLIP metrics, whereas FlowEdit (0.0162) and PnP-DirectInv (0.0229) still maintain lower global Structure Distance than RefineEdit (0.0266).

## Highlights & Insights
- **Replacing external spatial hooks with native generative evidence**: Rather than injecting attention maps or relying on external segmentation masks, RefineEdit extracts edit localization directly from signed bit-probability differences between aligned GRN branches. Operating in native discrete binary coordinates avoids the coarse resolution and boundary leakage common in continuous attention control.
- **Locking editing permission instead of locking values**: FBL's key subtlety is preserving a bit's eligibility to change over a $K$-step window while still letting GRN resample and refine its value. This eliminates flickering interruptions without fighting the underlying stochastic refinement dynamics.
- **Transferable recipe for non-autoregressive discrete generators**: The pipeline—mid-trajectory branching, coordinate-aligned conditional probability contrast, adaptive spatial freezing, and finite permission locking—can transfer directly to other parallel iterative discrete generators such as masked discrete diffusion models or binary-tokenized video models.

## Limitations & Future Work
- **Restricted to generation-to-editing without real-image inversion**: All evaluations edit GRN-generated source images from source prompts rather than arbitrary real photographs. Extending RefineEdit to real-image editing will require studying how to encode and re-inject real HBQ codes into GRN's refinement trajectory without degrading editability.
- **Category-specific hyperparameter selection**: Although PIE-Bench settings transfer to EditEval v2 without retuning, optimal $(t_s, \tau_{\mathrm{spa}}, \tau_{\mathrm{pow}})$ values still vary substantially by editing type (e.g., $t_s=6$ for style transfer vs. $t_s=16$ for material modification), motivating automatic prompt-conditioned parameter selection in open-ended use.
- **Incomplete sensitivity analysis for stabilization parameters and Structure Distance gap**: The freezing multiplier ($\tau_{\mathrm{frz}}=2\tau_{\mathrm{spa}}$) and locking horizon ($K=4$) are evaluated only via on/off ablation rather than full sweeps, and Structure Distance remains behind FlowEdit, leaving room for softer structural guidance in early refinement steps.

## Related Work & Insights
- **vs Prompt-to-Prompt / MasaCtrl / PnP (Diffusion Attention Control)**: These methods preserve layout by manipulating U-Net cross- or self-attention features in continuous latent space, which often entangles edit strength with background drift; RefineEdit performs hard coordinate-level routing on HBQ binary codes without touching attention layers, achieving markedly higher background PSNR and SSIM.
- **vs FlowEdit / RF-Inversion (Rectified Flow Transport)**: Flow editors construct ODE/SDE paths between source and target distributions with strong global structural consistency, yet their editable support remains implicit; RefineEdit enforces explicit bitwise localization, yielding stronger background preservation and prompt alignment at comparable 1K runtime.
- **vs Autoregressive Discrete Editors & GRNEdit**: Causal autoregressive editors are constrained by fixed decoding order and cannot easily revise early tokens, while GRNEdit targets video editing with training; RefineEdit is the first to unlock GRN's globally revisable refinement for training-free image editing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First training-free prompt-to-prompt image editing framework on GRNs, grounded in a clean insight ("refinement is inherently editable") and lightweight bit-level routing.
- Experimental Thoroughness: ⭐⭐⭐⭐ Covers 9 PIE-Bench categories, zero-retuning EditEval v2 transfer, runtime benchmarks, mechanism/hyperparameter ablations, and a user study, though real-image inversion and $K$/$\tau_{\mathrm{frz}}$ sweeps are missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, well-aligned equations and pseudocode, and candid discussion of trade-offs.
- Value: ⭐⭐⭐⭐ Provides a clean, practical blueprint for training-free editing in non-autoregressive discrete generative models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2027\] Training-Free Hidden-State Refinement for Flow-Matching Image Generators](../../AAAI2027/image_generation/training-free_hidden-state_refinement_for_flow-matching_image_generators.md)
- [\[CVPR 2026\] PromptLoop: Plug-and-Play Prompt Refinement via Latent Feedback for Diffusion Model Alignment](../../CVPR2026/image_generation/promptloop_plug-and-play_prompt_refinement_via_latent_feedback_for_diffusion_mod.md)
- [\[CVPR 2026\] DTG-Restore: Training-Free Diffusion Refinement for Generative Video Super-Resolution](../../CVPR2026/image_generation/dtg-restore_training-free_diffusion_refinement_for_generative_video_super-resolu.md)
- [\[CVPR 2026\] RAISE: Requirement-Adaptive Evolutionary Refinement for Training-Free Text-to-Image Alignment](../../CVPR2026/image_generation/raise_requirement-adaptive_evolutionary_refinement_for_training-free_text-to-ima.md)
- [\[ICLR 2027\] Rethinking Generative Image Compression at Extremely Low Bitrates](rethinking_generative_image_compression_at_extremely_low_bitrates.md)

</div>

<!-- RELATED:END -->

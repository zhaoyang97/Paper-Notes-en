---
title: >-
  [Paper Note] FlowBender: Feedback-Aware Training for Self-Correcting Conditional Flows
description: >-
  [ICLR 2027][Image Generation][Conditional Flow Matching] FlowBender turns conditional flow sampling into a closed-loop self-correcting process by feeding forward-operator alignment errors back into the network, improving both condition fidelity and sample plausibility across image translation, restoration, and 3D mesh texturing.
tags:
  - ICLR 2027
  - Image Generation
  - Conditional Flow Matching
  - Closed-Loop Self-Correction
  - Controllable Generation
date: 2026-12-19
content_hash: d07efeb9cf2a954c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/flowbender_feedback-aware_training_for_self-correcting_conditional_flows/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/flowbender_feedback-aware_training_for_self-correcting_conditional_flows/) for clean math rendering, diagrams, and cross-venue search.

# FlowBender: Feedback-Aware Training for Self-Correcting Conditional Flows

**Conference**: ICLR 2027  
**arXiv**: [2606.20404](https://arxiv.org/abs/2606.20404)  
**OpenReview**: [https://openreview.net/forum?id=kCPZKv2VbP](https://openreview.net/forum?id=kCPZKv2VbP)  
**Paper**: [Project Page](https://flow-bender.github.io/)  
**Area**: Image Generation  
**Keywords**: Conditional Flow Matching, Closed-Loop Self-Correction, Feedback-Aware Training, Controllable Image Generation, 3D Mesh Texturing  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/flowbender_feedback-aware_training_for_self-correcting_conditional_flows/](https://en.papernotes.org/ICLR2027/image_generation/flowbender_feedback-aware_training_for_self-correcting_conditional_flows/)  

## TL;DR
FlowBender feeds alignment errors computed via the forward operator back into a conditional flow-matching model as a first-class input during both training and sampling, learning a nonlinear self-correction policy that simultaneously improves condition fidelity and sample plausibility across image translation, restoration, and 3D mesh texturing.

## Background & Motivation
Conditional diffusion and flow matching (FM) models have become the standard paradigm for controllable visual synthesis, where generated samples must simultaneously achieve **fidelity** to an external conditioning signal and **plausibility** on the target data manifold. In practice, supervised adapters such as ControlNet and LoRA routinely fall short on fidelity: re-extracting depth or edges from a generated image often disagrees noticeably with the input condition. Ironically, the forward operator defining the constraint—such as a depth estimator, edge detector, degradation kernel, or differentiable renderer—is typically available at both training and inference time, yet open-loop conditional models treat the condition purely as a static cue and have no mechanism to inspect or correct trajectory drift.

Inference-time guidance methods (such as DPS, Universal Guidance, and FlowChef) do consult the forward operator during sampling, steering the trajectory with hand-tuned linear gradient steps. Because this feedback is only introduced at test time through a rigid scalar-weighted update, it creates a train-test mismatch and a severe fidelity-plausibility trade-off: weak guidance fails to enforce the constraint, while strong guidance pushes samples off the data manifold and collapses perceptual quality (e.g., driving FID up to 223.54 on Depth-to-RGB). Moreover, gradient-based guidance cannot be applied to non-differentiable or black-box operators such as JPEG compression. Even augmenting supervised fine-tuning with a training-time consistency loss (as in ControlNet++ with $\mathcal{L}_{\text{align}}$) leaves inference open-loop, and neither doubling sampling steps nor applying standard CFG resolves the underlying gap.

This paper identifies the shared blind spot across both paradigms: conditional generative models are never trained to consume their own alignment error. Treating that error as a first-class input allows the network to learn a nonlinear correction policy rather than relying on heuristic linear steps. **Core idea: introduce FlowBender, a closed-loop feedback-aware framework in which each step first runs an unguided look-ahead pass to estimate the clean sample, computes first-order gradient or zero-order residual feedback via the forward operator, and then runs a refinement pass of the same network conditioned on this feedback to bend the velocity field toward the conditional manifold.**

## Method

### Overall Architecture
Given a forward operator $\mathcal{H}$ and conditioning input $\mathbf{c}$ (comprising the target observation $\mathbf{y} = \mathcal{H}(\mathbf{x})$ and optional auxiliary cues such as text), FlowBender samples from the posterior $p(\mathbf{x} \mid \mathbf{c}, \mathcal{H})$ without modifying the core flow-matching backbone. By zero-initializing a small set of expanded input channels, a single velocity network $\mathbf{v}_\theta$ serves both unguided look-ahead and feedback-conditioned refinement: each step predicts an initial clean estimate $\hat{\mathbf{x}}_1$ with zero feedback, evaluates the alignment feedback $\mathbf{s}_t$ through $\mathcal{H}$, and executes a refinement pass to emit the corrected velocity $\mathbf{v}_{\text{ref}}$. At inference, an optional prior-step shortcut bypasses the look-ahead pass in later timesteps to retain closed-loop correction at near-open-loop cost.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: noisy state x_t and condition c"] --> B["Two-Pass Closed-Loop Execution<br/>Look-ahead Pass 1 (s_t=0) estimates x̂_1"]
    B --> C["Multi-Form Feedback Signals<br/>First-order gradient / zero-order residual / hybrid s_t"]
    C --> D["Feedback-Aware Joint Training & Zero-Cost CFG<br/>Refinement Pass 2 outputs v_ref"]
    D --> E["Prior-Step Inference Shortcut<br/>Cache x̂_1^prev; skip look-ahead when t > t_thresh"]
    E -.->|Next step t > t_thresh| C
    E --> F["ODE integration step to x_{t+1}"]
```

### Key Designs

**1. Two-Pass Closed-Loop Execution: Resolving the causal dependency between feedback and model output**

Feeding alignment error back into the network faces a chicken-and-egg dependency: computing the feedback signal $\mathbf{s}_t$ requires a clean-signal estimate $\hat{\mathbf{x}}_1$, which is only available after the network predicts a velocity. FlowBender resolves this with a shared-weight two-pass execution. In Pass 1 (look-ahead), the feedback input is set to zero so the network emits an unguided velocity $\mathbf{v}_{\text{LA}} = \mathbf{v}_\theta(\mathbf{x}_t, t, \mathbf{c}, \mathbf{0})$, yielding the optimal-transport clean estimate $\hat{\mathbf{x}}_1 = \mathbf{x}_t + (1 - t)\mathbf{v}_{\text{LA}}$; the forward operator $\mathcal{H}(\hat{\mathbf{x}}_1)$ is then compared against $\mathbf{y}$ to form $\mathbf{s}_t$.

In Pass 2 (refinement), the same network consumes $(\mathbf{x}_t, t, \mathbf{c})$ together with $\mathbf{s}_t$ to output the corrected velocity $\mathbf{v}_{\text{ref}}$ used to advance the ODE. Unlike Self-Conditioning—which feeds back only the previous clean prediction without evaluating constraint compliance—FlowBender explicitly injects operator-diagnosed deviation, enabling active trajectory correction toward the conditional manifold.

**2. Multi-Form Feedback Signals: Supporting both differentiable and non-differentiable black-box operators**

To keep the framework architecture-agnostic across diverse operators, the authors design three feedback variants injected via channel concatenation with zero-initialized input projections (integrated into ControlNet for SD3.5 or LoRA-adapted DiTs for TRELLIS-2). For differentiable operators, **first-order feedback** takes the gradient of an alignment loss $\mathcal{L}(\mathcal{H}(\hat{\mathbf{x}}_1), \mathbf{y})$ (e.g., MSE) either with respect to the noisy latent $\nabla_{\mathbf{x}_t}\mathcal{L}$ or via the Jacobian-free shortcut $\nabla_{\hat{\mathbf{x}}_1}\mathcal{L}$ that avoids differentiating through the denoiser; after per-sample standardization, the gradient is concatenated along the channel dimension of $\mathbf{x}_t$.

For non-differentiable or black-box operators such as JPEG compression, physical simulators, or proprietary APIs where gradient guidance is inapplicable, **zero-order feedback** computes a measurement-space residual $\mathbf{s}_t^{\text{err}} = \mathcal{R}(\mathcal{H}(\hat{\mathbf{x}}_1), \mathbf{y})$ (e.g., max-normalized pixel-wise absolute error $|\mathbf{y} - \mathcal{H}(\hat{\mathbf{x}}_1)|$ in image tasks) and concatenates it with $\mathbf{y}$ into ControlNet, letting the model learn the mapping from measurement errors to latent velocity updates. A **hybrid feedback** variant supplies both first-order gradients and zero-order residuals through their respective channels, delivering additional gains on complex neural operators such as edge-to-RGB.

**3. Feedback-Aware Joint Training & Zero-Cost CFG: Stabilizing dual-mode learning with optional guidance control**

Backpropagating through both the look-ahead pass and the forward operator $\mathcal{H}$ during training is memory-intensive and numerically fragile. FlowBender instead applies stop-gradient to $\mathbf{s}_t$, treating the feedback as a constant conditioning input and optimizing the standard flow-matching objective solely on the refinement prediction:

$$\mathcal{L}_{\text{FA}} = \mathbb{E}\left[\left\|\mathbf{v}_{\theta}\left(\mathbf{x}_t, t, \mathbf{c}, \operatorname{sg}[\mathbf{s}_t]\right) - \mathbf{u}_t\right\|^2\right]$$

To prevent the unguided look-ahead mode ($\mathbf{s}_t = \mathbf{0}$) from degrading—which would corrupt feedback quality at inference—the feedback signal is randomly replaced with a null vector with probability $p_{\text{un}}$ during training (ablation selects $p_{\text{un}} = 0.1$). This joint training also unlocks **zero-cost CFG** at inference: because Pass 1 already computes the unguided velocity $\mathbf{v}_{\text{LA}}$, it can serve directly as the unconditional reference without any extra network evaluation:

$$\mathbf{v}_{\text{cfg}} = w \cdot \mathbf{v}_{\text{ref}} + (1 - w) \cdot \mathbf{v}_{\text{LA}}$$

Users can adjust $w$ whenever stronger condition adherence is desired.

**4. Prior-Step Inference Shortcut: Reducing closed-loop sampling cost from $2N$ down to $N+1$ NFEs**

Full two-pass sampling doubles the number of function evaluations ($2N$ NFEs) compared to open-loop inference. Empirical correlation analysis shows that as sampling approaches the clean manifold ($t \to 1$), the feedback computed from the current unguided look-ahead becomes increasingly correlated with the feedback computed from the previous step's refined estimate $\hat{\mathbf{x}}_1^{\text{prev}}$. Introducing a threshold $t_{\text{thresh}} \in [0, 1]$, inference runs both passes when $t \le t_{\text{thresh}}$ (or at $i = 0$), and skips Pass 1 when $t > t_{\text{thresh}}$ by reusing the cached $\hat{\mathbf{x}}_1^{\text{prev}}$ to compute $\mathbf{s}_t$. Setting $t_{\text{thresh}} = 1$ recovers full two-pass sampling, while $t_{\text{thresh}} = 0$ collapses inference to $N + 1$ NFEs—nearly matching vanilla open-loop speed while preserving substantial corrective gains.

### Loss & Training
- **Image-to-Image Translation & Restoration (SD3.5 Large + ControlNet)**: Trained on Unsplash-25K (20k train / 5k test, $1024^2$ resolution, captions from Florence2-Large). The SD3.5 backbone stays frozen while ControlNet is trained (plus the unfrozen DiT input convolution for first-order and hybrid variants), with zero-initialized added channels. Uses AdamW (lr $10^{-5}$, weight decay $0.01$, 500-step warmup), batch size 16, 5 epochs (6,250 steps), and $p_{\text{un}} = 0.1$; training takes $\approx 51$ A100 GPU hours (zero-order) to $\approx 61$ GPU hours (first-order), versus $\approx 38$ hours for Standard FT. Inference uses 40 Euler steps with $t_{\text{thresh}} = 1$ and no CFG ($w = 1.0$) in main comparisons.
- **3D Mesh Texturing (TRELLIS-2 + LoRA)**: Fine-tunes LoRA adapters (rank 128, $\alpha = 128$, dropout $0.05$) on all linear layers of the sparse DiT texture flow model plus a zero-initialized input projection expanded from $2d$ to $3d$ ($d = 32$) channels. The forward operator $\mathcal{H}$ composes the frozen PBR texture decoder and differentiable split-sum PBR renderer (nvdiffrec), with DINOv3-ViT-L/16 image conditioning at 512 resolution. Trained on 7,500 Objaverse assets for 25,000 steps (batch size 16, AdamW lr $10^{-4}$, EMA $0.9999$, bfloat16, $p_{\text{un}} = 0.1$), taking $\approx 34$ hours on 4 RTX PRO 6000 GPUs; inference uses the default 12 Euler steps.

## Key Experimental Results

### Main Results
Across four image-to-image benchmarks on Unsplash-25K (8× super-resolution, DepthAnythingV2 depth-to-RGB, HED edge-to-RGB, and non-differentiable JPEG $\sigma=10$ restoration), FlowBender consistently outperforms Standard FT, alignment-loss fine-tuning (FT + $\mathcal{L}_{\text{align}}$, following ControlNet++), and inference-time guidance (IT Guidance, FlowChef), improving **both fidelity and plausibility (FID) simultaneously**.

| Task | Method | Fidelity Metric 1 | Fidelity Metric 2 | Plausibility FID ↓ |
|------|--------|-------------------|-------------------|--------------------|
| **Super-Resolution (8×)** | Standard FT | PSNR 34.35 ↑ | LPIPS 0.83 ↓ | 3.93 |
| | FT + $\mathcal{L}_{\text{align}}$ | PSNR 35.21 ↑ | LPIPS 0.79 ↓ | 4.11 |
| | IT Guidance (FlowChef) | PSNR 43.02 ↑ | LPIPS 0.65 ↓ | 18.96 |
| | FlowBender (Zero-order) | PSNR 39.25 ↑ | LPIPS **0.21** ↓ | **3.36** |
| | FlowBender (First-order, $\hat{\mathbf{x}}_1$)* | PSNR **44.07** ↑ | LPIPS 0.33 ↓ | 6.45 |
| | FlowBender (Combined, $\hat{\mathbf{x}}_1$) | PSNR 39.77 ↑ | LPIPS 0.23 ↓ | 3.39 |
| **Depth-to-RGB** | Standard FT | MAE 0.0848 ↓ | $\delta_{1.25}$ 0.7882 ↑ | 18.21 |
| | FT + $\mathcal{L}_{\text{align}}$ | MAE 0.0834 ↓ | $\delta_{1.25}$ 0.7933 ↑ | 17.57 |
| | IT Guidance (FlowChef) | MAE 0.0866 ↓ | $\delta_{1.25}$ 0.7592 ↑ | 223.54 |
| | FlowBender (Zero-order) | MAE 0.0764 ↓ | $\delta_{1.25}$ 0.8187 ↑ | 15.70 |
| | FlowBender (First-order, $\mathbf{x}_t$) | MAE **0.0747** ↓ | $\delta_{1.25}$ **0.8268** ↑ | **14.57** |
| **Edge-to-RGB** | Standard FT | MAE 0.0533 ↓ | MSE 0.0137 ↓ | 13.98 |
| | FT + $\mathcal{L}_{\text{align}}$ | MAE 0.0501 ↓ | MSE 0.0128 ↓ | 14.47 |
| | IT Guidance (FlowChef) | MAE 0.0416 ↓ | MSE 0.0129 ↓ | 97.65 |
| | FlowBender (Zero-order) | MAE 0.0460 ↓ | MSE 0.0111 ↓ | 14.29 |
| | FlowBender (Combined, $\hat{\mathbf{x}}_1$) | MAE **0.0408** ↓ | MSE **0.0085** ↓ | **13.68** |
| **JPEG Restoration ($\sigma=10$)** | Standard FT | PSNR 26.29 ↑ | LPIPS 22.24 ↓ | 4.35 |
| | FlowBender (Zero-order) | PSNR **28.86** ↑ | LPIPS **16.33** ↓ | **3.80** |

*Note: Main Table 1 lists 44.07 / 0.33 / 6.45 for First-order ($\hat{\mathbf{x}}_1$) on Super-Resolution, whereas Appendix Table 6 and Table 3 list its base no-CFG run as 39.21 / 0.43 / 3.83 (with 44.07 corresponding to the $w=5.0$ CFG row).

On 3D mesh texturing (100 held-out Objaverse assets and 100 Toys4K assets, evaluated on single-view fidelity and 50 random multi-view renders per asset), FlowBender's $\nabla_{\hat{\mathbf{x}}_1}$ variant achieves the best results across every fidelity and multi-view plausibility metric:

| Dataset | Method | M.PSNR ↑ | LPIPS ↓ | CLIP ↑ | MV-M.PSNR ↑ | FID ↓ |
|---------|--------|----------|---------|--------|-------------|-------|
| **Objaverse** | Pre-Trained (TRELLIS-2) | 19.20 | 0.0221 | 0.961 | 19.91 | 11.03 |
| | IT Guidance (FlowChef) | 25.86 | 0.0191 | 0.973 | 22.80 | 9.10 |
| | Standard FT | 21.91 | 0.0189 | 0.969 | 23.05 | 8.74 |
| | FT + $\mathcal{L}_{\text{align}}$ | 22.63 | 0.0182 | 0.970 | 22.48 | 8.94 |
| | FlowBender (w.r.t. $\mathbf{x}_t$) | 25.26 | 0.0157 | 0.979 | 25.91 | 7.41 |
| | FlowBender (w.r.t. $\hat{\mathbf{x}}_1$) | **26.39** | **0.0140** | **0.983** | **26.53** | **6.64** |
| **Toys4K** | Pre-Trained (TRELLIS-2) | 20.36 | 0.0182 | 0.965 | 20.63 | 10.66 |
| | IT Guidance (FlowChef) | 26.82 | 0.0137 | 0.982 | 23.63 | 8.43 |
| | Standard FT | 23.00 | 0.0160 | 0.975 | 24.38 | 8.87 |
| | FT + $\mathcal{L}_{\text{align}}$ | 23.05 | 0.0159 | 0.976 | 23.25 | 8.30 |
| | FlowBender (w.r.t. $\mathbf{x}_t$) | 26.54 | 0.0129 | 0.980 | 27.20 | 7.20 |
| | FlowBender (w.r.t. $\hat{\mathbf{x}}_1$) | **27.26** | **0.0116** | **0.984** | **27.21** | **6.66** |

### Ablation Study
Ablating the null-feedback dropout probability $p_{\text{un}}$ on Super-Resolution (Table 3) confirms that balancing unguided look-ahead accuracy and refinement training is essential:

| Config ($p_{\text{un}}$) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | Note |
|--------------------------|--------|--------|---------|-------|------|
| $p_{\text{un}} = 0.0$ | 37.38 | 97.41 | 0.49 | 3.89 | Weak unguided look-ahead limits feedback quality |
| $p_{\text{un}} = 0.1$ | **39.21** | **97.64** | **0.43** | **3.83** | Optimal balance between look-ahead and refinement |
| $p_{\text{un}} = 0.2$ | 38.55 | 97.57 | 0.48 | 3.93 | Fewer refinement updates begin to hurt fidelity |
| $p_{\text{un}} = 0.3$ | 37.55 | 97.24 | 0.53 | 3.92 | Insufficient feedback training weakens correction |

### Key Findings
- **Not gradient guidance in disguise**: Decomposing the learned correction $\Delta\mathbf{v} = \mathbf{v}_{\text{ref}} - \mathbf{v}_{\text{LA}}$ across 180 velocity predictions on 20 3D texturing assets reveals that only ~20% of the correction energy lies parallel to the input gradient $\mathbf{s}_t^{\text{grad}}$, while **~80% lies orthogonal to the gradient** across noise levels $t \in [0.1, 0.9]$ (cosine similarity $0.42 \pm 0.11$). The model uses the gradient as a high-dimensional diagnostic feature to bend the flow nonlinearly along the data manifold.
- **Test-time compute cannot rescue open-loop baselines**: Doubling sampling steps ($2\times$ steps) for Standard FT or FT + $\mathcal{L}_{\text{align}}$ yields negligible fidelity gains, and applying CFG to Standard FT on 3D texturing degrades both axes (on Toys4K, $w = 3.0$ drops M.PSNR by 1.57 dB and worsens FID from 8.87 to 10.30). Conversely, FlowBender's zero-cost CFG ($w = 3.0$) boosts zero-order Super-Resolution PSNR by +6.0 dB (39.25 $\to$ 45.25) and improves Toys4K M.PSNR by +1.04 dB while lowering FID to 6.01.
- **Favorable speed-quality trade-off with prior-step reuse**: Lowering $t_{\text{thresh}}$ smoothly reduces inference cost from $2N$ toward $N+1$ NFEs; even at $t_{\text{thresh}} = 0$, FlowBender retains a clear margin over Standard FT in both PSNR and FID.
- **Failure of inference-time guidance on neural operators**: Despite a 15-value learning-rate sweep and varied step budgets, FlowChef fails to find any setting on DepthAnythingV2 or HED that simultaneously preserves visual quality and condition alignment.

## Highlights & Insights
- **Elevating alignment error to a first-class conditioning input**: With minimal zero-initialized channel expansion, FlowBender replaces brittle test-time linear guidance with an end-to-end learned closed-loop policy, breaking the classic fidelity-plausibility trade-off.
- **Geometric proof of nonlinear correction (80% orthogonal energy)**: Rather than relying solely on benchmark gains, the orthogonal decomposition cleanly answers whether the model merely learns adaptive step sizes, demonstrating a qualitatively richer manifold-preserving policy.
- **Zero-order feedback unlocks non-differentiable and black-box domains**: Feeding measurement-space residuals achieves strong gains on non-differentiable JPEG restoration (+2.57 dB PSNR, FID 4.35 $\to$ 3.80), a pattern directly transferable to physics simulators, compilers, or closed-source reward APIs.
- **Zero-marginal-cost CFG from look-ahead reuse**: Because the unguided velocity $\mathbf{v}_{\text{LA}}$ is already computed in Pass 1, reusing it as the unconditional reference yields free, better-behaved guidance scaling at test time.

## Limitations & Future Work
- **Higher training cost**: While the prior-step shortcut lowers inference overhead, training still requires an extra look-ahead forward pass and forward-operator evaluation per iteration (34%–60% more A100 GPU hours than Standard FT); training with cached prior-step estimates is a natural next step.
- **Incomplete internalization of nuanced conditions**: The fact that optional CFG still improves certain metrics indicates that simple channel concatenation does not yet absorb all fine-grained feedback signals; richer feedback-fusion architectures and larger-scale training could close this gap.
- **Forward-operator availability and consistency**: The method assumes an efficient, consistent forward operator $\mathcal{H}$ at both training and inference time (e.g., 3D texturing required re-rendering conditions with TRELLIS-2's differentiable PBR renderer under fixed lighting), which may restrict deployment under unknown lighting or expensive operators.

## Related Work & Insights
- **vs ControlNet++ ($\mathcal{L}_{\text{align}}$)**: ControlNet++ adds a cycle-consistency loss during training to sharpen open-loop predictions but cannot self-correct at inference; FlowBender avoids backpropagating through $\mathcal{H}$ during training while maintaining closed-loop error awareness at test time, outperforming FT + $\mathcal{L}_{\text{align}}$ across all benchmarks.
- **vs FlowChef / DPS (Inference-Time Guidance)**: Training-free guidance requires no fine-tuning but relies on hand-tuned scalar linear updates that push samples off-manifold for neural operators and fail on non-differentiable tasks; FlowBender trades lightweight adapter fine-tuning for nonlinear manifold-preserving correction and zero-order support.
- **vs Self-Conditioning**: Self-Conditioning recycles prior clean estimates to improve unconditional or general sample quality without consulting the forward operator; FlowBender turns this loop into explicit constraint-violation feedback.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly brings learned iterative error feedback into conditional flow matching, bridging the gap between open-loop supervision and linear test-time guidance.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers a 2D manifold toy study, four image translation/restoration tasks (including non-differentiable JPEG), 3D mesh texturing, orthogonal decomposition analysis, and thorough step/CFG ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, tight structure, and compelling diagnostics (aside from one minor discrepancy between Table 1 and Appendix Table 6 on the Super-Resolution first-order $\hat{\mathbf{x}}_1$ row).
- Value: ⭐⭐⭐⭐⭐ Architecture-agnostic and directly compatible with ControlNet and LoRA, offering high practical value for controllable generation, inverse problems, and 3D asset synthesis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] RetrySQL: Text-to-SQL Training with Retry Data for Self-Correcting Query Generation](../../AAAI2026/image_generation/retrysql_text-to-sql_training_with_retry_data_for_self-correcting_query_generati.md)
- [\[ICLR 2027\] One-Step Generative Modeling via Wasserstein Gradient Flows](one-step_generative_modeling_via_wasserstein_gradient_flows.md)
- [\[ICLR 2027\] SALD: Self-Referenced Advantage Learning for Diffusion Models](sald_self-referenced_advantage_learning_for_diffusion_models.md)
- [\[ICLR 2027\] Improved Training of Strong Stochastic Flow Maps](improved_training_of_strong_stochastic_flow_maps.md)
- [\[ICLR 2027\] Refinement Is Inherently Editable: Training-Free Prompt-to-Prompt Image Editing with Generative Refinement Network](refinement_is_inherently_editable_training-free_prompt-to-prompt_image_editing_w.md)

</div>

<!-- RELATED:END -->

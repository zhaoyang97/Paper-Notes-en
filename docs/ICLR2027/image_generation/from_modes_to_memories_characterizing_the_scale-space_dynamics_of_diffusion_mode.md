---
title: >-
  [Paper Note] From Modes to Memories: Characterizing the Scale-Space Dynamics of Diffusion Models
description: >-
  [ICLR 2027][Image Generation][Diffusion Memorization] Reinterprets diffusion models as noise-indexed deterministic dynamical systems and uses the critical scale to detect and explain duplication, overfitting, outlier, and localized text-to-image memorization.
tags:
  - ICLR 2027
  - Image Generation
  - Diffusion Models
  - Memorization Detection
  - Scale-Space Dynamics
date: 2026-12-19
content_hash: 2ddcbe7b24907816
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/from_modes_to_memories_characterizing_the_scale-space_dynamics_of_diffusion_mode/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/from_modes_to_memories_characterizing_the_scale-space_dynamics_of_diffusion_mode/) for clean math rendering, diagrams, and cross-venue search.

# From Modes to Memories: Characterizing the Scale-Space Dynamics of Diffusion Models

**Conference**: ICLR 2027  
**arXiv**: [2609.39648](https://arxiv.org/abs/2609.39648)  
**OpenReview**: [https://openreview.net/forum?id=w54AHTqSLe](https://openreview.net/forum?id=w54AHTqSLe)  
**Area**: Image Generation  
**Keywords**: Diffusion Models, Memorization Detection, Dynamical Systems, Scale Space, Critical Scale  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/from_modes_to_memories_characterizing_the_scale-space_dynamics_of_diffusion_mode/](https://en.papernotes.org/ICLR2027/image_generation/from_modes_to_memories_characterizing_the_scale-space_dynamics_of_diffusion_mode/)  

## TL;DR
This paper reinterprets a trained diffusion model as a one-parameter family of deterministic dynamical systems indexed by noise scale, introducing the critical scale $\sigma_{\mathrm{c}}$—the largest noise level at which an example persists as a fixed-scale attractor—to detect and interpret memorization across duplication, overfitting, outliers, and Stable Diffusion.

## Background & Motivation
Diffusion models are conventionally analyzed as stochastic reverse-time processes that transform Gaussian noise into data along a decreasing noise schedule. Under this view, auditing whether a trained model generalizes or memorizes training examples usually relies either on drawing large batches of samples and matching them against the training corpus, or on prompt-only scores that measure conditional-versus-unconditional noise-prediction differences (e.g., Wen et al., 2024).

Both families of methods leave blind spots. Sampling-based detection can only surface training examples that carry enough probability mass for reverse trajectories to land in their basins, missing isolated outliers or mildly overfit models where copying has already dropped near zero. Prompt-only detectors ignore the candidate image altogether: when a memorized image is paired with a mismatched caption, they struggle to separate genuine image-caption memorization from prompts that happen to trigger some other training image, and they cannot localize which spatial regions of an image are memorized or determine whether the unconditional branch memorized the image on its own.

Rather than tracking reverse-time generation across decreasing noise levels, this paper fixes a noise scale $\sigma$ and iterates the denoiser on its own output without injecting noise, turning a single trained network into a deterministic dynamical system at each scale. For an exact denoiser, each fixed-scale map is Gaussian mean shift on the smoothed data density $p_{\sigma}$, so increasing $\sigma$ traces a scale space in which sample-level attractors progressively merge into coarser modes. **Core idea: quantify memorization by the critical scale $\sigma_{\mathrm{c}}$—the maximum noise level up to which a candidate example resists absorption into coarser attractors—and extend it via conditional-unconditional log gaps and per-location latent tests to detect, attribute, and spatially localize memorization.**

## Method

### Overall Architecture
Given a trained diffusion denoiser $D_{\sigma}$ (with noise-prediction models like DDPM and Stable Diffusion rewritten via input rescaling as $D_{\sigma}(y) = y - \sigma\epsilon_{\theta}(\sqrt{\bar{\alpha}_t}y, t)$), the method fixes a noise scale $\sigma$ and repeatedly applies the denoiser to its own output starting from a candidate image $x$ (encoded once into latent space for Stable Diffusion), forming a deterministic self-map $M_{\sigma}$. An escape test checks whether the $K$-step orbit remains within relative radius $r\|x\|$ of $x$, and bisection in $\log \sigma$ locates the critical scale $\sigma_{\mathrm{c}}$ where retention breaks down. For conditional text-to-image models, comparing $\log \sigma_{\mathrm{c}}$ under the caption $c$ and the empty caption $\varnothing$ disentangles caption-driven from image-driven retention, while running the same test independently at each latent spatial location yields localized memorization maps and stronger partial-memorization detection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Candidate image x (+ caption c)"] --> B["Fixed-Scale Denoising Dynamics<br/>iterate x_{k+1} = D_σ(x_k) at fixed σ"]
    B --> C["Critical Scale Escape Test<br/>log-space bisection for max retained σ_c"]
    C -->|conditional vs. unconditional| D["Caption Gap Attribution<br/>Δ log σ_c separates text vs. image retention"]
    C -->|per-location latent patches| E["Local Critical-Scale Localization<br/>spatial |Δ log σ_c^u| map & aggregation"]
    D --> F["Memorization Detection & Interpretation"]
    E --> F
```

### Key Designs

**1. Fixed-Scale Denoising Dynamics: Recasting Diffusion Models as Scale-Space Mean Shift**

Studying reverse SDE/ODE trajectories entangles what the denoiser itself has stored with sampler schedules, discretization, and guidance choices. By fixing $\sigma$ and iterating $x_{k+1} = M_{\sigma}(x_k) = D_{\sigma}(x_k)$ deterministically with no renoising, the authors isolate a family of self-maps whose fixed points and basins of attraction belong purely to the trained network.

For the exact posterior-mean denoiser of an empirical training set, Tweedie's formula shows that one step of $M_{\sigma}$ is gradient ascent on the smoothed density $p_{\sigma}$, coinciding identically with Gaussian mean shift at bandwidth $\sigma$:

$$
M_{\sigma}(x) = x + \sigma^2 \nabla \log p_{\sigma}(x) = \sum_{i} w_i(x) x_i, \quad w_i(x) = \frac{\exp(-\|x - x_i\|^2 / 2\sigma^2)}{\sum_j \exp(-\|x - x_j\|^2 / 2\sigma^2)}
$$

Every step strictly increases $p_{\sigma}$, ruling out periodic orbits; fixed points are critical points of $p_{\sigma}$, and attractors are its nondegenerate modes. As $\sigma$ sweeps from $0$ to beyond half the data diameter, individual training examples start as their own attractors, merge into progressively coarser cluster modes along a merge tree, and finally collapse into a single global attractor near the data mean. Unlike renoising iterations or generative round-trips, this deterministic map avoids noise-induced spurious endpoints and directly exposes the model's attractor scale space.

**2. Critical Scale Escape Test: Measuring Attractor Persistence Without Enumerating Modes**

Explicitly tracing merge trees in high-dimensional image spaces is intractable. Instead, the authors initialize the fixed-scale orbit at the candidate image $x$ and declare $x$ retained at scale $\sigma$ if its trajectory stays within relative displacement $r\|x\|$ over $K$ iterations. The critical scale $\sigma_{\mathrm{c}}(x)$ is the supremum of retained scales, computed efficiently via bisection in $\log \sigma$ (with monotonicity verified empirically on trained models). Because $\sigma_{\mathrm{c}}$ is measured in units of noise, it is directly comparable across models and schedules.

Theoretical analysis on the exact denoiser explains why $\sigma_{\mathrm{c}}$ responds to both duplication and isolation. Increasing the probability mass on an example dilutes the pull from other data points at every scale, strictly decreasing displacement and raising $\sigma_{\mathrm{c}}$. In a two-atom model where an example of mass $\theta \le 1/2$ sits at distance $d$ from its neighbor, its attractor disappears in a saddle-node bifurcation at a critical scale obeying the small-$\theta$ asymptotic law:

$$
\sigma_{\mathrm{c}}(\theta) = \frac{d}{\sqrt{2\log(1/\theta)}}(1 + o(1))
$$

Thus $\sigma_{\mathrm{c}}$ scales linearly with isolation distance $d$ but only logarithmically with multiplicity. This yields two practical signatures: duplication turns transient orbits into genuine fixed points (leaving $\sigma_{\mathrm{c}}$ invariant as $K$ increases tenfold, while ordinary examples decay roughly as $1/K$) yet saturates quickly with further copies; meanwhile, isolated outliers gain wide basins even at $m=1$ and are detected by $\sigma_{\mathrm{c}}$ long before reverse sampling can generate them. In Appendix D, the authors also introduce the retention coefficient $\kappa(x) = \sigma_{\mathrm{c}}(x)/\sigma_{\mathrm{c}}^{\mathrm{emp}}(x)$ relative to the exact empirical denoiser, placing any trained network on a normalized spectrum between generalization and exact memorization.

**3. Caption Gap Attribution: Disentangling Text-Driven and Image-Driven Memorization**

In text-to-image models, each caption $c$ induces its own dynamical family $M_{\sigma}(\cdot; c)$, alongside the unconditional family at $c = \varnothing$. Raw conditional $\sigma_{\mathrm{c}}$ can be confounded by intrinsic image simplicity or isolation, so the paper defines the caption gap as the log ratio between conditional and unconditional retention:

$$
\Delta \log \sigma_{\mathrm{c}}(x; c) = \log \sigma_{\mathrm{c}}(x; c) - \log \sigma_{\mathrm{c}}(x; \varnothing)
$$

For the exact denoiser, conditioning enters mean shift solely through prior weights on training images, acting like an effective duplication factor; for a single step, $\Delta \log \sigma_{\mathrm{c}} > 0$ holds if and only if the caption increases the model's weight on $x$. Keeping the sign is crucial for detecting caption swaps, because an unrelated caption actively pulls the orbit away and often pushes conditional retention below unconditional retention, flipping the gap negative. Conversely, probing images with unrelated captions and ranking by strongly negative $\Delta \log \sigma_{\mathrm{c}}$ uncovers images that are already memorized by the unconditional branch alone. All evaluations use guidance scale $w=1$, since Appendix B.5 shows that the Jacobian of the guided map is positive semidefinite only for $0 \le w \le 1$, whereas $w > 1$ can introduce negative eigenvalues, overshoot, and fixed points unrelated to conditional density modes.

**4. Local Critical-Scale Localization: Capturing Template-Level Partial Memorization**

Large-scale models frequently exhibit template-verbatim (TV) memorization, copying a fixed layout or background while varying foreground details across generations. Computing a single global latent norm averages memorized and variable regions together, allowing non-memorized areas to trigger early escape and weakening TV detection.

To preserve spatial structure, the retention test is evaluated independently at each 4-dimensional latent patch $u \in U$ across a 24-point logarithmic noise grid, estimating a local critical scale $\sigma_{\mathrm{c}}^u$ from the geometric midpoint between the last retained and first escaped grid levels. Averaging the absolute local gaps $\frac{1}{|U|}\sum_{u \in U} |\Delta \log \sigma_{\mathrm{c}}^u|$ delivers both a stronger scalar detector for partial memorization and a spatial heatmap that highlights which regions of the image are memorized.

## Key Experimental Results

### Main Results
On Stable Diffusion v1.4, the authors curate Webster (2023) by deduplicating repeated templates and removing mismatched caption-image pairs, yielding 70 matching-verbatim (MV) and 24 template-verbatim (TV) pairs, evaluated against 94 training-member controls from LAION-MI. Baselines are the prompt-level score $\|\epsilon_c - \epsilon_{\varnothing}\|$ from Wen et al. (2024) and a stronger image-dependent variant $\|\epsilon_c(x_0) - \epsilon_{\varnothing}(x_0)\|$ (using their best $n=32$ configurations). Global critical-scale scores use $K=16, r=0.25$ and local $|\Delta \log \sigma_{\mathrm{c}}|$ uses $K=16, r=0.1$:

| Score | MV vs. control (AUC) | MV vs. swap (AUC) | TV vs. control (AUC) | TV vs. swap (AUC) | MV vs. TV (AUC) |
|-------|----------------------|-------------------|----------------------|-------------------|-----------------|
| $\|\epsilon_c - \epsilon_{\varnothing}\|$ (Wen et al., 2024) | **0.999** | 0.606 | **0.999** | 0.184 | 0.902 |
| $\|\epsilon_c(x_0) - \epsilon_{\varnothing}(x_0)\|$ | **0.999** | 0.887 | 0.996 | 0.696 | 0.868 |
| $\sigma_{\mathrm{c}}$ ($K=16$) | 0.917 | 0.904 | 0.695 | 0.803 | 0.909 |
| $\Delta \log \sigma_{\mathrm{c}}$ ($K=16$) | 0.8569 | **0.908** | 0.824 | **0.939** | 0.820 |
| $\|\Delta \log \sigma_{\mathrm{c}}\|$ ($K=16$) | 0.984 | 0.860 | 0.879 | 0.354 | 0.905 |
| local $\|\Delta \log \sigma_{\mathrm{c}}\|$ ($K=16$) | **0.997** | 0.865 | 0.993 | 0.458 | **0.935** |

### Ablation Study
To isolate duplication, overfitting, and rarity without confounding factors, the authors run controlled DDPM interventions on CIFAR-10 and benchmark network $\sigma_{\mathrm{c}}$ against the exact empirical denoiser ceiling $\sigma_{\mathrm{c}}^{\mathrm{emp}}$ via $\kappa = \sigma_{\mathrm{c}}/\sigma_{\mathrm{c}}^{\mathrm{emp}}$ (group medians on training images; rarity uses $K=1, r=0.2$, so $\kappa$ is comparable within each intervention block):

| Intervention | Group | $\sigma_{\mathrm{c}}^{\mathrm{emp}}$ | Network $\sigma_{\mathrm{c}}$ | $\kappa$ | Note |
|--------------|-------|--------------------------------------|-------------------------------|----------|------|
| Duplication | $m=1$ (seen once) | 4.99 | 0.142 | 0.028 | Matches held-out median (0.137); AUC vs. held-out is 0.528 |
| Duplication | $m=8$ | 5.60 | 1.036 | 0.194 | Separates $m \ge 8$ from $m=1$ with 1.000 AUC |
| Duplication | $m=800$ | 9.91 | 1.431 | 0.145 | 100× more copies raises $\sigma_{\mathrm{c}}$ by only 1.38×; flat from $K=50$ to $500$ |
| Duplication | $m=800$ (control model) | 9.91 | 0.269 | 0.024 | Confirms signal comes from duplication, not the image itself |
| Overfitting | $N=5\times 10^4$ | 4.93 | 0.056 | 0.012 | Generalization regime; matches held-out (0.060) with 0 copies |
| Overfitting | $N=2000$ | 6.11 | 0.243 | 0.043 | Only 4 copies in $5\times 10^4$ samples, yet $\sigma_{\mathrm{c}}$ gives 0.897 AUC |
| Overfitting | $N=100$ | 7.84 | 4.674 | 0.598 | Heavy overfitting; 52%–100% sampled copies, 1.00 AUC |
| Rarity | Not trained on image | 7.68 | 0.451 | 0.058 | Paired-model control baseline |
| Rarity | CIFAR-10 added ($m=1$) | 7.28 | 0.447 | 0.076 | Typical singletons are absorbed into generalized basins |
| Rarity | Colour MNIST added ($m=1$) | 6.85 | 1.459 | 0.182 | Extreme outliers flagged at $m=1$ (8/12 images; 12/12 at $m=2$) |
| Rarity | Colour MNIST added ($m=32$) | 10.30 | 4.024 | 0.432 | Isolation plus duplication approaches empirical ceiling |

### Key Findings
- **Spatial decomposition unlocks partial-memorization detection**: On Stable Diffusion TV vs. control, moving from global $|\Delta \log \sigma_{\mathrm{c}}|$ (0.879 AUC) to local $|\Delta \log \sigma_{\mathrm{c}}|$ lifts AUC to 0.993 and achieves the best MV vs. TV separation (0.935). Hyperparameter ablations further show that the local score remains stable across an order-of-magnitude variation in escape radius $r$, where global scores degrade noticeably on TV pairs.
- **Signed caption gaps dominate pair-specific memorization**: On TV caption swaps, the prompt-only baseline collapses to 0.184 AUC and the image-dependent baseline reaches 0.696, whereas signed $\Delta \log \sigma_{\mathrm{c}}$ achieves 0.939 (0.908 on MV) by preserving negative gaps induced when a mismatched caption disrupts retention relative to the unconditional branch.
- **Critical scale detects memorization before reverse sampling does**: In the overfitting sweep at $N=2000$, sampling produces only 4 copies out of 50,000 draws while $\sigma_{\mathrm{c}}$ still separates training from held-out images at 0.897 AUC. In the rarity experiment, sampling requires $m \approx 8$ across all four sources, whereas among added images never generated in $10^5$ samples, $\sigma_{\mathrm{c}}$ flags 88.2% of colour MNIST, 48.6% of SVHN, 25.6% of CIFAR-10, and 22.0% of CIFAR-100 at a 5% false-positive rate.
- **Isolation outweighs multiplicity, and exact denoisers upper-bound trained networks**: Across all 1,047 controlled training images, $\kappa$ never exceeds 1 (max 0.82). In a joint fit over the 288 added rarity images, doubling kernel distance scales network $\sigma_{\mathrm{c}}$ by 4.25× compared to 1.49× per doubling of multiplicity, mirroring the exact-denoiser scaling law.
- **Strongly negative wrong-caption gaps reveal unconditional memorization**: Evaluating MV images under five unrelated captions shows that strongly negative $\Delta \log \sigma_{\mathrm{c}}$ correlates with higher unconditional $\sigma_{\mathrm{c}}$ and lower unconditional quadrant-inpainting RMSE, confirming that certain images act as attractors even without text conditioning. Qualitatively, high local $|\Delta \log \sigma_{\mathrm{c}}^u|$ regions align cleanly with consistently replicated areas across five caption generations.

## Highlights & Insights
- **Deterministic scale-space dynamics as a clean lens on diffusion weights**: Iterating a single trained denoiser at fixed noise levels maps memorization versus generalization directly onto Gaussian mean-shift mode merging, decoupling what the network has stored from sampler trajectories, random seeds, and CFG dynamics.
- **Fixed points versus transients separate memorization from membership**: Memorized duplicates are true fixed points whose $\sigma_{\mathrm{c}}$ barely changes between $K=50$ and $K=500$, whereas single-occurrence training images and held-out images are transients whose $\sigma_{\mathrm{c}}$ drops by over two orders of magnitude (yielding 0.528 AUC between $m=1$ training and test images).
- **Unified path from detection to interpretability**: Without training auxiliary probes, the same critical-scale primitive naturally yields conditional-unconditional attribution and latent-space memorization heatmaps, and can readily transfer to audio/video diffusion models or extend to prompt-token localization.

## Limitations & Future Work
- **Formal gap between exact denoisers and trained networks**: All analytical theorems hold for the exact empirical denoiser; although controlled experiments confirm qualitative transfer, formally explaining how architectural inductive biases (e.g., Kamb & Ganguli, 2024) shape $\kappa(x)$ in trained networks remains open.
- **Qualitative localization and near-zero gap ambiguity**: Spatial localization on Stable Diffusion is evaluated qualitatively against five-sample visual consistency rather than quantitative region-level benchmarks. Moreover, near-zero wrong-caption gaps are inherently ambiguous—occurring both when neither branch retains the image and when both do—and must be read alongside absolute unconditional $\sigma_{\mathrm{c}}$.
- **Computational cost and future extensions**: Log-space bisection over $K$-step rollouts (or 24-grid evaluations for local maps) is heavier than single-step noise-difference heuristics for dataset-wide scanning. Extending local perturbations to caption tokens and pairing attractor localization with neuron-level attribution for targeted unlearning are promising next steps.

## Related Work & Insights
- **vs Wen et al. (2024)**: Wen et al. score prompts via conditional-unconditional noise-prediction norms $\|\epsilon_c - \epsilon_{\varnothing}\|$, achieving 0.999 AUC on MV/TV vs. controls at low cost, but failing on caption swaps (0.184 on TV) and offering no spatial localization; critical-scale gaps jointly test candidate image-caption pairs, substantially improving swap detection (0.939) and adding spatial and unconditional interpretability at higher inference cost.
- **vs Fumero et al. (2026a)**: Fumero et al. iterate an autoencoder map to link latent fixed points and attractors with memorization and generalization; this work generalizes that dynamical view to diffusion models, where the noise level $\sigma$ supplies a natural scale axis along which attractor persistence can be measured quantitatively.
- **vs Biroli et al. (2024) / Sclocchi et al. (2025) / Jain et al. (2025)**: Prior multiscale and basin analyses study reverse-time generation trajectories and how CFG steers samples into memorized basins; fixing $\sigma$ instead probes each sample's static attractor width directly, catching memorized outliers and borderline overfit samples that reverse sampling rarely visits.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reinterpreting diffusion models as noise-indexed deterministic mean-shift dynamical systems is crisp, principled, and highly original.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 2D validation, three controlled CIFAR-10 interventions (duplication, overfitting, rarity), and Stable Diffusion detection/inpainting, though spatial localization lacks quantitative metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean progression from geometric intuition and formal proofs to controlled ablations and large-scale interpretability, backed by high-signal figures.
- Value: ⭐⭐⭐⭐☆ Offers an interpretable, label-free auditing toolkit for diffusion memorization and opens clear directions for studying generalization boundaries and targeted unlearning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Scale Space Diffusion: Integrating Scale Space into the Diffusion Process](../../CVPR2026/image_generation/scale_space_diffusion.md)
- [\[ICLR 2027\] Purify Before You Align: Improving Representation Alignment for Diffusion Models](purify_before_you_align_improving_representation_alignment_for_diffusion_models.md)
- [\[ICLR 2027\] Registers Matter for Pixel-Space Diffusion Transformers](registers_matter_for_pixel-space_diffusion_transformers.md)
- [\[ICML 2026\] Evaluating the Representation Space of Diffusion Models via Self-Supervised Principles](../../ICML2026/image_generation/evaluating_the_representation_space_of_diffusion_models_via_self-supervised_prin.md)
- [\[CVPR 2025\] Memories of Forgotten Concepts](../../CVPR2025/image_generation/memories_of_forgotten_concepts.md)

</div>

<!-- RELATED:END -->

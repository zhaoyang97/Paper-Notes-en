---
title: >-
  [Paper Note] One-Step Generative Modeling via Wasserstein Gradient Flows
description: >-
  [ICLR 2027][Image Generation][Wasserstein Gradient Flow] W-Flow trains a one-step generator by compressing a Sinkhorn-divergence Wasserstein gradient flow with two-batch debiased self-transport and velocity-level CFG, achieving 1.29 FID on ImageNet 256x256 in 1 NFE.
tags:
  - ICLR 2027
  - Image Generation
  - One-Step Generation
  - Wasserstein Gradient Flow
  - Sinkhorn Divergence
  - Optimal Transport
date: 2026-12-19
content_hash: 450bed04168dbeae
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_wasserstein_gradient_flows/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_wasserstein_gradient_flows/) for clean math rendering, diagrams, and cross-venue search.

# One-Step Generative Modeling via Wasserstein Gradient Flows

**Conference**: ICLR 2027  
**arXiv**: [2605.11755](https://arxiv.org/abs/2605.11755)  
**OpenReview**: [https://openreview.net/forum?id=8OOcB31XYc](https://openreview.net/forum?id=8OOcB31XYc)  
**Paper**: [Project Page](https://hanjq17.github.io/W-Flow/)  
**Area**: Image Generation  
**Keywords**: one-step generation, Wasserstein gradient flow, Sinkhorn divergence, optimal transport, classifier-free guidance  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_wasserstein_gradient_flows/](https://en.papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_wasserstein_gradient_flows/)  

## TL;DR
W-Flow defines training-time distributional evolution via a Sinkhorn-divergence Wasserstein gradient flow and compresses these globally coordinated optimal-transport particle updates into a static one-step generator, achieving a state-of-the-art 1.29 FID on ImageNet 256x256 in 1 NFE with roughly 100x faster sampling than multi-step diffusion models of comparable quality.

## Background & Motivation
Diffusion models and flow matching achieve remarkable image synthesis fidelity, yet sampling requires iterating through dozens or hundreds of sequential denoising or velocity-field evaluations, incurring substantial latency and compute cost. Few-step or one-step distillation methods and from-scratch trajectory-consistency models (such as Consistency Models, MeanFlow, and iMeanFlow) reduce inference steps, but their training signals still inherit a predefined forward-noising transport path designed for iterative sampling. Conversely, direct one-step static mappings—ranging from GANs to the recent Drifting Model that moves particles under heuristic attractive and repulsive kernel fields—either suffer from unstable minimax optimization or lack a principled distributional dynamics guarantee, leaving them susceptible to spurious stationary points and mode collapse on imbalanced distributions.

The underlying tension is that training benefits from an iterative distributional evolution that senses global discrepancy and admits the target distribution as its unique equilibrium, whereas inference demands compressing that entire evolution into a single forward pass. Applying classical Wasserstein gradient flows (WGFs) via the implicit Jordan–Kinderlehrer–Otto (JKO) scheme requires solving an expensive inner adversarial dual problem at every step, preventing large-scale high-dimensional scaling. Meanwhile, using simpler energy functionals such as MMD or KL divergence introduces severe practical failure modes: MMD gradients vanish when model and data distributions are far apart, and KL divergence requires approximating the intractable score $\nabla \log q_t$, causing estimation bias and training instability.

This paper decouples the design of training-time distributional dynamics from generator parameterization: an explicit optimal-transport (OT) gradient flow prescribes each local particle displacement in distribution space, and a static neural generator absorbs each update via stop-gradient regression without inner dual loops or differentiating through OT solvers. **Core idea: instantiate a Wasserstein gradient flow with the debiased Sinkhorn divergence, compute a globally coordinated velocity field as the difference between generated-to-real and two-batch debiased generated-to-generated barycentric projections, inject velocity-level classifier-free guidance, and compress the resulting particle dynamics into a one-step generator.**

## Method

### Overall Architecture
W-Flow learns a deterministic static pushforward map $f_\theta$ that transforms samples from a reference distribution (standard Gaussian noise, or directly a source data distribution for domain transfer) into target samples in a single forward pass. At each training iteration, the current generator produces two independent batches of generated particles alongside real target particles (and optional unconditional real samples); all particles are embedded into a feature space via a frozen pretrained encoder, where Sinkhorn-Knopp iterations compute the generated-to-real and generated-to-generated barycentric projections to form the Sinkhorn velocity field and velocity-level CFG term. An explicit Euler displacement along this velocity field yields fixed stop-gradient regression targets, and the generator is updated by minimizing mean squared error against those targets, progressively compressing the continuous-time distributional flow into a single-step neural map.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference + Real Samples<br/>(Conditional / Unconditional)"] --> B["One-Step Generator + Feature Map<br/>Two Independent Gen Batches & Targets"]
    B --> C["Sinkhorn-Divergence WGF<br/>Solve Gen-to-Real & Gen-to-Gen EOT"]
    C --> D["Two-Batch Debiased Self-Transport<br/>Barycentric Projection Difference"]
    D --> E["Velocity-Level CFG<br/>Add Cond. vs. Uncond. Projection Shift"]
    E --> F["Stop-Gradient Local Regression<br/>Update One-Step Generator"]
```

### Key Designs

**1. Sinkhorn-Divergence WGF: Replacing heuristic local drift with global optimal transport**

Heuristic particle dynamics such as Drifting Model guarantee only that the target distribution is a stationary point ($q = p \Rightarrow V = 0$), not the converse, so training can stall at spurious equilibria where $V = 0$ while $q \neq p$; kernel-based MMD also suffers from vanishing gradients under large support mismatch, and KL divergence relies on noisy KDE score estimation. W-Flow formulates the continuous-time evolution in Wasserstein space using the debiased Sinkhorn divergence $S_\varepsilon(q, p) = \mathrm{OT}_\varepsilon(q, p) - \frac{1}{2}\mathrm{OT}_\varepsilon(q, q) - \frac{1}{2}\mathrm{OT}_\varepsilon(p, p)$ with quadratic ground cost $c(x, y) = \frac{1}{2}\|x - y\|^2$, evolving $q_t$ via the continuity equation $\partial_t q_t + \nabla \cdot (q_t V_t) = 0$.

By the envelope theorem on the dual entropic OT potentials, the negative spatial gradient of the first variation admits a closed-form velocity field equal to the difference of two barycentric projections:

$$V_{q,p}^{\varepsilon}(x) = -\nabla \frac{\delta S_{\varepsilon}(\cdot, p)}{\delta q}(q)(x) = T_{q,p}^{\varepsilon}(x) - T_{q,q}^{\varepsilon}(x)$$

Here $T_{q,p}^{\varepsilon}(x) = \int y\,\pi_{q,p}^{\varepsilon}(dy \mid x)$ attracts each generated particle toward its mass-conserving OT barycenter on the target distribution, while $T_{q,q}^{\varepsilon}(x)$ acts as a self-interaction correction that cancels entropic shrinkage bias. Because Sinkhorn divergence satisfies $V_{q,p}^{\varepsilon} \equiv 0 \iff q = p$, the dynamics admit no spurious equilibria, and the global marginal constraints on the batch coupling prevent dominant clusters from swallowing minority modes.

**2. Two-Batch Debiased Self-Transport: Eliminating self-matching and diagonal-mask bias**

Estimating the self-transport term $\mathrm{OT}_\varepsilon(\hat{q}_t, \hat{q}_t)$ from a single mini-batch $\{x_i\}_{i=1}^N$ introduces a severe self-matching artifact: each particle can match itself at zero cost, concentrating coupling mass on the diagonal and collapsing distribution tails (illustrated on a 2D Gaussian in Fig. 3). The diagonal-masking workaround used in prior work ($C_{ii} = \infty$) forces each particle $x_i$ to transport its mass to the leave-one-out empirical distribution $\hat{q}_{-i}$, artificially pushing particles away even from true density peaks with an $\mathcal{O}(1/B)$ structural bias.

W-Flow resolves this cleanly by drawing a second independent reference batch and passing it through the current generator under stop-gradient to obtain $\{x'_l\}_{l=1}^N$. Sinkhorn-Knopp iterations then compute $T_{\hat{q}_\theta,\hat{p}}^\varepsilon(x_i)$ against real data and $T_{\hat{q}_\theta,\hat{q}'_\theta}^\varepsilon(x_i)$ between the two independent generated batches. Because particles in the two batches are independent, a particle can match arbitrarily close neighbors without artificial infinite-cost diagonal penalties, preserving consistency even at small batch sizes and enabling the authors to prove uniform $\mathcal{W}_2$ convergence of the finite-particle Euler dynamics to the continuous-time WGF as $N, M \to \infty$ and $\eta \to 0$ (Theorem 3.1).

**3. Velocity-Level CFG: Baking exponentially tilted guidance into a single-step map**

To embed classifier-free guidance into a one-step generator without extra inference passes, Drifting Model applies distribution guidance by mixing unconditional samples with weight $w$ into the repulsive distribution. However, this implicitly targets a linearly extrapolated distribution $p(x|c) + w(p(x|c) - p(x|\varnothing))$, deviating from the exponentially tilted target $p(x|c)\big(p(x|c)/p(x|\varnothing)\big)^w$ of standard diffusion CFG.

W-Flow instead injects guidance directly at the velocity-field level by computing an additional Sinkhorn barycentric projection from conditional generated particles to unconditional real data and adding the scaled conditional-minus-unconditional shift:

$$\tilde{V}_{q_\theta,p}^{\varepsilon,w}(x_i) = \left(T_{q_\theta(\cdot|c),p(\cdot|c)}^{\varepsilon}(x_i) - T_{q_\theta(\cdot|c),q_\theta(\cdot|c)}^{\varepsilon}(x_i)\right) + w\left(T_{q_\theta(\cdot|c),p(\cdot|c)}^{\varepsilon}(x_i) - T_{q_\theta(\cdot|c),p(\cdot|\varnothing)}^{\varepsilon}(x_i)\right)$$

Proposition A.1 proves that under KL divergence, this exact velocity-level correction yields the WGF whose unique global minimizer is the standard exponentially tilted CFG distribution. Adopting the same geometric construction under Sinkhorn divergence preserves barycentric interpretability and produces a substantially better FID–IS tradeoff across guidance scales.

**4. Stop-Gradient Local Regression & Feature-Space Lifting: Stable compression without differentiating through OT**

Explicitly composing $K$ local Euler maps $g^{(k)}(x) = x + \eta V^{(k)}(x)$ would scale inference cost linearly with $K$, whereas backpropagating directly through iterative Sinkhorn solvers is memory-heavy and numerically brittle. At every training step, W-Flow computes a fixed displaced target $\tilde{x}_i = \mathrm{sg}(x_i + \eta V^\varepsilon(x_i))$ and regresses the static generator output $f_\theta(z_i)$ toward it with squared $\ell_2$ loss. The stop-gradient aligns exactly with explicit Euler discretization, avoids differentiating through Sinkhorn-Knopp iterations, and vanishes if and only if the velocity field is zero. For high-dimensional image synthesis, generated and real particles are first lifted through frozen pretrained feature encoders $\phi$ (multi-stage latent-MAE ResNet features), where Sinkhorn projections and regression losses are computed while gradients flow back through $\phi$ into the generator.

### Loss & Training
The per-step training objective regresses generator outputs onto the explicit Euler particle targets in feature (or data/latent) space:

$$\mathcal{L}_{\text{W-Flow}}(\theta) = \frac{1}{N}\sum_{i=1}^{N}\left\|x_i - \mathrm{sg}\!\left(x_i + \eta\,\tilde{V}_{\widehat{q}_\theta,\widehat{p}}^{\varepsilon,w}(x_i)\right)\right\|^2,\quad x_i = f_\theta(z_i)$$

For ImageNet 256x256 main experiments, W-Flow uses a DiT generator (B/2, L/2, XL/2 with 16 register tokens and 32 style embedding tokens) operating in the $32\times 32\times 4$ SD-VAE latent space, paired with a frozen pretrained latent-MAE ResNet feature encoder (base width 640, 3k-step classification fine-tuned) summing losses across multiple feature maps. Models are trained from scratch for 1280 epochs (200k steps; roughly 3 days for L/2 on 8 Nvidia H100 GPUs) using AdamW ($\beta_1=0.9, \beta_2=0.95$, EMA decay 0.999, gradient clip 2.0), effective batch size 8192 ($128$ classes $\times 64$ generated samples per class), and step size $\eta=1.0$. CFG scale $w \in [0, 3]$ is sampled from power-law schedules during training with 32 unconditional samples per step, and swept in $[0.0, 2.5]$ at inference. Notably, in the main ImageNet runs, B/2 uses $L=10, \varepsilon=0.05$, whereas L/2 and XL/2 use only $L=1$ Sinkhorn iteration (with $\varepsilon=0.01$ for XL/2).

## Key Experimental Results

### Main Results
On class-conditional ImageNet 256x256 generation (50K-sample FID, all generators trained from scratch without teacher distillation), W-Flow sets a new one-step state of the art while achieving near-100x wall-clock speedup on an Nvidia H100 GPU (batch size 4, including VAE decoding):

| Model | Family | #Params (Gen + Dec) | NFE | FID ↓ | IS ↑ | H100 Throughput (img/s) |
|-------|--------|---------------------|-----|-------|------|-------------------------|
| DiT-XL/2 | Multi-step Diffusion | 675M+49M | 250x2 | 2.27 | 278.2 | - |
| SiT-XL/2 | Multi-step Flow | 675M+49M | 250x2 | 2.06 | 270.3 | 0.93 (1x) |
| LightningDiT-XL/2 | Multi-step Diffusion | 675M+70M | 250x2 | 1.35 | 295.3 | 1.14 (1.22x) |
| StyleGAN-XL | GAN | 166M | 1 | 2.30 | 265.1 | - |
| MeanFlow-XL/2 | One-step Flow | 676M+49M | 1 | 3.43 | - | - |
| iMeanFlow-XL/2 | One-step Flow | 610M+49M | 1 | 1.72 | 282.0 | - |
| Drifting Model, B/2 | Drifting | 133M+49M | 1 | 1.75 | 263.2 | - |
| Drifting Model, L/2 | Drifting | 463M+49M | 1 | 1.54 | 258.9 | - |
| **W-Flow, B/2** | **WGF One-step** | **133M+49M** | **1** | **1.52** | **271.8** | **107.76 (115.87x)** |
| **W-Flow, L/2** | **WGF One-step** | **463M+49M** | **1** | **1.35** | **272.5** | **84.88 (91.27x)** |
| **W-Flow, XL/2** | **WGF One-step** | **679M+49M** | **1** | **1.29** | **265.4** | **77.88 (83.74x)** |

Training convergence comparison (ImageNet 256x256, FID ↓): after just 384 epochs, W-Flow B/2 (1.75) and L/2 (1.55) already match the 1280-epoch Drifting Model (1.75 / 1.54), and continue improving to 1.63 / 1.46 at 640 epochs and 1.52 / 1.35 at 1280 epochs—more than 3x faster convergence.

### Ablation Study
Controlled ablations are conducted in SD-VAE latent space on ImageNet 256x256 using a DiT-B/2 backbone trained from scratch for 100 epochs (default $\varepsilon=0.05$, 50K-sample 1-NFE FID):

| Dimension | Config | FID (1-NFE) ↓ | Note |
|-----------|--------|---------------|------|
| Energy Functional (dist. CFG) | Drifting Model | 8.46 | Heuristic kernel-drift baseline |
| Energy Functional (dist. CFG) | Squared MMD | 10.40 | Vanishing kernel gradients at large distance |
| Energy Functional (dist. CFG) | KL Divergence | 10.17 | KDE score bias (improves to 7.68 with velo. CFG) |
| Energy Functional (dist. CFG) | **Sinkhorn Divergence** | **7.29** | OT-driven WGF beats Drifting by 1.17 FID |
| CFG & $\varepsilon$ | $\varepsilon=0.05$, dist. CFG | 7.29 | Distribution-level linear extrapolation |
| CFG & $\varepsilon$ | **$\varepsilon=0.05$, velo. CFG** | **7.08** | Best default configuration |
| CFG & $\varepsilon$ | $\varepsilon=0.025$ / $0.075$, velo. CFG | 7.11 / 7.26 | Stable across entropic regularization values |
| OT Cost & Self-Transport | $\ell_2$ cost $\|\cdot\|$, 2-batch | 7.16 | Trails quadratic cost $\frac{1}{2}\|\cdot\|^2$ (7.08) |
| OT Cost & Self-Transport | Quadratic cost, 1-batch (no mask) | 17.57 | Severe collapse from self-matching bias |
| OT Cost & Self-Transport | Quadratic cost, 1-batch + diag. mask | 7.45 | Mitigates collapse but retains $\mathcal{O}(1/B)$ bias |
| OT Cost & Self-Transport | **Quadratic cost, 2-batch debiased** | **7.08** | Unbiased and theoretically consistent |
| Sinkhorn Iterations (dist. CFG) | $L = 1 / 5 / 10 / 20$ | 7.92 / 7.45 / 7.29 / 7.33 | Plateaus around 10 iterations |

### Key Findings
- **Debiased self-transport is decisive**: replacing the naive single-batch self-transport estimator (17.57 FID) with the two-batch estimator (7.08 FID) cuts FID by 10.49, and outperforms the diagonal-masking heuristic (7.45 FID) by another 0.37, confirming the impact of eliminating self-matching and $\mathcal{O}(1/B)$ leave-one-out bias.
- **Sinkhorn WGF and velocity-level CFG reinforce each other**: under identical distribution guidance, Sinkhorn divergence (7.29) clearly beats Drifting (8.46), KL (10.17), and MMD (10.40); adding velocity-level CFG improves Sinkhorn to 7.08 and drops KL divergence from 10.17 to 7.68 (surpassing Drifting), validating the generality of velocity guidance across energy functionals.
- **Strong parameter efficiency and scaling**: the 133M-parameter W-Flow B/2 (1.52 FID) already outperforms the 463M-parameter Drifting Model L/2 (1.54 FID), while scaling to L/2 (1.35) and XL/2 (1.29) yields consistent gains at 77.88–107.76 img/s on a single H100—83.74x–115.87x faster than 250-step SiT-XL/2 and ~74x faster than 1.35-FID LightningDiT-XL/2 (1.14 img/s).
- **Superior domain transfer and minority mode coverage**: on FFHQ 512-dim ALAE latent age translation (ages 55–100 to 18–30), residual-parameterized W-Flow ($f_\theta(z)=z+\mathcal{N}_\theta(z)$) achieves shorter latent $\ell_2$ transport distances and better identity preservation; on an imbalanced FFHQ target (95% senior, 5% child faces), Drifting Model generates 0 child faces out of 100 random samples, whereas W-Flow produces 4 child faces, closely matching the 5% target proportion.

## Highlights & Insights
- **Bypassing JKO inner loops with explicit Euler + stop-gradient compression**: instead of solving adversarial dual subproblems at every JKO step or differentiating through iterative OT solvers, W-Flow directly evaluates the closed-form Sinkhorn barycentric velocity field and compresses local displacements via stop-gradient MSE regression.
- **Reframing repulsion as two-batch independent self-transport**: sampling a second independent generated batch removes both zero-cost self-matching and $\mathcal{O}(1/B)$ diagonal-mask bias in a few lines of code, while unlocking the continuous-time convergence proof in Theorem 3.1.
- **Unified view of velocity-level CFG across divergences**: proving via Proposition A.1 that velocity-difference guidance exactly recovers the exponentially tilted CFG target under KL divergence gives a principled template transferable to other non-score-based particle or energy-functional generators.
- **Natural extension to arbitrary-source one-step domain transfer**: because WGFs do not require a Gaussian prior, setting $p_{\mathrm{ref}}$ to source data with a zero-initialized residual generator yields short, semantically faithful transport maps applicable to image translation, editing, and policy optimization.

## Limitations & Future Work
- **Limited task and modality scope**: experiments focus on class-conditional ImageNet 256x256 and FFHQ latent-space benchmarks; scaling to higher resolutions, open-vocabulary text-to-image synthesis, or video generation remains untested.
- **Reliance on pretrained feature encoders**: large-scale ImageNet training still depends on frozen pretrained latent-MAE ResNet encoders to define the semantic OT space, and encoder selection and multi-layer weighting remain heuristic rather than fully end-to-end.
- **Gap between particle theory and neural optimization**: Theorem 3.1 establishes asymptotic convergence of bounded-support finite-particle Euler dynamics, without characterizing finite-capacity neural approximation error, finite batch sizes, or non-convex optimization through nonlinear feature maps.
- **Unexplained $L=1$ scaling behavior in main runs**: Appendix Table 5 uses $L=1$ Sinkhorn iteration for L/2 and XL/2 despite $L=10$ outperforming $L=1$ in the 100-epoch B/2 ablation (7.29 vs. 7.92); understanding why a single Sinkhorn step suffices at larger scale and longer training warrants further study.

## Related Work & Insights
- **vs Drifting Model (Deng et al., 2026)**: both train one-step DiT generators using interactive particle velocity fields with stop-gradient, but Drifting Model relies on heuristic attractive/repulsive kernels, diagonal masking, and distribution-level linear CFG; W-Flow replaces these with Sinkhorn-divergence WGF, two-batch debiased self-transport, and velocity-level CFG, matching Drifting's 1280-epoch FID in 384 epochs and pushing one-step ImageNet FID to 1.29.
- **vs One-Step Diffusion / Flow Models (MeanFlow, iMeanFlow, iCT, Shortcut)**: diffusion/flow shortcuts either distill multi-step teachers or enforce self-consistency along predefined Gaussian noising/interpolation paths; W-Flow abandons predefined noising trajectories altogether in favor of distributional steepest descent and natively supports non-Gaussian source distributions for domain transfer.
- **vs Classical WGF & Sinkhorn GANs (JKO-Flow, Sinkhorn GAN)**: JKO-based WGFs require costly inner adversarial optimization and Sinkhorn GANs backpropagate through iterative OT solvers; W-Flow uses closed-form barycentric velocities with stop-gradient regression to scale WGF training cleanly to ImageNet 256x256 without adversarial critics.
- **vs Concurrent Sinkhorn-Drifting (He et al., 2026)**: concurrent work also connects Drifting Models to Sinkhorn-divergence WGFs and studies statistical field approximation; W-Flow further proves convergence of the induced particle dynamics to the continuous continuity equation, introduces two-batch self-transport and velocity-level CFG, and demonstrates large-scale ImageNet 256x256 SOTA performance.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies debiased Sinkhorn-divergence Wasserstein gradient flows, two-batch self-transport, and velocity-level CFG into a principled one-step generative paradigm free from predefined diffusion paths.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong ImageNet 256x256 scaling, thorough ablations, H100 throughput benchmarks, and FFHQ domain-transfer/mode-coverage tests; adding T2I or encoder-free experiments would further broaden validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean progression from continuous-time variational principles to finite-particle algorithms, convergence proofs, and practical large-scale recipes.
- Value: ⭐⭐⭐⭐⭐ Delivers 1.29 FID in 1 NFE with ~100x faster sampling and clear gains in mode coverage and domain transfer, offering high practical and theoretical value for fast generative modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] One-Step Generative Modeling via Unbalanced Optimal Transport](one-step_generative_modeling_via_unbalanced_optimal_transport.md)
- [\[NeurIPS 2026\] Beckmann Transport Models: From Autonomous Flows to One-Step Maps](../../NeurIPS2026/image_generation/beckmann_transport_models_from_autonomous_flows_to_one-step_maps.md)
- [\[ICLR 2026\] TwinFlow: Realizing One-step Generation on Large Models with Self-adversarial Flows](../../ICLR2026/image_generation/twinflow_realizing_one-step_generation_on_large_models_with_self-adversarial_flo.md)
- [\[NeurIPS 2026\] Generative Modeling via Drifting](../../NeurIPS2026/image_generation/generative_modeling_via_drifting.md)
- [\[ICLR 2027\] FlowBender: Feedback-Aware Training for Self-Correcting Conditional Flows](flowbender_feedback-aware_training_for_self-correcting_conditional_flows.md)

</div>

<!-- RELATED:END -->

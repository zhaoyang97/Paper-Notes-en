---
title: >-
  [Paper Note] One-Step Generative Modeling via Unbalanced Optimal Transport
description: >-
  [ICLR 2027][Image Generation][Unbalanced Optimal Transport] UOT-GF introduces symmetrized source-fixed unbalanced optimal transport for one-step drifting generation, reaching 1.22 FID at 1-NFE on ImageNet-256 with a unified kinetic theory.
tags:
  - ICLR 2027
  - Image Generation
  - Unbalanced Optimal Transport
  - One-Step Generation
  - Wasserstein Gradient Flow
date: 2026-12-19
content_hash: 87e26044e2c16eaa
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_unbalanced_optimal_transport/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_unbalanced_optimal_transport/) for clean math rendering, diagrams, and cross-venue search.

# One-Step Generative Modeling via Unbalanced Optimal Transport

**Conference**: ICLR 2027  
**arXiv**: [2609.32708](https://arxiv.org/abs/2609.32708)  
**OpenReview**: [https://openreview.net/forum?id=MfjkNRJYDT](https://openreview.net/forum?id=MfjkNRJYDT)  
**Area**: Image Generation  
**Keywords**: One-Step Generation, Unbalanced Optimal Transport, Wasserstein Gradient Flow, Drifting Models, Sinkhorn Divergence  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_unbalanced_optimal_transport/](https://en.papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_unbalanced_optimal_transport/)  

## TL;DR
This paper proposes Unbalanced Optimal Transport Gradient Flow (UOT-GF), which replaces balanced mini-batch optimal transport in one-step drifting models with a symmetrized source-fixed UOT velocity field, achieving a 1-NFE FID of 1.22 on ImageNet 256x256 (DiT-XL/2) alongside a unified Vlasov-Fokker-Planck kinetic theory.

## Background & Motivation
Diffusion and flow-matching models deliver strong visual fidelity but require tens to hundreds of network evaluations at inference time, while GANs achieve one-step sampling at the cost of adversarial training instability. Drifting models and W-Flow offer a simulation-free alternative: they amortize distribution transport into training by estimating a velocity field from generated particles toward real data at each iteration and regressing the generator onto an explicit Euler update, enabling single-pass sampling. W-Flow interprets this update as a Wasserstein gradient flow of the balanced entropic Sinkhorn divergence and demonstrates competitive 1-NFE generation on ImageNet-256.

In large-scale training, however, the drifting velocity field must be estimated from finite mini-batches of generated and real samples. On diverse datasets such as ImageNet, where individual classes vary widely in pose, appearance, and background, a single mini-batch rarely mirrors the true prevalence of underlying modes—some patterns are incidentally oversampled while others are missing or corrupted. Balanced optimal transport enforces exact mass conservation on both marginals within every mini-batch, forcing generated particles to match incidental batch compositions and pulling couplings across distant modes.

Simply relaxing both marginals via standard symmetric unbalanced optimal transport (such as Sejourne's two-sided KL-UOT) is not a cure-all: under stronger relaxation, two-sided relaxation degrades below balanced transport. The authors identify that generated and real samples should be treated asymmetrically in each directional transport solve. **Core idea: formulate one-step drifting as a symmetrized source-fixed Unbalanced Optimal Transport Gradient Flow (UOT-GF) that keeps the source marginal strictly fixed while softly relaxing only the target marginal via KL divergence, averaging forward and reverse forces so that mini-batch reweighting is permitted while retaining at least half of each distribution's reference mass.**

## Method

### Overall Architecture
UOT-GF preserves the latent-space one-step pipeline of W-Flow: a DiT generator maps random noise, class label, and guidance weight into SD-VAE latents in a single forward pass, and a frozen pretrained latent-MAE encoder extracts multi-scale feature blocks where transport costs are computed. Instead of balanced Sinkhorn plans, UOT-GF solves symmetrized source-fixed unbalanced transport problems in the log domain to form cross-interaction and self-interaction velocity fields, combines them with velocity-space classifier-free guidance (CFG), and updates the generator by regressing onto stop-gradient explicit Euler targets. Inference remains a single generator forward pass followed by VAE decoding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Noise z + class c + guidance w"] --> B["DiT one-step latent generation<br/>& frozen MAE multi-block features"]
    B --> C["Symmetrized Source-Fixed UOT Energy & Force<br/>Forward/reverse solves: fixed source, KL-relaxed target"]
    C --> D["Log-Domain Source-Fixed Sinkhorn Solver<br/>Final source projection enforces exact row sums"]
    D --> E["Velocity-Space Guidance & Self-Debiasing<br/>Combine conditional, self, and unconditional velocities"]
    E --> F["Explicit Euler Target Regression<br/>Stop-gradient MSE update on generator"]
```

### Key Designs

**1. Symmetrized Source-Fixed UOT Energy & Force: mitigating mini-batch imbalance without two-sided collapse**

Exact marginal matching in balanced OT forces every oversampled or outlying real sample in a mini-batch to receive full mass, whereas relaxing both marginals simultaneously allows excessive mass distortion when the relaxation strength $\tau$ decreases. UOT-GF defines each directed transport problem $\mathrm{UOT}^{\iota,\mathrm{KL}}(\alpha_1,\alpha_2)$ with a hard convex indicator constraint $\iota$ on the source marginal $\alpha_1$ (every source particle must transport all of its mass) and a soft KL penalty of weight $\rho$ on the target marginal $\alpha_2$, parameterized by $\tau := \rho/(\rho+\varepsilon)$ (recovering balanced Sinkhorn as $\tau \to 1$).

To ensure that the target distribution $p$ remains a zero-force stationary point, the directed cost is symmetrized as $\mathcal{A}(\alpha_1,\alpha_2) = \tfrac{1}{2}[\mathrm{UOT}^{\iota,\mathrm{KL}}(\alpha_1,\alpha_2) + \mathrm{UOT}^{\iota,\mathrm{KL}}(\alpha_2,\alpha_1)]$ and debiased using the same asymmetric cost to form $\mathcal{E}_p(q) = \mathcal{A}(q,p) - \tfrac{1}{2}\mathcal{A}(q,q) - \tfrac{1}{2}\mathcal{A}(p,p)$. Taking the negative spatial gradient of its first variation yields the UOT transport force:

$$
F_p[q] = \tfrac{1}{2}\bigl[F^{(1)}_{q,p} + F^{(2)}_{p,q}\bigr] - \tfrac{1}{2}\bigl[F^{(1)}_{q,q} + F^{(2)}_{q,q}\bigr], \qquad F^{(k)}_{\alpha_1,\alpha_2}(\mathbf{x}) := r^{(k)}_{\alpha_1,\alpha_2}(\mathbf{x})\bigl(B^{(k)}_{\alpha_1,\alpha_2}(\mathbf{x}) - \mathbf{x}\bigr)
$$

where $B^{(k)}$ is the conditional barycenter and $r^{(k)} = d\pi_k/d\alpha_k$ is the marginal mass ratio. Under $(\iota,\mathrm{KL})$, the forward ratio satisfies $r^{(1)} \equiv 1$ while the reverse ratio satisfies $r^{(2)} > 0$ with unit integral. Averaging the forward plan and the transposed reverse plan produces an effective cross-interaction coupling $\bar{\pi} = \tfrac{1}{2}(\pi^{\to} + (\pi^{\leftarrow})^\top)$ obeying $\bar{\pi}_1 \ge \tfrac{1}{2}q$ and $\bar{\pi}_2 \ge \tfrac{1}{2}p$. Each distribution appears once as the fixed source and once as the relaxed target, permitting local sample reweighting while preventing either marginal from collapsing under stronger relaxation.

**2. Log-Domain Source-Fixed Sinkhorn Solver: exact source conservation under finite iterations**

For discrete mini-batches in each feature block, pairwise squared Euclidean distances form the cost matrix $\mathbf{C}$ and $K_{ij} = -C_{ij}/\varepsilon$. UOT-GF solves the source-fixed unbalanced problem in the log domain for $L$ iterations (default $L=10$, $\varepsilon=0.05$, $\tau=0.985$), alternating an exact log-sum-exp source projection with a $\tau$-damped KL target projection:

$$
\log a_i \leftarrow \log\tfrac{1}{N} - \operatorname{LSE}_j(K_{ij} + \log b_j), \qquad \log b_j \leftarrow \log\tfrac{1}{M} - \tau\operatorname{LSE}_i(K_{ij} + \log a_i)
$$

Crucially, after the $L$-iteration loop, one extra source projection is applied before forming $P_{ij} = \exp(\log a_i + K_{ij} + \log b_j)$. This guarantees exact row sums $\mathbf{P}\mathbf{1}_M = \tfrac{1}{N}\mathbf{1}_N$ up to floating-point precision for any finite $L$, keeping particle velocity scales properly normalized and preserving the half-mass lower bounds on the effective coupling even without running Sinkhorn to full convergence.

**3. Velocity-Space Guidance & Self-Debiasing: preserving 1-NFE sampling while avoiding diagonal self-matches**

Estimating the repulsive self-interaction term $F_{q,q}$ on the same generated batch introduces zero-cost diagonal self-matches that bias the coupling. UOT-GF instead draws two independent noise batches per class at each training step, computing $\widehat{\mathbf{v}}_{\mathrm{self}}$ between the primary generated batch and the second independent generated batch without needing a diagonal mask.

To support classifier-free guidance without doubling inference passes, the guidance weight $w \in [0,3]$ is sampled during training and fed directly as a conditioning input to the generator. Alongside the class-conditional velocity $\widehat{\mathbf{v}}_{\mathsf{c}}$ and self-interaction velocity $\widehat{\mathbf{v}}_{\mathrm{self}}$, the method estimates an unconditional velocity $\widehat{\mathbf{v}}_{\varnothing}$ toward a batch of real samples drawn across all classes, combining them as:

$$
\widehat{\mathbf{v}}^{\ell}_{\mathsf{c},i} = (\widehat{\mathbf{v}}_{\mathsf{c},i} - \widehat{\mathbf{v}}_{\mathrm{self},i}) + w\,(\widehat{\mathbf{v}}_{\mathsf{c},i} - \widehat{\mathbf{v}}_{\varnothing,i})
$$

The self-interaction term cancels out of the guidance difference, and inference simply fixes the searched scale $s = w+1$ for a single forward evaluation.

**4. Kinetic Lifting & Long-Time Analysis: connecting Vlasov-Fokker-Planck dynamics to drifting and stationary obstructions**

Because asymmetric marginal relaxation alters the energy and force geometry, the authors establish a continuous-time foundation by lifting the dynamics to phase space $(\mathbf{x},\mathbf{u})$ via a nonlinear Vlasov-Fokker-Planck equation driven by $F_p[q_t]$. They prove monotonic free-energy dissipation for $\mathcal{H}_{m,\beta}(\mu)$, establish a quantitative Kramers-Smoluchowski overdamped limit ($m \to 0$ at rate $\mathcal{O}(\sqrt{m})$), and take the zero-temperature limit ($\beta \to \infty$) to recover the first-order continuity equation $\partial_t q_t = -\gamma^{-1}\nabla\cdot(q_t F_p[q_t])$, whose explicit Euler step matches drifting training and reduces to W-Flow at $\tau \to 1$.

The long-time analysis also exposes an intrinsic obstruction of zero-temperature drifting: for any origin-symmetric target $p \neq \delta_{\mathbf{0}}$, the Dirac atom $q_t \equiv \delta_{\mathbf{0}}$ is a non-target stationary state for every choice of marginal penalties (including balanced W-Flow), because Wasserstein stationarity requires $\nabla\Phi_q = \mathbf{0}$ only on $\mathrm{supp}(q)$ and a continuity equation cannot split an atom. Under mixture convexity of $\mathcal{E}_p$, bounded $\chi^2(p\|q_t)$ coverage, and a uniform Poincare inequality along the trajectory, the authors prove $\mathcal{E}_p(q_t) = \mathcal{O}(t^{-1})$ and $\mathcal{W}_2(q_t,p) \to 0$.

### Loss & Training
All transport plans and velocities are computed under `no_grad`, and gradients flow into the generator solely through multi-block explicit Euler regression:

$$
\bar{\mathbf{x}}^{\ell}_{\mathsf{c},i} = \operatorname{sg}\big(\mathbf{x}_i + \eta\,\widehat{\mathbf{v}}^{\ell}_{\mathsf{c},i}\big), \qquad \mathcal{L}(\bm{\theta}) = \frac{1}{n_{\psi} N_{\mathsf{c}} N_{\mathrm{neg}}} \sum_{\ell, \mathsf{c}, i} \big\|\psi_{\ell}(f_{\bm{\theta}}(\mathbf{z}_{\mathsf{c},i};\mathsf{c},w)) - \bar{\mathbf{x}}^{\ell}_{\mathsf{c},i}\big\|^2
$$

Here $\psi_\ell$ denotes the $\ell$-th feature block of a frozen ResNet latent-MAE encoder, with default step size $\eta=1.0$, $\varepsilon=0.05$, $\tau=0.985$, and $L=10$ Sinkhorn iterations. DiT-B/2, L/2, and XL/2 generators (with 16 register tokens and 32 style embedding tokens) are trained from scratch in the $32\times 32\times 4$ SD-VAE latent space for 200K steps (1280 epochs, effective batch size 8192, AdamW, EMA decay 0.999).

## Key Experimental Results

### Main Results
Evaluated on class-conditional ImageNet $256\times 256$ under a unified ADM protocol (50K generated images), UOT-GF sets a new 1-NFE FID state of the art (1.22) among models trained from scratch and consistently improves over balanced W-Flow at matched settings.

| Method | Category / NFE | Params. | FID ↓ | IS ↑ | $\mathrm{FDr}^6$ ↓ | Precision ↑ | Recall ↑ |
|--------|----------------|---------|-------|------|------|-----------|--------|
| SiT-XL/2 | Latent multi-step ($250\times 2$) | 675M | 2.12 | 256.7 | 8.44 | 0.81 | 0.60 |
| SiT-XL/2-REPA | Latent multi-step + distill ($250\times 2$) | 675M | 1.42 | 306.1 | 5.45 | 0.80 | 0.65 |
| RAE-XL | Latent multi-step + distill ($50\times 2$) | 839M | 1.16 | 261.0 | 3.26 | 0.77 | 0.67 |
| Drift-L (pixel) | Pixel one-step (1) | 465M | 1.46 | 298.7 | 4.40 | 0.81 | 0.60 |
| Drift-L (latent) | Latent one-step (1) | 463M | 1.53 | 257.2 | 10.92 | 0.79 | 0.63 |
| iMF-XL | Latent one-step (1) | 610M | 1.82 | 278.9 | 8.39 | 0.78 | 0.63 |
| W-Flow-B (official) | Latent one-step (1) | 133M | 1.52 | 271.9 | 11.71 | 0.72 | 0.61 |
| W-Flow-L (official) | Latent one-step (1) | 463M | 1.36 | 271.7 | 10.49 | 0.71 | 0.63 |
| W-Flow-XL (official, 180K) | Latent one-step (1) | 679M | 1.33 | 265.6 | 9.54 | 0.68 | 0.67 |
| UOT-GF-B ($\tau=1$, retrained balanced) | Latent one-step (1) | 133M | 1.53 | 271.1 | 11.64 | 0.72 | 0.61 |
| **UOT-GF-B ($\tau=0.985$)** | Latent one-step (1) | 133M | **1.46** | 271.5 | 11.51 | 0.72 | 0.62 |
| **UOT-GF-L ($\tau=0.985$)** | Latent one-step (1) | 463M | **1.34** | 268.4 | 10.91 | 0.71 | 0.63 |
| **UOT-GF-XL ($\tau=0.985$, 100K)** | Latent one-step (1) | 679M | **1.26** | 287.6 | 9.65 | 0.72 | 0.63 |
| **UOT-GF-XL ($\tau=0.985$, 200K)** | Latent one-step (1) | 679M | **1.22** | 284.2 | 9.47 | 0.71 | 0.64 |

Note: In a controlled XL/2 comparison at 100K steps with identical settings, balanced transport ($\tau=1$) achieves 1.39 FID versus 1.26 FID for UOT-GF ($\tau=0.985$), confirming that the relaxation gain persists at scale.

### Ablation Study
Controlled ablations on DiT-B/2 at 30K steps (100 epochs, effective batch 4096, $\varepsilon=0.05$, $L=10$, CFG $s=1.50$) comparing balanced OT, two-sided KL-UOT, forward-only source-fixed UOT, and symmetrized source-fixed UOT across divergences and solver settings (Table 1):

| Config | FID ↓ | $\mathrm{FDr}^6$ ↓ | KD-DINOv2 ($\times 100$) ↓ | IS ↑ | Note |
|--------|-------|------|------|------|------|
| Balanced OT (W-Flow retrained) | 7.07 | 24.21 | 40.70 | 140.37 | both marginals fixed |
| Two-sided KL-UOT ($\tau=0.95$) | 7.17 | 24.90 | 43.12 | 145.28 | worse than balanced under stronger relaxation |
| Two-sided KL-UOT ($\tau=0.985$) | 7.03 | 23.77 | 39.75 | 142.57 | modest gain under mild relaxation |
| Two-sided KL-UOT ($\tau=0.99$) | 7.00 | 23.70 | 39.77 | 142.65 | best two-sided setting |
| Forward-only source-fixed KL ($\tau=0.985$) | 7.11 | 23.81 | 40.04 | 140.83 | lacks reverse symmetrization; worse FID |
| Sym. source-fixed Pearson-$\chi^2$ ($\tau=0.95$) | 7.06 | 23.80 | 39.55 | 144.07 | improves over balanced with $\chi^2$ penalty |
| Sym. source-fixed Hellinger ($\tau=0.95$) | 7.05 | 23.50 | 38.65 | 144.90 | strongest $\mathrm{FDr}^6$ among $\tau=0.95$ variants |
| Sym. source-fixed KL ($\tau=0.95$) | 6.94 | 23.63 | 39.46 | 145.08 | remains better than balanced under strong relaxation |
| **Sym. source-fixed KL ($\tau=0.985$)** | **6.86** | **23.54** | **39.32** | 143.28 | default full model ($6.86\pm 0.06$ over 3 seeds) |
| Sym. source-fixed KL ($\tau=0.985, L=1$) | 6.72 | 22.70 | 35.89 | 156.59 | best at 30K steps, but inferior to $L=10$ at 200K |
| Sym. source-fixed KL ($\tau=0.985, \eta=0.5$) | 7.10 | 24.21 | 40.31 | 141.49 | halved step size slows convergence |
| Sym. source-fixed KL ($\tau=0.985, \varepsilon=0.1$) | 7.54 | 25.29 | 43.52 | 143.13 | excessive entropic regularization degrades quality |

### Key Findings
- **Which marginal is relaxed matters**: Across all seven symmetrized source-fixed configurations in the 30K-step ablation, UOT-GF outperforms balanced transport on the six-backbone mean $\mathrm{FDr}^6$ (23.50–23.89 vs. 24.21) and in every individual feature space. Under stronger relaxation ($\tau=0.95$), two-sided KL-UOT degrades below balanced transport (7.17 FID, 24.90 $\mathrm{FDr}^6$), whereas symmetrized source-fixed KL-UOT still improves upon it (6.94 FID, 23.63 $\mathrm{FDr}^6$).
- **Symmetrization is essential**: Forward-only source-fixed transport matches the symmetrized family in $\mathrm{FDr}^6$ (23.81) but regresses in FID (7.11 vs. 7.07 baseline), confirming the role of bidirectional averaging in preserving stationary consistency and mass lower bounds.
- **Short-horizon vs. long-horizon Sinkhorn iterations**: While $L=1$ Sinkhorn iteration yields lower FID at 30K steps (6.72 vs. 6.86), the ranking reverses at 200K steps where $L=10$ clearly wins at both B/2 (1.46 vs. 1.54) and L/2 (1.34 vs. 1.40). Diagnostics on real ImageNet batches show that forward target reweighting is mild (0.92–1.03) yet highly consistent across contexts (Spearman $\rho=0.926$).
- **Coverage and precision-recall trade-offs**: At B/2 with matched settings and guidance ($s=1.19$), precision, recall, and coverage shift by less than 0.003 relative to balanced transport. The slightly lower recall at XL/2 (0.639 vs. 0.668 for official W-Flow-XL) aligns with the stronger guidance scale used at inference (1.14 vs. 1.09).

## Highlights & Insights
- **Asymmetric marginal relaxation as a zero-overhead geometric upgrade**: Encoding the intuition that every generated sample must be transported while real mini-batch targets may be softly reweighted into a symmetrized $(\iota,\mathrm{KL})$ Sinkhorn solver delivers consistent FID gains across model scales without adding parameters or inference cost.
- **Sharp characterization of zero-temperature drifting obstructions**: Proposition 3 constructs an elementary Dirac-atom counterexample showing that vanishing force on $\mathrm{supp}(q)$ does not imply $q=p$ even for balanced W-Flow, grounding the necessity of trajectory coverage conditions in rigorous Wasserstein geometry.
- **Reusable mini-batch transport primitive**: The log-domain source-fixed Sinkhorn update with a trailing source projection can be dropped directly into other mini-batch OT pipelines—such as feature distillation, domain adaptation, or OT-coupled flow matching—whenever batch-level mode imbalance or outliers distort balanced couplings.

## Limitations & Future Work
- **Open theoretical questions**: As acknowledged in Appendix I, positive definiteness of the symmetrized source-fixed energy $\mathcal{E}_p(q)$ and verification of the trajectory coverage assumption ($\chi^2(p\|q_t)$ boundedness) remain open, and the convergence analysis covers the continuous population flow rather than finite mini-batches with finite Sinkhorn iterations.
- **Mechanism of mild reweighting and subgroup coverage**: On ImageNet, empirical forward reweighting stays within 0.92–1.03, and why such gentle reweighting yields measurable long-horizon gains is not fully explained; moreover, aggregate precision and recall do not rule out under-representation of minority subgroups, warranting subgroup-level evaluation.
- **Scope of empirical validation**: Experiments are restricted to class-conditional ImageNet-256 in the SD-VAE latent space with DiT backbones, and a controlled $L=10$ balanced baseline at L/2 is not evaluated; extending UOT-GF to higher resolutions, text-to-image generation, and alternative latent or pixel spaces remains future work.

## Related Work & Insights
- **vs W-Flow (Han et al., 2026)**: W-Flow formulates one-step drifting as the Wasserstein gradient flow of balanced Sinkhorn divergence, enforcing exact mini-batch marginals. UOT-GF generalizes W-Flow (recovering it at $\tau \to 1$) via symmetrized source-fixed unbalanced transport under the same latent-MAE and DiT setup, improving B/2 FID from 1.53 to 1.46 and reaching 1.22 FID at XL/2.
- **vs Drifting Models (Deng et al., 2026)**: Original Drifting models specify attraction and repulsion heuristically through kernels. UOT-GF places drifting in a variational unbalanced transport framework and contributes a kinetic Vlasov-Fokker-Planck derivation plus stationary-state analysis that clarifies convergence requirements.
- **vs Two-Sided Unbalanced Sinkhorn (Sejourne et al., 2019) & Adversarial/JKO UOT**: Standard two-sided KL-UOT relaxes both marginals and degrades under stronger relaxation ($\tau=0.95$), while semi-dual or JKO-based UOT generators require adversarial inner loops or multi-step updates. UOT-GF embeds asymmetric relaxation directly into a simulation-free explicit drifting step, preserving 1-NFE efficiency and robustness to $\tau$.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly identifies and resolves a concrete mini-batch pathology of balanced drifting, paired with solid kinetic and long-time theory.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough controlled ablations across divergences/hyperparameters and unified scaling comparisons on ImageNet-256, though limited to a single dataset and missing an $L=10$ balanced L/2 control.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, tightly aligned theory and empirical diagnostics, and candid discussion of open theoretical and empirical questions.
- Value: ⭐⭐⭐⭐☆ Achieves a new 1-NFE from-scratch FID SOTA on ImageNet-256 with a minimal, immediately adoptable modification to Sinkhorn-based drifting.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] One-Step Generative Modeling via Wasserstein Gradient Flows](one-step_generative_modeling_via_wasserstein_gradient_flows.md)
- [\[NeurIPS 2026\] Beckmann Transport Models: From Autonomous Flows to One-Step Maps](../../NeurIPS2026/image_generation/beckmann_transport_models_from_autonomous_flows_to_one-step_maps.md)
- [\[ICLR 2027\] Trajectory Replay: Continuous-Time Mixture Transport for Lifelong Generative Models](trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode.md)
- [\[CVPR 2026\] ChordEdit: One-Step Low-Energy Transport for Image Editing](../../CVPR2026/image_generation/chordedit_one-step_low-energy_transport_for_image_editing.md)
- [\[NeurIPS 2026\] Generative Modeling via Drifting](../../NeurIPS2026/image_generation/generative_modeling_via_drifting.md)

</div>

<!-- RELATED:END -->

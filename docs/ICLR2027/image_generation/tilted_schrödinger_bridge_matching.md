---
title: >-
  [Paper Note] Tilted Schrödinger Bridge Matching
description: >-
  [ICLR 2027][Image Generation][Schrödinger Bridge] TSBM fine-tunes a pretrained Schrödinger bridge toward a reward-tilted terminal marginal p1^r proportional to p1 exp(r) via alternating controller and corrector matching while preserving the source marginal and matching pretrained inference speed.
tags:
  - ICLR 2027
  - Image Generation
  - Schrödinger Bridge
  - Reward Tilting
  - Stochastic Optimal Control
date: 2026-12-19
content_hash: 6c4c91df1049bef3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/tilted_schrödinger_bridge_matching/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/tilted_schrödinger_bridge_matching/) for clean math rendering, diagrams, and cross-venue search.

# Tilted Schrödinger Bridge Matching

**Conference**: ICLR 2027  
**arXiv**: [2609.34642](https://arxiv.org/abs/2609.34642)  
**OpenReview**: [https://openreview.net/forum?id=k6thgLDk5O](https://openreview.net/forum?id=k6thgLDk5O)  
**Area**: Image Generation  
**Keywords**: Schrödinger bridge, reward tilting, stochastic optimal control, adjoint matching, unpaired image-to-image translation  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/tilted_schrödinger_bridge_matching/](https://en.papernotes.org/ICLR2027/image_generation/tilted_schrödinger_bridge_matching/)  

## TL;DR
This paper introduces Tilted Schrödinger Bridge Matching (TSBM), a post-training algorithm that reformulates reward tilting of a pretrained Schrödinger bridge as a relative stochastic optimal control problem and alternates controller and corrector matching to converge to the exact tilted bridge $p_1^r \propto p_1 e^r$ while preserving the source marginal $p_0$, achieving superior held-out preference alignment and visual fidelity on Colored MNIST and CelebA at zero extra inference cost.

## Background & Motivation
Schrödinger Bridges (SBs) learn minimal-energy stochastic transport between a source distribution $p_0$ and a target distribution $p_1$ by minimizing path-space KL divergence against a reference diffusion $R$, offering a principled solution to unpaired domain translation, trajectory inference, and Boltzmann sampling. After pretraining, practitioners often want to steer a bridge toward human preferences, physical constraints, or desired visual attributes by exponentially tilting the terminal distribution to $p_1^r(x) \propto p_1(x) e^{r(x)}$ for a differentiable reward $r(x)$. Although reward fine-tuning is mature for standard diffusion and flow-matching models, exact reward tilting for pretrained Schrödinger bridges remains largely unexplored.

Directly transferring standard diffusion stochastic optimal control (SOC) or inference-time guidance to Schrödinger bridges runs into a structural obstacle. Noise-to-data diffusion models are memoryless: their initial state $X_0$ and terminal state $X_1$ are independent, so solving an SOC problem with terminal reward $r(X_1)$ automatically yields the unbiased tilted marginal $p_1^r$. In diffusion and Schrödinger bridges, however, $X_0$ and $X_1$ are tightly coupled to preserve source content; naive SOC or conditional tilting therefore introduces an $X_0$-dependent normalization bias $\mathcal{B}_r(x_1)$ that distorts the terminal marginal away from $p_1^r$. Existing inference-time approximations such as DPS-style guidance (CDDB) or conditional particle methods (CondSMC, CondSNIS) either suffer from reward hacking and visual artifacts under strong guidance or incur heavy sampling latency and memory overhead, without guaranteeing convergence to the exact tilted marginal.

The authors show that replacing the base reference process $R$ with the pretrained bridge $P = \operatorname{SB}_R(p_0, p_1)$ leaves the exact tilted bridge solution unchanged while algebraically canceling the unknown target density $p_1(x)$ from the terminal cost. **Core idea: recast reward tilting of a pretrained Schrödinger bridge as a relative stochastic optimal control problem anchored at the pretrained bridge, and solve it via alternating controller matching and corrector matching (TSBM) so that the fine-tuned bridge converges to $\operatorname{SB}_R(p_0, p_1^r)$ without needing samples or density evaluations from $p_1$.**

## Method

### Overall Architecture
TSBM takes a frozen pretrained Schrödinger bridge $P$ (parameterized by its forward drift $b$ and pretrained terminal corrector $h_{\mathrm{old}}$), the base reference diffusion $R$ (a constant-volatility Wiener process $W^\epsilon$ in experiments), and a differentiable terminal reward $r(x)$, and outputs a fine-tuned bridge $P^r = \operatorname{SB}_R(p_0, p_1^r)$. It first eliminates the implicit target density $p_1$ by formulating the problem relative to $P$, then runs $K$ alternating stages: each stage holds the current corrector fixed to update the forward drift via lean-adjoint matching, then holds the updated drift fixed to sample endpoint pairs and regress the terminal corrector against the base reference transition score, yielding a single adapted forward drift network at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Frozen Pretrained Bridge P (drift b, old corrector h_old)<br/>+ Differentiable Reward r(x)"] --> B["Relative Reference Reformulation and Density Cancellation<br/>Swap reference R to P; cancel unknown p1 in terminal cost"]
    B --> C["Controller Matching (Forward Half-Bridge Update)<br/>Roll out SDE → Solve backward lean-adjoint ODE → Update drift"]
    C --> D["Corrector Matching (Backward Half-Bridge Update)<br/>Sample endpoints → Regress reference score → Update corrector h"]
    D -->|Alternate for K stages| C
    D -->|Converged bridge| E["Tilted Schrödinger Bridge P^r<br/>Preserves p0; aligns terminal to p1^r ∝ p1·exp(r)"]
```

### Key Designs

**1. Relative Reference Reformulation and Density Cancellation: eliminating access to the implicit target density $p_1$**

In unpaired image translation, the base target distribution $p_1$ is only available implicitly through the pretrained bridge $P$ or finite samples, so neither $p_1(x)$ nor its score $\nabla \log p_1(x)$ can be evaluated. Solving $\operatorname{SB}_R(p_0, p_1^r)$ directly from the base reference $R$ requires a terminal SOC cost $\log(\widehat{\varphi}_1^r / p_1^r)$ that explicitly depends on this unknown density.

The authors first prove a change-of-reference identity (Proposition 1): under mild integrability and upper-bounded reward assumptions, solving the Schrödinger bridge problem relative to the pretrained bridge $P = \operatorname{SB}_R(p_0, p_1)$ yields the exact same path law as solving it relative to $R$, namely $\operatorname{SB}_P(p_0, p_1^r) = \operatorname{SB}_R(p_0, p_1^r) = P^r$. This justifies learning an incremental control $u_t$ around the pretrained drift $b_t$. Relating the Schrödinger potentials of the old and tilted bridges (Propositions 2 and 3) then expresses the relative terminal cost gradient purely in terms of the reward and the two correctors:

$$\nabla f_{\mathrm{rel}}^r(x) = \nabla \log \widehat{\varphi}_1^r(x) - \nabla \log \widehat{\varphi}_1^{\mathrm{old}}(x) - \nabla r(x) = h^r(x) - h_{\mathrm{old}}(x) - \nabla r(x)$$

The explicit density $p_1(x)$ cancels out completely while its structural information is retained inside the frozen pretrained corrector $h_{\mathrm{old}}$, allowing post-training without revisiting the base target dataset.

**2. Controller Matching (Forward Half-Bridge Update): learning the incremental drift via lean adjoints**

Because the optimal controller $u^*$ and the tilted corrector $h^r$ are mutually dependent, TSBM decouples them across alternating stages. At stage $k$, the algorithm freezes the current corrector $h^{(k)}$ and updates the controller using Adjoint Matching, which avoids differentiating through long SDE sampling trajectories.

Concretely, trajectories $(X_t)_{t\in[0,1]}$ are simulated forward with Euler-Maruyama under the current drift, and a lean adjoint state is initialized at $t=1$ as $\tilde{a}_1^{(k)} = -\nabla r(X_1) + h^{(k)}(X_1) - h_{\mathrm{old}}(X_1)$ and integrated backward via the linear ODE $-\mathrm{d}\tilde{a}_t^{(k)}/\mathrm{d}t = \nabla_x b_t(X_t)^\top \tilde{a}_t^{(k)}$ using the Jacobian of the frozen pretrained drift $b_t$. The controller is then updated by minimizing:

$$\mathcal{L}_{\mathrm{ctrl}}(u, X, h^{(k)}) = \int_0^1 \left\| u(X_t, t) + \sigma_t \tilde{a}_t^{(k)}(X) \right\|^2 \mathrm{d}t$$

In path space, this update solves the exact forward half-bridge projection $u^{(k+1)} \in \arg\min_u \mathrm{KL}(P^u \| Q^{v^{(k)}})$ while strictly preserving the source marginal $p_0$. Practically, instead of maintaining a separate incremental network, TSBM trains a full drift network $b_\theta$ initialized from the frozen pretrained drift $b_\psi$ to implicitly represent $u_\theta = (b_\theta - b_\psi)/\sigma_t$, keeping inference cost identical to the pretrained bridge.

**3. Corrector Matching (Backward Half-Bridge Update): debiasing bridge coupling and guaranteeing convergence**

Leaving the corrector static ($h^{(k)} \equiv h_{\mathrm{old}}$) reduces the update to naive SOC, which fails to remove the source-target coupling bias $\mathcal{B}_r(x_1)$. After updating the forward drift, TSBM samples endpoint pairs $(X_0, X_1) \sim P^{u^{(k)}}$ and fits the terminal corrector $h$ by regressing onto the endpoint transition score of the base reference $R$:

$$\mathcal{L}_{\mathrm{corr}}(h, X_0, X_1) = \left\| h(X_1) - \nabla_{x_1}\log p^R(X_1 \mid X_0) \right\|^2$$

For a Wiener reference $W^\epsilon$, this regression target has the closed form $-(X_1 - X_0)/\epsilon^2$. Proposition 5 proves that this regression identifies the exact backward half-bridge projection $v^{(k+1)} \in \arg\min_v \mathrm{KL}(Q^v \| P^{u^{(k+1)}})$. Alternating the two matching updates corresponds to Sinkhorn / IPF iterations on endpoint couplings initialized at the pretrained bridge, guaranteeing path-space convergence $\mathrm{KL}(P^{u^*} \| P^{u^{(k)}}) \to 0$ (Theorem 1).

### Loss & Training
Pretrained bridges are obtained via 20-stage DSBM with Wiener volatility $\epsilon=1$, and both $b_\theta$ and $h_\phi$ are warm-started from the frozen DSBM forward and backward U-Nets ($\approx 39.6\text{M}$ parameters on Colored MNIST, $\approx 38.3\text{M}$ on CelebA). To amortize SDE rollouts and backward adjoint ODE solves, TSBM stores trajectories and lean adjoints in a replay buffer (size 512–1,024, refreshed every 50–100 controller steps). Both Colored MNIST ($32\times 32$, 30 NFE, $\lambda=1000$) and CelebA ($128\times 128$, 100 NFE, $\lambda=30$) are fine-tuned for 5 stages with 1,000 controller steps and 1,000 corrector steps per stage, batch size 32, Adam ($\text{lr}=10^{-5}\text{--}3\times 10^{-5}$), EMA rate 0.99, and damping 0.9. Wall-clock training takes ~1 hour on 2 GPUs for Colored MNIST and ~13 hours on 2 GPUs for CelebA.

## Key Experimental Results

### Main Results
On CelebA $128\times 128$ unpaired male-to-female translation (1,024 fixed inputs, 100 NFE, $\lambda=30$, TSBM stage 5), models optimize frozen ImageReward during training/guidance and are evaluated on held-out PickScore (to detect reward hacking) and CLIP-IQA naturalness. Asterisks (*) denote visible visual artifacts.

| Prompt | Method | ImageReward (train) ↑ | PickScore (eval) ↑ | CLIP-IQA ↑ |
|---|---|---|---|---|
| Natural Toothy Smile | Pretrained DSBM | -1.2348 | 17.6109 | 0.5950 |
| Natural Toothy Smile | **TSBM (ours)** | 0.1398 | **18.2345** | **0.6595** |
| Natural Toothy Smile | DPS* ($\gamma=1$) | 0.0622 | 17.7347 | 0.6192 |
| Natural Toothy Smile | DPS* ($\gamma=4$) | **0.9783** | 17.4688 | 0.6164 |
| Natural Toothy Smile | CondSMC ($N=4$) | -0.5728 | 17.8375 | 0.6107 |
| Heavy Makeup | Pretrained DSBM | -1.4054 | 17.3777 | **0.5950** |
| Heavy Makeup | **TSBM (ours)** | 0.9146 | **18.0390** | 0.3508 |
| Heavy Makeup | DPS* ($\gamma=4$) | **1.5151** | 17.6236 | 0.3133 |
| Heavy Makeup | CondSMC ($N=4$) | -0.1525 | 17.5395 | 0.4805 |
| Elderly Woman | Pretrained DSBM | -1.4960 | 18.1592 | 0.5950 |
| Elderly Woman | **TSBM (ours)** | -0.0204 | **18.8200** | **0.6340** |
| Elderly Woman | DPS* ($\gamma=4$) | **0.2239** | 18.3346 | 0.4618 |
| Elderly Woman | CondSMC ($N=4$) | -1.2800 | 18.1762 | 0.5927 |

On the 2D Gaussian-mixture benchmark (8→4 modes, target weights tilted from uniform to $(0, 0.2, 0.2, 0.6)$ over $10^4$ validation points) and the CelebA-128 inference benchmark (single A100-80GB, 100 NFE), TSBM dominates both distributional accuracy and sampling efficiency:

| Method | 2D TV ↓ | 2D Sliced $W_1$ ↓ | 2D Transport Cost (Sinkhorn ref: 2.300) | CelebA Single-Output (s) | Relative Time | Working Memory (GiB) |
|---|---|---|---|---|---|---|
| Pretrained DSBM | 0.354 | 0.788 | 1.604 | 1.468 ± 0.010 | 1.00× | 0.180 |
| **TSBM (ours)** | **0.117** | **0.117** | **2.180** | **1.460 ± 0.005** | **1.00×** | **0.180** |
| DPS* ($\gamma=1$) | 0.281 | 0.493 | 1.858 | 7.116 ± 0.011 | 4.88× | 2.229 |
| DPS* ($\gamma=4$) | 0.234 | 0.402 | 1.933 | — | — | — |
| CondSNIS ($K=4$ / 2D $64$) | 0.298 | 0.536 | 1.788 | 2.089 ± 0.004 | 1.43× | 0.379 |
| CondSMC ($N=4$ / 2D $64$) | 0.287 | 0.511 | 1.828 | 4.282 ± 0.006 | 2.93× | 0.383 |

### Ablation Study
Ablations on Colored MNIST (digit 2→3 translation, Appendices G.3 and G.4) test the role of iterative corrector updates and stage-wise convergence:

| Config | Metric Behavior | Note |
|---|---|---|
| Full TSBM (dynamic corrector $h^{(k)}$) | Rapidly improves Red Chroma reward and lowers red-target hue error across 5 stages | Iterative corrector updates steadily remove coupling bias |
| Static Corrector ($h^{(k)} = h_{\mathrm{old}}$ frozen) | Improves reward and hue error much more slowly under the same controller budget | Confirms that omitting backward half-bridge updates degrades alignment |
| Stage sweep (Thick Stroke, 20 stages) | Most reward and stroke-width (target 7) gains occur in the first few stages; source hue error stays within $13^\circ\text{--}16^\circ$ | Demonstrates fast convergence while preserving unrewarded source attributes |

### Key Findings
- **Resistance to reward hacking and stronger Pareto trade-off**: On CelebA, strong DPS ($\gamma=4$) maximizes the training ImageReward but lags TSBM on held-out PickScore (even dropping below the pretrained bridge on Smile: 17.4688 vs. 18.2345) while introducing severe artifacts. TSBM achieves the highest PickScore across all five tested prompts (including extra Aesthetics and Eyeglasses rewards), maintains lower input-output LPIPS than every DPS variant, and pushes out the reward-faithfulness Pareto frontier on all three Colored MNIST tasks.
- **Zero inference-time overhead**: Because the incremental control is absorbed into a single forward drift network $b_\theta$, TSBM matches pretrained DSBM speed and working memory (1.460 s, 0.180 GiB), running $4.88\times$ faster than DPS with $>12\times$ less working memory and $2.93\times$ faster than 4-particle CondSMC.
- **Limits on structurally hard edits**: On the additional thick-frame eyeglasses prompt, all inference-time baselines barely move the reward (ImageReward $\le -1.71$); TSBM substantially improves ImageReward (-1.8730 → -0.0468) and PickScore (17.2151 → 18.1322), yet still struggles to render clean eyeglasses and drops CLIP-IQA from 0.5446 to 0.4754.

## Highlights & Insights
- **Density cancellation via reference switching**: Replacing the base reference $R$ with the pretrained bridge $P$ preserves the exact tilted bridge while algebraically canceling the unknown target density $p_1$ from the terminal SOC cost. This cleanly removes any need to access target-domain samples or densities during post-training.
- **Absorbed parameterization for deployment parity**: Parameterizing the incremental control implicitly through a fine-tuned full drift network $u_\theta = (b_\theta - b_\psi)/\sigma_t$ bridges theory and engineering, retaining the exact Sinkhorn/IPF convergence structure without adding a second network or gradient pass at sampling time.
- **Broad applicability beyond image translation**: The frozen-prior plus alternating controller/corrector matching recipe transfers directly to any pretrained bridge with a tractable reference transition score $\nabla_{x_1}\log p^R(X_1 \mid X_0)$, such as physics-constrained field reconstruction, molecular conformation steering, or counterfactual explanation.

## Limitations & Future Work
- **Differentiable reward and tractable score assumptions**: The lean-adjoint terminal condition requires $\nabla r(X_1)$ and corrector matching requires the base transition score $\nabla_{x_1}\log p^R(X_1 \mid X_0)$; extending to non-differentiable rewards or discrete state spaces will require REINFORCE-style or discrete adjoint matching.
- **Expensive fine-tuning loop**: Although inference is free of overhead, training repeatedly simulates SDE trajectories and integrates backward adjoint ODEs (~13 hours on 2 GPUs for 5 stages at $128\times 128$); bridge distillation or log-variance losses could substantially reduce fine-tuning cost.
- **Gap between population theory and high-resolution practice**: Convergence guarantees assume exact population optimization, sub-Gaussian moments, and bounded-above rewards; experiments are limited to $32\times 32$ and $128\times 128$ images and leave harder structural edits (e.g., eyeglasses) only partially solved.

## Related Work & Insights
- **vs Adjoint Matching (Domingo-Enrich et al., 2025)**: Adjoint Matching targets memoryless noise-to-data diffusion and flow models where a single SOC solve yields the exact tilted marginal; TSBM extends it to non-memoryless Schrödinger bridges by adding a relative terminal cost and alternating corrector matching to remove $X_0$-$X_1$ coupling bias.
- **vs ASBS (Liu et al., 2025a)**: ASBS also alternates adjoint and corrector matching, but solves Boltzmann sampling from scratch given an explicit unnormalized target energy; TSBM instead fine-tunes a pretrained bridge whose target density $p_1$ is implicit, canceling $p_1$ via change of reference.
- **vs CDDB / DPS (Chung et al., 2023b) & CondSMC**: Inference-time guidance and conditional SMC approximate conditional tilting $p_{1|0}^P e^r$ rather than exact marginal tilting $p_1 e^r$, incurring high sampling cost and artifacts under strong guidance; TSBM achieves provable marginal tilting with $1\times$ pretrained inference speed.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First principled theory and convergent fine-tuning algorithm for exact marginal reward tilting of pretrained Schrödinger bridges.
- Experimental Thoroughness: ⭐⭐⭐⭐ Covers 2D exact distribution recovery, Colored MNIST Pareto curves, CelebA held-out preference evaluation, inference benchmarks, and corrector/stage ablations, with room to scale to higher resolutions.
- Writing Quality: ⭐⭐⭐⭐ Clear mathematical motivation, clean proofs, and detailed appendices, with minor typographical slips in the main text.
- Value: ⭐⭐⭐⭐ Establishes a general, zero-inference-overhead post-training paradigm for aligning Schrödinger bridge models in unpaired translation and scientific domains.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Branched Schrödinger Bridge Matching](../../ICLR2026/image_generation/branched_schrödinger_bridge_matching.md)
- [\[NeurIPS 2025\] Schrödinger Bridge Matching for Tree-Structured Costs and Entropic Wasserstein Barycentres](../../NeurIPS2025/image_generation/schrödinger_bridge_matching_for_tree-structured_costs_and_entropic_wasserstein_b.md)
- [\[NeurIPS 2025\] Dynamic Diffusion Schrödinger Bridge in Astrophysical Observational Inversions](../../NeurIPS2025/image_generation/dynamic_diffusion_schrödinger_bridge_in_astrophysical_observational_inversions.md)
- [\[ICML 2026\] Geometry-based Schrödinger Bridges for Trustworthy Multimodal Fusion](../../ICML2026/image_generation/geometry-based_schrödinger_bridges_for_trustworthy_multimodal_fusion.md)
- [\[ICLR 2027\] CAT-Flow: Curvature-Adaptive sTeps for Flow Matching](cat-flow_curvature-adaptive_steps_for_flow_matching.md)

</div>

<!-- RELATED:END -->

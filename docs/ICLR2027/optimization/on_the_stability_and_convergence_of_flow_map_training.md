---
title: >-
  [Paper Note] On the Stability and Convergence of Flow Map Training
description: >-
  [ICLR 2027][Optimization & Theory][Flow Maps] Proves functional gradient flow convergence for stop-gradient MeanFlow and Lagrangian flow map objectives, shows discrete gradient descent can diverge due to unbounded differential operators, and establishes boundedness and neighborhood convergence for adaptive normalization.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Flow Maps
  - MeanFlow
  - Stop Gradient
  - Adaptive Normalization
date: 2026-12-19
content_hash: da03036346c31b9f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/on_the_stability_and_convergence_of_flow_map_training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/on_the_stability_and_convergence_of_flow_map_training/) for clean math rendering, diagrams, and cross-venue search.

# On the Stability and Convergence of Flow Map Training

**Conference**: ICLR 2027  
**arXiv**: [2610.20674](https://arxiv.org/abs/2610.20674)  
**OpenReview**: [https://openreview.net/forum?id=YDa8hCw653](https://openreview.net/forum?id=YDa8hCw653)  
**Area**: Optimization & Theory  
**Keywords**: flow maps, MeanFlow, stop gradient, functional gradient flow, adaptive normalization  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/on_the_stability_and_convergence_of_flow_map_training/](https://en.papernotes.org/ICLR2027/optimization/on_the_stability_and_convergence_of_flow_map_training/)  

## TL;DR
This paper develops a functional optimization theory for MeanFlow and Lagrangian flow map training, proving that their stop-gradient functional gradient flows converge in closed form to the true flow map, while showing that discrete gradient descent can diverge due to unbounded differential operators and that adaptive normalization with exponent $p \ge 0.5$ (and especially $p = 1$) restores bounded updates and neighborhood convergence.

## Background & Motivation
Diffusion and flow matching models produce high-fidelity samples across images, audio, video, and text, but inference still requires numerically integrating an ordinary differential equation over dozens or hundreds of network evaluations. Flow map methods amortize these trajectories by directly learning the ODE solution operator $\Phi(x_s, s, t)$ between any pair of times $s \le t$, enabling single-step sampling via $\Phi(x_0, 0, 1)$. Recent objectives such as MeanFlow, Lagrangian distillation (equivalent up to weighting to Align Your Flow's AYF-LMD), and ESD/LSD have pushed empirical quality forward, yet reliable training in practice hinges heavily on a suite of heuristics: placing stop-gradient operators inside the regression target, applying adaptive loss normalization, and carefully choosing time-pair sampling densities.

Despite their empirical importance, the theoretical mechanisms behind these tricks have remained poorly understood. Inserting a stop-gradient operator eliminates expensive double backpropagation, but it alters the update direction so fundamentally that the MeanFlow update field is not the gradient of any scalar objective, and its training loss does not even converge to zero in practice. This leaves two central questions open: whether stop-gradient dynamics actually recover the true flow map at all, and why discrete optimization remains prone to severe instability unless paired with adaptive loss reweighting of a specific strength.

The authors tackle both questions by analyzing MeanFlow and Lagrangian training directly in an infinite-dimensional function space equipped with the $L^2(\mathbb{R}^d \times \Delta)$ inner product, turning the optimization dynamics into tractable partial differential equations. **Core idea: solve the stop-gradient functional gradient flow in closed form via the method of characteristics to prove convergence to the true flow map, expose why finite-step gradient descent diverges through unbounded differential operators, and prove that adaptive normalization ($p \ge 0.5$ for bounded updates, $p = 1$ for $\mathcal{O}(\eta^{1/2})$ neighborhood convergence) resolves this instability.**

## Method

### Overall Architecture
Rather than proposing a new generative backbone, the paper builds a three-stage theoretical framework that links continuous-time functional dynamics to discrete practical training. It studies flow maps parameterized via average velocity as $\Phi(x, s, t) = x + (t - s)u(x, s, t)$, which automatically enforces the diagonal identity $\Phi(x, s, s) = x$, under two stop-gradient objectives derived from the Eulerian identity (MeanFlow) and the Lagrangian identity (Lagrangian / AYF-LMD). First, it computes the Fréchet gradient under an $L^2(\mathbb{R}^d \times \Delta)$ inner product with a general sampling density $\rho(x, s, t)$ and solves the resulting gradient flow PDEs in closed form. Second, it derives $L^\infty$ and $L^2$ convergence rates that separate the two objectives structurally. Third, it moves to finite-step gradient descent, constructs an explicit divergence counterexample, and proves how adaptive normalization controls update norms and restores convergence to a neighborhood of the ground-truth solution.

### Key Designs

**1. Functional Gradient Flow & Characteristic Closed Forms: Proving stop-gradient objectives recover the true flow map**

Because the stop-gradient operator freezes the target $u_{\mathrm{tgt}}$ during differentiation, the Fréchet derivative of the density-weighted regression objective under the $L^2(\mathbb{R}^d \times \Delta)$ inner product simplifies directly to $\nabla_u \mathcal{L}(u) = \rho(u - u_{\mathrm{tgt}})$. Substituting this gradient into the continuous-time flow $\partial_\tau u_\tau = -\nabla_u \mathcal{L}(u_\tau)$ yields a linear first-order PDE for MeanFlow and a nonlinear PDE for Lagrangian (since $u_\tau$ enters the velocity field $v$). Despite the nonlinearity in the Lagrangian case, both PDEs can be solved exactly via the method of characteristics under mild local Lipschitz regularity on $v$, $\rho$, and $u_0$:

$$\Phi_{\tau}^{\mathrm{MF}}(x,s,t) = \Phi_0\big(\Phi^{\star}(x,s,t_{\tau}),\, t_{\tau},\, t\big), \qquad \Phi_{\tau}^{\mathrm{L}}(x,s,t) = \Phi^{\star}\big(\Phi_0(x,s,s_{\tau}),\, s_{\tau},\, t\big)$$

Here $t_\tau = t - (t - s)F^{-1}(\tau)$ increases monotonically from $s$ to $t$, while $s_\tau = s + (t - s)F^{-1}(\tau)$ decreases monotonically from $t$ to $s$, with the decay factor $F^{-1}(\tau)$ governed by $\rho$. These closed forms reveal a clean geometric symmetry: MeanFlow progressively replaces the initialization with the true flow $\Phi^\star$ from the start of the interval forward (following $\Phi^\star$ up to $t_\tau$ and finishing with $\Phi_0$), whereas Lagrangian replaces it from the end backward (taking an initial jump via $\Phi_0$ to $s_\tau$ and then following $\Phi^\star$ to $t$). As $\tau \to \infty$, the $\Phi_0$ segment vanishes and both maps converge pointwise to $\Phi^\star$.

**2. $L^\infty$ and $L^2$ Convergence Rates: Explaining why MeanFlow resists expansive velocity fields**

Pointwise convergence alone does not distinguish how fast or reliably the two objectives converge. Applying Grönwall's inequality to the closed forms under $\rho \ge \rho_{\min} > 0$ and bounded $\|u_0\|_\infty, \|v\|_\infty \le M$ yields an $L^\infty$ error bound of $2M(t - s)e^{-\rho_{\min}\tau}$ for MeanFlow, completely independent of the spatial Lipschitz constant of the velocity field $v$. In contrast, because the Lagrangian trajectory passes the initial map's output through $\Phi^\star$, its $L^\infty$ error incurs an exponential factor $e^{L(t - s_\tau)}$ when $v$ is uniformly $L$-Lipschitz—a factor the authors prove is tight up to constants via an explicit piecewise-linear velocity example.

Using the material derivative $\mathcal{D}_v = v \cdot \nabla_x + \partial_s$ and changing variables along true trajectories, the paper further establishes exponential convergence of MeanFlow in the weighted $L^2(p_s/\rho)$ norm at rate $e^{-\rho_{\min}\tau}$. In addition, Appendix Proposition 2 characterizes time-gap weightings $\rho(x, s, t) \asymp g(t - s)$: characteristics avoid hitting the diagonal boundary $s = t$ in finite time if and only if $\int_0^1 \frac{1}{r g(r)}\mathrm{d}r = \infty$; otherwise interior predictions become coupled to boundary errors.

**3. Discrete Gradient Descent Counterexample: Pinpointing unbounded differential operators as the cause of instability**

Moving from continuous gradient flow to practical fixed-step gradient descent $u_{k+1} = u_k - \eta \nabla_u \mathcal{L}(u_k)$ exposes a sharp breakdown. Both functional gradients contain differential operators—$(t - s)\mathcal{D}_v$ for MeanFlow and $(t - s)\partial_t$ for Lagrangian—which are unbounded on function spaces and can amplify high-order error modes arbitrarily.

Proposition 1 formalizes this failure: for any step size $\eta > 0$, any initial error tolerance $\varepsilon > 0$, and any smooth positive density $\rho$, one can construct a smooth compactly supported initial error built around $e_0 = \varepsilon (t - s)^m a$ with $\eta(m + 1) > 2$ such that each gradient step scales the error by $1 - \eta(m + 1)$. Consequently, the iterates diverge in both $L^2(\rho)$ and $L^\infty$ norms for MeanFlow (under any velocity $v$) and for Lagrangian (even for the trivial velocity $v = 0$). This demonstrates inherent PDE stiffness: no single fixed learning rate can stabilize all high-order modes simultaneously.

**4. Adaptive Normalization Analysis: Bounding updates at $p \ge 0.5$ and guaranteeing neighborhood convergence at $p = 1$**

To counter unbounded residuals $r_k := u_k - u_{\mathrm{tgt}, k}$, the paper analyzes an adaptively normalized functional update that directly mirrors the loss reweighting used in MeanFlow:

$$u_{k+1} = u_k - \eta \rho \frac{r_k}{\left(\|r_k\|_{L^2(\rho)}^2 + c\right)^p}$$

where $c > 0$ is a small stabilizing constant and $p$ controls the normalization strength. Theorem 4 establishes two sharp regimes. First, for any $p \ge 0.5$, the ratio of residual norm to denominator remains uniformly bounded, preventing single-step blow-up in the $L^2(p_s/\rho)$ norm. Second, at $p = 1$, provided the squared residual norm grows at most linearly with iteration $k$ (ensuring the effective cumulative step size $\sum_i (\|r_i\|_{L^2(\rho)}^2 + c)^{-1}$ diverges), MeanFlow iterates are guaranteed to enter and remain within an $\mathcal{O}(\eta^{1/2})$ neighborhood of $u^\star$. This provides a direct theoretical explanation for why $p = 1.0$ emerged empirically as the best setting for from-scratch MeanFlow training on ImageNet $256 \times 256$.

### Loss & Training
In the image distillation experiments, models are trained with the MeanFlow or Lagrangian objective weighted by $w = \mathrm{sg}\big((\|u_k - u_{\mathrm{tgt},k}\|_2^2 + c)^{-p}\big)$ with $c = 10^{-3}$, sweeping $p \in \{0.00, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50\}$. Pretrained velocity teachers are OT-CFM (EMA) on CIFAR-10 and a variance-exploding EDM denoiser converted to flow matching on FFHQ $64 \times 64$. Both student flow maps use an EDM2-style U-Net with modified time embeddings (54.7M parameters on CIFAR-10, 59.9M on FFHQ $64 \times 64$) taking $(s, t - s)$ as time conditioning, with 50% diagonal samples ($s = t$) and LogitNormal off-diagonal time sampling. Training runs for 200k steps with Adam (learning rate $2 \times 10^{-3}$ on CIFAR-10 and $1 \times 10^{-3}$ on FFHQ), batch size 256, 2.5k warm-up steps, EMA decay 0.9999, and bf16 mixed precision, reporting mean and standard deviation over 3 random seeds.

## Key Experimental Results

### Main Results
FID ($\downarrow$, mean $\pm$ std over 3 seeds) for MeanFlow distilled on CIFAR-10 and FFHQ $64 \times 64$ across adaptive normalization exponents $p$ and numbers of function evaluations (NFE):

| $p$ | Bounded Updates | CIFAR-10 NFE 1 | CIFAR-10 NFE 2 | CIFAR-10 NFE 4 | FFHQ $64\times 64$ NFE 1 | FFHQ $64\times 64$ NFE 2 | FFHQ $64\times 64$ NFE 4 |
|---|---|---|---|---|---|---|---|
| 0.00 | ✗ | $10.62 \pm 0.21$ | $10.00 \pm 0.69$ | $9.60 \pm 0.61$ | $15.38 \pm 0.84$ | $12.67 \pm 0.60$ | $12.49 \pm 0.43$ |
| 0.25 | ✗ | $6.81 \pm 0.23$ | $6.70 \pm 0.30$ | $6.49 \pm 0.18$ | $10.92 \pm 0.43$ | $9.46 \pm 0.97$ | $9.72 \pm 0.68$ |
| 0.50 | ✓ | $5.51 \pm 0.06$ | $5.55 \pm 0.36$ | $4.93 \pm 0.37$ | $8.93 \pm 0.21$ | $7.89 \pm 0.68$ | $8.15 \pm 0.53$ |
| 0.75 | ✓ | **5.46** $\pm 0.06$ | **5.05** $\pm 0.16$ | $4.78 \pm 0.04$ | **8.67** $\pm 0.30$ | $6.86 \pm 0.91$ | **7.69** $\pm 0.74$ |
| 1.00 | ✓ | $5.61 \pm 0.20$ | $5.17 \pm 0.05$ | $4.69 \pm 0.04$ | $10.11 \pm 0.21$ | **5.64** $\pm 1.11$ | $7.85 \pm 0.72$ |
| 1.25 | ✓ | $5.93 \pm 0.19$ | $5.25 \pm 0.08$ | **4.46** $\pm 0.04$ | $12.70 \pm 0.04$ | $9.48 \pm 4.69$ | $9.89 \pm 4.17$ |
| 1.50 | ✓ | $6.32 \pm 0.26$ | $5.37 \pm 0.54$ | $5.48 \pm 1.53$ | $20.25 \pm 1.56$ | $57.25 \pm 35.14$ | $13.92 \pm 0.46$ |

### Ablation Study
Appendix Table 2 evaluates the Lagrangian objective on CIFAR-10 across the same range of $p$ (FID $\downarrow$, mean $\pm$ std over 3 seeds), confirming both the stabilizing threshold at $p \ge 0.5$ and MeanFlow's consistent advantage over Lagrangian:

| Config ($p$) | CIFAR-10 NFE 1 | CIFAR-10 NFE 2 | CIFAR-10 NFE 4 | Note |
|---|---|---|---|---|
| Lagrangian ($p=0.00$) | $74.01 \pm 8.71$ | $25.82 \pm 3.51$ | $9.75 \pm 1.16$ | Unnormalized; worst FID |
| Lagrangian ($p=0.25$) | $56.61 \pm 1.46$ | $21.51 \pm 0.85$ | $8.14 \pm 0.71$ | Still in unbounded regime |
| Lagrangian ($p=0.50$) | $51.99 \pm 8.56$ | $19.24 \pm 1.30$ | $6.80 \pm 0.15$ | Enters bounded-update regime; clear drop |
| Lagrangian ($p=0.75$) | $42.54 \pm 1.87$ | $15.25 \pm 1.06$ | **5.94** $\pm 0.24$ | Best NFE 4 |
| Lagrangian ($p=1.00$) | **39.58** $\pm 5.96$ | **13.94** $\pm 2.17$ | $6.35 \pm 0.67$ | Best NFE 1/2, still far behind MeanFlow |
| Lagrangian ($p=1.25$) | $54.33 \pm 7.59$ | $21.00 \pm 3.00$ | $8.06 \pm 1.17$ | Over-normalization slows progress |
| Lagrangian ($p=1.50$) | $45.85 \pm 2.94$ | $20.32 \pm 1.93$ | $8.47 \pm 1.05$ | Over-normalization degrades quality |

### Key Findings
- **Closed-form theory matches synthetic training dynamics exactly**: On a 1D Gaussian-to-Gaussian linear interpolant ($\mathcal{N}(0, 1) \to \mathcal{N}(1, 0.36)$) using a $129 \times 33 \times 33$ lookup-table grid without spatial coupling, learned average velocity snapshots under both MeanFlow and Lagrangian overlap tightly with Theorem 1's analytical curves across optimization times $\tau$; under $\rho = (t - s)^a$, negative exponents ($a < 0$) hit the diagonal boundary in finite time and suffer higher MSE when the diagonal varies.
- **The $p \in [0.5, 1.0]$ sweet spot holds across datasets and objectives**: Under MeanFlow, 1-step FID improves from $10.62$ ($p=0$) to $5.46$ ($p=0.75$) on CIFAR-10 and from $15.38$ to $8.67$ on FFHQ $64 \times 64$; pushing $p > 1$ (especially $p=1.5$) overly shrinks effective steps and causes severe variance spikes (FFHQ NFE 2 climbs to $57.25 \pm 35.14$).
- **Expansive velocity fields expose Lagrangian's $e^L$ vulnerability**: Training $3 \times 256$ MLPs on 64D linear flows $v(x, t) = \lambda x$ for $\lambda \in [0.25, 4]$, MeanFlow achieves lower relative $L^2$ error than Lagrangian at every $\lambda$, while Lagrangian fails outright for $\lambda > 3.5$, confirming Theorem 2.
- **Higher error modes confirm PDE stiffness**: Initializing errors as $(t - s)^k$ for $k \in \{2, 8, 24\}$ on a $64 \times 257 \times 257$ grid requires scaling the learning rate down proportionally to $1/k$ to avoid divergence, directly validating Proposition 1.

## Highlights & Insights
- **Exact geometric picture of stop-gradient dynamics**: Solving the functional PDEs by characteristics turns a notoriously opaque non-gradient update into an intuitive composite transport—MeanFlow grows the true flow forward from $s$, while Lagrangian grows it backward from $t$.
- **Principled explanation for both the lower and upper bounds on $p$**: Proposition 1 ties divergence to unbounded differential operators, Theorem 4 pins down $p \ge 0.5$ for bounded updates and $p = 1$ for neighborhood convergence, and overly large $p > 1$ weakens the cumulative step-size condition, cleanly explaining the empirical U-shaped FID curve.
- **Direct transferability to continuous-time consistency models**: Because continuous-time consistency models correspond to MeanFlow restricted to $t = 1$, the characteristic analysis, boundary-hitting criterion for $\rho$, and adaptive normalization bounds carry over naturally to tangent normalization and time-weighting schedules in consistency training.

## Limitations & Future Work
- **Restricted objective scope**: The proofs cover only stop-gradient MeanFlow and Lagrangian losses; convergence of the original non-stop-gradient ESD/LSD objectives and EMA-based Terminal Velocity Matching (TVM) remains open.
- **Idealized functional and deterministic assumptions**: The theory assumes exact deterministic gradients and an uncoupled $L^2$ functional geometry, omitting neural network preconditioning (NTK coupling), minibatch stochasticity, and practical heuristics such as sampling 50% of points on the diagonal $s = t$.
- **Gap between global and per-sample normalization**: Theorem 4 normalizes by the globally integrated residual norm $\|r_k\|_{L^2(\rho)}^2$, whereas practical image training applies per-sample adaptive weights together with Adam; bridging this gap is an important next step.

## Related Work & Insights
- **vs MeanFlow (Geng et al., 2025; 2026) & Align Your Flow (Sabour et al., 2025)**: These works introduced MeanFlow, adaptive weighting, and AYF-EMD/LMD distillation empirically; this paper proves AYF-LMD matches the Lagrangian objective up to weighting and supplies the first convergence and stability theory explaining why stop gradients and $p = 1$ normalization work.
- **vs Non-Gradient Vector Flow (Goldstein et al., 2026)**: Prior analysis showed that MeanFlow's update is not the gradient of any scalar loss and raised concerns about spurious minimizers; this work demonstrates that in functional gradient flow, stop-gradient MeanFlow avoids stalling at spurious minima and converges globally to the true flow map.
- **vs Concurrent Work (Shen et al., 2026)**: Shen et al. independently obtained the same closed-form gradient flow and $L^\infty$ bounds via a stop-gradient regression principle, but restricted to uniform density $\rho = 1$; this paper generalizes convergence to arbitrary sampling densities $\rho(x, s, t)$, adds $L^2$ rates, and independently proves discrete gradient descent instability and adaptive normalization convergence.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First closed-form functional gradient flow convergence proof under general sampling densities for flow maps, paired with a sharp PDE-stiffness explanation of adaptive normalization.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Synthetic grid experiments verify the exact analytical trajectories and stiffness behavior, and CIFAR-10 / FFHQ $64 \times 64$ sweeps validate $p$, though larger-scale or from-scratch training is not tested.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous yet accessible derivations with crisp geometric intuition connecting PDE characteristics to practical training tricks.
- Value: ⭐⭐⭐⭐⭐ Grounds two of the most consequential heuristics in one-step flow map and consistency model training—stop gradients and adaptive reweighting—in solid optimization theory.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] The Road Taken: The Role of Optimizers at the Edge of Stability](the_road_taken_the_role_of_optimizers_at_the_edge_of_stability.md)
- [\[ICLR 2027\] AltGDA Achieves Global $O(1/T)$ Ergodic Convergence in Matrix Games](altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games.md)
- [\[ICLR 2027\] ExpertMuon-Compass: Alignment-Guided Step Sizes for Mixture-of-Experts Training](expertmuon-compass_alignment-guided_step_sizes_for_mixture-of-experts_training.md)
- [\[ICLR 2027\] Global Convergence of Gradient Descent for Score Matching in Gaussian Mixtures via Reverse Fisher Divergence](global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v.md)
- [\[NeurIPS 2025\] Unveiling the Power of Multiple Gossip Steps: A Stability-Based Generalization Analysis in Decentralized Training](../../NeurIPS2025/optimization/unveiling_the_power_of_multiple_gossip_steps_a_stability-based_generalization_an.md)

</div>

<!-- RELATED:END -->

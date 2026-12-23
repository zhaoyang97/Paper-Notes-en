---
title: >-
  [Paper Note] Manifold-Stable Flow Matching
description: >-
  [ICLR 2027][Robotics & Embodied AI][Flow Matching] Decouples learned tangential transport from contraction-based normal feedback so flow matching converges to known or unknown manifolds from arbitrary ambient priors, cutting off-manifold error by 4-5 orders of magnitude and boosting Push-T and Robomimic Square success.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Flow Matching
  - Contraction Theory
  - Manifold Stability
date: 2026-12-19
content_hash: a7a03472f3cd0cfa
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/manifold-stable_flow_matching/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/manifold-stable_flow_matching/) for clean math rendering, diagrams, and cross-venue search.

# Manifold-Stable Flow Matching

**Conference**: ICLR 2027  
**arXiv**: [2609.35454](https://arxiv.org/abs/2609.35454)  
**OpenReview**: [https://openreview.net/forum?id=QCbrLkzuUX](https://openreview.net/forum?id=QCbrLkzuUX)  
**Area**: Robotics  
**Keywords**: flow matching, manifold stability, contraction theory, robotic manipulation policies, local PCA proxies  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/manifold-stable_flow_matching/](https://en.papernotes.org/ICLR2027/robotics/manifold-stable_flow_matching/)  

## TL;DR
This paper introduces Manifold-Stable Flow Matching (MSFM), which decouples neural tangential transport from prescribed normal contraction grounded in nonlinear contraction theory so trajectories starting from arbitrary ambient priors provably converge to known or unknown data manifolds in finite time, reducing off-manifold error by 4–5 orders of magnitude and improving success rates on Push-T and Robomimic Square.

## Background & Motivation
Flow matching (FM) learns a time-dependent vector field via velocity regression to transport a simple source distribution to a target data distribution, making it appealing for generative robotic policies because inference reduces to integrating an ODE. In robotics and structured generation, however, valid outputs typically lie on or near a lower-dimensional embedded manifold in ambient space—such as $\mathrm{SO}(3)$ for rigid-body rotations, kinematically constrained trajectories, or unknown expert-action manifolds in imitation learning. Staying on this manifold matters directly for execution: an off-manifold rotation matrix must be projected post hoc, which can distort the intended command when drift is large, while off-manifold actions in an unknown expert geometry accumulate compounding errors during closed-loop control.

Existing approaches face a fundamental tension between geometric adherence and modeling flexibility. Conventional Euclidean FM minimizes expected velocity error over sampled training paths without any mechanism that pulls deviating inference trajectories back toward the manifold, so low regression loss still permits drift. Post-hoc projection requires a known manifold and only fixes the final point rather than stabilizing the trajectory, whereas intrinsic geometric methods such as Riemannian Flow Matching require both analytical knowledge of the manifold and a prior distribution already supported on it—assumptions that break down when sampling from ambient noise or modeling unknown demonstration manifolds.

To resolve this tension, the authors turn to contraction theory from nonlinear dynamics: because the rate of change of distance to a manifold depends solely on the normal component of the velocity field, normal stabilization does not need to be learned by the neural network at all. **Core idea: orthogonally split the generative vector field into a learned tangential transport term and a prescribed normal contraction term—using analytical projectors for known manifolds and local PCA affine proxies for unknown geometry—guaranteeing manifold invariance and finite-time transverse convergence from arbitrary ambient priors regardless of tangential regression accuracy.**

## Method

### Overall Architecture
MSFM consists of three tightly coupled parts: geometric projector construction, normal-compatible path training, and log-time sampling. Given an arbitrary ambient prior (such as standard Gaussian or uniform noise) and optional state conditioning, the method first determines the tangent projector, normal projector, and normal offset at any query state using either analytical manifold geometry or a precomputed atlas of local PCA affine proxies. During training, MSFM constructs conditional probability paths whose normal dynamics match the prescribed contraction rate and decomposes the regression loss orthogonally so the neural network is updated only on tangential velocity while any normal compatibility residual is tracked separately. At inference time, the combined tangential-plus-contractive field is integrated with RK4 in log time up to a numerical cutoff $t = 1-\delta$, driving trajectories smoothly onto the target manifold.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Ambient Prior x0 + Condition c"] --> B["Manifold Geometry Projection<br/>Analytical Projectors / Local PCA Proxies"]
    B --> C["Tangential-Normal Decoupled Vector Field<br/>Learned Tangent + Prescribed Normal Contraction"]
    B --> D["Compatible Conditional Paths & Orthogonal Loss<br/>Tubular or Affine Paths + Tangent-Only Regression"]
    D --> C
    C --> E["Singular Contraction Schedule & Log-Time Sampling<br/>RK4 Integration in τ = -log(1-t)"]
    E --> F["Manifold-Adherent Sample x(1-δ)"]
```

### Key Designs

**1. Manifold Geometry Projection: Unified Interface for Known and Unknown Manifolds**

To decompose any ambient state into directions along and orthogonal to the data geometry, MSFM defines a unified projector interface covering both known and unknown manifolds. When an embedded manifold $\mathcal{M}$ is analytically known and the state lies inside a smooth tubular neighborhood $\mathcal{U}$, the method computes the unique nearest point $y=\Pi(x)$, the normal offset $r(x)=x-y$, and the orthogonal tangent and normal projectors $P_y$ and $Q_y=I-P_y$. For the $\mathrm{SO}(3)$ rotation blocks in Robomimic Square, both the nearest proper rotation projection and the tangent/normal projectors via skew-symmetric and symmetric matrix decompositions are evaluated analytically.

When the manifold is unknown—as in high-dimensional expert action horizons—MSFM runs a one-time local PCA preprocessing step over the training dataset. For each anchor point, it forms the difference matrix of its $k$ nearest neighbors, takes the leading $d_i$ left singular vectors as an orthonormal tangent basis $T_i$, and defines the local affine proxy $\widehat{\mathcal{M}}_i = x_i^* + \operatorname{range}(T_i)$ with projectors $P_i = T_i T_i^\top$ and $Q_i = I - P_i$. During training and sampling, the active proxy is selected dynamically by nearest anchor or minimum normal residual (or a joint state-action distance for conditioned policies), supplying local normal geometry without learning a global intrinsic chart.

**2. Tangential-Normal Decoupled Vector Field: Regression-Independent Contraction Guarantees**

Standard flow matching integrates an unconstrained neural velocity field directly, allowing small normal estimation errors to push trajectories off the manifold. MSFM instead structures the sampling field at state $x$ as the orthogonal sum of a learned tangential component and a prescribed normal feedback term:

$$v_\theta(t, x) = P(x) w_\theta(t, x) - \alpha(t) r(x)$$

Here $w_\theta$ is an unconstrained neural network whose output is projected onto the tangent space by $P(x)$, while $-\alpha(t)r(x)$ pulls off-manifold states straight back toward the manifold. Measuring squared distance via the Lyapunov potential $V_{\mathcal{M}}(x) = \frac{1}{2}\|r(x)\|^2$, orthogonality eliminates the neural term completely, yielding $\dot{V}_{\mathcal{M}} = -2\alpha(t)V_{\mathcal{M}}$. Consequently, geometric convergence is decoupled from neural approximation quality: even with imperfect tangential regression, distance to a known manifold (Theorem 1), a fixed proxy (Theorem 2), or the union of local proxies under minimum-residual selection (Theorem 3) contracts deterministically, while states already on the manifold satisfy $r(x)=0$ and remain invariant.

**3. Compatible Conditional Paths & Orthogonal Loss: Aligning Training Targets with Normal Feedback**

Prescribing normal contraction at inference creates a mismatch if training still uses arbitrary straight-line paths whose normal velocity disagrees with $-\alpha(t)r$. MSFM therefore derives normal-compatible probability paths $x_t = y_t + r_t$ in tubular coordinates. On a known curved manifold, the base point $y_t$ follows a smooth curve (such as a geodesic) from $y_0=\Pi(x_0)$ to $x_1$, while the normal offset evolves under the linear ODE $\dot{r}_t = \dot{Q}_t r_t - \alpha(t) r_t$. The $\dot{Q}_t r_t$ term compensates for rotation of the normal space along the moving base curve so $r_t$ stays normal with norm $\|r_t\| = q_\perp(t)\|r_0\|$; on $\mathrm{SO}(3)$, this ODE admits a closed-form matrix-exponential solution requiring no auxiliary numerical solve. On a fixed affine proxy, $\dot{Q}_i=0$, reducing the path to linear tangential interpolation paired with normal decay $q_\perp(t)$.

Because tangent and normal subspaces are orthogonal, Proposition 1 decomposes the full flow-matching loss exactly into two terms:

$$\|v_\theta(t, x_t) - u_t\|^2 = \|P(x_t)(w_\theta(t, x_t) - u_t)\|^2 + \|Q(x_t) u_t + \alpha(t) r(x_t)\|^2$$

Only the tangential term depends on $\theta$ and drives parameter updates, whereas the normal term is a parameter-independent compatibility residual that vanishes whenever $Q u_t = -\alpha(t) r$. When an exact compatible path is unavailable—such as using linear ambient paths with switching local PCA proxies in Push-T—separately tracking and subtracting this constant residual prevents an irreducible loss floor from obscuring tangential convergence and checkpoint selection.

**4. Singular Contraction Schedule & Log-Time Sampling: Finite-Time Convergence Without Stiffness**

Achieving exact manifold convergence by $t \to 1^-$ requires a diverging contraction integral $\int_0^1 \alpha(t)\,\mathrm{d}t = \infty$. MSFM adopts a constant-plus-singular schedule:

$$\alpha(t) = \alpha_0 + \frac{\beta}{1-t}, \qquad q_\perp(t) = e^{-\alpha_0 t}(1-t)^\beta$$

with $\alpha_0 \ge 0$ and $\beta > 0$. By Corollary 1, stopping at $t = 1-\delta$ guarantees $\operatorname{dist}(x(1-\delta), \mathcal{S}) \le e^{-\alpha_0(1-\delta)}\delta^\beta \operatorname{dist}(x(0), \mathcal{S})$, tying terminal geometric error directly to the chosen numerical tolerance $\delta$. The authors also prove that for $\alpha_0=0$ and a fixed base curve, this normal trajectory uniquely minimizes a time-weighted normal kinetic action. To avoid numerical stiffness as $1/(1-t)$ blows up near $t=1$, MSFM reparameterizes sampling in log time $\tau = -\log(1-t)$ (so $t = 1-e^{-\tau}$), transforming the ODE into $\mathrm{d}x/\mathrm{d}\tau = (1-t)v_\theta(t,x)$ where the effective normal gain $(1-t)\alpha(t) = \alpha_0 e^{-\tau} + \beta$ stays bounded, enabling stable standard RK4 integration down to $\delta=10^{-6}$ or $10^{-10}$.

### Loss & Training
Training samples $(x_0, x_1, t)$ with $t \sim \mathcal{U}[0, 1-\delta]$, forms $(x_t, u_t)$, updates $\theta$ exclusively on the tangential MSE $\|P(w_\theta(t,x_t)-u_t)\|^2$, and logs the normal residual $\|Qu_t + \alpha(t)r\|^2$. In both robotic benchmarks, FM and MSFM share identical temporal U-Net capacity, conditioning, Gaussian priors, AdamW optimization, receding-horizon execution, and matched RK4 field-evaluation counts: Push-T uses channel widths $(16,32,64)$ (156,338 parameters) with 20 RK4 steps to $t=1-10^{-6}$, while Robomimic Square uses channel widths $(32,60,124)$ (859,347 parameters) with 0.999 EMA weights and MSFM integration to $t=1-10^{-10}$.

## Key Experimental Results

### Main Results
MSFM is evaluated across three settings spanning unknown curved geometry (an ellipse arc with local PCA proxies), an unknown high-dimensional expert action manifold (disturbed Push-T with local PCA proxies over 50 seeds), and a known analytical manifold (Robomimic Square with analytical $\mathrm{SO}(3)$ projectors on 50 paired initial states).

| Task & Manifold Type | Metric | Conventional FM | MSFM (Ours) | Gain / Change |
|----------------------|--------|-----------------|-------------|---------------|
| Ellipse (unknown 1D arc, 700 samples) | Terminal off-proxy error (mean / median / max) | — | $1.10\times 10^{-6}$ / $1.03\times 10^{-6}$ / $2.57\times 10^{-6}$ | Controlled by cutoff $\delta=10^{-6}$ |
| Ellipse (unknown 1D arc, 700 samples) | Mean analytic ellipse residual / nearest-data dist. | — | $9.74\times 10^{-5}$ / $2.75\times 10^{-3}$ | Confirms adherence to sampled arc |
| Push-T (disturbed block, 50 rollouts) | Task success rate (max reward $\ge 0.95$) | 74% (37/50) | **82%** (41/50) | **+8%** |
| Push-T (disturbed block, 50 rollouts) | Mean maximum reward | 0.862 | **0.922** | **+0.060** |
| Push-T (disturbed block, 50 rollouts) | Off-manifold proxy error | Baseline | ~4 orders of magnitude lower | $\sim 10^4\times$ reduction |
| Robomimic Square (known $\mathrm{SO}(3)$, 50 pairs) | Paired nominal rollout success rate | 60% (30/50) | **72%** (36/50) | **+12%** |
| Robomimic Square (known $\mathrm{SO}(3)$, 50 pairs) | Mean pre-projection $\mathrm{SO}(3)$ deviation | $0.0451$ ($\sim 10^{-2}$) | **$6.40\times 10^{-7}$** | Nearly 5 orders of magnitude lower |

### Ablation Study
Rather than a standard component-removal table, the paper provides controlled diagnostic analyses and paired comparisons verifying path compatibility, proxy behavior, and tolerance control:

| Analysis / Diagnostic Setting | Observed Value | Note |
|-------------------------------|----------------|------|
| Push-T MSFM val loss (total vs. parallel-only) | $31.520 \to 0.173$ | Subtracting the parameter-independent normal residual exposes true tangential convergence |
| Robomimic Square paired outcomes (50 initial states) | Both 25 / MSFM-only 11 / FM-only 5 | Net +6 paired wins for MSFM; MSFM has lower rotation deviation on all 50/50 pairs |
| Robomimic Square cumulative success vs. episode step | Strictly above FM | Higher success rate under any episode-length budget |
| Cutoff $\delta$ vs. terminal geometric error | Ellipse ($\delta=10^{-6}$): $1.10\times 10^{-6}$; Square ($\delta=10^{-10}$): $6.40\times 10^{-7}$ | Matches Corollary 1 bound up to solver numerical precision |

### Key Findings
- **Manifold adherence translates into closed-loop gains**: With identical backbone size (156K / 859K parameters), conditioning, and RK4 evaluation budgets, adding tangential-normal decoupling and prescribed contraction raises success by +8% on disturbed Push-T and +12% on Robomimic Square, supporting the hypothesis that keeping actions on valid geometry matters more for closed-loop control than regression error alone.
- **Dynamic local PCA proxy switching remains stable under perturbations**: Even without analytical geometry in 16D Push-T action space—where local PCA retains a median dimension of 3 and switches proxies by joint state-action distance—MSFM cuts off-proxy error by roughly four orders of magnitude and recovers more reliably after up to 10 random block translations.
- **Context on absolute robotic success rates**: The authors note that absolute scores sit below large-scale SOTA diffusion policies because the experiments deliberately use compact U-Nets and a non-standard disturbed Push-T protocol to isolate the effect of manifold-stable dynamics under strict parity.

## Highlights & Insights
- **Replacing soft regression with control-theoretic hard contraction**: Rather than hoping a neural network learns zero normal velocity error from finite samples, MSFM delegates normal dynamics entirely to an analytical contraction law, structurally preventing tangential estimation errors from causing off-manifold drift.
- **Single framework spanning analytical Lie groups and unknown data geometry**: By pairing exact tubular projectors for known manifolds with local PCA affine proxies and a minimum-residual switching bound (Theorem 3), the same training and sampling pipeline handles both $\mathrm{SO}(3)$ pose generation and data-driven imitation action manifolds.
- **Log-time reparameterization tames singular finite-time schedules**: While $\alpha(t)=\alpha_0+\beta/(1-t)$ ensures exact finite-time contraction, integrating directly in $t$ is stiff near $t=1$; switching to $\tau=-\log(1-t)$ turns the normal feedback coefficient into a bounded function $\alpha_0 e^{-\tau}+\beta$, a clean trick transferable to other finite-time generative ODEs.
- **Orthogonal loss decomposition exposes hidden residual floors**: Proposition 1 shows that normal incompatibility contributes a parameter-independent term to the full FM loss, alerting practitioners to log and subtract it when training with approximate linear paths over switching proxies.

## Limitations & Future Work
- **Geometric stability does not guarantee exact tangential distribution matching**: As the authors emphasize, Theorems 1–3 certify convergence to the manifold or proxy union rather than exact matching of the target density along the manifold; when paths are not fully normal-compatible, the normal residual reflects a modeling tradeoff.
- **Proxy approximation gap and scalability of local PCA**: For unknown manifolds, MSFM contracts toward the union of extended affine hyperplanes $\widehat{\mathcal{M}}_{\mathrm{proxy}}$ rather than the true curved manifold (in the ellipse test, off-proxy error is $1.10\times 10^{-6}$ while analytic ellipse residual is $9.74\times 10^{-5}$). Nearest-neighbor search and local SVD may also struggle in sparse regions, high-curvature areas, or very high-dimensional pixel/latent spaces.
- **Tubular neighborhood and smooth projection assumptions**: Theoretical guarantees for known manifolds assume trajectories stay inside the smooth projection domain $\mathcal{U}$; ambient Gaussian samples initialized near the cut locus (e.g., where nearest $\mathrm{SO}(3)$ projection is non-unique) temporarily violate this assumption.
- **Validation at SOTA policy scale remains open**: Current robotic results use compact state-based U-Nets (156K–859K parameters); testing whether the gains persist in larger visuomotor architectures, image-conditioned policies, and higher-DOF manipulation benchmarks—or replacing explicit neighbor PCA with learned local tangent predictors—is left to future work.

## Related Work & Insights
- **vs Riemannian Flow Matching (Chen & Lipman, 2024)**: RFM defines intrinsic geodesic paths and tangent fields on a known manifold and requires a manifold-supported prior; MSFM starts from arbitrary ambient priors and extends to unknown manifolds via local PCA, trading intrinsic global charts for tubular-neighborhood or proxy-union assumptions.
- **vs Metric Flow Matching (Kapuśniak et al., 2024) / Pullback Flow Matching (de Kruiff et al., 2025)**: These methods learn ambient metrics or pullback geometry to stay close to data manifolds, but either still require manifold-adapted sources or lack explicit trajectory-wise finite-time contraction bounds; MSFM enforces explicit exponential-polynomial normal decay directly in the vector field.
- **vs Post-Hoc Projection & Standard Diffusion/Flow Policies (Chi et al., 2025; Pan et al., 2026)**: Post-hoc projection only repairs the terminal sample on known manifolds and cannot handle unknown expert-action geometry; MSFM embeds manifold attraction throughout the ODE trajectory, directly operationalizing the insight from Pan et al. (2026) that manifold adherence drives closed-loop robotic performance.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly combines nonlinear contraction theory with orthogonal flow-matching decomposition to unify known and unknown manifold convergence from ambient priors.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Well-controlled matched-capacity comparisons with clear geometric and task metrics, though limited to compact state-based networks and few ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous derivations, transparent statement of assumptions and scope, and thorough appendix documentation of data splits, residual subtraction, and solvers.
- Value: ⭐⭐⭐⭐☆ Directly useful as a backbone-agnostic output-field wrapper for robotic manipulation and other geometrically constrained generative modeling tasks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Uncertainty Quantification for Flow-Based Generalist Robot Policies](uncertainty_quantification_for_flow-based_generalist_robot_policies.md)
- [\[ICLR 2027\] Reactive Real-Time Flow Policies via Asynchronous Distribution Alignment](reactive_real-time_flow_policies_via_asynchronous_distribution_alignment.md)
- [\[ICLR 2026\] VITA: Vision-to-Action Flow Matching Policy](../../ICLR2026/robotics/vita_vision-to-action_flow_matching_policy.md)
- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)
- [\[NeurIPS 2025\] Asymptotically Stable Quaternionic Hopfield Structured Neural Network with Supervised Projection-based Manifold Learning](../../NeurIPS2025/robotics/asymptotically_stable_quaternion-valued_hopfield-structured_neural_network_with_.md)

</div>

<!-- RELATED:END -->

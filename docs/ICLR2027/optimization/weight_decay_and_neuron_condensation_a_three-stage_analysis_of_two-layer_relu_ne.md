---
title: >-
  [Paper Note] Weight Decay and Neuron Condensation: A Three-Stage Analysis of Two-Layer ReLU Networks
description: >-
  [ICLR 2027][Optimization & Theory][Weight Decay] A three-stage dynamical analysis showing how weight decay drives neuron condensation in large-initialization two-layer ReLU networks via residual correlation field amplification and slow extrema drift.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Weight Decay
  - Neuron Condensation
  - Training Dynamics
date: 2026-12-19
content_hash: 2f64035272a9eb38
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/weight_decay_and_neuron_condensation_a_three-stage_analysis_of_two-layer_relu_ne/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/weight_decay_and_neuron_condensation_a_three-stage_analysis_of_two-layer_relu_ne/) for clean math rendering, diagrams, and cross-venue search.

# Weight Decay and Neuron Condensation: A Three-Stage Analysis of Two-Layer ReLU Networks

**Conference**: ICLR 2027  
**arXiv**: [2610.04533](https://arxiv.org/abs/2610.04533)  
**OpenReview**: [https://openreview.net/forum?id=Gsk2rxmUh6](https://openreview.net/forum?id=Gsk2rxmUh6)  
**Area**: Optimization & Theory  
**Keywords**: Weight Decay, Neuron Condensation, Training Dynamics, Two-Layer ReLU Networks, Neural Tangent Kernel  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/weight_decay_and_neuron_condensation_a_three-stage_analysis_of_two-layer_relu_ne/](https://en.papernotes.org/ICLR2027/optimization/weight_decay_and_neuron_condensation_a_three-stage_analysis_of_two-layer_relu_ne/)  

## TL;DR
This paper explains how weight decay induces neuron condensation in two-layer ReLU networks initialized in the large-scale NTK regime, decomposing gradient flow into rapid fitting, amplitude compression, and exponential angular condensation driven by an amplified residual correlation field.

## Background & Motivation
Overparameterized neural networks generalize well in part because gradient-based training discovers solutions far simpler than the nominal network width. Structurally, this simplicity often manifests as **neuron condensation**, where the input weight vectors (including biases) of many hidden units collapse onto a few shared directions so that a wide network behaves like a much narrower one. Prior theory establishes that small initialization naturally triggers condensation, but at the cost of a slow escape from the origin before fitting even begins. Conversely, large initialization places wide networks in the neural tangent kernel (NTK) lazy regime, where training fits data rapidly yet features barely move and condensation fails to emerge.

Although static variational analyses guarantee that norm-regularized objectives admit sparse minimizers, and recent work on smooth homogeneous models shows that weak weight decay can trigger a lazy-to-rich transition linked to grokking, a concrete dynamical explanation for non-smooth ReLU networks has remained missing. In particular, under polar coordinates, weight decay exerts zero direct tangential force on neuron directions—raising the question of how pure $L_2$ shrinkage can align dispersed neurons after initial fitting has already finished.

The authors resolve this puzzle by tracking the scalar residual correlation field that couples parameter scales, the empirical NTK, and angular velocities across separated timescales. **Core idea: decompose large-initialization two-layer ReLU training under weight decay into three stages—rapid residual equilibration, kernel decay with correlation-field amplification, and slow extrema drift with exponential angular contraction—establishing a direct dynamical link from weight decay to condensed representations.**

## Method

### Overall Architecture
The analysis studies continuous-time gradient flow for a width-$m$ two-layer ReLU network trained on 1D regression with uniform $L_2$ weight decay $\lambda > 0$ from large initialization ($\gamma < 1/2$). By rewriting each hidden neuron in polar coordinates, the authors isolate a scalar **residual correlation field** $q_e(\theta)$ whose angular derivative governs all directional motion. Training then unfolds across three timescales: first, the residual relaxes rapidly to a nonzero quasi-static equilibrium while the NTK remains nearly frozen; second, weight decay shrinks the NTK exponentially, which amplifies $q_t(\theta)$ and deepens its finitely many isolated attracting extrema; third, once neuron amplitudes stabilize and layer scales balance, the drift of those attracting extrema becomes slow enough to trap nearby neurons and contract their angular diameter exponentially.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Large-Init Two-Layer ReLU Flow<br/>(γ < 1/2, λ > 0)"] --> B["Polar Dynamics & Residual Field<br/>Discrete attracting extrema ≤ 4n"]
    B --> C["Stage I: Fast Residual Equilibration<br/>NTK nearly frozen, e → e_qs"]
    C --> D["Stage II: Kernel Decay & Field Amplification<br/>K_t decays, q_t amplifies exponentially"]
    D --> E["Stage III: Slow Drift & Angular Contraction<br/>Amplitudes stabilize, diam_θ shrinks"]
    E --> F["Condensed Neuron Representation"]
```

### Key Designs

**1. Polar Dynamics & Residual Field: isolating the indirect channel from weight decay to angles**

Writing each neuron's input vector as ${\bm v}_k = (w_k, b_k)^\top = r_k(\cos\theta_k, \sin\theta_k)^\top$ and using positive homogeneity of ReLU expresses the network as $f_\Theta(x) = \sum_k s_k A_k \phi_{\theta_k}(x)$, where $A_k = |a_k|r_k$ is the amplitude, $s_k = \operatorname{sgn}(a_k)$, and $\phi_\theta(x) = \operatorname{ReLU}(x\cos\theta + \sin\theta)$. The authors introduce the residual correlation field and its angular derivative:

$$q_e(\theta) = \langle {\bm e}, {\bm \phi}_\theta({\bm X}) \rangle_n, \qquad p_e(\theta) = \partial_\theta q_e(\theta) = \langle {\bm e}, {\bm \psi}_\theta({\bm X}) \rangle_n$$

Proposition 1 reveals three structural properties of the resulting ODEs. First, the angular velocity $\dot{\theta}_k = -2(a_k/r_k)p_k$ contains **no $\lambda$ term**, proving that weight decay cannot rotate neurons directly and must act by reshaping the residual ${\bm e}(t)$. Second, the scale imbalance $B_k(t) = a_k(t)^2 - r_k(t)^2 = e^{-2\lambda t} B_k(0)$ decays exponentially, justifying a balanced late-stage model ($|a_k| = r_k$). Third, Proposition 3 shows that on every active cell between input-induced activation boundaries, $q_e(\theta)$ is a pure sinusoid; consequently, the circle contains only finitely many strict local extrema ($1 \le |\mathcal{E}({\bm e})| \le 4n$, with at most $2n$ smooth interior extrema and $2n$ boundary extrema). Positive neurons are attracted to negative minima ($q_e(\theta_*) < 0$) and negative neurons to positive maxima, fixing a discrete set of candidate condensation directions.

**2. Stage I: Fast Residual Equilibration — locking onto a nonzero quasi-static residual before the kernel moves**

Without weight decay, large-initialization fitting drives the residual to zero, extinguishing the correlation field and freezing neuron directions. Under $\lambda > 0$, however, the residual obeys $\dot{\bm e} = -2(K_t + \lambda I_n){\bm e} - 2\lambda {\bm y}$, which defines an instantaneous quasi-static reference:

$${\bm e}_{\mathrm{qs}}(t) := -\lambda(K_t + \lambda I_n)^{-1}{\bm y}$$

For $1/4 \le \gamma < 1/2$ and distinct inputs, Theorem 2 proves that the initial NTK scales as $\rho_m = m^{1-2\gamma} \to \infty$ (with $\varepsilon_m = \lambda/\rho_m$). Over a vanishing horizon $T_{\mathrm{I}} = O_p(\rho_m^{-1}\log(\rho_m/\lambda)) = o_p(1)$, the kernel barely changes—$\sup_{t \le T_{\mathrm{I}}} \|K_t - K_0\|_{\mathrm{op}}/\rho_m = O_p(\rho_m^{-1}(\log m)^{3/2}) = o_p(1)$—while the residual rapidly tracks its equilibrium: ${\bm e}(T_{\mathrm{I}}) = -\varepsilon_m \bar{K}^{-1}{\bm y} + o_p(\varepsilon_m)$ with tracking error $\|{\bm e}(T_{\mathrm{I}}) - {\bm e}_{\mathrm{qs}}(T_{\mathrm{I}})\|_2 = o_p(\varepsilon_m)$. Thus, rapid NTK fitting finishes with dispersed neuron directions, yet leaves behind a sustained nonzero residual that seeds subsequent representation learning.

**3. Stage II: Kernel Decay & Field Amplification — deepening attracting wells as weight decay shrinks the NTK**

Once initial fitting ends and correlations satisfy $|q_k| + |p_k| \le \varepsilon\lambda$, weight decay dominates parameter evolution and steadily compresses neuron amplitudes. Theorem 4 shows that on any interval $[t_0, t_1]$ ($\tau = t - t_0$) with fixed activation masks, bounded scale ratios $|a_k/r_k|$, and initial kernel eigenvalues well above $\lambda$, the empirical NTK decays approximately exponentially:

$$\|K_t - e^{-2\lambda\tau} K_{t_0}\|_{\mathrm{op}} \le C\varepsilon e^{-2\lambda\tau}\|K_{t_0}\|_{\mathrm{op}}$$

Because the residual remains locked to ${\bm e}_{\mathrm{qs}}(t) \approx -\lambda K_t^{-1}{\bm y}$ throughout this compression phase, shrinking $K_t$ by $e^{-2\lambda\tau}$ inversely amplifies both the residual and the entire correlation field by $e^{2\lambda\tau}$: $\sup_\theta |q_t(\theta) - e^{2\lambda\tau}q_{t_0}(\theta)| \le C(\varepsilon + \delta_0)e^{2\lambda\tau}C_\phi\|{\bm e}_{\mathrm{qs}}(t_0)\|_n$. While this leading-order rescaling leaves extrema locations intact, it dramatically deepens the attracting wells $-q_t(\theta_*)$, building the angular pull needed to gather dispersed neurons.

**4. Stage III: Slow Drift & Angular Contraction — bounding moving extrema via amplitude stabilization**

In actual nonlinear training, smooth extrema $\theta_*(t)$ drift over time, so condensation requires that neurons catch up faster than the well moves. Under the late-stage balanced regime ($a_k^2 = r_k^2 = A_k > 0$), the authors track the total amplitude variation $\mathcal{V}_A(t) = \sum_{k\in\mathcal{N}(t)}|\dot{A}_k(t)|$ and angular energy $P(t) = \sum_{k\in\mathcal{N}(t)} A_k p_k^2$. Theorem 5 proves that $\mathcal{V}_A(t)$ controls $P(t)$ through an exponentially decaying convolution, which in turn bounds both $\|\dot{\bm e}\|_n$ and the drift speed of any smooth negative minimum branch with depth $R(t) = -q_t(\theta_*(t)) \ge R_0 > 0$:

$$\left|\frac{\mathrm{d}\theta_*(t)}{\mathrm{d}t}\right| \le \frac{C_\psi}{R_0}\left[C_\phi \mathcal{V}_A(t) + 2C_\psi\sqrt{\overline{\mathcal{A}}_T P(t)}\right]$$

Once amplitudes nearly stabilize ($\mathcal{V}_A(t) \le \nu_A$ small) and the initial angular energy decays, the extremum drift falls below $2R_0\sin d$ for a band $[\theta_*(t)-d, \theta_*(t)+d]$ ($0 < d < \pi/2$) inside a fixed open activation cell. Theorem 6 then proves that every balanced positive neuron starting in this band remains trapped forever, and the group's angular diameter $\operatorname{diam}_\theta G(t) := \max_{i,j\in G}|\theta_i(t) - \theta_j(t)|$ contracts exponentially at rate $c_d = 2R_0\cos d > 0$:

$$\operatorname{diam}_\theta G(t) \le e^{-c_d(t-T)}\operatorname{diam}_\theta G(T)$$

Notably, pairwise contraction holds even if the minimum keeps moving slowly; if additionally $\dot{\theta}_*(t) \to 0$, every neuron in $G$ converges directly to $\theta_*(t)$. The symmetric statement holds for negative neurons near a smooth positive maximum.

### Loss & Training
The theoretical results analyze gradient flow $\dot{\Theta}(t) = -\nabla_\Theta \Phi(\Theta(t))$ on the $L_2$-regularized MSE objective:

$$\Phi(\Theta) = \frac{1}{n}\sum_{i=1}^n (f_\Theta(x_i) - y_i)^2 + \frac{\lambda}{2}\sum_{k=1}^m (a_k^2 + w_k^2 + b_k^2)$$

All weights and biases are initialized i.i.d. from $\mathcal{N}(0, m^{-2\gamma})$ with $\gamma < 1/2$. The main ReLU experiment uses $m = 200$, $\gamma = 0.4$, and 80,000 full-batch SGD steps with learning rate $\eta = 0.1$ and weight decay $\lambda = 10^{-3}$. To test whether similar behavior appears beyond shallow MLPs, the paper also trains a 2-layer, 1-head decoder-only Transformer ($d_{\mathrm{model}} = 400$, $d_{\mathrm{ff}} = 1200$, $d_k = 64$, initialization rate $\gamma = 0.48$) on an anchor-function composition task using AdamW (decoupled weight decay $\lambda \in \{0, 0.8\}$ applied to all parameters, batch size 4,096, 400 epochs, 40-epoch linear warmup from $5\times 10^{-5}$ to $5\times 10^{-4}$ followed by 360-epoch cosine decay).

## Key Experimental Results

### Main Results
As a theory-driven paper, the primary empirical verification tracks all stage diagnostics on a noiseless 4-point regression target $f_\star(x) = 0.2\operatorname{ReLU}(x - 1/3) + 0.2\operatorname{ReLU}(-x - 1/3)$ evaluated on 10,000 test points in $[-1, 1]$, complemented by 3-breakpoint ReLU targets and a 2-layer Transformer anchor-composition task.

| Stage / Experiment | Window / Setup | Key Dynamical Diagnostics | Representation & Generalization |
|---|---|---|---|
| Stage I: Fitting (Main ReLU) | Epochs 0 → 447 ($m=200, \gamma=0.4, \lambda=10^{-3}$) | Data MSE drops rapidly to its minimum; $\|{\bm e}\|_2$ matches $\|{\bm e}_{\mathrm{qs}}\|_2$; all 4 NTK eigenvalues barely move | Neuron directions remain broadly scattered; test MSE stays elevated |
| Stage II: Compression (Main ReLU) | Epochs 447 → ~16,000 | Amplitudes shrink toward a plateau; NTK eigenvalues decay while staying above $\lambda=10^{-3}$; normalized well depth $-q_t(\theta_*)/(\lambda/2)$ deepens sharply | Directions begin narrowing around extrema; test MSE drops late (grokking) |
| Stage III: Condensation (Main ReLU) | Epochs 16,000 → 80,000 | Total amplitude variation $\mathcal{V}_A(t)$ stays small; normalized depth plateaus near $-2q_t(\theta_*)/\lambda \approx 1$ | Angular diameters of both groups contract roughly exponentially; learned function closely matches $f_\star$ |
| Transformer Anchor Composition | 2-layer 1-head, AdamW, 400 epochs, $\lambda=0.8$ vs. $\lambda=0$ | $\lambda=0.8$ contracts Frobenius norms of $W_Q, W_K$ across both layers 1 and 2 | Clear block-structured row-wise cosine alignment emerges from epoch 50 to 300; held-out pairs $(3,4)$ and $(4,3)$ achieve much higher accuracy than $\lambda=0$ |

### Ablation Study
Appendices F.1 and F.2 vary the initialization scale $\gamma$, weight decay $\lambda$, and target complexity to isolate the distinct role of weight decay under large initialization:

| Config | Early Fitting Speed (first 1,000 steps) | Final State at Epoch 80,000 | Note |
|---|---|---|---|
| Large init + weight decay ($\gamma=0.4, \lambda=10^{-3}$) | Fast (low train MSE in a few hundred steps) | All non-dead neurons condense (including a low-amplitude group near $90^\circ$) | Clear timescale separation between fitting and condensation; dead neurons stay dispersed with vanishing amplitude |
| Large init, no weight decay ($\gamma=0.4, \lambda=0$) | Fast (low train MSE in a few hundred steps) | No condensation; directions remain dispersed | Remains trapped in the NTK lazy regime, confirming $\lambda > 0$ is necessary |
| Small init, no weight decay ($\gamma=1.0, \lambda=0$) | Slow (delayed escape from origin) | Two dominant condensed groups, but some low-amplitude non-dead neurons remain dispersed | Fitting and condensation are coupled without a fast initial NTK fitting phase |
| 3-breakpoint targets $f_A, f_B, f_C$ ($\gamma=0.4, \lambda=10^{-3}$) | Fast (early output tracks target with diffuse angles) | Narrow angular groups form across all three targets | Holds for convex ($f_A$) and non-convex ($f_B, f_C$) targets, with regularization bias and extra condensation directions possible |

### Key Findings
- **Tight agreement with the quasi-static theory**: Across Stage II and Stage III (Figures 3b and 4), the correlation field computed from the true residual ${\bm e}(t)$ nearly overlaps the quasi-static curve from ${\bm e}_{\mathrm{qs}}(t)$. Moreover, the Stage III plateau at $-2q_t(\theta_*)/\lambda \approx 1$ directly matches the stationary condition $\dot{A}_k = -2A_k(\lambda + 2s_k q_k) \approx 0$ derived in Appendix A.2.
- **Fast fitting plus thorough condensation**: Unlike small initialization, large initialization with weight decay retains rapid NTK-speed fitting while still achieving even cleaner late-stage condensation (collapsing low-amplitude active neurons as well), naturally producing a grokking curve where test loss drops long after training loss bottoms out.
- **Empirical echo in Transformers**: On the anchor-function composition benchmark, keeping data and initial weights identical while increasing AdamW weight decay from $\lambda=0$ to $\lambda=0.8$ induces both norm contraction and row-wise directional alignment in $W_Q$ and $W_K$ across both layers, translating into substantially stronger compositional generalization on unseen anchor pairs $(3,4)$ and $(4,3)$.

## Highlights & Insights
- **Uncovering an indirect mechanism for angular alignment**: Because weight decay has zero tangential projection in polar coordinates, it cannot pull directions together directly. Tracing the causal chain through ${\bm e}_{\mathrm{qs}} = -\lambda(K_t + \lambda I_n)^{-1}{\bm y}$ neatly explains how shrinking the NTK amplifies the residual correlation field and carves out attracting wells.
- **Clean Lyapunov-style control of moving extrema**: In Theorem 5, an exact cancellation between the amplitude-derivative term and the angular chain-rule term in $\dot{P}$ bounds both angular energy and extremum drift solely in terms of the total amplitude variation $\mathcal{V}_A(t)$. This enables Theorem 6 to prove exponential group-diameter contraction even around a moving minimum.
- **Actionable intuition for grokking and training schedules**: The three-stage picture clarifies why stopping training as soon as training loss plateaus can leave a large-initialization network stuck in a dispersed kernel solution. Continuing optimization with nonzero weight decay lets amplitude compression amplify the representation-shaping signal needed for simpler, better-generalizing features.

## Limitations & Future Work
- **Restricted to 1D two-layer ReLU networks in theory**: Extending Proposition 3 and the cell-wise sinusoidal field analysis to high-dimensional inputs—where activation cells are spherical polytopes rather than intervals on $\mathbb{S}^1$—and to deep architectures like Transformers remains open.
- **Stage-wise assumptions rather than an end-to-end unconditional proof**: Theorem 4 assumes fixed activation masks and small correlations relative to $\lambda$, while Theorems 5 and 6 assume exact layer balance, fixed open cells, and small $\mathcal{V}_A(t)$. Bridging all three stages rigorously from $t=0$ to $t=\infty$ without intermediate assumptions is left for future work.
- **No guarantee that condensed directions match target directions**: As the authors note in Section 5 and Appendix F.2, the theory proves condensation toward attracting extrema of $q_t$, not recovery of the exact ground-truth teacher directions; experiments indeed exhibit more condensed groups than target breakpoints along with regularization bias.

## Related Work & Insights
- **vs. Small-initialization condensation (Maennel et al., 2018; Luo et al., 2021; Zhou et al., 2022; Boursier & Flammarion, 2025)**: Prior work explains early directional alignment near the origin under tiny initializations, which suffers from slow initial fitting. This paper establishes a distinct large-initialization route where rapid kernel fitting precedes late condensation.
- **vs. Lazy-to-rich transitions under weak weight decay (Lyu et al., 2024; Kumar et al., 2024)**: Lyu et al. prove a transition from NTK behavior to parameter-space maximum-margin bias for smooth homogeneous models with vanishing weight decay. Here, the authors analyze non-smooth ReLU regression at fixed $\lambda > 0$ and derive explicit exponential contraction rates for within-group angular diameters.
- **vs. Static convex formulations & neural collapse (Pilanci & Ergen, 2020; Jacot et al., 2025; Kuzborskij & Abbasi-Yadkori, 2026)**: Convex reformulations and stationary-point low-rank or neural-collapse analyses characterize global optima or late-stage representations without showing how gradient flow reaches aligned hidden weights. This work fills that dynamical gap at the level of individual neuron directions.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Offers a clear, original three-stage dynamical mechanism explaining how weight decay induces neuron condensation even from large NTK-regime initialization.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Thorough diagnostic plots for 1D ReLU targets plus an illuminating 2-layer Transformer anchor experiment, though lacking quantitative summary tables or higher-dimensional benchmarks.
- Writing Quality: ⭐⭐⭐⭐☆ Crisp mathematical exposition paired closely with diagnostic figures, with transparent discussion of every modeling assumption and boundary.
- Value: ⭐⭐⭐⭐☆ Provides a clean theoretical lens on why weight decay simplifies representations beyond norm reduction and how it drives delayed generalization (grokking).

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Mapping the Emergence of Regularization-Driven Dynamics in Grokking](mapping_the_emergence_of_regularization-driven_dynamics_in_grokking.md)
- [\[NeurIPS 2026\] The Symmetries of Three-Layer ReLU Networks](../../NeurIPS2026/optimization/the_symmetries_of_three-layer_relu_networks.md)
- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)
- [\[ICLR 2027\] Characterizing the Separability Gap in Prior-Data Fitted Networks](characterizing_the_separability_gap_in_prior-data_fitted_networks.md)
- [\[ICLR 2026\] Cautious Weight Decay](../../ICLR2026/optimization/cautious_weight_decay.md)

</div>

<!-- RELATED:END -->

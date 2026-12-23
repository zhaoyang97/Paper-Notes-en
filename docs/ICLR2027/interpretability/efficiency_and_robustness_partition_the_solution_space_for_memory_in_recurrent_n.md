---
title: >-
  [Paper Note] Efficiency and robustness partition the solution space for memory in recurrent networks
description: >-
  [ICLR 2027][Interpretability][Recurrent Neural Networks] Characterizes how weight efficiency, activity efficiency, and process-noise robustness partition the RNN memory solution space via an analytical linear recall model, an activity-noise uncertainty bound, and nonlinear/ALM validations.
tags:
  - ICLR 2027
  - Interpretability
  - Recurrent Neural Networks
  - Activity Efficiency
  - Nonnormal Amplification
  - Misaligned Coding
date: 2026-12-19
content_hash: d161fc0a269dece1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/efficiency_and_robustness_partition_the_solution_space_for_memory_in_recurrent_n/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/efficiency_and_robustness_partition_the_solution_space_for_memory_in_recurrent_n/) for clean math rendering, diagrams, and cross-venue search.

# Efficiency and robustness partition the solution space for memory in recurrent networks

**Conference**: ICLR 2027  
**arXiv**: [2610.04697](https://arxiv.org/abs/2610.04697)  
**OpenReview**: [https://openreview.net/forum?id=M9cjZO1K9C](https://openreview.net/forum?id=M9cjZO1K9C)  
**Area**: Interpretability  
**Keywords**: Recurrent Neural Networks, Working Memory, Activity Efficiency, Noise Robustness, Nonnormal Amplification, Misaligned Coding  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/efficiency_and_robustness_partition_the_solution_space_for_memory_in_recurrent_n/](https://en.papernotes.org/ICLR2027/interpretability/efficiency_and_robustness_partition_the_solution_space_for_memory_in_recurrent_n/)  

## TL;DR
This paper characterizes how weight efficiency, activity efficiency, and process-noise robustness partition the solution space of memory in recurrent neural networks (RNNs): weight efficiency favors low-rank persistent attractors, activity efficiency drives high-rank nonnormal transient amplification that dissociates high-variance modes from causally influential modes, and an uncertainty-like bound $E_x E_q \ge \tau^2$ forces activity efficiency and noise robustness into opposition—yet their intermediate combination recapitulates misaligned coding in premotor cortex (ALM).

## Background & Motivation
Task-trained recurrent neural networks (RNNs) are widely used in computational neuroscience to explore the space of circuit mechanisms compatible with cognitive functions. Yet a central question remains open: when many distinct recurrent circuits can solve the same task, why does biology select one particular solution? Standard gradient-based training (often paired with weight decay) implicitly or explicitly favors small weight norms, yielding approximately low-rank recurrent weights and low-dimensional persistent dynamics such as line attractors or discrete fixed points. While this low-dimensional view captures high-variance principal components in many recordings, it struggles to explain recent findings in anterior lateral motor cortex (ALM) during memory-guided movement, where low-variance residual directions—rather than the high-variance task-coding directions—exert outsized causal influence on behavioral choice ("misaligned coding").

Normative efficient-coding theories hold that biological circuits operate under metabolic and noise-robustness constraints. In static feedforward networks, minimizing representation norm (activity), minimizing weight norm, and resisting additive perturbations are largely nested or synergistic (for example, training with noise is equivalent to Tikhonov regularization). In recurrent circuits, however, the same weight matrix acts repeatedly across time, so temporal nonnormal amplification can pull weight efficiency, activity efficiency, and noise robustness in conflicting directions. Until now, an analytical framework quantifying how these three biological desiderata carve up the recurrent solution space has been missing.

The authors approach this problem through a deliberately minimal delayed stimulus-recall task in linear RNNs to derive exact tradeoffs and bounds, then test whether the same partitioning survives in nonlinear continuous-window RNNs and a mouse ALM model. **Core idea: use weight efficiency, activity efficiency, and process-noise robustness as three interpretable normative axes to partition the RNN memory solution space—showing that activity efficiency replaces low-rank attractors with high-rank nonnormal transient amplification (naturally inducing variance-vs-causality misalignment), that an adjoint conservation law enforces an exact activity-noise uncertainty bound, and that pairing intermediate activity efficiency with noise robustness recapitulates ALM choice dynamics and residual causal flips.**

## Method

### Overall Architecture
The study builds a three-tier analytical and empirical pipeline: an analytically tractable linear recall model, a noise-robustness uncertainty analysis via adjoint dynamics, and extensions to nonlinear RNNs and mouse ALM data. Starting from a scalar pulse-recall task with fixed delay $\tau$, the authors analytically eliminate optimal input weights to obtain an unconstrained objective solely over recurrent weights $\bm{W}$. They then diagnose rank, dynamics, and causal misalignment using an Arnoldi basis and perturbation sensitivity, introduce an adjoint activity cost to quantify process-noise sensitivity and derive the exact tradeoff bound, and finally validate the same three axes on $\tanh$ RNNs with continuous readout windows and a weakly supervised ALM network.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Delayed Stimulus Recall<br/>Pulse input & gain constraint"] --> B["Analytically Reduced Dual-Cost Objective<br/>Weight vs activity Pareto frontier"]
    B -->|large lambda| C["Low-Rank Persistent Attractor<br/>Aligned with GD simplicity bias"]
    B -->|small lambda| D["High-Rank Nonnormal Amplification<br/>Arnoldi basis reveals misaligned coding"]
    D --> E["Adjoint Activity & Noise Uncertainty Bound<br/>Activity efficiency opposes robustness"]
    E --> F["Nonlinear Window & ALM Validation<br/>Intermediate efficiency + noise yields flips"]
```

### Key Designs

**1. Analytically Reduced Dual-Cost Objective: Compressing Linear RNN Memory Solutions onto a Weight-Activity Axis**

To isolate how distinct efficiency biases select recurrent circuits, the authors study a minimal scalar stimulus-recall task in a linear RNN $\dot{\bm{x}} = -\bm{x} + \bm{W}\bm{x} + \bm{b}u(t)$ receiving a pulse $u(t)=z\delta(t)$ at $t=0$ and required to reproduce $z$ at delay $\tau$ via unit gain $g(\tau)=\bm{c}^\top e^{(-\bm{I}+\bm{W})\tau}\bm{b}=1$, with no output constraint at other times. Fixing the readout norm $\|\bm{c}\|=1$ removes the scaling symmetry ($\bm{c}\to\alpha\bm{c}, \bm{b}\to\alpha^{-1}\bm{b}$) that would otherwise make activity arbitrarily small. The network minimizes infinite-horizon total activity plus $\lambda$-weighted squared weight norms. Because the objective is quadratic in input weights $\bm{b}$, integrating out the optimal $\bm{b}^\star \propto (\bm{R}+\lambda\bm{I})^{-1}\bm{q}(\tau)$ via Lagrange multipliers yields a reduced objective depending only on $\bm{W}$:

$$\mathcal{L}(\bm{W}) = \lambda\|\bm{W}\|_F^2 + \frac{1}{\bm{q}(\tau)^\top (\bm{R}+\lambda\bm{I})^{-1}\bm{q}(\tau)}$$

where $\bm{A}=-\bm{I}+\bm{W}$ is the effective dynamics matrix, $\bm{R}=\int_0^\infty e^{\bm{A}^\top t}e^{\bm{A}t}dt$ is the observability Gramian, and $\bm{q}(\tau)=e^{\bm{A}^\top \tau}\bm{c}$ is the adjoint state. Both limits are analytically transparent. As $\lambda\to\infty$ (pure weight efficiency), the global optimum is a readout-aligned symmetric rank-1 spike $\bm{W}=\alpha\bm{c}\bm{c}^\top$ (with $\alpha\to 1^-$ for $\tau\ge 1$, forming a marginally stable line attractor), matching the implicit bias of gradient descent from small initialization. As $\lambda\to 0$ (pure activity efficiency), the authors prove a strict lower bound $\mathcal{L}_{\lambda\to 0}(\bm{W}) \ge \tau/N$ and show that a homogeneous feedforward chain $\bm{A}=-a\bm{I}+k\bm{\Gamma}$ with $a=N/\tau$ and large amplification ratio $\rho=k/a$ achieves $\pi\tau/N$ (an alternative nonnormal oscillatory construction also achieves $\mathcal{O}(\tau/N)$). Balancing activity cost $\sim \tau/m$ against weight cost $\sim \lambda m^3/\tau^2$ for an intermediate chain of length $m$ predicts a power-law optimal rank $m^\star \sim \lambda^{-1/4}\tau^{3/4}$.

**2. High-Rank Nonnormal Amplification & Misaligned Coding Diagnosis: Unmasking Low-Dimensional Activity via Arnoldi Basis**

Looking only at the participation ratio of neural activity, highly activity-efficient linear networks still exhibit $\mathcal{O}(1)$ effective activity dimensionality across orders of magnitude in $\lambda$, appearing deceptively low-dimensional. To expose their underlying circuit structure, the authors orthonormalize the Krylov sequence $[\bm{c}, \bm{W}^\top\bm{c}, \dots, (\bm{W}^\top)^{m-1}\bm{c}]$ generated from the readout vector via Arnoldi iteration and inspect both weights and trajectories in this basis.

In the Arnoldi basis, low-$\lambda$ solutions reveal high-rank, nonnormal amplifying chain-like connectivity (with feedback rather than strictly feedforward). Early in the delay, stimulus information hides in tiny-amplitude upstream modes and grows exponentially as it propagates along orthogonal directions before peaking along the readout mode at $t=\tau$. Because the readout mode dominates total variance, activity looks low-dimensional; yet evaluating causal output sensitivity to a delay-period perturbation $\delta\bm{x}(t)=\epsilon\bm{v}_i$ via $\partial_\epsilon y(\tau)|_{\epsilon=0}=\bm{v}_i^\top\bm{q}(\tau-t)$ reveals that low-variance upstream modes exert the largest early causal influence. Thus, misaligned coding emerges directly from optimizing activity efficiency.

**3. Adjoint Activity & Noise Uncertainty Bound: Proving Activity Efficiency Opposes Noise Robustness**

Temporally selective nonnormal amplification saves activity energy during the delay, but it can also amplify internal process noise injected at every timestep. Augmenting the linear dynamics with isotropic white noise $\bm{\eta}(t)$ of variance $\sigma_\eta^2$ induces readout variance $\sigma_\eta^2\int_0^\tau \|\bm{q}(t)\|^2 dt$, motivating the horizon-free "adjoint activity" $E_q = \int_0^\infty \|\bm{q}(t)\|^2 dt$ as a measure of noise sensitivity. Crucially, the time-reversed adjoint $\tilde{\bm{q}}(t)=\bm{q}(\tau-t)$ and unit-input activity $\tilde{\bm{x}}(t)=e^{\bm{A}t}\bm{b}$ obey an exact conservation law $\tilde{\bm{q}}(t)^\top\tilde{\bm{x}}(t)=1$ for all $t\in[0,\tau]$. Applying Cauchy-Schwarz over $[0,\tau]$ immediately gives an uncertainty-like lower bound:

$$E_x E_q \ge \tau^2$$

Therefore, driving total activity cost $E_x$ down necessarily inflates noise sensitivity $E_q$; for the amplifying feedforward chain, $E_q$ diverges exponentially with chain length $N$. Adding an explicit adjoint penalty $\gamma E_q$ to form $\min E_x + \lambda E_W + \gamma E_q$ causes optimal solutions as $\lambda\to 0$ to hug the bound $E_x E_q \approx \tau^2$ and maintain a nearly constant delay activity scale $\|\bm{x}(t)\| \approx \gamma^{1/4}$. As a result, modes orthogonal to the readout are no longer squashed to infinitesimal amplitude, and the effective dimensionality of activity now grows with decreasing $\lambda$ alongside recurrent rank.

**4. Nonlinear Continuous-Window & ALM Validation: Grounding the Three-Axis Tradeoffs in Biological Dynamics**

To verify that these tradeoffs are not artifacts of linearity or pointwise readout, the authors run two nonlinear studies. First, they train $\tanh$ RNNs ($N=80$) on a discrete stimulus $z\in\{-1,+1\}$ with a continuous readout window $t\in[\tau,\tau+\xi]$. Although nonlinear RNNs can store discrete memories in stable fixed points (and do so at large $\lambda$), below a critical $\lambda$ stable fixed points disappear and networks switch to high-rank choreographed transient trajectories whose effective rank grows as a power law with decreasing $\lambda$, while noise MSE and integrated adjoint norm scale roughly inversely with activity cost. Second, they model mouse anterior lateral motor cortex (ALM) during a delayed left/right motor task ($N=128$, bounded positive firing rates $\phi_i(x)=\frac{r_i^{\max}}{2}(\tanh(x)+1)$, low-dimensional cues preprocessed by a fixed random reservoir). Rather than fitting single neurons, they supervise only a 1D condition-averaged choice projection up to just after the go cue (holding out the response window), sweep $\lambda$ and process noise $\sigma$, and perturb along sample/choice/response coding axes versus orthogonal residual principal components to measure behavioral flip rates.

### Loss & Training
- **Linear RNN optimization**: To enforce Hurwitz stability by construction and avoid Lyapunov-solver failures when computing $\bm{R}$, the effective matrix $\bm{A}=-\bm{I}+\bm{W}$ is parameterized as a dissipative Hamiltonian $\bm{A}=(\bm{J}-\bm{R}_0)\bm{Q}$ with skew-symmetric $\bm{J}$ and positive-definite $\bm{R}_0,\bm{Q}\succ 0$, optimized in JAX via L-BFGS-B ($N=30$ or $50$).
- **Nonlinear $\tanh$ RNN**: Hard constraints are approximated with soft penalties $\mathcal{L}=\alpha\mathcal{L}_{\text{task}}+\frac{1}{1+\lambda}E_\phi+\frac{\lambda}{1+\lambda}(\|\bm{W}\|_F^2+\|\bm{b}\|^2)$ with $\alpha=10^3$, fixed uniform unit readout $\bm{c}=\frac{1}{\sqrt{N}}\bm{1}$, $dt=0.05$, and Adam ($lr=10^{-3}$) for $5\times 10^5$ steps.
- **ALM model**: Trained with normalized soft penalties ($\alpha=10^4$, biases unpenalized, unit-norm trainable $\bm{c}$) across $\lambda\in\{0.1,0.3,1,3,10,30,100\}$ and $\sigma\in\{0,10^{-3},10^{-2}\}$ (20 seeds each) using Adam ($lr=2\times 10^{-3}$, cosine annealing to $0.05\times lr$) for 8000 epochs.

## Key Experimental Results

### Main Results
Because the paper centers on analytical bounds and phase-diagram sweeps rather than benchmark leaderboards, the table below summarizes the core structural and dynamical outcomes across all three experimental systems:

| System | Regime ($\lambda$ & Noise) | Effective Recurrent Rank & Structure | Dynamical Motif | Noise Sensitivity / Misaligned Coding |
|---|---|---|---|---|
| Linear pulse recall ($N=30/50$) | $\lambda\to\infty$ (weight-efficient) | Rank-1 symmetric $\bm{W}=\alpha\bm{c}\bm{c}^\top$ ($\alpha\to 1^-$) | Marginally stable line attractor, persistent activity | Bounded adjoint norm; input, readout, and weights fully aligned |
| Linear pulse recall ($N=30/50$) | $\lambda\to 0, \gamma=0$ (activity-efficient) | High-rank nonnormal chain with feedback, $m^\star\sim\lambda^{-1/4}\tau^{3/4}$ | Transient burst at $t=\tau$, lower bound $E_x\ge \tau/N$ | Extreme noise sensitivity ($E_x E_q\ge\tau^2$); $\mathcal{O}(1)$ activity PR yet low-variance modes dominate causality |
| Linear pulse recall ($N=50$) | $\lambda\ll 1, \gamma=0.01$ (with adjoint cost) | High-rank nonnormal structure retained | Constant delay activity scale $\|\bm{x}(t)\|\approx\gamma^{1/4}$ | Noise amplification damped; effective activity dimensionality grows as $\lambda$ drops |
| Nonlinear $\tanh$ window ($N=80$) | Large $\lambda$ vs small $\lambda$ | Effective rank grows roughly as a power law as $\lambda$ decreases | Two stable fixed points at large $\lambda$; transient trajectories below critical $\lambda$ | Process-noise MSE and adjoint norm both increase monotonically as activity cost decreases |
| Mouse ALM model ($N=128$) | Intermediate $\lambda$ (e.g. $\lambda=1$) + $\sigma=10^{-2}$ | High rank and high nonnormality (Henrici's departure) | Captures preparatory ramping and natural decay in heldout response | Stable choice on catch trials; residual-PC perturbations drive high flip rates |

### Ablation Study
In the ALM task, sweeping weight-to-activity ratio $\lambda\in[0.1, 100]$ and process noise $\sigma\in\{0, 10^{-3}, 10^{-2}\}$ isolates the contribution of each normative axis:

| Config ($\lambda$ & $\sigma$) | Heldout Response Prediction | Delayed/Withheld Go-Cue Catch Trials | Residual-Direction Flip Rate | Note |
|---|---|---|---|---|
| Very large $\lambda$ ($30\text{--}100$, weight-only) | Poor (readout saturates, fails to decay) | Maintains activity but distorted profile | Very low (mainly coding axis flips) | Collapses to low-rank fixed-point solution; misses misaligned coding |
| Very small $\lambda$ ($0.1$, activity-only) | Poor (readout decays too rapidly) | Fails to sustain choice over extended delay | High | Excessive activity compression breaks robustness and heldout generalization |
| Zero process noise ($\sigma=0$) | Moderate | Fails to maintain stable choice over extended delay | Varies with $\lambda$ | Shows process-noise training is necessary for experimental catch-trial stability |
| Intermediate $\lambda$ (e.g. $1$) + $\sigma=10^{-2}$ | Best | Maintains stable choice throughout extended delay | Residual PCs strongly elevated vs large $\lambda$ | Unique regime jointly matching heldout temporal profile and ALM residual flips |

### Key Findings
- **Activity efficiency directly drives high-rank nonnormal connectivity**: Even for remembering a single scalar or binary cue, reducing $\lambda$ forces both linear and $\tanh$ nonlinear RNNs to abandon low-rank attractors (line attractors or stable fixed points) in favor of high-rank transient amplification whose effective rank grows as a power law.
- **Explained variance and causal influence can sharply dissociate**: In unpenalized activity-efficient linear networks, the participation ratio of activity stays $\mathcal{O}(1)$ despite high recurrent rank; Arnoldi-basis perturbation analysis shows that tiny-variance upstream modes carry the strongest early causal influence on the readout.
- **Recurrent dynamics break feedforward efficiency-robustness synergy**: Whereas weight norm, activity norm, and noise robustness align in static feedforward networks, the time-reversed adjoint conservation law yields $E_x E_q \ge \tau^2$ in RNNs, putting activity efficiency and process-noise robustness in fundamental opposition.
- **Biological ALM dynamics sit in the interior of the Pareto frontier**: Weak 1D choice-projection supervision combined with intermediate activity efficiency and process noise is sufficient to reproduce heldout response decay, catch-trial persistence, and strong causal flips from low-variance residual directions.

## Highlights & Insights
- **Clean analytical reduction paired with dissipative Hamiltonian optimization**: Analytically integrating out input weights yields a closed-form objective over $\bm{W}$ alone, while the dissipative Hamiltonian parameterization enforces Hurwitz stability during L-BFGS-B optimization, enabling both rigorous asymptotic proofs (including the $\tau/N$ lower bound and Schur-induction proof for $\lambda\to\infty$) and accurate numerical Pareto frontiers.
- **Uncertainty-like activity-noise bound from an adjoint conservation law**: Deriving $E_x E_q \ge \tau^2$ in a few lines from $\tilde{\bm{q}}(t)^\top\tilde{\bm{x}}(t)=1$ and Cauchy-Schwarz is the paper's defining "aha" moment, pinpointing why noise robustness opposes activity efficiency in recurrent circuits unlike in feedforward networks.
- **Methodological warning and transferable diagnostic for neural interpretability**: Low PCA dimensionality of neural activity ($\mathcal{O}(1)$) does not imply low-rank recurrent connectivity, and variance-based subspace filtering can discard the most causally important upstream modes; pairing Arnoldi orthonormalization with adjoint perturbation sensitivity transfers directly to mechanistic analysis of other working-memory and sequence RNNs.

## Limitations & Future Work
- **Restricted to single-variable memory tasks**: Both the theoretical and biological settings store a single scalar or binary choice; multi-item sequence memory with correlated stimuli and temporal interference could substantially reshape the efficiency-robustness tradeoffs.
- **Idealized metabolic cost formulation**: Activity cost is measured as integrated squared activity from zero, whereas homeostatic biological circuits may penalize deviations from a baseline firing rate rather than absolute activity magnitude.
- **No biologically plausible local learning rule**: While weight efficiency maps naturally onto local weight decay, how local synaptic plasticity rules could assemble the high-rank, nonnormal amplifying connectivity favored by activity efficiency remains an open question.
- **Primarily qualitative biological validation**: The ALM study demonstrates structural and perturbation-level alignment under weak 1D supervision, but lacks a systematic quantitative benchmark against full single-unit neural populations across multiple representational similarity metrics.

## Related Work & Insights
- **vs Braun et al. (2025) / Bishop (1995) (efficiency and robustness in feedforward networks)**: In linear feedforward networks, activity-norm minimization is largely nested inside weight-norm minimization and noise injection acts like Tikhonov regularization; this paper demonstrates that recurrent nonnormal amplification breaks that synergy into three competing axes.
- **vs Ganguli et al. (2008) / Goldman (2009) (nonnormal memory chains)**: Prior work introduced feedforward chains for feedback-free memory and high-SNR capacity; this paper situates them as near-optimal constructions in the $\lambda\to 0$ activity-efficient limit while showing their absolute process-noise sensitivity ($E_q$) diverges exponentially with chain length under fixed signal gain.
- **vs Pereira-Obilinovic et al. (2026) / Daie et al. (2023) (residual amplification in ALM)**: Those studies identified nonnormal amplification of low-variance residual modes by densely fitting mouse ALM neural recordings; this work supplies a normative explanation showing that intermediate activity efficiency plus process noise suffices to produce the same phenomenon without single-unit supervision.
- **vs Qian & Pehlevan (2025) / Bordelon et al. (2026) (RNN solution degeneracy and simplicity bias)**: Prior work characterized gradient descent's low-rank simplicity bias or used diversity regularizers to find alternative solutions; this paper organizes the broader solution space along three biologically interpretable axes and shows standard task training samples only the weight-efficient corner.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First unified analytical characterization of how weight efficiency, activity efficiency, and process-noise robustness partition RNN memory solutions, highlighted by the $E_x E_q \ge \tau^2$ bound and a normative account of ALM misaligned coding.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Spans analytical bounds, linear Pareto sweeps, nonlinear continuous-window RNNs, and a weakly supervised mouse ALM model, though results are presented mainly via phase diagrams and traces rather than consolidated numerical tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression from minimal analytical intuition to biological data, backed by thorough proofs in the appendices (Schur induction, Laguerre kernel asymptotics, and oscillatory nonnormal constructions).
- Value: ⭐⭐⭐⭐⭐ Challenges two pervasive assumptions in computational neuroscience—that low-variance activity implies low-rank circuits and that noise robustness aligns with metabolic efficiency—offering durable insights for both neuroscience and RNN interpretability.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Multitask Interactions in Recurrent Dynamics across 100 Cognitive Tasks](multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks.md)
- [\[ICLR 2026\] Discovering Alternative Solutions Beyond the Simplicity Bias in Recurrent Neural Networks](../../ICLR2026/interpretability/discovering_alternative_solutions_beyond_the_simplicity_bias_in_recurrent_neural.md)
- [\[ICLR 2026\] Block Recurrent Dynamics in Vision Transformers](../../ICLR2026/interpretability/block_recurrent_dynamics_in_vision_transformers.md)
- [\[ICML 2025\] Towards Flexible Perception with Visual Memory](../../ICML2025/interpretability/towards_flexible_perception_with_visual_memory.md)
- [\[ICLR 2026\] Paradigm Shift of GNN Explainer from Label Space to Prototypical Representation Space](../../ICLR2026/interpretability/paradigm_shift_of_gnn_explainer_from_label_space_to_prototypical_representation_.md)

</div>

<!-- RELATED:END -->

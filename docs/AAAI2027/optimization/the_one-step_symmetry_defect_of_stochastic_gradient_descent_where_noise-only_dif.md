---
title: >-
  [Paper Note] The One-Step Symmetry Defect of Stochastic Gradient Descent: Where Noise-Only Diffusion Misleads
description: >-
  [AAAI 2027][Optimization & Theory][Stochastic gradient descent] The one-step symmetry defect explains lagged orbit responses and why noise-only feedback can amplify wandering near drift balance.
tags:
  - AAAI 2027
  - Optimization & Theory
  - Stochastic gradient descent
  - Rescaling symmetry
  - Drift feedback
content_hash: 363b052bb032d1f9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/the_one-step_symmetry_defect_of_stochastic_gradient_descent_where_noise-only_dif/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/the_one-step_symmetry_defect_of_stochastic_gradient_descent_where_noise-only_dif/) for clean math rendering, diagrams, and cross-venue search.

# The One-Step Symmetry Defect of Stochastic Gradient Descent: Where Noise-Only Diffusion Misleads

**Conference**: AAAI 2027 (acceptance self-reported by the author; not officially verified)  
**arXiv**: [2612.06810](https://arxiv.org/abs/2612.06810)  
**Area**: Optimization  
**Keywords**: stochastic gradient descent, rescaling symmetry, one-step symmetry defect, Markov operator, drift feedback  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/the_one-step_symmetry_defect_of_stochastic_gradient_descent_where_noise-only_dif/](https://en.papernotes.org/AAAI2027/optimization/the_one-step_symmetry_defect_of_stochastic_gradient_descent_where_noise-only_dif/)  

## TL;DR

The paper uses the one-step symmetry defect to describe orbit responses under finite-step stochastic gradient descent (SGD) and finds that when two contributions nearly cancel, a noise-only diffusion predicts the wrong drift and can amplify the orbit wandering it was meant to suppress.

## Background & Motivation

In a bias-free two-layer ReLU network, multiplying the first layer's weights by a positive constant and dividing the second layer's weights by the same constant leaves all predictions and per-sample losses unchanged. These equivalent parameters form a rescaling orbit. They do not, however, yield equivalent SGD steps: gradients transform by the inverse transpose, whereas parameter displacements transform by the forward map. Doubling the first layer before the update and mapping back amounts to multiplying the two layers' effective learning rates by $1/4$ and $4$, respectively.

Continuous gradient flow has no first-order component along the orbit tangent. In the Itô diffusion used here, the expected drift of the Noether potential retains only the contraction of the covariance with the potential's curvature. A discrete SGD step instead follows a straight segment; even when every sample gradient is orthogonal to the symmetry direction at the start, the endpoint can leave the original potential level set. Near drift balance, the noise contribution can still be large while nearly canceling the omitted squared-mean-gradient term. Using the noise term as the control signal can therefore apply a large correction when there is little net drift to correct.

**Core idea**: compare the tangents obtained by perturbing along the orbit before or after updating with the same mini-batch, then propagate this one-step discrepancy to derive lagged responses; for control, feed back the observed net drift of a step instead of the noise term alone.

## Method

### Overall Architecture

Given a per-sample loss-invariant symmetry flow, an SGD update, and an observable, the analysis produces two separately testable outputs: the uncontrolled one-step conditional drift and the lagged response to an initial orbit perturbation. For a quadratic potential, the former follows from an exact finite difference; the latter follows by propagating the one-step symmetry defect. The orbit controller uses observations of the former as feedback and does not have to evaluate a path integral or the multi-step response formula.

### Key Designs

**1. One-step symmetry defect: compare the tangents from the two operation orders**

Let $X$ generate the symmetry flow and let $F_B(\theta)=\theta-\eta g_B(\theta)$ be the update for a fixed mini-batch $B$, with batch-mean gradient $g_B$. An update followed by an orbit perturbation yields the tangent $X(F_B(\theta))$. Perturbing first and then updating instead pushes the initial tangent through the Jacobian of the update map. The paper defines the one-step symmetry defect by subtracting the second tangent from the first:

$$
D_X^\eta(\theta,B)=X(F_B(\theta))-DF_B(\theta)X(\theta).
$$

This tests infinitesimal equivariance of the update map; it is not itself a change in loss or potential. For $C^2$ $X$ and $C^1$ $g_B$, the bracket convention is $[X,g_B]=Dg_B\,X-DX\,g_B$, so the leading term is $\eta[X,g_B]$ and the remainder is $O(\eta^2)$. The remainder comes from expanding $X$ at the moved point. The leading term of the vector defect is therefore exact for a linear generator, though projecting the defect onto an observable still requires its gradient at the moved point.

**2. Net drift decomposition: retain the full second moment of the batch-mean gradient**

For inverse rescaling of two parameter blocks $\theta=(a,b)$, the generator is $X=(a,-b)$ and the Noether potential is $C=(\|a\|^2-\|b\|^2)/2$, with $\nabla C=X$. Per-sample orthogonality eliminates the linear increment of the quadratic potential for every batch. The normalized drift $\Delta C/\eta$ is therefore $\eta/2$ times the difference of the squared blockwise batch-gradient norms. With $S$ independent draws from the same distribution within a batch, its conditional expectation is

$$
\frac{\mathbb E_B[\Delta C\mid\theta]}{\eta}
=\frac{\eta}{2}\left(\|\nabla_a L\|^2-\|\nabla_b L\|^2\right)
+\frac{\eta}{2S}\left(\operatorname{tr}\Sigma_{aa}-\operatorname{tr}\Sigma_{bb}\right).
$$

Here $L$ is the mean loss and $\Sigma$ is the per-sample gradient covariance. The first term is the difference of squared mean-gradient norms and can persist without sampling noise. The second is the covariance trace difference retained by the noise-only diffusion prediction. Each is a signed difference between blocks, so they can cancel. The quadratic potential has no Taylor remainder: the second-order continuum prediction coincides with the exact conditional mean, not necessarily with the realization of any individual random batch.

**3. Multi-step response: accumulate the one-step defect on ordinary observables**

Let $T_\eta H=\mathbb E_B[H\circ F_B]$ and $L_XH=X\cdot\nabla H$. Under smoothness and differentiation-under-expectation conditions, the chain rule gives the one-step commutator $\Delta_X^\eta H=[L_X,T_\eta]H$ as the batch average of the negative defect dotted with the terminal observable gradient. Expanding the commutator across $m$ transitions and using $L_XC=\|X\|^2$ yields the potential response:

$$
L_XT_\eta^m C=T_\eta^m\|X\|^2+\sum_{r=0}^{m-1}T_\eta^r\Delta_X^\eta T_\eta^{m-1-r}C.
$$

The first term is the defect-free transport reference. The sum inserts the defect at each possible step and propagates it to the terminal observation through subsequent updates. The experiments compare two estimators on disjoint probe-batch streams: a Richardson-extrapolated finite difference along the initial orbit, and an adjoint pass along unperturbed trajectories that reconstructs the defect insertions. With common random numbers, the pathwise telescoping identity primarily checks implementation. Comparing against the defect-free reference tests whether the correction is measurable.

Path space also admits two formal finite-step representations. The batch-augmented version imposes each update through a Fourier constraint; the batch-averaged version retains higher gradient cumulants through a characteristic kernel. The formal diffusion-level Ward–Takahashi identity uses a response field, and its breaking density involves the drift Lie bracket and the Lie derivative of the covariance. Adding a small force to the update probes the response-field current, not the ordinary-observable derivative from displacing the initial state along its orbit. Measuring that current does not establish a rigorous path-integral identity.

**4. Drift feedback: correct along the symmetry tangent rather than the loss gradient**

Regularized Ward-balance control (rWBC) feeds back the gradient-noise covariance trace difference. Drift-feedback defect Ward control (DWC-F) instead evaluates a hypothetical uncontrolled SGD step from the current parameters, records its normalized potential increment, and applies an exponential moving average. A regularized tangent Gram matrix accounts for overlap between channels when solving for the control coefficients. The actual update subtracts a tangent displacement weighted by these coefficients from the ordinary SGD displacement. This is a finite tangent correction, not an exact integration of the symmetry flow; tangency alone does not establish exact loss preservation after each full update.

### A Worked Example

The diagonal two-block model predicts using only the coordinatewise products $a_i b_i$. Each coordinate's $u_i=a_i^2-b_i^2$ increases by exactly $\eta^2\kappa_i$ after a fixed-batch SGD step, where $\kappa_i=\bar g_{a,i}^2-\bar g_{b,i}^2$. With a quadratic potential, the normalized drift has only the $O(\eta)$ term. Substituting the same increment into the quartic potential $C_\beta=\sum_i(u_i/2+\beta u_i^2/8)$ gives the exact extra term $(\eta^3\beta/8)\sum_i\mathbb E_B[\kappa_i^2]$ in the normalized conditional mean. Varying only the step size at a frozen state therefore distinguishes omission of the squared-mean-gradient term from genuine higher-order error after retaining the full second-order contribution.

## Key Experimental Results

### Main Results

These are numerical checks, not statements of the theorems' scope. The main Fashion-MNIST setting uses a bias-free two-layer ReLU network of width 128, squared loss, 8192 examples per seed, batch size 64, learning rate 0.05, and 600 training steps. The drift and control comparisons use different seed counts.

| Setting | Comparison metric | Result | Source |
|---|---|---|---|
| Diagonal two-block model, 100 seeds | Trajectory error, full vs. noise-only prediction | Lower in 95/100 seeds; median RMSE ratio 0.17 | §4, Fig. 1 |
| Fashion-MNIST, 32 seeds | Trajectory error, full vs. noise-only prediction | Lower in 31/32 seeds; median RMSE ratio 0.11; relative path deviation 4.0% vs. 115% | §4, Fig. 3; Supplement §7 |
| Bias-free CIFAR-10 convolutional network, 8 seeds | Relative path deviation on two interfaces | Full vs. noise-only: 0.5% vs. 24% for $C_1$ and 0.6% vs. 26% for $C_2$; 8/8 wins on each | §4; Supplement §8, Fig. 14 |
| Quartic potential, 16 frozen states, $10^6$ probe batches per state | Conditional-mean residual | Second-order deviation resolved from $\eta=0.2$, reaching $\lvert z\rvert=50$ at $\eta=0.8$; exact-law residual $\lvert z\rvert\le0.83$ throughout | §4; Supplement §3, Fig. 5 |
| Diagonal two-block model, 16 seeds, lags up to 40 steps | Orbit-perturbation response closure | Defect-corrected residual $\lvert z\rvert\le2.07$; defect-free reference reaches $\lvert z\rvert=16$, permutation $p<10^{-4}$ | §4, Eq. (14); Supplement §3, Fig. 3 |

### Ablation Study

Paired comparisons use same-seed SGD as the baseline. The orbit-excursion ratio compares training-time averages of $|C_k-C_0|$ within seeds before aggregation. A ratio below 1 means less orbit wandering, not better classification accuracy.

| Setting | Feedback signal | Orbit-excursion ratio | Note |
|---|---|---|---|
| Fashion-MNIST main control, 24 paired seeds | Noise only, rWBC | 1.48 | Larger excursions in 20/24 seeds |
| Fashion-MNIST main control, 24 paired seeds | Net drift, DWC-F | 0.061 | Smaller excursions in 24/24 seeds; final training-loss gap $-1.4\times10^{-7}$ |
| Fashion-MNIST signal controls, 12 paired seeds | Full-dataset noise trace / batch noise trace without EMA | 1.56 / 1.57 | Larger excursions in 10/12 seeds for each control; Supplement §7 |
| Diagonal two-block model, 12 paired seeds | Same-batch net drift / independent-batch net drift | 0.019 / 0.025 | Both signals substantially reduce excursions; Supplement §4 |
| CIFAR-10, $C_1$, 12 paired seeds | Noise only / net drift | 0.29 / 0.026 | This setting is not near cancellation; Supplement §8 |

### Key Findings

- In the main Fashion-MNIST drift test, the cumulative noise term is 0.046 and the squared-mean-gradient term is −0.057. The noise-only prediction differs significantly from zero ($t=4.1$), while the observed net drift of −0.013 is consistent with zero ($|t|=0.9$). Their paired difference has the same sign in all 32 seeds ($|t|=13$). This does not establish that the true net drift is exactly zero.
- Holding the other hyperparameters fixed, increasing the batch size from 16 to 256 takes the cumulative predicted net drift from 0.10 to −0.017, crossing zero near 46. The noise contribution has an explicit $1/S$ factor at a fixed state; changing $S$ changes the trajectory, so the accumulated contribution need not have the same scaling.
- The defect-free response reference can be a good approximation at some checkpoints and is rejected at others. Drift prediction, initial-orbit perturbation, and update-force perturbation probe different quantities; their statistical significance should not be pooled into one number.

## Highlights & Insights

- The batchwise identity, conditional mean, and cumulative comparison answer different questions: what happened in this step, what happens on average at this state, and whether the error accumulates during training. This distinction prevents ordinary one-step sampling residuals from being mistaken for systematic prediction error.
- The quartic-potential experiment isolates a test of the exact discrete formula. In quadratic-potential tests alone, the full prediction's advantage over noise-only does not show that higher-order discreteness matters, because the higher-order terms there vanish.
- The signal controls are more informative than changing smoothing alone: even the full-dataset noise trace amplifies wandering, whereas net drift estimated from an independent batch still suppresses it. This supports a mismatch in the target quantity rather than merely noisy estimation.

## Limitations & Future Work

- Exactness of the quadratic batchwise drift law relies on orthogonality and the potential structure. Independent sampling supports the stated mean decomposition and repeated application of a single Markov operator. Epoch shuffling preserves the batchwise identity, but the supplementary tracking results do not replace a theory for the corresponding conditional expectation or response.
- The ReLU batchwise algebra can use an active-set convention at a kink; the smooth commutator theorem does not thereby apply to arbitrary perturbations that cross activation boundaries. The current associated with the formal diffusion layer is demonstrated only on the diagonal two-block benchmark.
- The real-data tests cover small classifiers trained with plain SGD, and the intervention targets excursions rather than accuracy. Momentum, adaptive optimizers, normalization layers, and approximate symmetries remain open. One next step is to separate explicit breaking from finite-step drift in a system that includes optimizer state, then test whether the same feedback remains useful.

## Related Work & Insights

- **vs Kunin et al. (2021) and stochastic modified equations**: Known rescaling recurrences and implicit gradient regularization explain the squared-mean-gradient contribution to second-order drift. This paper adds a lagged-response decomposition from the finite-step defect and a quartic-potential test that separates second-order and exact predictions.
- **vs Ziyin et al. on noise balance and batch-gradient second moments**: The noise trace identifies balance in some noise-dominated settings but does not characterize net drift when opposing contributions nearly cancel. Prior work using the full second moment already contains both single-time contributions; this paper uses them for batchwise diagnosis and paired feedback comparisons.
- **vs Yaida (2019) on discrete fluctuation–dissipation relations**: Stationary correlations characterize balance; the transient response to a single orbit perturbation here does not require that finite-step SGD has reached stationarity.

## Rating

- Novelty: 4/5. The one-step defect connects known single-time dynamics to measurable transient responses.
- Experimental Thoroughness: 4/5. The pairing, disjoint estimators, and signal controls serve different purposes, though the real networks are small.
- Writing Quality: 4/5. The paper distinguishes proved and formal results, but comparing its notions of response requires the supplement.
- Value: 4/5. The results directly inform the design and testing of diffusion-based training interventions.

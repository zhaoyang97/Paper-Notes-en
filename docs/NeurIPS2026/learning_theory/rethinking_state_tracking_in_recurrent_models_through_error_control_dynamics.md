---
title: >-
  [Paper Note] Rethinking State Tracking in Recurrent Models Through Error Control Dynamics
description: >-
  [NeurIPS 2026][Recurrent Neural Networks] This paper investigates recurrent state tracking through error control dynamics, proving that affine recurrent models (including SSMs and Linear Attention) inevitably act as the identity on state-separating subspaces once preserving state representations, and establishing a quantitative distinguishability ratio framework that accurately predicts downstream length generalization collapse.
tags:
  - "NeurIPS 2026"
  - "Recurrent Neural Networks"
  - "State-Space Models"
  - "State Tracking"
  - "Error Control Dynamics"
  - "Symbolic Subspace"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/rethinking_state_tracking_in_recurrent_models_through_error_control_dynamics/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/rethinking_state_tracking_in_recurrent_models_through_error_control_dynamics/) for clean math rendering, diagrams, and cross-venue search.

# Rethinking State Tracking in Recurrent Models Through Error Control Dynamics

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07755](https://arxiv.org/abs/2605.07755)  
**OpenReview**: [https://openreview.net/forum?id=WUTtJ13Ih0](https://openreview.net/forum?id=WUTtJ13Ih0)  
**Area**: Learning Theory  
**Keywords**: Recurrent Neural Networks, State-Space Models, State Tracking, Error Control Dynamics, Symbolic Subspace  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/rethinking_state_tracking_in_recurrent_models_through_error_control_dynamics/](https://en.papernotes.org/NeurIPS2026/learning_theory/rethinking_state_tracking_in_recurrent_models_through_error_control_dynamics/)  

## TL;DR
This paper investigates recurrent state tracking through error control dynamics, proving that affine recurrent models (including SSMs and Linear Attention) inevitably act as the identity on state-separating subspaces once preserving state representations, and establishing a quantitative distinguishability ratio framework that accurately predicts downstream length generalization collapse.

## Background & Motivation
The theoretical foundation of state tracking in recurrent sequence architectures has historically centered on expressive capacity—analyzing whether a parameter-fixed model can in principle represent discrete symbolic state transition rules. Prominent theoretical works have leveraged circuit complexity to demonstrate that diagonal State-Space Models (SSMs) cannot solve permutation tracking problems outside TC⁰, while subsequent innovations extended these algebraic boundaries to Abelian and solvable groups through negative eigenvalues, complex-diagonal dynamics, and unitary rotations. Despite these theoretical guarantees, a pronounced failure mode persists across modern long-context recurrent models: input-dependent complex SSMs provably capable of tracking the symmetric group S₃ collapse rapidly under repeated autoregressive rollout, and models engineered for Abelian group simulation exhibit erratic extrapolation on basic cyclic counting tasks.

This breakdown exposes a fundamental conceptual tension: exact symbolic representation on noise-free trajectories does not translate into robust state tracking across extended horizons. In practical recurrent inference, models continuously encounter numerical precision limits, approximation residuals, and environmental perturbations. A viable state tracker cannot merely maintain a neutral balance under ideal conditions; it must actively supply restoring forces that pull deviated hidden states back toward the correct symbolic attractors. Prior literature has predominantly attributed length extrapolation failures to optimization landscapes or expressive capacity bottlenecks, leaving the dynamical behavior of recurrent operators under state-space perturbations largely unexamined.

This paper addresses this gap by shifting the analytical axis from static expressivity to dynamic error control, focusing on how hidden-state drift evolves along the precise directions that separate distinct symbolic states. **The core idea is to prove that affine recurrent models preserving symbolic representations are mathematically forbidden from contracting errors along the state-separating subspace, causing tracking to fail via linear residual accumulation over a predictable finite horizon, whereas state-dependent non-linearities furnish the necessary operator Jacobians for selective local error correction.**

## Method

### Overall Architecture
The paper develops an analytical framework examining the hidden-state dynamics of recurrent models tracking a finite group state $g_t = g_{t-1} \cdot x_t$ online under discrete generator sequences $x_1, \dots, x_L$. The overall pipeline proceeds through three structural phases: establishing the algebraic neutrality theorem on the symbolic subspace under affine return maps, formulating a distinguishability ratio governing finite-horizon readable lifetimes, and evaluating how distinct non-linear activation operators supply local Jacobian contractions to form stable symbolic attractors.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input sequence & group state updates<br/>g_t = g_{t-1} · x_t"] --> B["Symbolic subspace affine neutrality<br/>Preserving state representations enforces A_s|_U = I"]
    B --> C["Error accumulation & finite horizon<br/>Distinguishability ratio q(t) = R(t)/M(t) grows linearly"]
    C --> D["State-dependent Jacobian local contraction<br/>Nonlinear activation yields ||J(c_g)|_U|| < 1 attractors"]
    D --> E["Downstream decoder readability & length extrapolation"]
```

### Key Designs

**1. Symbolic Subspace Affine Neutrality: Impossibility of Error Correction in Affine Recurrences**

For affine recurrent models—a broad family encompassing S4, Mamba, Mamba-3, AUSSM, and Linear Attention—the recurrent update equation is expressed as $h_t = A(x_t) h_{t-1} + b(x_t)$, where the Jacobian $\partial h_t / \partial h_{t-1}$ is strictly independent of the hidden state $h_{t-1}$. For any state-preserving sequence $s = x_1 \dots x_T$ whose net symbolic transition acts as identity ($\mathcal{T}_s(g) = g$), the induced composite return map is affine: $F_s(h) = A_s h + b_s$. If the model cleanly realizes symbolic tracking, the canonical hidden representation $c_g \in \mathbb{F}^d$ for each symbolic state $g \in G$ must be a fixed point: $F_s(c_g) = c_g$.

The directions distinguishing discrete symbolic states define the symbolic subspace $\mathcal{U} := \operatorname{span}\{c_g - c_{g'}: g, g' \in G\}$. Under Theorem 1, since $A_s(c_g - c_{g'}) = F_s(c_g) - F_s(c_{g'}) = c_g - c_{g'}$ holds for all pairs $(g, g')$, the linear transport operator $A_s$ restricted to $\mathcal{U}$ collapses to the identity operator:
$$A_s|_{\mathcal{U}} = I$$
This delivers an unavoidable perturbation neutrality: any hidden-state displacement along the symbolic subspace $\delta \in \mathcal{U}$ satisfies $F_s(c_g + \delta) - F_s(c_g) = A_s \delta = \delta$. Consequently, exact affine models face an irreconcilable structural trade-off: preserving symbolic configurations forces them to relinquish all capacity to attenuate drift along state-discriminating directions, preventing the formation of restoring attractors.

**2. Error Accumulation and Finite-Horizon Lifetime: Predictable Readability Breakdown**

Because affine models lack contracting dynamics on $\mathcal{U}$, practical trackers do not fail due to an absence of representation capacity, but rather exhaust a finite operational lifetime as approximation errors accumulate. Consider a trained return-cycle tracker subject to residual defects $\tilde{F}_s = F_s + \varepsilon$. Decomposing the deviation onto $\mathcal{U}$ via orthogonal projection $e_{\mathcal{U}}(t) := P_{\mathcal{U}}(h_t - c_{g_t})$ yields the recurrence:
$$e_{\mathcal{U}}(t) = e_{\mathcal{U}}(0) + \sum_{j=0}^{t-1} \eta_j, \quad \eta_j := P_{\mathcal{U}} \varepsilon(h_j)$$
Whenever the projected residuals exhibit a non-zero coherent average drift $\bar{\eta} := \frac{1}{t}\sum_{j<t} \eta_j \neq 0$, the error in $\mathcal{U}$ scales linearly with time: $e_{\mathcal{U}}(t) \approx e_{\mathcal{U}}(0) + t \bar{\eta}$.

To quantify readability by the trained linear readout $W_{\text{out}}$, the paper defines the within-class spread $R(t) := \mathbb{E}[\|W_{\text{out}}(h_t - c_{g_t}(t))\|_2]$, the minimum inter-class margin $M(t) := \min_{g \neq g'} \|W_{\text{out}}(c_g(t) - c_{g'}(t))\|_2$, and their ratio, the distinguishability ratio $q(t) := R(t) / M(t)$. For a nearest-centroid decoder, states remain resolvable while $q(t) < \tau = 0.5$. With coherent residual drift, $q(t)$ climbs linearly as $q(t) \approx \frac{t \|W_{\text{out}} \bar{\eta}\|}{M}$, pinpointing the readable horizon threshold:
$$T_{\text{cross}} \approx \frac{\tau M}{\|W_{\text{out}} \bar{\eta}\|}$$
This formally delineates two characteristic affine failure trajectories: immediate saturation (where $R(0)/M(0)$ starts above the threshold) and gradual climb (where $q(t)$ initiates within the readable zone and ascends linearly toward $T_{\text{cross}}$).

**3. State-Dependent Jacobian Contraction: Non-Linear Activation Operators as Selective Attractors**

In contrast to affine architectures, state-dependent non-linear models (e.g., Elman RNNs and state-gated RNNs) update according to $h_t = \phi(W_h h_{t-1} + W_x x_t + b)$. Their local perturbation behavior is governed by the state-conditioned Jacobian matrix:
$$J_\phi(c_g) = \left. \frac{\partial \phi}{\partial p} \right|_{p_t(c_g)} W_h$$
Provided the operator norm of the return Jacobian on $\mathcal{U}$ remains strictly below unity across all state centroids, $\|J_\phi(c_g)|_{\mathcal{U}}\| < 1$, perturbations along the symbolic subspace decay exponentially, turning each discrete representation $c_g$ into a locally asymptotic attractor.

A deeper operator-level analysis clarifies which non-linear functions realize this contraction. Pointwise scalar activations ($\tanh$ with $\operatorname{diag}(1-\tanh^2(p_t))$ and ReLU with $\operatorname{diag}(\mathbf{1}[p_t > 0])$) and pairwise sorting operators (GroupSort, $\max/\min$) provide state-dependent diagonal scaling or permutation matrices that differentially contract along $\mathcal{U}$ across distinct centroids. In sharp contrast, whole-vector normalization layers (LayerNorm and spherical projection $h/\|h\|$) yield Jacobians that act as isotropic scalings combined with a rank-one correction of scale $O(1/d)$. When hidden dimension $d \gg |G|$, these operators cannot supply directed contraction along $\mathcal{U}$, behaving dynamically like affine mappings and failing length extrapolation.

### Loss & Training
Models are trained from scratch using curriculum learning on sequence lengths $T \in [2, 60]$. Discrete input tokens are sampled uniformly from group generators, and at each step the network predicts the accumulated group product $g_t = x_1 \dots x_t$ via linear readout $W_{\text{out}}$. The objective is standard categorical cross-entropy:
$$\mathcal{L} = - \frac{1}{T} \sum_{t=1}^T \sum_{g \in G} \mathbf{1}[g_t = g] \log \operatorname{softmax}(W_{\text{out}} h_t)_g$$
Training utilizes AdamW (weight decay 0.01, batch size 256). Sequence length doubles whenever validation accuracy exceeds 0.95 for 5 consecutive epochs up to $L_{\max} = 60$. Following curriculum training, weights are frozen and evaluated on extrapolation lengths $\{100, 200, \dots, 1000\}$; the max-passing length $\text{mp}$ denotes the longest horizon maintaining test accuracy $\ge 90\%$.

## Key Experimental Results

### Main Results
The primary benchmark evaluates recurrent architectures in single-layer (L1) and two-layer (L2) configurations across group tracking tasks of increasing complexity: parity $C_2$, cyclic group $C_6$, and symmetric group $S_3$. Maximum training length is 60; values of 60 indicate models surviving only at the curriculum limit, and ✗ indicates failure to extrapolate.

| Model Family | Model Architecture | Dynamics Type | $C_2$ (L1 / L2) | $C_6$ (L1 / L2) | $S_3$ (L1 / L2) |
|---|---|---|---|---|---|
| Diagonal SSM | Mamba | Affine | ✗ / 60 | ✗ / 60 | ✗ / ✗ |
| Diagonal SSM | Negative Mamba | Affine | 1000 / 1000 | 100 / 200 | 100 / 200 |
| Complex SSM | Mamba-3 | Affine | 200 / 300 | 100 / 100 | ✗ / 60 |
| Complex SSM | AUSSM | Affine | 1000 / ✗ | 200 / 100 | ✗ / ✗ |
| Complex SSM | Simple AUSSM | Affine | 300 / 400 | 100 / 100 | 60 / 100 |
| Dense Linear | Linear RNN | Affine | ✗ / 100 | ✗ / 60 | ✗ / ✗ |
| Affine Gated | Token-gated RNN | Affine | 1000 / 700 | 300 / 400 | 500 / 1000 |
| State-Dependent | tanh RNN | State-dependent | 1000 / 1000 | 1000 / 1000 | 1000 / 1000 |
| State-Dependent | State-gated RNN | State-dependent | 1000 / 1000 | 1000 / 1000 | 1000 / 1000 |

### Ablation Study
The ablations investigate: (i) the role of non-linear activation types $\phi$ in single-layer vanilla RNNs on $S_3$ tracking, and (ii) subspace error decomposition $r_{\text{err},\mathcal{U}}/r_{\text{sep}}$ and perturbation recovery $\|e\|/\|e_{t_0}\|$ at evaluation step $t_{\text{eval}}$ under Gaussian noise ($\sigma=10^{-2}$ at $t_0=20$).

Table 1: Impact of activation and normalization operators on single-layer RNN tracking on $S_3$

| Operator Category | Operator Instance $\phi$ | Max-Passing Length $\text{mp}$ ($S_3$) | Mechanistic Behavior |
|---|---|---|---|
| Affine Baseline | Identity | ✗ | Unmodified affine neutrality; no error reduction |
| Vector Normalization | LayerNorm | ✗ | Rank-1 perturbation cannot provide directional contraction |
| Vector Normalization | Sphere Projection ($h/\|h\|$) | ✗ | Isotropic scaling preserves affine neutrality obstruction |
| Scalar Non-linearity | $\tanh$ | 1000 | State-dependent diagonal Jacobian yields stable attractors |
| Scalar Non-linearity | ReLU | 1000 | Piecewise linear selection provides directional contraction |
| Pairwise Sorting | Pointwise $\max / \min$ | 1000 | State-dependent permutations avoid gain saturation |
| Pairwise Sorting | GroupSort ($k=2$) | 1000 | 1-Lipschitz piecewise orthogonal contraction |

Table 2: Subspace error decomposition and perturbation recovery on $S_3$ (Median [Q1, Q3])

| Model Architecture | Dynamics Regime | Eval Step $t_{\text{eval}}$ | Latent Subspace Ratio $r_{\text{err},\mathcal{U}}/r_{\text{sep}}$ | Perturbation Ratio $\|e\|/\|e_{t_0}\|$ |
|---|---|---|---|---|
| Mamba | Affine (Saturation) | 60 | 1.69 [1.20, 2.27] | 0.26 [0.25, 0.26] |
| Mamba-3 | Affine (Saturation) | 60 | 9.62 [7.04, 11.92] | 0.94 [0.94, 0.94] |
| Negative Mamba | Affine (Climb) | 100 | 3.55 [2.79, 6.03] | 0.47 [0.43, 0.50] |
| Token-gated RNN | Affine (Expansion) | 500 | 1.39 [1.00, 2.00] | $4.0 \times 10^{11}$ |
| tanh RNN | State-dependent | 1000 | 0.65 [0.55, 0.83] | $4.9 \times 10^{-6}$ |
| State-gated RNN | State-dependent | 1000 | 0.67 [0.52, 0.87] | $3.9 \times 10^{-5}$ |

### Key Findings
- **The Dichotomy Between Expressivity and Robustness**: While nearly all evaluated architectures possess the theoretical capacity to solve $S_3$ with two layers, affine models fail at length extrapolation. In contrast, standard state-dependent RNNs consistently achieve the maximum tested horizon of 1000 across all groups.
- **Predictive Validity of $T_{\text{cross}}$**: Across 113 trained $S_3$ model checkpoints, the theoretical crossing time $T_{\text{cross}}$ correlates strongly with downstream max-passing length on a log-log scale (Pearson $r = +0.87, p < 10^{-30}$). At failure ($t = \text{mp}$), median $q_t$ reaches 0.91 (95% CI [0.83, 1.07]), demonstrating that accuracy collapses when within-class spread approaches inter-class separation.
- **Subspace Error Drift Drives Failure**: Decomposing hidden-state variance reveals that affine models initially confine error to the orthogonal subspace $\mathcal{U}^\perp$, but near the failure point $\text{mp}$, error shifts decisively into the state-separating subspace $\mathcal{U}$. State-dependent models actively suppress spread in $\mathcal{U}$ throughout the entire rollout.
- **The Parity ($C_2$) Edge Case**: The success of certain affine models on $C_2$ stems from margin-tolerant neutral oscillation under affine involution ($F_a^2 = \operatorname{id}$), where error signs alternate without contracting. Because binary classification provides a wide decision margin ($\pi r / 2$), errors remain tolerable. For higher-order groups ($C_6$ with margin $\pi r / 6$ and non-Abelian $S_3$), neutral oscillation quickly crosses decision boundaries, leading to catastrophic collapse.

## Highlights & Insights
- **From Static Expressivity to Error Dynamics**: The paper reframes recurrent sequence modeling from "what a model can represent" to "how a model manages accumulated drift," resolving long-standing empirical anomalies in SSM length generalization.
- **Elegance of the Affine Neutrality Theorem**: Theorem 1 proves that preserving symbolic representations forces $A_s|_{\mathcal{U}} = I$, uncovering a mathematical impossibility theorem for error correction in affine recurrences.
- **Distinguishing Effective Non-linearities**: The analysis demonstrates that non-linearity alone is insufficient for error control; only operators whose Jacobians carry state-dependent directional information (e.g., pointwise activations and sorting) achieve contraction, whereas whole-vector normalizations fail.

## Limitations & Future Work
- **Scope Restricted to Finite Groups**: Empirical evaluations focus on synthetic finite-group tracking ($C_2, C_6, S_3, C_2 \times C_4, A_4$), leaving broader continuous dynamical systems, open-domain language modeling, and associative recall for future study.
- **Exclusion of Hybrid and External Correction**: The framework analyzes pure recurrence, without considering how full attention, external memory lookups, or periodic discrete quantization might interrupt error accumulation in hybrid pipelines.
- **Architectural Extensions**: Future designs could explore weakly state-dependent gating or structured manifold projection operators that restore subspace contraction while retaining the hardware efficiency of parallel scans.

## Related Work & Insights
- **vs Merrill et al. (ICML 2024)**: Merrill et al. showed diagonal SSMs are limited to TC⁰. This work shows that even when complex-diagonal SSMs possess the theoretical expressivity for solvable groups, they fail empirically due to lack of error control.
- **vs Karuvally et al. (arXiv 2025 AUSSM) & Grazzi et al. (ICLR 2025)**: These works introduced unitary rotations and negative eigenvalues to enable state tracking. This paper proves unitary dynamics on $\mathcal{U}$ represent neutral transport that cannot contract accumulated errors.
- **vs Shakerinava et al. (ICLR 2026)**: Shakerinava et al. observed length extrapolation failures in diagonal complex SSMs on $S_3$ and posited optimization difficulties. This work supplies the precise dynamical mechanism: linear residual accumulation leading to readability crossing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes error control dynamics as an essential missing axis in recurrent model theory and proves the affine neutrality theorem.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 9 model families, 5 group tasks, comprehensive grid searches, and multiple dynamical probes.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous mathematical derivations and cohesive narrative structure.
- Value: ⭐⭐⭐⭐⭐ Provides profound foundational insights guiding the architectural evolution of long-context SSMs and linear recurrent models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MaRK: Markov-adapted Recurrent Kernels for Dynamic Operator Conditioning in State Space Models](https://en.papernotes.org/NeurIPS2026/generative_models/mark_markov_adapted_recurrent_kernels_for_dynamic_operator_conditioning_in_/)
- [\[NeurIPS 2026\] SpikeSSL: A Universal Spike Inference Framework with Dynamics-Informed State-Space Layers](https://en.papernotes.org/NeurIPS2026/computational_biology/spikessl_a_universal_spike_inference_framework_with_dynamics-informed_state-spac/)
- [\[NeurIPS 2026\] StreamPhy: Streaming Inference of High-Dimensional Physical Dynamics via State Space Models](https://en.papernotes.org/NeurIPS2026/physics/streamphy_streaming_inference_of_high-dimensional_physical_dynamics_via_state_sp/)
- [\[NeurIPS 2026\] Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity](../llm_efficiency/sparse_delta_memory_scaling_the_state_of_linear_rnns_through_sparsity.md)
- [\[NeurIPS 2026\] Swimba: Switch Mamba Model Scales State Space Models](https://en.papernotes.org/NeurIPS2026/llm_efficiency/swimba_switch_mamba_model_scales_state_space_models/)

</div>

<!-- RELATED:END -->

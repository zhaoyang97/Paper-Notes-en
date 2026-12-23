---
title: >-
  [Paper Note] In-Expectation Convergence of Stochastic Gradient Methods under Heavy-Tailed Noise
description: >-
  [NeurIPS 2026][Optimization & Theory][Heavy-Tailed Noise] Establishes optimal in-expectation convergence rates for SMD, ASMD, SGD, and SGDM without domain boundedness or gradient clipping under heavy-tailed noise.
tags:
  - NeurIPS 2026
  - Optimization & Theory
  - Heavy-Tailed Noise
  - Stochastic Gradient Descent
  - Stochastic Mirror Descent
date: 2026-10-30
content_hash: cb9e76ceebed070f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/in_expectation_convergence_of_stochastic_gradient_methods_under_heavy_tailed_noi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/in_expectation_convergence_of_stochastic_gradient_methods_under_heavy_tailed_noi/) for clean math rendering, diagrams, and cross-venue search.

# In-Expectation Convergence of Stochastic Gradient Methods under Heavy-Tailed Noise

**Conference**: NeurIPS 2026  
**arXiv**: [2606.00520](https://arxiv.org/abs/2606.00520)  
**Area**: Learning Theory  
**Keywords**: heavy-tailed noise, stochastic gradient descent, stochastic mirror descent, in-expectation convergence, nonconvex optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/in_expectation_convergence_of_stochastic_gradient_methods_under_heavy_tailed_noi/](https://en.papernotes.org/NeurIPS2026/learning_theory/in_expectation_convergence_of_stochastic_gradient_methods_under_heavy_tailed_noi/)  

## TL;DR
Addressing the long-standing theoretical dilemma where classical stochastic gradient methods are widely believed to diverge under heavy-tailed noise ($p$-th moment bounded for $p \in (1,2]$), this work introduces a novel three-step analysis framework that establishes optimal in-expectation convergence rates for SMD, ASMD, SGD, and SGDM in both convex and nonconvex settings without algorithmic modifications or domain compactness.

## Background & Motivation
In large-scale machine learning, deep neural network training, and reinforcement learning, stochastic gradient noise frequently exhibits heavy-tailed behaviors where gradient estimates possess only a bounded $p$-th moment for $p \in (1,2]$, severely violating the canonical finite second-moment variance assumption. Historically, a prevailing belief in the optimization community has been that classical stochastic gradient descent (SGD) and related first-order algorithms inevitably fail to converge when $p \in (1,2)$, supported by counterexamples where the second moment of gradient norms diverges along the trajectory. To mitigate this non-convergence, mainstream research has relied heavily on algorithmic safeguards, prominently gradient clipping and gradient normalization. However, these mechanisms alter the algorithm updates, introduce sensitive hyper-parameters, and impose non-negligible computational overheads in calculating gradient norms.

Recent breakthrough investigations have begun to challenge this folklore belief by showing that vanilla SGD can indeed achieve convergence in expectation without algorithmic modifications. Nevertheless, existing convergence guarantees remain constrained by highly restrictive assumptions. In convex regimes, prior analyses heavily mandate compact and bounded optimization domains, require specialized mirror maps with uniform convexity, or implicitly enforce global Lipschitz continuity. In nonconvex domains, existing convergence bounds either demand exotic Hölder smoothness and lower-smoothness conditions, or rely on mini-batching with huge batch sizes, failing to explain why the standard single-sample SGD and Polyak momentum SGD (SGDM) succeed in unconstrained, heavy-tailed environments.

The key insight of this paper is that prior analyses collapsed because taking expectations directly on single-step descent relations encounters infinite second moments before trajectory telescoping can take effect. By reversing this sequence—accumulating the trajectory descent inequalities first and applying a fractional concave power before taking expectations—the explosion of the second moment is naturally bypassed. **The core idea is to develop an elegant three-step analysis paradigm: sum the descent inequalities across the trajectory, raise the sum to the power of $p/2$, and take mathematical expectations with von Bahr-Esseen martingale bounds, thereby establishing optimal in-expectation convergence rates for SMD, ASMD, SGD, and SGDM in both convex and nonconvex optimization without domain boundedness or algorithmic modifications.**

## Method

### Overall Architecture
This work examines stochastic optimization problems of the form $\min_{\boldsymbol{x} \in \mathbb{R}^d} F(\boldsymbol{x})$ under unbiased stochastic gradient estimates $\mathbb{E}_{t-1}[\boldsymbol{g}_t] = \nabla h(\boldsymbol{x}_t)$ satisfying the standard heavy-tailed noise condition $\mathbb{E}_{t-1}[\|\boldsymbol{\xi}_t\|_\star^p] \le \sigma^p$ with tail index $p \in (1,2]$. The analytical framework covers Stochastic Mirror Descent (SMD) and Accelerated Stochastic Mirror Descent (ASMD) for composite convex problems under relative smoothness and Bregman growth conditions, as well as vanilla SGD and Stochastic Gradient Descent with Momentum (SGDM) for smooth nonconvex optimization.

Instead of modifying algorithm dynamics, the entire contribution lies in an elegant, unified proof architecture that resolves the expectation divergence obstacle:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Optimization Setup with Heavy-Tailed Gradients<br/>Finite p-th moment condition p∈(1,2]"] --> B["Trajectory Summation of Descent Inequality<br/>Telescope single-step relations from t=1 to T"]
    B --> C["Concave Power Reduction to Order p<br/>Raise accumulated sum to power p/2"]
    C --> D["Martingale Difference Moment Control<br/>Apply von Bahr-Esseen lemma to cross-terms"]
    D --> E["Unified In-Expectation Convergence Bounds<br/>Derive optimal rates for SMD / ASMD / SGD / SGDM"]
```

### Key Designs

**1. Trajectory Summation of Descent Inequality: Telescoping Before Expectations**

Standard first-order stochastic optimization analyses classically take conditional expectations $\mathbb{E}_{t-1}[\cdot]$ on a per-step descent lemma. Under heavy-tailed noise, this conventional workflow collapses immediately because terms of the form $\eta_t^2 \|\boldsymbol{\xi}_t\|^2$ appear on the right-hand side, whose expectation $\mathbb{E}[\|\boldsymbol{\xi}_t\|^2]$ evaluates to $+\infty$ whenever $p < 2$. The proposed approach completely circumvents this barrier by deferring the expectation step. It algebraically sums the single-step descent relations over $t=1,\dots,T$, exploiting the telescoping summation of distance potentials. For composite SMD under Bregman divergence $\mathrm{D}_\psi$, summing the descent inequalities yields:
$$
\frac{\gamma_{T+1}}{\eta_{T+1}} \mathrm{D}_\psi(\boldsymbol{X}_\star, \boldsymbol{x}_{T+1}) + \sum_{t=1}^T \frac{\gamma_t \Delta_{t+1}}{2} \le \mathrm{D}_\psi(\boldsymbol{X}_\star, \boldsymbol{x}_1) + 2\sum_{t=1}^T \eta_t \gamma_t (M^2 + \|\boldsymbol{\xi}_t\|_\star^2) + \left| \sum_{t=1}^T \gamma_t \langle \boldsymbol{\xi}_t, [\boldsymbol{x}_t]_\star - \boldsymbol{x}_t \rangle \right|
$$
This maintains all trajectory information inside a closed finite-horizon sum before any expectations are computed.

**2. Concave Power Reduction to Order p: Matching Noise Moments via Subadditivity**

To match the degree of the accumulated noise terms with the existing finite $p$-th moment, the entire accumulated inequality is raised to the power of $p/2$. Because $p \in (1,2]$, the exponent satisfies $p/2 \in (1/2, 1]$, making the transformation $u \mapsto u^{p/2}$ strictly concave and subadditive on $[0, \infty)$ (i.e., $(a+b)^{p/2} \le a^{p/2} + b^{p/2}$ for all $a, b \ge 0$). Applying this subadditive expansion directly downscales the quadratic noise summation:
$$
\left( \sum_{t=1}^T \eta_t^2 \|\boldsymbol{\xi}_t\|^2 \right)^{\frac{p}{2}} \le \sum_{t=1}^T \eta_t^p \|\boldsymbol{\xi}_t\|^p
$$
As a result, taking expectations on both sides produces well-defined finite quantities $\mathbb{E}[\|\boldsymbol{\xi}_t\|^p] \le \sigma^p$. Furthermore, this power reduction naturally generates the target convergence criterion $\mathbb{E}[(\textsf{METRIC})^{p/2}] \le (\textsf{RATE})^{p/2}$.

**3. Martingale Difference Moment Control: Eliminating Inner Products via von Bahr-Esseen**

The remaining hurdle in the power-transformed inequality is the martingale cross-term $\sum_{s=1}^t \langle \boldsymbol{\xi}_s, \boldsymbol{y}_s \rangle$, which fluctuates around zero. To resolve this, the author proves a foundational lemma (Lemma 5.1): for any sequence of random vectors $\boldsymbol{y}_s \in \mathcal{F}_{s-1}$, the scalar terms $X_s = \langle \boldsymbol{\xi}_s, \boldsymbol{y}_s \rangle$ form a martingale difference sequence. By combining Hölder's inequality with the von Bahr-Esseen moment inequality for martingales, the expectation is bounded by:
$$
\mathbb{E}\left[ \left| \sum_{s=1}^t \langle \boldsymbol{\xi}_s, \boldsymbol{y}_s \rangle \right|^{\frac{p}{2}} \right] \le \sqrt{ \mathbb{E}\left[ \left| \sum_{s=1}^t X_s \right|^p \right] } \le \sqrt{ 2^{2-p} \sigma^p \sum_{s=1}^t \mathbb{E}[\|\boldsymbol{y}_s\|^p] }
$$
In convex optimization, substituting $\boldsymbol{y}_s = \gamma_s ([\boldsymbol{x}_s]_\star - \boldsymbol{x}_s)$ with the $1$-strong convexity of $\psi$ enables an AM-GM self-bounding argument that absorbs the maximum distance iterate into the left-hand side, entirely removing domain compactness requirements. In nonconvex optimization, setting $\boldsymbol{y}_s = \eta_s \nabla F(\boldsymbol{x}_s)$ and bounding via Cauchy-Schwarz similarly closes the loop.

**4. Decoupling Momentum Trajectories: Auxiliary Sequences for SGDM**

For SGDM $\boldsymbol{x}_{t+1} = \boldsymbol{x}_t - \eta_t \boldsymbol{g}_t + \beta(\boldsymbol{x}_t - \boldsymbol{x}_{t-1})$, the heavy temporal coupling prevents direct application of the telescoping lemma. The author introduces an auxiliary virtual iterate $\boldsymbol{z}_t \triangleq \frac{\boldsymbol{x}_t - \beta \boldsymbol{x}_{t-1}}{1-\beta}$, transforming the momentum recurrence into a clean virtual gradient step $\boldsymbol{z}_{t+1} = \boldsymbol{z}_t - \frac{\eta_t}{1-\beta} \boldsymbol{g}_t$. Expanding the discrepancy $\boldsymbol{z}_t - \boldsymbol{x}_t = -\beta \sum_{s=1}^{t-1} \beta^{t-1-s} \frac{\eta_s}{1-\beta} \boldsymbol{g}_s$ and applying classical $L$-smoothness decomposes the squared gradient norm differences into historical deterministic and stochastic components. Utilizing $\frac{1}{1-\beta^p} \le \frac{1}{1-\beta}$, the geometric convolution is rigorously controlled, yielding the first known in-expectation convergence guarantee for SGDM under heavy tails.

### Loss & Training
The framework prescribes optimal stepsize configurations for different optimization regimes:
- **Convex SMD ($\mu=0$)**: With known $T$, constant stepsize $\eta_t = \frac{1}{2L} \land \frac{\sqrt{\mathrm{D}}}{M\sqrt{T}} \land \frac{\sqrt{\mathrm{D}}}{\sigma T^{1/p}}$; for time-varying deployment, $\eta_t = \frac{1}{2L} \land \frac{\sqrt{\mathrm{D}}}{M\sqrt{t}} \land \frac{\sqrt{\mathrm{D}}}{\sigma t^{1/p}}$. Last-iterate convergence is established via linearly decaying weights $l_t = T-t+1$.
- **Convex SMD with Bregman Growth ($\mu>0$)**: Standard harmonic decay $\eta_t = \frac{4}{\mu(t+8\kappa)}$ with $\kappa = L/\mu$, achieving optimal last-iterate convergence without log factors via a two-stage decaying schedule.
- **Nonconvex SGD & SGDM**: SGD sets $\eta_t = \frac{1}{L} \land \frac{\sqrt{\Delta/L}}{\sigma T^{1/p}}$, while SGDM scales the budget by $(1-\beta)^2 / (2L)$.
- **Unknown Tail Index $p$**: For $p \in (4/3, 2]$, classical schedules $\eta_t \propto 1/\sqrt{T}$ or $\eta_t \propto 1/\sqrt{t}$ guarantee convergence at rate $O(T^{2/p - 3/2})$ without requiring prior knowledge of $p$.

## Key Experimental Results

As a purely mathematical and theoretical contribution, the paper validates its findings via rigorous theoretical bounds, sample complexity derivations, and comparisons against existing literature.

### Main Results: Comprehensive Convergence Comparisons Across Regimes

| Optimization Setting / Algorithm | Derived Convergence Rate ($\textsf{RATE}$) | Prior Best Result (Reference) | Core Limitation Removed / Theoretical Advance |
|---|---|---|---|
| Relatively Smooth Convex (SMD) | $O\left(\frac{L\mathrm{D}}{T} + \frac{M\sqrt{\mathrm{D}}}{\sqrt{T}} + \frac{\sigma\sqrt{\mathrm{D}}}{T^{1-1/p}}\right)$ | $O\left(\frac{1}{T^{1-1/p}}\right)$ (Fatkhullin et al., 2025; Liu, 2025) | Removes compact domain requirements; extends to unconstrained spaces, last-iterate, and general norms |
| Accelerated Convex (ASMD) | $O\left(\frac{L\mathrm{D}}{T^2} + \frac{M\sqrt{\mathrm{D}}}{\sqrt{T}} + \frac{\sigma\sqrt{\mathrm{D}}}{T^{1-1/p}}\right)$ | No heavy-tailed accelerated result ($p=2$ by Lan, 2012) | First acceleration under heavy-tailed noise: accelerates leading deterministic term to $O(1/T^2)$ |
| Bregman Growth Convex (SMD, $\mu>0$) | $O\left(\frac{\mu(1+\kappa)^2\mathrm{D}}{T^2} + \frac{M^2}{\mu T} + \frac{\sigma^2}{\mu T^{2-2/p}}\right)$ | $O\left(\frac{1}{T^{2-2/p}}\right)$ (Fatkhullin et al., 2025) | Extends Euclidean projected SGD to non-Euclidean composite SMD on unbounded domains |
| Upper-Smooth Nonconvex (Vanilla SGD) | $O\left(\frac{L\Delta}{T} + \frac{\sigma^2}{T^{2-2/p}} + \frac{\sigma\sqrt{L\Delta}}{T^{1-1/p}}\right)$ | Mini-batch sample complexity $O\left(\frac{\Delta}{\varepsilon^2} + \left(\frac{\sigma\sqrt{\Delta}}{\varepsilon^2}\right)^{\frac{p}{p-1}}\right)$ (Fatkhullin et al., 2025) | Resolves the open problem for single-sample SGD without gradient batching or lower-smoothness |
| Smooth Nonconvex (Polyak SGDM) | $O\left(\frac{L\Delta}{(1-\beta)T} + \frac{\sigma^2}{T^{2-2/p}} + \frac{\sigma\sqrt{L\Delta}}{(1-\beta)^{1/p-1/2}T^{1-1/p}}\right)$ | Limited to finite variance $p=2$ (Liu et al., 2020) | First ever provable in-expectation convergence guarantee for SGDM under heavy tails |

### Ablation Study: Theoretical Assumptions and Algorithmic Variants

| Configuration / Assumption Variant | Convergence Metric $\mathbb{E}[\textsf{METRIC}]$ | Valid Tail Range $p$ | Structural Dependencies & Characteristics |
|---|---|---|---|
| Base SGD (Upper-Smooth Assumption 4.1) | $\mathbb{E}\left[\left(\frac{1}{T}\sum_{t=1}^T \|\nabla F(\boldsymbol{x}_t)\|^2\right)^{p/2}\right] \le (\textsf{RATE})^{p/2}$ | $p \in (1, 2]$ | Minimal assumption: lower-bounded and upper-smooth objective; fractional expectation |
| Strengthened SGD (with $G$-Lipschitz condition) | $\mathbb{E}\left[\frac{1}{T}\sum_{t=1}^T \|\nabla F(\boldsymbol{x}_t)\|^2\right] \le \textsf{RATE}$ | $p \in (1, 2]$ | Fully eliminates outer $p/2$ power; recovers standard squared gradient norm expectation |
| Unknown Tail Index ($\eta_t \propto 1/\sqrt{T}$) | $\textsf{RATE} = O\left(\frac{\Delta}{\eta\sqrt{T}} + \frac{\sigma^2}{T^{2-2/p}} + \frac{\sigma^2 L\eta}{T^{3/2 - 2/p}}\right)$ | Limited to $p \in (4/3, 2]$ | Fully oblivious to $p$; achieves polynomial convergence whenever $p > 4/3$ |
| ASMD vs. Standard SMD (Acceleration Ablation) | Smoothness term improves from $O(1/T)$ to $O(1/T^2)$ | $p \in (1, 2]$ | Confirms Nesterov momentum accelerates the geometric curvature term despite heavy tails |

### Key Findings
- **Intrinsic Convergence of Vanilla Methods**: Contrary to the common conviction that unmodified SGD diverges under heavy tails without gradient clipping or normalization, standard SGD and SMD naturally possess in-expectation convergence when stepsizes balance descent gain against noise dispersion.
- **Metric Relaxation and Elimination**: The weak convergence metric $\mathbb{E}[(\textsf{METRIC})^{p/2}]$ is an intrinsic mathematical accommodation for unbounded gradients; however, when the objective is also $G$-Lipschitz, Lemma D.1 successfully removes the $p/2$ exponent to restore standard squared gradient norm convergence.
- **Robustness of Momentum**: Polyak momentum introduces a controlled dependency on $(1-\beta)^{-1}$ without destabilizing gradient noise into cascading variance explosions, preserving identical heavy-tail polynomial decay rates.

## Highlights & Insights
- **The Elegant "Sum-Power-Expectation" Paradigm**: Reversing the traditional order of operations—telescoping first, followed by subadditive $p/2$ power scaling and expectation estimation—circumvents the infinite second-moment barrier cleanly.
- **Martingale Treatment via von Bahr-Esseen**: Formulating trajectory cross-terms as martingale difference sequences allows seamless application of the von Bahr-Esseen inequality, eliminating the need for domain compactness.
- **High Transferability**: This proof technique extends naturally to distributed optimization, local SGD, communication compression, and policy gradient methods in reinforcement learning.

## Limitations & Future Work
- **Suboptimal Nonconvex Rate**: For general smooth nonconvex objectives, Jensen's inequality yields $\mathbb{E}[\frac{1}{T}\sum \|\nabla F\|] \le O(T^{-\frac{p-1}{2p}})$, which exhibits a gap to the minimax lower bound $O(T^{-\frac{p-1}{3p-2}})$.
- **Failure on Unknown $p \le 4/3$**: When the tail index $p$ is unknown and lies in the severe heavy-tail regime $p \in (1, 4/3]$, constant schedules $\eta/\sqrt{T}$ do not guarantee convergence; parameter-free adaptive schemes like AdaGrad on unbounded domains warrant exploration.
- **Absence of Empirical Simulations**: The paper is strictly theoretical, without synthetic or empirical validation on modern neural networks or RL environments.

## Related Work & Insights
- **vs. Fatkhullin et al. (2025) [13]**: Fatkhullin et al. restricted convex optimization to projected SGD on compact sets and nonconvex optimization to mini-batch SGD. This work extends convex convergence to unbounded composite SMD and resolves their open question regarding single-sample SGD.
- **vs. Liu (2025) [27]**: Liu achieved similar rates in heavy-tailed online convex optimization, but relied critically on compact domains. The self-bounding martingale technique here eliminates this restriction.
- **vs. Zhang et al. (2020) [60]**: Zhang et al. demonstrated the divergence of gradient norms under heavy tails, motivating clipping and adaptive methods. This paper shows that under the appropriate fractional expectation metric, unmodified SGD converges stably.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Overturns established consensus regarding the necessity of clipping/compactness with an exceptionally elegant three-step proof technique.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Pure theoretical work with complete and rigorous proofs, but lacking empirical numerical simulations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, precise mathematical formulations, and sharp articulation of prior limitations.
- Value: ⭐⭐⭐⭐⭐ Resolves fundamental open questions in first-order stochastic optimization, establishing a foundational analytical tool.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Why Heavy-Tailed Weight Spectra Predict Model Quality](https://en.papernotes.org/NeurIPS2026/learning_theory/why_heavy_tailed_weight_spectra_predict_model_quality/)
- [\[NeurIPS 2026\] On the Convergence of Multicalibration Gradient Boosting](https://en.papernotes.org/NeurIPS2026/learning_theory/on_the_convergence_of_multicalibration_gradient_boosting/)
- [\[NeurIPS 2026\] Do Heavy Tails Help Diffusion? On the Subtle Trade-off Between Initialization and Training](https://en.papernotes.org/NeurIPS2026/learning_theory/do_heavy_tails_help_diffusion_on_the_subtle_trade_off_between_initialization_and/)
- [\[NeurIPS 2026\] EM-NeSy: Expectation Maximization for Neurosymbolic Learning](https://en.papernotes.org/NeurIPS2026/learning_theory/em_nesy_expectation_maximization_for_neurosymbolic_learning/)
- [\[NeurIPS 2026\] Leveraging Data Symmetries to Select an Optimal Subset of Training Data under Label Noise](https://en.papernotes.org/NeurIPS2026/learning_theory/leveraging_data_symmetries_to_select_an_optimal_subset_of_training_data_und/)

</div>

<!-- RELATED:END -->

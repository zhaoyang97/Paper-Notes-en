---
title: >-
  [Paper Note] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients
description: >-
  [ICLR 2027][Optimization & Theory][Generalized Lipschitz Optimization] Introduces (M0, M1)-generalized Lipschitz non-smooth optimization and proves that clipped scalar-stepsize AdamW with exponential decay eliminates the exponential complexity factors unavoidable for SGD and AdaGrad.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Generalized Lipschitz Optimization
  - Clipped AdamW
  - Convergence Complexity
date: 2026-12-19
content_hash: 2d37f0f81c35ad58
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/stochastic_non-smooth_convex_optimization_with_unbounded_gradients/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/stochastic_non-smooth_convex_optimization_with_unbounded_gradients/) for clean math rendering, diagrams, and cross-venue search.

# Stochastic Non-Smooth Convex Optimization with Unbounded Gradients

**Conference**: ICLR 2027  
**arXiv**: [2605.15522](https://arxiv.org/abs/2605.15522)  
**OpenReview**: [https://openreview.net/forum?id=wDgx4gxcxR](https://openreview.net/forum?id=wDgx4gxcxR)  
**Area**: Optimization & Theory  
**Keywords**: Generalized Lipschitz Optimization, Non-Smooth Convex Optimization, Clipped AdamW, Exponential Decay, Lower Complexity Bounds  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/stochastic_non-smooth_convex_optimization_with_unbounded_gradients/](https://en.papernotes.org/ICLR2027/optimization/stochastic_non-smooth_convex_optimization_with_unbounded_gradients/)  

## TL;DR
This paper introduces the class of $(M_0, M_1)$-generalized Lipschitz non-smooth functions whose gradient norms are affinely bounded by the optimality gap, and proves that scalar-stepsize clipped AdamW with exponential decay eliminates the exponential complexity factors unavoidable for SGD and AdaGrad, while extending naturally to generalized Hölder smoothness, quasar-convexity, and diagonal/matrix preconditioners.

## Background & Motivation
Stochastic non-smooth first-order optimization underpins modern deep learning, where architectures routinely rely on non-smooth operations such as ReLU activations and max-pooling. Classical convergence theory for these methods, however, is built almost exclusively on the restrictive assumption of global Lipschitz continuity, i.e., uniformly bounded gradients. This assumption fails even for simple two-layer ReLU training objectives, and it creates a glaring gap between theory and practice: under uniformly bounded gradients, plain SGD and its momentum variants already achieve optimal convergence rates in both convex and non-convex settings, leaving no theoretical explanation for why Adam and AdamW consistently outperform SGD, AdaGrad, and Signum in practice.

Two coupled difficulties block a naive fix once gradients are allowed to grow unboundedly with the optimality gap. First, restricting iterates to a ball $Q_R$ of radius $R$ containing a solution $x^*$ and invoking global Lipschitzness over $Q_R$ inflates the local Lipschitz constant and maximum function gap by an exponential factor $\exp(O[RM_1])$; meanwhile, adaptive stepsizes that eliminate this exponential factor in deterministic optimization—such as normalized gradient descent and Polyak stepsizes—break gradient unbiasedness in the stochastic setting and can diverge even on one-dimensional convex objectives. Second, even modern online-to-batch conversion or primal averaging schemes paired with AdaGrad or simple-averaging AdamW still suffer from an exponentially long initial regime of order $\exp(O[RG_1])$.

Inspired by $(L_0, L_1)$-generalized smoothness, which bounds the second derivative by an affine function of the first derivative, this paper shifts the derivative order down by one to bound the gradient norm by an affine function of the optimality gap, and re-examines AdamW's exponential decay through the lens of online linear optimization conversion. **Core idea: by using a constant mixing parameter to induce exponential decay in clipped scalar-stepsize AdamW, the method exploits local iterate stability over bounded windows together with a two-stage decay schedule to completely remove the $\exp(O[RG_1])$ complexity factor, establishing the first provable exponential separation between AdamW and SGD/AdaGrad in stochastic non-smooth convex optimization.**

## Method

### Overall Architecture
The paper develops a unified theoretical pipeline spanning assumption modeling, online-to-batch algorithm construction, stability-driven exponential-decay analysis, and extensions to broader function classes and preconditioners. It first formalizes $(M_0, M_1)$-generalized Lipschitzness and its stochastic decomposition to capture unbounded gradients without smoothness; next, it couples a weighted outer iterate average with an inner online linear optimization (OLO) solver (such as SOLO-FTRL) to derive clipped AdamW; finally, it replaces simple averaging with constant-parameter exponential decay and a two-stage schedule, proving that local iterate stability eliminates exponential factors and extends to generalized Hölder smooth, quasar-convex, and diagonally/matrix preconditioned settings.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Non-smooth stochastic convex f(x)<br/>solution norm bound ||x*||_2 <= R"] --> B["Generalized Lipschitz Modeling<br/>gradient norm affinely bounded by gap"]
    B --> C["Online-to-Batch & Clipped AdamW<br/>outer convex avg + inner SOLO-FTRL"]
    C -->|simple avg alpha_k = 1/k| D1["Algorithm 1<br/>retains exp(O(RG1)) initial phase"]
    C -->|constant alpha_k = alpha| D2["Exponential Decay & Iterate Stability<br/>Algorithm 2 removes exponential factor"]
    D2 --> E["Two-Stage Schedule & Extensions<br/>linear phase 1 + optimal sublinear phase 2"]
    E --> F["Generalized Hölder / Quasar-Convex<br/>Diagonal & Matrix Precond. (AdamW/LeonW)"]
```

### Key Designs

**1. Generalized Lipschitz Modeling: bounding unbounded gradients affinely by the optimality gap**

Global Lipschitz continuity excludes elementary non-smooth objectives such as $f(x)=\|Ax-b\|_\infty^p$ ($p>1$) and $f(x)=\exp(\|Ax-b\|_\infty)$, whose subgradients grow rapidly away from the optimum. Drawing an exact one-order-lower parallel to $(L_0, L_1)$-smoothness, Assumption 1 defines a locally Lipschitz function as $(M_0, M_1)$-Lipschitz if for all $x \in \mathbb{R}^d$,

$$
\limsup_{u \to 0} \frac{|f(x+u) - f(x)|}{\|u\|_2} \le M_0 + M_1 [f(x) - f^*]
$$

Lemma 1 shows that this condition is equivalent to $|f(x')-f(x)| \le ([M_0/M_1] + f(x) - f^*)(\exp(M_1\|x'-x\|_2)-1)$. Consequently, while $f$ remains globally Lipschitz on the ball $Q_R = \{x : \|x\|_2 \le R\}$, both its effective Lipschitz constant $M$ and maximum function gap $F$ can grow as $\exp(O[RM_1])$. For stochastic optimization, Assumption 2 requires an unbiased gradient oracle $\nabla_\xi f(x) = u_\xi(x) + v_\xi(x)$ where $\mathbb{E}[\|u_\xi(x)\|_2^2] \le G_0^2$ captures additive noise and $\|v_\xi(x)\|_2 \le G_1[f(x)-f^*]$ holds almost surely. Setting $G_1=0$ recovers the classical bounded-second-moment setting, whereas $G_1>0$ enables a tractable analysis of unbounded stochastic gradients.

**2. Online-to-Batch & Clipped AdamW: unifying primal averaging with adaptive FTRL**

Because gradient normalization and Polyak stepsizes lose unbiasedness and can diverge under stochastic noise, the paper turns to a generalized online-to-batch construction. Defining scaled functions $f_k(x) = \pi_k f(\alpha_k x + (1-\alpha_k)x_{k-1})$ with $\pi_k(1-\alpha_k) = \pi_{k-1}$, the outer iterates follow $x_k = (1-\alpha_k)x_{k-1} + \alpha_k z_k$, where $z_k \in Q_R$ are produced by an online linear optimizer facing stochastic gradients $g_k = \nabla_{\xi_k} f_k(z_k)$ and guaranteeing the scale-free regret bound $\text{Reg}_K \le C R \sqrt{\sum_{k=1}^K \|g_k\|_2^2}$ (Assumption 3).

Instantiating the inner learner with SOLO-FTRL yields scalar-stepsize AdamW with unit-ball Euclidean clipping $\text{clip}_2$. Under the default primal-averaging schedule $\alpha_k = 1/k$ (Algorithm 1), gradients and squared norms are simply summed, and Corollary 2 shows that the resulting complexity $\tilde{O}[\exp(O[RG_1])(RG_0/\epsilon) + (RG_0/\epsilon)^2]$ fails to improve over SGD or AdaGrad-Norm. Switching to a constant parameter $\alpha_k = \alpha$ transforms the accumulation into exponential decay (Algorithm 2):

$$
m_k = (1-\alpha)m_{k-1} + \alpha \hat{g}_k, \quad v_k = (1-\alpha)^2 v_{k-1} + \alpha^2 \|\hat{g}_k\|_2^2, \quad x_{k+1} = (1-\alpha)x_k - \alpha R \, \text{clip}_2(m_k / \sqrt{v_k})
$$

Here the $(1-\alpha)x_k$ term directly corresponds to decoupled weight decay, while $\text{clip}_2$ enforces $z_k \in Q_R$. This derivation frames AdamW not as an ad hoc combination of momentum, RMSProp, and weight decay, but as an exponentially weighted online-to-batch conversion driven by scale-free FTRL.

**3. Exponential Decay & Iterate Stability: replacing global bounds with local window control**

The central analytical breakthrough in Lemma 4 explains why exponential decay succeeds where simple averaging fails. Partitioning the iterations into blocks of length $T = \lceil \hat{C}[RG_1]^2 \rceil$ and enforcing $\alpha T R G_1 \le 1$ guarantees that iterates within each block stay close: $\|x_k - x_{k_s}\|_2 \le O[1/G_1]$. Applying Lemma 1 over a single block collapses the exponential factor $\exp(G_1 \|x_k - x_{k_s}\|_2)$ to an $O(1)$ constant, ensuring that function values $f(x_k) - f^*$ remain stable across the window.

Exploiting this stability, Lemma 4 absorbs the gap-dependent regret term into $\frac{1}{2}\sum_{k=1}^K \alpha_k \pi_k \mathbb{E}[f(x_k)-f^*]$ instead of upper-bounding it by the worst-case global gap $F$. As a result, the iteration complexity depends only **logarithmically** on $F$ through $\ln(e + F/\epsilon)$. Since $\ln F = O[RG_1]$, the $\exp(O[RG_1])$ barrier collapses to a polynomial term $[RG_1]^4$. Moreover, exponential decay in $v_k$ makes the effective stepsize $1/\sqrt{v_k}$ non-monotone, allowing the optimizer to forget exponentially large early gradients once iterates leave steep regions—an adaptivity mechanism absent in monotone AdaGrad.

**4. Two-Stage Schedule & Extensions: combining linear warmup with optimal sublinear convergence**

While constant $\alpha$ achieves fast linear convergence down to accuracy $\hat{\epsilon} = O[G_0/G_1]$, Corollary 3 incurs an extra $RG_1$ factor in the high-precision regime $\epsilon < \hat{\epsilon}$. Theorem 7 resolves this with a simple two-stage schedule: for the first $ST$ iterations, $\alpha_k = 1/(TRG_1)$ drives the optimality gap linearly from $F$ down to $O[G_0/G_1]$; thereafter, $\alpha_k$ switches to a smaller constant calibrated to $\epsilon$, matching the optimal sublinear rate $\tilde{O}[(RG_0/\epsilon)^2]$ and yielding total complexity $\tilde{O}[[RG_1]^4 + (RG_0/\epsilon)^2]$ (Corollary 4).

Appendices B, C, and D demonstrate three broad extensions. Under stochastic generalized Hölder smoothness (Assumption 4, interpolating between $(M_0, M_1)$-Lipschitzness at $\nu=0$ and $(L_0, L_1)$-smoothness at $\nu=1$), clipped AdamW is **universal**: its schedule requires no prior knowledge of $\nu$ yet attains $\tilde{O}[[RL_1]^4 + (R^{1+\nu}L_0/\epsilon)^{2/(1+\nu)} + (R\sigma/\epsilon)^2]$. Under $\gamma$-quasar-convexity (Appendix C), evaluating generalized gradients at uniformly random points along segments $[x_{k-1}, x_k]$ removes the convexity requirement with complexity $\tilde{O}[\gamma^{-6}(RG_1)^4 + \gamma^{-2}(RG_0/\epsilon)^2]$. Finally, swapping the inner scalar learner for diagonal or matrix SOLO-FTRL / Leon yields standard diagonally preconditioned clipped AdamW (Algorithm 3, Option I) and clipping-free diagonal/matrix LeonW (Algorithm 3 Option II and Algorithm 4).

## Key Experimental Results

This is a purely theoretical paper without empirical benchmarks or neural-network training curves; its validation consists of matching complexity upper bounds, tight lower bounds, and theoretical ablations across algorithmic variants and function classes.

### Main Results
The table below summarizes the main iteration complexity upper and lower bounds for deterministic $(M_0, M_1)$-Lipschitz (Assumption 1) and stochastic $(G_0, G_1)$-Lipschitz (Assumption 2) convex optimization (omitting universal and logarithmic constants, assuming $RM_1 \ge 1$ and $RG_1 \ge 1$):

| Setting | Algorithm | Theorem / Corollary | Upper Complexity Bound | Lower Bound |
|---------|-----------|---------------------|------------------------|-------------|
| Deterministic | GD (constant stepsize) | Corollary 1 | $\exp(O[RM_1])\cdot [RM_0/\epsilon] + [RM_0/\epsilon]^2$ | — |
| Deterministic | Normalized GD / Polyak GD | Theorem 2 | $[RM_1]^2 + [RM_0/\epsilon]^2$ | — |
| Stochastic | SGD (constant stepsize) | Theorems 3 & 8 | $\exp(O[RG_1])\cdot [RG_0/\epsilon] + [RG_0/\epsilon]^2$ | $\Omega[\exp(\Omega[RG_1])\cdot RG_0/\epsilon]$ |
| Stochastic | AdaGrad-Norm | Theorems 4 & 9 | $\exp(O[RG_1])\cdot [RG_0/\epsilon] + [RG_0/\epsilon]^2$ | $\Omega[\exp(\Omega[RG_1])]$ |
| Stochastic | Clipped AdamW (two-stage) | Corollary 4 | $\tilde{O}[[RG_1]^4 + [RG_0/\epsilon]^2]$ | Exponential separation over SGD/AdaGrad |

### Ablation Study
The table below isolates the theoretical impact of averaging schemes, $\alpha_k$ scheduling, and extensions to broader problem classes within the same online-to-batch framework:

| Variant / Extension | Theorem / Corollary | Key Design Difference | Iteration Complexity | Note |
|---------------------|---------------------|-----------------------|----------------------|------|
| Clipped AdamW (Alg. 1) | Corollary 2 | Simple averaging $\alpha_k = 1/k$ | $\tilde{O}[\exp(O[RG_1])\cdot [RG_0/\epsilon] + [RG_0/\epsilon]^2]$ | No exponential decay; matches SGD/AdaGrad |
| Clipped AdamW (Alg. 2, 1-stage) | Corollary 3 | Constant $\alpha_k = \alpha$ (exp. decay) | $\tilde{O}[[RG_1]^4 + [RG_1]^3(RG_0/\epsilon) + RG_1(RG_0/\epsilon)^2]$ | Removes exp. factor, extra $RG_1$ at small $\epsilon$ |
| Clipped AdamW (two-stage) | Corollary 4 | Piecewise-constant $\alpha_k$ | $\tilde{O}[[RG_1]^4 + [RG_0/\epsilon]^2]$ | Linear phase 1 + optimal sublinear phase 2 |
| Generalized Hölder Smooth ($\nu \in [0,1]$) | Corollary 5 | Universal schedule without knowing $\nu$ | $\tilde{O}[[RL_1]^4 + (R^{1+\nu}L_0/\epsilon)^{\frac{2}{1+\nu}} + (R\sigma/\epsilon)^2]$ | Unifies $(M_0,M_1)$-Lipschitz & $(L_0,L_1)$-smooth |
| $\gamma$-Quasar-Convex Non-Smooth | Corollary 6 | Random segment generalized gradients | $\tilde{O}[\gamma^{-6}[RG_1]^4 + \gamma^{-2}[RG_0/\epsilon]^2]$ | Relaxes convexity without exponential factors |

### Key Findings
- **Exponential decay is the decisive factor**: Comparing Algorithm 1 (Corollary 2) and Algorithm 2 (Corollaries 3–4) shows that under the exact same SOLO-FTRL inner learner, replacing simple accumulation with exponential decay reduces dependence on $RG_1$ from $\exp(O[RG_1])$ to polynomial $[RG_1]^4$.
- **Exponential lower bounds for SGD and AdaGrad are unavoidable**: Theorems 8 and 9 in Appendix A construct one-dimensional piecewise-exponential convex counterexamples proving that $\exp(\Omega[RG_1])$ is intrinsic to both constant-stepsize SGD and AdaGrad-Norm, establishing that clipped AdamW's advantage is genuine rather than an artifact of loose upper-bound analysis.
- **Two-stage scheduling removes the high-precision penalty**: A single constant $\alpha$ pays an extra $RG_1$ factor once $\epsilon < O[G_0/G_1]$, whereas switching $\alpha_k$ after $ST$ steps preserves logarithmic dependence on the initial gap $F$ while recovering the optimal $\tilde{O}[(RG_0/\epsilon)^2]$ asymptotic rate.

## Highlights & Insights
- **Reframing AdamW through iterate stability**: Prior explanations of Adam either invoke EMA moment estimation or draw an RMSProp–AdaGrad analogy, neither of which proves a speed advantage over AdaGrad. This work shows that AdamW's exponential decay operates by enforcing local iterate stability and enabling non-monotone forgetting of early gradient spikes.
- **First provable complexity advantage for advanced averaging over Polyak–Ruppert averaging**: Primal averaging, online-to-batch conversion, and schedule-free schemes previously lacked theoretical guarantees outperforming classical iterate averaging. Theorem 7 provides the first strict separation, turning an exponential warmup into a polynomial one under unbounded gradients.
- **Clean bridge from smooth to non-smooth universality**: Stepping down one derivative order from $(L_0, L_1)$-smoothness to $(M_0, M_1)$-Lipschitzness—and interpolating both via generalized Hölder smoothness—yields a single universal algorithm that adapts automatically across smoothness regimes without knowing the Hölder exponent $\nu$.

## Limitations & Future Work
- **Idealized noise and parameter-knowledge assumptions**: Assumption 2 requires the gap-dependent component $v_\xi(x)$ to satisfy an almost-sure bound $\|v_\xi(x)\|_2 \le G_1[f(x)-f^*]$, which is stronger than bounding only the root second moment. Moreover, the theoretical schedules require prior knowledge of $R$, $G_1$, and (for the two-stage schedule) the target precision $\epsilon$.
- **Absence of empirical validation and deferred matrix proofs**: The paper includes no synthetic or deep-learning experiments comparing clipped AdamW against SGD and AdaGrad, and the unified convergence proofs for diagonally and matrix-preconditioned AdamW/LeonW in Appendix D are deferred to a future version.
- **Tightness of the polynomial dependence**: Clipped AdamW achieves $\tilde{O}[[RG_1]^4]$ in the first phase compared to $[RM_1]^2$ for deterministic normalized/Polyak GD; determining whether $[RG_1]^4$ is tight in the stochastic regime and designing parameter-free schedules that remove knowledge of $R, G_1, \epsilon$ remain open questions.

## Related Work & Insights
- **vs $(L_0, L_1)$-Generalized Smooth Optimization (Zhang et al., 2019; Gorbunov et al., 2024; Li et al., 2023a/b)**: Prior generalized-smoothness analyses relax global gradient Lipschitzness to explain clipping and Adam, but assume differentiability (often twice) and do not show Adam beating SGD in general non-convex settings. This paper moves to the non-smooth $(M_0, M_1)$-Lipschitz regime and uses global convex/quasar-convex guarantees with logarithmic dependence on $F$ to prove an exponential separation.
- **vs Classical Non-Smooth Stochastic Convex Optimization (Nemirovski et al., 2009; Duchi et al., 2011; Streeter & McMahan, 2010)**: Under uniformly bounded gradients, SGD and AdaGrad-Norm share identical optimal rates. By relaxing bounded gradients and supplying matching exponential lower bounds for both methods, this paper explains why classical optimality theory misses AdamW's empirical edge.
- **vs Online-to-Non-Convex Conversion & Adam-as-FTRL (Cutkosky et al., 2023; Ahn et al., 2024; Ahn & Cutkosky, 2024)**: While sharing the online-learning conversion viewpoint, non-convex analyses yield stationarity bounds that scale linearly with the initial function gap $f(x_0)-f^*$, which explodes exponentially under Lemma 1. Leveraging convex and quasar-convex geometry reduces that dependence to logarithmic.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces the insightful $(M_0, M_1)$-generalized Lipschitz class and establishes the first provable exponential complexity separation of clipped AdamW over SGD and AdaGrad in stochastic non-smooth convex optimization.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Strong theoretical completeness with matching lower bounds and multiple extensions (generalized Hölder, quasar-convex, preconditioners), though lacking numerical experiments and full matrix-preconditioning proofs.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation and clean logical progression from deterministic methods to stochastic lower bounds, exponential decay, and two-stage scheduling.
- Value: ⭐⭐⭐⭐⭐ Delivers a landmark theoretical explanation for why AdamW's exponential decay and non-monotone stepsizes outperform SGD and AdaGrad under unbounded gradients.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Stochastic Momentum Methods for Non-smooth Non-Convex Finite-Sum Coupled Compositional Optimization](../../NeurIPS2025/optimization/stochastic_momentum_methods_for_non-smooth_non-convex_finite-sum_coupled_composi.md)
- [\[ICLR 2027\] Lower Bounds for Randomized Linear-Oracle Optimization over Strongly Convex Sets](lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets.md)
- [\[ICLR 2027\] A Single-Loop, Constant-Batch First-Order Penalty Method for Stochastic Bilevel Optimization](a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o.md)
- [\[ICLR 2027\] LatentFlow: A General Framework for Conditioning Stochastic Processes](latentflow_a_general_framework_for_conditioning_stochastic_processes.md)
- [\[ICLR 2027\] ENCORE: Exact Non-equilibrium COntrol with Replica Exchange for Diffusion Generation](encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat.md)

</div>

<!-- RELATED:END -->

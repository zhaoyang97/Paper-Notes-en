---
title: >-
  [Paper Note] Beyond Pessimism: Offline Learning in KL-regularized Games
description: >-
  [NeurIPS 2026][others][Offline Game Learning] First pessimism-free offline learning framework for KL-regularized zero-sum games, achieving fast O(1/n) rate under unilateral coverage.
tags:
  - NeurIPS 2026
  - others
  - Offline Game Learning
  - KL Regularization
  - Zero-Sum Games
  - Self-Play Optimization
date: 2026-10-29
content_hash: 32ce47a5705b1b78
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/beyond_pessimism_offline_learning_in_kl_regularized_games/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/beyond_pessimism_offline_learning_in_kl_regularized_games/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Pessimism: Offline Learning in KL-regularized Games

**Conference**: NeurIPS 2026  
**arXiv**: [2604.06738](https://arxiv.org/abs/2604.06738)  
**Paper**: [https://arxiv.org/abs/2604.06738](https://arxiv.org/abs/2604.06738)  
**Area**: Learning Theory  
**Keywords**: Offline Game Learning, KL Regularization, Zero-Sum Games, Pessimism-Free Algorithm, Fast Rate  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/beyond_pessimism_offline_learning_in_kl_regularized_games/](https://en.papernotes.org/NeurIPS2026/learning_theory/beyond_pessimism_offline_learning_in_kl_regularized_games/)  

## TL;DR
This paper breaks away from the conventional reliance on pessimistic value estimation in offline game learning by exploiting the smoothness of KL-regularized best responses and the skew-symmetry of zero-sum game operators, establishing the first pessimism-free offline learning framework that improves sample complexity from $\widetilde{\mathcal{O}}(1/\sqrt{n})$ to a fast $\widetilde{\mathcal{O}}(1/n)$ rate under unilateral coverage alongside an efficient self-play algorithm with last-iterate convergence guarantees.

## Background & Motivation
Offline reinforcement learning (RL) aims to learn high-performing decision-making policies from a fixed batch of historical trajectories without active interaction with the underlying environment, thereby avoiding the substantial costs and safety risks of online trial-and-error in domains like healthcare, finance, and autonomous driving. However, the foundational bottleneck in offline learning is distribution shift: target policies being optimized often induce state-action distributions that deviate markedly from the behavior policy that gathered the data, generating severe extrapolation errors and value overestimation on poorly covered actions. To mitigate this failure mode, almost all existing algorithms in single-agent offline RL and offline game learning are anchored in the principle of pessimism—penalizing values of unsupported state-action tuples via pointwise uncertainty bonuses or worst-case optimization over confidence sets. While theoretically sound, such pessimistic designs introduce heavy algorithmic overhead, requiring delicate hyperparameter tuning and the solution of auxiliary optimization sub-problems.

In multi-agent and game-theoretic domains, distribution shift becomes even more intricate: learning must contend with strategic distribution shift triggered by unilateral deviations of individual players. This setting provides the theoretical backbone for modern Large Language Model (LLM) alignment, notably in Nash Learning from Human Feedback (NLHF), where language models are aligned by optimizing pairwise preferences under explicit KL divergence constraints against a pre-trained reference model—a structure formalizing a two-player KL-regularized zero-sum game. Prior theoretical guarantees for offline KL-regularized games (e.g., Ye et al., 2024) adhered strictly to the pessimistic lower-confidence-bound paradigm developed for Markov games, yielding only slow $\widetilde{\mathcal{O}}(1/\sqrt{n})$ sample complexity bounds. This leaves open a fundamental theoretical question: in KL-regularized games endowed with strong convexity and smooth geometry, is pessimism truly indispensable?

This paper addresses this question by uncovering the profound geometric structure introduced by the KL divergence: KL regularization endows the best-response mapping with global Lipschitz smoothness, while the payoff interaction operator of two-player zero-sum games possesses intrinsic skew-symmetry. **The core idea is to discard explicit pessimism and conservative value bounds entirely, computing the saddle point directly on the empirical game induced by a standard least-squares payoff estimator; by harnessing the logit smoothness of KL best responses and the exact cancellation of second-order terms via operator skew-symmetry, the duality gap is bounded strictly by the squared unilateral estimation error, achieving the first pessimism-free fast $\widetilde{\mathcal{O}}(1/n)$ offline game learning rate under unilateral coverage.**

## Method

### Overall Architecture
The framework comprises a minimax statistical estimation procedure (Algorithm 1) and a computationally efficient self-play policy optimization scheme (Algorithm 2). Given an offline dataset of contextual pairwise interactions $\mathcal{D} = \{(x_i, a_{i,1}, a_{i,2}, p_i)\}_{i=1}^n$, a reference policy $\pi_{\text{ref}}$, a regularization parameter $\eta$, and a realizable payoff function class $\mathcal{G}$, the workflow first computes an empirical least-squares estimator $\widehat{g}$. Statistically, the framework studies the unique Nash equilibrium $\widehat{\pi}$ of the regularized zero-sum game induced by $\widehat{g}$. Computationally, to circumvent the prohibitive burden of directly solving the contextual minimax saddle point, the framework develops an iterative self-play mirror descent-ascent algorithm that alternately updates both players' policies under fixed $\widehat{g}$, provably delivering a last-iterate policy pair $(\pi_1^{(T)}, \pi_2^{(T)})$ with sharp non-asymptotic bounds.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Offline Preference Dataset 𝒟 & Reference Policy πref"] --> B["Least-Squares Payoff Estimation<br/>ĝ = argmin Σ (g(x,a₁,a₂) - p)²"]
    B --> C["Empirical KL-Regularized Game Construction<br/>Objective J(ĝ, π₁, π₂) & Operator Formulation"]
    C --> D["Skew-Symmetric Stability Analysis<br/>ΔM skew-symmetry eliminates quadratic terms"]
    D --> E["Two-Player Self-Play Policy Optimization<br/>Coupled mirror descent updates for π₁⁽ᵗ⁺¹⁾, π₂⁽ᵗ⁺¹⁾"]
    E --> F["Output Last Iterates (π₁⁽ᵀ⁾, π₂⁽ᵀ⁾)<br/>Pessimism-free Õ(1/n) statistical + O(1/√T) optimization error"]
```

### Key Designs

**1. Least-Squares Empirical Payoff Estimation and Pessimism-Free Saddle Point Computation: Eliminating Conservative Bonuses**

Traditional offline game methods penalize empirical payoffs by subtracting pointwise uncertainty bonuses or searching over constrained version spaces to guard against out-of-distribution evaluation, which inherently introduces a root-mean-square confidence radius of order $\mathcal{O}(1/\sqrt{n})$. In stark contrast, this work discards all conservative adjustments and computes a direct least-squares estimator $\widehat{g}$ by minimizing the unregularized empirical squared loss:
$$\widehat{g} \in \arg\min_{g \in \mathcal{G}} \sum_{i=1}^n \left( g(x_i, a_{i,1}, a_{i,2}) - p_i \right)^2$$
Assuming realizability ($g^\star \in \mathcal{G}$), the algorithm directly defines the empirical Nash equilibrium policy pair $\widehat{\pi} = (\widehat{\pi}_1, \widehat{\pi}_2)$ on $\widehat{g}$ as:
$$\widehat{\pi} \in \arg\max_{\pi_1 \in \Pi} \arg\min_{\pi_2 \in \Pi} J(\widehat{g}, \pi_1, \pi_2)$$
where the KL-regularized game objective is:
$$J(g, \pi_1, \pi_2) := \mathbb{E}_{x \sim \rho} \mathbb{E}_{\substack{a_1 \sim \pi_1(\cdot|x)\\ a_2 \sim \pi_2(\cdot|x)}} \left[ g(x, a_1, a_2) - \eta^{-1} \log \frac{\pi_1(a_1|x)}{\pi_{\text{ref}}(a_1|x)} + \eta^{-1} \log \frac{\pi_2(a_2|x)}{\pi_{\text{ref}}(a_2|x)} \right]$$
This unadorned formulation eliminates algorithmic hyperparameters associated with confidence bonuses and removes the need for complex constrained minimax sub-routines.

**2. Skew-Symmetric Operator Cancellation and Equilibrium Stability: Localizing Errors to Unilateral Deviations**

Unconstrained offline estimators typically fail because the learned strategy $\widehat{\pi}$ can visit state-action regions poorly supported by the data distribution, triggering unbounded extrapolation errors. This work circumvents this fundamental challenge by uncovering the operator-level stability of KL-regularized zero-sum games. At context $x$, the game is expressed as a monotone variational operator $F_{g,x}(\pi_x) := M_{g,x}\pi_x + \eta^{-1}\nabla \text{Reg}(\pi_x)$, where the payoff matrix operator $M_{g,x} := \begin{pmatrix} 0 & -G_g(x) \\ G_g(x)^\top & 0 \end{pmatrix}$ is skew-symmetric ($v^\top M_{g,x} v = 0$ for any vector $v$).
Because the KL regularizer is $\frac{1}{2\eta}$-strongly convex in the joint $\ell_1$ geometry, the operator $F_{g,x}$ is strongly monotone:
$$\frac{1}{2\eta} \|\widehat{\pi}_x - \pi^\star_x\|_1^2 \leq \left\langle F_{g^\star, x}(\widehat{\pi}_x) - F_{g^\star, x}(\pi^\star_x), \widehat{\pi}_x - \pi^\star_x \right\rangle = \left\langle (M_{g^\star, x} - M_{\widehat{g}, x}) \widehat{\pi}_x, \widehat{\pi}_x - \pi^\star_x \right\rangle$$
Letting $\Delta M_x := M_{g^\star, x} - M_{\widehat{g}, x}$ and expanding $\widehat{\pi}_x = \pi^\star_x + (\widehat{\pi}_x - \pi^\star_x)$, the quadratic deviation term vanishes identically due to skew-symmetry: $\langle \Delta M_x (\widehat{\pi}_x - \pi^\star_x), \widehat{\pi}_x - \pi^\star_x \rangle = 0$. The inner product collapses to:
$$\frac{1}{2\eta} \|\widehat{\pi}_x - \pi^\star_x\|_1^2 \leq \langle \Delta M_x \pi^\star_x, \widehat{\pi}_x - \pi^\star_x \rangle \leq \|\Delta M_x \pi^\star_x\|_\infty \|\widehat{\pi}_x - \pi^\star_x\|_1$$
Dividing by $\|\widehat{\pi}_x - \pi^\star_x\|_1$ yields the key stability guarantee $\|\widehat{\pi}_x - \pi^\star_x\|_1 \leq 2\eta \mathcal{E}(x)$, where $\mathcal{E}(x)$ denotes the unilateral estimation error evaluated solely against the Nash policy $\pi^\star$. This establishes that the policy distance is tightly controlled without requiring uniform data coverage over arbitrary policies.

**3. Logit Smoothness and Unilateral Concentrability: Establishing Fast $\widetilde{\mathcal{O}}(1/n)$ Rates**

The suboptimality of $\widehat{\pi}$ decomposes into best-response suboptimality terms $\text{Gap}_1$ and $\text{Gap}_2$. The authors show that KL-regularized best responses admit closed-form Softmax representations whose logits differ by quantities bounded by the opponent's policy deviation. By the 1-smoothness of the log-sum-exp function under the $\ell_\infty$-norm, the KL divergence between two Softmax distributions satisfies:
$$\text{KL}(\text{Softmax}(z) \,\|\, \text{Softmax}(z')) \leq \frac{1}{2} \|z - z'\|_\infty^2$$
Substituting this geometric property into the duality gap bound yields $\text{Gap}_1 + \text{Gap}_2 \leq (2\eta + 10\eta^3) \mathbb{E}_{x \sim \rho}[\mathcal{E}(x)^2]$. Applying the unilateral concentrability assumption with constant $C_{\text{uni}}$:
$$\sup_{\pi_i} \mathbb{E}_{(x, a_1, a_2) \sim \rho \times \pi_i \times \pi_{-i}^\star} \left[ D_\mathcal{G}^2((x, a_1, a_2); \pi_b) \right] \leq C_{\text{uni}}$$
together with fast Bernstein-type generalization bounds for least-squares regression on finite class $\mathcal{G}$, the squared error on offline data decays as $\mathcal{O}\left(\frac{\log(|\mathcal{G}|/\delta)}{n}\right)$, establishing the fast rate:
$$\text{DualGap}(\widehat{\pi}) \leq \mathcal{O}\left( \frac{(\eta + \eta^3) C_{\text{uni}} \log(|\mathcal{G}|/\delta)}{n} \right)$$

**4. Offline Self-Play Policy Optimization with Bounded Log-Density Ratios: Efficient Last-Iterate Convergence**

To resolve the computational bottleneck of solving the empirical game exactly, Algorithm 2 introduces an iterative self-play mirror descent-ascent scheme. At iteration $t$, players evaluate expected payoff vectors $\widehat{f}_1^{(t)}(x, a) = \mathbb{E}_{a_2 \sim \pi_2^{(t)}}[\widehat{g}(x, a, a_2)]$ and update policies via entropic mirror descent:
$$\pi_1^{(t+1)}(a|x) \propto \pi_1^{(t)}(a|x)^{1 - \alpha_t \eta^{-1}} \exp\left( \alpha_t \widehat{f}_1^{(t)}(x, a) \right) \pi_{\text{ref}}(a|x)^{\alpha_t \eta^{-1}}$$
The paper proves that as long as $\alpha_t \leq \eta$, all policy iterates and the target empirical equilibrium remain in a bounded log-density ratio class: $\sup_{x, a} |\log(\pi_i^{(t)}(a|x)/\pi_{\text{ref}}(a|x))| \leq 2\eta$. This bounded property implies that the duality gap is globally 3-Lipschitz with respect to policy deviations in $\ell_1$. With the decaying step size $\alpha_t = \frac{2\eta}{t+2}$, the context-averaged KL divergence contracts at rate $\frac{16\eta^2}{T+1}$, ensuring that the last iterate $\pi^{(T)}$ achieves a combined duality gap bound with a vanishing $\mathcal{O}(\eta/\sqrt{T})$ optimization error.

## Key Experimental Results

This paper is a foundational theoretical contribution providing rigorous non-asymptotic upper bounds. The theoretical rates, complexity comparisons, and component sensitivities are summarized below.

### Main Results

| Methodology | Algorithmic Mechanism | Pessimistic Penalty | Required Coverage | Sample Complexity (Duality Gap) | Optimization Guarantee |
|---|---|---|---|---|---|
| Pessimistic Offline Games (Ye et al., 2024) | Lower Confidence Bound (LCB / Version Space) | Pointwise / ellipsoidal uncertainty bonuses | Unilateral Concentrability $C_{\text{uni}}$ | $\widetilde{\mathcal{O}}\left(\sqrt{\frac{C_{\text{uni}}}{n}}\right)$ (Slow rate) | Constrained minimax optimization |
| Standard Pessimism-Free Single-Agent RL | Empirical Risk Minimization (ERM) | None | Uniform State-Action Coverage | $\mathcal{O}(1/n)$ (Requires strong coverage) | Policy Iteration / Q-learning |
| **Ours: Minimax Estimator (Alg. 1)** | **Empirical Nash Equilibrium** | **None (Zero pessimism, no bonuses)** | **Unilateral Concentrability $C_{\text{uni}}$** | **$\mathcal{O}\left(\frac{(\eta + \eta^3) C_{\text{uni}} \log(\|\mathcal{G}\|/\delta)}{n}\right)$ (Fast rate)** | Direct empirical saddle point |
| **Ours: Offline Self-Play (Alg. 2)** | **Coupled Mirror Descent-Ascent** | **None** | **Unilateral Concentrability $C_{\text{uni}}$** | **$\mathcal{O}\left(\frac{\eta}{\sqrt{T+1}} + \frac{(\eta + \eta^3) C_{\text{uni}} \log(\|\mathcal{G}\|/\delta)}{n}\right)$** | **Last-Iterate Convergence** |

### Ablation Study

| Theoretical Component | Core Mathematical Role | Consequence if Removed or Relaxed | Underlying Mechanism |
|---|---|---|---|
| **Skew-Symmetric Cancellation $\langle \Delta M_x (\widehat{\pi}_x - \pi^\star_x), \widehat{\pi}_x - \pi^\star_x \rangle = 0$** | Annihilates quadratic cross-deviation error | Requires global policy coverage instead of unilateral coverage | Without skew-symmetry, cross-terms do not vanish, forcing the reintroduction of conservative pessimism |
| **Softmax 1-Smoothness (Lemma 2)** | Log-sum-exp Hessian bounded by $\ell_\infty$ norm | Duality gap cannot be bounded by squared unilateral error | Guarantees $\text{KL} \leq \frac{1}{2}\|z-z'\|_\infty^2$, providing the essential quadratic bridge to fast rates |
| **Log-Density Ratio Boundedness (Lemma 5)** | Enforces iterate oscillation $\leq 2\eta$ | Duality gap loses Lipschitz continuity, leading to ill-conditioned gradients | Removes the need for artificial minimum action probability lower bounds on the reference policy |
| **Decaying Learning Rate $\alpha_t = \frac{2\eta}{t+2}$** | Balances first-order contraction and second-order noise | Iterates fail to converge to equilibrium, stalling at limit cycles | Reconciles contraction step with variance accumulation, securing $\mathcal{O}(1/\sqrt{T})$ last-iterate convergence |

### Key Findings
- **Fast Rates Without Pessimism**: For years, offline policy evaluation and multi-agent game learning were deemed fundamentally reliant on pessimistic penalization to survive distribution shift. This work overturns that premise by showing that KL regularization endows the game manifold with strong convexity and smoothness, improving the statistical rate from $\widetilde{\mathcal{O}}(1/\sqrt{n})$ to a fast $\widetilde{\mathcal{O}}(1/n)$ rate without pessimism.
- **Regularization Factor Trade-off**: The regularization parameter enters the sample complexity bound as $\eta + \eta^3$. As $\eta \to 0$ (strong regularization), policies are tightly anchored to $\pi_{\text{ref}}$ and the duality gap vanishes; as $\eta$ increases (weak regularization), the cubic term inflates, reflecting the higher data quality required to approximate unregularized zero-sum games.
- **Sufficiency of Unilateral Concentrability**: The analysis demonstrates that unilateral concentrability is strictly sufficient for fast rates even without pessimistic design, refuting the intuition that unpenalized estimators require uniform coverage.

## Highlights & Insights
- **Skew-Symmetric Quadratic Annihilation**: Exploiting the skew-symmetry of the payoff matrix operator $\Delta M_x$ allows the quadratic inner product of estimation errors and policy deviations to vanish identically. This elegant algebraic cancellation projects policy errors directly onto the unilateral deviation manifold anchored at the true Nash equilibrium.
- **End-to-End Last-Iterate Convergence**: Traditional game-theoretic learning algorithms typically offer average-iterate guarantees, which are impractical for deploying LLMs due to the cost of checkpoint averaging. By proving the log-density ratio boundedness and resulting Lipschitz continuity of the duality gap, this work establishes direct last-iterate bounds for self-play optimization.
- **Theoretical Foundation for Practical RLHF Simplicity**: In applied preference alignment (such as NLHF and DPO variants), practitioners frequently discard pessimistic bonus terms due to tuning complexity. This work provides rigorous mathematical justification for this empirical simplification, showing that unpenalized empirical optimization is not merely heuristic but statistically optimal.

## Limitations & Future Work
- **Reliance on Zero-Sum Skew-Symmetry**: The key error cancellation depends intrinsically on the skew-symmetric structure of zero-sum games. In general-sum or multi-player games, this symmetry breaks down, leaving the design of pessimism-free algorithms an open challenge.
- **Realizability Assumption**: The derivation assumes zero approximation error for the payoff class ($g^\star \in \mathcal{G}$), leaving model misspecification and approximation errors under deep neural function approximators unmodeled.
- **Expectation Computation Overhead**: The self-play updates assume exact context-wise integration over opponent strategies; scaling this to continuous action spaces will require incorporating stochastic mini-batch gradient noise analysis.

## Related Work & Insights
- **vs Ye et al. [2024] (Online/Offline Iterative RLHF & KL Games)**: Ye et al. adopted the standard pessimistic value estimation framework, relying on lower confidence bounds over version spaces to achieve $\widetilde{\mathcal{O}}(1/\sqrt{n})$ rates; this paper circumvents pessimism entirely and accelerates the rate to $\widetilde{\mathcal{O}}(1/n)$.
- **vs Cui & Du [2022b] (Solvability of Offline Markov Games)**: Cui & Du proved that unilateral coverage is necessary for offline zero-sum games and proposed pessimistic algorithms; this work reveals that with KL regularization, unilateral coverage suffices for fast rates without pessimism.
- **vs Munos et al. [2024] (Nash Learning from Human Feedback)**: Munos et al. introduced KL-regularized zero-sum games to LLM alignment in the online interactive regime; this work resolves the corresponding offline learning setting with fixed datasets.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Overturns the entrenched belief that offline game learning necessitates pessimism, introducing an exceptionally elegant skew-symmetric analysis.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous and complete theoretical derivations with tight non-asymptotic bounds, though empirical numerical experiments are not included.
- Writing Quality: ⭐⭐⭐⭐⭐ Impeccable logical structure, precise mathematical notation, and compelling geometric intuition.
- Value: ⭐⭐⭐⭐⭐ Provides profound theoretical grounding and algorithmic simplification for offline preference alignment and multi-agent reinforcement learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Towards a Sharp Analysis of Offline Policy Learning for f-Divergence-Regularized Contextual Bandits](../../ICLR2026/learning_theory/towards_a_sharp_analysis_of_offline_policy_learning_for_f-divergence-regularized.md)
- [\[NeurIPS 2026\] Beyond Kemeny Medians: Consensus Ranking Distributions - Definition, Properties and Statistical Learning](https://en.papernotes.org/NeurIPS2026/learning_theory/beyond_kemeny_medians_consensus_ranking_distributions_definition_properties_and/)
- [\[NeurIPS 2026\] Autoregressive Learning in Joint KL: Sharp Oracle Bounds and Lower Bounds](https://en.papernotes.org/NeurIPS2026/learning_theory/autoregressive_learning_in_joint_kl_sharp_oracle_bounds_and_lower_bounds/)
- [\[NeurIPS 2026\] Beyond Worst-Case Coreset Bounds for k-Clustering via Determinantal Sampling](https://en.papernotes.org/NeurIPS2026/learning_theory/beyond_worst_case_coreset_bounds_for_k_clustering_via_determinantal_sampling/)
- [\[NeurIPS 2026\] Mean Testing under Truncation beyond Gaussian](https://en.papernotes.org/NeurIPS2026/learning_theory/mean_testing_under_truncation_beyond_gaussian/)

</div>

<!-- RELATED:END -->

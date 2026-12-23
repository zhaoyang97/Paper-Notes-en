---
title: >-
  [Paper Note] Bellman-Centric Learning: Near-Optimal Regret for Linear Bandits with Memory
description: >-
  [ICLR 2027][Learning Theory][Linear Bandits with Memory] RSM-LinUCB and RSM-GLMUCB combine optimistic bandit estimation, discounted Bellman planning, and determinant-triggered rare switching to decouple memory length from the horizon with near-optimal regret bounds.
tags:
  - ICLR 2027
  - Learning Theory
  - Linear Bandits with Memory
  - Endogenous Nonstationarity
  - Bellman Planning
  - Minimax Regret
date: 2026-12-19
content_hash: 5e8e11fa0a9a8f71
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory/) for clean math rendering, diagrams, and cross-venue search.

# Bellman-Centric Learning: Near-Optimal Regret for Linear Bandits with Memory

**Conference**: ICLR 2027  
**arXiv**: [2610.05659](https://arxiv.org/abs/2610.05659)  
**OpenReview**: [https://openreview.net/forum?id=dxNgY9vhAt](https://openreview.net/forum?id=dxNgY9vhAt)  
**Area**: Learning Theory  
**Keywords**: linear bandits with memory, endogenous nonstationarity, Bellman planning, rare switching, minimax regret bounds  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory/](https://en.papernotes.org/ICLR2027/learning_theory/bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory/)  

## TL;DR
For linear and generalized linear bandits where recent actions reshape rewards via a known matrix-valued memory map, this paper proposes RSM-LinUCB and RSM-GLMUCB—combining optimistic reward estimation, discounted Bellman planning, and determinant-doubling rare switching—to decouple memory length $M$ from the $\sqrt{T}$ statistical term into an additive $\widetilde{O}(dRS(M+1)+\sigma d\sqrt{T})$ bound with a matching minimax lower bound.

## Background & Motivation
In sequential decision-making systems such as KV-cache refreshing for LLM serving, model or adapter routing, user fatigue in recommendation, and reference-price dynamic pricing, the environment does not drift exogenously; instead, the learner's own recent actions directly reshape subsequent rewards, creating endogenous nonstationarity. Linear bandits with memory (LBM) formalize this phenomenon by letting the preceding $M$ actions form a memory state that transforms a fixed unknown reward parameter $\theta^\star$ through a known matrix map $A(s_t)$. Prior methods—such as OFUL-memory (Clerici et al.) and its improved analysis plus GLBM-SCB (Ann et al.)—partition the horizon into predetermined fixed-length episodes, commit to an entire action sequence at the start of each episode, and spend the first $M$ rounds clearing the inherited memory. This batching paradigm leaves the best known regret bound at $\widetilde{O}(RS\sqrt{dMT} + \sigma\max\{1,S\}\sqrt{d\max\{d,R^2\}T})$, coupling memory length $M$ multiplicatively with the horizon $T$ inside $\sqrt{MT}$, inflating the leading statistical term with extra polynomial factors in $R$ and $S$, and leaving open whether such coupling is fundamental since no minimax lower bound existed.

The underlying tension lies between statistical adaptivity and memory inertia. Updating the policy frequently incorporates fresh feedback faster, yet every switch inherits an unfavorable memory state left by the previous policy and pays another transient penalty; stretching fixed episodes to amortize transients slows down learning and locks $M$ and $T$ together. Moreover, neither pure bandit nor pure RL perspectives suffice on their own: myopic bandit algorithms ignore how current actions steer future memory states and can suffer linear regret, whereas off-the-shelf tabular RL algorithms such as UCRL2 ignore the shared reward parameter $\theta^\star$ and incur regret scaling exponentially in $M$ as $n^{M+1/2}$.

This paper leverages the hybrid structure of LBM: the most recent $M$ actions define a state with known, deterministic transitions as in RL, while rewards across all states share a single unknown parameter as in linear bandits. **Core idea: build optimistic immediate rewards from linear or generalized linear confidence sets, solve a discounted Bellman equation over memory states for non-myopic planning, and trigger replanning only when the information-matrix determinant doubles—keeping switches to $\widetilde{O}(d)$ and separating the finite-memory boundary cost cleanly from the $\sqrt{T}$ statistical estimation error.**

## Method

### Overall Architecture
The paper develops a unified Bellman-centric framework comprising RSM-LinUCB for linear rewards (LBM) and RSM-GLMUCB for canonical exponential-family rewards (GLBM). Both algorithms run in adaptive episodes: at the start of each episode, the learner freezes its parameter estimate and confidence set, forms an optimistic immediate reward function over memory states and actions, and solves an infinite-horizon discounted Bellman equation over the deterministic memory transitions to fix a non-myopic policy. Within the episode, each round performs a single-step greedy action selection while continuously accumulating observations into the information matrix; a new episode and replanning step are triggered only when the matrix determinant doubles relative to the episode start.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current memory state s_t<br/>and observation history"] --> B["Frozen Optimistic Reward Estimation<br/>Ridge / nested MLE confidence set"]
    B --> C["Bellman Planning over Memory States<br/>Solve discounted value J_k(s)"]
    C --> D["Greedy single-step action a_t<br/>Observe y_t and transition to s_{t+1}"]
    D --> E["Update information matrix V_t (and H_t)"]
    E -->|determinant < 2x, keep policy| D
    E -->|determinant >= 2x, rare switch| B
```

### Key Designs

**1. Frozen Optimistic Reward Estimation: sharing parameters via effective features while controlling confidence growth**

In LBM, the expected reward $\langle a_t, A(s_t)\theta^\star\rangle$ can be rewritten using the known effective feature $\phi(s,a)=A(s)^\top a$, allowing all memory states to share one unknown parameter $\theta^\star$ rather than estimating per-state tables. At the start $\tau_k$ of episode $k$, RSM-LinUCB freezes the ridge estimate $\overline{\theta}_k$ and information matrix $\overline{V}_k$, and constructs an optimistic reward clipped to the valid reward range $[-RS, RS]$:

$$
u_k(s,a) = \Pi_{[-RS,RS]}\!\left(\phi(s,a)^\top \overline{\theta}_k + \overline{\beta}_k \|\phi(s,a)\|_{\overline{V}_k^{-1}}\right)
$$

Freezing the estimator inside an episode is statistically inexpensive: as long as the determinant has not doubled, the frozen confidence width is at most a constant factor $\sqrt{2}$ larger than the continuously updated one, while guaranteeing a stationary reward objective for planning throughout the episode.

**2. Bellman Planning over Memory States: replacing fixed-batch sequence search with discounted value iteration**

Instead of committing to a fixed-length open-loop action block and wasting $M$ steps to flush prior memory, the algorithm treats the last $M$ actions $s_t=(a_{t-M},\dots,a_{t-1})$ as a deterministic MDP state and defines the optimal discounted value $J_k(s)=\sup \sum_{j=0}^\infty \gamma^j u_k(\bar{s}_j,\bar{a}_j)$ with $\gamma=1-1/T$. At each round within episode $k$, action selection reduces to a single-step Bellman maximization:

$$
a_t \in \arg\max_{a\in\mathcal{A}} \left\{ u_k(s_t, a) + \gamma J_k(f(s_t, a)) \right\}
$$

This rule accounts for both immediate optimistic payoff and the long-term value of the next memory state $f(s_t,a)$. Crucially, applying the same length-$M$ action sequence from any two initial memory states makes them coincide after $M$ steps, which yields a finite-memory value-span bound $\operatorname{span}(J_q)\le 2RSM$ for any bounded reward function. Combining this span bound with Bellman optimality and optimism produces a clean Bellman-centric regret decomposition: total regret splits into at most $2RSM$ boundary cost per episode plus the cumulative per-round optimistic estimation error along the trajectory. For computing $J_k$, small discrete state spaces use discounted Howard policy iteration (Appendix C.1 proves $\lceil 2T\log T\rceil$ iterations preserve the same regret order), continuous action sets use projected gradient ascent over periodic sequences, and structured cache problems approximate the ellipsoidal bonus via Gaussian directions or polyhedral vertices to solve exact tree-knapsack DP or sorting in polynomial time—adding only an $\widetilde{O}(\sqrt{d})$ factor to the statistical term while preserving the additive memory cost.

**3. Determinant-Triggered Rare Switching: capping policy updates at logarithmic count to decouple $M$ and $T$**

Fixed-batching methods suffer $\sqrt{MT}$ coupling because the number of episodes grows polynomially with $T$, repeatedly paying memory-flush transients. RSM-LinUCB instead updates the information matrix $V_t = V_{t-1}+\phi(s_t,a_t)\phi(s_t,a_t)^\top$ at every round, but launches a new episode and replans only when $\det(V_t)\ge 2\det(\overline{V}_k)$.

This adaptive determinant-doubling rule restricts the total number of episodes $K$ to $O(d\log(1+TR^2/(\lambda d)))$. Plugging this bound into the Bellman regret decomposition collapses the sum of all episode-boundary memory transients to $2(K+2)RSM = \widetilde{O}(dRSM)$, completely free of $\sqrt{T}$. Paired with regularization $\lambda \le d\sigma^2/S^2$, the statistical estimation term tightens to $\widetilde{O}(\sigma d\sqrt{T})$, stripping away the extra polynomial dependence on $R$ and $S$ present in prior bounds.

**4. Dual-Matrix Rare Switching for Generalized Linear Rewards (RSM-GLMUCB): preserving separation under nonlinear curvature**

Under canonical exponential-family rewards with mean $\mu(\phi(s,a)^\top\theta^\star)$, the local link slope $\mu'$ depends on the unknown parameter, making ridge confidence ellipsoids invalid. RSM-GLMUCB replaces ridge regression with constrained maximum likelihood estimation and intersects each new likelihood-ratio confidence set with the previous one ($\mathcal{C}_k \subseteq \mathcal{C}_{k-1}$) so uncertainty never grows across episodes, then applies the same discounted Bellman planner to $u_k(s,a)=\max_{\theta\in\mathcal{C}_k}\mu(\phi(s,a)^\top\theta)$.

To handle parameter-dependent curvature without a brittle warm-up phase, RSM-GLMUCB tracks two information matrices: an unweighted matrix $V_t$ accumulating all played features, and a slope-weighted matrix $H_t$ that weights $\phi(s_t,a_t)\phi(s_t,a_t)^\top$ by $\mu'(\phi(s_t,a_t)^\top\overline{\theta}_k)$ only when the confidence prediction width satisfies $\rho\omega_k(\phi(s_t,a_t))\le 1$ (zero weight otherwise). Replanning triggers whenever either $\det(V_t)$ or $\det(H_t)$ doubles. This eliminates the separate warm-up stage of GLBM-SCB—which can incur linear regret if feature coverage fails to trigger termination—while retaining the additive memory term $\widetilde{O}(d(M+1)\Delta_\mu)$, optimal statistical term $\widetilde{O}(d\sqrt{vU_\mu T})$, and a curvature term $\widetilde{O}(d^2\kappa v\rho^2\Delta_\mu)$ free of $M$ and $T$.

### Loss & Training
This work focuses on online sequential decision-making rather than offline neural training. For LBM, estimation uses regularized ridge regression with $0<\lambda\le d\sigma^2/S^2$, confidence radius $\overline{\beta}_k=\sqrt{\lambda}S+\sigma\sqrt{2\log(1/\delta)+d\log(1+\tau_k R^2/(\lambda d))}$, and discount factor $\gamma=1-1/T$. For GLBM, each episode solves constrained MLE over $\|\theta\|_2\le S$ by minimizing the scaled negative log-likelihood $\mathcal{L}_{\tau_k-1}(\theta)=\sum_{j=1}^{\tau_k-1}[b(\phi(s_j,a_j)^\top\theta)-y_j\phi(s_j,a_j)^\top\theta]$, forms nested confidence sets with likelihood-ratio threshold $vc_T(\delta)$, and sets regularizers $\lambda_1\le\kappa vd/S^2$ and $\lambda_2\le vd/S^2$.

## Key Experimental Results

### Main Results
The paper's core contributions are theoretical minimax regret guarantees, supported by numerical evaluations on synthetic LBM benchmarks and two semi-synthetic LLM caching tasks (regret trajectories appear in Figures 1 and 2; summary reductions and theoretical bounds are reported in the main text and Appendix C).

| Setting / Benchmark | Metric | Ours | Prev. SOTA / Baselines | Gain |
|---|---|---|---|---|
| LBM Regret Bounds | High-prob. upper vs. lower bound | $\widetilde{O}(dRSM + \sigma d\sqrt{T})$ (matches $\widetilde{\Omega}$ lower bound) | $\widetilde{O}(RS\sqrt{dMT} + \sigma\max\{1,S\}\sqrt{d\max\{d,R^2\}T})$ (improved OFUL-memory) | Decouples $M$ from $\sqrt{T}$; removes $R, S$ from $\sqrt{T}$ term |
| GLBM Regret Bounds | High-prob. upper vs. lower bound | $\widetilde{O}(dM\Delta_\mu + \sigma d\sqrt{T} + d^2\kappa v\rho^2\Delta_\mu)$ | $\widetilde{O}(\tau_w + \Delta_\mu\sqrt{MT} + C_\mu\sigma d\sqrt{T} + \Gamma_\mu d^2\kappa v\rho^2\Delta_\mu)$ (GLBM-SCB) | Removes warm-up $\tau_w$ and $\sqrt{MT}$; removes $M, T$ from curvature term |
| Synthetic Switching-Delay LBM ($d=10, T=10^6$) | Cumulative pseudo-regret | RSM-LinUCB | OFUL (orig./refined), GLBM-SCB, Myopic LinUCB | At least 61% lower regret |
| Synthetic Additive-Memory LBM (continuous, $T=10^6$) | Cumulative pseudo-regret | RSM-LinUCB (periodic PGD planner) | Same four baselines | ~52.7% lower than best baseline |
| KV Cache Refresh (Mooncake, $K=855, d=864, T=10^5$) | Cumulative pseudo-regret | RSM-LinUCB (tree-knapsack DP) | OFUL (orig./refined), GLBM-SCB, Myopic LinUCB | At least 20% lower regret |
| Semantic Cache Refresh (vCache/SemBenchmark, $K=64, T=10^6$) | Cumulative pseudo-regret | RSM-GLMUCB (vertex outer approx. + sorting) | GLBM-SCB, GLB-OMD | At least 46% lower regret |

### Ablation Study
Rather than component-removal ablations, the paper validates its theoretical scaling laws through parameter sweeps and planner comparisons across Section 6 and Appendix C:

| Config / Sweep Dimension | Range Tested | Empirical Finding & Theoretical Alignment |
|---|---|---|
| Switching-delay synthetic sweep over $M$ | $M\in\{100, 200, \dots, 1000\}$ | RSM-LinUCB achieves the lowest regret across all $M$ with mild additive growth, whereas batching baselines degrade sharply under $\sqrt{MT}$ coupling |
| Synthetic sweeps over $R, S$ | $R, S\in\{10, 20, \dots, 100\}$ | RSM-LinUCB scales much more gracefully with $R$ and $S$, confirming that the leading $\sqrt{T}$ estimation term is free of polynomial $R, S$ factors |
| Non-myopic vs. myopic control | Myopic LinUCB comparison | Ignoring future memory transitions causes severe or linear regret on both switching-delay and cache-refresh tasks |
| KV-cache retention window sweep | $M\in\{30, 60, 90, 120, 150, 180\}$ | RSM-LinUCB maintains the lowest mean regret across all windows; regret grows more slowly at larger $M$ as longer retention keeps high-value prefixes resident |
| Semantic-cache retention window sweep | $M\in\{10, 20, 24, 30, 40, 50\}$ | Under exponential service durations with reciprocal link $\mu(z)=1/(1-z)$, RSM-GLMUCB outperforms GLBM-SCB and GLB-OMD at every tested $M$ |

### Key Findings
- The cost of memory length $M$ is intrinsically additive rather than multiplicatively coupled with $\sqrt{T}$: matching upper and lower bounds establish $\Theta(dRS(M+1))$ as the unavoidable exploration cost of reaching informative action histories, independent of the $\sigma d\sqrt{T}$ statistical rate.
- Adaptive determinant-triggered switching decisively outperforms fixed-length batching: when switching actions incurs $M$ zero-reward rounds before feedback resumes, RSM-LinUCB cuts cumulative regret by at least 61%.
- Structured approximate planners—periodic projected gradient ascent for continuous additive memory, tree-knapsack DP for prefix KV caching ($d=864$), and polyhedral sorting for semantic caching ($d=65$)—make Bellman-centric planning practical at scale while preserving the additive memory separation.

## Highlights & Insights
- **Hybrid learn-like-bandits, plan-like-RL formulation**: Recognizing that LBM has known deterministic transitions and a shared linear/GLM reward parameter allows combining linear-bandit confidence sets with RL Bellman planning, avoiding both myopic linear regret and tabular RL's $n^M$ curse of dimensionality.
- **Sharp finite-memory value-span lemma**: Because any two initial memory states become identical after the same $M$ actions, $\operatorname{span}(J_q)\le 2RSM$ holds for any bounded reward; multiplying this per-episode boundary cost by the $O(d\log T)$ episodes from determinant doubling immediately breaks the prior $\sqrt{MT}$ barrier.
- **Intuitive minimax lower-bound construction**: Requiring the learner to repeat a coordinate direction $M$ times before observing nonzero reward cleanly shows why identifying the rewarding coordinate among $d$ candidates costs $\Omega(dM)$ rounds of $RS$-scale regret, matching the upper bound up to logarithmic factors.
- **System-grounded LLM caching models**: Casting Mooncake KV-cache soft-pin TTL as an LBM and vCache semantic-cache uninterrupted service duration as a reciprocal-link GLBM—using only aggregate reuse statistics rather than per-request logs—offers a reusable blueprint for online memory management in serving systems.

## Limitations & Future Work
- **Open gap in the GLBM curvature term**: Theorem 5.1 incurs an additive curvature cost $\widetilde{O}(d^2\kappa v\rho^2\Delta_\mu)$ governed by the worst-case inverse link slope $\kappa$, whereas Theorem 5.2 does not establish whether this term is minimax-necessary.
- **Computational cost of exact Bellman planning**: Over unstructured large memory state spaces $\mathcal{S}=\mathcal{A}^M$, exact discounted Howard policy iteration is intractable; practical deployment relies on domain-specific approximate planners (tree DP, sorting, or periodic gradient ascent, the latter lacking global optimality guarantees).
- **Known deterministic fixed-length memory assumption**: The analysis assumes both memory length $M$ and matrix map $A(\cdot)$ are known a priori with deterministic transitions; real caching or recommendation systems often involve stochastic evictions (e.g., LRU/LFU), bursty arrivals, or unknown decay horizons.
- **Limited tabular numerical reporting**: Empirical results are mainly shown via regret plots and minimum percentage reductions rather than exact numeric tables across $M, R, S$, limiting direct numerical reuse.

## Related Work & Insights
- **vs OFUL-memory (Clerici et al. 2023; Ann et al. 2026)**: Those methods divide the horizon into fixed-length episodes, commit to an open-loop cycle, and flush inherited memory over $M$ rounds, yielding $T^{3/4}$ or $\sqrt{dMT}$ coupling plus extra $R, S$ factors in the statistical term; RSM-LinUCB replaces fixed batching with discounted Bellman planning and determinant-doubling switches to achieve additive $\widetilde{O}(dRSM)$ memory cost under arbitrary bounded matrix maps $A(\cdot)$.
- **vs GLBM-SCB (Ann et al. 2026)**: GLBM-SCB relies on a separate warm-up phase whose regret $\tau_w$ can become linear in $T$ under poor feature coverage, and couples $M$ and $T$ in both memory and curvature terms; RSM-GLMUCB removes the warm-up phase via nested MLE confidence sets and dual-matrix rare switching while decoupling $M$ and $T$ from both memory and curvature terms.
- **vs Tabular RL (e.g., UCRL2, Jaksch et al. 2010)**: Treating $M$-step histories as generic MDP states incurs exponential $n^{M+1/2}\sqrt{T}$ regret; exploiting the shared parameter $\theta^\star$ and known deterministic transitions eliminates dependence on the action set size $n$.
- **vs Exogenous Nonstationary Bandits (sliding-window / discounted / change-point methods)**: Exogenous methods discard past data to track environment drift independent of the learner; this paper targets endogenous action-induced nonstationarity, retaining all observations to estimate the stationary underlying parameter $\theta^\star$ while planning over evolving memory states.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves a core open problem in linear and generalized linear bandits with memory by uniting bandit estimation, Bellman planning, and rare switching to achieve near-optimal additive memory regret with matching lower bounds.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Validates scaling across switching-delay and additive-memory synthetic benchmarks plus Mooncake KV-cache and vCache semantic-cache workloads, though exact numerical tables and planner ablations are sparse.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, clean progression from the finite-memory value-span lemma to the Bellman regret decomposition, and thorough appendix details for both theory and system experiments.
- Value: ⭐⭐⭐⭐⭐ Establishes the minimax-optimal regret order for bandits with memory and provides a principled, structurally accelerable framework for LLM cache control and endogenous online decision-making.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity](bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity.md)
- [\[ICLR 2027\] Optimal VC Dimension of Contrastive Learning With Margin](optimal_vc_dimension_of_contrastive_learning_with_margin.md)
- [\[ICML 2025\] Near Optimal Best Arm Identification for Clustered Bandits](../../ICML2025/learning_theory/near_optimal_best_arm_identification_for_clustered_bandits.md)
- [\[ICLR 2027\] Arbitrary-Accuracy Neural Approximation with Optimal Neuron Count and Optimal Bit Complexity](arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi.md)
- [\[ICLR 2026\] A Near-Optimal Best-of-Both-Worlds Algorithm for Federated Bandits](../../ICLR2026/learning_theory/a_near-optimal_best-of-both-worlds_algorithm_for_federated_bandits.md)

</div>

<!-- RELATED:END -->

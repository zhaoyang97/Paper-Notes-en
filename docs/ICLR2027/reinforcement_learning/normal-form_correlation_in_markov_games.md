---
title: >-
  [Paper Note] Normal-Form Correlation in Markov Games
description: >-
  [ICLR 2027][Reinforcement Learning][Markov Games] Establishes the first FPTAS for normal-form correlated equilibria in finite-horizon Markov games with fixed players via constant-expectation CE backward induction, plus matching PPAD-hardness lower bounds.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Markov Games
  - Normal-Form Correlated Equilibrium
  - Constant-Expectation Correlated Equilibrium
date: 2026-12-19
content_hash: 488c5aacac09e4f1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/normal-form_correlation_in_markov_games/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/normal-form_correlation_in_markov_games/) for clean math rendering, diagrams, and cross-venue search.

# Normal-Form Correlation in Markov Games

**Conference**: ICLR 2027  
**arXiv**: [2610.03621](https://arxiv.org/abs/2610.03621)  
**OpenReview**: [https://openreview.net/forum?id=Vt5LnRPZlE](https://openreview.net/forum?id=Vt5LnRPZlE)  
**Area**: Reinforcement Learning  
**Keywords**: Markov games, normal-form correlated equilibrium, constant-expectation correlated equilibrium, backward induction, PPAD-completeness  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/normal-form_correlation_in_markov_games/](https://en.papernotes.org/ICLR2027/reinforcement_learning/normal-form_correlation_in_markov_games/)  

## TL;DR
This paper gives the first fully polynomial-time approximation scheme (FPTAS) for computing an $\epsilon$-normal-form correlated equilibrium (NFCE) in finite-horizon Markov games with a fixed number of players $n$, running in time $S(AH/\epsilon)^{O(n)}\mathsf{poly}(L)$, and complements it with $\mathsf{PPAD}$-hardness results under state-independent recommendations for many-player games or exponentially small precision.

## Background & Motivation
Correlated equilibrium (CE), introduced by Aumann (1974), is defined by a linear feasibility system and can be computed in polynomial time not only in explicit normal-form games but also in certain multi-player games of polynomial type (Papadimitriou & Roughgarden, 2008). In dynamic settings with rich contingency plans, however, each player's pure strategy space grows exponentially in the number of states. While recent work on Markov (stochastic) games has produced efficient algorithms for learning and computing correlated equilibria (e.g., Song et al., 2022; Jin et al., 2024; Cai et al., 2024), those results target relaxations weaker than the normal-form correlated equilibrium (NFCE), such as extensive-form correlated equilibria (EFCE) where recommendations are revealed only upon reaching a state. In an NFCE, a mediator samples a complete policy profile beforehand and privately reveals each player's full policy prior to execution, allowing players to condition arbitrary history-dependent deviations even on recommendations at unreached states. This matches deployment scenarios like pre-trip autonomous vehicle routing where a coordinator issues complete policies before departure without staying online, yet the existence of efficient NFCE algorithms beyond normal-form games has remained open since Papadimitriou & Roughgarden (2008).

The central obstacle is that the most natural dynamic programming tool—backward induction—breaks down for NFCEs. Standard backward induction solves a local CE at each continuation state and passes its average expected payoff back as the continuation value. Because an NFCE exposes the entire policy upfront, the specific recommendation at a future state reveals a conditional continuation payoff that can differ sharply from the local average. In a two-stage example where Player 1 chooses between exiting for $5/4$ or entering a "Bach or Stravinsky" stage game with diagonal payoffs $(2,1)$ and $(1,2)$, mixing equally on the diagonal is a valid local CE with average payoff $3/2 > 5/4$, so backward induction recommends entering. Yet whenever Player 1 sees the future recommendation $\mathsf{S}$ (yielding payoff $1$), it profitably deviates at stage 1 to exit for $5/4$, violating NFCE obedience.

The paper resolves this failure by enforcing an information-hiding refinement on every stage game so that observing future recommendations no longer leaks whether the continuation value is high or low. **Core idea: replace standard CEs inside backward induction with constant-expectation correlated equilibria—where each player's conditional expected obedience payoff is independent of the recommended action—and sample local recommendations independently across states, reducing each player's conditional deviation problem to a standard MDP and yielding an $S(AH/\epsilon)^{O(n)}\mathsf{poly}(L)$ FPTAS for $\epsilon$-conditional NFCE; conversely, a two-way reduction under state-independent recommendations proves that constant-expectation CEs are necessary and establishes matching $\mathsf{PPAD}$-hardness bounds via polymatrix and rank-2 bimatrix games.**

## Method

### Overall Architecture
The paper studies fully observable $n$-player finite-horizon Markov games with horizon $H$, total state count $S=\sum_{t=1}^H |\mathcal{S}_t|$, at most $A$ actions per player per state, and stage rewards normalized to $[0,1/H]$. On the algorithmic side, the procedure nests two loops: an outer backward-induction pass over stages $t=H,H-1,\dots,1$ and states $s \in \mathcal{S}_t$ builds an auxiliary normal-form stage game $g_{i,t,s}$ using the next stage's constant-expectation value benchmarks $\ell_{i,t+1}(s')$; an inner solver enumerates candidate benchmark vectors $\boldsymbol{\ell}$ on a discrete grid $G_\eta^n$ and solves a linear feasibility program to obtain a local approximate constant-expectation CE $\mu_{t,s}$. The output distribution $\rho$ over pure Markov policy profiles is represented succinctly by $(\mu_{t,s})$ and sampled independently across states. On the lower-bound side, the paper builds a reverse reduction from constant-expectation CE in general normal-form games to state-independent NFCE in two-stage Markov games, and then reduces polymatrix and rank-2 bimatrix Nash equilibrium problems to constant-expectation CE to prove $\mathsf{PPAD}$-hardness.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Finite-Horizon n-Player Markov Game<br/>S states, horizon H, accuracy ε"] --> B["Grid Search & Linear Feasibility Program<br/>Enumerate ℓ ∈ G_η^n for approx. constant-expectation CE"]
    B --> C["Constant-Expectation Backward Induction & Independent Sampling<br/>Propagate ℓ_i,t(s) from t=H to 1; sample μ_t,s independently"]
    C -->|Opponents independent given π_i| D["Induced Conditional MDP & Bellman Deviation Bound<br/>Any history-dependent deviation gain ≤ Hη = ε"]
    D --> E["Output ε-Conditional NFCE ρ<br/>Runtime S(AH/ε)^O(n) poly(L)"]
    E -.->|Reverse reduction & equilibrium collapse| F["Two-Way Reduction & PPAD-Hardness<br/>Polymatrix (const. ε) & Rank-2 Bimatrix (exp. small ε)"]
```

### Key Designs

**1. Grid Search & Linear Feasibility Program: computing constant-expectation CEs efficiently for fixed players**

In a one-shot normal-form game $\mathcal{G}$, a distribution $\mu \in \Delta(\mathcal{A})$ is an $(\epsilon,\delta)$-constant-expectation CE if it is a $\delta$-CE and for every player $i \in [n]$ there exists $v_i \in \mathbb{R}$ such that the probability-weighted absolute deviation of conditional obedience payoffs from $v_i$ is at most $\epsilon$:

$$\sum_{a_i \in \operatorname{supp}(p_i^\mu)} p_i^\mu(a_i) \left| \mathbb{E}_{\boldsymbol{a}\sim\mu}[u_i(\boldsymbol{a}) \mid a_i] - v_i \right| \le \epsilon$$

Enforcing exact constant expectation directly introduces bilinear constraints between $v_i$ and $\mu$. However, any Nash equilibrium product distribution trivially satisfies exact constant expectation because every supported action is a best response with identical expected payoff, guaranteeing existence. Discretizing $[0,1]$ into the grid $G_\epsilon = \{k\epsilon : k=0,\dots,\lfloor 1/\epsilon \rfloor\}$, the algorithm enumerates all candidate lower-bound vectors $\boldsymbol{\ell} = (\ell_i)_{i=1}^n \in G_\epsilon^n$ and solves the linear feasibility program:

$$\mu \in \operatorname{CE}(\mathcal{G}), \qquad \ell_i p_i^\mu(a_i) \le w_i^\mu(a_i) \le (\ell_i + \epsilon) p_i^\mu(a_i) \quad \forall i \in [n],\; a_i \in \mathcal{A}_i$$

where $p_i^\mu(a_i)$ is the marginal probability and $w_i^\mu(a_i) = \sum_{\boldsymbol{a}_{-i}} \mu(a_i,\boldsymbol{a}_{-i}) u_i(a_i,\boldsymbol{a}_{-i})$. Once $\boldsymbol{\ell}$ is fixed, all constraints are linear in $\mu$, and any feasible solution satisfies exact CE obedience together with the stronger per-action bound $\ell_i \le \mathbb{E}_\mu[u_i(\boldsymbol{a}) \mid a_i] \le \ell_i + \epsilon$. With fixed $n$, there are $(1/\epsilon)^{O(n)}$ grid points and each LP is solved in time polynomial in $A^n(L+\log(1/\epsilon))$, yielding an $(A/\epsilon)^{O(n)}\mathsf{poly}(L)$ FPTAS (Proposition 4.3).

**2. Constant-Expectation Backward Induction & Independent Sampling: repairing continuation-value leakage**

To fix backward induction for NFCEs, Algorithm 1 sets per-stage tolerance $\eta = \epsilon / H$, initializes terminal benchmarks $\ell_{i,H+1}(s)=0$, and iterates backward from $t=H$ to $1$. At each state $(t,s)$, it defines the auxiliary stage game payoff $g_{i,t,s}(\boldsymbol{a}) = r_{i,t}(s,\boldsymbol{a}) + \sum_{s'} \mathbb{P}_t(s' \mid s,\boldsymbol{a}) \ell_{i,t+1}(s')$ and invokes the grid-LP solver to obtain a local constant-expectation CE $\mu_{t,s}$ and benchmarks $\ell_{i,t}(s)$ satisfying $\ell_{i,t}(s) \le \mathbb{E}_{\mu_{t,s}}[g_{i,t,s}(\boldsymbol{a}) \mid a_i] \le \ell_{i,t}(s)+\eta$ for every supported $a_i$. Under Assumption 3.2 ($r_{i,t} \in [0,1/H]$), induction ensures every auxiliary payoff remains within $[0,(H-t+1)/H] \subseteq [0,1]$ without rescaling.

After processing all states, the mediator constructs a pure Markov policy profile $\boldsymbol{\pi}$ by sampling $\boldsymbol{a}_{t,s} \sim \mu_{t,s}$ **independently** across every $(t,s) \in \mathcal{S}$ and setting $\pi_{i,t}(s) = a_{i,t,s}$. Besides giving a compact representation of $\rho$ via $S$ local distributions, state-wise independence prevents cross-state information leakage: conditioning on player $i$'s entire policy $\boldsymbol{\pi}_i$ leaves the opponents' recommendations independent across states, with local conditional law $\nu_{i,t,s}^{\boldsymbol{\pi}_i}(\boldsymbol{a}_{-i}) = \mu_{t,s}(\pi_{i,t}(s),\boldsymbol{a}_{-i}) / \mu_{i,t,s}(\pi_{i,t}(s))$ depending only on $\pi_{i,t}(s)$.

**3. Induced Conditional MDP & Bellman Deviation Bound: bounding arbitrary history-dependent deviations**

Proving $\epsilon$-conditional NFCE requires ruling out even randomized, history-dependent deviations conditioned on $\boldsymbol{\pi}_i$. By cross-state independence (Lemma 5.2 and Corollary 5.3), the opponents' conditional distribution at any reachable history ending at $(t,s)$ remains $\nu_{i,t,s}^{\boldsymbol{\pi}_i}$. Consequently, player $i$'s deviation problem is payoff-equivalent to a single-agent MDP $\mathcal{M}_i(\boldsymbol{\pi}_i)$ whose expected rewards and transitions are induced by $\nu_{i,t,s}^{\boldsymbol{\pi}_i}$ (Lemma 5.4), so an optimal deviation can be chosen deterministic and Markovian.

Within $\mathcal{M}_i(\boldsymbol{\pi}_i)$, constant expectation and local CE obedience sandwich the obedience value $V_{i,t}^{\boldsymbol{\pi}_i}(s)$ and optimal deviation value $V_{i,t}^{*,\boldsymbol{\pi}_i}(s)$. Backward induction shows $V_{i,t}^{\boldsymbol{\pi}_i}(s) \ge \ell_{i,t}(s)$ from the lower constant-expectation bound, while local CE obedience combined with the upper constant-expectation bound implies $\mathbb{E}_{\nu_{i,t,s}^{\boldsymbol{\pi}_i}}[g_{i,t,s}(a_i',\boldsymbol{a}_{-i})] \le \ell_{i,t}(s)+\eta$ for every action $a_i'$, giving $V_{i,t}^{*,\boldsymbol{\pi}_i}(s) \le \ell_{i,t}(s) + (H-t+1)\eta$ (Lemma 5.6). Evaluating at $t=1$ immediately yields $\mathbb{E}_{s_1\sim\lambda}[V_{i,1}^{*,\boldsymbol{\pi}_i}(s_1) - V_{i,1}^{\boldsymbol{\pi}_i}(s_1)] \le H\eta = \epsilon$ (Theorem 5.7).

**4. Two-Way Reduction & PPAD-Hardness: computational equivalence of constant-expectation CE and state-independent NFCE**

The authors prove that both the exponential dependence on $n$ and the polynomial dependence on $1/\epsilon$ are inherent under state-independent recommendations. First, Theorem 6.11 reduces computing a constant-expectation CE of any $n$-player normal-form game $\mathcal{G}$ to computing a state-independent $\epsilon$-NFCE of an $(n+1)$-player, $H=2$, $S=n+1$ Markov game: at stage 1, a uniformly random player $i \in [n]$ plays matching pennies against an extra "tester" (player $n+1$); tails ends the game, while heads transitions to stage 2 where the $n$ players play $\mathcal{G}$. Under state-independent recommendations, any variation in conditional continuation payoffs in $\mathcal{G}$ lets player $i$ selectively switch between heads and tails at stage 1 based on its stage-2 recommendation, forcing the stage-2 distribution to be a $(16n\epsilon, 16\epsilon)$-constant-expectation CE of $\mathcal{G}$.

Second, the paper proves $\mathsf{PPAD}$-hardness for constant-expectation CE via two equilibrium-collapse reductions. In succinct multi-player games (Theorem 6.6), starting from a degree-3 binary-action polymatrix game $\mathcal{G}$ (Deligkas et al., 2024) with payoff difference $d_i(\boldsymbol{a}_{-i}) = u_i(1,\boldsymbol{a}_{-i}) - u_i(0,\boldsymbol{a}_{-i})$, transforming payoffs to $u_i'(0,\boldsymbol{a}_{-i}) = \frac{1}{2}+\alpha d_i$ and $u_i'(1,\boldsymbol{a}_{-i}) = \frac{1}{2}+\frac{1}{2} d_i$ ($\alpha = 1/4+6\epsilon$) forces the marginals of any $(\epsilon,\delta)$-constant-expectation CE to form an $\eta$-Nash equilibrium of $\mathcal{G}$, yielding constant-precision $\mathsf{PPAD}$-hardness. In two-player games (Theorem 6.10), the paper uncovers an unexpected link to **rank-2 bimatrix games** (Chen et al., 2016), where $u_1(\boldsymbol{a})+u_2(\boldsymbol{a}) = f_1(a_1)g_1(a_2)+f_2(a_1)g_2(a_2)$. Adding opponent-dependent dominant terms $Kg_1(a_2)$ to Player 1 and $Kf_2(a_1)$ to Player 2 preserves the set of CEs while using constant expectation to bound both cross-covariances $|\operatorname{Cov}_\mu(f_i(a_1), g_i(a_2))| \le 8\epsilon + 6/K$, collapsing the marginals to an approximate Nash equilibrium and establishing $\mathsf{PPAD}$-hardness at exponentially small precision.

### A Worked Example
Consider the two-stage game in Figure 1: at stage 1, Player 1 either stops for payoff $5/4$ or enters a stage-2 "Bach or Stravinsky" game with payoffs $(2,1)$ on $(\mathsf{B},\mathsf{B})$, $(1,2)$ on $(\mathsf{S},\mathsf{S})$, and $(0,0)$ off-diagonal. Standard backward induction can pick the uniform mixture over $(\mathsf{B},\mathsf{B})$ and $(\mathsf{S},\mathsf{S})$ as a stage-2 CE, which gives Player 1 an average payoff of $3/2 > 5/4$ and therefore prescribes entering at stage 1. Once full policies are revealed upfront, however, observing recommendation $\mathsf{S}$ tells Player 1 that its conditional stage-2 payoff is only $1 < 5/4$, creating a profitable stage-1 deviation to stop.

Under Algorithm 1, the uniform diagonal CE is rejected because its conditional payoffs ($2$ vs. $1$) violate constant expectation. Instead, the grid-LP solver selects a stage-2 constant-expectation CE whose supported conditional payoffs all lie inside $[\ell_{1,2}, \ell_{1,2}+\eta]$—for instance, the mixed Nash equilibrium with constant conditional payoff $2/3$ (leading stage 1 to recommend stopping since $2/3 < 5/4$), or a pure equilibrium such as $(\mathsf{B},\mathsf{B})$ with constant payoff $2$ (where entering remains obedient because no recommendation signals a lower continuation value).

## Key Experimental Results

### Main Results
This is a purely theoretical paper on algorithms and computational complexity, with no empirical benchmarks. Its core results form a tight set of upper and lower complexity bounds summarized below:

| Problem Setting | Equilibrium Concept | Ours | Prev. SOTA | Gain |
|-----------------|---------------------|------|------------|------|
| Finite-horizon Markov games (fixed $n$) | $\epsilon$-conditional NFCE | $S(AH/\epsilon)^{O(n)}\mathsf{poly}(L)$ (FPTAS, Theorem 5.7) | Only PTAS (Dagan et al., 2024; Peng & Rubinstein, 2024) or weaker EFCE/CCE | First NFCE FPTAS beyond normal-form games; exponential improvement in $1/\epsilon$ |
| Normal-form games (fixed $n$) | $(\epsilon/2, 0)$-constant-expectation CE | $(A/\epsilon)^{O(n)}\mathsf{poly}(L)$ (FPTAS, Proposition 4.3) | Prior work studied existence only (Sorin, 1998; Heller, 2012) | First efficient algorithm and complexity characterization |
| $(n+1)$-player succinct Markov games ($H=2$, state-independent) | $\epsilon$-NFCE ($\epsilon = 1/(3072n)$) | $\mathsf{PPAD}$-hard (Corollary 6.12) | No prior $\mathsf{PPAD}$ lower bound for state-independent NFCE | Shows exponential dependence on $n$ is unavoidable under state independence |
| 3-player constant-state Markov games ($H=2$, state-independent) | Exponentially small $\epsilon$-NFCE | $\mathsf{PPAD}$-hard (Corollary 6.12) | No prior lower bound | Rules out $\mathsf{poly}(\log(1/\epsilon))$ runtime under state independence |

### Ablation Study
Across theoretical regimes, the authors isolate how player count, approximation precision, and equilibrium refinements govern tractability (Theorems 6.6, 6.10, 6.11, and Corollary 6.12):

| Config / Reduction Source | Target Problem | Precision Regime | Complexity | Note |
|---------------------------|----------------|------------------|------------|------|
| Degree-3 binary polymatrix game | Constant-expectation CE | Constant ($0<\epsilon<1/24$, $\delta<(1-24\epsilon)^2/96$) | $\mathsf{PPAD}$-hard | Linear payoff-difference transform collapses marginals to $\eta$-NE |
| Rank-2 bimatrix game | Constant-expectation CE | Exponentially small ($\log(1/\epsilon),\log(1/\delta)$ poly) | $\mathsf{PPAD}$-hard | Dominant $K$-scaled opponent terms bound $|\operatorname{Cov}_\mu(f_i,g_i)| \le 8\epsilon + 6/K$ |
| General normal-form game $\to$ $H=2$ Markov game | State-independent NFCE | $\epsilon \le 1/(16n)$ | Yields $(16n\epsilon, 16\epsilon)$-CE-CE | Stage-1 matching pennies against tester probes stage-2 payoff variance |
| Reference: Information-value-free CE (IVFCE) | Explicit normal-form game | Exact ($\epsilon=0$) | Poly-time (Hartline et al., 2026) | Both are $\mathsf{PPAD}$-hard in succinct multi-player games, but separate in 2-player explicit games |

### Key Findings
- **A rare "FPTAS yet $\mathsf{PPAD}$-hard at exponential precision" regime**: Constant-expectation CE and state-independent Markov NFCE join constant-rank bimatrix games (Kannan & Theobald, 2010; Mehta, 2014) as rare problems that admit an FPTAS for fixed players yet become $\mathsf{PPAD}$-hard when $\epsilon$ is given in binary.
- **No definition gap between upper and lower bounds**: The FPTAS satisfies the stronger $\epsilon$-**conditional** NFCE (with exact local CE obedience and per-action constant expectation), whereas all $\mathsf{PPAD}$-hardness results already hold for the weaker ex-ante averaged $\epsilon$-NFCE and averaged constant-expectation CE.
- **State-wise independence is a two-way hinge**: Independence across states is both what turns the conditional environment into an MDP for the upper bound and what makes constant-expectation CE necessary in the lower bound, pinpointing cross-state correlation as the main potential avenue to bypass many-player hardness.

## Highlights & Insights
- **Pinpointing constant-expectation CE as the exact fix for backward induction**: Rather than solving an exponentially large global LP over policy profiles, the authors isolate future-payoff leakage as the sole cause of backward-induction failure and restore linear-in-$S$ dynamic programming by enforcing constant expectation at each stage.
- **An unexpected bridge to rank-2 bimatrix games**: Embedding dominant opponent-only terms $Kg_1(a_2)$ and $Kf_2(a_1)$ leaves the set of CEs unchanged while turning the constant-expectation constraint into an explicit covariance bound, cleanly forcing any constant-expectation CE to collapse onto a Nash equilibrium.
- **Minimalist "tester + matching pennies" reverse reduction**: Adding just one tester player and a single prior stage turns matching pennies into a payoff-variance detector, proving that constant-expectation CE is not merely a convenient algorithmic trick but an inherent requirement of state-independent NFCEs.

## Limitations & Future Work
- **Centralized, model-based, and exponential in $n$**: The algorithm requires explicit knowledge of rewards and transition kernels, runs centrally, and scales as $S(AH/\epsilon)^{O(n)}$, leaving decentralized and model-free learning of NFCEs open for future work.
- **Lower bounds assume state-independent recommendations**: The $\mathsf{PPAD}$-hardness proofs rule out polynomial-time algorithms in $n$ or $\log(1/\epsilon)$ only when local recommendations are sampled independently across states; whether correlating recommendations across states can circumvent these barriers remains open.
- **Reliance on full observability**: Decomposing continuation problems independently depends critically on full observability in Markov games, so the complexity of NFCEs in two-player imperfect-information extensive-form games remains unresolved.

## Related Work & Insights
- **vs Decentralized EFCE/CCE learning in Markov games (Song et al., 2022; Jin et al., 2024; Cai et al., 2024)**: Prior decentralized model-free methods avoid exponential dependence on $n$ but only guarantee weaker extensive-form or coarse correlated equilibria where recommendations are hidden until states are reached; this paper achieves the stronger NFCE guarantee at the cost of centralized model-based computation and fixed-$n$ scaling.
- **vs General-purpose NFCE PTAS via swap regret (Dagan et al., 2024; Peng & Rubinstein, 2024)**: Generic reductions for large strategy spaces yield only a PTAS; exploiting Markov game structure via constant-expectation backward induction achieves an exponential improvement in $1/\epsilon$ dependence (FPTAS).
- **vs Information-value-free CE (Hartline et al., 2026; Anagnostides & Zheng, 2026)**: IVFCE requires unconditional expected payoff to be matchable without observing recommendations and is incomparable to constant-expectation CE; although both are $\mathsf{PPAD}$-hard in succinct multi-player games, exact IVFCE is polynomial-time computable in explicit two-player games whereas constant-expectation CE is $\mathsf{PPAD}$-hard at exponentially small precision.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Delivers the first NFCE FPTAS beyond normal-form games and uncovers a striking complexity connection between constant-expectation CEs and rank-2 bimatrix games.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Pure theory paper with no empirical experiments, but the algorithmic upper bound and matching $\mathsf{PPAD}$ lower bounds form a complete, self-contained theoretical picture.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition—the Figure 1 counterexample motivates the exact refinement immediately, and all proofs in the appendices are concise and rigorous.
- Value: ⭐⭐⭐⭐⭐ Resolves a major open question dating back to Papadimitriou & Roughgarden (2008) and clarifies the fundamental tractability frontier of correlated equilibria in dynamic games.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Independent Reinforcement Learning in Discounted Markov Games](independent_reinforcement_learning_in_discounted_markov_games.md)
- [\[ICML 2025\] Solving Zero-Sum Convex Markov Games](../../ICML2025/reinforcement_learning/solving_zero-sum_convex_markov_games.md)
- [\[ICLR 2027\] Mastering Atari 2600 Games With Discovered Options](mastering_atari_2600_games_with_discovered_options.md)
- [\[ICML 2026\] Bilevel Optimization over Saddle Points of Zero-Sum Markov Games](../../ICML2026/reinforcement_learning/bilevel_optimization_over_saddle_points_of_zero-sum_markov_games.md)
- [\[ICLR 2027\] Solving Robust POMDPs with Omega-regular Objectives via Partially Observable Stochastic Games](solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto.md)

</div>

<!-- RELATED:END -->

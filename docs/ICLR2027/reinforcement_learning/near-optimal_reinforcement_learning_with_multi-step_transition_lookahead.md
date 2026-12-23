---
title: >-
  [Paper Note] Near-Optimal Reinforcement Learning with Multi-Step Transition Lookahead
description: >-
  [ICLR 2027][Reinforcement Learning][Transition Lookahead] Proves fixed-discount NP-hardness for exact multi-step transition lookahead planning and introduces a dictionary-based RPTAS with regret guarantees and strong empirical gains on wind-farm storage control.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Transition Lookahead
  - RPTAS
  - Regret Minimization
date: 2026-12-19
content_hash: 20130ea662470f75
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/near-optimal_reinforcement_learning_with_multi-step_transition_lookahead/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/near-optimal_reinforcement_learning_with_multi-step_transition_lookahead/) for clean math rendering, diagrams, and cross-venue search.

# Near-Optimal Reinforcement Learning with Multi-Step Transition Lookahead

**Conference**: ICLR 2027  
**arXiv**: [2609.11807](https://arxiv.org/abs/2609.11807)  
**OpenReview**: [https://openreview.net/forum?id=IfWqfjO4eJ](https://openreview.net/forum?id=IfWqfjO4eJ)  
**Area**: Reinforcement Learning  
**Keywords**: transition lookahead, reinforcement learning planning, RPTAS, regret minimization, noisy forecasts  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/near-optimal_reinforcement_learning_with_multi-step_transition_lookahead/](https://en.papernotes.org/ICLR2027/reinforcement_learning/near-optimal_reinforcement_learning_with_multi-step_transition_lookahead/)  

## TL;DR
This paper proves that exact planning with multi-step transition look-ahead ($\ell \ge 2$) remains NP-hard for every fixed rational discount factor, then introduces a two-phase randomized polynomial-time approximation scheme (RPTAS) based on a sampled transition-table dictionary and online backward induction, extending it to unknown dynamics (regret $\widetilde{O}_\ell(\sqrt{|\mathcal{S}||\mathcal{A}|T/(1-\gamma)} + |\mathcal{S}|^2|\mathcal{A}|/(1-\gamma)^2)$) and noisy forecasts while substantially outperforming BOLA and MPC on wind-farm storage control.

## Background & Motivation
In classical stationary Markov decision processes (MDPs), an agent decides based solely on the current state. Yet in real-world domains such as energy storage control, collaborative navigation, and high-fidelity world models, the agent often receives predictive look-ahead revealing which states would be reached over the next $\ell$ steps before acting. While $\ell$-step transition look-ahead can dramatically improve achievable return, it lifts the planning problem into an exponentially large augmented state space $\mathcal{S} \times \Omega^\ell$, where $|\Omega| = |\mathcal{S}|^{|\mathcal{S}||\mathcal{A}|}$. Pla et al. (2026a) showed that exact planning is polynomial-time solvable for $\ell = 1$ but NP-hard for all $\ell \ge 2$. To sidestep this barrier, Lu et al. (2025) introduced BOLA, which commits to an entire block of actions after observing an $\ell$-step forecast, effectively reducing the task to one-step look-ahead at the expense of receding-horizon adaptability and strict suboptimality.

Two fundamental questions therefore remained open. First, the NP-hardness reduction of Pla et al. (2026a) relied on a discount factor $\gamma$ exponentially close to $1$, leaving unclear whether intractability stems from a huge effective horizon $(1-\gamma)^{-1}$ or from multi-step look-ahead itself. Second, if one settles for near-optimal planning, classical sparse sampling (Kearns et al., 2002) still scales exponentially in $(1-\gamma)^{-1}$, while sample-average approximation (SAA) has not been shown to achieve polynomial dependence on $(1-\gamma)^{-1}$ while remaining uniformly accurate across arbitrary unseen look-ahead windows encountered at deployment.

This paper resolves both questions. By assigning a value-preserving reward to the waiting action, it strengthens NP-hardness to every fixed rational discount factor $\gamma \in (0,1)$. On the algorithmic side, it exploits the fact that every table in an observed $\ell$-step window shifts out after $\ell$ transitions. **Core idea: sample a polynomial-size dictionary of transition tables offline to solve a compact proxy MDP via value iteration, then run an $\ell$-step online backward recursion for any observed window that terminates directly in the precomputed dictionary values, yielding uniform $\varepsilon V_{\max}$-optimality over $\mathcal{S} \times \Omega^\ell$ without enumerating $\Omega^\ell$.**

## Method

### Overall Architecture
Under $\ell$-step transition look-ahead, the agent observes the current state $s \in \mathcal{S}$ and a look-ahead window $c = (\theta_0, \ldots, \theta_{\ell-1}) \in \Omega^\ell$ before selecting an action $\pi_D(s,c)$. RPTAS splits planning into an offline phase and an online phase, wrapped inside a doubling-schedule learning loop (RPTAS-Learn) when transitions are unknown. Offline, it samples a dictionary of $N$ transition tables and runs $K$ iterations of value iteration on the proxy space $\mathcal{D}_N = \mathcal{S} \times [N]^\ell$. Online, it solves an $\ell$-step closed-loop backward dynamic program conditioned on the actual observed window, using $V^K$ as terminal values once all observed tables have shifted out, executes only the first action, and replans at every step.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: MDP model or past tables<br/>and current look-ahead window"] --> B["Empirical Model & Doubling Updates<br/>Re-estimate P at powers of two"]
    B --> C["Offline Dictionary Proxy Value Iteration<br/>Sample N tables & run K sweeps on Sx[N]^l"]
    C --> D["Online l-Step Backward Induction<br/>Roll back observed window into terminal V^K"]
    D -->|Execute first action & shift window| E["Posterior Kernel Extension for Noisy Look-Ahead<br/>Replace deterministic successor with Bayesian mean"]
    E --> F["Output: Uniformly Near-Optimal Action<br/>or Sublinear-Regret Policy"]
```

### Key Designs

**1. Fixed-Discount NP-Hardness Reduction: decoupling intractability from large effective horizons**

Before designing an approximation scheme, Theorem 1 rules out exact polynomial-time planning even when $\gamma$ is bounded away from $1$. The reduction maps Independent Set on regular graphs through the expected-maximum subset problem (Mehta et al., 2020) into $\ell$-DVDP: at the root state $s_0$, the agent may repeatedly choose $\mathsf{wait}$ to draw fresh random candidate vertex tuples or choose $\mathsf{go}$ to traverse a delay chain to selector state $s_1$ and collect the maximum realized payoff among the candidate vertices.

In Pla et al. (2026a), $\mathsf{wait}$ gave zero reward, forcing $\gamma$ to be exponentially close to $1$ so that waiting would not erode the payoff below suboptimal immediate commits. Here, the authors set the target threshold to $T := \gamma^{\ell+1} U$ and assign $\mathsf{wait}$ the exact reward $b := (1-\gamma)T$, so waiting preserves value identically: $(1-\gamma)T + \gamma T = T$. Consequently, no policy exceeds $T$ on NO instances, whereas waiting for an optimal independent set yields strictly more than $T$ on YES instances, establishing NP-hardness for every fixed rational $\gamma \in (0,1)$ and $\ell \ge 2$.

**2. Offline Dictionary Proxy Value Iteration: compressing an exponential augmented space to polynomial size**

Enumerating $\mathcal{S} \times \Omega^\ell$ costs $|\mathcal{S}|^{1+\ell|\mathcal{S}||\mathcal{A}|}$ and is intractable. Algorithm 1 (RPTAS-offline) samples $N$ i.i.d. transition tables $\Theta^1, \ldots, \Theta^N \sim L$ to form an empirical law $\widehat{L}_N$ and restricts planning to the finite proxy state space $\mathcal{D}_N = \mathcal{S} \times [N]^\ell$, where $(s, i_0, \ldots, i_{\ell-1})$ indexes windows composed solely of dictionary tables. Starting from $V^0 = 0$, it runs $K$ iterations of value iteration:

$$V^{k+1}(s, i_0, \ldots, i_{\ell-1}) \leftarrow \max_{a \in \mathcal{A}} \left\{ r(s,a) + \frac{\gamma}{N} \sum_{j=1}^N V^k\bigl(\Theta^{i_0}(s,a), i_1, \ldots, i_{\ell-1}, j\bigr) \right\}$$

The reason a polynomial dictionary size suffices is that while the function class $\mathcal{F} = \{\Theta \mapsto V_\ell^\star(u, \theta_{1:\ell-1}, \Theta)\}$ has size $|\mathcal{S}||\Omega|^{\ell-1}$, its log-cardinality $\log|\mathcal{F}| = (1+(\ell-1)|\mathcal{S}||\mathcal{A}|)\log|\mathcal{S}|$ is polynomial in $|\mathcal{S}|$ and $|\mathcal{A}|$. By Hoeffding's inequality and a union bound, setting $N = \widetilde{O}\bigl(\frac{\ell|\mathcal{S}||\mathcal{A}|}{\varepsilon^2(1-\gamma)^4}\bigr)$ and $K = \widetilde{O}\bigl(\frac{1}{1-\gamma}\bigr)$ ensures that the empirical fixed point $\widehat{V}^\star$ uniformly approximates $V_\ell^\star$, and its restriction to dictionary windows coincides exactly with the proxy optimal value $V_N^\star$. Precomputing the trailing-index average $\mathrm{Mean}_v$ further reduces each sweep from $O(|\mathcal{S}||\mathcal{A}|N^{\ell+1})$ to $O(|\mathcal{S}|(|\mathcal{A}|+1)N^\ell)$.

**3. Online $\ell$-Step Backward Induction: exact extension to arbitrary unseen windows**

At deployment, an observed window $c = (\theta_0, \ldots, \theta_{\ell-1}) \in \Omega^\ell$ almost never belongs to the offline dictionary, so $V^K$ cannot be queried directly. Algorithm 2 (RPTAS-online) leverages the sliding-window structure: after $\ell$ transitions, every table in $c$ has shifted out and been replaced by freshly drawn tables modeled by $\widehat{L}_N$, placing the state back inside $\mathcal{D}_N$.

Setting the terminal boundary $U_{\ell,c}^{V^K}(u, i_0, \ldots, i_{\ell-1}) := V^K(u, i_0, \ldots, i_{\ell-1})$, the algorithm runs backward induction from $m = \ell-1$ down to $1$:

$$U_{m,c}^{V^K}(u, i_0, \ldots, i_{m-1}) := \max_{a \in \mathcal{A}} \left\{ r(u,a) + \frac{\gamma}{N} \sum_{i_m=1}^N U_{m+1,c}^{V^K}\bigl(\theta_m(u,a), i_0, \ldots, i_m\bigr) \right\}$$

Finally, it evaluates $\widetilde{Q}_{V^K}(s,c,a)$ using $\theta_0$ and executes only the greedy first action, replanning at the next step with the shifted window. Crucially, each inner maximization conditions on the newly revealed tables up to that step, capturing closed-loop adaptation rather than open-loop block commitment. Moreover, when initialized with $V_N^\star$, the recursion reproduces the full-space empirical action values $\widehat{Q}^\star(s,c,a)$ exactly (Lemma 7), while terminal value-iteration error contracts by $\gamma^\ell$, achieving uniform $\varepsilon V_{\max}$-optimality over all $(s,c) \in \mathcal{S} \times \Omega^\ell$ with per-decision cost $O(\ell|\mathcal{S}|(|\mathcal{A}|+1)N^\ell)$ (Theorem 2).

**4. Empirical Model & Doubling Updates: exploration-free regret minimization for unknown dynamics**

When the transition kernel $P$ is unknown, Algorithm 3 (RPTAS-Learn) exploits a structural advantage of perfect transition look-ahead: each revealed table $\Theta_t$ supplies one independent sample for every state-action row $(s,a)$, regardless of which action was played, eliminating the need for active exploration. At powers of two $M \in \{1, 2, 4, \ldots\}$, the learner forms the empirical kernel $\widehat{P}_M$ and its product law $\widehat{L}_M = \bigotimes_{s,a}\widehat{P}_M(\cdot \mid s,a)$ from all preceding tables, then calls RPTAS-offline with $N_M = \lceil M/(1-\gamma)^3 \rceil$ and $K_M = \lceil \frac{1}{1-\gamma}\log\frac{M^2}{1-\gamma} \rceil$, holding the planner fixed between updates ($O(\log T)$ recomputations total).

Measured by $\gamma$-regret $\operatorname{Reg}(T) := \sum_{t=0}^{T-1}[(1-\gamma)V_\ell^\star(X_t) - r_t]$, the main analytical hurdle is that $\widehat{L}_M$ is a product of empirical row laws rather than an empirical distribution over full tables. By rematching row samples to derive a Bernstein variance bound, pairing it with a product-law KL bound and a discounted variance absorption argument (Theorem 3), the authors obtain a high-probability regret bound of $\widetilde{O}_\ell\bigl(\sqrt{\frac{|\mathcal{S}||\mathcal{A}|T}{1-\gamma}} + \frac{|\mathcal{S}|^2|\mathcal{A}|}{(1-\gamma)^2}\bigr)$, matching the leading rate of classical discounted RL.

**5. Posterior Kernel Extension for Noisy Look-Ahead: handling imperfect forecasts**

Appendix C extends both planning and learning to locally corrupted look-ahead generated by an independent corruption channel $I(\cdot \mid s,a,s')$. For planning, replacing every deterministic successor $\theta(s,a)$ in both offline value iteration and online backward induction with the Bayesian posterior average $\sum_{s'} \widetilde{P}(s' \mid s,a,\widetilde{\theta}(s,a))(\cdot)$ preserves the uniform $\varepsilon V_{\max}$-optimality guarantee (Theorem 4) at the cost of a single extra $|\mathcal{S}|$ factor in runtime and no extra memory. For online learning with unknown dynamics and unknown corruption, true tables are never observed; the authors introduce visit-count-based optimistic bonuses $b_M(s,a,z)$ with a dual doubling schedule (on time $t$ and context counts $n_t(s,a,z)$) and prove a sublinear regret bound of $\widetilde{O}_\ell\bigl(\frac{\sqrt{|\mathcal{S}|^3|\mathcal{A}|T}}{1-\gamma} + \frac{|\mathcal{S}|^2|\mathcal{A}|}{1-\gamma}\bigr)$ (Theorem 5).

## Key Experimental Results

### Main Results
The authors evaluate noisy-look-ahead RPTAS on the wind-farm storage-control benchmark of Lu et al. (2025): a $2{,}100$-state MDP ($100$ discrete price-mismatch exogenous bins $\times$ $21$ battery charge levels), $9$ actions, discount factor $\gamma = 0.95$, evaluated over $T = 3{,}000$ steps (initial charge $5$ kWh) across relative forecast noise $\sigma \in \{0, 0.05, \ldots, 1.0\}$ and $10$ shared seeds, measuring cumulative cost reduction relative to the no-prediction baseline ($\mathrm{CR}_A = C_{\mathrm{NP}} - C_A$). Because the paper reports results strictly as curves (Figure 1) without numerical tables, the table below summarizes each controller's setup and qualitative ranking (refer to Figure 1 in the original paper for exact curve readings).

| Controller | Look-Ahead Protocol | Terminal Value Modeling | Forecast Handling | Headline Empirical Result ($\ell \in \{1,2,3\}$, 10-seed mean) |
|---|---|---|---|---|
| **RPTAS (Ours)** | Per-step receding-horizon replanning | Dictionary-indexed value table $V^K$ ($N=8$) | Bayesian posterior kernels (4,000 historical atoms) | Achieves the largest cost reduction across look-ahead depths and noise levels, substantially beating baselines |
| **BOLA-Bayes** | Block commitment ($\ell+1$ actions) | State-only continuation value $J_{\ell,\sigma}(e,x)$ ($N_2=8$) | Same Bayesian posterior kernels | Uses identical posterior information as RPTAS, yet trails noticeably due to block commitment and non-window terminal values |
| **MPC** | Per-step receding-horizon replanning | Zero terminal value | Certainty-equivalent point forecasts | Isolates the benefit of replanning over BOLA, but lacks beyond-window continuation value and lags behind RPTAS |
| **BOLA** | Block commitment ($\ell+1$ actions) | Zero terminal value | Certainty-equivalent point forecasts | Original Lu et al. (2025) wind-farm controller; degrades most sharply under higher forecast noise |
| **Classical MDP ($\ell=0$)** | No look-ahead | Standard value iteration under $\widehat{P}_{\mathrm{exo}}$ | None | Red dashed reference separating proper exogenous dynamics modeling from the static no-prediction baseline (grey zero line) |

### Theoretical Complexity & Regret Comparison
As a theory-first work validated on a single benchmark without modular ablation tables, the table below contrasts the paper's core theoretical guarantees against prior baselines and extensions:

| Setting / Method | Optimality Guarantee | Time / Memory Complexity (fixed $\ell$) | Sample / Regret Bound |
|---|---|---|---|
| **Exact Planning (Theorem 1)** | Exact optimum (any fixed rational $\gamma \in (0,1), \ell \ge 2$) | NP-hard (augmented space $|\mathcal{S}||\mathcal{S}|^{\ell|\mathcal{S}||\mathcal{A}|}$) | — |
| **Sparse Sampling (Kearns et al., 2002)** | Near-optimal | Exponential in $(1-\gamma)^{-1}$ | — |
| **RPTAS Perfect Look-Ahead (Theorem 2)** | Uniform $\varepsilon V_{\max}$-optimal on $\mathcal{S} \times \Omega^\ell$ | Offline $O(K|\mathcal{S}|(|\mathcal{A}|+1)N^\ell)$, online $O(\ell|\mathcal{S}|(|\mathcal{A}|+1)N^\ell)$ (polynomial) | $N = \widetilde{O}\bigl(\frac{\ell|\mathcal{S}||\mathcal{A}|}{\varepsilon^2(1-\gamma)^4}\bigr)$ |
| **RPTAS Noisy Look-Ahead (Theorem 4)** | Uniform $\varepsilon V_{\max}$-optimal vs. noisy optimum | Extra $|\mathcal{S}|$ factor in runtime, identical memory | Same order of $N$ as perfect case |
| **RPTAS-Learn Perfect (Theorem 3)** | Unknown-transition $\gamma$-regret | $O(\log T)$ doubling updates; polynomial update and query cost | $\widetilde{O}_\ell\bigl(\sqrt{\frac{|\mathcal{S}||\mathcal{A}|T}{1-\gamma}} + \frac{|\mathcal{S}|^2|\mathcal{A}|}{(1-\gamma)^2}\bigr)$ |
| **Optimistic Dictionary Learning · Noisy (Theorem 5)** | Unknown transition & corruption $\gamma$-regret | Dual doubling schedule (time + context counts); polynomial cost | $\widetilde{O}_\ell\bigl(\frac{\sqrt{|\mathcal{S}|^3|\mathcal{A}|T}}{1-\gamma} + \frac{|\mathcal{S}|^2|\mathcal{A}|}{1-\gamma}\bigr)$ |

### Key Findings
- **Both per-step replanning and beyond-window terminal values matter**: Comparing MPC with BOLA isolates the gain from eliminating block commitment, while RPTAS's large margin over MPC shows that receding-horizon replanning alone is insufficient without an accurate terminal value capturing returns beyond the $\ell$-step forecast window.
- **Tiny dictionaries work well in practice**: Although the worst-case bound scales as $N = \widetilde{O}(\ell|\mathcal{S}||\mathcal{A}|/(\varepsilon^2(1-\gamma)^4))$, a dictionary of only $N = 8$ posterior kernels on the $2{,}100$-state wind-farm benchmark suffices for RPTAS to outperform BOLA-Bayes and MPC by a wide margin.
- **Posterior kernels stabilize noisy look-ahead**: As relative forecast noise $\sigma$ increases toward $1.0$, certainty-equivalent controllers are misled by corrupted point forecasts, whereas Bayesian posterior kernels built from historical atoms smoothly fall back toward the prior exogenous dynamics.

## Highlights & Insights
- **Bridging a finite dictionary to arbitrary windows via $\ell$-step window flushing**: Offline value iteration runs only on $\mathcal{S} \times [N]^\ell$, while online $\ell$-step backward induction rolls any unseen window directly into dictionary states; this avoids enumerating $\Omega^\ell$ while exactly recovering the full-space empirical Bellman action values (Lemma 7).
- **Log-cardinality breaks the exponential table-space barrier**: Although $|\Omega| = |\mathcal{S}|^{|\mathcal{S}||\mathcal{A}|}$ is exponential, uniform concentration depends only on $\log|\mathcal{F}| = O(\ell|\mathcal{S}||\mathcal{A}|\log|\mathcal{S}|)$, keeping the required dictionary size $N$ polynomial.
- **Exact value-preserving wait reward simplifies fixed-discount hardness**: Setting $r(s_0, \mathsf{wait}) = (1-\gamma)\gamma^{\ell+1}U$ neutralizes discounting loss during waiting, cleanly removing the $\gamma \to 1$ requirement of Pla et al. (2026a) in a way transferable to other discounted MDP hardness proofs.
- **Blueprint for world-model-assisted control**: Combining short-horizon closed-loop backward planning over predicted transitions with a learned/precomputed beyond-horizon terminal value transfers naturally to predictive control with learned world models.

## Limitations & Future Work
- **Exponential scaling in look-ahead depth $\ell$**: Both memory $O(|\mathcal{S}|N^\ell)$ and query time $O(\ell|\mathcal{S}|(|\mathcal{A}|+1)N^\ell)$ are polynomial only for fixed $\ell$; moderate or large $\ell$ quickly becomes computationally prohibitive.
- **Tabular setting and local independent corruption**: Theoretical guarantees assume finite tabular MDPs, product transition-table laws, and corruption independent across time and state-action entries, excluding continuous states, biased predictors, and temporally correlated forecast errors.
- **Narrow empirical scope and unmeasured dictionary variance**: Experiments cover only a single wind-farm benchmark ($\ell \le 3$) without numerical tables or sensitivity studies on $N$, and error bands reflect only forecast-noise seeds (holding the offline dictionary fixed at seed 0).
- **Concrete next steps**: Compressing the $[N]^\ell$ dictionary index space via function approximation or low-rank structure to tame the exponential dependence on $\ell$, and extending the analysis to continuous, biased, or temporally correlated world-model forecasts.

## Related Work & Insights
- **vs Pla et al. (2026a)**: Prior work proved NP-hardness of exact $\ell \ge 2$ transition look-ahead planning only for $\gamma$ exponentially close to $1$ without giving an approximation scheme; this paper proves hardness for every fixed rational $\gamma \in (0,1)$ and introduces the first fixed-$\ell$ RPTAS and online regret bounds.
- **vs BOLA / BOLA-Bayes (Lu et al., 2025)**: BOLA avoids multi-step planning complexity by committing to an $(\ell+1)$-action block and using a state-only terminal value; RPTAS retains true per-step receding-horizon replanning with dictionary-window terminal values and substantially outperforms BOLA-Bayes on Lu et al.'s own wind-farm benchmark.
- **vs Sparse Sampling (Kearns et al., 2002)**: Sparse sampling also approximates look-ahead trees by sampling, but suffers exponential complexity in $(1-\gamma)^{-1}$; RPTAS shifts long-horizon aggregation into offline proxy value iteration, achieving polynomial dependence on $(1-\gamma)^{-1}$ at the cost of exponential dependence on $\ell$.
- **vs Algorithms with Predictions / Exogenous MDPs (Li et al., 2024; Pla et al., 2026b)**: Prior learning-augmented control and exogenous-context MDP works focus on one-step reveals or specialized linear dynamics; this paper characterizes the computational and statistical boundaries of general multi-step transition look-ahead in tabular MDPs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves fixed-discount NP-hardness cleanly and introduces an original offline-dictionary plus online-backward-induction RPTAS with tight learning extensions.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Well-controlled comparison against BOLA-Bayes and MPC on wind-farm storage control, but limited to one benchmark with no numerical tables or dictionary-size ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem formulation, transparent proof sketches, and a logical progression from exact hardness to planning, regret, and noisy look-ahead.
- Value: ⭐⭐⭐⭐☆ Establishes foundational algorithmic and theoretical principles for forecast-aware reinforcement learning and receding-horizon planning with predictive models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs](rate-optimal_algorithm_for_learning_adversarial_linear_cmdps.md)
- [\[ICLR 2026\] Near-Optimal Second-Order Guarantees for Model-Based Adversarial Imitation Learning](../../ICLR2026/reinforcement_learning/near-optimal_second-order_guarantees_for_model-based_adversarial_imitation_learn.md)
- [\[ICLR 2027\] Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm](learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_.md)
- [\[ICLR 2027\] Vanilla Policy Optimization Is Both Optimal and Differentially Private for Stochastic Contextual Bandits](vanilla_policy_optimization_is_both_optimal_and_differentially_private_for_stoch.md)
- [\[NeurIPS 2025\] Near-Optimal Quantum Algorithms for Computing (Coarse) Correlated Equilibria of General-Sum Games](../../NeurIPS2025/reinforcement_learning/near-optimal_quantum_algorithms_for_computing_coarse_correlated_equilibria_of_ge.md)

</div>

<!-- RELATED:END -->

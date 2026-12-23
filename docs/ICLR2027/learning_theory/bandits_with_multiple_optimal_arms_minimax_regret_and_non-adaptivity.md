---
title: >-
  [Paper Note] Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity
description: >-
  [ICLR 2027][Learning Theory][Multi-Armed Bandits] Establishes the full-range minimax regret of \widetilde{\Theta}((K-A)\sqrt{T}/\sqrt{KA}) for K-armed bandits with A optimal arms via refined three-event sub-sampling analysis and a multiplicative change-of-measure lower bound, and proves non-adaptivity across all regimes including A+B>K.
tags:
  - ICLR 2027
  - Learning Theory
  - Multi-Armed Bandits
  - Multiple Optimal Arms
  - Minimax Regret
  - Non-Adaptivity
  - Change of Measure
date: 2026-12-19
content_hash: bb7ab7a22c94cb68
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity/) for clean math rendering, diagrams, and cross-venue search.

# Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity

**Conference**: ICLR 2027  
**arXiv**: [2609.38659](https://arxiv.org/abs/2609.38659)  
**OpenReview**: [https://openreview.net/forum?id=ImZpSvoiEO](https://openreview.net/forum?id=ImZpSvoiEO)  
**Area**: Learning Theory  
**Keywords**: Multi-Armed Bandits, Multiple Optimal Arms, Minimax Regret, Non-Adaptivity, Multiplicative Change of Measure  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity/](https://en.papernotes.org/ICLR2027/learning_theory/bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity/)  

## TL;DR
This paper establishes the near-minimax regret $\widetilde{\Theta}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$ for $K$-armed bandits with $A$ optimal arms across the entire range $1\le A\le K-1$ via a sharper three-event sub-sampling analysis and a multiplicative change-of-measure lower bound anchored on an all-equal reference instance, while proving that adapting to unknown $A$ is impossible even when $A+B>K$.

## Background & Motivation
Many sequential decision-making tasks—such as code generation, mathematical problem solving, and good-item recommendation—admit multiple equally optimal solutions, naturally motivating $K$-armed stochastic multi-armed bandits (MAB) with $A$ optimal arms. The classical worst-case regret $\Theta(\sqrt{KT})$ (for $T\ge K$) fails to capture the statistical speedup provided by abundant optimal arms. Prior work (Zhu & Nowak, 2020; De Heide et al., 2021) exploited this structure through sub-sampling algorithms such as SMOSS, which uniformly draw roughly $O(K/A)$ arms without replacement and run a minimax-optimal bandit policy (e.g., MOSS) on the sampled subset, achieving $\widetilde{O}(\sqrt{KT/A})$ expected regret.

Yet this characterization leaves a glaring gap when optimal arms constitute the vast majority of the action set, i.e., $K-A=o(K)$. Intuitively, when $A=K-1$, sampling just two arms at random includes the single suboptimal arm with probability only $O(1/K)$, yielding $O(\sqrt{T}/K)$ expected regret—a full $1/K$ factor sharper than the previous $\widetilde{O}(\sqrt{T})$ upper bound. On the lower-bound and non-adaptivity side, the obstacle is even more fundamental: whenever $A>K/2$ (or $A+B>K$ when testing simultaneous optimality across instance classes $\Xi_{K,A}$ and $\Xi_{K,B}$), any two bandit instances must share at least one optimal arm. Standard Le Cam two-point arguments rely critically on disjoint sets of optimal arms; once two instances share an optimal arm, a learner can simply pull that common arm repeatedly to suffer zero regret on both without distinguishing them.

This paper resolves both the full-range minimax regret for all $1\le A\le K-1$ and the fundamental limits of adapting to an unknown number of optimal arms. **Core idea: sharpen the SMOSS upper-bound analysis by explicitly isolating the zero-regret event where every sampled arm is optimal to obtain $\widetilde{O}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$, and replace disjoint two-point constructions with a symmetric family of hard instances compared against a common all-equal reference instance $\theta$ via a multiplicative change-of-measure inequality and stopped martingale concentration, thereby characterizing the exploration profile of near-optimal algorithms and proving matching lower bounds and non-adaptivity even when optimal arm sets overlap.**

## Method

### Overall Architecture
As a purely theoretical learning-theory study on the class $\Xi_{K,A}$ of $K$-armed stochastic bandits with $A$ optimal arms, the paper builds a four-stage analytical framework. First, it refines the regret analysis of sub-sampling (SMOSS) through a three-event decomposition to obtain a full-range upper bound. Second, it introduces an all-equal reference instance $\theta$ and a multiplicative change-of-measure technique to prove a near-matching minimax lower bound for $A>K/4$. Third, it uses stopped-time trajectory comparisons against $\theta$ to bound the exploration profile of any near-optimal algorithm, establishing non-adaptivity across both $A+B\le K$ and the previously unresolved $A+B>K$ regime. Finally, it leverages the lower envelope of the same exploration profile to prove an inherent separation between expected and high-probability regret.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Problem Setup: K-Armed Bandits with A Optimal Arms Ξ_{K,A}<br/>Unknown means r: A → [0,1], 1-sub-Gaussian noise, horizon T"] --> B["Three-Event Sub-Sampling Upper Bound<br/>SMOSS draws L arms; isolate zero-regret all-optimal event E_opt"]
    B --> C["All-Equal Reference & Multiplicative Change-of-Measure Lower Bound<br/>Compare symmetric family V_A against θ, overcoming two-point overlap"]
    C --> D["Exploration-Profile Non-Adaptivity Proof<br/>Stopped-time tail bounds on θ resolve the A+B > K regime"]
    D --> E["Expected vs. High-Probability Regret Separation<br/>Expected-optimal policies incur Ω~(√T) regret with prob. Ω((K-A)/K)"]
    E --> F["Full-Range Minimax Characterization: Θ~((K-A)/√(KA) · √T)<br/>Knowledge of A up to polylog factors is necessary"]
```

### Key Designs

**1. Three-Event Sub-Sampling Upper Bound: Exploiting Zero Regret on All-Optimal Subsets**

Prior analyses of SMOSS (Zhu & Nowak, 2020; De Heide et al., 2021) partitioned the random subset $\mathcal{B}\subseteq\mathcal{A}$ of size $L$ into only two events: missing all optimal arms ($\mathcal{E}_{\mathrm{miss}}$) versus capturing at least one optimal arm ($\mathcal{E}_{\mathrm{sub}}\cup\mathcal{E}_{\mathrm{opt}}$), charging the full $O(\sqrt{LT})$ MOSS regret to the entire latter event. When $A$ approaches $K$, this bound is loose because it ignores draws containing no suboptimal arms at all. Keeping SMOSS unchanged—uniformly sampling $L$ distinct arms without replacement with $L=\min\{K-A+1, \lceil\log(2T)/\log(K/(K-A))\rceil\}$ for $A\le K/2$ and $L=\min\{K-A+1, \lceil\log_2 T+1\rceil\}$ for $A>K/2$, then running MOSS for $T$ rounds—the authors split the sample space into three disjoint events: all-suboptimal ($\mathcal{E}_{\mathrm{miss}}$), mixed ($\mathcal{E}_{\mathrm{sub}}$), and all-optimal ($\mathcal{E}_{\mathrm{opt}}$).

This refinement immediately sharpens the regret bound. The subset size $L$ ensures $\mathbb{P}[\mathcal{E}_{\mathrm{miss}}]\le (2T)^{-1}$, contributing at most $1/2$ to expected regret. On $\mathcal{E}_{\mathrm{opt}}$, every arm in $\mathcal{B}$ is optimal, so regret is identically zero. Only the mixed event $\mathcal{E}_{\mathrm{sub}}$ incurs the $O(\sqrt{LT})$ MOSS regret, and a union bound over the $K-A$ suboptimal arms yields $\mathbb{P}[\mathcal{E}_{\mathrm{sub}}\cup\mathcal{E}_{\mathrm{miss}}]\le \min\{1, L(K-A)/K\}$. Combining these bounds gives:

$$\mathrm{Regret}(T)\le C\sqrt{LT}\min\left\{1,\frac{L(K-A)}{K}\right\}+\frac{1}{2}=\widetilde{O}\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$$

This recovers the classical $\widetilde{O}(\sqrt{KT/A})$ rate when $K-A=\Omega(K)$ while shaving off a full $(K-A)/K$ factor whenever $K-A=o(K)$.

**2. All-Equal Reference & Multiplicative Change-of-Measure Lower Bound: Overcoming Overlapping Optima**

For $1\le A\le K/4$, a standard Le Cam two-point construction with disjoint optimal arm sets still yields the $\widetilde{\Omega}(\sqrt{KT/A})$ lower bound (Theorem 5.1). Once $A>K/2$, however, any two instances in $\Xi_{K,A}$ share at least one optimal arm, rendering two-point arguments ineffective. To bypass this barrier, the authors construct a symmetric family $\mathcal{V}_A$ of $\binom{K}{K-A}$ Gaussian bandit instances, where each $\mu\in\mathcal{V}_A$ assigns mean $1/2$ to $A$ optimal arms and $1/2-\Delta$ to $K-A$ suboptimal arms, and compare every $\mu\in\mathcal{V}_A$ against a single all-equal reference instance $\theta$ whose arms all have mean $1/2$.

The key analytical engine is a multiplicative change-of-measure inequality (Proposition 5.3): for any probability measures $\mathbb{P}\ll\mathbb{Q}$, bounded random variable $X\in[0,b]$, threshold $\gamma\in\mathbb{R}$, and log-likelihood ratio $L=\log(\mathrm{d}\mathbb{P}/\mathrm{d}\mathbb{Q})$,

$$\mathbb{E}_{\mathbb{Q}}[X]\ge e^{-\gamma}\big(\mathbb{E}_{\mathbb{P}}[X]-b\mathbb{P}[L>\gamma]\big)$$

Applying this with $\mathbb{P}=\mathbb{P}_\theta$, $\mathbb{Q}=\mathbb{P}_\mu$, and $X_\mu$ equal to the total pulls on $\mathcal{A}^{\mathrm{sub}}(\mu)$, the authors control the tail $\mathbb{P}_\theta[L>\gamma]$ via a sub-Gaussian supermartingale bound. Choosing $\Delta=(\sqrt{T\log K})^{-1}$ and $\beta=2\Delta\sqrt{T\log K}=2$ keeps the tail error at most $1/K^2$ with a constant multiplicative factor $e^{-\gamma}=\Omega(1)$. Averaging over all $\binom{K}{K-A}$ instances in $\mathcal{V}_A$ exploits symmetry under $\theta$: each arm appears as suboptimal in $\binom{K-1}{K-A-1}$ instances and total pulls sum to $T$, so the average suboptimal pull count is at least $\frac{K-A}{K}T-\frac{T}{K^2}=\Omega\!\left(\frac{K-A}{K}T\right)$. Taking the maximum over $\mathcal{V}_A$ and multiplying by $\Delta$ establishes $\sup_{\mu\in\mathcal{V}_A}\mathrm{Regret}_\mu(T)=\widetilde{\Omega}\!\left(\frac{K-A}{K}\sqrt{T}\right)$ (Theorem 5.2), matching Theorem 4.1 up to logarithmic factors across all $1\le A\le K-1$.

**3. Exploration-Profile Non-Adaptivity Proof: Resolving $A+B>K$ via Stopped-Time Tail Constraints**

SMOSS requires knowing $A$ (when $A\le K/2$) to calibrate the subset size $L$. Prior non-adaptivity proofs (De Heide et al., 2021) relied on disjoint optimal sets and Pinsker/TV change-of-measure, restricting them to $B\le K-A$ (i.e., $A+B\le K$, reproduced in Theorem 6.1). When $A+B>K$ (specifically $K/2\le A\le K-1$ and $K-A\le B\le K/2$), any pair of instances from $\Xi_{K,A}$ and $\Xi_{K,B}$ necessarily overlaps on optimal arms.

The authors resolve this regime by proving that near-optimality on $\Xi_{K,A}$ enforces a highly restrained, non-uniform exploration profile on the common all-equal reference instance $\theta$. For any subset $\mathcal{S}$ of size $K-A$, defining the stopping time $\tau_{\mathcal{S}}=\inf\{t\in[T]: N_{\mathcal{S}}(t)=m\}\wedge T$ and testing against the perturbed instance $\nu_{\mathcal{S}}\in\Xi_{K,A}$ (lowering means on $\mathcal{S}$ by $\Delta=(4\sqrt{m\ell})^{-1}$) via stopped supermartingale concentration and Proposition 5.3 yields the exploration upper bound of Lemma 6.4 / Lemma C.1:

$$\mathbb{P}_{\theta}\big[N_{\mathcal{S}}(T)\ge m\big]\le \exp(-\ell)+8\Gamma\frac{K-A}{K}\sqrt{\frac{T\ell}{m}}$$

Partitioning any $B$-arm target set $\mathcal{U}$ into $q=\lceil B/(K-A)\rceil$ blocks of size at most $K-A$ and aggregating their square-root tails (Lemma C.3) shows that under $\theta$, the learner pulls $\mathcal{U}$ at most $m=\widetilde{O}(TB^2/K^2)$ times with probability at least $1/2$. By contrast, near-optimality on $\Xi_{K,B}$ requires pulling any fixed $B$-arm set at least $\widetilde{\Omega}(TB/K)$ times with high probability (Lemma C.2), creating an irreconcilable mismatch whenever $B\ll K$. Promoting the arms in $\mathcal{U}$ by $\Delta=(4\sqrt{m+1})^{-1}$ to form $\nu\in\Xi_{K,B}$ and transferring the stopped-time event via Pinsker's inequality proves that any near-optimal algorithm on $\Xi_{K,A}$ suffers $\widetilde{\Omega}\!\left(\frac{\sqrt{KA}}{B\Gamma_{K,T}}\sqrt{T}\right)$ regret on $\nu$ (Theorem 6.2)—a multiplicative $\widetilde{\Omega}(\sqrt{A/B})$ loss over the minimax rate on $\Xi_{K,B}$.

**4. Expected vs. High-Probability Regret Separation: Impossibility of High-Probability Speedup**

In standard $K$-armed bandits, UCB-style algorithms achieve minimax-optimal expected regret alongside high-probability bounds scaling only with $\mathrm{polylog}(\delta^{-1})$. Appendix D (Theorem D.1) proves that no such guarantee is possible for $A>K/2$ when $K-A=o(K)$. Using the lower envelope of Lemma C.1, any policy achieving expected regret at most $\Gamma\frac{K-A}{K}\sqrt{T}$ on $\Xi_{K,A}$ must have some $(K-A)$-arm subset $\mathcal{S}$ satisfying $\mathbb{P}_\theta[N_{\mathcal{S}}(T)\ge m]\ge \frac{K-A}{2K}$ at scale $m=\Theta(T/(\Gamma^2\ell))$. Transferring this event via stopped-time multiplicative change-of-measure to the instance $\mu\in\Xi_{K,A}$ that lowers $\mathcal{S}$ by $\Delta=(4\sqrt{m\ell})^{-1}$ proves that pseudo-regret $R(T)$ exceeds $\frac{c_0}{8\sqrt{2}}\frac{\sqrt{T}}{\Gamma\ell}$ with probability at least $\frac{K-A}{32K}$, ruling out any $\widetilde{O}\!\left(\frac{K-A}{K}\sqrt{T}\cdot\mathrm{polylog}(\delta^{-1})\right)$ high-probability bound.

### A Worked Example
Consider $K=1000$, $A=999$ (a single suboptimal arm), and horizon $T=10^6$. Because $A>K/2$, SMOSS sets the subsample size to $L=\min\{K-A+1, \lceil\log_2 T+1\rceil\}=\min\{2, 21\}=2$, uniformly drawing just two arms without replacement and running MOSS on them.

- **Event $\mathcal{E}_{\mathrm{miss}}$ (0 optimal arms sampled)**: Probability is strictly $0$ since only one suboptimal arm exists.
- **Event $\mathcal{E}_{\mathrm{opt}}$ (2 optimal arms sampled)**: Occurs with probability $998/1000=0.998$, yielding exactly $0$ regret throughout all $T$ rounds.
- **Event $\mathcal{E}_{\mathrm{sub}}$ (1 optimal + 1 suboptimal arm)**: Occurs with probability $2/1000=0.002$, incurring $O(\sqrt{2T})=O(\sqrt{T})$ conditional regret from MOSS.

Whereas earlier analyses lumped $\mathcal{E}_{\mathrm{opt}}$ and $\mathcal{E}_{\mathrm{sub}}$ together into an $O(\sqrt{T})$ upper bound, isolating $\mathcal{E}_{\mathrm{opt}}$ immediately reduces expected regret to $0.002\times O(\sqrt{T})=O(\sqrt{T}/K)$. The same example makes the high-probability separation concrete: whenever the $0.002$-probability event $\mathcal{E}_{\mathrm{sub}}$ occurs, the realized pseudo-regret on that run remains $\Omega(\sqrt{T})$ rather than $O(\sqrt{T}/K)$.

## Key Experimental Results

This is a purely theoretical learning-theory paper with no empirical datasets or numerical simulations. The tables below synthesize the paper's core minimax theorems, non-adaptivity bounds, and tightness constructions.

### Main Results
Comparison of minimax regret upper bounds, lower bounds, and high-probability guarantees for $K$-armed bandits with $A$ optimal arms ($1\le A\le K-1$, $T\ge K$):

| Regime / Theorem | Conditions | Ours | Prev. SOTA (Zhu & Nowak 2020; De Heide et al. 2021) | Gain |
|---|---|---|---|---|
| Expected Regret Upper Bound (Theorem 4.1, SMOSS) | $1\le A\le K-1, T\ge K$ | $\widetilde{O}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$ | $\widetilde{O}\!\left(\sqrt{\frac{KT}{A}}\right)$ | Shaves off a full $\frac{K-A}{K}$ factor when $K-A=o(K)$ |
| Minimax Lower Bound (Theorem 5.1) | $1\le A\le K/4, T\ge (K-A)/A$ | $\widetilde{\Omega}\!\left(\sqrt{\frac{KT}{A}}\right)$ | $\Omega\!\left(\sqrt{\frac{KT}{A}}\right)$ | Covers small-$A$ regime |
| Minimax Lower Bound (Theorem 5.2) | $A>K/4, T\ge 4/\log K$ | $\widetilde{\Omega}\!\left(\frac{K-A}{K}\sqrt{T}\right)$ | Missing (two-point fails for $A>K/2$) | First matching lower bound in the large-$A$ regime |
| Full-Range Minimax Rate | $1\le A\le K-1, T\ge K$ | $\widetilde{\Theta}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$ | Tight only when $K-A=\Omega(K)$ | Complete minimax characterization up to polylog factors |
| High-Probability Lower Bound (Theorem D.1) | $A>K/2$, expected regret $\le \Gamma\frac{K-A}{K}\sqrt{T}$ | $\mathbb{P}\!\left(R(T)\ge \frac{c_0}{8\sqrt{2}}\frac{\sqrt{T}}{\Gamma\ell}\right)\ge \frac{K-A}{32K}$ | Uncharacterized | First formal separation between expected and high-probability regret |

### Ablation Study
Breakdown of non-adaptivity regimes and exploration-profile envelope tightness established in Section 6 and Appendix C:

| Config / Proof Mechanism | Metric / Theoretical Bound | Note |
|---|---|---|
| Non-Adaptivity (Theorem 6.1, Two-Point + TV) | $\mathrm{Regret}_{\nu}(T)\ge \Omega\!\left(\frac{\sqrt{KA}}{B\Gamma_{K,T}}\sqrt{T}\right)$ | Applies to $B\le \min\{A/(8\Gamma_{K,T}), K-A\}$ ($A+B\le K$); $\widetilde{\Omega}(\sqrt{A/B})$ multiplicative loss |
| Non-Adaptivity (Theorem 6.2, Reference $\theta$ + Profile) | $\mathrm{Regret}_{\nu}(T)\ge \widetilde{\Omega}\!\left(\frac{\sqrt{KA}}{B\Gamma_{K,T}}\sqrt{T}\right)$ | Applies to $K/2\le A\le K-1,\; K-A\le B\le K/2$ ($A+B>K$); removes $A+B\le K$ barrier |
| Exploration Profile Envelope (Lemma C.1) | $\widetilde{\Omega}\!\left(\frac{K-A}{K}\right)\le q_{\mathtt{Alg}}(m)\le \widetilde{O}\!\left(\frac{K-A}{K}\sqrt{\frac{T}{m}}\right)$ | Bounds max tail prob. $\mathbb{P}_\theta[N_{\mathcal{S}}(T)\ge m]$ over $|\mathcal{S}|=K-A$ for $A\ge K/2$ |
| Envelope Tightness (Appendix C.2, Algorithm 2) | Lower envelope attained by SMOSS; upper envelope attained by randomized-bias SMOSS (Alg. 2) | Proves both sides of Lemma C.1 are unimprovable up to polylog factors for $m\le T/2$ |

### Key Findings
- **Unified full-range scaling law**: The factor $\frac{K-A}{\sqrt{KA}}$ seamlessly interpolates between two distinct regimes—classical $\sqrt{K/A}$ acceleration when optimal arms are scarce ($A\ll K$) and linear $(K-A)/K$ shrinkage when suboptimal arms are scarce ($K-A\ll K$).
- **Incompatible exploration profiles drive non-adaptivity**: Under the all-equal reference instance $\theta$, near-optimality on $\Xi_{K,A}$ caps exploration on any $B$-arm set at $\widetilde{O}(TB^2/K^2)$, whereas near-optimality on $\Xi_{K,B}$ demands at least $\widetilde{\Omega}(TB/K)$ pulls; when $B\ll K$, these requirements cannot coexist, making knowledge of $A$ up to $\widetilde{O}(1)$ factors unavoidable.
- **Inherent variance cost of optimal expected regret**: Theorem D.1 shows that the failure to achieve high-probability $\widetilde{O}((K-A)\sqrt{T}/K)$ regret is not an artifact of SMOSS's random sub-sampling, but an information-theoretic barrier faced by every expected-regret-optimal policy.

## Highlights & Insights
- **Minimalist three-event refinement with maximal payoff**: Rather than inventing a more complex algorithm, the authors keep SMOSS intact and simply separate the zero-regret all-optimal event $\mathcal{E}_{\mathrm{opt}}$ from the mixed event $\mathcal{E}_{\mathrm{sub}}$, shaving off a full $(K-A)/K$ factor to match the minimax lower bound.
- **All-equal reference instance + multiplicative change of measure as a reusable lower-bound template**: Whenever overlapping optimal arms invalidate Le Cam two-point constructions, anchoring a symmetric family of hard instances to a single uniform reference instance $\theta$ and controlling stopped log-likelihood ratios via sub-Gaussian supermartingales cleanly extracts worst-case online lower bounds.
- **Tight two-sided exploration-profile characterization**: Lemma C.1 unifies the proofs of both large-$A$ non-adaptivity (Theorem 6.2) and expected-vs-high-probability separation (Theorem D.1), and the explicit upper-envelope construction (Algorithm 2) confirms that these tail bounds are tight up to logarithmic factors.

## Limitations & Future Work
- **Remaining polylogarithmic gaps**: Both the minimax characterization $\widetilde{\Theta}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$ and the non-adaptivity bounds hide $\mathrm{polylog}(K,T)$ factors (e.g., $\sqrt{\log K}$ from uniform tail control over $\mathcal{V}_A$ and $\log T$ from SMOSS's subsample size $L$); closing these to exact $\Theta(\cdot)$ rates remains open.
- **Pareto-optimal adaptive algorithms**: Since simultaneous minimax optimality across well-separated $A$ and $B$ is impossible, designing a pointwise Pareto-optimal algorithm with respect to the new full-range rate $\frac{K-A}{\sqrt{KA}}\sqrt{T}$ is left for future work (Remark 6.3).
- **Scope and lack of empirical validation**: The study is restricted to unstructured finite-armed stochastic bandits with 1-sub-Gaussian noise and includes no synthetic simulations to inspect constant factors; extending the framework to contextual or linear bandits with multiple optimal arms remains unexplored.
- **Structural necessity of sub-sampling**: While Lemma 6.4 shows that near-optimal policies must explore non-uniformly when $A$ is close to $K$, precisely characterizing which aspects of sub-sampling behavior are necessary for minimax optimality is still open (Remark 6.5).

## Related Work & Insights
- **vs Zhu & Nowak (2020) / De Heide et al. (2021)**: Both prior works introduced SMOSS-style sub-sampling with $\widetilde{O}(\sqrt{KT/A})$ regret, matching lower bounds for $K-A=\Omega(K)$, and non-adaptivity for $A+B\le K$. This paper keeps the same SMOSS algorithm but sharpens the upper bound to $\widetilde{O}\!\left(\frac{K-A}{\sqrt{KA}}\sqrt{T}\right)$ and fills in both the $A>K/4$ minimax lower bound and the $A+B>K$ non-adaptivity regime.
- **vs Degenne & Koolen (2019) / Garivier & Kaufmann (2021) / Ji et al. (2026)**: The first two introduced event-based multiplicative change-of-measure inequalities for pure exploration with overlapping hypotheses, and Ji et al. (2026) applied them with combinatorial averaging to offline MABs with multiple optima under uniform behavior policies. This paper extends the technique to adaptive online bandits using stopped sub-Gaussian martingales, unlocking both minimax lower bounds and exploration-profile bounds.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces an elegant all-equal reference and stopped-time multiplicative change-of-measure framework that overcomes the fundamental two-point barrier under overlapping optimal arms.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Purely theoretical with no numerical simulations, but backed by a thorough proof suite including tight envelope constructions (Algorithm 2) and a high-probability separation theorem.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear organization with intuitive proof overviews before technical appendices and rigorous, self-contained derivations.
- Value: ⭐⭐⭐⭐☆ Completes the full-range minimax and non-adaptivity picture for bandits with multiple optimal arms while contributing a versatile lower-bound toolkit for online learning with overlapping optima.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Bellman-Centric Learning: Near-Optimal Regret for Linear Bandits with Memory](bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory.md)
- [\[ICLR 2027\] Uniform Discrete Diffusion Models Are Minimax Optimal for Estimating Distributions with Small Effective Support Size](uniform_discrete_diffusion_models_are_minimax_optimal_for_estimating_distributio.md)
- [\[ICLR 2027\] Arbitrary-Accuracy Neural Approximation with Optimal Neuron Count and Optimal Bit Complexity](arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi.md)
- [\[ICLR 2027\] Classification with Abstention under Class-Conditional Error Constraints: Minimax Rate and Algorithm](classification_with_abstention_under_class-conditional_error_constraints_minimax.md)
- [\[ICLR 2027\] Optimal VC Dimension of Contrastive Learning With Margin](optimal_vc_dimension_of_contrastive_learning_with_margin.md)

</div>

<!-- RELATED:END -->

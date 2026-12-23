---
title: >-
  [Paper Note] Vanilla Policy Optimization Is Both Optimal and Differentially Private for Stochastic Contextual Bandits
description: >-
  [ICLR 2027][Reinforcement Learning][Contextual Bandits] Shows that vanilla exponential-weights policy optimization with offline regression achieves near-optimal regret without explicit exploration bonuses, and extends via geometric batching to differentially private contextual bandits with no cross-epoch composition cost.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Contextual Bandits
  - Policy Optimization
  - Differential Privacy
date: 2026-12-19
content_hash: 27a42a26b055baf1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/vanilla_policy_optimization_is_both_optimal_and_differentially_private_for_stoch/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/vanilla_policy_optimization_is_both_optimal_and_differentially_private_for_stoch/) for clean math rendering, diagrams, and cross-venue search.

# Vanilla Policy Optimization Is Both Optimal and Differentially Private for Stochastic Contextual Bandits

**Conference**: ICLR 2027  
**arXiv**: [2609.33888](https://arxiv.org/abs/2609.33888)  
**OpenReview**: [https://openreview.net/forum?id=Zg9n4ZJAHg](https://openreview.net/forum?id=Zg9n4ZJAHg)  
**Code**: [https://github.com/alex-rbch/private-contextual-bandits](https://github.com/alex-rbch/private-contextual-bandits)  
**Area**: Reinforcement Learning  
**Keywords**: Contextual Bandits, Policy Optimization, Differential Privacy, Offline Regression Oracle, Regret Bounds  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/vanilla_policy_optimization_is_both_optimal_and_differentially_private_for_stoch/](https://en.papernotes.org/ICLR2027/reinforcement_learning/vanilla_policy_optimization_is_both_optimal_and_differentially_private_for_stoch/)  

## TL;DR
This paper proves that vanilla exponential-weights policy optimization driven by an offline regression oracle achieves near-optimal $\widetilde{O}(\sqrt{AT\log(|\mathcal{F}|/\delta)})$ regret in stochastic contextual bandits without explicit exploration bonuses, and combines geometric batching with single-use private regression to protect the entire sequence of released predictors and policies with no cross-epoch privacy composition cost.

## Background & Motivation
Stochastic contextual multi-armed bandits (CMAB) are a core abstraction for personalized recommendation and adaptive decision-making: in each round, a learner observes a context, chooses an action, and receives feedback only for the chosen action. To generalize across large or continuous context spaces, oracle-based reductions to offline supervised regression (such as FALCON, SquareCB, and RegCB) have become standard. Meanwhile, policy optimization (PO) via exponential weights has seen broad practical success in reinforcement learning, and Levy and Mansour (2026) recently showed that PO equipped with an explicit exploration bonus attains near-optimal regret for realizable stochastic CMAB.

Explicit exploration bonuses, however, create both computational and privacy bottlenecks. Computationally, evaluating a bonus built from historical action probabilities at a new context requires replaying past predictors, which becomes expensive over long horizons (up to $O(T^2)$ naively). For privacy, user contexts and outcomes often carry sensitive personal data; refitting a regression model on all past observations after every round repeatedly reuses each user's record and causes differential privacy (DP) loss to accumulate across rounds. Existing private contextual bandit methods largely focus on linear or kernel models under joint differential privacy (JDP), leaving open a lightweight private PO framework for general realizable function classes.

This tension raises two central questions: can vanilla policy optimization—without exploration bonuses or importance weighting—explore sufficiently on its own, and can it be made differentially private through offline private regression without sacrificing optimal regret? **Core idea: gradual exponential policy updates induce an implicit exploration mechanism that already achieves near-optimal regret, and pairing them with geometrically growing batches where each batch is fitted once by a private regression oracle and discarded yields $O(\log T)$ updates and full-transcript differential privacy with zero cross-batch composition overhead.**

## Method

### Overall Architecture
The paper builds a progression from vanilla policy optimization to batched, differentially private, and bonus-enhanced variants for stochastic CMAB under realizability. The base method (`VanillaPO`) refits an offline regression predictor each round and applies standard exponential weights; `Batched VanillaPO` groups rounds into geometrically doubling epochs, fitting one predictor per epoch from the preceding batch alone and deploying an averaged exponential-weights policy; replacing the regression oracle with a private oracle directly protects the complete sequence of released predictors and policies via post-processing; finally, a batched bonus-based variant and an $O(T\log T)$ historical-replay approximation (`BonusPO`) improve robustness under strong privacy noise.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Context Stream & Offline Regression Oracle"] --> B["Implicit Exploration in Vanilla Exponential Updates<br/>Gradual updates preserve early coverage"]
    B --> C["Geometric Batching & Averaged Mixture Policy<br/>Doubling epochs + O(A) uniform-index sampling"]
    C --> D["Composition-Free Differential Privacy<br/>Single DP fit per batch + post-processing"]
    D -->|Stronger privacy robustness| E["Batched Exploration Bonus & Historical Replay<br/>Cumulative-mass bonus + O(T log T) replay"]
    D -->|Lightweight prediction-only deployment| F["Output: Private Predictors & Policy Maps"]
    E --> F
```

### Key Designs

**1. Implicit Exploration in Vanilla Exponential Updates: Achieving near-optimal regret without explicit bonuses**

Conventional wisdom holds that policy optimization under bandit feedback requires explicit exploration bonuses or importance weighting to prevent suboptimal estimates from eliminating the best action too early. This paper analyzes standard vanilla PO (`Algorithm 1`): starting from the uniform policy $\pi_1(c,a)=1/A$, each round fits $\widehat{f}_t$ on all observations collected so far and updates $\pi_{t+1}(c,a)\propto \pi_t(c,a)\exp\{-\eta \widehat{f}_t(c,a)\}$. Under realizability ($f^\star \in \mathcal{F}$) and an offline regression accuracy bound $\sum_{s=1}^t \|\widehat{f}_t - f^\star\|_{\pi_s}^2 \le \mathrm{Err}_{\mathrm{orc}}(T,\delta)$, a tuned step size yields high-probability regret $\overline{R}_T = \widetilde{O}(\sqrt{AT(1+\mathrm{Err}_{\mathrm{orc}}(T,\delta/2))})$, which specializes to $\widetilde{O}(\sqrt{AT\log(|\mathcal{F}|/\delta)})$ for finite-class least-squares ERM.

The analytical engine is a late-round probability–error dichotomy (Lemma 13). Letting $\bar{\pi}_t$ be the average of the first $t$ policies and $S_t(c)=\sum_{r=1}^t \sum_a \bar{\pi}_r(c,a)(\widehat{f}_r(c,a)-f^\star(c,a))^2$ be the cumulative weighted squared error at context $c$, any suboptimal action beyond a gap-dependent burn-in period either has negligible probability or has its gap bounded by cumulative prediction error:

$$t-1 \gtrsim \frac{\log(AT)}{\eta \Delta(c,a)} \quad \Longrightarrow \quad \left[\pi_t(c,a) < \frac{1}{AT} \quad \text{or} \quad \Delta(c,a) \lesssim A\eta S_{t-1}(c)\right]$$

No explicit bonus is needed because gradual exponential updates keep both the optimal action and any suboptimal action at probability $\Omega(1/A)$ during the first $\sim 1/(\eta\Delta(c,a))$ rounds. That early exploration persists inside the average policies $\bar{\pi}_r$ even after current probabilities decay; consequently, if predictors keep underestimating a suboptimal action's loss gap, the resulting weighted squared error in $S_{t-1}(c)$ contradicts the regression oracle's accuracy guarantee. Partitioning action–round pairs into small-gap, large-gap early, and large-gap late regimes then delivers the near-optimal regret bound.

**2. Geometric Batching & Averaged Mixture Policy: Cutting regression calls and policy switches to $O(\log T)$**

Per-round refitting is computationally costly, forces frequent policy deployments, and repeatedly exposes user records. `Algorithm 2` (`Batched VanillaPO`) partitions the horizon into $M=\lceil\log_2(T+1)\rceil$ geometrically doubling epochs of length $B_m = 2^{m-1}$. At the start of epoch $m \ge 2$, the learner fits a single predictor $\widetilde{f}_m$ exclusively on the i.i.d. batch $\mathcal{S}_{m-1}$ from the previous epoch, discards $\mathcal{S}_{m-1}$, and holds the policy $\pi_m$ fixed throughout epoch $m$.

To preserve implicit exploration with a fixed predictor $\widetilde{f}_m$, the epoch policy averages the first $B_m$ exponential iterates generated from uniform initialization using $\widetilde{f}_m$:

$$\pi_m(c,a) = \frac{1}{B_m}\sum_{k=0}^{B_m-1}\frac{\exp\{-\eta_m k \widetilde{f}_m(c,a)\}}{\sum_{b\in\mathcal{A}}\exp\{-\eta_m k \widetilde{f}_m(c,b)\}}$$

Small values of $k$ spread mass nearly uniformly for exploration while large values concentrate mass on low-predicted-loss actions, preserving an inverse-probability bound $\pi_m(c,a)^{-1}\le eA(1+B_m\eta_m d_m(c,a))$. Crucially, sampling from $\pi_m(c_t,\cdot)$ never requires materializing all $B_m$ mixture components: the learner simply draws $K_t \sim \mathrm{Unif}\{0,\dots,B_m-1\}$ and samples from the single corresponding softmax distribution, reducing per-round work to $A$ predictor evaluations and $O(A)$ arithmetic while maintaining $\widetilde{O}(\sqrt{AT\,\mathrm{Err}_{\mathrm{orc}}^{\mathrm{batch}}(T,\delta)})$ regret.

**3. Composition-Free Differential Privacy: Protecting the full transcript with a single private fit per batch**

Standard online private learners pay a privacy composition penalty across updates. Because `Batched VanillaPO` uses disjoint batches, feeds each batch into at most one regression fit before discarding it, and constructs subsequent policies purely from released predictors and public parameters, substituting an $(\varepsilon_{\mathrm{priv}}, \delta_{\mathrm{priv}})$-DP regression oracle makes the entire released transcript $\mathcal{M}(z) = ((\widetilde{f}_m, \pi_m))_{m=2}^M$ satisfy $(\varepsilon_{\mathrm{priv}}, \delta_{\mathrm{priv}})$-DP with no composition factor in the number of epochs $M=O(\log T)$.

The proof (Lemma 21) fixes two neighboring streams differing in a single user record within epoch $j$. Conditioning on all prior learner randomness and action-selection seeds in epoch $j$, the batch $\mathcal{S}_j$ differs in at most one row; hence the single oracle call producing $\widetilde{f}_{j+1}$ is $(\varepsilon_{\mathrm{priv}}, \delta_{\mathrm{priv}})$-DP, and all later policies, interactions, and fresh oracle fits constitute randomized post-processing of $\widetilde{f}_{j+1}$. For a finite realizable class $\mathcal{F}$, instantiating the oracle with the exponential mechanism yields pure $\varepsilon_{\mathrm{priv}}$-DP (and pure JDP via the billboard model) with regret $\widetilde{O}(\sqrt{AT\log(|\mathcal{F}|/\delta)}(1+\varepsilon_{\mathrm{priv}}^{-1/2}))$. The same blueprint directly privatizes other single-batch oracle CMAB algorithms such as FALCON, SquareCB, and FastCB.

**4. Batched Exploration Bonus & Historical Replay: Improving empirical robustness under strong privacy noise**

Although vanilla PO is theoretically optimal, heavy privacy noise can severely perturb predicted losses and mislead prediction-only updates. The authors therefore adapt the exploration-bonus method of Levy and Mansour (2026) into a batched private algorithm (`Algorithm 3`): within each epoch, it forms an auxiliary sequence of $B_m$ policies using centered predicted gaps $d_m(c,a)$ minus a bonus $b_{m,s}(c,a)=\min\{1, \frac{2\Lambda_m}{1+N_{m,s-1}(c,a)}\}$ that decays with accumulated auxiliary probability $N_{m,s-1}(c,a)$, clips the adjusted loss at zero, applies exponential updates, and deploys their average—retaining both $\widetilde{O}(\sqrt{AT\,\mathrm{Err}_{\mathrm{orc}}^{\mathrm{batch}}(T,\delta)})$ regret and composition-free DP.

Because unrolling $B_m$ auxiliary steps per context costs $O(T^2)$ overall, the empirical study introduces an $O(T\log T)$ historical-replay approximation (`BonusPO`): at a context $c$ in batch $m$, it replays the $m-1$ previously released private predictors $\widehat{f}_{j+1}(c,a)$, weighting each exponential update and cumulative action-mass increment $D_j(a)$ by the batch length $B_j$. With only $O(\log T)$ epochs, per-round evaluation drops to $O(A\log T)$, and since replay uses only released private predictors, privacy is strictly preserved by post-processing.

### Loss & Training
In the theoretical finite-class setting, the non-private oracle uses least-squares ERM, while the pure $\varepsilon_{\mathrm{priv}}$-DP oracle uses the exponential mechanism $\mathbb{P}(\widetilde{f}=f\mid \mathcal{S})\propto \exp\{-\varepsilon_{\mathrm{priv}} L_{\mathcal{S}}(f)/2\}$, achieving batch error bound $\mathrm{Err}_{\mathrm{orc}}^{\mathrm{batch}}(T,\delta)=(10+4/\varepsilon_{\mathrm{priv}})\log(4|\mathcal{F}|M/\delta)$.

For continuous parametric experiments, all methods use normalized regularized linear or logistic regression with L2 penalty $\frac{\lambda}{2}\|\theta\|_2^2$. The quadratic oracle attains $(\varepsilon,\delta)$-DP via sufficient-statistic perturbation, splitting the zCDP budget evenly between Gaussian noise added to the Gram matrix $G_j=X_j^\top X_j$ and $q_j=X_j^\top y_j$. The logistic oracle attains pure $\varepsilon$-DP via objective perturbation (Chaudhuri et al., 2011) solved numerically with L-BFGS. Confidence-radius baselines (LinUCB, RegCB, AdaCB) under the logistic oracle must split their privacy budget equally between the predictor and a separate Gaussian Gram-matrix release, whereas prediction-only methods (VanillaPO, BonusPO, SquareCB, FastCB) devote the full budget to the predictor.

## Key Experimental Results

### Main Results
The paper validates its contributions theoretically (Theorems 3, 4, 7, 22 and Corollary 8) and empirically on 100 deduplicated OpenML multiclass classification datasets ($T \in [10^3, 89{,}640]$ examples, $A \in [2, 10]$ classes) across 5 privacy regimes (non-private and $\varepsilon \in \{8, 4, 2, 1\}$ with $\delta=10^{-5}$) and 10 random seeds (4,000,000 total runs), measured by progressive-validation loss $L_{\mathrm{PV}}(t) = \frac{1}{t}\sum_{s=1}^t \ell_s(a_s)$.

| Algorithm | Regression Calls / Policy Switches | Explicit Bonus / Radius | Finite-Class High-Prob. Regret | Privacy Guarantee |
|-----------|------------------------------------|-------------------------|--------------------------------|-------------------|
| VanillaPO (Alg. 1) | $T$ / $T$ | None | $\widetilde{O}(\sqrt{AT\log(\|\mathcal{F}\|/\delta)})$ | Non-private |
| Batched VanillaPO (Alg. 2) | $O(\log T)$ / $O(\log T)$ | None | $\widetilde{O}(\sqrt{AT\log(\|\mathcal{F}\|/\delta)})$ | Non-private |
| Private Batched VanillaPO | $O(\log T)$ / $O(\log T)$ | None | $\widetilde{O}(\sqrt{AT\log(\|\mathcal{F}\|/\delta)}(1+\varepsilon_{\mathrm{priv}}^{-1/2}))$ | Pure $\varepsilon_{\mathrm{priv}}$-DP (no composition) |
| Private Batched BonusPO (Alg. 3) | $O(\log T)$ / $O(\log T)$ | Cumulative-mass bonus | $\widetilde{O}(\sqrt{AT\log(\|\mathcal{F}\|/\delta)}(1+\varepsilon_{\mathrm{priv}}^{-1/2}))$ | Pure $\varepsilon_{\mathrm{priv}}$-DP (no composition) |
| Prior Private Linear CB (Shariff & Sheffet, 2018) | Every round | Elliptical confidence radius | Linear models only | Approximate JDP |

Across the 100 OpenML datasets (Figure 2 pairwise win rates on mean final $L_{\mathrm{PV}}$; Figure 1 and Appendix H.5 learning curves), methods consistently separate into three tiers under privacy:

| Tier | Algorithm | Private Releases Needed | Strong Privacy $(\varepsilon=1, \delta=10^{-5})$ Behavior | Aggregate Win Rate (100 Datasets) |
|------|-----------|-------------------------|-----------------------------------------------------------|-----------------------------------|
| Reference | Supervised (full feedback) | Predictor only | Best reference; degrades least as privacy tightens | Full-feedback upper reference |
| Tier 1 (Strongest Bandit) | **BonusPO** (historical replay) | Predictor only | Closest to Supervised; clear lead on OpenML 901, 1462, 41027, 44743 | Beats every competing bandit method on roughly **70%–95%** of datasets |
| Tier 2 (Competitive Middle) | **VanillaPO**, SquareCB, FastCB | Predictor only | Comparable performance; graceful degradation, clearly ahead of Tier 3 | Broadly comparable among themselves; consistently beat Tier 3 |
| Tier 3 (Noise-Sensitive) | LinUCB, RegCB, AdaCB | Predictor + private Gram matrix | Degrades substantially under strong privacy (AdaCB slightly better than LinUCB/RegCB) | Competitive non-privately, but consistently lags under DP |

### Ablation Study
The empirical suite systematically examines the role of explicit exploration (`VanillaPO` vs. `BonusPO`), policy update smoothness, privacy budget sweeping ($\varepsilon \in \{\infty, 8, 4, 2, 1\}$), and oracle choice (Table 1, Figures 1–6):

| Dimension | Configuration / Mechanism | Key Empirical Observation & Explanation |
|-----------|---------------------------|-----------------------------------------|
| Exploration Bonus | VanillaPO (no bonus) vs. BonusPO (historical replay) | BonusPO wins on 70%–95% of datasets both with and without privacy; even though bonuses are unnecessary for minimax regret, favoring under-selected actions hedges effectively against noisy private loss estimates |
| Update Smoothness & Radius Noise | Exponential updates (PO) vs. confidence radii (LinUCB / RegCB / AdaCB) | At $(\varepsilon,\delta)=(1,10^{-5})$, PO's gradual exponential updates dampen predictor noise, whereas confidence-radius baselines both split privacy budget to release Gram matrices and rely directly on noisy uncertainty radii |
| Privacy–Utility Trade-off | $\varepsilon$ tightened from $\infty \to 8 \to 4 \to 2 \to 1$ ($\delta=10^{-5}$) | Final $L_{\mathrm{PV}}$ rises monotonically for all methods, yet VanillaPO and BonusPO degrade gracefully with qualitatively unchanged learning dynamics; relative algorithm ranking stays stable across regimes |
| Regression Oracle | Quadratic (zCDP sufficient-statistic perturbation) vs. Logistic (pure $\varepsilon$-DP objective perturbation) | All methods except FastCB (logistic only) tune across both oracles and $\lambda \in 10^{\{-6,-4,-2,-1,0\}}$; prediction-only methods avoid budget splitting under logistic regression and achieve pure $\varepsilon$-DP |

### Key Findings
- **Theoretical optimality meets practical robustness**: VanillaPO confirms that bare exponential updates match SquareCB and FastCB empirically while achieving minimax-optimal regret, whereas adding the cumulative-mass bonus (`BonusPO`) delivers the strongest practical privacy–utility trade-off when private regression errors are substantial.
- **Confidence radii become a liability under strong DP**: LinUCB, RegCB, and AdaCB perform competitively in the non-private regime (with AdaCB slightly ahead), but fall to the bottom tier under privacy because releasing noisy Gram matrices both halves the logistic predictor's budget and corrupts elliptical confidence widths.
- **Graceful degradation and stable ordering**: Across both the 100-dataset aggregates (Figures 2–3) and the six detailed dataset trajectories (OpenML 901, 1489, 41027, 1462, 1560, 44743), tightening $\varepsilon$ increases loss smoothly without scrambling the relative hierarchy of algorithms.

## Highlights & Insights
- **Uncovering implicit exploration in vanilla PO**: The paper proves for the first time that standard exponential-weights policy optimization achieves near-optimal $\widetilde{O}(\sqrt{AT\log(|\mathcal{F}|/\delta)})$ regret in stochastic CMAB without bonuses or importance weighting. Its late-round probability–error dichotomy cleanly captures how gradual updates leave lasting coverage in historical average policies.
- **Geometric batching solves compute and privacy simultaneously**: Averaging fixed-predictor exponential iterates and sampling via a uniform index $K_t$ keeps per-round cost at $O(A)$ and oracle calls at $O(\log T)$, while fitting and discarding each batch once eliminates cross-epoch privacy composition entirely—a blueprint immediately transferable to FALCON, SquareCB, and other batched offline-oracle bandit methods.
- **Pragmatic bridge from theory to large-scale experiments**: Replacing the $O(T^2)$ exact batched bonus policy with an $O(T\log T)$ batch-weighted replay over the $O(\log T)$ released private predictors preserves exact post-processing privacy while delivering state-of-the-art empirical performance across 4 million runs.

## Limitations & Future Work
- **Strict theoretical assumptions**: All regret guarantees require i.i.d. stochastic contexts (no adversarial contexts), realizability ($f^\star \in \mathcal{F}$, no misspecification analysis), and exact policy updates; extending implicit exploration to misspecified or non-stationary settings remains open.
- **Gaps between practical implementations and exact theory**: The empirically dominant $O(T\log T)$ historical-replay `BonusPO` is a heuristic speedup of `Algorithm 3` without its own formal regret proof; similarly, logistic objective perturbation is solved numerically with L-BFGS (whereas the DP theorem assumes the exact minimizer), and the finite-class exponential mechanism does not guarantee computationally efficient sampling for arbitrary function classes.
- **Extension to multi-step reinforcement learning**: Lifting the implicit-exploration mechanism and composition-free single-batch private regression to episodic MDPs with general function approximation—improving upon $\widetilde{O}(T^{3/5})$ JDP rates without heavy coverability assumptions—is a natural next step.

## Related Work & Insights
- **vs. Levy & Mansour (2026) (Bonus PO)**: Prior work established near-optimal regret for offline-regression PO using an explicit historical-probability bonus at high computational cost and without privacy. This paper first shows the bonus is unnecessary for optimal regret, then develops a batched private version of the bonus algorithm and an $O(T\log T)$ replay variant that excels under strong privacy.
- **vs. FALCON / FALCON+ (Simchi-Levi & Xu, 2022) & SquareCB (Foster & Rakhlin, 2020)**: FALCON+ also uses geometrically doubling batches with single-batch offline regression but relies on inverse-gap weighting, while SquareCB uses online regression for adversarial contexts. This work demonstrates that averaged exponential updates match the optimal offline rate and remain competitive with (or, with bonuses, markedly superior to) inverse-gap methods under DP.
- **vs. Shariff & Sheffet (2018) & He & Zhou (2025, 2026) (Private Bandits & RL)**: Shariff and Sheffet obtain approximate JDP for linear contextual bandits; He and Zhou (2025) analyze private NPG sample complexity using two-action feedback per context, and He and Zhou (2026) achieve $\widetilde{O}(T^{3/5})$ JDP regret in general-function-approximation MDPs. This paper achieves $\widetilde{O}(\sqrt{T})$ regret with single-action feedback and central pure DP for the full released transcript under general realizable classes.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First proof that bare exponential-weights policy optimization attains near-optimal regret in stochastic contextual bandits without explicit bonuses, paired with a composition-free private batching framework.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Massive 4-million-run benchmark across 100 OpenML datasets and five privacy regimes, though aggregate quantitative results are presented primarily via win-rate heatmaps and curves rather than summary tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, intuitive proof overviews (the probability–error dichotomy and post-processing privacy proof), and thorough appendices covering all implementation details.
- Value: ⭐⭐⭐⭐⭐ Provides foundational theoretical justification for simple policy optimization in practice and a broadly reusable privacy-preserving reduction for real-world contextual decision systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Exploration via Feature Perturbation in Contextual Bandits](../../NeurIPS2025/reinforcement_learning/exploration_via_feature_perturbation_in_contextual_bandits.md)
- [\[ICML 2026\] Practical and Optimal Algorithm for Linear Contextual Bandits with Rare Parameter Updates](../../ICML2026/reinforcement_learning/practical_and_optimal_algorithm_for_linear_contextual_bandits_with_rare_paramete.md)
- [\[ICLR 2027\] Regret Analysis of Retry-Based Bandits](regret_analysis_of_retry-based_bandits.md)
- [\[NeurIPS 2025\] A Near-optimal, Scalable and Parallelizable Framework for Stochastic Bandits Robust to Adversarial Corruptions and Beyond](../../NeurIPS2025/reinforcement_learning/a_nearoptimal_scalable_and_parallelizable_framework_for_stoc.md)
- [\[ICLR 2027\] Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs](rate-optimal_algorithm_for_learning_adversarial_linear_cmdps.md)

</div>

<!-- RELATED:END -->

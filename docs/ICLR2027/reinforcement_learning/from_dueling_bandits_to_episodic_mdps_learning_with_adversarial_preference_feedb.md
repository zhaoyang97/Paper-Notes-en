---
title: >-
  [Paper Note] From Dueling Bandits to Episodic MDPs: Learning with Adversarial Preference Feedback
description: >-
  [ICLR 2027][Reinforcement Learning][Preference-Based RL] Formulates state-wise preference-based episodic MDPs with adversarial Borda losses, establishing minimax-optimal global optimization, closed-form policy optimization, and an H^{1/3} lower-bound separation for pair-dependent transitions.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Preference-Based RL
  - Dueling Bandits
  - Adversarial MDPs
date: 2026-12-19
content_hash: b1dfea3529d34a3d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb/) for clean math rendering, diagrams, and cross-venue search.

# From Dueling Bandits to Episodic MDPs: Learning with Adversarial Preference Feedback

**Conference**: ICLR 2027  
**arXiv**: [2507.11706](https://arxiv.org/abs/2507.11706)  
**OpenReview**: [https://openreview.net/forum?id=DTySOElXfw](https://openreview.net/forum?id=DTySOElXfw)  
**Area**: Reinforcement Learning  
**Keywords**: preference-based reinforcement learning, dueling bandits, adversarial MDPs, Borda score, minimax regret  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb/](https://en.papernotes.org/ICLR2027/reinforcement_learning/from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb/)  

## TL;DR
This paper introduces state-wise preference-based episodic MDPs with adversarial pairwise feedback under Borda-score losses, providing a minimax-optimal occupancy-measure algorithm, a closed-form policy optimization algorithm, and a matching lower bound showing that pair-dependent transitions enlarge the $T^{2/3}$ regret by an exact $H^{1/3}$ factor.

## Background & Motivation
Learning from relative preferences instead of numerical rewards is central to both dueling bandits and preference-based reinforcement learning (PbRL). Classic dueling bandit methods typically assume a Condorcet winner or a latent utility function, both of which break down when preferences are cyclic or inconsistent. Switching to the Borda winner guarantees a well-defined optimum for arbitrary preference matrices, yet dueling bandits remain stateless and cannot capture interactive ranking or recommendation interfaces where displaying a pair of items both elicits a click preference and shifts the user's subsequent context. Meanwhile, existing PbRL theory predominantly studies comparisons between full trajectories or trajectory segments, which differs fundamentally in feedback granularity, action space, and transition coupling and does not reduce to state-wise pairwise comparisons.

Lifting adversarial dueling bandits to episodic tabular MDPs introduces two sharp technical tensions. First, estimating a state's Borda scores requires uniformly random pairwise comparisons at that state, but dividing by a tiny state-visitation probability causes the estimator's second moment to explode; unlike stateless adversarial dueling bandits, one cannot draw the two arms independently from marginal distributions because the transition kernel depends on the ordered pair and independent draws alter next-state dynamics. Second, while online linear optimization over occupancy measures can achieve tight statistical bounds, solving a global convex program over all states in every episode is computationally expensive and difficult to extend to structured MDPs.

To bridge this gap, the authors formalize state-wise preference-based MDPs (state-wise PbMDPs) under Borda-score losses and establish both upper and lower regret bounds for known and unknown transitions. **Core idea: embed uniform exploration directly into the occupancy-measure polytope so FTRL iterates cancel inverse state-visitation weights for minimax-optimal $\widetilde{\Theta}((H^3SK)^{1/3}T^{2/3})$ regret, and complement it with a closed-form policy optimization method driven by a hybrid preference Q-estimator and dilated exploration bonuses.**

## Method

### Overall Architecture
The problem is modeled as a layered episodic tabular MDP with horizon $H$, $S$ states, and action space $\mathcal{A}=[K]\times[K]$ ($A=K^2$) consisting of ordered pairs of $K$ arms. Before episode $t$, an oblivious adversary fixes a preference matrix $\mathsf{P}_t(s,(i,j))$ at each state; when the learner selects pair $a=(a^{\mathrm{L}},a^{\mathrm{R}})$, it observes only a Bernoulli win outcome $o_t\sim\mathsf{Ber}(\mathsf{P}_t(s,a))$ and incurs the loss $\ell_t(s,a)=-\frac{1}{2}(b_t(s,a^{\mathrm{L}})+b_t(s,a^{\mathrm{R}}))$ induced by the shifted Borda score $b_t(s,i)=\frac{1}{K}\sum_{j=1}^K(\mathsf{P}_t(s,(i,j))-1)$.

The paper develops two parallel algorithmic pipelines and extends both to unknown transition kernels. The **global optimization** pipeline runs negative Shannon entropy FTRL over a restricted polytope of occupancy measures that enforces minimum uniform exploration, executing the induced policy directly and estimating Borda scores from uniform-comparison events. The **policy optimization** pipeline applies the performance difference lemma to run closed-form exponential-weights updates independently at every state, powered by a two-part preference Q-estimator and dynamic-programming exploration bonuses.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Episode start: kernel P / confidence set"] --> B["Global FTRL on restricted polytope<br/>solve on Ω_ρ and extract residual policy"]
    A --> C["Closed-form per-state policy optimization<br/>hybrid Q-estimator + dilated bonus"]
    B --> D["Execute policy with uniform exploration<br/>draw Z_t(s) and observe preference o_t"]
    C --> D
    D --> E["Single uniform-comparison Borda estimator<br/>build all-arm loss estimates from o_t"]
    E -->|Global path: divide by ρ q_t(s) or UCB| B
    E -->|Policy path: split immediate vs future trajectory| C
```

### Key Designs

**1. Single uniform-comparison Borda estimator: estimate all $K^2$ pair losses at a state from one random duel**

Because the learner receives only a binary comparison per visited state and cannot sample the two arms independently from marginals without distorting pair-dependent transitions, it must estimate losses directly from ordered-pair exploration. Exploiting the fact that the shifted Borda score is linear in the preference probabilities against a uniform opponent, whenever the learner triggers a uniform exploration draw $a_{t,s}\sim\mathsf{Unif}([K]\times[K])$ at a visited state $s$, it constructs an unbiased estimator for every arm $i\in[K]$ simultaneously from that single comparison:

$$\widehat{b}_t(s,i)=K\mathbbm{1}\bigl[a_{t,s}^{\mathrm{L}}=i\bigr]\bigl(o_t(s,a_{t,s}^{\mathrm{L}},a_{t,s}^{\mathrm{R}})-1\bigr)$$

Its conditional second moment is bounded by $K$ rather than $A=K^2$, keeping variance linear in the number of arms. Since all arm estimates share the same uniform comparison, this single primitive immediately yields unbiased loss estimates for all $K^2$ ordered pairs at state $s$ and serves as the foundation for both optimization pipelines.

**2. Global FTRL on a restricted polytope: internalize uniform exploration to cancel small visitation probabilities**

If an occupancy-measure FTRL algorithm mixes its output policy with uniform exploration only at execution time, the executed occupancy measure diverges from the FTRL iterate, preventing the stability weight $\widetilde{q}_t(s,a)$ from canceling the $1/\widetilde{q}_t(s)$ factor in the importance-weighted Borda estimator. Algorithm 1 avoids this mismatch by building exploration directly into the linear feasible set $\Omega_\rho=\{q\in\Omega:\forall(s,a),\ q(s,a)\ge\rho q(s)/A\}$ and running negative Shannon entropy FTRL over $\Omega_\rho$.

At execution time, the induced policy $\pi_t=\pi^{\widetilde{q}_t}$ is decomposed explicitly into $(1-\rho)\pi_t^{\mathrm{r}}+\rho/A$: at each visited state $s$, the learner flips a Bernoulli($\rho$) coin $Z_t(s)$, playing uniformly if $Z_t(s)=1$ and sampling from the residual policy $\pi_t^{\mathrm{r}}$ otherwise. Because this implements $\pi_t$ exactly, the executed occupancy measure equals $\widetilde{q}_t$. Defining $\widetilde{b}_t(s,i)=\mathbb{I}_t(s)Z_t(s)\widehat{b}_t(s,i)/(\rho\widetilde{q}_t(s))$ yields an unbiased estimator whose weighted second moment sums to at most $SK/\rho$ after $\widetilde{q}_t(s,a)$ cancels $1/\widetilde{q}_t(s)$. Projecting the comparator into $\Omega_\rho$ adds $\rho H^2 T$ bias, and balancing $\eta$ and $\rho$ achieves the minimax-optimal $O((H^3SK\log(SK))^{1/3}T^{2/3})$ regret.

**3. Closed-form per-state policy optimization: hybrid Q-function estimator and dilated exploration bonuses**

Solving a convex program over $\Omega_\rho$ in every episode scales poorly, so Algorithm 2 uses the performance difference lemma to update a pair distribution $\widetilde{\pi}_t(\cdot\mid s)$ at each state in closed form via exponential weights. Under preference feedback, however, the standard trajectory-sum Q-estimator breaks down because the two components of $Q^{\pi_t}(s,a;\ell_t)$ are observable under different events: the immediate loss $\ell_t(s,a)$ can be estimated for every pair $a$ whenever state $s$ is visited, whereas future losses $\widehat{L}_{t,h(s)+1}$ can only be estimated along the trajectory after $(s,a)$ is actually executed. The authors therefore design a split-indicator Q-estimator:

$$\widehat{Q}_t(s,a)=\frac{\mathbb{I}_t(s)\pi_t(a\mid s)\widehat{\ell}_t(s,a)+\mathbb{I}_t(s,a)\widehat{L}_{t,h(s)+1}}{q_t(s,a)+\delta}$$

In the tail sum $\widehat{L}_{t,h(s)+1}$, each future visited state $s_{t,j}$ uses the policy-averaged loss $\sum_{a'}\pi_t(a'\mid s_{t,j})\widehat{\ell}_t(s_{t,j},a')$ rather than evaluating $\widehat{\ell}_t$ at the realized pair $a_{t,j}$, eliminating conditional bias caused by reusing $a_{t,j}$ inside $\widehat{b}_t$. To resolve the mismatch between comparator visitation $q^{\pi^*}(s)$ and learner visitation $q_t(s)$, the algorithm subtracts a dynamic-programming bonus $M_t(s,a)=Q^{\pi_t}(s,a;m_t)$ with $m_t(s)=2\delta H\sum_a\widetilde{\pi}_t(a\mid s)/(q_t(s,a)+\delta)$, driving updates $\widetilde{\pi}_{t+1}(a\mid s)\propto\widetilde{\pi}_t(a\mid s)\exp(-\eta(\widehat{Q}_t(s,a)-M_t(s,a)))$ toward under-visited states and yielding $\widetilde{O}((H^4SK^3)^{1/3}T^{2/3})$ regret.

**4. Unknown-transition extensions and the pair-dependent lower-bound construction**

When transitions are unknown, both algorithms maintain epoch-updated Bernstein-style confidence sets $\mathcal{P}_{k_t}$ (or $\mathcal{C}_{k_t}$) for $P$. Global optimization (Algorithm 3) optimizes over extended triple occupancy measures $\mathcal{X}_\rho(\mathcal{P}_{k_t})$ and divides its Borda estimates by the upper confidence bound $u_t(s)=\max_{P'\in\mathcal{P}_{k_t}}q^{P',\pi_t}(s)$. Policy optimization (Algorithm 4) replaces $q_t(s,a)$ in the Q-estimator denominator with its upper confidence bound $\bar{q}_t(s,a)$, adds the confidence width $\bar{q}_t(s,a)-\underline{q}_t(s,a)$ to $m_t(s)$, and propagates bonuses backward with a $(1+1/H)$ dilation factor. In both cases, transition estimation contributes only $O(\sqrt{T})$ lower-order terms.

To establish optimality, Theorem 3 constructs $M=\Theta(S/H)$ parallel chains where the first $L=\Theta(H)$ layers contain informative states $x_{c,h}$: the only pairs that distinguish the hidden optimal arm $m\in\mathcal{K}_g$ are those involving bad arms in $\mathcal{K}_b$, yet playing any such pair immediately transitions the learner into penalty states $z_{c,h+1}$ that suffer constant excess loss across all final $R=\Theta(H)$ layers. Each informative comparison thus costs $\Omega(H)$ instead of $O(1)$, yielding an $\Omega(\min\{HT,(H^3SK)^{1/3}T^{2/3}\})$ lower bound. Contrasted with Appendix F's $\widetilde{\Theta}((H^2SK)^{1/3}T^{2/3})$ minimax rate for pair-independent transitions, this cleanly isolates the $H^{1/3}$ price of action-dependent state dynamics.

### Loss & Training
Neither algorithm involves neural network training; performance is governed by the learning rate $\eta$ and exploration rate $\rho$ (or $\gamma$). Under known transitions, global optimization sets $\eta=(\log(SA)/(T\sqrt{SK}))^{2/3}$ and $\rho=\min\{1/2,\sqrt{\eta SK}/H\}$, while policy optimization sets $\gamma=\min\{1/2,\Theta((SK^3\log A/(H^2T))^{1/3})\}$, $\delta=2\eta(K/\gamma+H)$, and $\eta\le 1/(9H^2)$. Unknown-transition variants start a new epoch whenever any state-action visit count doubles; global optimization intersects confidence sets across epochs to keep the FTRL feasible set nested, whereas policy optimization uses the current confidence set $\mathcal{C}_{k_t}$ directly.

## Key Experimental Results

### Main Results
The paper is primarily theoretical, complemented by Appendix G experiments on small known-transition instances of the lower-bound construction. The table below summarizes the main theoretical bounds (Table 1).

| Setting | Result / Algorithm | Regret Bound ($\min\{HT,\cdot\}$ omitted) | Note |
|---------|--------------------|-------------------------------------------|------|
| Lower bound | Theorem 3 | $\Omega((H^3SK)^{1/3}T^{2/3})$ | Drops to $\widetilde{\Theta}((H^2SK)^{1/3}T^{2/3})$ for pair-independent transitions |
| Known transitions | Global optimization (Algorithm 1, Theorem 1) | $\widetilde{O}((H^3SK)^{1/3}T^{2/3})$ | Minimax optimal up to a log factor |
| Known transitions | Policy optimization (Algorithm 2, Theorem 2) | $\widetilde{O}((H^4SK^3)^{1/3}T^{2/3})^\dagger$ | Closed-form updates; larger by $H^{1/3}K^{2/3}$ |
| Unknown transitions | Global optimization (Algorithm 3, Theorem 8) | $\widetilde{O}((H^3SK)^{1/3}T^{2/3}+HSK\sqrt{T})^\dagger$ | Transition estimation adds lower-order terms |
| Unknown transitions | Policy optimization (Algorithm 4, Theorem 17) | $\widetilde{O}((H^4SK^3)^{1/3}T^{2/3}+H^2SK\sqrt{T})^\dagger$ | Transition estimation adds lower-order terms |

$^\dagger$ Up to additive lower-order terms in $T$ (including $HS^4K^2$ / $H^2S^4K^2$ terms under unknown transitions).

### Ablation Study
Appendix G evaluates empirical regret scaling in $T$, sensitivity to $(S,H,K)$, and single-thread wall-clock runtime on ARM64 macOS over known-transition lower-bound instances:

| Evaluation Axis | Setup | Global Optimization (Algorithm 1) | Policy Optimization (Algorithm 2) | Note |
|-----------------|-------|-----------------------------------|-----------------------------------|------|
| Regret vs. episodes $T$ | $H=3,S=6,K=6$; $T\in[3\times10^5,3\times10^6]$ (up to $3\times10^7$ for PO) | Log-log slope `0.65` | Overall slope `0.78`; local slope drops from `0.85` to `0.72` | Matches theoretical $T^{2/3}\approx0.67$ rate |
| Problem-size scaling | $T=20{,}000$; sweep $S\in\{10,18,34,66\}$, $H\in\{3,5,9,17\}$ (fixed $S=34$), $K\in\{6,8,12,16\}$ | Increases with $S,K$; nearly flat in $H$ | Increases with $S,K$; decreases slightly in $H$ | At fixed $S$, larger $H$ reduces chain count $M$ |
| Runtime comparison | Five $(H,S,K)$ configs, $T=20{,}000$, 5 paired runs | Solves convex program each episode | `4.8x` to `17.1x` faster (median ratio) | Closed-form updates substantially cut wall time |

### Key Findings
- Global optimization exhibits an empirical log-log regret slope of `0.65`, closely matching the $T^{2/3}$ rate in Theorem 1; policy optimization starts steeper (`0.85`) due to lower-order terms and exploration overhead but steadily approaches `2/3` (down to `0.72`) as $T$ reaches $3\times 10^7$.
- Although policy optimization incurs a larger theoretical factor of $H^{1/3}K^{2/3}$ (and saturates at $\gamma=1/2$ in 9 of 10 medium-scale settings under $c_e=1$, requiring a tuned exploration multiplier $c_e=0.14$), avoiding per-episode convex programming makes it `4.8x` to `17.1x` faster in wall-clock time.
- Comparing general versus pair-independent transitions confirms both theoretically and structurally that action-dependent dynamics inflate exploration cost across the horizon, adding an unavoidable $H^{1/3}$ factor.

## Highlights & Insights
- **Baking exploration into the occupancy polytope instead of post-hoc mixing**: constraining FTRL to $\Omega_\rho$ ensures the executed occupancy measure matches the FTRL iterate exactly so $\widetilde{q}_t(s,a)$ cancels $1/\widetilde{q}_t(s)$ in the variance analysis. This technique is broadly reusable for online linear optimization in MDPs with partial or indirect feedback.
- **Clean variance/bias decomposition in the hybrid Q-estimator**: recognizing that a uniform duel at $s$ informs all pairs immediately while future rewards require executing $(s,a)$ leads to the $\mathbb{I}_t(s)\pi_t(a\mid s)$ versus $\mathbb{I}_t(s,a)$ split, and averaging future losses over $\pi_t(\cdot\mid s_{t,j})$ neatly eliminates conditional bias from the sampled pair.
- **Sharp isolation of the transition-coupling cost**: coupling information-revealing duels with an irreversible jump into an $R=\Theta(H)$-step penalty chain turns constant-cost exploration into $\Omega(H)$-cost exploration, cleanly explaining the exact $H^{1/3}$ gap between pair-dependent and pair-independent transitions.

## Limitations & Future Work
- **Suboptimal $H^{1/3}K^{2/3}$ gap in policy optimization**: Algorithm 2's leading term $(H^4SK^3)^{1/3}T^{2/3}$ remains looser than the $(H^3SK)^{1/3}T^{2/3}$ minimax bound, and both unknown-transition bounds carry unoptimized $HS^4K^2$ / $H^2S^4K^2$ additive terms.
- **Tightly tied to Borda-score linearity**: the estimators rely heavily on Borda scores being a uniform linear average of pairwise preference probabilities, so extending to Condorcet or von Neumann (Nash equilibrium) winners requires fundamentally different estimators.
- **Scope restricted to tabular oblivious-adversary settings**: stochastic logarithmic bounds, best-of-both-worlds guarantees under $T^{2/3}$ minimax rates, linear/function-approximation MDPs, and adversarial trajectory-comparison feedback remain open; empirically, only small synthetic known-transition instances are tested.

## Related Work & Insights
- **vs Saha et al. (2021) (Adversarial Borda Dueling Bandits)**: They establish $\widetilde{\Theta}(K^{1/3}T^{2/3})$ regret in the stateless setting ($H=1$) via independent arm draws and inverse-probability weighting. This paper generalizes the setting to episodic MDPs with pair-dependent transitions, showing that independent marginal sampling breaks transition dynamics and resolving multi-step credit assignment via $\Omega_\rho$ and hybrid Q-estimation.
- **vs Jin et al. (2020a) & Luo et al. (2021) (Adversarial Tabular MDPs)**: Those works developed occupancy-measure FTRL and dilated-bonus policy optimization for numerical bandit loss feedback. This paper adapts both frameworks to binary preference feedback by introducing uniform-comparison Borda estimators, exploration-constrained polytopes, and split-indicator Q-estimators.
- **vs Trajectory-Comparison PbRL (Christiano et al., 2017; Saha et al., 2023; Wu & Sun, 2024)**: Trajectory-based PbRL compares full rollouts and typically assumes stochastic environments or latent reward models, whereas state-wise PbMDPs operate on per-state ordered pairs with adversarial non-transitive preferences and pair-dependent transitions, making the two formulations non-reducible.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First formulation and tight minimax characterization of adversarial state-wise preference-based MDPs, with an elegant polytope-exploration trick and sharp lower-bound construction.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Primarily a theory paper; Appendix G validates scaling exponents and runtime on small known-transition synthetic instances, without unknown-transition or real-world benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem motivation, transparent proof overviews, and well-structured separation between known- and unknown-transition analyses.
- Value: ⭐⭐⭐⭐☆ Establishes a solid theoretical foundation for state-wise PbRL, though closing the policy optimization gap and scaling beyond tabular MDPs remain important next steps.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Video-Based Optimal Transport for Feedback-Efficient Offline Preference-Based Reinforcement Learning](../../ICML2026/reinforcement_learning/video-based_optimal_transport_for_feedback-efficient_offline_preference-based_re.md)
- [\[ICLR 2027\] Regret Analysis of Retry-Based Bandits](regret_analysis_of_retry-based_bandits.md)
- [\[ICLR 2027\] Taylor Representations for Model-Free RL in Networked MDPs](taylor_representations_for_model-free_rl_in_networked_mdps.md)
- [\[ICLR 2027\] Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs](rate-optimal_algorithm_for_learning_adversarial_linear_cmdps.md)
- [\[ICLR 2026\] Causally Robust Reward Learning from Reason-Augmented Preference Feedback](../../ICLR2026/reinforcement_learning/causally_robust_reward_learning_from_reason-augmented_preference_feedback.md)

</div>

<!-- RELATED:END -->

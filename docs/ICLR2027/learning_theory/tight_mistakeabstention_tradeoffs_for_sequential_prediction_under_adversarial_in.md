---
title: >-
  [Paper Note] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections
description: >-
  [ICLR 2027][Learning Theory][Online Learning with Abstention] Introduces weighted shattering potentials to achieve optimal O(d log T) mistakes under known distributions, tight O(sqrt(dT)) oblivious tradeoffs, and near-optimal adaptive bounds under full and censored feedback.
tags:
  - ICLR 2027
  - Learning Theory
  - Online Learning with Abstention
  - Adversarial Injections
  - VC Dimension
  - Weighted Shattering Potential
date: 2026-12-19
content_hash: 08f050da29b79175
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in/) for clean math rendering, diagrams, and cross-venue search.

# Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections

**Conference**: ICLR 2027  
**arXiv**: [2611.28579](https://arxiv.org/abs/2611.28579)  
**OpenReview**: [https://openreview.net/forum?id=UhhpilrXLJ](https://openreview.net/forum?id=UhhpilrXLJ)  
**Area**: Learning Theory  
**Keywords**: Online Learning, Learning with Abstention, Adversarial Injections, VC Dimension, Weighted Shattering Potential  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in/](https://en.papernotes.org/ICLR2027/learning_theory/tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in/)  

## TL;DR
This paper introduces the weighted shattering potential and its empirical, unlabeled, and compressed-witness variants to resolve the conjectured $O(d\log T)$ mistake bound for known clean distributions, completely characterize the tight mistake-abstention tradeoff (balanced rate $\Theta(\sqrt{dT})$) under unknown distributions with oblivious adversaries, and extend near-optimal tradeoffs to censored feedback and adaptive adversaries.

## Background & Motivation
In realizable sequential binary prediction, the instance generation model dictates learnability: purely i.i.d. streams are learnable whenever the hypothesis class $\mathcal{F}$ has finite VC dimension $d$, whereas fully adversarial streams require finite Littlestone dimension, which fails even for one-dimensional thresholds. The clean-label adversarial injection model of Goel et al. [9] sits between these extremes. An underlying stream of instances is drawn i.i.d. from a fixed clean distribution $\mu$, while an adversary may inject arbitrarily many corrupted instances without revealing which rounds are clean; all labels remain consistent with a single unknown target $f^\star \in \mathcal{F}$. On each round, the learner may either predict a label or abstain ($\bot$), incurring mistake error $\mathsf{MisErr}$ on all erroneous predictions (clean or injected) and abstention error $\mathsf{AbsErr}$ only on clean rounds where it abstains.

Although prior work established that finite VC dimension suffices for nontrivial learning in this model, the optimal tradeoff between mistakes and clean abstentions remained wide open. When $\mu$ is known, Goel et al. [9] tracked shattering probabilities one level at a time from $d$ down to $1$, yielding $O(d^2\log T)$ mistakes and $O(d)$ expected clean abstentions and leaving open whether $O(d\log T)$ mistakes is achievable. When $\mu$ is unknown and injections are oblivious, Yu and Blanchard [25] obtained the first guarantee for arbitrary finite-VC classes via candidate-bank aggregation, achieving $O(T^{3/4})$ mistakes and $O(d^2(\log T)^{5/3}T^{3/4})$ expected clean abstentions—a wide polynomial gap from the $\Omega(\sqrt{T})$ lower bound of Edelman and Goel [7] at $d=1$. Corresponding bounds under censored feedback (where labels are hidden upon abstention) and adaptive adversaries were similarly loose.

The quadratic VC dependence in the known-distribution setting stems from restarting mistake accounting at each shattering level, while the suboptimal unknown-distribution rates arise from trying to estimate population probabilities on a contaminated stream or aggregating over overly large candidate banks. **Core idea: unify all shattering levels into a single geometrically weighted shattering potential—eliminating level restarts when $\mu$ is known, and adapting the same combinatorial structure into an age-weighted deterministic history potential, a periodically restarted unlabeled potential, and a compressed-witness direct aggregation scheme when $\mu$ is unknown.**

## Method

### Overall Architecture
All algorithms in the paper share a single decision skeleton: maintain a weighted shattering potential and apply a $3/4$-contraction rule at every round. Upon observing $x_t$, the learner evaluates the two restricted potentials $P_0$ and $P_1$ corresponding to candidate labels $0$ and $1$. If both branches exceed $3/4$ of the current potential, the point leaves substantial ambiguity unresolved and the learner abstains; otherwise it predicts the branch with larger potential, ensuring that every mistake forces the state into the smaller branch and contracts the potential by at least a $3/4$ factor. Starting from the known-distribution population potential, the paper systematically removes the assumptions of known $\mu$, full feedback, and oblivious adversaries across four escalating algorithmic designs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Observed instance x_t & history"] --> B["Population Weighted Potential<br/>Merge shattering levels 0..d"]
    B --> C["Age-Weighted History Potential<br/>Unnormalized counts + age weights"]
    C --> D["Unlabeled Potential & Restarts<br/>Mistake-only updates + epoch resets"]
    D --> E["Compressed Witnesses & Aggregation<br/>Short witnesses + multi-phase banks"]
    E --> F["3/4 Branch-Contraction Rule<br/>Predict label or abstain"]
```

### Key Designs

**1. Population Weighted Potential: Merging shattering levels to remove restarts**

In the known-distribution setting, prior algorithms track the probability $\rho_k(V)$ that the version space $V$ shatters $k$ fresh draws from $\mu$ one level at a time, paying a separate $O(k\log T)$ mistake budget at each level and summing to $O(d^2\log T)$. The paper collapses all levels into one geometrically weighted potential:

$$\Theta_\beta(V) := \sum_{k=0}^{d} \beta^k \rho_k(V)$$

with $\rho_0(V) := \mathbf{1}\{V \neq \varnothing\}$ and tradeoff parameter $\beta > 0$. The geometric weights align with a weighted one-point decomposition: extending a shattered $k$-tuple by a fresh clean draw $x \sim \mu$ has expectation $\rho_{k+1}(V)$, so summing the weighted extension terms shifts the index by one and stays bounded by $\frac{1}{\beta}\Theta_\beta(V)$. Because abstention requires both branches to exceed $\frac{3}{4}\Theta_\beta(V)$—making their sum exceed $\frac{3}{2}\Theta_\beta(V)$—Markov's inequality bounds the conditional clean abstention probability by $2/\beta$ on every clean round. Meanwhile, $\Theta_\beta(V)$ starts at most $(1+\beta)^d$, never drops below $1$ under realizability, and contracts by $3/4$ on every mistake, giving a deterministic bound of $\frac{d\log(1+\beta)}{\log(4/3)}$ mistakes. Setting $\beta = T$ achieves $O(d\log T)$ mistakes and at most $2$ expected clean abstentions against any adaptive adversary.

**2. Age-Weighted History Potential: Dropping normalization and removing the log factor**

When $\mu$ is unknown, empirical leave-$k$-out frequencies normalized by $\binom{n}{k}$ fail under adversarial injections: appending $m$ duplicate copies of an already-seen point leaves the version space intact but inflates the denominator, driving empirical shattering rates to zero. The learner therefore discards normalization and probability estimation altogether, summing deterministic weights directly over all shattered subsets $\operatorname{Sh}(S)$ of the labeled history $S$ (subsets whose labels remain free once all other observed labels are enforced). With uniform weights $\beta^{|U|}$, appending one labeled example increases the potential by at most $1+\beta$, which alongside $3/4$ mistake contraction immediately yields an $O(\beta T)$ deterministic mistake bound. Permutation invariance and exchangeability of clean draws under an oblivious adversary then bound the $i$-th clean round's abstention probability by $O(d/(\beta i))$ via a replay-and-bad-index count, giving $O(\frac{d}{\beta}\log T)$ expected clean abstentions.

To eliminate the extra $\log T$ factor, the paper introduces linearly increasing age weights $\lambda_{u,t} := \beta\left(1 + (t-u)\frac{\beta}{d}\right)$ and defines the age-weighted history potential:

$$\widehat{\Theta}_\lambda(S) := \sum_{U \in \operatorname{Sh}(S)} \prod_{u \in U} \lambda_{u,t}$$

Assigning larger weights to older datapoints incentivizes the learner to resolve older ambiguities first. One-step growth remains bounded by $e^{2\beta}$, preserving the $\frac{2\beta}{\log(4/3)+2\beta}T$ deterministic mistake bound. Under a random permutation of the $i$ clean arrivals, swapping earlier clean points with the final round sharpens the $i$-th clean round's abstention probability from $O(\frac{d}{\beta i})$ to $O\!\left(\frac{d}{i} + \left(\frac{d}{\beta i}\right)^2\right)$. Summing over clean rounds converges to $O\!\left(\frac{d}{\beta} + d\log(1+\frac{\beta T}{d})\right)$, achieving the balanced rate $O(\sqrt{dT})$ at $\beta = \sqrt{d/T}$ without any logarithmic overhead.

**3. Unlabeled Potential & Restarts: Enabling censored feedback without losing exchangeability**

Under censored feedback, labels are withheld whenever the learner abstains. Keeping only labeled prediction rounds would make the history depend on the learner's own decisions, breaking clean-sample exchangeability. Instead, Algorithm 3 stores every observed instance without labels as an unlabeled history $U = (x_1,\dots,x_t)$, updates the version space $V$ only upon mistakes (where labels are guaranteed to be observed), and evaluates the age-weighted unlabeled potential $\widehat{\Theta}^u_t(V;U) := \sum_{I \subseteq [t]} \mathbf{1}\{V \triangleright U_I\}\prod_{i\in I}\lambda_{i,t}$.

Because $V$ depends on past mistakes and thus indirectly on clean arrival order, the analysis must apply uniform concentration over all reachable version spaces. Without control, $O(\beta T)$ mistakes would generate $T^{O(\beta T)}$ possible version spaces. The algorithm therefore resets $V \leftarrow \mathcal{F}$ every $W_\beta := \lceil d\log(T+1)/\beta \rceil$ rounds. Within each epoch, mistakes are capped at $K_T = O(d\log T)$, restricting the number of reachable version spaces to $T^{O(d\log T)}$ and adding only $O(d\log^3(2T))$ to expected clean abstentions via a union bound. Each reset inflates the potential by at most $(T+1)^{2d}$ and adds $O(d\log T)$ mistakes, which sums to $O(\beta T)$ over all $T/W_\beta$ epochs—matching the full-feedback optimal tradeoff up to constant factors and an additive $O(d\log^3(2T))$ term.

**4. Compressed Witnesses & Aggregation: Scaling to adaptive adversaries and censored feedback**

Adaptive adversaries can condition later injections on earlier clean draws, invalidating history replay and forcing the learner to isolate an i.i.d. clean bank as in [25]. A reference expert partitions its clean bank into $m$ blocks $S_1,\dots,S_m$ of size $N$, computes block-level weighted potentials at $\beta=T$, and averages their normalized ratios $a_b(x;V) := \frac{1}{m}\sum_{j=1}^{m}\frac{\Theta^{S_j}(V^{x\to b})}{\Theta^{S_j}(V)}$. Enumerating all $Nm$ bank indices would create $T^{O(Nm)}$ candidate experts. The key compression step expresses $a_b(x;V)$ as $\mathbb{E}_{Z\sim\nu_V}\mathbf{1}[V^{x\to b}\triangleright Z]$ over a witness-tuple distribution $\nu_V$. Using the $\ell_T$-reduction dimension $D_T$ of $\mathcal{F}$, uniform convergence guarantees that $s = O(D_T\log(2dD_T))$ witness tuples of size at most $d$ approximate $a_b(x;V)$ within $1/64$ uniformly over all $(x,b)$ and all constrained version spaces $V$ with at most $\ell_T-1$ constraints, decoupling expert description length from $N$ and $m$.

To cover the full tradeoff range $\alpha \in [0,1]$ rather than only $\alpha \le 1/2$, the reference expert runs in up to $J = \lceil \log_2 T \rceil$ doubling phases, using previously accumulated clean samples as larger banks and resetting the version space at each phase to eliminate the $Nm$ initial waiting abstentions. For expert aggregation, Algorithm 5 replaces layered boosting with a single-potential multiplicative-weights rule: it computes $P_b$ as the total weight of experts not opposing label $b$ (predicting $b$ or abstaining), abstains if $\min\{P_0,P_1\} > (1-\kappa)\Phi_t$ while rewarding predicting experts by $1+\gamma$, and otherwise predicts the heavier branch while halving weights of erring experts. This pathwise comparison reduces aggregation mistakes from $O((M+\log T)(\log L)^2/\varepsilon)$ to $O((M+\log L)/\varepsilon)$. Finally, pre-encoding up to $JM_T$ mistake update times and labels into each candidate expert allows full simulation under censored feedback while increasing $\log|\mathcal{C}|$ only by a constant factor.

### Loss & Training
This is a purely theoretical online learning framework without gradient-based training or parametric loss functions; the mistake-abstention tradeoff is controlled by a single hyperparameter ($\beta$ in the known-distribution and oblivious algorithms, or aggregation margin $\kappa = \varepsilon/8$ with update rate $\gamma = R/(2\kappa T)$ in the adaptive algorithm). To prove tightness of the oblivious upper bound, Theorem 4.2 constructs a direct-sum tree-path lower bound: it takes $m = \min\{d, A\}$ disjoint rooted $b$-ary trees of depth $L$ (padded with $d-m$ unused points to achieve exact VC dimension $d$), samples one hidden clean depth $J \in [L]$ uniformly as $\mu = P_J$, and injects all other depths obliviously. Indistinguishability ensures $\mathbb{E}[\mathsf{AbsErr}] = \mathbb{E}[N_\bot]/L$, while each depth contains $\Omega(mb)$ uncertain first appearances carrying conditional mistake probability at least $1/b$, forcing $\mathbb{E}[\mathsf{MisErr}] \ge \frac{1}{1024}\min\{dT/A, T\}$ whenever $\mathbb{E}[\mathsf{AbsErr}] \le A$ (and balanced total error $\Omega(\sqrt{dT})$).

## Key Experimental Results
As a pure learning-theory paper, there are no empirical benchmarks or code artifacts; the tables below summarize the theoretical upper and lower bounds across all settings and isolate the contribution of each algorithmic component.

### Main Results

| Setting | Prev. SOTA $\mathsf{MisErr}$ | Prev. SOTA $\mathbb{E}[\mathsf{AbsErr}]$ | Ours $\mathsf{MisErr}$ | Ours $\mathbb{E}[\mathsf{AbsErr}]$ | Lower Bound / Tightness |
|---------|------------------------------|------------------------------------------|------------------------|------------------------------------|-------------------------|
| Known $\mu$, adaptive, full feedback | $O(d^2\log T)$ [9] | $O(d)$ [9] | $\le \frac{d\log(1+\beta)}{\log(4/3)}$ ($O(d\log T)$ at $\beta=T$) | $\le \frac{2T}{\beta}$ ($\le 2$ at $\beta=T$) | Resolves conjecture of [9]; optimal $O(d\log T)$ |
| Unknown $\mu$, oblivious, full feedback | $O(T^{3/4})$ [25] | $O(d^2(\log T)^{5/3}T^{3/4})$ [25] | $O(T^\alpha)$ (balanced $O(\sqrt{dT})$) | $O(dT^{1-\alpha})$ (balanced $O(\sqrt{dT})$) | Matches $\Omega(T^\alpha)$ or $\Omega(\min\{dT^{1-\alpha},T\})$ across all $\alpha, d$ |
| Unknown $\mu$, oblivious, censored feedback | Via [25] reduction (suboptimal) | Via [25] reduction (suboptimal) | $\le \frac{4\beta T}{\log(4/3)}$ (balanced $O(\sqrt{dT})$) | $O(\frac{d}{\beta} + d\log^3(2T))$ (balanced $O(\sqrt{dT})$) | Constant-factor optimal up to additive $d\log^3(2T)$ |
| Unknown $\mu$, adaptive, full / censored | $\lesssim T^{3\alpha}$ [25] ($\alpha \le 1/3$) | $\lesssim d^2(D\log D+\log T)^{2/3}\log(T)T^{1-\alpha}$ [25] | $O(T^\alpha + d^2 D_T \log^4 T)$ | $O(d^2 D_T T^{1-\alpha}\log^4 T)$ | Tight in $T$ up to $\operatorname{poly}(d, D_T, \log T)$ |
| Special case: linear classifiers in $\mathbb{R}^p$, adaptive + censored | — | — | $O(T^\alpha + p^5\log^5 T)$ | $O(p^5 T^{1-\alpha}\log^5 T)$ | Instantiates $d = p+1$ and reduction dimension |

### Ablation Study

| Config | $\mathsf{MisErr}$ | $\mathbb{E}[\mathsf{AbsErr}]$ | Note |
|--------|-------------------|-------------------------------|------|
| Oblivious, uniform-weight potential $\widehat{\Theta}_\beta$ (Theorem A.1) | $\le \frac{\log(1+\beta)}{\log(4(1+\beta)/3)}T$ | $\le \frac{2d(1+2\beta)(1+\beta)}{\beta} H_T = O(\frac{d}{\beta}\log T)$ | Avoids distribution estimation, reaches $O(\sqrt{dT\log T})$ with an extra $\log T$ factor |
| Oblivious, age-weighted potential $\widehat{\Theta}_\lambda$ (Theorem 4.1) | $\le \frac{2\beta}{\log(4/3)+2\beta}T$ | $O(\frac{d}{\beta} + d\log(1+\frac{\beta T}{d}))$ | Improves clean-round tail decay from $1/i$ to $1/i^2$, removing the $\log T$ factor |
| Censored, periodic $W_\beta$ restarts (Theorem 5.1) | $O(\beta T)$ | $O(\frac{d}{\beta} + d\log^3(2T))$ | Without restarts, $T^{O(\beta T)}$ version spaces break uniform concentration; restarts cut it to $T^{O(d\log T)}$ |
| Adaptive, single-phase bank + direct aggregation (Theorem 6.2) | $O(\frac{d^2 D_T \log(2TD_T)\log^2 T}{\varepsilon})$ | $\varepsilon T + O(\sqrt{d D_T T \log(2D_T T)})$ | Waiting for one $Nm$-sized bank induces a $\sqrt{T}$ floor, limiting tightness to $\alpha \le 1/2$ |
| Adaptive, multi-phase doubling bank + direct aggregation (Theorem 6.1) | $O(\frac{d^2 D_T \log^4(2T)}{\varepsilon})$ | $\varepsilon T + O(d D_T \log^2(2T))$ | $J = \lceil\log_2 T\rceil$ doubling phases eliminate the $Nm$ term, completing the full $\alpha \in [0,1]$ curve |

### Key Findings
- **A single geometric potential resolves two distinct bottlenecks**: Under a known distribution, combining all shattering levels removes the $d$-fold restart penalty from both mistakes and abstentions; under an unknown distribution, dropping the normalization factor makes the same combinatorial structure immune to duplicate-injection attacks.
- **Age weighting removes logarithmic slack without extra statistical assumptions**: Upweighting older datapoints pushes the learner to resolve stale ambiguity first, accelerating the $i$-th clean-round abstention probability from the non-summable harmonic $O(1/i)$ rate to $O(1/i^2)$ and matching the lower bound up to universal constants.
- **Exchangeability is the exact boundary between oblivious and adaptive settings**: The oblivious full-feedback analysis relies only on exchangeability of clean samples (even holding when an adversary pre-selects the clean pool and only arrival order is randomized), whereas adaptive adversaries break exchangeability and necessitate clean-bank isolation plus reduction-dimension uniform convergence.

## Highlights & Insights
- **Shifting from probability estimation to unnormalized combinatorial counting**: Normalized leave-$k$-out frequencies collapse when an adversary injects duplicate points, whereas summing deterministic weights over shattered subsets preserves permutation invariance and enables a clean replay argument. This perspective is broadly transferable to statistical learning under arbitrary test-time contamination.
- **Decoupling expert description length from bank size via witness sampling**: Writing the normalized block-potential ratio as an expectation over shattered witness tuples and compressing it via reduction dimension cuts the witness footprint to $O(d D_T \log(2dD_T))$ indices independent of $N$ and $m$, preventing exponential blowup in the candidate expert family.
- **Minimalist multiplicative-weights aggregation with abstention (Algorithm 5)**: Counting abstaining experts toward both label branches, rewarding predicting experts when the learner abstains, and halving erring experts when the learner predicts yields a clean pathwise analysis that replaces complex layered boosting and transfers directly to other selective-prediction expert settings.

## Limitations & Future Work
- **Adaptive guarantees still require finite reduction dimension**: As in [25], the adaptive-adversary bounds depend on the $O(d\log T)$-reduction dimension $D_T$; whether all finite-VC classes admit comparable tradeoffs against adaptive injections without structural assumptions remains open.
- **Information-theoretic rather than computationally efficient**: Evaluating weighted shattering potentials requires enumerating shattered subsets up to size $d$, and adaptive aggregation enumerates candidate witness lists—both typically exponential in $d$. Designing polynomial-time or ERM-oracle-efficient algorithms is a major open direction.
- **Beyond i.i.d. clean samples in censored and adaptive regimes**: While oblivious full-feedback bounds extend to exchangeable clean pools, both the censored uniform concentration and adaptive block-bank analyses still rely heavily on i.i.d. draws.
- **Strict realizability assumption**: The entire framework assumes noiseless labels generated by a single target $f^\star \in \mathcal{F}$ across both clean and corrupted rounds; agnostic or noisy-label extensions are left unaddressed.

## Related Work & Insights
- **vs Goel et al. (NeurIPS 2023) [9]**: Introduced the clean-label adversarial injection model and gave a level-by-level known-distribution learner with $O(d^2\log T)$ mistakes and $O(d)$ clean abstentions. This paper merges all levels into one weighted potential to achieve the conjectured $O(d\log T)$ mistake bound with at most $2$ expected clean abstentions, and generalizes unknown-distribution learning beyond VC-1 classes and axis-aligned rectangles.
- **vs Yu & Blanchard (COLT 2026) [25]**: Provided the first unknown-distribution bounds for all finite-VC classes ($O(T^{3/4})$ oblivious mistakes, $T^{3\alpha}$ adaptive mistakes) via candidate-bank reductions. This paper bypasses candidate banks entirely in the oblivious setting to reach the tight $\Theta(\sqrt{dT})$ rate, and sharpens the adaptive reduction via witness compression, doubling phases, and direct multiplicative-weights aggregation.
- **vs Edelman & Goel (2026) [7]**: Used robust witnesses for class-specific upper bounds and established the $\Omega(\sqrt{T})$ hidden-clean-block lower bound at $d=1$. This paper instantiates their potential template with weighted shattering for all finite-VC classes and lifts the lower bound to arbitrary VC dimension $d$ and abstention budgets $A$ via an $m=\min\{d,A\}$ direct-sum tree construction.
- **vs PQ Learning (Goldwasser et al., 2020) & TDS Learning (Klivans et al., 2024)**: Those frameworks study offline transductive abstention or batch-level rejection under distribution shift, whereas this paper characterizes round-by-round online prediction where abstentions are penalized only on hidden clean rounds.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces weighted shattering potentials, age-weighted log-removal, and compressed-witness direct aggregation to close major theoretical gaps
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Purely theoretical with no empirical experiments, but delivers complete, tight proofs across known/unknown $\mu$, oblivious/adaptive adversaries, and full/censored feedback
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from intuition to rigorous proofs with clean algorithmic exposition and well-structured theorems
- Value: ⭐⭐⭐⭐⭐ Establishes the exact statistical limits of oblivious adversarial-injection learning and sets a strong foundation for oracle-efficient and general-VC adaptive algorithms

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Classification with Abstention under Class-Conditional Error Constraints: Minimax Rate and Algorithm](classification_with_abstention_under_class-conditional_error_constraints_minimax.md)
- [\[ICLR 2027\] Mistake-Bounded Language Generation](mistake-bounded_language_generation.md)
- [\[ICLR 2027\] Martingalized U-statistics-based sequential inference: a blessing of degeneracy](martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy.md)
- [\[ICLR 2027\] Limitations on Autoregressive Token Generation via Sequential Sampling](limitations_on_autoregressive_token_generation_via_sequential_sampling.md)
- [\[ICLR 2026\] Revisiting Active Sequential Prediction-Powered Mean Estimation](../../ICLR2026/learning_theory/revisiting_active_sequential_prediction-powered_mean_estimation.md)

</div>

<!-- RELATED:END -->

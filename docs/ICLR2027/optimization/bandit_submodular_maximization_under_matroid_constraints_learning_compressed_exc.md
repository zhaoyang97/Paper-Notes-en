---
title: >-
  [Paper Note] Bandit Submodular Maximization under Matroid Constraints: Learning Compressed Exchange Policy
description: >-
  [ICLR 2027][Optimization & Theory][Submodular Bandits] First polynomial-time algorithm achieving O~(n^{1/3}k^{2/3}T^{2/3}) (1-1/e)-regret for adversarial bandit monotone submodular maximization under general matroid constraints via balanced fractional exchanges and a feasible leave-one-out estimator.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Submodular Maximization
  - Matroid Constraints
  - Adversarial Bandits
date: 2026-12-19
content_hash: 9921a28d498015a1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc/) for clean math rendering, diagrams, and cross-venue search.

# Bandit Submodular Maximization under Matroid Constraints: Learning Compressed Exchange Policy

**Conference**: ICLR 2027  
**arXiv**: [2608.24627](https://arxiv.org/abs/2608.24627)  
**OpenReview**: [https://openreview.net/forum?id=on0XUoz5mO](https://openreview.net/forum?id=on0XUoz5mO)  
**Area**: Optimization  
**Keywords**: submodular maximization, matroid constraints, adversarial bandits, Poisson base walk, balanced fractional exchange  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc/](https://en.papernotes.org/ICLR2027/optimization/bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc/)  

## TL;DR
This paper gives the first oracle-polynomial algorithm achieving $\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$ expected $(1-1/e)$-regret for adversarial bandit monotone submodular maximization under general matroid constraints with strict feasible queries, by compressing an exponential exchange-policy mixture into a single fractional base via balanced fractional exchanges and a feasible leave-one-out estimator.

## Background & Motivation
Choosing a feasible collection of items with diminishing returns arises across recommendation slates, influence maximization, and sensor placement, where an online learner must repeatedly play an independent set of a matroid and observe only the scalar reward of that set (full-bandit feedback). Offline, continuous greedy with the multilinear extension (Vondrák, 2008; Călinescu et al., 2011), non-oblivious local search, and the recent nonhomogeneous Poisson base walk of Ganz Rozenman et al. (2026) (the GKSS algorithm) all attain the optimal $1-1/e$ approximation factor in polynomial time. Translating these methods to the strict feasible-query adversarial bandit setting, however, hits a fundamental barrier: multilinear-extension methods query auxiliary infeasible subsets, and Zhang et al. (2019) proved that for general matroids no function-independent feasible rounding scheme yields an unbiased estimate of the multilinear extension. Prior work therefore either relaxed the feedback model to allow infeasible queries with zero reward (responsive bandits) or restricted attention to uniform matroids, partition matroids (Streeter & Golovin, 2008; Wan et al., 2023), or concave-relaxable objectives; Wan et al. (2023) even conjectured that sublinear $(1-1/e)$-regret might be unattainable for general matroids.

The core tension lies between strict feasibility and online learnability. The Poisson base walk of Ganz Rozenman et al. (2026) moves exclusively through feasible single-element exchanges between matroid bases, avoiding rounding and infeasible queries altogether. Yet standard offline-to-online reductions that attach a no-regret linear optimizer to each sequential step fail here: at each Poisson arrival, both the set of feasible exchanges and the comparator's Brualdi-matching exchange depend on the current random base $A$, so no fixed single-step exchange action serves as a valid comparator across rounds. Lifting actions to complete state-dependent exchange policies $\pi_O$ and running contextual bandit algorithms such as Exp4 yields an information-theoretic sublinear regret bound, but maintaining weights over exponentially many matroid bases requires exponential time and memory.

This paper resolves the computational bottleneck by observing that the Poisson differential-inequality analysis never needs to know which comparator policy generated an exchange—it depends only on the mixture's two marginals: a uniform deletion over the current base $A$ and an insertion marginal given by a single fractional base $x_t \in P(\mathcal{M})$ scaled by $1/k$. **Core idea: replace the exponential policy mixture with a single polynomial-dimensional fractional base $x_t$, realize the required deletion and insertion marginals at every visited base via a bipartite transportation flow called a balanced fractional exchange, linearize the cumulative Poisson deficit into online linear optimization over the base polytope, and learn $x_t$ via entropic mirror descent using a strictly feasible one-query leave-one-out estimator.**

## Method

### Overall Architecture
In each round $t$, the Poisson Balanced-Exchange Bandit (Algorithm 2) maintains a fractional base $x_t$ inside a shrunken matroid base polytope $K_\delta \subset P(\mathcal{M})$. Without issuing any value query, it simulates a capped nonhomogeneous Poisson base walk from a fixed starting base $A_0$ using only the independence oracle and internal randomness: at every Poisson arrival, it computes a balanced fractional exchange between the current base $A$ and $x_t$ and performs one feasible single-element swap. With probability $1-\gamma$, the learner exploits by playing the terminal base; with probability $\gamma$, it samples one event uniformly along the simulated trajectory and issues a single strictly feasible leave-one-out query to form an unbiased one-sparse estimate of the cumulative insertion loss, followed by an exponential-weights update and exact entropy projection back onto $K_\delta$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    S["Fractional base x_t ∈ K_δ<br/>Start base A_0, sample count M_t"] -->|M_t > L overflow| OF["Play A_0, set L_hat_t = 0"]
    S -->|M_t ≤ L| WALK["General-Distribution Poisson Base Walk<br/>Sample arrival times at rate k/s"]
    WALK --> BFE["Balanced Fractional Exchange Compression<br/>Bipartite flow for Q_A^{x_t} and feasible swap"]
    BFE -->|prob 1-γ exploit| EXP["Play terminal base A_{t,M_t}<br/>Observe reward, no update"]
    BFE -->|prob γ explore| LOO["Feasible Leave-One-Out One-Query Estimator<br/>Pick event J_t, query R+j or R w.p. 1/2"]
    LOO --> OMD["Entropic Mirror Descent on Shrunken Polytope<br/>Importance-weighted L_hat_t → exact entropy projection"]
    OMD --> NEXT["Next fractional base x_{t+1} ∈ K_δ"]
```

### Key Designs

**1. General-Distribution Poisson Base Walk: localizing approximation error into cumulative exchange deficits**

The offline GKSS algorithm inspects the full objective $f$ at each Poisson arrival to pick a maximum-weight base, ensuring that the expected gradient gain meets the local benchmark for every comparator base $O$. An online learner cannot enforce this pointwise without observing $f_t$. The authors generalize the Poisson base walk to arbitrary measurable feasible exchange distributions $p_s(\cdot \mid A)$ and re-derive the terminal value lower bound through a pathwise jump decomposition and a Poisson event-sum identity where the intensity $k/s$ cancels the time factor $s$.

Specifically, defining the leave-one-out exchange gain $G_f(A,\tau;i,j) = \mathbb{E}_{R\sim\tau(A-i)}[f(R+j)-f(R+i)]$ yields the exact multilinear jump $F(\tau\mathbf{1}_{A-i+j})-F(\tau\mathbf{1}_A)=\tau G_f(A,\tau;i,j)$ while dominating the original gradient gain $\partial_j F(\tau\mathbf{1}_A)-\partial_i F(\tau\mathbf{1}_A)$ by submodularity. With discount weight $w(s) = s e^{-(1-s)}$ and local benchmark $\zeta_{f,O}(A,s)$, Theorem 3.5 bounds the expected terminal reward as:

$$\mathbb{E}[f(A(1))] \ge (1-\varepsilon)\left(1-\frac{1}{e}\right)f(O) - \mathbb{E}\left[\sum_{J=1}^{M} w(\tau_J)\bigl(\zeta_{f,O}(A(\tau_J-),\tau_J) - G_f(A(\tau_J-),\tau_J;e_J)\bigr)\right]$$

This separates the offline approximation guarantee from online learning error: controlling the expected sum of discounted event deficits directly translates into $(1-1/e)$-regret. To guarantee worst-case polynomial per-round runtime, the realized event count is capped at $L = \lceil 2e(\mu+\log T)\rceil$; overflow occurs with probability at most $2^{-L}$, adding only $O(1)$ to total regret.

**2. Balanced Fractional Exchange Compression: replacing exponential policy mixtures with a polynomial-time transportation flow**

Tracking a distribution $W_t$ over all comparator policies $\pi_O$ via Exp4 requires exponential space and time. The key structural insight is that averaging Brualdi bijections across $W_t$ at any base $A$ only enters the Poisson bound through two marginals: the deleted element is uniform on $A$ (probability $1/k$), and the inserted element follows $x_t/k$, where $x_t = \sum_{O\in\mathcal{B}} W_t(O)\mathbf{1}_O \in P(\mathcal{M})$ is an $n$-dimensional fractional base.

Accordingly, a **balanced fractional exchange** $Q_A^x \ge 0$ for a base $A$ and $x \in P(\mathcal{M})$ is a nonnegative matrix supported strictly on feasible swaps $A-i+j \in \mathcal{B}$ whose row sums equal $1$ for all $i\in A$ and column sums equal $x_j$ for all $j\in\mathcal{U}$. Existence follows from convex base decomposition and Brualdi's basis-exchange theorem, while computation requires no explicit decomposition: $Q_A^x$ is obtained in oracle-polynomial time as a feasible transportation flow on a bipartite graph with $k+n$ nonterminal vertices and at most $kn$ feasible-swap edges. Sampling from $q_A^x = Q_A^x/k$ cancels the deletion gradient $\partial_i F(\tau\mathbf{1}_A)$ against the local benchmark and, combined with submodularity, linearizes the expected deficit in terms of the insertion loss $\ell_{f,A,\tau,x}(j) = 1 - \frac{1}{x_j}\sum_{i\in A} Q_A^x(i,j)I_f(A,\tau;i,j)$:

$$\zeta_{f,O}(A,\tau) - \mathbb{E}_{(i,j)\sim q_A^x}[G_f(A,\tau;i,j)] \le \frac{1}{k}\left\langle x - \mathbf{1}_O, \ell_{f,A,\tau,x} \right\rangle$$

This reduction converts state-dependent combinatorial exchange learning into online linear optimization over the fixed matroid base polytope $P(\mathcal{M})$.

**3. Feasible Leave-One-Out One-Query Estimator: unbiased linear-loss feedback from one independent-set query**

Estimating the insertion marginal $I_f(A,\tau;i,j) = \mathbb{E}_{R\sim\tau(A-i)}[f(R+j)-f(R)]$ cannot rely on naive multilinear gradient sampling $S \sim \tau A$, because $S$ may include the outgoing element $i$ and render $S+j$ infeasible. Sampling the leave-one-out subset $R \sim \tau(A-i)$ eliminates this obstruction: since $R \subseteq A-i \subseteq A$ and $A-i+j \in \mathcal{B}$, both $R$ and $R+j \subseteq A-i+j$ are guaranteed to be independent sets.

To spend exactly one value query per round, an exploration round (triggered with probability $\gamma$) picks one event $J_t \sim \text{Unif}\{1,\dots,M_t\}$ with state $(A,\tau,i,j)$, samples $R \sim \tau(A-i)$, and flips a fair coin $C_t \sim \text{Bernoulli}(1/2)$: if $C_t=1$, it plays $S_t = R+j$ and sets $z_t = 2(1-f_t(R+j))$; if $C_t=0$, it plays $S_t = R$ and sets $z_t = 2f_t(R)$. The resulting one-sparse importance-weighted loss estimator is:

$$\widehat{L}_t = \frac{M_t}{\gamma}\frac{w(\tau)z_t}{x_{t,j}} e_j$$

This estimator is strictly feasible, nonnegative and bounded ($z_t \in [0,2]$), and conditionally unbiased for the aggregated event loss $L_t = \frac{\mathbf{1}\{M_t\le L\}}{k}\sum_{J=1}^{M_t} w(\tau_{t,J})\ell_{t,J}$. Crucially, because the entering element $j$ has marginal probability $x_{t,j}/k$ under $q_A^{x_t}$, the factor $x_{t,j}$ in the entropic local norm $\sum_u x_{t,u}\widehat{L}_{t,u}^2$ cancels $1/x_{t,j}$, bounding the weighted second moment by $4n(\mu^2+\mu)/(k\gamma)$ rather than scaling with the $O(kn)$ feasible exchange pairs.

**4. Entropic Mirror Descent on Shrunken Polytope: bounding importance weights and online linear regret**

To keep $1/x_{t,j}$ uniformly bounded, the learner builds an interior reference point $x^\circ = \frac{1}{n}\sum_{u\in\mathcal{U}}\mathbf{1}_{B^{(u)}}$ (where each $B^{(u)}$ is a base containing $u$, so $x_u^\circ \ge 1/n$) and restricts iterates to the shrunken base polytope $K_\delta = (1-\delta)P(\mathcal{M}) + \delta x^\circ$, guaranteeing $x_{t,u} \ge \delta/n$ and providing a feasible shrunken comparator $u_O^\delta = (1-\delta)\mathbf{1}_O + \delta x^\circ \in K_\delta$.

Using the negative-entropy potential $\Phi(x) = \sum_u (x_u\log x_u - x_u)$, the learner performs a coordinatewise multiplicative update $\widetilde{x}_{t+1,u} = x_{t,u}\exp(-\eta\widehat{L}_{t,u})$ followed by exact Bregman entropy projection $x_{t+1} \in \arg\min_{x\in K_\delta} D_\Phi(x,\widetilde{x}_{t+1})$. By Suehiro et al. (2012), this separable strictly convex minimization over a shrunken matroid base polytope is oracle-polynomial in the real-arithmetic model. Pairing the initial divergence bound $D_\Phi(u_O^\delta, x^\circ) \le k\log n$ with the $4n(\mu^2+\mu)/(k\gamma)$ second-moment bound yields the final $\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$ regret.

### Loss & Training
This is a theoretical online-learning algorithm with no offline gradient training; updates follow negative-entropy Online Mirror Descent (OMD). In the nontrivial regime $n(\mu^2+\mu)\log(en) < T$ with $\mu = k\log T$, Algorithm 2 uses:
- Poisson start time $\varepsilon = 1/T$, event cap $L = \lceil 2e(\mu + \log T)\rceil$, and shrinkage $\delta = \min\{1/2, 1/(\mu T)\}$;
- Exploration probability $\gamma = \left(\frac{n(\mu^2+\mu)\log(en)}{T}\right)^{1/3}$ and learning rate $\eta = \sqrt{\frac{k^2\gamma\log(en)}{2n(\mu^2+\mu)T}}$.
When $n(\mu^2+\mu)\log(en) \ge T$, playing any fixed base achieves the same bound.

## Key Experimental Results

> Note: This is a pure theory paper with no empirical or synthetic experiments. The tables below summarize the theoretical comparison against prior literature and the exact regret decomposition from Theorem 5.11.

### Main Results

| Method | Feedback Model | Matroid Class | Approx. Factor $\alpha$ | Expected $\alpha$-Regret | Runtime |
|--------|----------------|---------------|-------------------------|--------------------------|---------|
| Streeter & Golovin (2008) | Strict feasible adversarial bandit | Uniform (cardinality) | $1-1/e$ | $O(T^{2/3})$ | Polynomial |
| Streeter et al. (2009) | Strict feasible adversarial bandit | Assignment / partition | $1-1/e$ | $O(T^{4/5})$ | Polynomial |
| Zhang et al. (2019) | Responsive bandit (infeasible queries allowed) | General matroid | $1-1/e$ | $O(T^{8/9})$ | Polynomial |
| Wan et al. (2023) | Strict feasible adversarial bandit | Partition matroid | $1-1/e$ | $\widetilde{O}(T^{2/3})$ | Polynomial |
| Nie et al. (2025) ($k_{\text{sub}}=1$) | Strict feasible stochastic bandit | General matroid | $1/2$ | $\widetilde{O}(n^{1/3}k T^{2/3})$ | Polynomial |
| **Ours (Algorithm 2)** | **Strict feasible adversarial bandit** | **General matroid** | **$1-1/e$** | **$\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$** | **Oracle-polynomial** |

### Ablation Study

| Regret Component (Theorem 5.11) | Explicit Bound | Order with Tuned Parameters | Note |
|---------------------------------|----------------|-----------------------------|------|
| Exploration-round reward loss | $\gamma T$ | $\bigl[n(\mu^2+\mu)\log(en)\bigr]^{1/3}T^{2/3}$ | Balances against OMD variance to set the $T^{2/3}$ rate |
| Entropic OMD linear regret | $\frac{k\log(en)}{\eta} + \frac{2\eta n(\mu^2+\mu)T}{k\gamma}$ | $2\sqrt{2}\bigl[n(\mu^2+\mu)\log(en)\bigr]^{1/3}T^{2/3}$ | Insertion marginal $x_{t,j}/k$ cancels $1/x_{t,j}$, giving $n/k$ variance |
| Polytope shrinkage bias | $\delta \mu T$ | $\le 1$ | Setting $\delta \le 1/(\mu T)$ compresses shrinkage loss to $O(1)$ |
| Poisson start-time truncation | $\varepsilon \alpha \sum_t f_t(O^\star) \le \varepsilon T$ | $\le 1$ | Setting $\varepsilon = 1/T$ closes the gap to $1-1/e$ |
| Event-cap overflow error | $(1+\mu)T\cdot \mathbb{P}(M\ge L)$ | $O(1)$ | Setting $L = \lceil 2e(\mu+\log T)\rceil$ yields $\mathbb{P}(M\ge L)\le 2^{-L}$ |

### Key Findings
- **Exploration–variance trade-off dominates**: With $\mu = k\log T$, shrinkage bias, start-time truncation, and Poisson overflow are all reduced to $O(1)$, leaving the trade-off between exploration loss $\gamma T$ and the OMD local-norm variance $\eta n\mu^2 T/(k\gamma)$ as the sole driver of the $\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$ rate.
- **Marginal cancellation saves a factor of $k$ in variance**: Because balanced fractional exchanges fix the entering-element marginal at $x_{t,j}/k$, the negative-entropy stability term $\sum_u x_{t,u}\widehat{L}_{t,u}^2$ cancels $1/x_{t,j}$, keeping the dependence at $n^{1/3}$ rather than scaling with the $O(kn)$ swap space.
- **Matches $T^{2/3}$ of special cases under full generality**: Extending from uniform/partition matroids to arbitrary matroids preserves the $T^{2/3}$ horizon scaling, strictly improves over the $O(T^{8/9})$ responsive-bandit bound, and disproves the conjecture of Wan et al. (2023).

## Highlights & Insights
- **Lossless compression of exponential contextual policies via balanced fractional exchanges**: Formulating the online Poisson walk first as Exp4 over comparator policies reveals that the analysis only uses deletion and insertion marginals, enabling exact compression from an exponential distribution $W_t$ to an $n$-dimensional fractional base $x_t$ realized by a polynomial-size transportation flow.
- **Leave-one-out sampling solves feasibility and exact jump analysis simultaneously**: Sampling $R \sim \tau(A-i)$ guarantees that both $R$ and $R+j$ are independent sets while also equaling the exact normalized multilinear jump and dominating the original gradient gain.
- **Transferable online-combinatorial paradigm**: Any offline combinatorial approximation built on state-dependent local swaps whose potential analysis depends only on action marginals (e.g., matroid intersection or matching walks) can potentially be onlineized through the same flow-based marginal realization, linearization, and feasible leave-one-out estimation recipe.

## Limitations & Future Work
- **Known horizon $T$ and oblivious adversary**: The parameter choices ($\varepsilon, \gamma, \delta, \eta, L$) depend explicitly on $T$, and fixing $O^\star$ ahead of time assumes an oblivious adversary; anytime versions (via doubling) and adaptive-adversary guarantees remain open.
- **High polynomial per-round oracle cost and no empirical evaluation**: Each round solves up to $O(k\log T)$ transportation flows (each needing up to $kn$ independence-oracle calls to build the support graph) plus an exact entropy projection over the shrunken matroid base polytope in the real-arithmetic model; practical runtime, projection tolerance sensitivity, and empirical regret are untested.
- **Optimality in $(n,k,T)$ and high-probability bounds**: The guarantee holds in expectation; deriving high-probability regret bounds and proving tight lower bounds in $n$, $k$, and $T$ for general matroids remain open questions.

## Related Work & Insights
- **vs Ganz Rozenman et al. (2026) (GKSS)**: GKSS introduced the offline nonhomogeneous Poisson base walk using full access to $f$ for maximum-weight base selection; this paper generalizes it to arbitrary exchange distributions with an explicit discounted-deficit bound and learns the exchanges under one-query bandit feedback.
- **vs Zhang et al. (2019)**: They established an impossibility result for feasible unbiased multilinear rounding on general matroids and settled for $O(T^{8/9})$ regret under responsive bandits (allowing infeasible queries); this paper bypasses multilinear rounding via the base walk to achieve $\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$ under strict feasible queries.
- **vs Wan et al. (2023)**: They achieved $(1-1/e)$-regret only for partition matroids via a product-form feasible extension and conjectured failure for general matroids; this paper removes all structural assumptions and refutes that conjecture.
- **vs Niazadeh et al. (2023) / Streeter & Golovin (2008)**: Classical Blackwell-approachability and online-greedy reductions assign a fixed-domain optimizer to each step, which breaks when feasible exchanges and Brualdi matchings vary with the current base $A$; sharing a compressed fractional base $x_t$ across all states overcomes this barrier.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First polynomial-time sublinear $(1-1/e)$-regret algorithm for strict-feasible adversarial submodular bandits on general matroids, disproving a known conjecture with genuinely original flow-compression and leave-one-out techniques.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Rigorous and self-contained theoretical proofs throughout, though entirely devoid of numerical simulations or empirical benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear technical progression from why standard reductions fail, through the Exp4 viewpoint, to balanced-exchange compression and leave-one-out estimation.
- Value: ⭐⭐⭐⭐⭐ Resolves a major open problem in online combinatorial optimization and establishes a clean framework for learning compressed state-dependent exchange policies.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Optimality in Decentralized Optimization under Bandwidth Constraints](optimality_in_decentralized_optimization_under_bandwidth_constraints.md)
- [\[NeurIPS 2025\] A Unified Approach to Submodular Maximization Under Noise](../../NeurIPS2025/optimization/a_unified_approach_to_submodular_maximization_under_noise.md)
- [\[NeurIPS 2025\] Online Two-Stage Submodular Maximization](../../NeurIPS2025/optimization/online_two-stage_submodular_maximization.md)
- [\[ICLR 2027\] ENCORE: Exact Non-equilibrium COntrol with Replica Exchange for Diffusion Generation](encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat.md)
- [\[ICLR 2027\] Curvature-Conditioned Multiscale Momentum with Sphere Constraints for LLM Pretraining](curvature-conditioned_multiscale_momentum_with_sphere_constraints_for_llm_pretra.md)

</div>

<!-- RELATED:END -->

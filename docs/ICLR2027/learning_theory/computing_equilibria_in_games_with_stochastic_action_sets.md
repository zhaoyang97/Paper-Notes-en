---
title: >-
  [Paper Note] Computing Equilibria in Games with Stochastic Action Sets
description: >-
  [ICLR 2027][Reinforcement Learning][Game Theory] Introduces Games with Stochastic Action Sets (GSAS), proves O(|A_i|) compact Luce representations of approximate Nash equilibria under independent availabilities, and solves 350x350 games via CAT-FTPL and robust stochastic approximation.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Stochastic Action Sets
  - Nash Equilibrium
  - Ranking Regret
  - Stochastic Approximation
date: 2026-12-19
content_hash: 06cec2db8921ee5b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/computing_equilibria_in_games_with_stochastic_action_sets/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/computing_equilibria_in_games_with_stochastic_action_sets/) for clean math rendering, diagrams, and cross-venue search.

# Computing Equilibria in Games with Stochastic Action Sets

**Conference**: ICLR 2027  
**arXiv**: [2602.16234](https://arxiv.org/abs/2602.16234)  
**OpenReview**: [https://openreview.net/forum?id=pQ2RUGx1FY](https://openreview.net/forum?id=pQ2RUGx1FY)  
**Area**: Learning Theory  
**Keywords**: Games with Stochastic Action Sets, Nash Equilibrium, Compact Strategy Representation, Ranking Regret, CAT-FTPL, Stochastic Approximation  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/computing_equilibria_in_games_with_stochastic_action_sets/](https://en.papernotes.org/ICLR2027/learning_theory/computing_equilibria_in_games_with_stochastic_action_sets/)  

## TL;DR
This paper formalizes Games with Stochastic Action Sets (GSAS), proves that under independent action availabilities approximate Nash equilibria in two-player zero-sum GSAS admit $O(|A_i|)$-sized compact weight representations, and introduces a two-stage CAT-FTPL and robust stochastic approximation (RSA) procedure that computes compact equilibria from sample access alone on games up to $350\times 350$.

## Background & Motivation
Classical game theory and online learning in games typically assume every player can choose from their entire action set in every round. In real multi-agent environments, however, exogenous stochastic constraints frequently restrict available actions: a financial trader may only be permitted a subset of options on a given day, or a naval vessel may be barred from parts of its patrol zone due to weather or civilian traffic. To formalize this setting, the authors define a Game with Stochastic Action Sets (GSAS): starting from a base normal-form game $\mathcal{G}_{\mathrm{orig}}$, Nature samples a joint availability subset $S = (S_1, \dots, S_n) \sim \rho$ at each round, and each player privately observes only their own subset $S_i \subseteq A_i$ and must choose an action $a_i \in S_i$.

Computing Nash equilibria (NE) in GSAS hits a dual bottleneck in representation and computation. First, stochastic action restrictions can fundamentally alter the equilibrium structure relative to $\mathcal{G}_{\mathrm{orig}}$. Casting a GSAS as a Bayesian game treats each availability subset as a private type, requiring a strategy mapping $\pi_i: \mathcal{S}_i \to \Delta(A_i)$ whose domain can be exponentially large ($O(2^{|A_i|})$), making it infeasible even to write down an equilibrium. Second, the canonical link between no-external-regret learning and time-averaged convergence to NE in two-player zero-sum games breaks down because the benchmark action may be unavailable in some rounds; the authors construct explicit counterexamples showing that neither sleeping external regret nor the stronger sleeping internal regret suffices for NE convergence. Meanwhile, reducing GSAS to a sequence-form linear program (LP) or calling Bayesian game solvers (such as multi-scale MWU) scales linearly in the number of types $K \le 2^{|A_i|}-1$ and explodes exponentially.

The paper exploits a structural independence assumption: when action availabilities are independent across players ($\rho(S) = \prod_i \rho_i(S_i)$), expected payoffs depend only on players' marginal action distributions rather than their full conditional strategy tables. **Core idea: reduce GSAS equilibrium computation to the convex set of implementable marginals, prove that any implementable marginal can be $\delta$-approximated by an $|A_i|$-dimensional Luce-style weight vector, learn equilibrium marginals via CAT-FTPL minimizing ranking regret, and recover executable compact equilibrium weights through robust stochastic approximation (RSA).**

## Method

### Overall Architecture
Focusing on two-player zero-sum GSAS (2p0s-GSAS) under the most general sample-access regime (unknown $\rho$, with only i.i.d. sampling $S_i^t \sim \rho_i$), the method forms an end-to-end pipeline from payoff and subset-sampling oracles to compact executable strategies. Given access to game payoffs and independent availability samples, the procedure outputs an $|A_i|$-dimensional simplex weight vector $\tilde{w}_i \in \Delta(A_i)$ for each player; at deployment time, upon observing any subset $S_i$, player $i$ simply normalizes $\tilde{w}_i$ over $S_i$ in $O(|A_i|)$ time to play an $\epsilon$-NE. The pipeline links three components: structural marginal reduction, online ranking-regret minimization, and compact weight recovery.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: 2p0s-GSAS Payoff Oracle<br/>& Subset Sampler ρ"] --> B["Implementable Marginals & Luce Representation<br/>Compress exponential strategy table to |Ai|-dim weights"]
    B --> C["CAT-FTPL Ranking-Regret Minimization<br/>Gumbel-perturbed selection + geometric resampling"]
    C -->|Empirical time-averaged marginals μ̃| D["Compact Weight Recovery via RSA<br/>Quadratically regularized updates + suffix averaging"]
    D --> E["Output: Compact Equilibrium Weights w̃<br/>O(|Ai|) online normalization for ε-NE play"]
```

### Key Designs

**1. Implementable Marginals & Luce Representation: compressing exponential conditional strategies into $|A_i|$-dimensional weights**

A naive GSAS strategy specifies an action distribution for each of up to $2^{|A_i|}-1$ subsets. Under Assumption 3.3 (independent action availabilities across players, $\rho(S) = \prod_i \rho_i(S_i)$), each player's expected payoff factors into a multilinear function solely of the players' marginal action distributions $\mu_i(a_i) = \mathbb{P}[a_i; \rho_i, \pi_i]$. This implies that a strategy profile $\pi$ is an $\epsilon$-NE if and only if its induced marginal $\mu$ satisfies the $\epsilon$-equilibrium condition over the compact convex sets of implementable marginals $M_i \subseteq \Delta(A_i)$ (Proposition 4.2), and von Neumann's minimax theorem holds over $M_1 \times M_2$ in 2p0s-GSAS (Proposition 4.3).

Because a marginal $\mu_i$ alone does not specify how to act on an individual realized subset $S_i$, the authors apply a tiny full-support perturbation and invoke the Menon–Schneider matrix scaling theorem (Theorem B.1) on the subset-action incidence matrix to prove Theorem 4.5: for any implementable marginal $\mu_i \in M_i$ and any $\delta \in (0,1)$, there exists a weight vector $w_i \in \Delta(A_i)$ defining a Luce-type conditional strategy:

$$\pi_i'(a_i \mid S_i) := \frac{w_i(a_i)\mathbb{1}\{a_i \in S_i\}}{\sum_{a_i' \in A_i} w_i(a_i')\mathbb{1}\{a_i' \in S_i\}}$$

whose induced marginal $\mu_i'$ satisfies $d_{\mathrm{TV}}(\mu_i, \mu_i') < \delta$. In Appendix D, the authors further prove bit-complexity tightness: under Assumption 3.3, every 2p0s-GSAS admits an $\epsilon$-NE representable in $O(|A_i|\log(|A_i|/\epsilon))$ bits per player (Corollary D.4), whereas without independence, a Gilbert–Varshamov coding and counting argument proves that general 2p0s-GSAS admit no polynomial-bit approximate NE representation (Theorem D.5). This establishes an analogue of Kuhn's theorem for GSAS and sharply justifies the independence assumption.

**2. CAT-FTPL Ranking-Regret Minimization: converging to equilibrium marginals at rate $O(\sqrt{|A_i|T\log|A_i|})$ from sample access**

Because external regret, sleeping external regret, and even sleeping internal regret all fail to guarantee Nash convergence in GSAS (demonstrated via explicit counterexamples in Appendix B.8), the authors adopt ranking regret $R_{T,i}^{\mathrm{rank}}$, which benchmarks player $i$'s cumulative expected payoff against the best total-order ranking strategy $\pi_i^{\tau_i}$ in hindsight (always playing the top-ranked available action in $S_i$). Proposition 5.3 proves that in any 2p0s-GSAS, the saddle point residual (SPR) of the time-averaged marginals $(\bar{\mu}_1^T, \bar{\mu}_2^T)$ equals $(R_{T,1}^{\mathrm{rank}} + R_{T,2}^{\mathrm{rank}})/T$, reducing NE computation to achieving sublinear ranking regret.

To minimize ranking regret without knowing $\rho_i$, the authors propose CAT-FTPL (Algorithm 1). At round $t$, player $i$ maintains only an $|A_i|$-dimensional cumulative estimated-loss vector $\widehat{L}_i^{t-1}$, adds independent standard Gumbel perturbations, and selects the minimizer in $S_i^t$. By the Gumbel-max identity, this induces a softmax strategy over $S_i^t$ with weights $e^{-\eta_i \widehat{L}_i^{t-1}(a_i)}$, implicitly sampling rankings without storing $|A_i|!$ weights. To estimate inverse availability probabilities $1/q(a_i)$ for observed actions $a_i \in S_i^t$, CAT-FTPL combines Geometric Resampling (GR) with an implicit-exploration offset $\gamma_i$: it draws auxiliary subsets $\widetilde{S}_{i,t,k} \sim \rho_i$ and independent $\operatorname{Bernoulli}(\gamma_i/(1+\gamma_i))$ stopping variables until the first hit or stop at step $H_{i,t}(a_i)$, setting $\widehat{\ell}_{i,t}(a_i) = \ell_{i,t}(a_i) H_{i,t}(a_i)/(1+\gamma_i)$. This estimator satisfies a one-sided exponential-moment bound, yielding expected pathwise ranking regret $\mathbb{E}[R_{T,i}^{\mathrm{rank}}] \le 8\sqrt{|A_i|T\log|A_i|}$ at $\eta_i = \gamma_i = \sqrt{\log|A_i|/(|A_i|T)}$ (Theorem 5.5), along with a joint high-probability upper-tail bound across all players (Proposition 5.6).

**3. Compact Weight Recovery via RSA: extracting executable $\epsilon$-NE weights from empirical marginals**

While CAT-FTPL's empirical time-averaged marginals $\tilde{\mu}_i^T = \frac{1}{T}\sum_{t=1}^T \pi_i^t(\cdot \mid S_i^t)$ converge to low SPR, they do not directly yield a compact strategy. Writing $w_i \propto \exp(\theta_i)$ and defining the convex potential $\Phi(\theta) = \mathbb{E}_{S_i \sim \rho_i}[\log \sum_{a \in S_i} e^{\theta(a)}]$, the authors observe that $\nabla\Phi(\theta)$ equals the marginal distribution $\hat{\mu}_i(\operatorname{softmax}(\theta))$ induced by $w_i$, and $\nabla\Phi$ is 1-Lipschitz. Matching a target marginal $\mu_i^*$ thus reduces to minimizing the smooth convex objective $f(\theta) = \Phi(\theta) - \langle \mu_i^*, \theta \rangle$.

Algorithm 2 first implements a standard Robbins–Monro stochastic approximation update using CAT-FTPL's online empirical marginals and proves almost sure convergence to $\mu_i^*$ (Proposition 5.7). To obtain finite-time guarantees, Algorithm 3 introduces a quadratically regularized robust stochastic approximation (RSA) procedure: it adds $\frac{\lambda}{2}\|\theta\|_2^2$ ($\lambda = T^{-1/2}$) for strong convexity, runs stochastic gradient updates with stepsize $\eta_t = 2/(\lambda(t+1))$, and computes a weighted suffix average $\tilde{\theta}_i$ over the second half $t = \lfloor T/2 \rfloor + 1, \dots, T$ before outputting $\tilde{w}_i = \operatorname{softmax}(\tilde{\theta}_i)$. Combining CAT-FTPL's high-probability SPR bound with RSA's $\ell_2$ error bound gives Theorem 5.8: with probability at least $1-p$, the compact strategies induced by $(\tilde{w}_1, \tilde{w}_2)$ satisfy

$$\operatorname{SPR}(\hat{\mu}_1(\tilde{w}_1), \hat{\mu}_2(\tilde{w}_2))^2 \le O\left(\frac{1}{p\sqrt{T}} + \frac{1}{p^2 T}\right)$$

where $O(\cdot)$ hides polynomial factors in $|A_i|$ (explicitly $d(1+\log d)/(p\sqrt{T}) + d\log d/(p^2 T)$).

### A Worked Example
Consider the modified Rock-Paper-Scissors (RPS) 2p0s-GSAS in Example 4.6: payoffs are halved ($\pm 0.5$ instead of $\pm 1$) whenever player 1 plays Paper; player 1 receives $S_{11}=\{\mathbf{R},\mathbf{P},\mathbf{S}\}$ or $S_{12}=\{\mathbf{P},\mathbf{S}\}$ with probability $0.5$ each, while player 2 receives $S_{21}=\{\mathbf{R},\mathbf{S}\}$ or $S_{22}=\{\mathbf{P},\mathbf{S}\}$ with probability $0.5$ each. One exact NE induces equilibrium marginals $\mu_1^* = (\frac{1}{4}, \frac{1}{2}, \frac{1}{4})$ and $\mu_2^* = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$ with game value $0$.

Applying the two-stage algorithm, CAT-FTPL first interacts with subset samples via Gumbel-perturbed selection and geometric resampling, driving empirical marginals $(\tilde{\mu}_1^T, \tilde{\mu}_2^T)$ toward $(\mu_1^*, \mu_2^*)$. Feeding these marginals into Algorithm 3 (RSA) drives the learned weights to the analytical compact NE vectors $w_1^* = (\frac{1}{2}, \frac{1}{3}, \frac{1}{6})$ and $w_2^* = (\frac{2}{5}, \frac{2}{5}, \frac{1}{5})$ (verified empirically in Figure 7, Appendix C.3). When player 1 observes $S_{12} = \{\mathbf{P},\mathbf{S}\}$, normalizing $(\frac{1}{3}, \frac{1}{6})$ yields $(\frac{2}{3}, \frac{1}{3})$, which reproduces $\mu_1^*$ overall and sustains zero expected payoff for both players.

## Key Experimental Results

### Main Results
Evaluated on a 2021 MacBook Pro (8-core Apple M1 Pro, 32 GB RAM) over random 2p0s-GSAS (each action independently available with probability drawn from $[0.3, 0.5]$) under a fixed 360-second wallclock budget (Figure 1 and Appendix C.4, Figure 8):

| Solver | Access to $\rho$ | Max Game Size within 360 s | Runtime & Scaling Details |
|---|---|---|---|
| Gurobi LP (sequence-form) | Full explicit $\rho$ | $11 \times 11$ | $11\times 11$ requires $13{,}313$ variables and $126{,}904{,}320$ nonzeros; $\approx 293\text{ s}$ avg. solve time (excluding model construction) |
| Multi-scale MWU (Bayesian game solver) | Sample access + known type count $K$ | $6 \times 6$ ($\epsilon=0.3$) | $7\times 7$ takes $609\text{ s}$ on average; runtime scales linearly in $K = 2^n - 1$ |
| **CAT-FTPL (Ours)** | **Sample access only** | **$350 \times 350$** ($\operatorname{SPR} \le 0.05$) | Polynomial wallclock scaling in $|A_i|$, avoiding exponential blow-up |

### Ablation Study
As a theory-and-algorithm paper, the authors evaluate the two stages (CAT-FTPL ranking regret and Algorithm 3 compact weight recovery) across five distinct 2p0s-GSAS benchmarks rather than neural module ablations (Figures 2–3 and Appendix C.2.2, Figures 4–6; Algorithm 3 uses $\lambda = 0.1/\sqrt{T}$ in practice for faster convergence):

| Benchmark Game | Action Size | Availability Structure | Metrics & Repetitions | Empirical Outcome |
|---|---|---|---|---|
| Random Biased Support (RBS) | $100 \times 100$ | First 2 actions always available; remaining available independently with $p \in [0.01, 0.02]$ | Ranking regret ($T=80{,}000$), SPR ($T=100{,}000$ / $120{,}000$, 100 runs) | Empirical $R_{T,i}^{\mathrm{rank}}$ stays far below Theorem 5.5 / Prop. 5.6 bounds; both CAT-FTPL marginals and RSA weights $w_i^T$ converge to low SPR |
| Checkerboard Matching Pennies | $100 \times 100$ | Player 1 gets all even actions + 1 random odd action; Player 2 gets all actions | Same as above (100 runs) | Sublinear ranking regret under adversarial parity structure; RSA compact vectors accurately approximate $\epsilon$-NE |
| Biased RPS & Biased MP | $50 \times 50$ | Player 1 switches randomly across a small set of skewed action subsets; Player 2 gets all actions | Ranking regret ($T=800{,}000$, 20 runs), SPR (100 runs) | Consistent sublinear regret and smooth SPR decay for both CAT-FTPL marginals and RSA weights |
| Modified RPS (Example 4.6) | $3 \times 3$ | Two equiprobable subsets per player | Weight trajectory verification (Figure 7) | Algorithm 3 converges directly to analytical compact NE $w_1^*=(\frac{1}{2},\frac{1}{3},\frac{1}{6})$, $w_2^*=(\frac{2}{5},\frac{2}{5},\frac{1}{5})$ |

### Key Findings
- **Orders-of-magnitude scalability gain**: The sequence-form LP grows to $2^n + n 2^{n-1} + 1$ variables and constraints, stalling Gurobi at $11\times 11$, while Bayesian multi-scale MWU cannot exploit shared actions across subsets and stalls at $6\times 6$ within 360 seconds. CAT-FTPL scales to $350\times 350$ in the same budget using only $O(|A_i|)$ state.
- **Conservative theory, fast empirical convergence**: Observed ranking regrets on $100\times 100$ RBS and Checkerboard MP are much smaller than the worst-case $8\sqrt{|A_i|T\log|A_i|}$ upper bound. Even though Theorem 5.8's finite-time $\operatorname{SPR}^2 = O(1/(p\sqrt{T}))$ bound is loose due to $\ell_2$-to-$\ell_1$ conversion, Algorithm 3 reliably recovers low-SPR compact vectors in practice.
- **Regularization tuning and stage isolation**: Decreasing Algorithm 3's regularization from $\lambda=T^{-1/2}$ to $\lambda=0.1/\sqrt{T}$ noticeably accelerates empirical convergence; running Algorithm 3 on fixed $T=120{,}000$ CAT-FTPL marginals cleanly isolates the compact-recovery error from the regret-minimization error.

## Highlights & Insights
- **A Kuhn-style compactness theorem for GSAS—with a matching impossibility result**: Casting implementability as nonnegative matrix scaling (Menon–Schneider) proves that $|A_i|$-dimensional Luce weights approximate any implementable equilibrium marginal to arbitrary TV accuracy, while a Gilbert–Varshamov coding lower bound proves no polynomial-bit representation exists once player independence is dropped.
- **Clean counterexamples separating sleeping regrets from equilibria**: By constructing compact counterexamples showing that both sleeping external regret and sleeping internal regret fail to guarantee NE convergence, the paper rigorously motivates ranking regret as the right game-theoretic objective for stochastic action sets.
- **Decoupled two-stage pipeline via convex potential optimization**: Formulating weight recovery as minimizing $\Phi(\theta) - \langle \tilde{\mu}_i, \theta \rangle$ cleanly separates online equilibrium learning from compact strategy extraction, making the RSA recovery module directly reusable whenever a target marginal over stochastic choice sets must be realized as Luce weights.

## Limitations & Future Work
- **Reliance on cross-player independence**: The implementable-marginal reduction and compact representation strictly depend on $\rho(S) = \prod_i \rho_i(S_i)$. Real-world constraints (e.g., shared network outages or weather) often induce correlated availabilities across players; identifying structured correlated subclasses that still admit compact representations remains open.
- **Loose finite-time RSA rate and resampling overhead**: Theorem 5.8's overall $\operatorname{SPR} = O(T^{-1/4})$ rate is bottlenecked by the RSA stage rather than CAT-FTPL's $O(T^{-1/2})$ rate. Furthermore, geometric resampling can become expensive when some actions have very low availability probabilities, and CAT-FTPL's hyperparameters depend on the horizon $T$; parameter-free, resampling-free ranking-regret algorithms are a natural next step.
- **Restricted to static 2p0s normal-form games**: Extensions to general-sum GSAS (correlated / coarse correlated equilibria), extensive-form games, and Markovian games are left for future work, and empirical evaluation is currently limited to synthetic matrix games.

## Related Work & Insights
- **vs Bayesian game solvers (Harsanyi 1968; Peng & Rubinstein 2024; Dagan et al. 2024)**: Modeling availability subsets as private types embeds GSAS into Bayesian games, but generic Bayesian solvers either require explicit $\rho$ for exponential sequence-form LPs or incur runtime linear in the number of types $K \le 2^{|A_i|}-1$. This paper exploits shared action payoffs across subsets to achieve polynomial scaling in $|A_i|$.
- **vs Sleeping bandits & stochastic-action MDPs (Kleinberg et al. 2010; Neu & Valko 2014; Boutilier et al. 2018)**: Prior sleeping-bandit methods (such as SleepingCat) and stochastic-action MDPs focus on single-agent regret or planning. This work extends ranking regret, geometric resampling, and implicit exploration to multi-agent zero-sum games and solves the uniquely game-theoretic challenges of equilibrium compactness and strategy recovery.
- **vs Learning in games with exponential action sets (Panageas et al. 2023; Farina et al. 2022)**: Work on congestion and polyhedral games targets tight regret bounds for computing equilibria of the original combinatorial game, whereas stochastic action restrictions in GSAS change the equilibrium set itself and demand new compact representation theorems.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces GSAS with matching positive and negative compactness theorems, a clean ranking-regret reduction, and a complete sample-access solver.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Demonstrates massive scalability over LP and Bayesian solvers up to $350\times 350$ across five benchmark families, though real-world settings and SA ablations are absent.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear motivation, illuminating toy examples (Examples 3.5 and 4.6) and counterexamples, and well-organized proofs.
- Value: ⭐⭐⭐⭐☆ Establishes a solid theoretical and algorithmic foundation for equilibrium computation under stochastic action restrictions.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Online Decision Making with Generative Action Sets](../../ICLR2026/learning_theory/online_decision_making_with_generative_action_sets.md)
- [\[ICLR 2026\] Differentially Private Equilibrium Finding in Polymatrix Games](../../ICLR2026/learning_theory/differentially_private_equilibrium_finding_in_polymatrix_games.md)
- [\[ICLR 2026\] Testing Most Influential Sets](../../ICLR2026/learning_theory/testing_most_influential_sets.md)
- [\[ICLR 2026\] Computing Equilibrium beyond Unilateral Deviation](../../ICLR2026/learning_theory/computing_equilibrium_beyond_unilateral_deviation.md)
- [\[NeurIPS 2025\] The Parameterized Complexity of Computing the VC-Dimension](../../NeurIPS2025/learning_theory/the_parameterized_complexity_of_computing_the_vc-dimension.md)

</div>

<!-- RELATED:END -->

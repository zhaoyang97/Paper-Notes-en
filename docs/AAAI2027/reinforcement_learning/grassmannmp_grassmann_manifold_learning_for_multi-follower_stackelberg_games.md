---
title: >-
  [Paper Note] GrassmannMP: Grassmann Manifold Learning for Multi-follower Stackelberg Games
description: >-
  [AAAI 2027][Reinforcement Learning][Linear Bandits] GrassmannMP represents simultaneous follower responses as subspace projectors and obtains the lowest regret AUC in two simulations.
tags:
  - AAAI 2027
  - Reinforcement Learning
  - Stackelberg Games
  - Linear Bandits
  - Grassmann Manifolds
content_hash: a7bdef83246e3037
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/reinforcement_learning/grassmannmp_grassmann_manifold_learning_for_multi-follower_stackelberg_games/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/reinforcement_learning/grassmannmp_grassmann_manifold_learning_for_multi-follower_stackelberg_games/) for clean math rendering, diagrams, and cross-venue search.

# GrassmannMP: Grassmann Manifold Learning for Multi-follower Stackelberg Games

**Conference**: AAAI 2027 (author-reported; not independently verified)  
**arXiv**: [2612.05186](https://arxiv.org/abs/2612.05186)  
**Code**: [https://github.com/TechCloud-x/GrassmannMP](https://github.com/TechCloud-x/GrassmannMP)  
**Area**: Reinforcement Learning  
**Keywords**: Stackelberg games, linear bandits, Grassmann manifolds, best responses, cumulative regret  
**Web**: [https://en.papernotes.org/AAAI2027/reinforcement_learning/grassmannmp_grassmann_manifold_learning_for_multi-follower_stackelberg_games/](https://en.papernotes.org/AAAI2027/reinforcement_learning/grassmannmp_grassmann_manifold_learning_for_multi-follower_stackelberg_games/)  

## TL;DR

GrassmannMP encodes the simultaneous responses of multiple followers as one subspace projector, selects leader actions with a linear bandit, and obtains a high-probability regret bound under assumptions including exact queries and reward realizability, as well as the lowest regret AUC in two simulations.

## Background & Motivation

In a repeated Stackelberg game, the leader commits to an action and each follower best-responds after seeing it. Several retailers facing one wholesale quote can have different costs and demand profiles, but the leader still chooses only one price per round. The learner sees a noisy aggregate reward and cannot directly tell how much each retailer contributed. Unlike a contextual game that samples one follower type per round, the same quote here reaches all $K$ followers in every round.

Fitting a separate reward model for each follower would require component rewards that the protocol does not provide. Concatenating the response embeddings lets one model use the aggregate reward, but the features can span up to $Kn$ dimensions, where $n$ is the embedding dimension of a single response. The paper looks for shared directions across responses but grants the learner extra information: it can query best responses to candidate actions before committing. This is simulator-assisted online learning, not learning from the rewards of played actions alone.

**Core Idea**: Represent each candidate action by the dominant subspace of its joint response, then choose actions with an optimistic learner that updates from aggregate rewards alone.

## Method

### Overall Architecture

Each round, Candidate Response Embedding turns the followers' best responses into a matrix. Joint Subspace Projection turns that matrix into a feature that does not depend on the choice of basis. Optimistic Action Selection scores candidates from past aggregate rewards and outputs the single leader action to commit to; only that action's noisy aggregate reward feeds back into the online estimator, while the offline-trained normalizing flow remains frozen.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Candidate leader actions"] --> B["Candidate Response<br/>Embedding"]
    B --> C["Joint Subspace<br/>Projection"]
    C --> D["Optimistic Action<br/>Selection"]
    D --> E["Commit to one action"]
    E -.->|Aggregate reward for this action only| F["Update the online estimator"]
    F -.->|Next round| D
```

### Key Designs

**1. Candidate Response Embedding: Separate counterfactual queries from observed rewards**

Before acting, the learner queries each follower's best response $b_j(a)$ to each candidate action $a$. It feeds the action and response into the frozen normalizing flow inherited from GISA. Each embedding is a unit vector in $\mathbb{R}^n$; stacking the vectors as rows yields a $K\times n$ matrix. Thus a candidate price is represented by the responses of all retailers rather than one sampled retailer. The query returns a response, not the payoff for that price.

With $m$ candidates per round, the learner needs $mK$ off-policy response queries. The theoretical horizon $T$ counts only rewards observed after committing to an action, not the cost of the queries. Having an analytic response function or an exact simulator is different from being able to try just one real action; replacing exact queries with a learned approximation does not automatically preserve the theorem.

**2. Joint Subspace Projection: Retain dominant directions, not follower identities**

GrassmannMP runs a thin SVD separately on each candidate's response matrix. It takes the top $k$ right singular vectors as the orthonormal basis $V(a)$ and represents their subspace by its projector:

$$
P(a)=V(a)V(a)^\top,\qquad \psi(a)=\operatorname{vec}(P(a)).
$$

Rotating or reflecting the basis within the subspace does not change the projector, and permuting the input rows leaves the dominant right singular subspace unchanged. This avoids assigning different features to different bases for the same geometry, but it also discards singular values and follower identities. A uniformly positive singular-value gap at the cutoff makes the dominant subspace unique and stable; it does not ensure the subspace determines the reward. Realizability additionally requires a single linear function of the projector feature to give the expected aggregate reward for every action. In particular, actions with identical projectors must have identical expected aggregate rewards.

**3. Optimistic Action Selection: Use past aggregate rewards to guide exploration**

A single regularized least-squares model fits the projector features and scalar rewards from committed actions. To score each candidate, the learner adds an uncertainty bonus to its predicted reward:

$$
U_t(a)=\langle\hat\theta_t,\psi(a)\rangle+\beta_t\|\psi(a)\|_{V_t^{-1}}.
$$

Here $V_t$ is the ridge-regularized sum of past feature outer products; less-explored directions typically have a larger weighted norm. The algorithm approximately maximizes the upper confidence bound, allowing additive error $\eta_t$, and updates just this one estimator once the aggregate reward arrives. Exhaustive search on a finite action set makes the error zero relative to that set. If the benchmark is still the best action from a continuous set, the discretization gap also counts toward the error.

The confidence radius depends on the global feature span. All past projector features belong to a $d_\psi$-dimensional linear space, and each has squared norm $k$. The Gram matrix of the past design therefore has rank at most $d_\psi$ and trace $(t-1)k$. These two facts bound the log determinant, and the elliptical potential lemma then controls the sum of confidence widths. At fixed problem scales with controlled total action-optimization error, Theorem 1 gives a high-probability bound of $\widetilde{O}(d_\psi\sqrt{T})$; Eq. (14) also includes the term $\sum_{t=1}^T\eta_t$. Projector symmetry gives $d_\psi\le n(n+1)/2$, but the local intrinsic dimension $k(n-k)$ cannot replace it: even rank-one projectors across all directions can span the whole space of symmetric matrices.

### A Worked Example

In the paper's NPG setting, each set of response embeddings for 3 retailers makes a $3\times8$ matrix. The method retains one right singular direction per candidate price and forms an $8\times8$ projector. With the 64-point price grid in Appendix C.3 and the per-candidate counts in Appendix B.2, one exhaustive round entails 192 response queries and 64 thin SVDs but yields only 1 observed reward. These counts follow from the algorithm and configuration; they are not wall-clock measurements.

## Key Experimental Results

### Main Results

Table 2 compares a multi-follower Newsvendor Pricing Game (NPG) and a one-dimensional Stackelberg game (R1). Both use $K=3$ heterogeneous followers and a reported horizon of $T=200$. The embedding dimension is $n=8$, with $k=1$ for NPG and $k=2$ for R1. The paper says the adapted baselines have the same response oracle, with hyperparameters selected on a held-out validation seed and evaluated across five seeds (§4.1 and Appendix C).

Cumulative regret $R(t)$ sums, over the first $t$ rounds, the difference between the one-round expected reward of the best fixed action and that of the chosen action. Table 2 defines regret AUC as $\mathrm{AUC}_R=T^{-1}\sum_{t=1}^{T}R(t)$, the average height of the cumulative regret curve over the horizon, not the final average regret $R(T)/T$. The selected baselines illustrate the trade-offs among the metrics in each game.

| Setting | Method | Final cumulative regret ↓ | Regret AUC ↓ | Final cumulative reward ↑ |
|---|---|---:|---:|---:|
| NPG | GrassmannMP | 5.68 | 3.2368 | 110.887 |
| NPG | NeuralUCB | 7.88 | 5.2253 | 108.689 |
| NPG | GISA | 95.69 | 48.5952 | 20.8749 |
| R1 | GrassmannMP | 331.49 | 206.834 | 1922.64 |
| R1 | NeuralUCB | 472.82 | 246.715 | 1781.31 |
| R1 | Grinder | 302.02 | 264.325 | 1951.83 |

In NPG, GrassmannMP's regret AUC is 3.2368 versus 5.2253 for NeuralUCB, the strongest baseline on that metric. The paper reports a reduction of 38.05%; the displayed table values give approximately 38.06%. In R1, it has the lowest AUC but ranks second on final cumulative regret and final cumulative reward.

### Ablation Study

The paper does not report a controlled ablation that holds the other components fixed while removing the projector or changing $k$. The table below instead summarizes a descriptive analysis from Table 3: the dispersion of rewards across followers in R1. The paper does not provide a detailed aggregation formula for this statistic, and the statistic does not establish fairness.

| R1 Config ($K=3$) | Cross-follower reward variance ↓ | Note |
|---|---:|---|
| GrassmannMP | 4308.53 | Lowest point estimate in Table 3 |
| NeuralUCB | 4318.49 | Closest applicable baseline |
| GISA | 4579.44 | Uses spherical embeddings from the same source, but a different aggregation and learner |
| Grinder | 5208.1 | Highest final cumulative reward in Table 2 |

### Key Findings

- R1 illustrates why the full curve and its endpoint should be read separately: GrassmannMP has lower regret AUC than Grinder but higher cumulative regret at the endpoint. Figure 1 uses broader wording than the metric-by-metric results in Table 2; the comparison here follows the table.
- When the NPG sweep increases the follower count to $K\in\{5,10,15,20,25,30\}$, §4.5 reports relative cumulative regret below 10% in the plotted runs. This is a simulation observation, not a theoretical scaling result in $K$. Appendix D.4 describes the sweep's AUC as the sum without division by $T$, so its numerical values should not be mixed with Table 2's AUC.
- Appendix D.1 explicitly reports no singular-value spectra, effective-rank diagnostics, empirical $d_\psi$, or rank sensitivity. The observed gains therefore do not validate the low-rank hypothesis or isolate the effect of any one component.

## Highlights & Insights

- Using projectors instead of SVD basis vectors means the model need not relearn equivalence under basis rotations, vector sign flips, and row reordering from reward feedback. That invariance is an explicit modeling choice and suggests a simple check for feature sufficiency: look for actions with the same projector but different expected rewards.
- The local manifold dimension measures degrees of freedom in a neighborhood, while the global linear span measures the directions a linear regressor must cover. The rank-one counterexample in Appendix B.8 shows why low geometric dimension does not necessarily mean low statistical complexity for a linear bandit.

## Limitations & Future Work

- Exact off-policy queries, a uniform spectral gap, stationary followers, exact linear reward realizability, and control of action-optimization error constrain the guarantee. The theorem does not cover rewards that depend on discarded singular values or follower identities, or responses that can only be predicted approximately; the paper does not claim a matching minimax lower bound.
- Finite grids make upper confidence bounds easy to compare, but the queries, SVDs, dense covariance operations, and candidate quadratic forms are not included in the reward-observation count. Evaluations should report compute and query budgets when increasing the number of candidates or followers.
- A targeted follow-up would compare mean pooling, concatenation, and projection with the same query interface and linear UCB learner. Reporting the spectral gap, empirical feature rank, and reward-fit residuals across $k$ would help separate representation compression, reward sufficiency, and downstream regret.

## Related Work & Insights

- **vs GISA (Liu et al., 2026)**: Both use an offline spherical flow from the same source; the multi-follower GISA adaptation averages spherical features, whereas GrassmannMP extracts the dominant subspace. Table 2 compares adapted methods; the gap alone does not establish that the projector accounts for the whole gain.
- **vs Harris et al. (2024) and Balcan et al. (2026)**: Their original settings sample one follower per round conditional on context; here all followers respond simultaneously and candidate responses can be queried in advance. The native regret bounds should not be compared directly across information protocols.
- **vs low-rank linear bandits (Jun et al., 2019)**: Low-rank structure typically constrains reward parameters. Here the method first compresses the action-induced response matrix, then performs linear regression on projector features. Complexity comparisons still require checking feature span and problem scales.

## Rating

- Novelty: 4/5. Introduces a basis-invariant action representation for simultaneous follower responses.
- Experimental Thoroughness: 3/5. Covers two games and a follower-count sweep but lacks rank diagnostics and controlled ablations.
- Writing Quality: 4/5. Distinguishes the two notions of dimension and clarifies the information model; some captions and metric definitions need cross-checking against the tables and appendix.
- Value: 4/5. Offers a testable representation and well-defined limits for online decisions with access to counterfactual best responses.

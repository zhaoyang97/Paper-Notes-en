---
title: >-
  [Paper Note] Polynomial-Time Algorithm for Thiele Voting Rules with Voter Interval Preferences
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Optimization][Computational Social Choice] Resolving a 10-year-old open problem in computational social choice, this paper proves a structural concavity theorem for interval families under Thiele voting scores and establishes the first polynomial-time exact algorithm for the Voter Interval domain via Lagrangian relaxation and totally unimodular integer linear programming.
tags:
  - "NeurIPS 2026"
  - "Optimization"
  - "Computational Social Choice"
  - "Thiele Voting Rules"
  - "Voter Interval Preferences"
  - "Total Unimodularity"
  - "Lagrangian Relaxation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/polynomial-time_algorithm_for_thiele_voting_rules_with_voter_interval_preference/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/polynomial-time_algorithm_for_thiele_voting_rules_with_voter_interval_preference/) for clean math rendering, diagrams, and cross-venue search.

# Polynomial-Time Algorithm for Thiele Voting Rules with Voter Interval Preferences

**Conference**: NeurIPS 2026  
**arXiv**: [2604.05953](https://arxiv.org/abs/2604.05953)  
**OpenReview**: [https://openreview.net/forum?id=tk5UFZich8](https://openreview.net/forum?id=tk5UFZich8)  
**Area**: Optimization & Theory  
**Keywords**: Computational Social Choice, Thiele Voting Rules, Voter Interval Preferences, Total Unimodularity, Lagrangian Relaxation  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/polynomial-time_algorithm_for_thiele_voting_rules_with_voter_interval_preference/](https://en.papernotes.org/NeurIPS2026/optimization/polynomial-time_algorithm_for_thiele_voting_rules_with_voter_interval_preference/)  

## TL;DR
Resolving a 10-year-old open problem in computational social choice, this paper proves a structural concavity theorem for interval families under Thiele voting scores and establishes the first polynomial-time exact algorithm for the Voter Interval domain via Lagrangian relaxation and totally unimodular integer linear programming.

## Background & Motivation
In an approval election, each voter can approve several candidates, and the rule must elect exactly $k$ of them. A Thiele rule gives a voter $w_i$ additional points for their $i$th approved winner. The weights determine whether the rule rewards total approvals or gives more weight to voters who have fewer representatives. Multiwinner Approval Voting (AV) assigns a constant weight of 1; Proportional Approval Voting (PAV) uses $1/i$; Chamberlin–Courant (CC) counts only the first representative. With unrestricted ballots, PAV and CC are NP-hard, whereas AV can rank candidates by approval count.

Candidate Interval (CI) means candidates can be ordered so that each voter approves a contiguous block. Peters's standard integer linear program (ILP) has a totally unimodular (TU) constraint matrix on CI. Voter Interval (VI) reverses the roles: the voters are ordered, and each candidate's supporters form a block. The approval matrix then has consecutive ones in each column, but adding a cardinality row with a 1 for every candidate destroys the TU guarantee for the standard ILP. Known families of instances have minors with unbounded absolute determinants. This does not imply NP-hardness on VI. Polynomial-time algorithms were known for CC and fixed truncation lengths, alongside some fixed-parameter algorithms, but polynomial-time solvability of PAV on VI was open.

**Core idea: replace “elect exactly $k$ candidates” with a uniform price per seat, solve the priced problem by linear programming, and use structural concavity of interval coverage to recover any size that the price search skips.**

## Method

### Overall Architecture
Given $n$ voters, $m$ candidates, and target size $k$, **Lagrangian Relaxation** replaces the fixed size with a per-seat price, so the problem at each price can be solved exactly by a TU linear program. **Multiplier Search** adjusts the price: if the solver returns size $k$, the algorithm stops; if the sizes jump across $k$, it obtains a smaller and a larger endpoint committee. **Interval Concavity Interpolation** then constructs an optimal size-$k$ committee from actual candidates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["VI ballots and target size k"] --> B["Lagrangian Relaxation<br/>Price seats and recover TU"]
    B --> C["Multiplier Search<br/>Bisect and probe both sides of the breakpoint"]
    C -->|Returns size k| D["Optimal committee of size k"]
    C -->|Sizes bracket k| E["Interval Concavity Interpolation<br/>Balance coverage and recover actual candidates"]
    E --> D
```

### Key Designs

**1. Lagrangian Relaxation: remove the row that obstructs total unimodularity**

Let $A_v$ be voter $v$'s approval ballot. For a committee $W$, the voter's coverage is $|A_v\cap W|$, and their score sums that many terms of their personal weight sequence. The total score $F(W)$ sums over voters. Generalized Thiele allows each voter to use a non-increasing sequence of binary-encoded rational weights $w_i^v\in[0,1]$, without requiring every voter's first weight to equal 1. Nonnegativity makes scores non-decreasing in coverage; non-increasing weights make the marginal gains diminish.

The standard ILP uses binary variables $y_c$ to select candidates and $x_{v,i}$ to claim voter $v$'s $i$th weight. The constraint $\sum_i x_{v,i}\le\sum_{c\in A_v}y_c$ limits the number of claimed weights to the coverage, so it is optimal to take the largest ones. Remove $\sum_c y_c=k$ and maximize $F(W)-\lambda|W|$ instead. In VI voter order each $y_c$ column has a single block of $-1$ entries; reversing the signs of these columns yields consecutive ones. The $x_{v,i}$ columns and variable bounds only add unit columns or rows, preserving TU. The right-hand sides are integral, so after relaxing the variables to $[0,1]$, an integral optimal vertex can still be found in polynomial time.

> Notation check: equation (18) in §4 of arXiv v1 still uses $i\in[k]$, which can truncate scores for committees larger than $k$. This note uses up to $m$ weights per voter to match the full scores used later in the proof. The extra counting columns are still unit columns, so the formulation remains polynomial in size. The last interpolation display in §4 also mixes raw and penalized scores; the explanation below keeps them separate.

**2. Multiplier Search: distinguish hitting the target size from jumping across it**

Let $H(t)$ be the maximum raw score at size $t$. Corollary 9 in §3 shows that $H(t)$ is discretely concave, so successive gains do not increase, and $\lambda_k=H(k)-H(k-1)$ is one price supporting size $k$. Binary search starts in $[0,n]$: a committee that is too large means the price is too low, so raise the lower bound; if it is too small, lower the upper bound. These comparisons are weak: different sizes can tie at the same price, and the solver need not return size $k$.

If the input weights have common denominator $D$, distinct breakpoints are at least $1/D$ apart, measured in points per additional seat. Let $B$ be the total bit length of the input weight denominators. Taking their least common multiple gives $D\le 2^B$, so a tolerance of $\varepsilon=2^{-(B+1)}$ reduces the interval width to at most $\varepsilon$ in $O(\log n+B)$ rounds. If the midpoint still does not return size $k$, perturb it down and up by $\varepsilon$ to straddle the unique relevant breakpoint: the lower price gives the larger $S'$, and the higher price gives the smaller $S$. Both are optimal at the breakpoint price, and their sizes bracket $k$.

**3. Interval Concavity Interpolation: balance coverage, then recover actual candidates**

Theorem 5 first sets aside the candidates common to $S$ and $S'$ and treats their coverage as each voter's starting coverage. Remaining candidates retain their identities even if their support intervals coincide. Sort their left and right endpoints independently and pair endpoints of equal rank. This preserves total coverage. Both endpoints are now non-decreasing in index, so the canonical intervals covering any given voter form a contiguous block in that ordering. Splitting by index parity gives two groups whose coverage differs by at most 1 at every voter. For diminishing marginal gains, this balanced split attains a combined score at least as high as the original split. The groups have the rounded-down and rounded-up midpoint sizes. Their two interpolation bounds sum to the original combined score, so at least one group attains its bound.

The canonical intervals need not be actual candidates. Lemma 7 reverses the swaps that remove adjacent right-endpoint inversions after sorting by left endpoint, recovering the original family in at most $O(u^2)$ swaps, where $u$ is the number of intervals being processed. A reverse swap replaces two overlapping intervals with their union and intersection. If both were selected, keep both replacements; if neither, keep neither; if exactly one, take the union. This preserves the number selected and never decreases coverage at any point, so the raw score cannot drop. Restore the common candidates and repeat the midpoint construction on the side still bracketing $k$, stopping on a hit. Proposition 8 obtains $S\cap S'\subseteq W\subseteq S\cup S'$ in $O(\log m)$ calls, with

$$
F(W)\ge (1-\theta)F(S)+\theta F(S'),\qquad \theta=\frac{k-|S|}{|S'|-|S|}.
$$

When $S,S'$ are optimal at the same breakpoint price $\lambda_k$, their penalized scores are equal, and the optimal raw score $H(t)$ is linear between their sizes. The raw-score lower bound above therefore equals $H(k)$, which is why this last step returns an optimum rather than an approximation.

### A Worked Example
This is an illustrative example, not an experiment from the paper. One voter approves 4 candidates, with weights $(1,1/2,1/2,1/2)$ and target $k=2$. A price just above $1/2$ elects 1 candidate; a price just below it elects all 4. At exactly $1/2$, committees of sizes 1 through 4 all have penalized score $1/2$, so a direct solve might return 1 or 4. Interpolation keeps the one candidate shared by both endpoints and splits the remaining 3 identical support intervals by parity. Taking the singleton group gives 2 winners and raw score $3/2$, exactly the interpolation at size 2 between the endpoint raw scores $1$ and $5/2$.

## Key Experimental Results

### Main Results
This is a theory paper. The two tables summarize proofs and prior complexity results, not measured runtimes, score gains, or other empirical results. The paper reports no datasets, controlled benchmark protocol, hardware, or empirical measurement units.

| Preference domain | Rule | Prior or new result | Evidence |
|---|---|---|---|
| Unrestricted | AV; CC, PAV | AV is polynomial-time solvable; CC and PAV are NP-hard | §1–2 |
| CI | Generalized Thiele | Known polynomial-time algorithm; CI is not treated as a special case of VI | §2 |
| VI | CC and fixed $\ell$-truncated rules | Known polynomial-time algorithms | §1 |
| VI | PAV, Generalized Thiele | This paper proves exact polynomial-time solvability, including voter-specific weights | Theorem 10 |
| Endpoint-Nested (EN) | Generalized Thiele | This paper proves that EN implies CI, so the CI algorithm applies | Theorem 3, Corollary 4 |

### Ablation Study
The paper presents no ablation study. The table only distinguishes the roles of the proof components and what they cannot establish on their own.

| Proof component | Formal guarantee | What it does not guarantee on its own |
|---|---|---|
| TU relaxation at a fixed price | An integral optimal vertex for each solve (§4) | A committee of exactly size $k$ |
| Rational-price search | $O(\log n+B)$ bisection rounds; returns size $k$ directly or proceeds to endpoint solves (§4) | That the LP solver returns the requested size at a breakpoint |
| Interval concavity interpolation | At most $O(u^2)$ right-endpoint swaps per recovery, $O(\log m)$ midpoint constructions (Lemma 7, Proposition 8) | Global optimality from arbitrary endpoints; the endpoints must also be optimal at a common price |

### Key Findings
- Non-TU rules out the direct TU argument for this standard formulation, not every polynomial-time algorithm for it. Conversely, TU gives integrality only for the relaxed problem; optimality at a fixed size still needs concavity.
- §5 and Appendices A/B document one research process, not a model benchmark. Gemini Pro first proposed an incorrect max-flow reduction and then suggested Lagrangian relaxation without proving concavity correctly. Once the authors posed concavity as a stand-alone problem, Gemini Deep Think gave a proof for a restricted version in one call. The paper handles common candidates and more general size gaps and gives a polynomial-time construction.

## Highlights & Insights
- Re-pairing endpoints preserves total coverage while making the index block each voter sees amenable to alternating assignment. The concavity bound depends on how pointwise coverage is split, not on the identity of each re-paired interval.
- The breakpoint separation comes from rational encoding, not empirical tuning. It makes a small price perturbation a provably sufficient algorithmic step.

## Limitations & Future Work
- The proof applies to VI and nonnegative, non-increasing weights. General tree-shaped or multidimensional support sets need not satisfy the endpoint ordering used here; the paper does not settle their tractability.
- The algorithm uses LP, and its bisection bound depends on input bit length. The paper neither establishes strong polynomiality nor benchmarks solver costs. §6 leaves a purely combinatorial, LP-free algorithm as future work.

## Related Work & Insights
- **vs Peters (AAAI 2018)**: CI permits the cardinality constraint to stay in the standard ILP. On VI, this paper removes it and recovers the target size from the priced solutions.
- **vs Betzler et al. (JAIR 2013) & Elkind et al. (IJCAI 2017)**: Previous polynomial-time results on VI included CC and rules with fixed truncation length. The generalized rule here allows each voter their own non-increasing weight sequence.
- **vs Lassota & Sornat (AAAI 2026)**: Known non-TU VI instances have minors of unbounded absolute determinant. The paper bypasses that obstacle for the standard formulation; it does not rule out every possible direct formulation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves the longstanding VI problem for PAV and proves a constructive concavity theorem for interval families.
- Experimental Thoroughness: Not applicable; the paper gives proofs, not empirical measurements.
- Writing Quality: ⭐⭐⭐⭐⭐ Explains the endpoint construction and documents the human–AI collaboration.
- Value: ⭐⭐⭐⭐⭐ Gives an exact polynomial-time algorithm for Generalized Thiele on VI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Polynomial-Time Robust Multiclass Linear Classification under Gaussian Marginals](https://en.papernotes.org/NeurIPS2026/optimization/polynomial-time_robust_multiclass_linear_classification_under_gaussian_marginals/)
- [\[NeurIPS 2026\] The two clocks and the innovation window: When and how generative models learn rules](https://en.papernotes.org/NeurIPS2026/optimization/the_two_clocks_and_the_innovation_windowwhen_and_how_generative_models_learn_rul/)
- [\[NeurIPS 2026\] Sublinear Time Quantum Sensitivity Sampling](https://en.papernotes.org/NeurIPS2026/optimization/sublinear_time_quantum_sensitivity_sampling/)
- [\[NeurIPS 2025\] Learning from Interval Targets](../../NeurIPS2025/optimization/learning_from_interval_targets.md)
- [\[NeurIPS 2026\] Ensemble Modeling for Time Series Forecasting: an Adaptive Robust Optimization Approach](ensemble_modeling_for_time_series_forecasting_an_adaptive_robust_optimization_ap.md)

</div>

<!-- RELATED:END -->

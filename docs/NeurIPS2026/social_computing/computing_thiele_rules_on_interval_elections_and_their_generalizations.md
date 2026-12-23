---
title: >-
  [Paper Note] Computing Thiele Rules on Interval Elections and Their Generalizations
description: >-
  [NeurIPS 2026][Social Computing][Thiele Rules] Establishes polynomial-time computability of all generalized Thiele rules on voter-candidate interval (VCI) and linearly consistent (LC) domains via LP relaxation, and proves NP-completeness on tree representations.
tags:
  - NeurIPS 2026
  - "Social Computing"
  - Computational Social Choice
  - Thiele Rules
  - Approval Voting
date: 2026-10-29
content_hash: d696c0da9dd75177
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/social_computing/computing_thiele_rules_on_interval_elections_and_their_generalizations/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/social_computing/computing_thiele_rules_on_interval_elections_and_their_generalizations/) for clean math rendering, diagrams, and cross-venue search.

# Computing Thiele Rules on Interval Elections and Their Generalizations

**Conference**: NeurIPS 2026  
**arXiv**: [2605.03067](https://arxiv.org/abs/2605.03067)  
**Area**: Social Computing  
**Keywords**: Computational Social Choice, Thiele Rules, Approval-Based Committee Voting, Structured Preferences, Linear Programming Relaxation  
**Web**: [https://en.papernotes.org/NeurIPS2026/social_computing/computing_thiele_rules_on_interval_elections_and_their_generalizations/](https://en.papernotes.org/NeurIPS2026/social_computing/computing_thiele_rules_on_interval_elections_and_their_generalizations/)  

## TL;DR
This paper proves that the standard linear programming (LP) relaxation for computing generalized Thiele rules admits at least one polynomial-time computable integral optimal solution on the voter-candidate interval (VCI) and linearly consistent (LC) domains, establishes that all optimal extreme points are integral under strictly decreasing positive weights such as PAV, and reveals NP-completeness on the tree representation domain.

## Background & Motivation
In approval-based committee voting, voters cast approval ballots over a set of candidates, and a voting rule selects a committee of a fixed size $k$ that maximizes representative welfare. Within this landscape, the class of Thiele rules introduced by Thiele in 1895—most notably Proportional Approval Voting (PAV)—stands out as the gold standard for normative criteria, achieving extended justified representation (EJR), optimal proportionality degrees, and core stability approximations. However, Thiele rules suffer from a severe computational bottleneck: with the sole exception of basic approval voting (AV), essentially all Thiele rules, including PAV and Chamberlin–Courant (CC), are NP-hard to compute on general preference profiles.

To overcome this computational barrier, social choice research has extensively focused on structured, restricted preference domains. Peters (2018) proved that on the candidate interval (CI) domain, where candidates lie on a line and each voter approves a consecutive interval of them, Thiele rules can be solved in polynomial time because the constraint matrix of an integer linear program (ILP) formulation is totally unimodular (TUM). Strikingly, this total unimodularity argument completely collapses on the symmetric voter interval (VI) domain, where voters lie on a line and each candidate is approved by an interval of voters, yielding submatrices with determinants such as $-2$. Consequently, the computational complexity of Thiele rules on the VI domain and its natural superclass, the voter-candidate interval (VCI) domain, remained a prominent open question since 2015.

The key conceptual departure of this paper is that the failure of total unimodularity does not imply the absence of integral optimal solutions in the LP relaxation. Rather than abandoning the linear programming framework, the authors investigate whether the fractional optimal solutions can be structurally rectified into integral ones. **The core idea is that the lack of total unimodularity in VCI matrices is driven entirely by candidate domination; by systematically shifting fractional weights from dominated candidates to dominating candidates in polynomial time, the residual instance reduces to a domination-free submatrix that is guaranteed to be candidate-interval (CI), thereby enabling exact polynomial-time resolution on VCI and linearly consistent (LC) domains.**

## Method

### Overall Architecture
The proposed algorithm takes an approval matrix $A \in \mathcal{A}^{\text{VCI}}$ (or $\mathcal{A}^{\text{LC}}$), a target committee size $k$, and personalized non-increasing weight functions $w=(w^i)_{i \in [n]}$ as input. The computation follows a four-stage pipeline: first, the standard LP relaxation of the Thiele rule is solved to obtain an initial (possibly fractional) optimal solution $(x, y)$; second, a greedy weight-shifting routine transfers fractional mass from donor candidates to dominating recipient candidates until the remaining fractional candidates induce a domination-free submatrix; third, the integral variables are fixed to construct a reduced, domination-free sub-instance $(A', k', w')$; fourth, by leveraging the structural equivalence between domination-free VCI/LC matrices and CI matrices, the residual sub-instance is solved via the totally unimodular CI program to yield an integral committee $W'$, producing the global optimal committee $W_1 \cup W'$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Approval matrix A, committee size k, weights w"] --> B["Stage 1: Solve Standard LP Relaxation<br/>Compute optimal fractional solution (x, y)"]
    B --> C["Stage 2: Domination Weight Shifting<br/>Greedily transfer weight from donor to recipient"]
    C --> D["Stage 3: Domination-Free Residual Reduction<br/>Fix integral assignments and construct sub-instance (A', k', w')"]
    D --> E["Stage 4: CI Domain TUM Solver<br/>Exploit total unimodularity to extract integral W'"]
    E --> F["Output: Combined Optimal Committee W1 ∪ W'"]
```

### Key Designs

**1. Standard LP Relaxation & Representation Canonicalization: Decoupling Auxiliary State from Welfare Curvature**
The formulation builds upon the ILP of Peters (2018), where binary decision variables $x_j \in [0, 1]$ indicate whether candidate $j$ is elected, and auxiliary variables $y_\ell^i \in [0, 1]$ indicate whether voter $i$ has at least $\ell$ approved candidates in the committee. The program maximizes $\sum_{i=1}^n \sum_{\ell=1}^k w_\ell^i y_\ell^i$ subject to $\sum_{j=1}^m x_j = k$ and $\sum_{j \in C_i} x_j = \sum_{\ell=1}^k y_\ell^i$ for each voter $i$. Since the personalized weight vectors $w_1^i \ge w_2^i \ge \dots \ge w_k^i \ge 0$ are non-increasing, any feasible solution $(x, y)$ can be canonicalized without lowering the objective value into a step-vector $y^*$:
$$y_\ell^{*i} = \begin{cases} 1 & \text{if } \ell \le \lfloor \sum_{j \in C_i} x_j \rfloor \\ \sum_{j \in C_i} x_j - \lfloor \sum_{j \in C_i} x_j \rfloor & \text{if } \ell = \lfloor \sum_{j \in C_i} x_j \rfloor + 1 \\ 0 & \text{if } \ell > \lfloor \sum_{j \in C_i} x_j \rfloor + 1 \end{cases}$$
This step-structure proves that the objective value is completely determined by the representation scores $r_i(x) = \sum_{j \in C_i} x_j$, establishing that voter utility is a concave piecewise-linear function of candidate coverage.

**2. Domination Weight Shifting: Polynomial Convergence to Domination-Free Subspaces**
On VCI and LC matrices, total unimodularity is destroyed by nested column subsets where one candidate's supporters strictly contain another's ($N_{j'} \subset N_j$). When candidate $j$ dominates $j'$ with $x_j < 1$ and $x_{j'} > 0$, the algorithm shifts weight by setting $x_j \leftarrow \min(1, x_j + x_{j'})$ and $x_{j'} \leftarrow x_{j'} - \Delta$. Because $N_{j'} \subset N_j$, this shift cannot decrease the representation value $r_i(x)$ for any voter, thereby preserving objective optimality. To guarantee polynomial convergence, the algorithm greedily selects a feasible donor-recipient pair $(j, j')$ that maximizes the surplus supporter difference $|N_j \setminus N_{j'}|$. Each operation drives at least one candidate variable to either $0$ or $1$ while never introducing a new feasible pair with a strictly larger surplus difference, ensuring termination in at most a polynomial number of iterations.

**3. Structural CI Reduction & Extreme Point Integrality: Bridging VCI/LC to Totally Unimodular Polyhedra**
Upon termination of the shifting loop, the candidates are partitioned into $W_0 = \{j \mid x_j = 0\}$, $W_1 = \{j \mid x_j = 1\}$, and fractional candidates $C' = [m] \setminus (W_0 \cup W_1)$. The sub-instance $(A', k', w')$ is formed by setting $k' = k - |W_1|$ and shifting voter weights to $w_\ell^{\prime i} = w_{\ell + \ell_i}^i$, where $\ell_i = |C_i \cap W_1|$. Crucially, by structural lemmas from graph theory, any domination-free VCI or LC matrix is isomorphic to a candidate-interval (CI) matrix. Thus, $A'$ is candidate-interval, and the residual program $\text{LP}_{(A', k', w')}$ possesses a totally unimodular constraint matrix. Solving this sub-instance yields an integral optimal vector $x'$ corresponding to committee $W'$, satisfying $f(W_1 \cup W') = f(x)$. Furthermore, when weights are strictly positive and strictly decreasing (as in PAV), any fractional solution permits bidirectional perturbations within the null space of the residual CI constraints without violating feasibility, which mathematically proves that **every optimal extreme point of $\text{LP}_{(A,k,w)}$ must be strictly integral**.

### A Worked Example
Consider an election with 3 voters and 4 candidates, with approval matrix $A = \begin{pmatrix} 1 & 1 & 0 & 0 \\ 1 & 0 & 1 & 0 \\ 1 & 0 & 0 & 1 \end{pmatrix}$ and target committee size $k=2$.
1. Candidate 1 is supported by $\{1, 2, 3\}$, strictly dominating candidate 2 (supported by $\{1\}$), candidate 3 (supported by $\{2\}$), and candidate 4 (supported by $\{3\}$).
2. Suppose the initial LP solver returns the fractional solution $x_1 = x_2 = x_3 = x_4 = 0.5$, providing representation score $1.0$ to every voter.
3. The shifting routine identifies that candidate 1 dominates candidate 2 with $|N_1 \setminus N_2| = 2$. Weight is shifted from donor $x_2$ to recipient $x_1$, yielding $x_1 = 1.0$ and $x_2 = 0.0$.
4. Variables are partitioned into $W_1 = \{1\}$ and $W_0 = \{2\}$. The remaining candidates are $C' = \{3, 4\}$ with $x_3 = x_4 = 0.5$, and the remaining quota is $k' = 2 - 1 = 1$.
5. The residual submatrix $A' = \begin{pmatrix} 0 & 0 \\ 1 & 0 \\ 0 & 1 \end{pmatrix}$ contains no dominating pairs, which is a trivial CI matrix with a totally unimodular constraint system.
6. The solver selects an integral extreme point for the residual program (e.g., $W' = \{3\}$), producing the final integral committee $W_1 \cup W' = \{1, 3\}$, matching the optimal LP objective.

## Key Experimental Results

### Main Results
The paper provides a definitive theoretical classification of computational complexity and polyhedral integrality for generalized Thiele rules across classical structured preference domains.

| Preference Domain / Matrix Class | Inclusion Hierarchy | TUM Constraint Matrix | Optimal Extreme Point Integrality (PAV) | Computational Complexity |
|---|---|---|---|---|
| Candidate Interval (CI) | Baseline Domain | Yes (Peters, 2018) | Always Integral | Polynomial Time $O(\text{poly})$ |
| Voter Interval (VI) | Classical Open Domain | No ($\det = -2$ submatrix) | Always Integral (Theorem 3) | Polynomial Time $O(\text{poly})$ |
| Voter-Candidate Interval (VCI) | $\text{CI} \cup \text{VI} \subseteq \text{VCI}$ | No ($\det = -2$ submatrix) | Always Integral (Theorem 3) | Polynomial Time $O(\text{poly})$ |
| Linearly Consistent (LC / VCCI) | $\text{VCI} \subsetneq \text{LC}$ (Strict superset) | No | Always Integral (Theorem 4) | Polynomial Time $O(\text{poly})$ |
| Tree Representation (TR) | Orthogonal Tree Generalization | No | Contains Fractional Extreme Points | NP-Complete (Theorem 8) |

### Ablation Study
The paper conducts structural theoretical ablations and counterexample analyses evaluating the necessity of domination removal, weight strictness, and graph topology.

| Structural Configuration / Axiomatic Variant | Constraint Matrix Property | Extreme Point Behavior | Theoretical Consequence & Evidence |
|---|---|---|---|
| Full VCI Matrix with Uneliminated Domination | Non-TUM ($\det = -2$) | Fractional extreme points exist | Example 2 counterexample: all-zero or CC weights admit $x_j=0.5$ as extreme point |
| Greedy Weight Shifting on Dominated Pairs | Residual submatrix is TUM | At least one integral optimum exists | Lemma 1 & 2: Domination-free VCI/LC matrices strictly reduce to CI matrices |
| Strictly Positive & Decreasing Weights (PAV) | Non-TUM full matrix | All optimal extreme points are integral | Theorem 3 & 4: Residual perturbations contradict extreme point definition |
| Tree Representation (Star Tree Topology) | Non-TUM with branching | Unsolvable in polynomial time | Theorem 8: Polynomial reduction from Set Cover even when subtrees are singletons |
| Tree Representation with All Nodes as Candidates | Branching tree constraints | Unsolvable in polynomial time | Corollary 1: Introducing $L \ge n$ dummy voters preserves NP-completeness under CC |

### Key Findings
- The computational bottleneck in VCI preferences resides entirely in candidate domination relationships; once fractional weights among dominating pairs are shifted to saturation, the residual problem projects onto a totally unimodular face of the polytope.
- The theoretical boundary between structured preference domains is formally unified: the paper proves that the linearly consistent domain (LC) is geometrically identical to the voter-contains-candidate-interval domain ($\mathcal{A}^{\text{LC}} = \mathcal{A}^{\text{VCCI}}$) and strictly contains the VCI domain ($\mathcal{A}^{\text{VCI}} \subsetneq \mathcal{A}^{\text{LC}}$) via a $7 \times 7$ counterexample analyzed through $L/R$ labeling conflicts.
- Moving from 1D linear arrangements to tree-structured metric graphs completely destroys tractability: even on the simplest star trees where candidates or voters are single leaf vertices, winner determination under Chamberlin–Courant collapses into NP-completeness.

## Highlights & Insights
- Bypassing the total unimodularity barrier: Instead of attempting to prove that the constraint matrix is TUM (which was known to be false), the paper demonstrates that fractional solutions can be constructively re-routed into integral optima via greedy weight shifting.
- Resolving a ten-year open question: Settles the long-standing open problem regarding the computational complexity of PAV and Thiele rules on voter interval (VI) elections, while simultaneously pushing the tractability frontier to VCI and LC profiles.
- Algorithmic generalizability: The paradigm of identifying sub-structures that break total unimodularity and eliminating them via welfare-preserving weight redistributions offers a blueprint for attacking other NP-hard committee rules, such as max-Phragmén.

## Limitations & Future Work
- The algorithm relies on general interior-point or ellipsoid methods for solving the initial LP, leaving open the discovery of purely combinatorial, strongly polynomial algorithms (such as dynamic programming).
- While tree representations are shown to be NP-complete on unconstrained stars, the exact complexity boundary on trees with bounded maximum degree or bounded pathwidth remains unexplored.
- The analysis is confined to one-dimensional interval metrics; establishing computational boundaries for 2D-Euclidean approval elections or multidimensional hyper-rectangles remains an open challenge.

## Related Work & Insights
- **vs Peters (2018)**: Peters established the polynomial tractability of Thiele rules on CI elections using TUM, but left the VI and VCI domains open due to $\det = -2$ violations; this paper resolves Peters' open question by proving integral solvability despite the absence of TUM.
- **vs Manurangsi and Sornat (2026)**: A concurrent independent work resolved the VI domain using binary search over the Lagrangian relaxation of Peters' LP via human-AI collaboration; this paper avoids Lagrangian relaxations and binary search entirely, presenting a direct weight-shifting proof that readily generalizes to VCI and LC domains.
- **vs Pierczyński and Skowron (2022)**: Introduced linearly consistent profiles for weak orders without establishing their exact topological relationship with VCI; this paper proves $\text{VCI} \subsetneq \text{LC}$ and introduces the intuitive VCCI interval-containment characterization.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves a celebrated open question in computational social choice regarding VI/VCI Thiele rules and establishes the strict hierarchy $\text{VCI} \subsetneq \text{LC} = \text{VCCI}$.
- Experimental Thoroughness: ⭐⭐⭐⭐ Theoretical proofs, counterexamples, and hardness reductions are exhaustive and mathematically rigorous, though empirical running-time benchmarks on synthetic elections are omitted.
- Writing Quality: ⭐⭐⭐⭐⭐ Exemplary mathematical clarity, precise geometric intuitions, and elegant lemma progression.
- Value: ⭐⭐⭐⭐⭐ Provides foundational algorithmic and structural breakthroughs for approval-based multiwinner elections on restricted domains.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Afterlife Delegation Protocol: Speculative Design of Self-Sovereign Agents that Outlive Their Principals](https://en.papernotes.org/NeurIPS2026/social_computing/afterlife_delegation_protocol_speculative_design_of_self_sovereign_agents/)
- [\[NeurIPS 2026\] Computing All Optimal Partial $p$-Wasserstein Matchings on the Line](https://en.papernotes.org/NeurIPS2026/others/computing_all_optimal_partial_p-wasserstein_matchings_on_the_line/)
- [\[ICML 2026\] ParalESN: Enabling Parallel Information Processing in Reservoir Computing](../../ICML2026/others/paralesn_enabling_parallel_information_processing_in_reservoir_computing.md)
- [\[ACL 2025\] Inferring Functionality of Attention Heads from their Parameters](../../ACL2025/others/inferring_functionality_of_attention_heads_from_their_parameters.md)
- [\[AAAI 2026\] Judging by the Rules: Compliance-Aligned Framework for Modern Slavery Statement Monitoring](../../AAAI2026/others/judging_by_the_rules_compliance-aligned_framework_for_modern_slavery_statement_m.md)

</div>

<!-- RELATED:END -->

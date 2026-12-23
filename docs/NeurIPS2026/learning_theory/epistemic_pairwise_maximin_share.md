---
title: >-
  [Paper Note] Epistemic Pairwise Maximin Share
description: >-
  [NeurIPS 2026][Learning Theory][Fair Division] This paper introduces Epistemic Pairwise Maximin Share (EPMMS) and Epistemic Groupwise Maximin Share (EGMMS), establishes a polynomial-time 4/5-EPMMS allocation for additive valuations, proves the existence of exact EGMMS allocations for bivalued valuations, and shows that exact EPMMS allocations always exist for instances with three agents or two agent types.
tags:
  - "NeurIPS 2026"
  - "Learning Theory"
  - "Fair Division"
  - "Indivisible Goods"
  - "Pairwise Maximin Share"
  - "Epistemic Relaxation"
  - "Leximin Solution"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/epistemic_pairwise_maximin_share/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/epistemic_pairwise_maximin_share/) for clean math rendering, diagrams, and cross-venue search.

# Epistemic Pairwise Maximin Share

**Conference**: NeurIPS 2026  
**arXiv**: [2606.18921](https://arxiv.org/abs/2606.18921)  
**OpenReview**: [https://openreview.net/forum?id=6pVA0fm67W](https://openreview.net/forum?id=6pVA0fm67W)  
**Area**: Learning Theory  
**Keywords**: Fair Division, Indivisible Goods, Pairwise Maximin Share, Epistemic Relaxation, Leximin Solution  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/epistemic_pairwise_maximin_share/](https://en.papernotes.org/NeurIPS2026/learning_theory/epistemic_pairwise_maximin_share/)  

## TL;DR
This paper introduces Epistemic Pairwise Maximin Share (EPMMS) and Epistemic Groupwise Maximin Share (EGMMS), establishes a polynomial-time 4/5-EPMMS allocation for additive valuations, proves the existence of exact EGMMS allocations for bivalued valuations, and shows that exact EPMMS allocations always exist for instances with three agents or two agent types.

## Background & Motivation
The problem of fair division of indivisible goods among $n$ agents with differing preferences is a cornerstone of algorithmic mechanism design, with direct applications ranging from assigning elective course seats to distributing conference review workloads. For two agents, the classical cut-and-choose protocol provides an elegant and canonical standard of fairness. When generalized to three or more agents, however, natural envy-free allocations may fail to exist even with a single good. To reconcile this challenge, modern literature has converged on two principal relaxations: envy-freeness up to any good (EFX) and pairwise maximin share (PMMS). While EFX requires that envy disappears upon the removal of any item from the envied bundle, PMMS demands that any agent $i$ receives at least their 2-maximin share over the pooled items $X_i \cup X_j$ with any other agent $j$. Under mild non-degeneracy assumptions, PMMS is strictly stronger than EFX. However, whether either condition can be guaranteed for an arbitrary number of agents under general additive valuations has remained a prominent and long-standing open problem.

A recent breakthrough in the study of EFX came through the lens of epistemic relaxation. In Epistemic EFX (EEFX), each agent can independently verify fairness by hypothetically reshuffling the goods held by other agents into a virtual EFX allocation according to their own subjective valuation, without requiring the real partition among other agents to be EFX. This relaxation proved remarkably tractable: EEFX was established for additive valuations via an identical-rankings reduction and Envy Cycle Elimination, and later extended to general monotone valuations via the Lone Divider approach. The natural question then arises: can this powerful epistemic perspective be brought to bear on the significantly stronger and much less understood concept of PMMS?

Investigating this question reveals fundamental barriers: the existing algorithmic machinery developed for EEFX inherently breaks down when applied to PMMS. Specifically, while an envy cycle elimination step preserves the EFX guarantee, eliminating an envy cycle in a PMMS allocation can degrade the guarantee to as low as $\frac{2\alpha}{2+\alpha} \le \frac{2}{3}$. Furthermore, the Lone Divider approach relies on a hereditary feasibility property where sub-instance feasibility implies global feasibility; this property fails for EPMMS under explicit counterexamples. Finally, unlike EEFX (which is strictly implied by MMS), MMS does not imply EPMMS. **The core idea of this paper is to establish an ordering reduction to identical-ranking instances for pairwise and groupwise maximin shares, prove that non-degenerate additive valuations admit a tight 4/5-PMMS allocation under Envy Cycle Elimination, and leverage leximin partitions to guarantee exact EGMMS/EPMMS in bivalued instances, three-agent instances, and two-type instances.**

## Method

### Overall Architecture
The paper's method structures the algorithmic treatment of EPMMS into two primary tiers. First, it establishes a formal ordering framework that reduces instances with arbitrary rankings over items to structured instances where all agents share an identical ranking over items. Second, within this identical-rankings space, specialized algorithmic pipelines are constructed depending on the valuation class: a non-degenerate perturbed cycle-elimination algorithm for general additive valuations, a recursive leximin-prefix extraction algorithm for bivalued valuations, and specialized partition-selection protocols for three-agent and two-type settings. The resulting allocations and their certificates are then mapped back to the original instance via an invariant-preserving picking sequence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Fair Division Instance with Additive/Bivalued Valuations"] --> B["Identical Rankings Reduction<br/>Order items by ranks and apply Pick routine via Lemma E.5"]
    B --> C{"Check Valuation Class and Setting"}
    C -->|General Additive Valuations| D["Non-Degenerate Envy Cycle Elimination<br/>Infinitesimal perturbation + greedy unenvied allocation + cycle swap"]
    C -->|Bivalued Valuations a, b| E["Recursive Leximin Partitioning<br/>Sort by b-prefix length + select min-cardinality leximin bundle"]
    C -->|Three Agents / Two Types| F["Structured Partitioning Protocol<br/>Combine leader leximin with follower 2-way leximin division"]
    D --> G["Output: 4/5-EPMMS and EEFX Allocation"]
    E --> H["Output: Exact EGMMS Allocation (implies MMS & EPMMS)"]
    F --> I["Output: Exact EPMMS Allocation (with IMMP for 3 agents)"]
```

### Key Designs

**1. Identical Rankings Reduction: Preserving Pairwise and Groupwise Epistemic Guarantees**
In fair division with diverse agent preferences, combinatorial explosions in pairwise reallocations present major analytical challenges. To circumvent this, the paper establishes a rigorous reduction from arbitrary rankings to identical rankings. For an instance $\mathcal{I}$, each agent's items are sorted by valuation descending order, inducing an ordered valuation function $\hat{v}_i(T) = v_i(\{ \ell_t \mid t \in T \})$. A base allocation $\hat{X}$ is computed on the identical-rankings instance $\hat{\mathcal{I}}$, defining a picking sequence $L = (a_1, \ldots, a_m)$ where $a_k = i$ if the $k$-th item in $\hat{\mathcal{I}}$ belongs to agent $i$. In the original instance, agents execute $\text{Pick}(\mathcal{I}, L)$, picking their favorite remaining good at their designated turn. Crucially, by extending the structural bijection lemma of Caragiannis et al., there exists a bijection $\pi_i: [m] \to M$ such that every item allocated to agent $i$ weakly improves in rank ($r_i(\pi_i(j)) \le j$) and every unallocated item weakly degrades ($r_i(\pi_i(j)) \ge j$). By applying the algebraic expansion:
$$\hat{v}_i(\hat{X}_i \setminus \hat{R}) + (1-\alpha) v_i(R) \ge \alpha \hat{v}_i(\hat{P}_1 \setminus \hat{R})$$
the certificate $\hat{Y}^i$ from the ordered instance is pulled back into a certified $\alpha$-EPMMS (and $\alpha$-EGMMS) allocation in the original instance.

**2. Non-Degenerate Envy Cycle Elimination: Achieving a Tight 4/5-PMMS Bound**
While envy cycle elimination preserves EFX, a single cycle elimination step on an arbitrary PMMS allocation can degrade the share to $\frac{2\alpha}{2+\alpha} \le \frac{2}{3}$. The paper identifies that non-degeneracy (i.e., no two distinct bundles share the same value for any agent) is an indispensable requirement to overcome this 2/3 bottleneck. By perturbing each item valuation by an infinitesimal quantity $v_i'(g_j) = v_i(g_j) + \varepsilon \cdot 2^j$ such that $\varepsilon \cdot 2^{m+1} < \delta$, ties are eliminated while preserving both rankings and strict bundle comparisons. On an identical-rankings non-degenerate instance, goods are assigned greedily to an unenvied agent, resolving envy cycles as they arise. When an item $g$ is assigned to a bundle $X_j \setminus \{g\}$, if $v_i(g) \le \frac{1}{2} v_i(X_i)$, additivity yields:
$$\mu_i(2, X_i \cup X_j) \le \frac{1}{2}(v_i(X_i) + v_i(X_j \setminus \{g\}) + v_i(g)) \le \frac{5}{4} v_i(X_i) \implies v_i(X_i) \ge \frac{4}{5} \mu_i(2, X_i \cup X_j)$$
Conversely, if $v_i(g) > \frac{1}{2} v_i(X_i)$, the identical ranking and non-degeneracy conditions force $|X_j| = 2$ ($X_j = \{g', g\}$) and guarantee that an earlier agent held a singleton $h \in X_i$ with $v_i(h) > v_i(g') > v_i(g)$, bounding $\mu_i(2, X_i \cup X_j) \le v_i(X_i)$. This establishes a polynomial-time 4/5-PMMS allocation under identical rankings, and hence a 4/5-EPMMS allocation in general.

**3. Recursive Leximin Prefix Stripping: Establishing Exact EGMMS for Bivalued Valuations**
Under bivalued valuations where $v_i(g) \in \{a, b\}$ with $0 \le a < b$, identical rankings imply that each agent's preference is completely specified by the length of their high-value prefix $p_b(i)$. The paper extends Feige's MMS framework for bivalued valuations, introducing a vital departure: whereas Feige selects an arbitrary MMS partition (which fails to guarantee EPMMS), this paper strictly computes the leximin partition $(B_i^i, \ldots, B_n^i)$ of the remaining items $M^{(i)}$ under $v_i$. Agent $i$ takes the bundle of minimum cardinality, packing it with the highest-indexed available items from $p_b(i) \cap M^{(i)}$. The certificate $Y^i = (X_1, \ldots, X_i, B_{i+1}^i, \ldots, B_n^i)$ is verified via backward induction on $j_1 = \min(J)$ for all $i \in J \subseteq [n]$. By proving the Leximin Substitution Lemma (Lemma 5.2), removing a bundle from an optimal leximin partition preserves leximin optimality on the sub-instance. If $j_1$ receives an item from $p_b(i)$, the common valuation over remaining items ensures that the certificate suffix is a valid leximin partition, satisfying GMMS. If $j_1$ receives only low-value items, the MMS Monotonicity Lemma (Lemma 5.3) or an averaging bundle-swapping argument completes the induction, yielding exact EGMMS.

**4. Structured Partitioning Protocols: Exact EPMMS for 3 Agents and 2 Types**
MMS allocations are known not to exist in general for instances with three additive agents or two types of additive agents. To achieve exact EPMMS in these settings:
- For three agents ($v_2, v_3$ PMMS-feasible): Agent 1 computes a global leximin partition $(X_1, X_2, X_3)$. Assuming $X_1$ is agent 2's least-preferred bundle, agent 2 computes a 2-way leximin partition $(X_2', X_3')$ of $X_2 \cup X_3$. Agent 3 selects their favorite bundle among $\{X_1, X_2', X_3'\}$. If $X_1$ remains, agent 1 takes $X_1$ and agent 2 takes the remaining bundle; if agent 3 takes $X_1$, agent 2 takes their favorite among $\{X_2, X_3\}$ and agent 1 receives the remaining bundle. This guarantees EPMMS for all three agents and additionally satisfies Individually MMS-Satisfying or PMMS-Satisfying (IMMP).
- For two agent types ($\alpha$ and $\beta$ with $v_\beta$ PMMS-feasible): A global leximin partition into $n$ bundles is computed under $v_\alpha$. The $|N_\alpha|$ least-valuable bundles according to $v_\beta$ are allocated to agents in $N_\alpha$. The remaining pooled goods are repartitioned into an internal leximin partition of $|N_\beta|$ bundles under $v_\beta$. Agents in $N_\beta$ suffer no PMMS envy due to valuation dominance and internal leximin optimality, while agents in $N_\alpha$ take the original global partition as their EPMMS certificate.

### Loss & Training
This work is entirely theoretical and discrete; there is no numerical loss function or continuous training regime. The computational efficiency of the framework is governed by:
1. **Envy Cycle Elimination Convergence**: In Algorithm 1, each iteration either assigns an unallocated item (at most $m$ times) or eliminates a directed envy cycle via bundle rotation. Because bundle valuations strictly increase along any envy cycle and the set of possible bundle value vectors is finite, non-degeneracy ensures polynomial-time termination in $O(m \cdot n^3)$ steps.
2. **Dynamic Programming for Bivalued Leximin**: Although computing leximin allocations is NP-hard in general, for identical bivalued valuations with $N_a$ items of value $a$ and $N_b$ items of value $b$, an exact leximin vector is computed via dynamic programming over state space $\text{DP}[k][n_a][n_b]$ ($1 \le k \le n, n_a \le N_a, n_b \le N_b$). Transitions iterate over $(i, j)$ item assignments in $O(N_a N_b)$ per state, running in $O(n \cdot N_a^2 N_b^2)$ polynomial time.

## Key Experimental Results

### Main Results
The primary theoretical guarantees, approximation ratios, and computational complexities established in the paper are summarized below in comparison with previous state-of-the-art results:

| Setting & Valuation Class | Fairness Criterion | Ours | Prev. SOTA | Gain / Theoretical Impact |
|---|---|---|---|---|
| Additive Valuations ($n$ agents) | Multiplicative PMMS Approximation | **4/5-EPMMS** (Poly-time) | 0.781-PMMS (Kurokawa [42]) / 1/2-PMMS (EF1) | First epistemic PMMS result; strictly improves approximation factor to 0.8 |
| Bivalued Valuations ($v_i(g) \in \{a,b\}$) | Exact Share & Envy Guarantee | **Exact EGMMS** (Poly-time) | MMS (Feige [30]) / EFX (Amanatidis [8]) | Substantially strengthens Feige's MMS guarantee to groupwise epistemic share |
| 3 Additive Agents | Compound Share/Envy Property | **Exact EPMMS + IMMP** | EFX (Chaudhury [25]) / 2/3-PMMS | Solves exact EPMMS where classical MMS allocations need not exist |
| Two Types of Additive Agents | Exact Fairness Existence | **Exact EPMMS** | EFX (Mahara [47]) / Non-existence of MMS [29] | Bypasses the non-existence of MMS for two agent types |
| Additive with Identical Rankings | PMMS Approximation Bound | **Tight 4/5-PMMS + EFX** | 2/3-PMMS (fails without non-degeneracy) | Resolves gap in literature and proves tight 4/5 factor under non-degeneracy |

### Ablation Study
The necessity and tightness of the foundational lemmas and structural assumptions were verified through explicit counterexamples:

| Mechanism / Assumption Config | Perturbation / Degeneracy Status | Measured Metric Limit | Failure Mode / Analytical Implication |
|---|---|---|---|
| Single Envy-Cycle Step | Unconstrained Additive Instance | **$\le \frac{2\alpha}{2+\alpha}$** (equals 2/3 at $\alpha=1$) | Prop. A.1 constructs 3-agent 6-item instance where one cycle swap collapses 1-PMMS to 2/3 |
| Non-Degeneracy Assumption | Zero-Valued Items Permitted | **$\le 2/3$-PMMS** | Obs. F.1 presents a 3-agent 7-item identical-ranking instance where Algorithm 1 yields only 2/3 |
| Non-Degeneracy Assumption | All Items Strictly Positive | **$\le 3/4$-PMMS** | Obs. F.2 presents a 3-agent 7-item positive-valued instance where Algorithm 1 yields only 3/4 |
| Tightness of Algorithm 1 | Full Perturbation Framework | **Strictly 4/5-PMMS** | Prop. D.1 constructs a 3-agent 9-item instance where output ratio approaches 4/5 as $\varepsilon \to 0$ |
| Partition Choice in Alg. 2 | Arbitrary MMS instead of Leximin | **EGMMS Fails** | Obs. A.7 shows that arbitrary MMS partitions do not provide valid EPMMS/EGMMS certificates |
| Monotone Valuations ($n=2$) | General Subadditive/Monotone | **EPMMS Non-existent** | For $n=2$, EPMMS coincides with PMMS; inherits non-existence from Byrka et al. [22] |

### Key Findings
- **Envy Cycle Collapse on PMMS**: Unlike EFX which is naturally closed under bundle permutation along envy cycles, PMMS undergoes severe degradation during cycle swaps. The non-degeneracy condition is essential to prevent cyclic degradation below 4/5.
- **Incomparability of MMS and EPMMS**: Although EEFX is strictly implied by MMS, Observation A.7 demonstrates that MMS does not imply EPMMS, nor does EPMMS imply MMS, establishing a fundamental separation between epistemic envy-freeness and epistemic share guarantees.
- **Groupwise Maximality via Leximin**: In bivalued settings, the lexicographic maximin allocation retains recursive optimality under sub-bundle extraction (Lemma 5.2), providing the exact algebraic backbone needed to certify fairness across all arbitrary agent subgroups.

## Highlights & Insights
- **Opening the Epistemic Frontier for PMMS**: While epistemic fairness was previously regarded primarily as an analytical vehicle for EFX, this paper demonstrates that pairwise and groupwise maximin shares can be effectively studied under epistemic certificates, overcoming traditional roadblocks.
- **The Power of Infinitesimal Non-Degeneracy**: By injecting structured perturbations $\varepsilon \cdot 2^j$ into item values, the algorithm breaks all ties and prevents pathological cycles, providing an elegant and principled bridge from discrete identical rankings to continuous general instances.
- **Unified Inductive Architecture**: The backward induction proof over minimal group indices $j_1$ combined with the leximin substitution and MMS monotonicity lemmas offers a template for proving groupwise fairness guarantees in discrete allocations.

## Limitations & Future Work
- **Existence of Exact EPMMS for Additive Valuations**: While a 4/5-approximation is achieved, whether exact (1-factor) EPMMS allocations always exist for general additive valuations (even for four agents) remains an unresolved open problem.
- **General Complexity of Leximin**: While leximin partitions are efficiently computable for bivalued valuations via dynamic programming, computing leximin allocations under general additive valuations is NP-hard, limiting its direct algorithmic deployment.
- **Submodular and Complementary Valuations**: Because PMMS fails to exist even for two agents with general monotone valuations, EPMMS cannot exist beyond restricted valuation classes without further structural relaxations.

## Related Work & Insights
- **vs. Caragiannis et al. (IJCAI 2023 [23])**: Introduced EEFX via identical-rankings reduction and envy cycle elimination. This paper demonstrates that EEFX techniques break down for PMMS (yielding at most 2/3), and designs a non-degenerate perturbation framework achieving a tight 4/5-EPMMS factor.
- **vs. Feige (2022 [30])**: Established MMS existence for bivalued valuations. This paper replaces arbitrary MMS partitions with leximin partitions, elevating the fairness guarantee to exact EGMMS, which strictly implies Feige's MMS result.
- **vs. Chaudhury et al. (JACM 2024 [25])**: Proved EFX existence for three agents. This paper proves the existence of EPMMS and IMMP for three additive agents, addressing the open gap where exact PMMS remains unknown.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates EPMMS and EGMMS, establishes foundational separation theorems, and introduces elegant leximin-based certificate mechanisms.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Pure theoretical discrete mathematics paper with complete proofs, tight approximation bounds, and rigorous counterexamples.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured narrative with lucid motivation, precise lemma formulation, and self-contained proofs.
- Value: ⭐⭐⭐⭐⭐ Represents a breakthrough in discrete fair division, providing fresh momentum for resolving long-standing PMMS and EFX open problems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Uncertainty-Aware Probabilistic Constrained Clustering from Entangled Pairwise Supervision](https://en.papernotes.org/NeurIPS2026/learning_theory/uncertainty_aware_probabilistic_constrained_clustering_from_entangled/)
- [\[ICLR 2026\] Score-Based Density Estimation from Pairwise Comparisons](../../ICLR2026/learning_theory/score-based_density_estimation_from_pairwise_comparisons.md)
- [\[ICLR 2026\] CLEAR: Calibrated Learning for Epistemic and Aleatoric Risk](../../ICLR2026/learning_theory/clear_calibrated_learning_for_epistemic_and_aleatoric_risk.md)
- [\[ICLR 2026\] Epistemic Uncertainty Quantification To Improve Decisions From Black-Box Models](../../ICLR2026/learning_theory/epistemic_uncertainty_quantification_to_improve_decisions_from_black-box_models.md)
- [\[ICLR 2026\] Minimax Rates for Learning Pairwise Interactions in Attention-Style Models](../../ICLR2026/learning_theory/minimax_rates_for_learning_pairwise_interactions_in_attention-style_models.md)

</div>

<!-- RELATED:END -->

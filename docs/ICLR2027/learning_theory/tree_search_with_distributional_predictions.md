---
title: >-
  [Paper Note] Tree Search With Distributional Predictions
description: >-
  [ICLR 2027][Learning Theory][Learning-Augmented Algorithms] A deterministic distributional tree-search algorithm achieving asymptotically tight O(H(p) + k log eta) expected query complexity via boundary compression and geometric doubling.
tags:
  - ICLR 2027
  - Learning Theory
  - Learning-Augmented Algorithms
  - Tree Search
  - Distributional Predictions
date: 2026-12-19
content_hash: 603fb937216a5df9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/tree_search_with_distributional_predictions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/tree_search_with_distributional_predictions/) for clean math rendering, diagrams, and cross-venue search.

# Tree Search With Distributional Predictions

**Conference**: ICLR 2027  
**arXiv**: [2609.32260](https://arxiv.org/abs/2609.32260)  
**OpenReview**: [https://openreview.net/forum?id=zzqLU5eSbj](https://openreview.net/forum?id=zzqLU5eSbj)  
**Area**: Learning Theory  
**Keywords**: Learning-Augmented Algorithms, Tree Search, Distributional Predictions, Pathwidth, Earth Mover's Distance  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/tree_search_with_distributional_predictions/](https://en.papernotes.org/ICLR2027/learning_theory/tree_search_with_distributional_predictions/)  

## TL;DR
This paper designs a deterministic learning-augmented algorithm for searching a hidden target in a tree of pathwidth $k$ given a predicted target distribution of unknown quality, achieving an asymptotically tight $O(H(p) + k\log\eta)$ expected query complexity and cutting query counts by 19%–25% under severe support mismatch on real road networks and million-vertex synthetic trees.

## Background & Motivation
Learning-augmented algorithms leverage machine-learned or historical predictions to surpass worst-case bounds when predictions are accurate (consistency), degrade gracefully as prediction error grows (smoothness), and retain classical guarantees when predictions fail (robustness). In the Search on Trees problem, an algorithm locates an unknown target vertex $t$ in a tree $T$ via a direction oracle that reveals which neighbor of a queried vertex lies on the unique path toward $t$. Prior work established sharp results at two extremes: when the exact target distribution $p$ is known, weighted-centroid search is a 2-approximation to the instance-optimal strategy (Berendsohn et al., 2023); when only a single predicted vertex $s$ is provided, Dinitz and Dong (2026) achieved a tight $O(k\log\mathrm{dist}(s,t))$ query bound on trees of pathwidth $k$.

In practice, however, ML models and historical logs naturally output probability distributions $\widehat{p}$ of unknown accuracy rather than single points. Extending the distributional binary-search strategy on paths (Dinitz et al., 2024) to trees hits a structural obstacle: after any sequence of weighted-midpoint queries on a path, the remaining feasible interval has at most two boundary endpoints, whereas on a tree, repeated weighted-centroid queries can carve out a feasible subtree with arbitrarily many boundary vertices adjacent to eliminated regions. Launching a point-prediction recovery routine from every boundary vertex would blow up the query budget.

The authors resolve this barrier by exploiting the centroid property itself to shrink the boundary set before entering point-prediction recovery. **Core idea: alternate geometrically doubling stages of $\widehat{p}$-weighted centroid pruning and bounded-pathwidth point-prediction recovery, bridged by a logarithmic-cost boundary compression subroutine that collapses arbitrarily many boundary vertices into at most two candidate anchors without increasing their distance to the target, yielding an asymptotically tight $O(H(p) + k\log\eta)$ expected query bound.**

## Method

### Overall Architecture
Given a tree $T=(V,E)$ and a predicted distribution $\widehat{p}$, the algorithm maintains a connected feasible subtree $F$ containing the target $t$ (initially $F=T$) and proceeds in stages $i=0,1,2,\dots$. Each stage executes three phases in sequence: $2^i$ weighted-centroid queries under $\widehat{p}$ to rapidly strip away predicted mass, a boundary compression pass that reduces the boundary $\partial F$ to at most two anchors, and $2^i$ round-robin queries of the bounded-pathwidth point-prediction algorithm initialized from those anchors before updating $F$. Worst-case robustness $O(\min\{\log n, H(p)+k\log\eta\})$ comes essentially for free by running standard unweighted centroid search in parallel.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: tree T and prediction p̂<br/>Initialize feasible subtree F ← T, stage i ← 0"] --> B["Weighted-Centroid Pruning<br/>Query 2^i p̂-weighted centroids on F"]
    B -->|target found| G["Return target vertex t"]
    B -->|not found| C["Boundary Vertex Compression<br/>Unit-weight centroids on ∂F until |A| ≤ 2"]
    C -->|target found| G
    C -->|at most 2 anchors| D["Dual-Anchor Round-Robin Recovery & Doubling<br/>Run 2^i round-robin point-search queries"]
    D -->|target found| G
    D -->|not found: update F, i ← i + 1| B
```

### Key Designs

**1. Weighted-Centroid Pruning: Eliminating predicted mass to capture the entropy term**

When $\widehat{p}$ aligns well with the true distribution $p$, the search must locate high-probability targets as quickly as an optimal distributional search tree without losing asymptotic efficiency to fallback logic. In the first half of stage $i$, the algorithm performs $2^i$ queries at $\widehat{p}$-weighted centroids of the current feasible subtree $F$ (falling back to an unweighted centroid if no predicted mass remains in $F$). Whenever a query does not hit $t$, the direction oracle identifies the unique component of $F-v$ containing $t$, and $F$ shrinks to that component.

Because removing a weighted centroid leaves every remaining component with at most half of the prior predicted mass, completing the pruning phase of stage $j-1$ means $1+2+\dots+2^{j-1} = 2^j - 1$ weighted-centroid queries have been executed, driving the predicted mass of the feasible subtree $S_t$ down to at most $2^{-(2^j-1)}$. Any target $t$ located while $2^j \le \log(4/p_t)$ incurs only $O(\log(1/p_t))$ queries, which averages over $p$ to the Shannon entropy term $O(H(p))$.

**2. Boundary Vertex Compression: Shrinking arbitrary boundaries to two anchors in logarithmic queries**

Every oracle query inside the feasible subtree can introduce a new vertex into its inner boundary $\partial F$ (vertices in $F$ with a neighbor outside $F$), so after $O(2^i)$ prior queries the boundary can hold $O(2^i)$ vertices. Running point-prediction recovery from each boundary vertex would waste the entire stage budget.

To eliminate this blowup, the algorithm runs an adaptive compression loop before recovery: while the active anchor set $A$ (initialized to $\partial F$) has size greater than 2, it assigns unit weight to every vertex in $A$ and zero weight elsewhere, then queries a weighted centroid $v$ of $F$. If $v \neq t$, the oracle returns a neighbor $y$ leading to the component $C$ containing $t$, and the algorithm updates $F \leftarrow C$ and $A \leftarrow (A \cap C) \cup \{y\}$. By the centroid guarantee, $|A_{\mathrm{new}}| - 2 \le (|A_{\mathrm{old}}| - 2)/2$, so $O(\log |\partial F|) = O(i)$ queries suffice to reach $|A| \le 2$—a cost completely absorbed by the $O(2^i)$ stage budget. Crucially, the distance to $t$ never increases: if the boundary vertex $a \in A$ closest to $t$ lies in $C$, it stays in $A$; otherwise the unique $a$–$t$ path passes through $v$ and $y$, making the newly added vertex $y$ strictly closer to $t$ than $a$.

**3. Dual-Anchor Round-Robin Recovery & Doubling: Balancing prediction error and global query cost**

Once compression produces at most two anchors $A'$, the algorithm fixes $U \leftarrow F$, initializes an independent instance of the bounded-pathwidth point-prediction algorithm of Dinitz and Dong (2026) at each anchor $a \in A'$, and executes them in round-robin order for a combined budget of $2^i$ queries. Because $|A'| \le 2$, the instance starting from the anchor closest to $t$ receives at least $2^{i-1}-1$ queries. If $t$ is still not found, $F$ is updated to the subtree of $U$ consistent with all oracle responses obtained during recovery, and the stage index increments to $i+1$.

Geometric doubling across stages ensures that if $t$ is first found in stage $j$, the cumulative queries across all stages sum as a geometric series to $O(2^j)$. Furthermore, failure to find $t$ during stage $j-1$'s recovery implies that the point-prediction routine from the closest anchor needed more than $2^{j-2}-1$ queries; combining this with its $O(k\log\mathrm{dist}_T(a,t))$ guarantee and the compression distance invariant forces $2^j = O(k\log\delta_t)$, where $\delta_t = \mathrm{dist}_T(t, \partial S_t)$ is the distance from $t$ to the boundary of the feasible subtree $S_t$.

**4. Optimal-Transport Analysis & Matching Lower Bound: Proving tightness via tree-metric EMD**

To aggregate the per-target recovery cost $O(k\log\delta_t)$ into a distributional error metric, the analysis charges each slow target against the Earth Mover's Distance (1-Wasserstein distance) in the tree metric, $\eta = W_1^T(p, \widehat{p})$. Whenever $t$ is not found within $O(\log(4/p_t))$ queries, the prior weighted-centroid queries guarantee $\widehat{p}(S_t) \le p_t/2$. Under an optimal coupling $\pi^*$ between $p$ and $\widehat{p}$, at most $\widehat{p}(S_t) \le p_t/2$ mass from source row $t$ can stay inside $S_t$, so at least $p_t/2$ mass must cross $\partial S_t$ and travel distance at least $\delta_t$. Summing over all such targets $L$ and applying Jensen's inequality yields:

$$
\sum_{t \in L} p_t k \log \delta_t \le 2 \sum_{x,y \in V} \pi^*(x,y)\, k \log(\mathrm{dist}_T(x,y)) \le 2k \log\left(\sum_{x,y \in V} \pi^*(x,y)\,\mathrm{dist}_T(x,y)\right) = 2k\log\eta
$$

Even when subtrees $S_t$ overlap across different targets, no double counting occurs because each target charges only its own source row in $\pi^*$. On the lower-bound side, the authors show both terms in $\Omega(H(p) + k\log\eta)$ are independently necessary on trees of pathwidth $k$ and maximum degree at most 3: setting $\widehat{p}=p$ on a path recovers Mehlhorn's (1975) $\Omega(H(p))$ binary-search bound, while encoding each target $t$ from the hard point-prediction family of Dinitz and Dong (2026) as a point-mass instance $p=\delta_t$ with $\widehat{p}=\delta_s$ gives $H(p)=0$ and $\eta=\mathrm{dist}(s,t)$, forcing $\Omega(k\log\eta)$ expected queries for every deterministic or zero-error randomized algorithm.

### A Worked Example
Consider the algorithm entering stage $i=3$ after earlier stages ($i=0,1,2$) have not yet located $t$. First, it executes $2^3=8$ $\widehat{p}$-weighted centroid queries on the current feasible subtree $F$; if $t$ is still unfound, the cumulative $1+2+4+8=15$ weighted-centroid queries have reduced $\widehat{p}(F)$ below $2^{-15}$, while the boundary $\partial F$ may have grown to, say, 10 vertices. Next, boundary compression assigns weight 1 to those 10 boundary vertices and queries weighted centroids of $F$, halving the excess above 2 at each step ($10 \to \le 6 \to \le 4 \to \le 3 \to \le 2$) to reach at most 2 anchors in roughly 4 queries without increasing the distance to $t$. Finally, the algorithm runs two point-prediction searches from those anchors in round-robin order for $2^3=8$ total queries (4 per anchor); if $t$ lies close enough to the boundary it is found in this stage, otherwise $F$ is updated with all query answers and stage $i=4$ doubles both budgets to 16.

## Key Experimental Results

### Main Results
The paper evaluates query complexity on four trees—two BFS spanning trees from real road networks and two synthetic hard-instance trees with exact pathwidths 2 and 3. The true distribution $p$ is uniform over $\lfloor n/2 \rfloor$ randomly sampled vertices, and predicted distributions $\widehat{p}$ progressively replace 0%, 25%, 50%, 75%, and 100% of the support with out-of-support vertices. Each reported mean averages 500 evaluations (10 trials × 50 sampled targets). Below is the endpoint comparison at 0% replacement (exact prediction) and 100% replacement (disjoint supports):

| Tree (Pathwidth $k$) | True-Dist Centroid (Ref.) | Predicted-Dist Centroid (0% / 100% Repl.) | Ours (0% / 100% Repl.) | Gain vs. Pred. Baseline at 100% Repl. | 0%→100% Growth (Baseline vs. Ours) |
|---|---|---|---|---|---|
| Luxembourg road ($k=6$) | 11.76 | 11.76 / 20.57 | 14.30 / 15.48 | -24.7% | +74.9% vs. +8.3% |
| US road ($k=7$) | 11.15 | 11.15 / 18.66 | 14.23 / 15.15 | -18.8% | +67.4% vs. +6.5% |
| Artificial ($k=2$) | 16.30 | 16.30 / 30.54 | 21.12 / 23.32 | -23.6% | +87.4% vs. +10.4% |
| Artificial ($k=3$) | 15.52 | 15.52 / 29.13 | 20.41 / 22.12 | -24.1% | +87.7% vs. +8.4% |

### Ablation Study
Rather than component-removal ablations, the paper conducts a controlled sensitivity study across tree size, diameter, exact pathwidth, and five support-replacement levels (0%, 25%, 50%, 75%, 100%). The table below summarizes the graph properties alongside the exact-prediction overhead and the crossover behavior under moderate-to-severe mismatch:

| Experimental Tree | Vertices | Diameter | Exact Pathwidth $k$ | Max Degree | Overhead at 0% Repl. vs. Centroid | Relative Performance at 50% / 75% / 100% Repl. |
|---|---|---|---|---|---|---|
| Luxembourg road | 114,599 | 1,985 | 6 | 5 | +21.6% (14.30 vs. 11.76) | Lower on all three (-24.7% at 100%) |
| US road | 126,146 | 936 | 7 | 6 | +27.6% (14.23 vs. 11.15) | Narrow win at 50% (14.75 vs. 14.87); clear win at 75%/100% |
| Artificial (pw=2) | 1,048,576 | 3,069 | 2 | 3 | +29.6% (21.12 vs. 16.30) | Lower on all three (-23.6% at 100%) |
| Artificial (pw=3) | 1,050,504 | 503 | 3 | 3 | +31.5% (20.41 vs. 15.52) | Lower on all three (-24.1% at 100%) |

### Key Findings
- **Strong resilience under distribution shift**: Across the full 0%→100% replacement sweep, the restarting predicted-centroid baseline degrades by 67.5%–87.7%, whereas the proposed algorithm's mean query count rises by only 6.5%–10.4%, saving roughly 19%–25% of queries at complete support mismatch.
- **Measurable constant-factor overhead when predictions are accurate**: Under 0% and 25% replacement, the extra boundary-compression and point-recovery queries make the proposed method 22%–32% more expensive than trusting $\widehat{p}$-weighted centroid search directly.
- **Consistent crossover around 50% mismatch at scale**: On all four trees—from ~115K-vertex road trees to >1M-vertex synthetic trees—the proposed algorithm outperforms the restarting baseline from 50% replacement onward (with a close margin of 14.75 vs. 14.87 on the US road tree at 50%), confirming polynomial-time practicality on large graphs.

## Highlights & Insights
- **Boundary vertex compression bridges paths to trees**: Weighting only the boundary vertices and querying centroids shrinks an arbitrarily large subtree boundary to two anchors in $O(\log |\partial F|)$ queries while preserving distance to the target. This clean reduction pattern is reusable for other interactive search or active-learning problems on trees and bounded-pathwidth graphs.
- **Row-wise optimal transport charging avoids overlap double-counting**: Even though the low-mass subtrees $S_t$ can overlap arbitrarily across targets, charging each target solely through its own source row in the optimal coupling $\pi^*$ cleanly decouples them and lets Jensen's inequality collapse the expected log-distance directly into $k\log W_1^T(p,\widehat{p})$.
- **Clean separation of entropy and graph complexity**: The tight bound $O(H(p) + k\log\eta)$ reveals that pathwidth $k$ multiplies only the prediction-error term, leaving the accurate-prediction regime governed purely by the Shannon entropy $H(p)$.

## Limitations & Future Work
- **Linear dependence on pathwidth $k$**: When a tree has large pathwidth (e.g., balanced binary trees with $k = \Theta(\log n)$), the $k\log\eta$ error term can quickly match the prediction-free $O(\log n)$ centroid bound, limiting the benefit of imperfect predictions.
- **Constant-factor overhead under accurate predictions**: Incurring 22%–32% extra queries at 0%–25% mismatch suggests room for practical tuning, such as delaying recovery stages or tuning the pruning-to-recovery budget ratio when predictions appear consistent.
- **Narrow experimental distribution family**: Experiments only test uniform distributions over $\lfloor n/2 \rfloor$ vertices under random support replacement; skewed low-entropy distributions and spatially localized perturbations (small EMD with disjoint supports) remain untested.
- **Scope restricted to unweighted trees and noiseless oracles**: Extending distributional search with boundary compression to weighted trees, bounded-treewidth graphs, or noisy direction oracles is left open.

## Related Work & Insights
- **vs. Dinitz et al. (2024) (Binary Search with Distributional Predictions)**: They achieve $O(H(p)+\log\eta)$ on paths by relying on the fact that any feasible interval has only two endpoints; this paper generalizes the framework to trees via boundary compression and establishes the tight pathwidth-dependent bound $O(H(p)+k\log\eta)$.
- **vs. Dinitz and Dong (2026) (Tree Search with Point Predictions)**: Their work handles only a single predicted vertex $s$ with tight complexity $O(k\log\mathrm{dist}(s,t))$; this paper wraps their algorithm as a black-box recovery subroutine inside a geometrically doubling schedule to exploit arbitrary distributional predictions and reach the entropy bound $O(H(p))$ when predictions are accurate.
- **vs. Berendsohn et al. (2023) (Search Trees on Trees)**: They prove weighted-centroid search is a 2-approximation when the true distribution is known exactly; this paper retains weighted-centroid queries for consistency while adding boundary compression and point recovery to prevent severe degradation under distribution shift.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Boundary vertex compression and row-wise optimal-transport charging cleanly solve the core structural barrier in generalizing distributional binary search to trees, backed by matching upper and lower bounds.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Validates polynomial-time scalability and shift robustness on real road networks and million-vertex trees, though testing only uniform half-support replacements leaves skewed and low-EMD shifts unexplored.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, crisp definitions, and self-contained proofs that transition smoothly from intuition to tight theoretical guarantees.
- Value: ⭐⭐⭐⭐☆ Establishes an asymptotically optimal benchmark for distributional learning-augmented search on trees with a reusable boundary-reduction technique.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Beyond Point Predictions: Distribution-Informed Prediction-Powered Inference](beyond_point_predictions_distribution-informed_prediction-powered_inference.md)
- [\[ICLR 2026\] To Augment or Not to Augment? Diagnosing Distributional Symmetry Breaking](../../ICLR2026/learning_theory/to_augment_or_not_to_augment_diagnosing_distributional_symmetry_breaking.md)
- [\[AAAI 2027\] Verifiability by Typing for Tree Ensembles](../../AAAI2027/learning_theory/verifiability_by_typing_for_tree_ensembles.md)
- [\[AAAI 2026\] A Switching Framework for Online Interval Scheduling with Predictions](../../AAAI2026/learning_theory/a_switching_framework_for_online_interval_scheduling_with_pr.md)
- [\[ICML 2026\] Tree-Structured Orthonormal Decomposition of the Aitchison Simplex](../../ICML2026/learning_theory/tree-structured_orthonormal_decomposition_of_the_aitchison_simplex.md)

</div>

<!-- RELATED:END -->

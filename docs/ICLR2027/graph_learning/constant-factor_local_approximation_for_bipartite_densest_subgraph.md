---
title: >-
  [Paper Note] Constant-Factor Local Approximation for Bipartite Densest Subgraph
description: >-
  [ICLR 2027][Graph Learning][Bipartite Densest Subgraph] First constant-factor local approximation algorithm independent of maximum degree via asymmetric vertex peeling and weak-ℓp Lovász-Simonovits prefix sweeps.
tags:
  - ICLR 2027
  - Graph Learning
  - Bipartite Densest Subgraph
  - Local Graph Algorithms
  - Weak-lp Norm
date: 2026-12-19
content_hash: c90a7bafb1108416
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/graph_learning/constant-factor_local_approximation_for_bipartite_densest_subgraph/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/graph_learning/constant-factor_local_approximation_for_bipartite_densest_subgraph/) for clean math rendering, diagrams, and cross-venue search.

# Constant-Factor Local Approximation for Bipartite Densest Subgraph

**Conference**: ICLR 2027  
**arXiv**: [2610.24114](https://arxiv.org/abs/2610.24114)  
**OpenReview**: [https://openreview.net/forum?id=hPahHuurCE](https://openreview.net/forum?id=hPahHuurCE)  
**Area**: Graph Learning  
**Keywords**: Bipartite Densest Subgraph, Local Graph Algorithms, Constant-Factor Approximation, Weak-$\ell_p$ Norm, Vertex Peeling  
**Web**: [https://en.papernotes.org/ICLR2027/graph_learning/constant-factor_local_approximation_for_bipartite_densest_subgraph/](https://en.papernotes.org/ICLR2027/graph_learning/constant-factor_local_approximation_for_bipartite_densest_subgraph/)  

## TL;DR
This paper introduces the first constant-factor local approximation algorithm for the bipartite densest subgraph problem whose approximation ratio and query complexity are completely independent of the graph's maximum degree $\Delta$, combining asymmetric vertex peeling with weak-$\ell_p$ Lovász–Simonovits prefix sweeps to find an $\Omega_\epsilon(d(S,T))$-dense subgraph on $O_\epsilon(k^{2+\epsilon})$ vertices in $O_\epsilon(k^{4+\epsilon})$ neighbor queries, while proving that the quadratic $k^2$ output size is essentially unavoidable.

## Background & Motivation
Discovering dense bipartite subgraphs is a core graph-mining primitive across fraud detection, community detection, recommender systems, link-spam discovery, and biological interaction analysis. In a bipartite graph $G=(L \dot{\cup} R, E)$, the classical bipartite density of nonempty subsets $S \subseteq L$ and $T \subseteq R$ is defined as $d(S,T) = e(S,T)/\sqrt{|S||T|}$, the geometric mean of the two one-sided average degrees. While the global maximum can be computed in polynomial time via linear programming (Charikar, 2000), modern web-scale interaction graphs with hundreds of millions of nodes and billions of edges make full-graph traversal prohibitive. This motivates local algorithms that start from a seed vertex $v$ and a target size bound $k$, probing the graph with query complexity independent of $|V|$.

Unlike classical local clustering algorithms that minimize cut conductance, bipartite density is completely invariant to edges leaving $S \dot{\cup} T$. In practice—such as coordinated fraud or astroturfing—malicious accounts deliberately add numerous legitimate interactions as "camouflage edges," pushing the target's conductance close to $1$ and causing standard random walks or PageRank diffusions to escape rapidly. Prior to this work, the landmark local algorithm of Andersen (2010) relied on Euclidean norm growth and dyadic level sets, yielding an approximation ratio of $O(1 + \log_2(\Delta / d(S,T)))$ and $O(\Delta k^2)$ neighbor queries. Both guarantees degrade as the maximum degree $\Delta$ grows with camouflage edges, even though the true density $d(S,T)$ remains unchanged.

This paper aims to eliminate all dependence on the maximum degree $\Delta$ from both the approximation guarantee and the query complexity. The authors pinpoint two sources of Andersen's $\log \Delta$ loss: multiplying by the raw adjacency matrix leaves a column-sum bound of $\Delta$, and summing prefix bounds across dyadic scales under the $\ell_2$ norm produces a harmonic logarithmic accumulation. **Core idea: apply asymmetric vertex peeling before each power-iteration step to cap the weighted column-sum bound at $1$ (removing $\Delta$ entirely), and adapt the Lovász–Simonovits curve to prefix sweeps governed by the weak-$\ell_p$ norm ($p = 2+\epsilon > 2$), turning the dyadic scale sum into a convergent geometric series and achieving a degree-independent constant-factor local approximation.**

## Method

### Overall Architecture
Given neighbor-query access to a bipartite graph $G=(L \dot{\cup} R, E)$, a seed vertex $v$, a per-side size upper bound $k$, and a fixed exponent $p = 2+\epsilon$ ($\epsilon > 0$), the deterministic algorithm $\mathsf{LocalDense}_p(G, v, k)$ returns a dense vertex pair $(X, Y)$ whose density is within a constant factor of any unknown cohesive target $(S, T)$ containing $v$ with $|S|, |T| \le k$. The outer loop enumerates power-of-two degree guesses $(a, b)$ and runs an independent alternating power-iteration search $\mathsf{Search}_p$ for each pair. Each iteration performs bounded adjacency-list scanning to catch dense stars, executes asymmetric vertex peeling on the local neighborhood graph to bound column sums, and applies threshold pruning followed by a weak-$\ell_p$ norm test; violating the norm bound triggers a prefix sweep that directly extracts a dense pair, while passing continues to the opposite side. Finally, the densest candidate across all guesses is returned.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: seed v, size k, exponent p=2+ε"] --> B["Degree-Guess Enumeration & Bounded Scanning<br/>Enumerate powers of two (a,b); read ≤ ⌈σ²⌉ entries"]
    B -->|Dense star found| F["Add to candidate set C"]
    B -->|No star; full neighborhood graph H built| C["Asymmetric Vertex Peeling<br/>Cap opposite-side column sum at b/2, keep target edges"]
    C -->|Peeling stalls; core density > √(ab/8)| F
    C -->|All peeled; weighted vector y| D["Threshold Pruning & Weak-ℓp Prefix Sweep<br/>Zero entries < δ; test ‖z‖_{p,∞} ≤ K_{t+1}^{1/p}"]
    D -->|Norm exceeded; sweep finds dense prefix pair| F
    D -->|Test passed & z ≠ 0; alternate sides| B
    F --> G["Output: densest pair (X, Y) in C"]
```

### Key Designs

**1. Degree-Guess Enumeration & Bounded Scanning: preserving strict locality without knowing target degrees or $\Delta$**

For an unknown cohesive target $(S, T)$ (where every vertex has at least half its side's internal average degree—a structure guaranteed to exist inside any dense subgraph without losing density), the internal minimum degrees are unknown and graph degrees can be arbitrarily large. The outer routine enumerates all power-of-two pairs $a, b \in \{2^0, 2^1, \dots, 2^{\lfloor\log_2 k\rfloor}\}$. Lemma 2.3 guarantees that at least one pair satisfies $e(u, T) \ge a$ for all $u \in S$, $e(S, w) \ge b$ for all $w \in T$, and $\sqrt{ab} > d(S,T)/4$.

At step $t$ of $\mathsf{Search}_p$, with density threshold $\sigma = \frac{\sqrt{3ab}}{4 C_p^{p/2}}$ ($C_p = \frac{p-1}{p-2}$), the algorithm reads at most $\lceil \sigma^2 \rceil$ entries from the adjacency list of each vertex $u \in \operatorname{supp}(x_t)$. If any vertex yields $\lceil \sigma^2 \rceil$ neighbors, that vertex and its read neighbors form a star of density $\sqrt{\lceil \sigma^2 \rceil} \ge \sigma$, which is returned immediately. Otherwise, every vertex in $\operatorname{supp}(x_t)$ has degree strictly below $\sigma^2$, meaning its entire adjacency list has been read and the exact local neighborhood graph $H = (\operatorname{supp}(x_t) \dot{\cup} W, F)$ is available with zero dependence on $\Delta$.

**2. Asymmetric Vertex Peeling: capping the transition column-sum bound at $1$ to eliminate $\Delta$**

Even with the exact neighborhood graph $H$, vertices on the opposite side $W$ could still accumulate up to $\Delta$ incident edges from $\operatorname{supp}(x_t)$, reintroducing a $\Delta^{1-2/p}$ factor into the norm bound. To prevent this, $\mathsf{Peel}(H, x_t, a_t, b_t)$ iteratively removes low-degree vertices from $(U_*, W_*)$: if some $w \in W_*$ has remaining degree $\le b_t/2$, its remaining edges are **selected** into $F'$ and $w$ is removed; if some $u \in U_*$ has remaining degree $\le a_t/4$, its remaining edges are **discarded** and $u$ is removed (swapping $a, b$ on odd steps).

This asymmetric rule creates a clean win–win. If the loop terminates with a nonempty core $(U_*, W_*)$, every vertex in $U_*$ has $> a_t/4$ neighbors in $W_*$ and every vertex in $W_*$ has $> b_t/2$ neighbors in $U_*$, giving density $> \sqrt{ab/8} > \sigma$; truncating $W_*$ to its first $\min\{|W_*|, \lceil a_t|U_*|/(2b_t)\rceil\}$ vertices preserves density $> \sqrt{ab/8}$ while keeping the output size within $O_p(k^p)$. Conversely, if all vertices are removed, every $w \in W$ has at most $b_t/2$ selected edges—so weighting each selected edge by $2/b_t$ enforces a uniform column-sum bound $B_\infty = 1$ independent of $\Delta$—while every target vertex in $S \cap U$ loses at most $a_t/4$ edges and retains at least $3a_t/4$ edges into $T$, multiplying target mass by at least $3a_t/(2b_t)$ (and at least $9/4$ over every two steps).

**3. Threshold Pruning & Weak-$\ell_p$ Prefix Sweep: replacing $\ell_2$ logarithmic accumulation with a geometric series**

After peeling produces the weighted vector $y_{t+1}$, the algorithm zeros out all entries smaller than $\delta = \frac{\max\{1, a/b\}}{4k}$ to form $z = \operatorname{prune}(\delta, y_{t+1})$. Under the correct guess $(a, b)$, $|S| \le 1/(2\delta)$ and $(b/a)|T| \le 1/(2\delta)$, so pruning removes at most $1/2$ from the weighted target mass; since peeling multiplies target mass by at least $3/2$, induction guarantees the weighted target mass remains at least $1$ at every step while keeping $|\operatorname{supp}(x_t)| \le (4k)^p (3/4)^t$.

To extract a dense subgraph without knowing $(S, T)$, the authors adapt the Lovász–Simonovits curve to vertex-count prefix sums $I_x(m) = \max_{|P| \le m} \sum_{u \in P} x(u)$ and control concentration using the weak-$\ell_p$ norm for $p = 2+\epsilon > 2$:

$$
\|x\|_{p,\infty} \coloneq \sup_{s > 0} \frac{I_x(s)}{s^{1-1/p}}, \qquad I_y(m) \le C_p \,\sigma^{2/p} B_\infty^{1-2/p} \|x\|_{p,\infty} m^{1-1/p}, \quad C_p = \frac{p-1}{p-2}.
$$

At $p=2$, summation by parts over dyadic prefix scales yields an integral of $s^{-1}$, accumulating a $\ln \Delta$ factor. For any $p > 2$, the integrand becomes $s^{\tau - 1}$ with $\tau = 1/2 - 1/p > 0$, so dyadic scales form a convergent geometric series bounded by the $p$-only constant $C_p$. With $B_\infty = 1$ from peeling, if no prefix pair $(P_i(x_t), P_m(z))$ exceeds density $\sigma$, then $\|z\|_{p,\infty}$ must satisfy the geometrically shrinking bound $K_{t+1}^{1/p}$ (where $K_t = (3/4)^t$ for even $t$ and $(a/b)(3/4)^t$ for odd $t$). Thus, whenever $z$ fails the weak-norm test, sweeping $x_t$ against the shortest violating prefix $P_m(z)$ is guaranteed to return a pair of density $> \sigma$. If the test never fails, even steps satisfy $1 \le \sum_{u \in S} x_t(u) \le (3/4)^{t/p} k^{1-1/p}$, which becomes impossible after $O_p(\log_2(2k))$ steps, forcing termination with a constant-factor approximation.

### A Worked Example
Consider a $k \times k$ complete bipartite subgraph $(S, T)$ ($d(S,T) = k$) where every target vertex is attached to $D$ external leaf nodes as camouflage edges ($\Delta = k + D$). Starting from any $v \in S$ with $p = 2+\epsilon$:
1. When the outer loop reaches the valid guess $a = b = 2^{\lfloor\log_2(k/2)\rfloor} \in (k/4, k/2]$, the thresholds are $\sigma = \Theta_\epsilon(k)$ and $\delta = 1/(4k)$.
2. At $t=0$ ($x_0 = \mathbbm{1}_v$), if $D \gg k^2$, bounded scanning reads $\lceil \sigma^2 \rceil = O_\epsilon(k^2)$ neighbors of $v$ and immediately returns the star $(\{v\}, N_v)$ of density $\ge \sigma = \Omega_\epsilon(k)$, without ever probing the remaining $D$ camouflage edges.
3. If $D$ is smaller (e.g., $D = k^{1.5} < \sigma^2$), no star is dense enough, so the full adjacency list of $v$ is read and passed to $\mathsf{Peel}$. External degree-$1$ leaves are peeled on the $W$ side with weight $2/b$, whereas internal edges between $S$ and $T$ retain at least $3a/4$ edges per target vertex. Across alternating steps, target mass stays $\ge 1$ while the weak-$\ell_p$ bound shrinks by $(3/4)^{2/p}$ every two steps, forcing either a stalled peeling core or a norm-violating prefix sweep within $O_\epsilon(\log_2(2k))$ steps and returning a subgraph of density $\Omega_\epsilon(k)$ on $O_\epsilon(k^{2+\epsilon})$ vertices.

## Key Experimental Results

### Main Results
This is a purely theoretical algorithms paper with no empirical dataset benchmarks. The table below compares its main theoretical guarantees against prior local bipartite densest subgraph algorithms for cohesive targets $(S, T)$ with $|S|, |T| \le k$ in graphs of maximum degree $\Delta$.

| Algorithm / Method | Approximation Ratio $\alpha$ (lower is better) | Output Vertex Bound | Neighbor Query Complexity | Dependence on $\Delta$ or $|V|$ |
|--------------------|------------------------------------------------|---------------------|---------------------------|---------------------------------|
| Andersen (2010) | $O\bigl(1 + \log_2(\Delta / d(S,T))\bigr)$ | $O(\Delta k^2)$ | $O(\Delta k^2)$ | Both ratio and queries depend on $\Delta$ |
| Liu (2026) — Variant 1 | $O\bigl(1 + \log_2(\Delta / d(S,T))\bigr)$ | $O(k^2)$ | — | Ratio depends on $\Delta$ |
| Liu (2026) — Variant 2 | Depends on $|V|$ | $O(k^{1+\epsilon})$ | — | Ratio depends on $|V|$ |
| **Ours $\mathsf{LocalDense}_{2+\epsilon}$ (Theorem 1.2)** | **$O(1 + 1/\epsilon)$ (constant)** | **$O_\epsilon(k^{2+\epsilon})$** | **$O_\epsilon\bigl(k^{2+\epsilon}\min\{\Delta\log_2^2(2k),\, k^2\}\bigr)$** | **Independent of both $\Delta$ and $|V|$** |
| **Ours $\epsilon = 1/\lceil\log_2(2k)\rceil$ (Corollary B.4)** | **$O(\log_2(2k))$** | **$\le 128 k^2$** | **$O\bigl(k^2\min\{\Delta\log_2^2(2k),\, k^2\}\bigr)$** | **Independent of both $\Delta$ and $|V|$** |

### Ablation Study
The table below summarizes the theoretical ablations (norm choice and peeling necessity) and matching lower bounds established in the main text and Appendices C and D.

| Analytical Dimension / Config | Key Theoretical Bound | Note |
|-------------------------------|-----------------------|------|
| Norm choice: $p = 2$ (weak-$\ell_2$ / $\ell_2$) | $\Theta(\log_2 \Delta)$ approximation loss | Appendix C.3–C.4 constructs a block matrix $\bar{A}$ showing the $\log \Delta$ loss in $\ell_2$ norm-growth extraction is tight |
| Norm choice: $p = 2+\epsilon > 2$ (Ours) | $O(1 + 1/\epsilon)$ constant ratio | Weak-$\ell_p$ turns dyadic scale summation into a geometric series with constant $C_p = \frac{p-1}{p-2}$ |
| Without vertex peeling (raw adjacency matrix) | Extra factor $(\Delta/\sqrt{ab})^{(p-2)/2}$ | Column-sum bound stays $B_\infty = \Delta$, reintroducing polynomial degree dependence |
| Unconditional query lower bound (Thm. 1.3(i) / D.2) | $o(k^2)$ output fails w.p. $\ge 2/3$ | Holds for any randomized algorithm making $o(\Delta)$ queries via random $K_{k,k}$ planted in disjoint stars |
| Computational lower bound: SPCH (Thm. 1.3(ii) / D.8) | $o(k^2)$ output impossible | Assuming Strongish Planted Clique Hypothesis, even full-graph $f(k)|V|^{O(1)}$-time algorithms fail |
| Computational lower bound: ETH (Thm. D.12) | $O(k \log_2^c(2+k+\Delta))$ output impossible | Assuming ETH, deterministic polynomial-time algorithms cannot return near-linear constant approximations |

### Key Findings
- **Both weak-$\ell_p$ ($p > 2$) and asymmetric peeling are indispensable**: Switching to prefix sweeps alone at $p=2$ still suffers $\Theta(\log \Delta)$ accumulation (proven tight by the weighted block-matrix counterexample in Appendix C.4), while using $p>2$ without peeling leaves $B_\infty = \Delta$ and incurs a polynomial $(\Delta/\sqrt{ab})^{(p-2)/2}$ loss. Combining them removes both barriers simultaneously.
- **Quadratic $k^2$ output size is fundamentally unavoidable**: Because the objective is approximation rather than recovery, a star with $k^2$ leaves achieves density $k$ (matching $K_{k,k}$), whereas a star with $o(k^2)$ leaves has density $o(k)$. Both the unconditional query lower bound (Theorem D.2) and the SPCH reduction from Densest $k$-Subgraph via bipartite double covers (Theorem D.8) prove that $o(k^2)$ output size cannot achieve constant-factor approximation, making $O_\epsilon(k^{2+\epsilon})$ optimal up to the $k^\epsilon$ factor.
- **Tight local radius and general-target extension**: Every returned vertex lies within graph distance $O_\epsilon(\log_2(2k))$ of the seed $v$ (Lemma B.3). Even for arbitrary non-cohesive targets $(S, T)$, Corollary A.2 guarantees subsets $(S', T')$ containing at least half the edges from which every seed vertex yields a $\frac{\sqrt{3}}{32\sqrt{\mathrm{e}}}\frac{\epsilon}{1+\epsilon} d(S,T)$ approximation.

## Highlights & Insights
- **Weak-$\ell_p$ adaptation of the Lovász–Simonovits curve**: Translating Markov-chain mixing curves from volume-based conductance to vertex-count bipartite density—and leveraging the Lorentz space $\ell_{p,\infty}$ ($p>2$) to convert the divergent $\int s^{-1}ds$ integral into a convergent $\int s^{\tau-1}ds$ integral—resolves a 16-year-old logarithmic bottleneck cleanly.
- **Win–win asymmetric local peeling**: Performing opposite-side edge selection and same-side edge discarding on each step's local neighborhood graph either immediately hands over a dense core or produces a $B_\infty = 1$ transition operator that preserves $3/4$ of internal target edges, cleanly neutralizing camouflage edges.
- **Tight upper-and-lower-bound closure**: Pairing the $O_\epsilon(k^{2+\epsilon})$ algorithm with both information-theoretic (planted $K_{k,k}$ in disjoint stars) and complexity-theoretic (SPCH / ETH reductions from Densest $k$-Subgraph) lower bounds pins down $k^2$ as the true output-size threshold.
- **Transferable algorithmic recipe**: The combination of local asymmetric peeling (to decouple column sums from $\Delta$) and weak-$\ell_p$ prefix sweeps can inform other camouflage-resistant local graph mining problems, such as local dense subhypergraphs or weighted bipartite anomaly detection.

## Limitations & Future Work
- **Closing the $k^\epsilon$ output-size gap**: Constant-factor approximation requires $O_\epsilon(k^{2+\epsilon})$ output vertices, whereas shrinking the output to strict $O(k^2)$ via $\epsilon = 1/\lceil\log_2(2k)\rceil$ (Corollary B.4) relaxes the ratio to $O(\log_2(2k))$. Achieving a constant-factor approximation with strict $O(k^2)$ output remains an open problem.
- **High polynomial query complexity and small constant**: Enumerating $(1+\lfloor\log_2 k\rfloor)^2$ degree guesses leads to $O_\epsilon(k^{4+\epsilon})$ worst-case neighbor queries, and the approximation constant $\frac{\sqrt{3}}{16\sqrt{\mathrm{e}}}\frac{\epsilon}{1+\epsilon}$ is small for small $\epsilon$, leaving room for practical acceleration.
- **Approximation without target-overlap guarantees**: When high-degree stars exist near $v$, the algorithm may return a dense star rather than overlapping with $(S, T)$. Establishing structural conditions under which local bipartite density algorithms guarantee nontrivial overlap with the true target is left for future work.
- **No empirical evaluation**: As a purely theoretical contribution, practical runtime and camouflage-resistance benchmarks on real fraud or recommendation graphs remain to be explored.

## Related Work & Insights
- **vs Andersen (2010)**: Andersen also uses pruned power iteration for local bipartite densest subgraph, but relies on $\ell_2$ norm growth and dyadic level sets, suffering an $O(\log_2(\Delta/d(S,T)))$ ratio and $O(\Delta k^2)$ queries; this paper eliminates all $\Delta$ dependence via asymmetric peeling and weak-$\ell_p$ prefix sweeps.
- **vs Liu (2026)**: Liu improves output size to $O(k^2)$ (keeping Andersen's $\log \Delta$ ratio) or $O(k^{1+\epsilon})$ (with a $|V|$-dependent ratio) using spectral analysis and majorization; this paper instead achieves a $\Delta$- and $|V|$-independent constant factor at $O_\epsilon(k^{2+\epsilon})$ output size, or an $O(\log_2(2k))$ ratio at $O(k^2)$ output size.
- **vs Spielman & Teng (2013) / Andersen et al. (2006) (Local Graph Partitioning)**: Classical Nibble and Personalized PageRank use Lovász–Simonovits curves to find low-conductance clusters, which break down under camouflage edges (conductance $\to 1$); this paper repurposes the curve for vertex-count prefixes and boundary-invariant bipartite density.
- **vs Qin et al. (2015) / Dai et al. (2022) / Hooi et al. (2017)**: Practical dense-subgraph frameworks such as LDS, Anchored Densest Subgraph (ADS), and Fraudar either traverse the entire graph or require strong penalty parameters for locality; this paper provides strict sublinear query guarantees completely independent of $|V|$ and $\Delta$.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves the long-standing open problem of removing maximum-degree dependence from local bipartite densest subgraph approximation through an elegant synthesis of weak-$\ell_p$ Lovász–Simonovits curves and asymmetric peeling.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Purely theoretical with no empirical benchmarks, but supported by complete proofs, a tight $\ell_2$ counterexample, and matching query/SPCH/ETH lower bounds.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, intuitive technical overview, and rigorous, self-contained proofs across the main text and appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a new theoretical benchmark for local dense subgraph approximation and clarifies the fundamental $k^2$ output-size barrier.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Constant-Depth Rational-Weight GNNs and their Connection to Schanuel's Conjecture](constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture.md)
- [\[ICML 2026\] An Approximation Algorithm for Graph Label Selection](../../ICML2026/graph_learning/an_approximation_algorithm_for_graph_label_selection.md)
- [\[ICML 2025\] Balancing Efficiency and Expressiveness: Subgraph GNNs with Walk-Based Centrality](../../ICML2025/graph_learning/balancing_efficiency_and_expressiveness_subgraph_gnns_with_walk-based_centrality.md)
- [\[ICLR 2026\] LEAP: Local ECT-Based Learnable Positional Encodings for Graphs](../../ICLR2026/graph_learning/leap_local_ect-based_learnable_positional_encodings_for_graphs.md)
- [\[ICLR 2026\] Diverse and Sparse Mixture-of-Experts for Causal Subgraph–Based Out-of-Distribution Graph Learning](../../ICLR2026/graph_learning/diverse_and_sparse_mixture-of-experts_for_causal_subgraphbased_out-of-distributi.md)

</div>

<!-- RELATED:END -->

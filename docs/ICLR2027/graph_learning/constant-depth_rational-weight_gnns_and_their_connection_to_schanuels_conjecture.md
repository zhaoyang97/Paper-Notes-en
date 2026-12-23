---
title: >-
  [Paper Note] Constant-Depth Rational-Weight GNNs and their Connection to Schanuel's Conjecture
description: >-
  [ICLR 2027][Graph Learning][GNN Expressivity] Conditionally on Schanuel's conjecture, constant-depth 1D rational-weight GNNs with sigmoid/tanh/exp activations uniformly match 1-WL, with a partial converse via virtual nodes.
tags:
  - ICLR 2027
  - Graph Learning
  - GNN Expressivity
  - Weisfeiler-Leman Test
  - Schanuel's Conjecture
date: 2026-12-19
content_hash: 03ad8772e97cab88
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/graph_learning/constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/graph_learning/constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture/) for clean math rendering, diagrams, and cross-venue search.

# Constant-Depth Rational-Weight GNNs and their Connection to Schanuel's Conjecture

**Conference**: ICLR 2027  
**arXiv**: [2610.16993](https://arxiv.org/abs/2610.16993)  
**OpenReview**: [https://openreview.net/forum?id=NudM6zc90a](https://openreview.net/forum?id=NudM6zc90a)  
**Area**: Graph Learning  
**Keywords**: GNN Expressivity, Weisfeiler-Leman Test, Schanuel's Conjecture, Rational Weights, Transcendental Number Theory  
**Web**: [https://en.papernotes.org/ICLR2027/graph_learning/constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture/](https://en.papernotes.org/ICLR2027/graph_learning/constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture/)  

## TL;DR
Assuming Schanuel's conjecture from transcendental number theory, this paper proves that constant-depth aggregate-combine GNNs with internal dimension 1 and simple rational (even integer) weights uniformly match the vertex-level and graph-level expressive power of the 1-WL test across all graph sizes, and establishes a partial converse via virtual nodes alongside multi-precision floating-point experiments.

## Background & Motivation
A cornerstone of graph neural network (GNN) theory is that standard message-passing GNNs are bounded from above by the 1-dimensional Weisfeiler-Leman (1-WL, or color refinement) test. Prior attempts to attain this upper bound have split along incompatible axes. Constant-depth ReLU constructions such as GIN (Xu et al., 2019) and Aamand et al. (2022) are non-uniform, meaning the network depends on an upper bound on input graph size; indeed, Khalife & Basu (2026) proved that constant-depth GNNs with piecewise polynomial activations such as ReLU cannot uniformly match even 2-round 1-WL. Conversely, Rosenbluth & Grohe (2026) achieved the 1-WL limit using finite-precision rational weights and ReLU, but only by moving to recurrent GNNs whose iteration count grows with the input graph rather than remaining fixed.

In the uniform constant-depth regime, the sharpest prior result is due to Bravo et al. (2024) (refining Amir et al., 2023): for any non-polynomial analytic activation such as logistic sigmoid, an $L$-layer GNN of internal dimension 1 matches $L$-round 1-WL for almost every choice of real-valued weights. However, a full-measure result over $\mathbb{R}$ does not guarantee that any rational or finitely representable weights work—almost all real numbers are uncomputable transcendental numbers, whereas digital hardware only stores rational weights. This exposes a central tension: can a constant-depth GNN of internal dimension 1 uniformly match 1-WL across all graph sizes while using exclusively rational weights?

The authors attack this question through the arithmetic of sum aggregation. If scalar vertex embeddings at a given layer are linearly independent over $\mathbb{Q}$, their sum uniquely encodes any finite multiset of neighbor embeddings; preserving this property across layers requires the activation function to map $\mathbb{Q}$-linearly independent inputs to new $\mathbb{Q}$-linearly independent outputs. For exponential activation $e^x$, summing a multiset and applying $\exp$ produces distinct monomials in the exponentials of prior embeddings, and Schanuel's conjecture provides the exact transcendence property needed to keep those exponentials algebraically independent. **Core idea: establish a two-way bridge between constant-depth rational-weight GNN expressivity and Schanuel's conjecture—proving conditionally on the conjecture that rational-exponential activations (including sigmoid, tanh, exp, sinh, and cosh) uniformly match 1-WL with simple integer weights, while proving a partial converse via virtual nodes showing that 1-WL expressivity implies Schanuel's conjecture restricted to the numbers arising in GNN computations.**

## Method

### Overall Architecture
The paper studies $L$-layer aggregate-combine GNNs (AC-GNNs) operating on directed graphs $G=(V,E,\lambda)$ with non-negative rational vertex features. An initialization feedforward network $I$ maps each input feature vector to a 1-dimensional scalar embedding $\lambda^{(0)}(v)$, followed by $L$ message-passing layers with sum aggregation and a global sum readout $\lambda_G = \sum_{v \in V}\lambda^{(L)}(v)$ for graph-level classification. The theoretical framework has two halves: the forward direction defines Schanuel-ready activations and scalar rational-weight architectures, builds finite cross-layer overapproximation sets to induct algebraic and linear independence under Schanuel's conjecture, and derives effective injectivity plus injective graph readout; the reverse direction augments graphs with virtual nodes and compiles any polynomial dependence among layer embeddings into a pair of graphs distinguishable by 1-WL but indistinguishable by the GNN.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input: Featured graph G<br/>with rational features & depth L"] --> D1["Schanuel-Ready Activations &<br/>Scalar Rational-Weight Architecture"]
    D1 -->|Assume Schanuel's conjecture| D2["Cross-Layer Overapproximation &<br/>Algebraic Independence Induction"]
    D2 --> D3["Effective Injectivity &<br/>Graph-Level Readout"]
    D3 --> Out1["Forward Theorem: Uniformly matches<br/>L-round 1-WL (vertex & graph)"]
    Out1 -.->|Extend to virtual nodes &<br/>exp/sinh/cosh activations| D4["Partial Converse Construction<br/>via Virtual Nodes"]
    D4 --> Out2["Reverse Theorem: Implies restricted<br/>Schanuel's conjecture on GNN values"]
```

### Key Designs

**1. Schanuel-Ready Activations & Scalar Rational-Weight Architecture: Encoding features and message passing with minimal rational weights**

To eliminate uncomputable real weights while covering standard smooth activations, the authors define a function $\sigma:\mathbb{R}\to\mathbb{R}$ to be *Schanuel-ready* if it takes the form $\sigma(x) = P(e^x)/Q(e^x)$ (written $R(y)=P(y)/Q(y)$) for rational polynomials $P, Q$ such that $R(y)$ is non-constant, positive, and strictly increasing on $y>1$, and $Q(y)\neq 0$ for all $y>0$. This family immediately includes $\exp$, logistic sigmoid, $\tanh$, $\sinh$, and $\cosh$.

A Schanuel-ready $L$-layer GNN uses internal dimension $d_0=\dots=d_L=1$. For $N$-dimensional non-negative rational input features, the two-layer initialization network $I=(B_1,B_2,c_1,c_2)$ shifts each coordinate by $+1$, applies $\sigma$, weights the coordinates by powers of two $(2^1, 2^2, \dots, 2^N)$, and applies $\sigma$ again: $\lambda^{(0)}(v) = \sigma(\sum_{j=1}^{N} 2^j \sigma(\lambda(v)[j]+1))$. Shifting by $+1$ keeps all arguments strictly positive, while $2^j$ serves as a binary position encoding so that $\mathbb{Q}$-linear independence of distinct $\sigma(q+1)$ values prevents cancellations across feature slots. Every message-passing layer then uses positive rational self-weight $C_i$, aggregation weight $A_i$, and non-negative bias $b_i$ satisfying $C_i/A_i \notin \mathbb{N}$. In particular, sharing $C_i=1, A_i=2, b_i=0$ across all layers suffices—yielding integer weights drawn from a finite set whose size depends only on input dimension $N$ (independent of depth $L$), and conditionally resolving an open question from Bravo et al. (2024) on shared weights across layers.

**2. Cross-Layer Overapproximation & Algebraic Independence Induction: Propagating $\mathbb{Q}$-linear independence via Schanuel's conjecture**

Because Schanuel's conjecture applies only to finite tuples of complex numbers whereas the set of GNN embeddings across all graphs is infinite, the proof introduces parameterized finite overapproximations $\widehat{Z}_{i,k,r}$ and $Z_{i,k,r}$ for each layer $i$. Enumerating positive rationals as $l_1, l_2, \dots$ and letting $\kappa = \kappa_k$ be the least common denominator of $l_1,\dots,l_k$ and all network weights, the construction sets $\widehat{Z}_{-1,k,r}=\{e^{1/\kappa}\}$, $Z_{-1,k,r}=\{\sigma(l_1),\dots,\sigma(l_k)\}$, and inductively defines $\widehat{Z}_{i+1,k,r}=\{e^{z/\kappa}\mid z\in Z_{i,k,r}\}$ and $Z_{i+1,k,r}=\{R(z_1\cdots z_r)\}$. Scaling exponents by $1/\kappa$ turns every rational linear combination into a product of integer powers of elements in $\widehat{Z}_{i+1,k,r}\cup\{1, e^{1/\kappa}\}$, guaranteeing that every layer-$i$ embedding of any featured graph belongs to $Z_{i,k}$ for sufficiently large $k$.

The core induction alternates between algebraic and linear independence. First, assuming every finite subset of $\bigcup_{j=-1}^{i}\widehat{Z}_{j,k}$ is algebraically independent over $\mathbb{Q}$, the authors show that every finite subset of $\{1\}\cup\bigcup_{j=-1}^{i}Z_{j,k}$ is linearly independent over $\mathbb{Q}$: to rule out rational-function cancellations in $R(y)$, they collapse multivariate monomial exponents into univariate powers $x^{B_\ell}$ via a $\beta$-ary encoding and exploit the leading asymptotic term of $R(x)$ as $x\to 0^+$ (showing there exist $t\in\mathbb{Q}$ and $r\in\mathbb{Z}\setminus\{0\}$ with $\lim_{x\to 0^+}(R(x)-t)/x^r \neq 0$) to prove linear independence of $1, R(x^{B_1}), \dots, R(x^{B_m})$. Second, applying Schanuel's conjecture to $S=\{1/\kappa\}\cup\{z/\kappa \mid z\in\bigcup_{j=-1}^{i}Z_{j,k,r}\}$ yields:

$$\operatorname{trdeg}_{\mathbb{Q}}\bigl(\mathbb{Q}(S \cup \bigcup_{j=-1}^{i+1}\widehat{Z}_{j,k,r})\bigr) \ge |S| = \sum_{j=-1}^{i+1}|\widehat{Z}_{j,k,r}|$$

Since every element of $S$ is a rational expression over $\bigcup_{j=-1}^{i}\widehat{Z}_{j,k,r}$, this generated field equals $\mathbb{Q}(\bigcup_{j=-1}^{i+1}\widehat{Z}_{j,k,r})$, so the transcendence-degree bound (Lemma 1) immediately implies joint algebraic independence of $\bigcup_{j=-1}^{i+1}\widehat{Z}_{j,k,r}$ and pairwise disjointness of the layer sets.

**3. Effective Injectivity & Graph-Level Readout: Preventing self-neighbor aliasing with $C_i/A_i \notin \mathbb{N}$**

To invoke the injectivity-to-1-WL equivalence (Lemma 4, following Xu et al., 2019), each update function $\tilde{\lambda}^{(i)}$ must be effectively injective on reachable inputs. Because all reachable pre-activations are strictly positive and $\sigma$ is strictly increasing on $x>0$, equal outputs at layer $i$ force equal pre-activations. Writing $s_r, s_t \in Z_{i-1,k}$ for the previous embeddings of two vertices $v, u$ and $\alpha_\ell, \beta_\ell \in \mathbb{N}$ for the multiplicities of $s_\ell$ in their neighborhoods gives:

$$C_i s_r + A_i \sum_{\ell=1}^{n}\alpha_\ell s_\ell = C_i s_t + A_i \sum_{\ell=1}^{n}\beta_\ell s_\ell$$

If $s_r = s_t$, $\mathbb{Q}$-linear independence immediately forces $\alpha_\ell = \beta_\ell$ for all $\ell$, so the neighbor multisets match. If $s_r \neq s_t$, matching the coefficient of $s_r$ yields $C_i + A_i\alpha_r = A_i\beta_r$, or $\beta_r - \alpha_r = C_i/A_i$; because $\alpha_r, \beta_r \in \mathbb{N}$ and $A_i, C_i > 0$, the condition $C_i/A_i \notin \mathbb{N}$ makes this impossible. This single arithmetic constraint blocks a vertex's own state from aliasing with an integer number of identically embedded neighbors. Moreover, for any finite collection of graphs, taking their disjoint union places all final-layer embeddings in a single $\mathbb{Q}$-linearly independent set $Z_{L,k}$, so plain sum readout $\lambda_G = \sum_{v \in V}\lambda^{(L)}(v)$ is automatically injective as well.

**4. Partial Converse Construction via Virtual Nodes: Compiling polynomial dependencies into 1-WL counterexample graphs**

To show that Schanuel's conjecture is inherent rather than an artifact of the proof, the authors establish a partial converse (Theorem 11 and Corollary 12) on graphs augmented with virtual nodes whose update ignores their own previous state: $\lambda^{(i)}(u) = \sigma(A'_i \sum_{v\in N(u)}\lambda^{(i-1)}(v) + b'_i)$. When $\sigma = \exp$ and the final layer has dimension 1, a virtual node's final embedding equals $\exp(b'_L)$ times a monomial in the values $z_k = \exp(A'_L \lambda^{(L-1)}(v_k))$, with exponents recording neighbor multiplicities.

Suppose for contradiction that $\{z_1,\dots,z_n\}$ is algebraically dependent over $\mathbb{Q}$ for some graph $G$, so a non-zero integer polynomial satisfies $P(z_1,\dots,z_n)=0$. Moving negative-coefficient terms to the right-hand side yields $Q(z_1,\dots,z_n) = R(z_1,\dots,z_n)$ where $Q$ and $R$ have positive integer coefficients and disjoint monomial sets. The authors build two graphs $G_Q$ and $G_R$ realizing the two sides: each monomial $z_1^{\beta_{i,1}}\cdots z_n^{\beta_{i,n}}$ is realized by a fresh virtual node pointing via directed edges to $\beta_{i,k}$ fresh copies of $(G, v_k)$ (outgoing edges from virtual nodes leave the internal 1-WL colors and embeddings of $(G, v_k)$ untouched), any constant term is realized by isolated virtual nodes, and both sides include matching extra copies of $(G, v_k)$ so ordinary-node readout contributions cancel. Because $Q$ and $R$ have disjoint monomials, $L$-round 1-WL distinguishes $G_Q$ from $G_R$ via their virtual-node neighbor multisets, yet the GNN produces identical global sum readouts since $Q(z)-R(z)=0$, contradicting 1-WL equivalence. For $\sinh$ and $\cosh$, the authors symmetrize $P$ into $R(x)=P(x)P(x^{-1})$, clear negative powers with a common monomial $N$ to form $S(x)$, and construct $T_{\pm}(x) = (e^{b'_L}S(x) \pm e^{-b'_L}S(x^{-1}))/2$, which evaluates directly to an integer linear combination of $\sinh$ or $\cosh$ virtual-node outputs and feeds into the same counterexample construction. Algebraic independence of $\{e^{x_1},\dots,e^{x_n}\}$ then directly gives $\operatorname{trdeg}_{\mathbb{Q}}\mathbb{Q}(x_1,\dots,x_n,e^{x_1},\dots,e^{x_n}) \ge n$, i.e., Schanuel's conjecture restricted to the numbers produced by the GNN.

### A Worked Example
Consider the simplified setting $\sigma = \exp$, shared weights $C_i=1, A_i=2, b_i=0$, and $N$-dimensional one-hot input features with $\lambda^{(0)}(v) = \exp(\sum_{j=1}^N j\lambda(v)[j])$. At layer 0, all vertex embeddings lie in $Z_0 = \{e^1, e^2, \dots, e^N\}$, which is $\mathbb{Q}$-linearly independent because $e$ is transcendental. At layer 1, a vertex with self-embedding $z_0 = e^1$, two neighbors with embedding $e^1$, and one neighbor with embedding $e^2$ outputs $\exp(e^1 + 2(e^1 + e^1 + e^2)) = (e^{e^1})^5 (e^{e^2})^2$. Here the odd self-contribution $1$ can never collide with the even neighbor contribution $2\alpha$ (reflecting $C_1/A_1 = 1/2 \notin \mathbb{N}$), while Schanuel's conjecture ensures $\{e, e^{e^1}, \dots, e^{e^N}\}$ is algebraically independent—so distinct $(z_0, \text{neighbor multiset})$ pairs yield distinct monomials, keeping layer-1 embeddings $\mathbb{Q}$-linearly independent for layer 2 and beyond.

## Key Experimental Results
Experiments evaluate $N=500$ random Erdős–Rényi graphs ($n\in[20,100]$ vertices, edge probability $2/n$, one-hot features in $\mathbb{Q}^4$). For each graph, 1-WL is run until stabilization at round $L$, and an $L$-layer AC-GNN is instantiated with $b_i=0$, shared weights $C_i=C, A_i=A$ swept over $\{0.01,\dots,0.1\}$, $\{0.1,\dots,1.0\}$, and $\{1,\dots,10\}$, and initialization $\tilde{\lambda}^{(0)}(x)=\sigma((2^{-1},2^{-2},2^{-3},2^{-4})\times x)$. Embedding equality is checked at exact bit-level without rounding, with $\pm\infty$ or NaN counted as failures, across `float32`, `float64`, and software-emulated IEEE 754 `float128` for five Schanuel-ready activations plus `ReLU`.

### Main Results
The table below summarizes the exact 1-WL matching regimes across `float32`, `float64`, and `float128` from Figure 1 (main text) and Figures 2–3 (appendix):

| Activation | Schanuel-Ready | `float128` 100% Match Regime ($C/A \notin \mathbb{N}$) | `float64` Performance ($C=0.01/0.1/1$) | `float32` Performance |
|------------|----------------|--------------------------------------------------------|----------------------------------------|-----------------------|
| `sigmoid` | Yes | 1.000 across all $A, C \in [0.1, 1.0]$ and $<0.1$ | 9/10 configs hit 1.000 at $C=0.01$; degrades at large weights near 1 | Hits 1.000 only at small weights; drops sharply at larger weights |
| `tanh` | Yes | 1.000 across all $A, C \in [0.1, 1.0]$ and $<0.1$ | Multiple 1.000 configs at $C=0.01, 0.1$; saturates at large weights | Slightly stronger than `sigmoid` (0.998 in Table 1) |
| `sinh` | Yes | 1.000 for $A, C < 0.1$; partial 1.000 in $[0.1, 1.0]$ | Hits 1.000 only at small weights; degrades rapidly as weights grow | Works only at tiny weights before overflowing |
| `cosh` | Yes | 1.000 for $A, C < 0.1$ | Hits 1.000 only at very small weights; overflows widely at medium weights | Drops to 0.634 at $C=0.1, A=0.7$ |
| `exp` | Yes | 1.000 for $A, C < 0.1$ | Hits 1.000 only at small weights; overflows quickly at larger weights | Drops to 0.116 at $C=0.1, A=0.7$ |
| `ReLU` | No | Fails to reach 1.000 across almost all weight settings | Substantially weaker than Schanuel-ready activations | No meaningful change across `float32`/`float64`/`float128` |

### Ablation Study
Appendix Table 1 dissects exact 1-WL success ratio versus non-finite (`NaN`/`+∞`/`-∞`) overflow failure rate in `float32` at $C=0.1, A=0.7$, separating bounded saturation from unbounded overflow:

| Config (Activation) | 1-WL Success Ratio | Non-Finite Failure Rate (Overflow/NaN) | Note |
|---------------------|--------------------|----------------------------------------|------|
| `tanh` | 0.998 | 0.000 | Bounded, zero overflow; remaining 0.002 due to rounding collisions |
| `sigmoid` | 0.982 | 0.000 | Bounded, zero overflow; values compress toward 1 as weights grow |
| `sinh` | 0.974 | 0.022 | Unbounded; begins incurring exponential overflow |
| `cosh` | 0.634 | 0.366 | Unbounded; all failures (36.6%) stem from overflow |
| `exp` | 0.116 | 0.884 | Fastest growth; 88.4% of graphs overflow |

### Key Findings
- **Exact empirical confirmation of the $C/A \in \mathbb{N}$ exception**: Across the full `float128` grid $A, C \in \{0.1,\dots,1.0\}$ (Figure 3), `sigmoid` and `tanh` achieve a success ratio of exactly 1.000 at every single pair except where $C/A \in \mathbb{N}$, matching the theoretical boundary without exception.
- **Floating-point bit layout explains divergent precision gains**: Upgrading from `float64` (11-bit exponent, 53-bit significand) to `float128` (15-bit exponent, 113-bit significand) more than doubles significand precision, allowing bounded `sigmoid` and `tanh` to separate values extremely close to 1 even for $A, C > 1$; by contrast, only 4 extra exponent bits cannot prevent unbounded `sinh`, `cosh`, and `exp` from exhausting dynamic range at larger weights.
- **`ReLU` failures are structural rather than numerical**: Increasing precision from `float32` to `float128` yields no meaningful gain for `ReLU` GNNs because their outputs are already accurately represented in `float32`; the gap reflects the piecewise-polynomial expressivity barrier of Khalife & Basu (2026).

## Highlights & Insights
- **First bidirectional link between transcendental number theory and neural expressivity**: Prior uses of Schanuel's conjecture in ML targeted decidability of training or verification for sigmoid FNNs (computability), whereas this paper ties it directly to exact GNN distinguishing power and shows via virtual nodes that the connection runs in both directions.
- **Clean $C_i/A_i \notin \mathbb{N}$ condition with depth-independent shared integer weights**: Setting $C=1, A=2, b=0$ in every layer suffices to simulate $L$-round 1-WL uniformly for any $L$ and any graph size, conditionally answering an open problem from Bravo et al. (2024).
- **Transferable proof technique combining $\beta$-ary encoding and $x \to 0^+$ asymptotics**: Lifting the argument from $\exp$ to general rational functions $R(e^x)=P(e^x)/Q(e^x)$ via univariate $\beta$-ary reduction and leading-term analysis near $0^+$ is a reusable template for proving injectivity of other analytic exponential activations.
- **Sharp separation between exact distinguishability and fixed-margin classification**: Juxtaposed with Khalife & Tonelli-Cueto (2025) (where ReLU beats sigmoid under a uniform classification margin), the results clarify that smooth transcendental activations excel at zero-margin exact distinguishability while piecewise-linear activations can dominate when a uniform margin is required.

## Limitations & Future Work
- **Dependence on an open conjecture**: The forward expressivity theorem is conditional on Schanuel's conjecture, which remains wide open in number theory, and the partial converse only recovers Schanuel's conjecture restricted to numbers generated by GNN computations rather than the full conjecture.
- **Restrictive assumptions in the partial converse**: Theorem 11 requires auxiliary virtual nodes with self-independent updates, 1-dimensional final-layer embeddings, and $\sigma \in \{\exp, \sinh, \cosh\}$; extending the converse to `sigmoid`, `tanh`, or standard AC-GNNs without virtual nodes remains open.
- **Finite-precision numerical degradation**: Exact injectivity in real arithmetic does not preserve separation margins under standard `float32`/`float64` precision as depth or weights grow, causing saturation to 1 or overflow; future directions include higher-order $k$-GNNs ($k$-WL), global per-layer readout, and numerically well-conditioned multi-dimensional variants.

## Related Work & Insights
- **vs Xu et al. (2019) / Aamand et al. (2022) (non-uniform ReLU GINs)**: They match $L$-round 1-WL at constant depth using ReLU, but the construction depends on maximum graph size; this paper achieves uniform constant-depth 1D rational-weight expressivity across all graph sizes at the cost of assuming Schanuel's conjecture and using transcendental activations.
- **vs Bravo et al. (2024) / Amir et al. (2023) (uniform real-weight analytic GNNs)**: They prove that internal dimension 1 with analytic activations matches 1-WL for almost every real weight tuple, without guaranteeing rational or shared weights; this paper upgrades real weights to explicit shared integers/rationals, trading generality over all analytic functions for the Schanuel-ready family and Schanuel's conjecture.
- **vs Rosenbluth & Grohe (2026) (recurrent rational-weight ReLU GNNs)**: They unconditionally reach the 1-WL limit with finite-precision rational weights and ReLU, but rely on recurrence whose iteration count scales with the input graph (and typically graph-size features or global aggregation); this paper preserves strict constant depth ($L$ layers for $L$ rounds).
- **vs Khalife & Basu (2026) / Khalife & Tonelli-Cueto (2025) (activation expressivity separations)**: The former shows constant-depth piecewise-polynomial (e.g., ReLU) GNNs cannot uniformly match 2-round 1-WL, while the latter shows ReLU outperforms sigmoid under uniform-margin classification; this paper completes the picture on the exact-distinguishability side.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First bidirectional connection between constant-depth rational-weight GNN expressivity and Schanuel's conjecture, opening an unexpected bridge to transcendental number theory.
- Experimental Thoroughness: ⭐⭐⭐⭐ Multi-precision (`float32`/`float64`/`float128`) grid experiments across six activations cleanly validate the $C/A \notin \mathbb{N}$ boundary and numerical failure modes, though testing broader graph families and varying depth $L$ quantitatively would strengthen it further.
- Writing Quality: ⭐⭐⭐⭐⭐ Presenting the clean `exp` + one-hot proof in the main text before the full general-activation proof in the appendix makes a technically deep paper remarkably readable.
- Value: ⭐⭐⭐⭐⭐ Resolves a fundamental theoretical gap on finitely representable constant-depth GNNs and sharpens understanding of how activation choice and floating-point precision govern practical expressivity.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Constant-Factor Local Approximation for Bipartite Densest Subgraph](constant-factor_local_approximation_for_bipartite_densest_subgraph.md)
- [\[ICLR 2027\] Multi-Attractor GNNs: Set-Valued Expressivity Beyond Unique Equilibria](multi-attractor_gnns_set-valued_expressivity_beyond_unique_equilibria.md)
- [\[ICLR 2026\] On the Expressive Power of GNNs for Boolean Satisfiability](../../ICLR2026/graph_learning/on_the_expressive_power_of_gnns_for_boolean_satisfiability.md)
- [\[NeurIPS 2025\] Elastic Weight Consolidation for Knowledge Graph Continual Learning: An Empirical Evaluation](../../NeurIPS2025/graph_learning/elastic_weight_consolidation_for_knowledge_graph_continual_learning_an_empirical.md)
- [\[ACL 2026\] Autonomous Knowledge Graph Exploration with Adaptive Breadth-Depth Retrieval](../../ACL2026/graph_learning/autonomous_knowledge_graph_exploration_with_adaptive_breadth-depth_retrieval.md)

</div>

<!-- RELATED:END -->

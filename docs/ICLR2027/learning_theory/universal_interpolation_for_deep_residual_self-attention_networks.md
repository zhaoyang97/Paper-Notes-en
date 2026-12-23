---
title: >-
  [Paper Note] Universal interpolation for deep residual self-attention networks
description: >-
  [ICLR 2027][Learning Theory][Universal Interpolation] Proves that just two frozen Gaussian single-head noncausal residual self-attention blocks achieve universal interpolation across all batch sizes and sequence lengths at both continuous and finite depth, while characterizing the exact linear obstruction of causal masking.
tags:
  - ICLR 2027
  - Learning Theory
  - Universal Interpolation
  - Residual Self-Attention
  - Lie Algebra Rank
date: 2026-12-19
content_hash: 627516301348e780
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/universal_interpolation_for_deep_residual_self-attention_networks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/universal_interpolation_for_deep_residual_self-attention_networks/) for clean math rendering, diagrams, and cross-venue search.

# Universal interpolation for deep residual self-attention networks

**Conference**: ICLR 2027  
**arXiv**: [2610.01981](https://arxiv.org/abs/2610.01981)  
**OpenReview**: [https://openreview.net/forum?id=u02SERBXpM](https://openreview.net/forum?id=u02SERBXpM)  
**Code**: [https://github.com/sibyllema/attention_universality](https://github.com/sibyllema/attention_universality)  
**Area**: Learning Theory  
**Keywords**: universal interpolation, residual self-attention, Lie algebra rank, looped transformers, geometric control theory  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/universal_interpolation_for_deep_residual_self-attention_networks/](https://en.papernotes.org/ICLR2027/learning_theory/universal_interpolation_for_deep_residual_self-attention_networks/)  

## TL;DR
Using geometric control theory and Lie-algebra rank conditions, this paper proves that only two frozen Gaussian-initialized single-head noncausal residual softmax self-attention blocks suffice for universal interpolation across arbitrary batch sizes and sequence lengths at both continuous and finite depth, while establishing an exact first-token linear obstruction for causal attention whenever batch size exceeds token dimension.

## Background & Motivation
Universal approximation serves as a foundational qualitative requirement for neural architectures to benefit from scaling laws. Classical expressivity results (Cybenko, 1989; Hornik et al., 1989) and random feature models rely on infinite-width limits, whereas existing Transformer memorization and interpolation analyses (Yun et al., 2020; Kajitsuka & Sato, 2024; Alcalde et al., 2026) allow layer parameters to adapt freely to each target dataset or depend on wide feed-forward decoders. In contrast, recent language modeling practice has embraced recurrent-depth and parameter-sharing architectures—such as Looped Transformers, Mixture-of-Recursions, and Hyperloop Transformers—that gain effective depth by repeatedly composing a tiny set of shared blocks.

This shift raises a natural dual question to infinite-width random features: if a finite dictionary of attention blocks is sampled and frozen before seeing any data, can depth and composition alone—varying only the sequence of block indices, signs, and scalar durations or step sizes—map any batch of $N$ sequences of $n$ tokens to any admissible target batch? While Agrachev and Letrouit (2026) showed that two generic equivariant vector fields suffice for simultaneous point-cloud interpolation in an infinite-dimensional space of smooth fields, they explicitly left the structured case of standard softmax self-attention open.

This work resolves that question by casting deep residual self-attention as a batch-lifted controlled dynamical system and transferring continuous-depth controllability guarantees cleanly to finite-depth residual networks. **Core idea: combine the Chow–Rashevskii Lie-algebra rank criterion, finite-witness dimension counting, and the complex-analytic Ax–Schanuel theorem to prove that a frozen dictionary of random attention blocks—down to just two single-head blocks of width $r \ge d$ in the noncausal setting—generates full Lie rank on a full-measure connected domain and yields universal interpolation at both continuous and finite depth, while causal masking locks first-token linear relations and blocks global interpolation for $N > d$.**

## Method

### Overall Architecture
The paper models a deep residual self-attention network acting simultaneously on a batch of $N$ ordered sequences (each of $n$ tokens in $\mathbb{R}^d$) as a controlled ODE on $\mathcal{M}_N \subseteq \mathbb{R}^{Nnd}$ and its forward-Euler finite-depth counterpart. The theoretical pipeline unfolds in four stages: it first establishes Lie-rank criteria for exact and universal interpolation and lifts them from continuous depth to exact finite-depth residual layers; it then proves universal interpolation for arbitrary multi-head noncausal attention using $2Nnd$ frozen Gaussian blocks on the shared-token domain $\mathcal{B}_{N,n,d}$; next, it compresses the dictionary size to a batch- and length-independent constant of two single-head blocks on a full-measure connected domain $\mathcal{R}_{N,n}$; finally, it characterizes the exact Lie rank of causal attention, revealing the $N > d$ obstruction and recovering universal interpolation within fixed first-token kernel classes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Batch X and Target Batch Y<br/>N sequences × n tokens in R^d"] --> B["Control Criteria & Finite-Depth Transfer<br/>Chow-Rashevskii rank → Euler + local correction"]
    B -->|Noncausal multi-head| C["Random Multi-Head Universal Dictionary<br/>2Nnd frozen Gaussian blocks + separation"]
    C -->|Constant dictionary r≥d| D["Two-Block Depth-Only Universal Interpolation<br/>Finite Lie witness + Ax-Schanuel codim ≥ 2"]
    B -->|Causal masking| E["Causal Linear Obstruction & Recovery<br/>First-token kernel conservation + 2R blocks"]
```

### Key Designs

**1. Control Criteria & Finite-Depth Transfer: lifting continuous Lie-rank guarantees to exact residual layers**

A residual layer $Z^{k+1} = Z^k + c_k f_{\theta_{j_k}}^{(N)}(Z^k)$ discretizes the continuous-depth batch-lifted flow $\dot{Z}(s) = g(s)(Z(s))$, where every block applies identical shared parameters across all $N$ sequences in the batch. The authors formalize the distinction between exact interpolation (parameters may depend on the dataset) and universal interpolation (a finite dictionary $\{\pm f_{\theta_1}^{(N)}, \dots, \pm f_{\theta_m}^{(N)}\}$ is frozen a priori, and only block selection, signs, and durations or scalar gains adapt per task). By the Chow–Rashevskii theorem, full Lie-algebra rank everywhere on a connected open domain $\mathcal{M}_N$ suffices for continuous-depth interpolation—and for real-analytic softmax attention, the analytic orbit theorem makes this rank condition necessary as well.

Naive Euler discretization of an interpolating continuous trajectory generally leaves a nonzero terminal error. To eliminate this gap at finite depth (Propositions 2.9–2.10), the authors build a two-stage residual correction around the target $Y$. They first extract $D = Nnd$ linearly independent directions from the Lie algebra via flow conjugations $C_\ell^{a_\ell} = \Psi_\ell^{-1} \circ \varphi_{i_\ell}^{a_\ell} \circ \Psi_\ell$, then replace each flow segment with $q$ Euler residual steps to form $E_q(Z, a)$. Using $C^1$ convergence of the augmented variational ODE, a contraction fixed-point argument, and the implicit function theorem, they show that for large enough $q$, every state in an open neighborhood $\mathcal{U}_Y$ of $Y$ can be driven to $Y$ exactly by a fixed number of residual layers with tuned scalar gains. Refining the Euler mesh along a continuous trajectory until its endpoint enters $\mathcal{U}_Y$ and appending the correction layers yields exact finite-depth interpolation.

**2. Random Multi-Head Universal Dictionary: $2Nnd$ frozen Gaussian blocks on the shared-token domain**

Because noncausal attention is permutation-equivariant and odd, the admissible configuration domain $\mathcal{B}_{N,n,d}$ excludes only zero tokens, within-sequence collinear pairs, and pairs of sequences related by a signed permutation, while permitting tokens to be shared across sequences; its generic subset $\mathcal{A}_{N,n,d}$ further forbids collinearity across all $Nn$ tokens. In Lemma 3.1, the authors construct rank-one score matrices $W_t^\pm = a(t\alpha \pm q/\|q\|^2)^\top$ and send $t \to \infty$: non-target queries saturate to identical extremal keys and cancel out in the difference, isolating an arbitrary update vector at the target token and proving pointwise full span on $\mathcal{A}_{N,n,d}$.

To upgrade pointwise witnesses into a single data-independent random dictionary, the paper proves a uniform random spanning principle for jointly real-analytic maps (Theorem I.2) via Hausdorff dimension counting. Drawing $m_N = 2D = 2Nnd$ Gaussian-initialized multi-head blocks ensures with probability one that the frozen dictionary spans $\mathbb{R}^D$ simultaneously at every $X \in \mathcal{A}_{N,n,d}$. To extend from $\mathcal{A}_{N,n,d}$ to $\mathcal{B}_{N,n,d}$, a contextual separation lemma (Lemma J.2) shows that whenever two sequences are not signed permutations of each other, their softmax barycenters cannot identically coincide, so one block in the same $2D$ dictionary pushes any initially collinear configuration into $\mathcal{A}_{N,n,d}$ via an arbitrarily short flow or small residual step. Analytic pullback invariance of Lie rank then yields continuous- and finite-depth universal interpolation on all of $\mathcal{B}_{N,n,d}$ (Theorem 3.3 and Corollary 3.4).

**3. Two-Block Depth-Only Universal Interpolation: finite Lie witness and Ax–Schanuel hypersurface exclusion**

To remove the linear dependence of dictionary size on $N$, Theorem 3.5 and Corollary 3.7 establish the paper's headline result: for single-head noncausal attention with head width $r \ge d$ (including standard $r = d$), only **two** frozen Gaussian-initialized blocks suffice for universal interpolation simultaneously for every $N \ge 1$ and $n \ge 2$ on a full-measure open connected domain $\mathcal{R}_{N,n} \subseteq \mathcal{B}_{N,n,d}$. The proof first builds an explicit finite-order Lie-determinant witness on unit-circle tokens by sending one attention block to a low-temperature limit $W_1 = TI$ approximating a diagonal linear field $L_\Lambda$, so that iterated brackets $\operatorname{ad}_{L_\Lambda}^k H$ produce distinct exponential decay rates and powers. Joint analyticity then implies that two random blocks achieve full Lie rank almost everywhere simultaneously across all countable $(N, n)$ pairs.

Full rank almost everywhere does not by itself guarantee connectedness of the regular domain $\mathcal{R}_{N,n}$: a codimension-1 rank-deficient hypersurface could disconnect $\mathcal{B}_{N,n,d}$. The authors rule this out by combining differential algebra with transcendence theory. Hilbert's basis theorem shows that the singular set $\Sigma_{\theta,N,n}$ is cut out by finitely many analytic equations and is invariant under both attention flows. Assuming a smooth $(D-1)$-dimensional patch $H \subseteq \Sigma_{\theta,N,n}$ exists, applying the complex-analytic Ax–Schanuel theorem (Theorem L.6) to the state coordinates and $2Nn^2$ quadratic score exponentials forces an irreducible invariant element $P$ in the Laurent polynomial ring $A = \mathbb{C}[X, z^{\pm 1}]$ under both denominator-cleared attention derivations. A weight-comparison argument (Lemma L.5) collapses $P$ to a single monomial $z^\beta p(X)$, which would imply an invariant algebraic hypersurface $p(X) = 0$—something Lemma L.4 explicitly forbids under generic matrix conditions. Hence $\dim_{\mathbb{R}} \Sigma_{\theta,N,n} \le Nnd - 2$, removing $\Sigma_{\theta,N,n}$ preserves path-connectedness, and Corollary 2.7 yields two-block universal interpolation.

**4. Causal Linear Obstruction & Recovery: conserved first-token kernels and $2R$-block interpolation**

Under causal masking ($J_i = \{1, \dots, i\}$), the first token of every sequence attends exclusively to itself, reducing its update to a shared linear map $[f_{\mathbf{W},\mathbf{V}}^{\mathrm{c}}(x)]_1 = (\sum_{h=1}^H V_h) x_1$ regardless of head count or width. Writing the batch first-token matrix as $X_1 \in \mathbb{R}^{d \times N}$, every continuous or discrete trajectory transforms $X_1$ into $MX_1$ for some $M \in \mathbb{R}^{d \times d}$, permanently preserving every linear dependence among the initial first tokens.

Proposition 3.8 proves that the exact dimension of the causal span—and of its entire generated Lie algebra, since brackets add no new directions—at any $X \in \mathcal{A}_{N,n,d}$ is:

$$\dim \mathcal{S}_X^{\mathrm{c}} = N(n-1)d + d\,\operatorname{rank} X_1$$

All $N(n-1)d$ directions on later positions ($i \ge 2$) are unrestricted, while the first tokens span only $d\,\operatorname{rank} X_1$ dimensions. Whenever $N > d$, the first tokens are necessarily linearly dependent, making full ambient rank $Nnd$ impossible and ruling out exact and universal interpolation on the full domain at both continuous and finite depth. Positive guarantees are restored by restricting inputs and targets to a fixed first-token kernel class $\mathcal{A}_{N,n,d}^K = \{X \in \mathcal{A}_{N,n,d} : \ker X_1 = K\}$ inside the ambient linear subspace $E_K$ of dimension $R = N(n-1)d + d(N - \dim K)$; sampling $2R$ independent Gaussian rank-one single-head blocks yields universal interpolation on every connected component of $\mathcal{A}_{N,n,d}^K$ (Corollaries 3.9–3.10).

## Key Experimental Results

### Main Results
Alongside the theoretical proofs, the authors adapt the symbolic Lie-rank algorithm of Marcotte et al. (2023) into a PyTorch float64 nested Jacobian-vector-product (JVP) evaluator and test the conjectured narrow-head threshold $m \ge t \coloneqq \lceil d/r \rceil$ for $r < d$ in Appendix M. The benchmark spans 8 pairs $(d,r) \in \{(3,1),(3,2),(4,1),(4,2),(4,3),(6,1),(6,2),(6,3)\}$, 4 batch-length shapes $(N,n) \in \{(1,2),(2,2),(1,4),(2,3)\}$, 3 seeds, and 2 projection variances $v \in \{1, 1/d\}$, totaling 576 runs ($6 \le D \le 36$) capped at bracket step $k \le 6$ and 4096 words, using relative singular-value threshold $\varepsilon = 10^{-8}$ as the primary criterion alongside $10^{-6}$ and $10^{-10}$ sensitivity checks.

| Projection Variance $v$ | Blocks $m$ | Full Rank at $10^{-8}$ | Full Rank at All Three Tolerances ($10^{-6}, 10^{-8}, 10^{-10}$) | Note |
|-------------------------|------------|------------------------|------------------------------------------------------------------|----------------|
| $1$ | $t - 1$ | 0 / 96 | 0 / 96 | Structurally rank-deficient (output image dim $\le mr < d$) |
| $1$ | $t$ | 94 / 96 | 89 / 96 | Nearly all reach full rank at threshold; 2 primary plateaus |
| $1$ | $t + 1$ | 96 / 96 | 96 / 96 | 100% full rank across all tolerances |
| $1/d$ | $t - 1$ | 0 / 96 | 0 / 96 | Structurally rank-deficient |
| $1/d$ | $t$ | 96 / 96 | 90 / 96 | 100% full rank at primary tolerance under $1/d$ scaling |
| $1/d$ | $t + 1$ | 96 / 96 | 96 / 96 | 100% full rank across all tolerances |

### Ablation Study
To probe higher-dimensional scaling and numerical conditioning at the boundary $m = t$, the authors run a $D = 96$ pilot ($d=3, r=1, m=3=t, v=1/d$, seed 0) across three $(N, n)$ shapes and continue the two $v=1, m=t$ primary deficits to deeper bracket steps:

| Config | Setting $(d, r, N, n, m)$ | Bracket Step $k$ | Numerical Rank $(10^{-6}, 10^{-8}, 10^{-10})$ | Note |
|--------|---------------------------|------------------|-----------------------------------------------|------|
| High-dim pilot (wide batch) | $(3, 1, 16, 2, 3), D=96$ | $k=5$ | $(93, 95, 96)$ | Continuing to $k=6$ yields $(92, 95, 96)$ due to conditioning |
| High-dim pilot (balanced) | $(3, 1, 8, 4, 3), D=96$ | $k=5$ | $(94, 96, 96)$ | Full rank 96 at $10^{-8}$ and $10^{-10}$ |
| High-dim pilot (long seq) | $(3, 1, 4, 8, 3), D=96$ | $k=5$ | $(96, 96, 96)$ | Full rank across all three tolerances |
| Boundary check 1 ($v=1$) | $(4, 1, 2, 2, 4), D=16$ | stop→$k=5$ | 15/16 → 16/16 at $10^{-10}$ | Premature numerical plateau from boundary conditioning |
| Boundary check 2 ($v=1$) | $(6, 3, 2, 3, 2), D=36$ | $k=6$→$k=7$ | 35/36 → 36/36 at $10^{-8}$ | One extra bracket order closes the final dimension |

### Key Findings
- The threshold $m = \lceil d/r \rceil$ exhibits a sharp transition: all 192 sub-threshold runs ($m = t-1$) are structurally blocked at 0% full rank, every one of the 64 $(v, d, r, N, n)$ combinations reaches full rank across all tolerances for at least one seed at $m = t$, and all 192 runs at $m = t+1$ achieve 100% full rank.
- Scaling projection variance from $1$ to $1/d$ markedly improves boundary conditioning, lifting $m = t$ primary full-rank success from 94/96 to 96/96 by mitigating singular-value decay in deeply nested brackets.
- At fixed total dimension $D = 96$, longer sequences ($(4, 8)$ vs $(16, 2)$) are better conditioned and reach full rank at looser tolerances sooner, reflecting richer within-sequence token interactions.

## Highlights & Insights
- Formalizes a depth-driven dual to infinite-width random feature models, proving that just two frozen single-head attention blocks suffice for universal interpolation independent of $N$ and $n$, giving a rigorous expressivity foundation for Looped Transformers.
- Introduces the complex-analytic Ax–Schanuel theorem into neural control theory to force the codimension of the analytic rank-deficient set to at least two; this "finite Lie witness + Ax–Schanuel hypersurface exclusion" template is broadly reusable for other analytic attention and neural ODE families.
- Pinpoints an exact algebraic defect of pure causal self-attention—rigid conservation of first-token linear relations that kills global interpolation for $N > d$—and also establishes a clean $2d^2$-generator universal interpolation result for bias-free width-1 ReLU ResNets in Appendix G.
- Replaces expensive symbolic differentiation with nested PyTorch JVPs for Lie-bracket rank computation, providing a practical numerical tool for exploring controllability and conservation laws in high-dimensional nonlinear architectures.

## Limitations & Future Work
- All results are qualitative existence guarantees without quantitative bounds on total depth $L$, control horizon $S$, or scalar gain norms as functions of $N$, $n$, and $d$; understanding the exact trade-off between dictionary size and required depth remains open.
- The two-block theorem requires single-head attention with $r \ge d$ and allows the full-measure domain $\mathcal{R}_{N,n}$ to depend on the sampled weights; proving the conjectured $m \ge \lceil d/r \rceil$ threshold for narrow heads ($r < d$) and controlling the connectedness of its full-rank domain remain open.
- The model isolates pure residual self-attention without MLPs, LayerNorm, or positional encodings, and leaves open whether gradient-based optimization can efficiently discover the required block schedules and scalar gains or generalize from them.

## Related Work & Insights
- **vs Agrachev & Letrouit (2026)**: They prove two generic equivariant vector fields interpolate arbitrary compatible point clouds in an infinite-dimensional field space, leaving standard softmax attention open; this paper realizes the two-generator theorem inside the finite-dimensional structured softmax attention family, adds exact finite-depth transfer, and analyzes causal masking.
- **vs Cuchiero et al. (2020) / Cai & Duan (2025)**: Prior fixed-generator works construct five vector fields for general neural ODEs or affine-plus-ReLU dictionaries with biases; this paper extends fixed-dictionary universality to sequence-level self-attention with token interactions and also supplies an exact bias-free $2d^2$-generator ReLU ResNet construction.
- **vs Yun et al. (2020) / Kajitsuka & Sato (2024) / Alcalde et al. (2026)**: Earlier Transformer approximation and interpolation results allow dataset-dependent weights and typically rely on feed-forward blocks; this paper isolates pure self-attention under strict parameter freezing and reuse.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First proof that two frozen Gaussian single-head attention blocks suffice for universal interpolation across all batch sizes and sequence lengths, creatively deploying Ax–Schanuel to rule out singular hypersurfaces.
- Experimental Thoroughness: ⭐⭐⭐⭐ Strong numerical supplement for a theory paper, testing 576 low-dimensional and $D=96$ high-dimensional cases via nested PyTorch JVPs with reproducible code.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp definitions (exact vs universal, continuous vs finite depth, noncausal vs causal), clear main-text narrative, and carefully explained cross-disciplinary proofs in the appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational depth-only expressivity theory for looped and parameter-sharing Transformers along with reusable control-theoretic and numerical Lie-rank tools.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Inherent Trade-offs when Enforcing Correct Data Symmetries in Multi-head Self-attention](inherent_trade-offs_when_enforcing_correct_data_symmetries_in_multi-head_self-at.md)
- [\[ICLR 2027\] "Deep lifts": Neural networks can generalize even with the dumbest optimizer](deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer.md)
- [\[ICLR 2027\] Universal Online Convex Optimization With Delayed Feedback](universal_online_convex_optimization_with_delayed_feedback.md)
- [\[ICLR 2026\] Poly-attention: a general scheme for higher-order self-attention](../../ICLR2026/learning_theory/poly-attention_a_general_scheme_for_higher-order_self-attention.md)
- [\[ICLR 2026\] On Universality of Deep Equivariant Networks](../../ICLR2026/learning_theory/on_universality_of_deep_equivariant_networks.md)

</div>

<!-- RELATED:END -->

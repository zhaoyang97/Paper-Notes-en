---
title: >-
  [Paper Note] Optimal VC Dimension of Contrastive Learning With Margin
description: >-
  [ICLR 2027][Learning Theory][Contrastive Learning] Establishes the tight dimension-independent VC dimension Theta(max{n/alpha^2, n}) for contrastive learning with margin alpha via 1D Gaussian rounding and Rademacher complexity.
tags:
  - ICLR 2027
  - Learning Theory
  - Contrastive Learning
  - VC Dimension
  - Sample Complexity
date: 2026-12-19
content_hash: 2859b45d219a3961
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/optimal_vc_dimension_of_contrastive_learning_with_margin/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/optimal_vc_dimension_of_contrastive_learning_with_margin/) for clean math rendering, diagrams, and cross-venue search.

# Optimal VC Dimension of Contrastive Learning With Margin

**Conference**: ICLR 2027  
**arXiv**: [2609.38834](https://arxiv.org/abs/2609.38834)  
**OpenReview**: [https://openreview.net/forum?id=cRvwvthrBO](https://openreview.net/forum?id=cRvwvthrBO)  
**Area**: Learning Theory  
**Keywords**: contrastive learning, VC dimension, margin generalization, random projection, sample complexity  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/optimal_vc_dimension_of_contrastive_learning_with_margin/](https://en.papernotes.org/ICLR2027/learning_theory/optimal_vc_dimension_of_contrastive_learning_with_margin/)  

## TL;DR
By pairing a 1D random Gaussian projection rounding argument with a 1D Rademacher complexity anti-fitting bound, this paper resolves an open problem of Alon et al. (2024) and proves that the VC dimension of contrastive learning with margin $\alpha$ is tightly $\Theta(\max\{n/\alpha^2, n\})$, removing both the $\log n$ factor and any dependence on the embedding dimension $d$.

## Background & Motivation
Contrastive learning trains $d$-dimensional Euclidean representations from anchor-positive-negative triplets $(i, j^+, k^-)$ asserting that item $i$ lies closer to $j$ than to $k$. Although modern representation pipelines routinely operate in hundreds or thousands of dimensions, their learned embeddings generalize remarkably well from limited triplet supervision. In a PAC-learning framework over $n$-point datasets, Alon et al. (ICLR 2024) proved that without a margin ($\alpha = 0$), the VC dimension of learning a $d$-dimensional Euclidean embedding is tightly $\Theta(\min(nd, n^2))$. Practical objectives such as triplet loss and ordinal embedding, however, enforce a multiplicative margin $\alpha > 0$ requiring the anchor-negative distance to exceed $(1+\alpha)$ times the anchor-positive distance.

Extending the zero-margin analysis to $\alpha > 0$ hits a structural wall. The algebraic sign-pattern counting technique used by Alon et al. (via Warren's theorem on systems of degree-2 polynomials) is blind to the margin: multiplying one squared distance term by $(1+\alpha)^2$ preserves both the polynomial degree and the $nd$ variable count, yielding the same dimension-dependent $O(nd)$ bound. Meanwhile, invoking the Johnson-Lindenstrauss (JL) lemma to compress the ambient space to $O(\log n / \alpha^2)$ dimensions gives an $O(n\log n / \alpha^2)$ upper bound, while the best known lower bound stood at $\Omega(n/\alpha)$. Alon et al. therefore left it open whether the $O(n\log n / \alpha^2)$ upper bound could be sharpened under a margin.

Rather than seeking low-distortion metric embeddings or algebraic cell counts, this paper approaches the problem through geometric approximation algorithms. **Core idea: use the margin $\alpha$ to project any high-dimensional feasible embedding onto a single random Gaussian line that still satisfies at least a $\frac{1}{2}+\frac{\alpha}{5}$ fraction of marginless triplets, and pit this against a Rademacher complexity upper bound showing that no 1D embedding can fit more than $\frac{1}{2}+\varepsilon$ of $m=\Omega(n/\alpha^2)$ adversarially chosen random-noise labels, thereby establishing a tight, dimension-independent VC dimension of $\Theta(\max\{n/\alpha^2, n\})$.**

## Method

### Overall Architecture
The paper formalizes margin-based triplet classification as a partial concept class $\mathcal{H}(n, d, \alpha)$ following Alon et al. (2022): an embedding $\phi: [n] \to \mathbb{R}^d$ labels a triplet $(i, j, k)$ as $+1$ if $\|\phi(i)-\phi(k)\|_2 > (1+\alpha)\|\phi(i)-\phi(j)\|_2$, as $-1$ if the reverse inequality holds with factor $(1+\alpha)$, and outputs the undefined symbol $\star$ otherwise (where shattering forbids outputting $\star$). The upper bound proof works by contradiction, combining a dimension-free 1D random projection rounding lemma with an anti-noise upper bound on 1D marginless embeddings to obtain $\mathrm{VCdim}(\mathcal{H}(n, d, \alpha)) \le C\max\{n/\alpha^2, n\}$. The matching lower bound constructs explicit shattered triplet families for both large and small margins, leveraging standard basis vectors and margin-separating hyperplanes to reach $\Omega(\max\{n/\alpha^2, n\})$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Assume m >= c*n/alpha^2 triplets<br/>are shattered by H(n,d,alpha)"] --> B["1D Gaussian Random Rounding<br/>yields >= 1/2 + alpha/5 satisfaction"]
    A --> C["1D Anti-Noise Rademacher Bound<br/>exists labeling with <= 1/2 + eps fit"]
    B --> D["Choose eps < alpha/5 for contradiction<br/>Upper bound O(max(n/alpha^2, n))"]
    C --> D
    E["Large-Margin & Basis-Hyperplane<br/>shatter Theta(max(n/alpha^2, n)) triplets"] --> F["Tight Characterization<br/>VCdim = Theta(max(n/alpha^2, n))"]
    D --> F
```

### Key Designs

**1. 1D Gaussian Random Rounding: turning a high-dimensional margin into a dimension-free 1D advantage**

Standard dimensionality reduction via JL incurs a $\log n$ factor because it preserves all $\binom{n}{2}$ pairwise distances simultaneously. The key insight here is that proving a VC-dimension upper bound requires neither low distortion nor preserving the margin after projection; it suffices to produce a 1D embedding that beats random guessing ($1/2$) by $\Omega(\alpha)$ on marginless constraints. Drawing inspiration from Goemans-Williamson hyperplane rounding for MAX-CUT, the authors sample a standard Gaussian vector $g \sim \mathcal{N}(0, I_n)$ and define the 1D embedding $\hat{\phi}_g(i) = \langle \phi(i), g \rangle$.

For any single satisfied triplet with difference vectors $u = \phi(i) - \phi(k)$ and $v = \phi(i) - \phi(j)$ obeying $\|u\|_2 > (1+\alpha)\|v\|_2$, projecting $g$ onto the 2D plane spanned by $u$ and $v$ reduces the event $|\langle u, g \rangle| > |\langle v, g \rangle|$ to an exact angular measure in polar coordinates. Differentiating the resulting probability $F(\theta)/\pi$ with respect to the angle $\theta \in (0, \pi)$ between $u$ and $v$ reveals that its unique global minimum occurs at orthogonality ($\theta = \pi/2$), giving a completely dimension-independent lower bound:

$$\mathbb{P}\!\left(|\langle u, g \rangle| > |\langle v, g \rangle|\right) \ge \frac{2}{\pi}\arctan(1+\alpha)$$

By concavity of $\arctan(x)$ for $x \ge 0$, the secant line over $[1, 2]$ yields $\frac{2}{\pi}\arctan(1+\alpha) \ge \frac{1}{2} + \frac{2}{\pi}(\arctan 2 - \frac{\pi}{4})\alpha \ge \frac{1}{2} + \frac{\alpha}{5}$ for all $\alpha \in [0, 1]$. Linearity of expectation then guarantees a deterministic 1D embedding $\hat{\phi} \in \mathcal{H}(n, 1)$ satisfying at least a $\frac{1}{2} + \frac{\alpha}{5}$ fraction of the marginless triplets.

**2. 1D Anti-Noise Rademacher Bound: capping how well any 1D embedding can fit random triplet labels**

Once the rounding lemma reduces the problem to the real line without margin, the authors exploit the fact that the 1D marginless class $\mathcal{H}(n, 1)$ has VC dimension $O(n)$ (Alon et al., 2024). Using the probabilistic method, they assign independent uniform random signs $y(t) \in \{-1, +1\}$ to an adversarially chosen set of $m \ge cn/\varepsilon^2$ unlabeled triplets. The expected maximum agreement of any $h \in \mathcal{H}(n, 1)$ with $y$ translates directly into the empirical Rademacher complexity $\mathcal{R}_m(\mathcal{H}(n, 1))$.

Applying the standard upper bound $\mathcal{R}_m \le c'\sqrt{\mathrm{VCdim}(\mathcal{H})/m}$ (Bousquet et al., 2003) together with $\mathrm{VCdim}(\mathcal{H}(n, 1)) = O(n)$ shows that for a sufficiently large absolute constant $c$, the expected best 1D agreement is at most $\frac{1}{2} + \varepsilon$. Hence some deterministic labeling $y^*$ defeats every 1D embedding beyond accuracy $\frac{1}{2} + \varepsilon$. If the $m$ triplets were shattered by $\mathcal{H}(n, d, \alpha)$, a high-dimensional margin-satisfying embedding would exist for $y^*$, and rounding it to 1D would achieve at least $\frac{1}{2} + \frac{\alpha}{5}$ agreement—contradicting $\varepsilon < \alpha/5$. Monotonicity of VC dimension in $\alpha$ extends the bound from $O(n/\alpha^2)$ on $\alpha \in (0, 1]$ to $O(n)$ for $\alpha > 1$.

**3. Large-Margin and Basis-Hyperplane Constructions: proving a matching $\Omega(\max\{n/\alpha^2, n\})$ lower bound**

To establish optimality up to constant factors under the regime $\alpha \ge \max(n^{-1/2}, d^{-1/2})$, the authors split the lower bound into two explicit constructions. For $\alpha \ge 1/4$, they fix two reference items $i, j$ at $0$ and $1$ on the real line and form $\Theta(n)$ triplets $\{(i, j, k_t)\}_{t=1}^{n-2}$; placing each $k_t$ at $\kappa > 1+\alpha$ or $\tau < 1/(1+\alpha)$ (plus an infinitesimal tie-breaking perturbation) shatters all $n-2$ triplets.

For $\alpha < 1/4$, setting $\gamma = 4\alpha$, the authors adapt the margin-based linear-classifier lower bound of Alon et al. (2022). They reserve $1/\gamma^2$ items $k_1, \dots, k_{1/\gamma^2}$ and fix their embeddings to the standard basis vectors $e_l \in \mathbb{R}^d$ (using $1/\alpha^2 \le d$), while pairing the remaining items into $(i_t, j_t)$ (using $1/\alpha^2 \le n$) to form $\frac{1}{2\gamma^2}(n - 1/\gamma^2) = \Theta(n/\alpha^2)$ triplets $\{(i_t, j_t, k_l)\}$. Because the pairs $(i_t, j_t)$ decouple across $t$, any label partition $(A, B)$ of the basis indices for a fixed pair $(i_t, j_t)$ is realized by defining $w = \sum_{l \in A} e_l - \sum_{l \in B} e_l$, placing $\phi(i_t) = \gamma w$, and setting $\phi(j_t)$ at exact distance $\sqrt{2}$ from $\phi(i_t)$. Direct distance calculation gives $\|\phi(i_t) - e_l\|_2 = \sqrt{2 - 2\gamma}$ for $l \in A$ (so $\|\phi(i_t) - \phi(j_t)\|_2 \ge (1+2\alpha)\|\phi(i_t)-\phi(k_l)\|_2$) and $\sqrt{2 + 2\gamma} \ge (1+\alpha)\sqrt{2}$ for $l \in B$, shattering the entire $\Theta(n/\alpha^2)$ family and tightening the prior $\Omega(n/\alpha)$ lower bound.

### Loss & Training
While the paper is primarily theoretical, its accompanying empirical study validates the bounds by minimizing a continuous surrogate for the $(1+\alpha)$-separation constraint—the multiplicative-margin triplet loss:

$$\mathcal{L}(\hat{\phi}) = \frac{1}{m}\sum_{t=1}^{m}\left[(1+\alpha)^2 \|\hat{\phi}(i_t) - \hat{\phi}(j_t)\|_2^2 - \|\hat{\phi}(i_t) - \hat{\phi}(k_t)\|_2^2\right]_+$$

Models are trained on $m$ uniformly sampled $(1+\alpha)$-separated triplets using Adam (learning rate $0.01$, $1000$ optimization steps) and evaluated for empirical generalization error $\hat{\varepsilon}$ on $5{,}000$ held-out $(1+\alpha)$-separated test triplets across $5$ random seeds.

## Key Experimental Results

### Main Results
The paper's headline contribution is a tight theoretical characterization of the VC dimension of contrastive learning with margin, summarized against prior bounds below:

| Setting | Prev. Upper Bound (Alon et al., 2024) | Ours (Upper) | Prev. Lower Bound | Ours (Lower) | Takeaway |
|---------|---------------------------------------|--------------|-------------------|--------------|----------|
| Zero margin ($\alpha = 0$) | $O(\min(nd, n^2))$ | — | $\Omega(\min(nd, n^2))$ | — | Dimension dependence is unavoidable |
| Margin $\alpha \in (0, 1)$ | $O(n\log n / \alpha^2)$ (via JL) | $O(n / \alpha^2)$ | $\Omega(n / \alpha)$ | $\Omega(n / \alpha^2)$ ($\alpha \ge \max(n^{-1/2}, d^{-1/2})$) | Tight $\Theta(n/\alpha^2)$; removes $\log n$ and $d$ |
| Large margin $\alpha \ge 1$ | $O(n\log n)$ | $O(n)$ | $\Omega(n)$ | $\Omega(n)$ | Tight $\Theta(n)$ linear sample complexity |

### Ablation Study
The authors evaluate both synthetic Gaussian ground-truth embeddings ($\mathcal{N}(0, I_{50})$ with free $n \times d$ embedding tables) and real-data embeddings (frozen ImageNet-pretrained ResNet18 $L_2$-normalized 512D penultimate features on $5{,}000$ CIFAR-100 test images with a learned $\mathbb{R}^{512}\to\mathbb{R}^d$ linear head) across parameter sweeps (reported as curve plots in Figures 1 and 3–6 rather than raw tables):

| Experiment | Setup | Sweep Range | Key Empirical Observation |
|------------|-------|-------------|---------------------------|
| Dimension-independence (Fig. 1, Fig. 5) | Synthetic $\mathcal{N}(0, I_{50})$ & CIFAR-100 / ResNet18 | $d \in \{16, 64, 256\}$, $\alpha \in \{0.05, 0.1, 0.2, 0.4\}$ | Curves for all three dimensions overlap tightly within each $n$-trajectory when plotted against $m\alpha^2/n$ |
| Synthetic $\alpha$-sweep (Fig. 3) | Synthetic, fixed $d=50$ | $\alpha \in \{0.1, 0.2, 0.4\}$, $n \in \{100, 300, 1000\}$, $m \in [10^2, 10^5]$ | All nine $(n,\alpha)$ curves collapse onto one trajectory vs. $m\alpha^2/n$ and drop near $0$ once $m\alpha^2/n \gtrsim 1$; plotting vs. $m/n$ splits them by $\alpha$ |
| Real-data $\alpha$-sweep (Fig. 4) | CIFAR-100 / ResNet18, fixed $d=64$ | $\alpha \in \{0.1, 0.2, 0.4\}$, $n \in \{500, 2000, 5000\}$, $m \in [300, 10^5]$ | Curves align and decay together under $m\alpha^2/n$ and separate without $\alpha^2$; errors are much lower than synthetic and decrease with larger $n$ |
| Margin sanity check (Fig. 6) | Held-out test triplets | $m$ up to $10^5$ | Fraction of test triplets satisfying the strict $(1+\alpha)$ separation rises from $\approx 0.5$ to $>95\%$ once $m\alpha^2/n \gtrsim 1$ |

### Key Findings
- Across both synthetic and CIFAR-100 / ResNet18 setups, empirical generalization error collapses cleanly as a function of the predicted effective sample size $m\alpha^2/n$, dropping from random-guess levels to near zero once $m\alpha^2/n \gtrsim 1$.
- Dimension-independence holds closely across $d \in \{16, 64, 256\}$, with the only mild exception being slight underfitting at $d=16$ under very small margins ($\alpha = 0.05$) and large $m\alpha^2/n$, where 16 dimensions cannot faithfully represent the 50D synthetic or 512D real ground truth.
- On CIFAR-100, increasing $n$ at fixed $m\alpha^2/n$ lowers rather than raises error because the linear head has only $O(512d)$ parameters independent of $n$, restricting the learner to a structured subclass of $\mathcal{H}(n, d, \alpha)$ where larger $n$ supplies more triplets constraining the same parameter matrix.

## Highlights & Insights
- **Bypassing the JL $\log n$ barrier with a weak 1D rounding**: Instead of preserving all pairwise distances at $O(\log n / \alpha^2)$ dimensions, the proof projects straight to 1D to extract a tiny $\alpha/5$ edge over random chance, letting 1D Rademacher complexity close the contradiction. This interplay between geometric approximation algorithms and statistical learning theory is remarkably clean and directly echoes Blum's (2005) random-projection perspective on margin classification.
- **Natural extension to quadruplet comparisons**: Claim 3.3 requires only two vectors $u, v$ satisfying $\|u\|_2 > (1+\alpha)\|v\|_2$ without needing them to share an anchor point $i$. Consequently, the exact same 1D rounding upper bound carries over to quadruplet ordinal comparisons $(i, j, k, l)$ of the form $\|\phi(i)-\phi(j)\|_2 < \|\phi(k)-\phi(l)\|_2$.
- **Elementary, self-contained proof with explicit constants**: The entire upper bound rests on a 2D angular integral minimized at $\theta = \pi/2$ and a textbook VC-to-Rademacher inequality, resolving Alon et al.'s open question not just for large margins as originally posed, but for every $\alpha > 0$.

## Limitations & Future Work
- **Algorithmic gap for PAC learning**: The paper characterizes the sample complexity via the VC dimension of a partial concept class and notes that learning may require an improper predictor, leaving open whether a computationally efficient algorithm can achieve the optimal $O(n/\alpha^2)$ sample complexity in polynomial time.
- **Regime restriction on the lower bound**: The matching $\Omega(n/\alpha^2)$ lower bound assumes $\alpha \ge \max(n^{-1/2}, d^{-1/2})$; precisely characterizing the transition regime as $\alpha \to 0$ toward the zero-margin $\Theta(\min(nd, n^2))$ bound remains open.
- **Finite-point, unconstrained embedding model**: The theory analyzes arbitrary maps $\phi: [n] \to \mathbb{R}^d$ under Euclidean triplet comparisons without modeling neural network inductive biases (which clearly improve generalization in the CIFAR-100 linear-head experiments) or modern multi-negative objectives like InfoNCE on normalized hyperspheres.

## Related Work & Insights
- **vs Alon et al. (ICLR 2024, Optimal Sample Complexity of Contrastive Learning)**: Prior work introduced the PAC triplet-learning formulation and proved the tight $\Theta(\min(nd, n^2))$ zero-margin bound via polynomial sign-pattern counting, but could only obtain $O(n\log n/\alpha^2)$ and $\Omega(n/\alpha)$ with a margin. This paper replaces algebraic counting and JL compression with 1D Gaussian rounding and Rademacher complexity to close both gaps to $\Theta(\max\{n/\alpha^2, n\})$.
- **vs Alon et al. (FOCS 2021/2022, Partial Concept Classes) & Blum (2005)**: This work adopts the partial concept class framework for shattering with undefined ($\star$) margins, adapts the standard-basis margin-hyperplane construction for its lower bound, and generalizes Blum's random-projection intuition from linear classifiers to nonlinear Euclidean distance comparisons.
- **vs Ordinal Embedding & Optimization Complexity (Vankadara et al., 2023; Arvanitakis et al., 2026; Yan et al., 2026)**: While optimization-side work shows that maximizing satisfied triplets is $1/2$-approximation resistant under UGC and finding local optima is CLS-complete, this paper provides a complementary statistical guarantee: whenever a margin separates positives from negatives, sample complexity is completely independent of embedding dimension and scales linearly with $n$.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly sidesteps the JL $\log n$ barrier via 1D Gaussian rounding plus Rademacher complexity, delivering tight matching bounds.
- Experimental Thoroughness: ⭐⭐⭐⭐ Clean synthetic and CIFAR-100 / ResNet18 sweeps validate the $m\alpha^2/n$ scaling and dimension-independence, though raw numerical tables and deeper non-linear encoders are absent.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp exposition with transparent intuition and concise, easily verifiable proofs.
- Value: ⭐⭐⭐⭐⭐ Resolves a prominent open question in contrastive learning theory and sharpens our understanding of why high-dimensional contrastive representations generalize well.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] The Parameterized Complexity of Computing the VC-Dimension](../../NeurIPS2025/learning_theory/the_parameterized_complexity_of_computing_the_vc-dimension.md)
- [\[ICLR 2027\] Arbitrary-Accuracy Neural Approximation with Optimal Neuron Count and Optimal Bit Complexity](arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi.md)
- [\[ICLR 2027\] Bellman-Centric Learning: Near-Optimal Regret for Linear Bandits with Memory](bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory.md)
- [\[NeurIPS 2026\] Contrastive Identification and Generation in the Limit](../../NeurIPS2026/learning_theory/contrastive_identification_and_generation_in_the_limit.md)
- [\[ICLR 2027\] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections](tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in.md)

</div>

<!-- RELATED:END -->

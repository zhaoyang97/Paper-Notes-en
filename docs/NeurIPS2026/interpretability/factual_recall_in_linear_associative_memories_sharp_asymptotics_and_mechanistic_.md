---
date: 2026-10-28
content_hash: 29b4ccc8a241a345
description: '[NeurIPS 2026][Interpretability][linear associative memory] By introducing
  a decoupled candidate-output model and applying the statistical physics replica
  method, this work establishes the sharp asymptotic storage capacity threshold $\alpha_c
  = p \log p / d^2 = 1/2$ for linear associative memories, revealing that the optimal
  weight matrix achieves recall by deterministically elevating correct scores just
  above the extreme-value threshold of competing outputs.'
tags:
- NeurIPS 2026
- Interpretability
- linear associative memory
- factual recall
- storage capacity phase transition
- replica method
- extreme value statistics
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/factual_recall_in_linear_associative_memories_sharp_asymptotics_and_mechanistic_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/factual_recall_in_linear_associative_memories_sharp_asymptotics_and_mechanistic_/) for clean math rendering, diagrams, and cross-venue search.

# Factual recall in linear associative memories: sharp asymptotics and mechanistic insights

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10795](https://arxiv.org/abs/2605.10795)  
**OpenReview**: [https://openreview.net/forum?id=Tv6Zf9bZKi](https://openreview.net/forum?id=Tv6Zf9bZKi)  
**Area**: Interpretability  
**Keywords**: linear associative memory, factual recall, storage capacity phase transition, replica method, extreme value statistics  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/factual_recall_in_linear_associative_memories_sharp_asymptotics_and_mechanistic_/](https://en.papernotes.org/NeurIPS2026/interpretability/factual_recall_in_linear_associative_memories_sharp_asymptotics_and_mechanistic_/)  

## TL;DR
By introducing a decoupled candidate-output model and applying the statistical physics replica method, this work establishes the sharp asymptotic storage capacity threshold $\alpha_c = p \log p / d^2 = 1/2$ for linear associative memories, revealing that the optimal weight matrix achieves recall by deterministically elevating correct scores just above the extreme-value threshold of competing outputs.

## Background & Motivation
Large language models demonstrate an extraordinary ability to memorize factual associations from training corpora, inspiring an extensive literature on locating and editing knowledge units within transformer architectures. However, a foundational theoretical question remains open: what are the absolute, rigorous limits on how many distinct input-output associations a neural network can reliably store and retrieve? In classical perceptron-style supervised learning, inputs map to binary scalar labels, leading to a linear capacity scaling $p \sim d$. In contrast, factual recall in associative memories requires mapping each high-dimensional input vector to its designated output among an extensive vocabulary of competing candidates, governed by an entire parameter weight matrix $W \in \mathbb{R}^{d \times d}$ with $d^2$ degrees of freedom.

The core tension stems from severe constraint coupling. In the standard associative memory setting, all $p$ inputs compete over the exact same set of $p$ candidate output embeddings. Every single association imposes $p-1$ simultaneous margin inequalities against rival outputs, causing strong cross-example correlations. Computing even the first moment of the solution space volume requires evaluating the probability that a correlated multivariate Gaussian vector falls into a specific positive orthant—a calculation analytically intractable under standard spin-glass tools. Previous works either restricted analysis to a finite number of classes, focused on initial training dynamics, or relied on a naive Hebbian ansatz that yielded loose polylogarithmic bounds or suboptimal heuristics around $\alpha \approx 1/8$.

This paper breaks the analytical stalemate by introducing a "decoupled problem" (DP), where each input is assigned an independent set of candidate outputs, drastically simplifying the correlation structure while preserving the fundamental mechanics of factual retrieval. **Core idea: decouple cross-sample output competition to eliminate high-order correlations, and leverage the statistical physics replica method with extreme-value asymptotics to derive the exact storage capacity threshold $\alpha_c = p \log p / d^2 = 1/2$ for single-layer and two-layer rank-constrained linear networks, mechanistically showing that optimal weights concentrate target scores right above the competing extreme-value threshold.**

## Method

### Overall Architecture
The task considers storing $p$ associations between i.i.d. Gaussian input embeddings $E = \{e_\mu\}_{\mu=1}^p \subset \mathbb{R}^d$ and output embeddings $U = \{u_\mu\}_{\mu=1}^p \subset \mathbb{R}^d$. The original problem (OP) requires learning a matrix $W \in \mathbb{R}^{d \times d}$ such that $\arg\max_{\rho \in [p]} u_\rho^\top W e_\mu = \mu$ for all $\mu \in [p]$, where all inputs share the exact same output set $U$. The authors introduce the decoupled problem (DP), assigning each input $e_\mu$ an independent local candidate pool $U^{(\mu)} = \{u_\rho^{(\mu)}\}_{\rho=1}^p \subset \mathbb{R}^d$, and compute the phase space volume $\mathcal{V}_{\mathrm{DP}}(E, U)$ using replica symmetry before generalizing to rank-constrained two-layer networks $W = QR^\top / \sqrt{dm}$.

The analytical and mechanistic framework proceeds according to the following flowchart:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Original Associative Memory (OP)<br/>Inputs share global candidate pool"] --> B["Decoupled Candidate Formulation (DP)<br/>Assign independent output pool per input"]
    B --> C["Gaussian Equivalence & Replica Entropy<br/>Compute solution space volume via replica trick"]
    C --> D["Extreme-Value Energy Expansion<br/>Sharp full-rank capacity threshold α_c = 1/2"]
    D --> E["Rank-Constrained Two-Layer Generalization<br/>HCIZ spherical integral & truncated quarter-circle spectrum"]
```

### Key Designs

**1. Decoupled candidate formulation and asymptotic equivalence**

In the original problem, the sharing of output candidates induces an intricate covariance $\Sigma^U_{\rho\sigma} = u_\rho^\top W W^\top u_\sigma$, making analytical integration over the solution cone intractable. The decoupled formulation replaces the shared pool with independent Gaussian sets $U^{(\mu)} \sim \mathcal{N}(0, \mathbb{I}_d)$ for each $\mu \in [p]$, completely factorizing the joint association volume. Utilizing Gaussian universality and the Hanson-Wright concentration inequality, the empirical overlap $Q_{ab}^e = \frac{1}{d} e^\top W^a (W^b)^\top e$ is proven to concentrate exponentially fast around its macroscopic trace $Q_{ab} = \frac{1}{d} \mathrm{Tr}[W^a (W^b)^\top]$ for operator-norm bounded weight matrices. This provides rigorous justification for three equivalent macroscopic properties shared by OP and DP as $d, p \to \infty$ with fixed $\alpha = p \log p / d^2$: identical critical capacity thresholds, identical limiting singular value distributions, and identical micro-score statistics.

**2. Replica-symmetric free entropy and order-parameter phase transition**

To determine the storage capacity, the authors compute the typical free entropy $\varphi_d = d^{-2} \mathbb{E}\log \mathcal{V}_{\mathrm{DP}}(E, U)$ via the replica trick $\lim_{n \to 0} \frac{1}{n}\log \mathbb{E}[\mathcal{V}_{\mathrm{DP}}^n]$. Under the replica-symmetric (RS) ansatz $Q_{aa} = Q$ and $Q_{ab} = q$ for $a \neq b$, where $q \in [0, 1)$ measures the angular concentration of the solution cone $\Gamma(E, U)$, the variational problem reduces to:
$$
\lim_{d\to\infty}\varphi_d = \inf_{q\in[0,1)} \left\{ \frac{1}{2}\log(1-q) + \frac{q}{2(1-q)} + \alpha \lim_{p\to\infty}\frac{1}{\log p}\mathbb{E}_{\eta}\left[\log f_p(q; \eta)\right] \right\}
$$
As the load parameter $\alpha$ increases towards the critical boundary, the convex cone of admissible matrices shrinks, forcing $q^*(\alpha) \uparrow 1$. Evaluating the stationarity conditions via L'Hôpital's rule at the boundary where the free entropy diverges to $-\infty$ yields the explicit inverse critical capacity $\alpha_c^{-1} = \lim_{q \to 1} -2(1-q) G(q)$.

**3. Extreme-value score pinning mechanism**

Analyzing the asymptotic behavior of the energetic function $G(t) = \lim_{p\to\infty} \frac{1}{\log p}\mathbb{E}_\eta [\log f_p(t; \eta)]$ as $t \uparrow 1$ reveals the fundamental reason why the optimal solution dramatically outperforms the classical Hebbian rule ($\alpha_c = 1/2$ versus $\alpha_c^{\mathrm{Hebb}} = 1/8$). In the decoupled setting, non-target scores follow an extreme-value distribution whose maximum concentrates at $\beta_t \sqrt{2\log p}$ with $\beta_t = \sqrt{t/(1-t)}$. Through matching upper and lower bounds using Gaussian tail expansions and order statistics, the authors prove:
$$
\lim_{t \to 1} (1-t) G(t) = -1
$$
This exact asymptotic limit establishes that the optimal weight matrix does not indiscriminately boost target score variance (as Hebbian learning does with unit variance across both target and non-target scores). Instead, the optimal matrix sharply pins the correct diagonal scores just above the deterministic extreme-value barrier $\sqrt{2\log p}$ with vanishing variance below capacity, maximizing parameter efficiency.

**4. Rank-constrained two-layer networks and truncated quarter-circle spectral law**

For two-layer linear architectures parameterized as $W = QR^\top / \sqrt{dm}$ with inner rank dimension $m = \kappa d$ ($\kappa \in (0, 1]$), the solution space becomes non-convex. The authors generalize the replica derivation to matrix manifolds by integrating out the Haar-distributed orthogonal frames $U, V \in \mathrm{St}(d, m)$ via the rectangular Harish-Chandra-Itzykson-Zuber (HCIZ) integral:
$$
\mathcal{I}_{\mathrm{HCIZ}}(\hat{q}; \rho, \rho_{\mathrm{q.c.}}) \sim_{\hat{q}\to\infty} \sqrt{\hat{q}} \int_{1-\kappa}^1 X_{\mathrm{q.c.}}(p) X_W(p)\, dp
$$
where $X_{\mathrm{q.c.}}$ is the quantile function of the quarter-circle law $\rho_{\mathrm{q.c.}}(\sigma) = \frac{1}{\pi}\sqrt{4-\sigma^2}$. Differentiating the saddle-point equations in the dilute limit $\hat{q} \to \infty$ produces an exact closed-form expression for the capacity threshold as a function of the rank ratio $\kappa$:
$$
\alpha_c(\kappa) = \frac{1}{2} \int_{X_{\mathrm{q.c.}}(1-\kappa)}^2 \rho_{\mathrm{q.c.}}(\sigma)\,\sigma^2\, d\sigma
$$
Furthermore, this derivation uniquely predicts that the empirical singular value distribution of optimal solutions at capacity converges to a truncated quarter-circle distribution $\rho_c[\kappa](\sigma) = (1-\kappa)\delta(\sigma) + \kappa \rho_{\mathrm{q.c.}}(\sigma)\mathbf{1}_{[X_{\mathrm{q.c.}}(1-\kappa), 2]}(\sigma)$, perfectly characterizing the spectral deformation induced by empirical risk minimization.

### Loss & Training
Numerical validation employs cross-entropy loss optimization for both formulations: $\mathcal{L}_p^{(\mathrm{OP})}(W) = -\frac{1}{p}\sum_{\mu=1}^p \log \frac{\exp(u_\mu^\top F_W(e_\mu))}{\sum_{\rho=1}^p \exp(u_\rho^\top F_W(e_\mu))}$ and $\mathcal{L}_p^{(\mathrm{DP})}(W) = -\frac{1}{p}\sum_{\mu=1}^p \log \frac{\exp((u_\mu^{(\mu)})^\top F_W(e_\mu))}{\sum_{\rho=1}^p \exp((u_\rho^{(\mu)})^\top F_W(e_\mu))}$. Models are optimized via Adam ($\text{lr} = 10^{-2}$, linear warmup followed by cosine decay, maximum 512 full-batch iterations) and early-stopped when reaching 99.9% retrieval accuracy.

## Key Experimental Results

### Main Results
The experiments empirically benchmark the retrieval capacity across rank constraints $\kappa$ and dimensions $d$, contrasting empirical transition points with theoretical predictions and the naive Hebbian baseline.

| Configuration | Theoretical Threshold $\alpha_c(\kappa)$ | Empirical Threshold (OP) | Empirical Threshold (DP) | Relative Gain over Hebbian |
|---|---|---|---|---|
| Full-rank linear memory ($\kappa = 1.0, d=150$) | 0.500 | ~0.50 | ~0.50 | +300% (vs $\alpha_c^{\mathrm{Hebb}}=0.125$) |
| Rank-constrained two-layer ($\kappa = 0.50, d=150$) | 0.460 | ~0.46 | ~0.46 | -- (retains 92% of full capacity) |
| Bottleneck two-layer ($\kappa = 0.25, d=150$) | 0.310 | ~0.31 | ~0.31 | -- (matches theoretical prediction) |
| Naive Hebbian ansatz ($\kappa = 1.0$, theoretical) | 0.125 | 0.125 | 0.125 | Baseline |

### Micro-Mechanistic and Finite-Size Analyses
The authors conduct systematic ablations on the finite-size scaling behavior of the threshold and the spectral convergence of trained matrices.

| Setting / Metric Evaluated | Experimental Phenomenon | Theoretical Prediction | Agreement Assessment |
|---|---|---|---|
| Finite-size scaling ($d=50 \to 500$) | $\log(\alpha_c(p) - 1/2)$ vs $\log\log p$ slope $-1.0$ | $\widetilde{\mathcal{O}}((\log p)^{-1})$ correction | Confirms slow asymptotic convergence |
| Learned weight spectrum at capacity ($\kappa=0.50$) | Truncated quarter-circle histogram | $\rho_{\mathrm{q.c.}}(\sigma)\mathbf{1}_{[X_{\mathrm{q.c.}}(0.5), 2]}(\sigma)$ | Matches theoretical curve perfectly |
| Initialized weight spectrum ($\kappa=0.50$) | Free multiplicative convolution shape | $\mathrm{MP}_{0.5} \boxtimes \mathrm{MP}_{0.5}$ | Highlights radical training restructuring |
| Target score variance ($\alpha < \alpha_c$) | Highly concentrated distribution (variance $\ll 1$) | Deterministic pinning at $\sqrt{2\log p}$ | Validates score pinning mechanism |
| Target score variance ($\alpha > \alpha_c$) | Dramatic dispersion and variance broadening | Constraint breakdown / memory collapse | Marks onset of extensive error regime |

### Key Findings
- **Indistinguishability of OP and DP**: Across all tested embedding dimensions ($d \in [50, 500]$) and rank fractions ($\kappa \in \{0.25, 0.5, 1.0\}$), the retrieval accuracy curves and phase transition points between OP and DP are virtually identical, confirming the capacity equivalence conjecture.
- **Logarithmic finite-size corrections**: The empirical capacity threshold converges slowly to the theoretical asymptote $\alpha_c = 1/2$ due to substantial $\widetilde{\mathcal{O}}(1/\log p)$ finite-size corrections originating from the extrema of Gaussian candidate sets.
- **Robustness to low-rank compression**: Halving the inner rank dimension ($\kappa = 0.5$) only reduces the factual memory capacity from $0.50$ to $0.46$, demonstrating that two-layer architectures preserve over $90\%$ of factual recall capability despite discarding half the parameter degrees of freedom.

## Highlights & Insights
- **Decoupled formulation as a theoretical paradigm**: Decoupling shared output pools unlocks an analytical route through Gaussian universality, bypassing intractable high-order orthant probabilities in linear associative memories.
- **Deterministic score elevation over broad variance boosting**: Proves that optimal associative recall is achieved not by broadly separating mean distributions with high variance (Hebbian style), but by tightly pinning target activations just above the $\sqrt{2\log p}$ threshold of extreme competing negatives.
- **Analytical spectral law for non-convex neural optimization**: Solves the asymptotic spectrum of two-layer linear MLPs at the interpolation threshold via HCIZ spherical integrals, demonstrating exact agreement between replica-symmetric predictions and gradient-based optimization in non-convex landscapes.

## Limitations & Future Work
- **Lack of full mathematical rigor for the conjecture**: The equivalence between the original and decoupled problems remains a conjecture, supported by comprehensive numerical evidence and universality heuristics but lacking a closed-form probabilistic proof.
- **Linearity restriction**: The analysis focuses on single-layer and two-layer linear associative networks; modern transformer feed-forward blocks feature non-linear activations (GELU/SwiGLU) that could alter capacity scaling.
- **Isotropic Gaussian embedding assumption**: Real-world token representations exhibit clustered semantics, non-orthogonal co-occurrences, and intrinsic low-dimensional manifold geometry, which may shift the exact numerical threshold.

## Related Work & Insights
- **vs Nichani et al. (ICLR 2025)**: Nichani et al. established scaling bounds for Hebbian learning in associative memories, whereas this paper analyzes the global volume of all valid solutions, proving the true optimal capacity limit is $4\times$ higher ($\alpha_c = 1/2$ vs $1/8$).
- **vs Barnfield et al. (2026 concurrent work)**: Barnfield et al. examined the linear associative memory capacity via a convex Tail-Average Margin relaxation; this work provides a complementary statistical-physics perspective that further delivers explicit weight spectra and low-rank MLP extensions.
- **vs Classical Gardner-Derrida Theory (1988)**: Generalizes Gardner's single-neuron classification framework from binary scalar labels ($p \sim d$) to matrix-parameterized factual recall with logarithmic extreme-value competition ($p \log p \sim d^2$).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ The decoupled formulation and extreme-value replica integration establish an elegant, foundational framework for memory capacity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across varied dimensions, rank constraints, loss functions, eigenvalue spectra, and finite-size scaling.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical prose that builds seamlessly from intuitive heuristics to rigorous bounding and spectral analysis.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable theoretical baseline for quantifying parametric knowledge capacity in modern neural network components.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Geometric Factual Recall in Transformers](https://en.papernotes.org/NeurIPS2026/interpretability/geometric_factual_recall_in_transformers/)
- [\[ACL 2025\] An Empirical Study of Mechanistic Interpretability Approaches for Factual Recall](../../ACL2025/interpretability/an_empirical_study_of_mechanistic_interpretability_approaches_for_factual_recall.md)
- [\[NeurIPS 2026\] On the Recall Scaling Laws in Mamba: A Theoretical and Mechanistic Study via Hashing](https://en.papernotes.org/NeurIPS2026/interpretability/on_the_recall_scaling_laws_in_mamba_a_theoretical_and_mechanistic_study_via_hash/)
- [\[ACL 2026\] Through a Compressed Lens: Investigating The Impact of Quantization on Factual Knowledge Recall](../../ACL2026/interpretability/through_a_compressed_lens_investigating_the_impact_of_quantization_on_factual_kn.md)
- [\[ICLR 2026\] When Thinking Backfires: Mechanistic Insights into Reasoning-Induced Misalignment](../../ICLR2026/interpretability/when_thinking_backfires_mechanistic_insights_into_reason-induced_misalignment.md)

</div>

<!-- RELATED:END -->

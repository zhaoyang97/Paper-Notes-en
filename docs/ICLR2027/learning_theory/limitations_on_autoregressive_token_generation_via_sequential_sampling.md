---
title: >-
  [Paper Note] Limitations on Autoregressive Token Generation via Sequential Sampling
description: >-
  [ICLR 2027][Learning Theory][Sequential Sampling] Characterizes stateful sequential and insertional token samplers via pseudoentropy, showing O(2^k) state elimination, strict separation of insertional over fixed-order sampling (including stateless insertional PRGs), and cryptographic/steganographic limits of small-state autoregressive models.
tags:
  - ICLR 2027
  - Learning Theory
  - Autoregressive Generation
  - Sequential Sampling
  - Insertional Sampling
  - Pseudoentropy
date: 2026-12-19
content_hash: 745e8d6124a7c19e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/limitations_on_autoregressive_token_generation_via_sequential_sampling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/limitations_on_autoregressive_token_generation_via_sequential_sampling/) for clean math rendering, diagrams, and cross-venue search.

# Limitations on Autoregressive Token Generation via Sequential Sampling

**Conference**: ICLR 2027  
**arXiv**: [2610.14615](https://arxiv.org/abs/2610.14615)  
**OpenReview**: [https://openreview.net/forum?id=uMSfj7qk4w](https://openreview.net/forum?id=uMSfj7qk4w)  
**Area**: Learning Theory  
**Keywords**: autoregressive generation, sequential samplers, insertional sampling, pseudoentropy, cryptographic lower bounds  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/limitations_on_autoregressive_token_generation_via_sequential_sampling/](https://en.papernotes.org/ICLR2027/learning_theory/limitations_on_autoregressive_token_generation_via_sequential_sampling/)  

## TL;DR
This paper models autoregressive and insertion-based token generation as randomized Boolean circuit samplers, proving that $k$ bits of private state can be eliminated at $O(2^k)$ circuit overhead, that stateless insertional sampling is strictly more expressive than fixed-order sequential sampling (even sampling a PRG), and that small-state sequential samplers cannot execute PRGs, public-key encryption, or public-key steganography.

## Background & Motivation
Autoregressive language models produce an entire sequence through local next-token decisions conditioned only on the prompt and previously emitted tokens. Although the probability chain rule factors any joint distribution into next-token conditionals, it says nothing about whether those conditionals can be sampled efficiently. A standard randomized algorithm can draw a short seed and expand it into a long pseudorandom string, whereas continuing from a visible prefix alone can be computationally intractable. Prior analyses such as Lin et al. assume next-token probabilities are efficiently evaluable, and Wu's factoring example highlights a barrier for stateless left-to-right sampling, yet a general quantitative theory covering randomized samplers with bounded private state or flexible insertion orders remained missing.

The central tension is that autoregressive generation restricts both private inter-step memory and output ordering, whereas many structured and cryptographic distributions rely on hidden internal state or non-sequential construction to be sampled efficiently. On the expressivity side, it is crucial to understand how much power is gained by adding bounded private state or by allowing arbitrary write positions as in the Insertion Transformer. On the safety side, if small-state autoregressive architectures are inherently incapable of establishing public-key encryption or covert steganographic channels, those computational limitations double as architectural safeguards against untrusted LLM agents coordinating secretly.

Building on the duality between conditional sampleability and pseudoentropy established by Vadhan and Zheng, the authors extend the framework from stateless fixed-order generation to stateful sequential samplers and stateless insertional samplers, pairing characterizations with cryptographic separations. **Core idea: formalize autoregressive generation as randomized sequential circuits with $k$ bits of private state, eliminate state at $O(2^k)$ overhead via batched Laplace estimation, and establish an insertional pseudoentropy duality that sharply separates fixed-order, insertional, and general efficient sampling along with their cryptographic capabilities.**

## Method

### Overall Architecture
As a theoretical study, the paper analyzes three classes of randomized Boolean circuit samplers under KL-divergence error: fixed-order sequential samplers (stateless and with $k$-bit private state), stateless insertional samplers that choose both the next token and its insertion position, and unrestricted randomized samplers. The authors first quantify the Vadhan–Zheng duality for stateless sequential sampling, then prove a state-elimination theorem reducing $O(\log n)$-state samplers to stateless ones, next build an analogous pseudoentropy characterization and separation theory for insertional samplers, and finally derive impossibility results for PRGs, public-key encryption, and public-key steganography.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Target Distribution Y / L<br/>KL-Divergence Approximation"] --> B["Stateless Sequential Duality<br/>Next-Block Pseudoentropy"]
    B --> C["Batched Laplace State<br/>Elimination for Stateful Samplers"]
    C --> D["Cryptographic & Steganographic<br/>Impossibility for Small State"]
    A --> E["Insertional Pseudoentropy &<br/>Insertional Sampler Duality"]
    E --> F["Stateless Insertionally<br/>Samplable PRG Construction"]
    E --> G["Ramp Secret-Sharing<br/>Separation from General Sampling"]
```

### Key Designs

**1. Stateless Sequential Duality: Characterizing Fixed-Order Generation via Next-Block Pseudoentropy**

To move beyond models that require efficiently evaluable next-token probabilities, the authors formalize a stateless autoregressive generator as a sequence of randomized Boolean circuits $C=(C_1,\dots,C_n)$ where each $C_i$ reads only the visible prefix $Y_{<i}$ and uses fresh random coins to emit $Y_i$, measured by total KL-divergence $D_{\mathsf{KL}}(Y \| C(1^n))$. Using the nonuniform Vadhan–Zheng theorem, Theorem 3.3 proves quantitatively that a distribution admits a polynomial-size stateless sequential sampler with small KL error if and only if its next-block pseudoentropy gap is small.

Because the circuits $C_i$ may depend arbitrarily on the target distribution without restricting the training procedure or attention architecture, any noticeable next-block pseudoentropy gap represents an intrinsic limitation of prefix-only sequential generation rather than an optimization failure.

**2. Batched Laplace State Elimination: Removing $k$-Bit Private State at $O(2^k)$ Overhead**

Practical generators may carry bounded hidden state across steps, so extending the stateless barrier to stateful models is essential. Theorem 4.3 proves that any sequential sampler $C$ with $k$ bits of private state ($|\mathcal{S}|=2^k$) and per-step circuit size $B$ can be approximated within KL error $\delta$ by a stateless sequential sampler $D$. At step $i$, circuit $D_i$ simulates $C_1,\dots,C_{i-1}$ from scratch given only the visible prefix $x_{<i}$: at each simulated step $j$, it draws $m$ independent token-state pairs, filters those whose token matches $x_j$ into a state list $L_j$, and resamples $m$ states for step $j+1$ using a Laplace-smoothed empirical estimator (adding pseudocount 1 to every state so KL divergence stays finite).

Naively drawing $m$ independent samples from a Laplace estimate costs $\tilde{O}(m^2)$ gates due to repeated table lookups; the authors batch these lookups with Batcher sorting networks (Corollary 2.17) to cut per-step sampling cost to $\tilde{O}(m)$, yielding a stateless circuit size bound of:

$$

|D_i| = O\!\left(\frac{n^3 |\mathcal{X}| |\mathcal{S}|}{\delta}\left[B + \log^3\!\left(\frac{n|\mathcal{X}||\mathcal{S}|}{\delta}\right)\right]\right)
$$

The error analysis estimates the joint distribution of $(X_j, S_j)$ before conditioning on the observed token $x_j$, allowing the KL chain rule and data processing inequality to control expected error even when individual tokens are rare. For polynomial-size alphabets and $k = O(\log n)$, the stateless simulation remains polynomial-size; Proposition 4.4 further shows that $\Omega(2^k)$ samples are unavoidable in the worst case when estimating an unknown state distribution solely from independent samples.

**3. Insertional Pseudoentropy & Insertional Sampler Duality: Factoring Out Order Randomness**

Abstracting the Insertion Transformer with one sampled insertion per step, the authors define a stateless insertional sampler whose step-$i$ circuit maps an intermediate canvas $L_{i-1}$ to a length-$i$ string $L_i$ containing $L_{i-1}$ as a subsequence. Unlike left-to-right generation, $L_i$ does not uniquely determine $L_{i-1}$, so $\sum_i H(L_i \mid L_{i-1}) = H(L) + \sum_i H(L_{i-1} \mid L_i)$ can inflate by up to $\log(n!)$ purely from insertion-order randomness.

Definition 5.3 therefore defines insertional pseudoentropy by explicitly subtracting the actual conditional entropy $H(L_I \mid I, L_{I-1})$ and quantifying over all valid insertional decompositions $(L_0,\dots,L_n)$ of the target distribution $L$:

$$
H(Z \mid I, L_{I-1}) - H(L_I \mid I, L_{I-1}) \ge \frac{k - H(L)}{n}
$$

To bridge per-step conditional KL and final output KL, Lemma 5.9 proves that $D_{\mathsf{KL}}(L \| C(1^n))$ equals the infimum of $\sum_i D_{\mathsf{KL}}((L_{i-1}, L_i) \| (L_{i-1}, C_i(L_{i-1})))$ over all insertional decompositions, achieved exactly by a Markov decomposition whenever the divergence is finite. Combined with an efficient bijection indexing all $K_i = i(2^\ell - 1) + 1$ distinct one-symbol extensions of any canvas (Lemma 5.8), Theorem 5.6 establishes the full equivalence between small insertional pseudoentropy gap and efficient stateless insertional sampleability.

**4. Stateless Insertionally Samplable PRG Construction: Concealing Seeds via Stochastic Insertion**

No sequential sampler with $O(\log n)$ state can sample a PRG in any fixed ordering because every fixed ordering retains full next-bit pseudoentropy. Surprisingly, Theorem 6.1 constructs from any nonuniform polynomial-secure PRG $G:\{0,1\}^t \to \{0,1\}^{2t^2}$ a new PRG $H:\{0,1\}^{3t^2} \to \{0,1\}^{4t^2}$ that admits an exact polynomial-size stateless insertional bit sampler.

The sampler runs in three phases determined solely by the current string length: first, it appends $t^2$ uniform bits $X$ partitioned into $t$ groups of $t$ bits whose parities define a $t$-bit seed $s$; second, it repeatedly reads $X$ from the first $t^2$ positions, recomputes $s$, and appends each bit of $G(s)$; third, for each $X_i$, it samples fresh uniform bits $b,r$ and inserts $b$ immediately before $X_i$ if $r=0$ or after $X_i$ if $r=1$, turning $X$ into $t^2$ pairs $Z = Z_1 \| \cdots \| Z_{t^2}$. Whenever a pair $Z_i$ is unequal (`01` or `10`), the original bit $X_i$ remains uniform given $Z_i$. Except with probability at most $t 2^{-t}$, every group contains an unequal pair, making $s$ statistically independent and uniform given $Z$, so $Z \| G(s)$ is computationally indistinguishable from $U_{4t^2}$.

**5. Ramp Secret-Sharing Separation & Cryptographic Consequences: Charting the Three-Tier Hierarchy**

First, for any polynomial-secure one-way function $f$, Proposition 7.1 separates insertional from left-to-right sampling via $(f(X), X)$: an insertional sampler generates $X$ first and inserts $f(X)$ in front, whereas any low-KL left-to-right sampler yields an inverter for $f$. To show that stateless insertional sampling still falls short of general polynomial-time sampling, Theorem 7.2 assumes a $2^{\gamma \lambda^\alpha}$-secure one-way function ($1/2 < \alpha < 1$) and defines a distribution over $2t$ tokens of length $\ell = 2t + \lceil \log(2t) \rceil$ using polynomials over $\mathbb{F}_q$ ($q=2^t$): each token is $(i, P_{X,R}(\beta_i), Q_Y(\beta_i))$ where $P_{X,R}$ is a ramp secret-sharing of $X$ and $Q_Y$ has degree $<t$ encoding $Y = f_{t^2}(X)$. Any $t$ tokens are independent of $X$ yet fix $Y$, while all $2t$ tokens recover $X$ by interpolation; thus a $2^{ct}$-size stateless insertional sampler with low KL lets an inverter guess a $t$-subset of tags, forge the midpoint canvas $W_t$ from $Y$ alone, and run the sampler's second half to invert $f$.

Finally, combining state elimination (Theorem 4.3) with the stateless lower bound (Theorem 3.3) yields Corollary 8.1: distributions with a noticeable next-block pseudoentropy gap cannot be sampled with negligible KL error by polynomial-size sequential samplers with $O(\log n)$ private state. This immediately rules out sampling PRGs in any fixed order (Corollary 8.2), fresh IND-CPA public-key ciphertexts (Corollary 8.3), and public-key steganographic encodings without pre-shared secrets (Corollary 8.4).

## Key Experimental Results

### Main Results
This is a purely theoretical work with no empirical model training; the table below summarizes the main theorems, complexity bounds, and cryptographic assumptions established in the paper.

| Result | Sampler Model | Core Statement / Bound | Assumption |
|---|---|---|---|
| Theorem 3.3 | Stateless sequential | Small next-block pseudoentropy gap $\iff$ poly-size low-KL stateless sequential sampler | Unconditional (nonuniform circuits) |
| Theorem 4.3 | $k$-bit stateful sequential | Stateless KL $\le \delta$ simulation with size $O\!\left(\frac{n^3 |\mathcal{X}| 2^k}{\delta}[B + \log^3(\cdot)]\right)$ | Unconditional (Prop. 4.4: $\Omega(2^k)$ sample lower bound) |
| Theorem 5.6 | Stateless insertional | Small insertional pseudoentropy gap $\iff$ poly-size low-KL stateless insertional sampler | Unconditional (nonuniform circuits) |
| Theorem 6.1 | Stateless insertional | Exists PRG $H:\{0,1\}^{3t^2}\to\{0,1\}^{4t^2}$ with exact poly-size stateless insertional bit sampler | Poly-secure PRG / OWF |
| Proposition 7.1 | Insertional vs. left-to-right | $(f(X),X)$ is exact insertional; any poly-size stateless sequential sampler has KL $> \log n$ | Poly-secure OWF |
| Theorem 7.2 | General vs. insertional | Poly-time samplable distribution where any $2^{ct}$-size stateless insertional sampler has KL $\ge \gamma t^{2\alpha}-2t$ | $2^{\gamma\lambda^\alpha}$-secure OWF ($1/2<\alpha<1$) |

### Ablation Study
The table below contrasts the four sampling regimes across state/order constraints, pseudoentropy characterizations, and cryptographic capabilities.

| Sampling Paradigm | State & Order Constraint | Pseudoentropy Characterization | Samples $(f(X),X)$ | Samples PRG | Public-Key Enc. / Steg. |
|---|---|---|---|---|---|
| Stateless sequential | $k=0$, fixed left-to-right (or any fixed order) | Next-block pseudoentropy gap | No (left-to-right KL $> \log n$) | No (any fixed order) | No |
| Small-state sequential | $k=O(\log n)$, fixed order | Reduces to next-block pseudoentropy gap | No (left-to-right) | No (Corollary 8.2) | No (Corollaries 8.3–8.4) |
| Stateless insertional | $k=0$, dynamic write position | Insertional pseudoentropy gap | Yes (exact) | Yes (Theorem 6.1) | Not ruled out (strictly stronger) |
| General randomized | Unrestricted internal state & order | Ordinary pseudoentropy gap | Yes | Yes | Yes |

### Key Findings
- **Logarithmic private state adds no asymptotic polynomial-time power**: For polynomial-size alphabets, $k = O(\log n)$ private state can be compiled away with polynomial circuit overhead, extending fixed-order sampling obstructions directly to small-state autoregressive models.
- **Dynamic insertion strictly beats every fixed ordering**: Unlike $(f(X),X)$, which can be sampled right-to-left, the insertionally samplable PRG (Theorem 6.1) combined with Corollary 8.2 proves that insertion-based generation surpasses sequential generation under *any* fixed permutation of output positions.
- **Strict pseudoentropy hierarchy**: Combining the sampler separations with Theorems 3.3 and 5.6 yields strict separations among ordinary, insertional, and next-block pseudoentropy gaps (Corollaries 7.3–7.4).

## Highlights & Insights
- **Post-hoc seed erasure via stochastic insertion**: Theorem 6.1's PRG construction first emits the seed-generating bits in the open, uses them to compute $G(s)$, and then obscures them by randomly inserting fresh bits beside each original bit—demonstrating unexpected cryptographic power without private memory.
- **Batched Laplace state elimination via sorting networks**: Using Batcher sorting networks to cut $m$-fold Laplace resampling from $\tilde{O}(m^2)$ to $\tilde{O}(m)$ while bounding conditional error via joint estimation and the KL chain rule is a clean, reusable technique for simulating low-state Markov processes.
- **Architectural limits as built-in AI safety guarantees**: Corollary 8.4 links bounded private state directly to the impossibility of public-key steganography without pre-shared secrets, framing restricted autoregressive state as a formal defense against covert coordination among untrusted agents.

## Limitations & Future Work
- **Large alphabet and subexponential assumption in the general-vs.-insertional separation**: Theorem 7.2 requires token bit-length $\ell = 2t + \lceil \log(2t) \rceil$ growing linearly with sequence length and subexponentially secure OWFs; whether a binary-alphabet separation holds under standard polynomial OWFs remains open.
- **Black-box sample lower bound vs. circuit lower bound**: Proposition 4.4 proves an $\Omega(2^k)$ sample complexity lower bound for black-box state distribution estimation rather than a matching non-black-box circuit-size lower bound, and real-world LLM deployments with persistent external memory or large scratchpads can exceed $O(\log n)$ private state.
- **Beyond insertion-only editing**: Extending this pseudoentropy framework to masked diffusion models and editing-based generators that allow deletions or substitutions (which also lie outside monotone compression) is a natural next step.

## Related Work & Insights
- **vs Vadhan & Zheng (2012) / Agrawal et al. (2019)**: Prior work established the conditional pseudoentropy duality and informally noted its link to stateless fixed-order sampling; this paper provides quantitative finite-parameter proofs and extends the duality to both stateful sequential and stateless insertional samplers.
- **vs Lin et al. (2021) / Mazor, Morgan & Pass (2026)**: Those works require efficiently evaluable next-token probabilities (equivalently, monotone prefix-free compression); this paper relaxes the model to arbitrary randomized next-token circuits without probability evaluation, capturing a broader class of distributions including insertional generation.
- **vs Stern et al. (2019) / Kim et al. (2025) / Yang et al. (2026)**: Prior studies examined insertion models empirically or compared generation orders under postprocessing/masked diffusion; this paper gives a direct, postprocessing-free complexity separation showing insertion is strictly more expressive than any fixed order.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Extends pseudoentropy duality to stateful and insertional samplers and delivers a surprising stateless insertionally samplable PRG.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Purely theoretical with no empirical benchmarks, though the theorem suite, bounds, and cryptographic corollaries are thorough and self-contained.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear definitions, cohesive proof structure, and explicit discussion of assumptions and open questions.
- Value: ⭐⭐⭐⭐⭐ Establishes rigorous theoretical foundations for autoregressive expressivity limits, insertion-based architectures, and covert-channel AI safety.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Mistake-Bounded Language Generation](mistake-bounded_language_generation.md)
- [\[ICLR 2027\] Compositional Generalization in Autoregressive Models via Logit Composition](compositional_generalization_in_autoregressive_models_via_logit_composition.md)
- [\[ICLR 2027\] Martingalized U-statistics-based sequential inference: a blessing of degeneracy](martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy.md)
- [\[ICLR 2027\] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections](tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in.md)
- [\[NeurIPS 2026\] Contrastive Identification and Generation in the Limit](../../NeurIPS2026/learning_theory/contrastive_identification_and_generation_in_the_limit.md)

</div>

<!-- RELATED:END -->

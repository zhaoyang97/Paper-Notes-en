---
title: >-
  [Paper Note] Mistake-Bounded Language Generation
description: >-
  [ICLR 2027][Learning Theory][Language Generation in the Limit] Introduces mistake-bounded language generation via a reduction to Learning from Correct Demonstrations, achieving simultaneous O(log|L|) mistakes and Cdim(L) last-mistake time for finite classes, proving a sharp log-vs-linear trade-off for countably infinite classes, and extending mistake bounds to noisy adversaries.
tags:
  - ICLR 2027
  - Learning Theory
  - Language Generation in the Limit
  - Mistake Bounds
  - Online Learning
  - Multiplicative Weights
  - Noisy Adversaries
date: 2026-12-19
content_hash: b39319c67ef2a593
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/mistake-bounded_language_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/mistake-bounded_language_generation/) for clean math rendering, diagrams, and cross-venue search.

# Mistake-Bounded Language Generation

**Conference**: ICLR 2027  
**arXiv**: [2605.10809](https://arxiv.org/abs/2605.10809)  
**OpenReview**: [https://openreview.net/forum?id=LFdwaKqxJL](https://openreview.net/forum?id=LFdwaKqxJL)  
**Area**: Learning Theory  
**Keywords**: Language Generation in the Limit, Mistake Bounds, Online Learning, Multiplicative Weights, Noise-Robust Generation  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/mistake-bounded_language_generation/](https://en.papernotes.org/ICLR2027/learning_theory/mistake-bounded_language_generation/)  

## TL;DR
This paper shifts the success metric of language generation in the limit from time-of-last-mistake to cumulative total mistakes, establishes a formal reduction to Learning from Correct Demonstrations (LfD) with prior-weighted multiplicative updates, achieves simultaneous optimal $\lfloor\log_2|\mathcal{L}|\rfloor$ mistakes and $\mathsf{Cdim}(\mathcal{L})$ last-mistake time for finite classes, proves a fundamental trade-off between $O(\log i)$ mistakes and prior convergence guarantees for countably infinite classes, and extends mistake bounds to noisy adversaries.

## Background & Motivation
The empirical success of large language models (LLMs) has renewed theoretical interest in formal models of language generation. Starting with Kleinberg and Mullainathan (2024), who introduced language generation in the limit, subsequent work by Li et al. (2024) and Charikar and Pabbaraju (2024) refined the landscape into three increasingly strong regimes: generation in the limit, non-uniform generation, and uniform generation. In this online game, at each round the generator outputs a previously unseen element $\hat{x}_t$ and the adversary reveals a new element $x_t$ from an unknown target language $L^* \in \mathcal{L}$. Across all three regimes, prior work measures success solely by the time-of-last-mistake—the timestep after which the generator outputs only valid elements from $L^*$.

Relying exclusively on time-of-last-mistake ignores the cumulative cost of errors incurred before convergence. A generator that hallucinates invalid outputs for a million steps and one that generates validly for a million steps except for a single error share the exact same last-mistake time, despite vastly different practical utility. A simple two-language example (Example 1, where $|L_1 \cap L_2| = n$) shows the gap can be arbitrarily large: an adversary can enumerate all $n$ shared elements first and force the last-mistake time to be at least $n+1$, whereas a generator that outputs from $L_1 \cap L_2$ while unseen shared elements remain makes at most $1$ mistake in total. This separation raises two fundamental questions: can generators achieve total mistake bounds dramatically smaller than the trivial last-mistake-time upper bound, and does minimizing total mistakes require sacrificing optimal last-mistake-time guarantees?

To answer both questions, the authors introduce the framework of Mistake-Bounded Language Generation. **Core idea: formally reduce online language generation to Learning from Correct Demonstrations (LfD) (Joshi et al., 2025) and extend multiplicative weights updates with a summable prior and growth function, achieving simultaneous mistake and convergence optimality for finite classes, exposing an unavoidable log-versus-linear trade-off for countably infinite classes, and handling noisy adversaries via soft weight updates.**

## Method

### Overall Architecture
The paper builds a unified mistake-bounded generation framework (Algorithm 1) that casts language generation as weighted majority voting inside a context-dependent demonstration learning game. At each round $t$, the generator tracks an active prefix of the first $f(t)$ languages with non-negative weights and outputs an unseen element $\hat{x}_t$ that maximizes the total weight of active languages containing it. After observing the adversary's new element $x_t$, the algorithm updates weights according to consistency and correctness—zeroing out (noiseless) or downweighting (noisy) languages inconsistent with $x_t$, while doubling (or upweighting) languages consistent with $x_t$ on which the generator erred—so that languages accumulating errors receive higher priority in subsequent rounds.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Language stream & history<br/>x_1,...,x_{t-1}"] --> B["Reduction to LfD<br/>Encode history as context; unseen valid elements get reward 1"]
    B --> C["Prior Weights & Growth Function<br/>Activate first f(t) languages with prior w_0(i)"]
    C --> D["Weighted-Vote Output<br/>Pick unseen element maximizing active weight sum"]
    D --> E["Observe adversary's x_t"]
    E -->|Noiseless setting| F["Finite Dual Optimality / Infinite Log Bound<br/>Zero inconsistent; double consistent with mistake"]
    E -->|Noisy adversary| G["Soft Weight Updates for Noise Robustness<br/>Reweight via 1+gamma and 1-gamma factors"]
    F --> H["Proceed to round t+1"]
    G --> H
```

### Key Designs

**1. Reduction to LfD: Building a mistake-bound toolkit without explicit error feedback**

Unlike online classification (e.g., Littlestone mistake bounds), a language generator never receives direct feedback on whether its own output $\hat{x}_t$ belongs to $L^*$; it only observes the adversary's valid example $x_t$. A naive single-context reduction to Learning from Correct Demonstrations fails because a learner could repeatedly echo the adversary's first example and collect full reward, violating the requirement to generate unseen elements.

To resolve this, Lemma B.2 constructs a history-indexed context space $\mathcal{X}$ containing a distinct context $x_s$ for every finite prefix $s = u_{1:t-1}$ revealed so far, sets the action space to the universe $\mathcal{U}$, and maps each language $L_i$ to a binary reward function $r_i(x_s, y) = \mathbf{1}[y \in L_i \setminus s]$. Under this mapping, only novel elements belonging to $L_i$ achieve reward $1$, and the adversary's noise count matches the demonstrator's suboptimality identically. This reduction directly imports Joshi et al.'s (2025) finite-class multiplicative weights bound of $\log_2 |\mathcal{L}|$ into language generation.

**2. Prior Weights & Growth Function: Extending multiplicative updates to countably infinite streams**

The original LfD algorithm assumes a finite reward class with uniform initial weights, which breaks down for non-uniform generation over a countably infinite stream $\mathcal{L} = \{L_1, L_2, \dots\}$. Algorithm 1 overcomes this via two ingredients: a summable prior $w_0 : \mathbb{N} \to \mathbb{R}_{\ge 0}$ satisfying $\sum_{i=1}^\infty w_0(i) \le W < \infty$, and a non-decreasing growth function $f : \mathbb{N} \to \mathbb{N}$ that restricts active consideration at round $t$ to the first $f(t)$ languages.

At step $t$, the generator outputs $\hat{x}_t = \arg\max_{x \in \mathcal{X} \setminus x_{1:t-1}} \sum_{i=1}^{f(t)} w_{t-1}(i)\mathbf{1}[x \in L_i]$. Upon observing $x_t$, any language with $x_t \notin L_i$ has its weight set to $0$; any consistent language ($x_t \in L_i$) keeps its weight if $\hat{x}_t \in L_i$, and doubles to $2w_{t-1}(i)$ if $\hat{x}_t \notin L_i$. By a potential argument (Lemma A.1), because $\hat{x}_t$ maximizes active weight over $\mathcal{X} \setminus x_{1:t-1}$ and $x_t$ lies in that same set, the active weight sum never grows during an update, keeping total weight globally bounded by $W$. Meanwhile, every mistake on $L_i$ after its activation step $f^{-1}(i)+1$ doubles $w_t(i)$, so at most $\lfloor\log_2(W/w_0(i))\rfloor$ post-activation mistakes can occur. Combined with at most $f^{-1}(i)$ pre-activation mistakes, Theorem 4.1 yields:

$$
M(\mathcal{G}, L_i) \le f^{-1}(i) + \lfloor \log_2 (W / w_0(i)) \rfloor
$$

Instantiating $w_0(i) = 1/i^2$ (giving $W = \pi^2/6$) and $f(t) = 2^t$ (giving $f^{-1}(i) \le \lfloor\log_2 i\rfloor$) immediately produces a non-uniform mistake bound of $M_{\mathrm{non\text{-}unif}}(\mathcal{G}, i) \le 3\log_2 i + \log_2(\pi^2/6) = O(\log_2 i)$ (Theorem 6.1). As a byproduct, this also establishes the first LfD mistake bounds for infinite streams of reward functions.

**3. Finite Dual Optimality & Infinite Log-vs-Linear Trade-off: Reconciling mistakes with convergence time**

For a finite class $|\mathcal{L}| = N$, setting uniform weights $w_0(i) = 1$ and $f(t) = N$ achieves at most $\lfloor\log_2 N\rfloor$ mistakes—which Lemma 5.3 proves tight among cardinality-only bounds via a Littlestone-tree construction over binary-prefix languages. Crucially, the exact same algorithm coincides with Li et al.'s (2024) uniform generation algorithm (Algorithm 2) at every critical step: whenever the intersection of all consistent languages contains an unseen element, all consistent languages have strictly positive weight while inconsistent ones have zero weight, so any unseen element in the intersection uniquely achieves the maximum possible weight sum. Consequently, a single algorithm simultaneously attains optimal last-mistake time $\mathsf{Cdim}(\mathcal{L})$ and mistake bound $\min\{\lfloor\log_2 |\mathcal{L}|\rfloor, \mathsf{Cdim}(\mathcal{L})\}$ (Theorem 5.1).

In the countably infinite setting, however, this dual optimality collapses. The authors first analyze Modified-Greedy (Algorithm 3), a slight refinement of Charikar and Pabbaraju's (2024) greedy non-uniform generator that initializes the candidate pool to $\mathcal{X} \setminus x_{1:t-1}$, proving it preserves the last-mistake-time guarantee $\max\{i-1, m(L_i)+1\}$ while bounding total mistakes by $\min\{2(i-1), \max\{i-1, m(L_i)+1\}\}$ (Lemma 6.2)—linear rather than logarithmic in $i$. Theorem 6.4 then proves this gap is unavoidable: by constructing a stream $L_i = \{(i,j): j\in\mathbb{N}\} \cup \bigcup_{k=1}^{i-1}\{(k,j): j\in[n^k]\}$ with rapidly growing nested finite prefixes, any algorithm guaranteeing last-mistake time $t(L_i) \le O(\max\{i, m(L_i)\})$ for all $i$ is forced to play inside $L_{i-1}$ at every prefix boundary to avoid violating $L_{i-1}$'s convergence bound, thereby accumulating at least $i-1$ mistakes whenever the true target is $L_i$.

**4. Soft Weight Updates for Noise Robustness: Handling imperfect adversaries**

Hard zeroing of inconsistent languages fails when an adversary can inject noisy elements outside $L^*$. Algorithm 4 replaces hard zeroing and doubling with soft multiplicative updates parameterized by $\gamma \in (0, 3/4]$:

$$
w_t(i) \leftarrow w_{t-1}(i)\,(1+\gamma)^{\lambda_i(x_t, \hat{y}_t)}\,(1-\gamma)^{\lambda_i(x_t, y_t)}
$$

where $\lambda_i(x, y) = \sup_{y'} r_i(x, y') - r_i(x, y) \in [0, 1]$ is the per-step regret. In language generation, an adversarial noise step on $L_i$ downweights $w_t(i)$ by $(1-\gamma)$ instead of eliminating $L_i$, while a generator mistake upweights it by $(1+\gamma)$. Using $(1\pm\gamma)^u \le 1\pm\gamma u$, the potential lemma (Lemma B.6) still caps total weight at $W$. Through the LfD reduction, this yields $M_L(\hat{x}_{1:t}) \le (1+2\gamma)M_L(x_{1:t}) + \log_2|\mathcal{L}|/\gamma$ for finite classes (Lemma 7.1) and a non-uniform noise-dependent mistake bound scaling with $(1+2\gamma)$ times the adversary's noise plus $(1+2/\gamma)\log_2 i$ for countably infinite streams (Lemma 7.2). In both settings, any finite amount of adversarial noise guarantees finitely many generator mistakes.

### A Worked Example
Consider Example 1 from the paper, where $\mathcal{L} = \{L_1, L_2\}$ consists of two infinite languages sharing a finite intersection $|L_1 \cap L_2| = n$ (e.g., $n = 10^6$), so $\mathsf{Cdim}(\mathcal{L}) = n$.

During the first $n$ timesteps, the adversary enumerates all elements of $L_1 \cap L_2$. Algorithm 1 initializes $w_0(1) = w_0(2) = 1$. As long as unseen elements remain in $L_1 \cap L_2$, every such element achieves a weight sum of $2$, whereas any element outside the intersection has weight sum at most $1$; hence the generator deterministically outputs from $L_1 \cap L_2$ and makes $0$ mistakes across the first $n$ steps. At step $t = n+1$, the intersection is exhausted and the maximum achievable weight sum drops to $1$, forcing the generator to pick an element from either $L_1 \setminus L_2$ or $L_2 \setminus L_1$. Even if the adversary immediately selects the opposite language as $L^*$, the generator incurs only that single mistake at $t = n+1$, zeros out the inconsistent language's weight, and generates exclusively from $L^*$ from $t = n+2$ onward. Thus the last-mistake time is $n+1$, while total mistakes remain strictly bounded by $\lfloor\log_2 2\rfloor = 1$.

## Key Experimental Results
This is a purely theoretical learning-theory paper with no empirical dataset experiments; its main results are formal upper and lower bounds across finite, countably infinite, and noisy generation regimes.

### Main Results
The table below summarizes the paper's core theoretical guarantees alongside prior baselines:

| Setting & Algorithm | Target Parameter | Total Mistake Bound | Last-Mistake Time | Note / Tightness |
|---|---|---|---|---|
| Finite: Li et al. (2024) Algorithm 2 | $|\mathcal{L}| = N$ | No separate bound (trivial $\mathsf{Cdim}(\mathcal{L})$) | $\mathsf{Cdim}(\mathcal{L})$ | Time-optimal, does not minimize cumulative errors |
| Finite: Ours Algorithm 1 ($w_0=1, f=N$) | $|\mathcal{L}| = N$ | $\min\{\lfloor\log_2 N\rfloor, \mathsf{Cdim}(\mathcal{L})\}$ | $\mathsf{Cdim}(\mathcal{L})$ | **Dual-optimal**; Lemma 5.3 proves $\lfloor\log_2 N\rfloor$ tight in $N$ |
| Infinite: Ours Algorithm 1 ($w_0=1/i^2, f=2^t$) | $i$-th language $L_i$ | $3\log_2 i + \log_2(\pi^2/6) = O(\log_2 i)$ | No $O(\max\{i, m(L_i)\})$ bound | Prioritizes mistake minimization over early convergence |
| Infinite: Ours Modified-Greedy (Algorithm 3) | $i$-th language $L_i$ | $\min\{2(i-1), \max\{i-1, m(L_i)+1\}\}$ | $\max\{i-1, m(L_i)+1\}$ | Matches Charikar & Pabbaraju (2024) convergence time |
| Infinite Lower Bound: Ours Theorem 6.4 | $i$-th language $L_i$ ($i \ge 2$) | $\ge i-1$ (for any fast-converging generator) | Assumes $t(L_i) \le O(\max\{i, m(L_i)\})$ | Proves $O(\log i)$ mistakes and fast convergence are **incompatible** |
| Finite Noisy: Ours Lemma 7.1 | Noise $M_L(x_{1:t})$, $\gamma \in (0, 3/4]$ | $(1+2\gamma)M_L(x_{1:t}) + \frac{\log_2|\mathcal{L}|}{\gamma}$ | Open problem | Gives $2(M + \log_2|\mathcal{L}|)$ at $\gamma = 1/2$ |
| Infinite Noisy: Ours Lemma 7.2 | $i$-th language, $\gamma \in (0, 3/4]$ | $(1+2\gamma)\sum_{t=\lfloor\log_2 i\rfloor}^T \mathbf{1}[x_t \notin L_i] + (1+2/\gamma)\log_2 i$ | Open problem | Guarantees finite mistakes under any finite noise |

### Ablation Study
The table below compares instantiations of the general framework (Algorithms 1 and 4) across choices of prior $w_0(i)$, growth function $f(t)$, and update rule:

| Config | Prior $w_0(i)$ | Growth Function $f(t)$ | Update Rule | Resulting Bound & Role |
|---|---|---|---|---|
| Finite noiseless | $1$ ($W=N$) | $f(t)=N$ ($f^{-1}(i)=0$) | Hard zero / double ($\gamma=1$) | $\min\{\lfloor\log_2 N\rfloor, \mathsf{Cdim}(\mathcal{L})\}$ mistakes and $\mathsf{Cdim}(\mathcal{L})$ last-mistake time |
| Infinite noiseless | $1/i^2$ ($W=\pi^2/6$) | $f(t)=2^t$ ($f^{-1}(i)\le\lfloor\log_2 i\rfloor$) | Hard zero / double ($\gamma=1$) | $3\log_2 i + \log_2(\pi^2/6)$ mistakes; balances activation delay $f^{-1}(i)$ and weight-doubling term |
| Finite noisy | $1$ | $f(t)=N$ | $(1+\gamma)^{\lambda(\hat{y})}(1-\gamma)^{\lambda(y)}$ | $(1+2\gamma)M + \frac{\log_2 N}{\gamma}$; $\gamma$ trades off noise multiplier vs. cardinality term |
| Infinite noisy | $1/i^2$ | $f(t)=2^t$ | $(1+\gamma)^{\lambda(\hat{y})}(1-\gamma)^{\lambda(y)}$ | $(1+2\gamma)M_{[\lfloor\log_2 i\rfloor:T]} + (1+2/\gamma)\log_2 i$; smaller $\gamma$ lowers noise slope at higher constant cost |
| Greedy baseline (Algorithm 3) | Stream order priority | $f(t)=t$ | Intersect earliest consistent languages | Guarantees $\max\{i-1, m(L_i)+1\}$ convergence time, but degrades mistakes to linear $2(i-1)$ |

### Key Findings
- **Sharp finite-vs-infinite dichotomy**: In finite classes, weighted-vote maximization automatically picks from the common intersection of all consistent languages whenever one exists, aligning mistake minimization with optimal convergence time. In countably infinite classes, achieving $O(\log i)$ mistakes forces the learner to prioritize later languages that accumulate errors, which unavoidably delays convergence on earlier languages.
- **Synergy between prior decay and growth rate**: Theorem 4.1 decomposes the infinite-stream mistake bound into activation delay $f^{-1}(i)$ plus doubling budget $\log_2(W/w_0(i))$; pairing exponential growth $f(t)=2^t$ with an inverse-square prior $w_0(i)=1/i^2$ balances both terms cleanly at $O(\log_2 i)$.
- **Boundary under vanishing noise**: Soft updates guarantee finitely many mistakes whenever total adversarial noise is finite, but under infinite vanishing ($o(1)$) contamination they only guarantee a mistake rate no worse than the adversary's, stopping short of Mehrotra et al.'s (2025) finite-mistake guarantee via last-mistake time.

## Highlights & Insights
- **Clean cross-framework reduction**: Encoding the "must output an unseen element" constraint into history-indexed LfD contexts $x_{u_{1:t-1}}$ transfers multiplicative-weights potential analysis directly to feedback-free language generation, while simultaneously extending LfD itself to infinite reward streams.
- **Zero-overhead dual optimality for finite classes**: Rather than stitching two separate procedures together, Algorithm 1's argmax rule naturally satisfies the critical intersection property of Algorithm 2, yielding both $\lfloor\log_2|\mathcal{L}|\rfloor$ mistakes and $\mathsf{Cdim}(\mathcal{L})$ last-mistake time from a single update rule.
- **Illuminating lower-bound construction**: Theorem 6.4's nested exponentially growing prefixes cleanly isolate the structural tension between early-language convergence and late-language mistake accumulation, offering a reusable template for proving multi-objective trade-offs in non-uniform online learning.

## Limitations & Future Work
- **Cardinality-dependent finite bounds**: The finite-class bound $\lfloor\log_2|\mathcal{L}|\rfloor$ depends only on class size and can be loose for structured large classes; finding a Littlestone-like combinatorial dimension $d(\mathcal{L})$ that tightly characterizes per-class optimal mistake bounds remains open (Section 8).
- **Uncharacterized Pareto frontier**: Theorem 6.4 rules out simultaneously achieving $O(\log i)$ mistakes and $O(\max\{i, m(L_i)\})$ last-mistake time, but the full Pareto frontier trading off intermediate mistake bounds against convergence times is left open.
- **Noisy convergence and computational efficiency**: Whether noisy mistake bounds (Lemmas 7.1 and 7.2) can be paired with noisy last-mistake-time guarantees (Raman & Raman, 2025; Mehrotra et al., 2025), how to guarantee finitely many mistakes under $o(1)$ vanishing noise, and how to replace the information-theoretic $\arg\max$ over an infinite universe $\mathcal{X}$ with computationally efficient algorithms all remain open directions.

## Related Work & Insights
- **vs Kleinberg & Mullainathan (2024) & Li et al. (2024)**: Those foundational works introduced generation in the limit, uniform/non-uniform generation, and characterized finite-class last-mistake time via $\mathsf{Cdim}(\mathcal{L})$; this paper adds cumulative mistake bounds and shows finite classes need not sacrifice $\mathsf{Cdim}(\mathcal{L})$ to achieve $\lfloor\log_2|\mathcal{L}|\rfloor$ mistakes.
- **vs Charikar & Pabbaraju (2024)**: Their greedy algorithm achieves $O(\max\{i, m(L_i)\})$ last-mistake time for infinite streams; this paper shows its modified version incurs at most $2(i-1)$ mistakes and proves no algorithm matching that convergence time can beat $\Omega(i)$ mistakes, placing it on the opposite end of a fundamental trade-off from Algorithm 1's $O(\log i)$ mistake bound.
- **vs Joshi et al. (2025)**: Their LfD framework provided multiplicative-weights mistake bounds only for finite reward classes; this paper reduces language generation to LfD and extends LfD to countably infinite reward streams under both optimal and suboptimal demonstrators.
- **vs Raman & Raman (2025) & Mehrotra et al. (2025)**: Prior noisy-generation works bounded last-mistake time under finite or vanishing noise; this paper complements them with explicit noise-scaled mistake bounds, though it does not yet guarantee finitely many mistakes under infinite $o(1)$ noise.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces mistake-bounded language generation, connects it rigorously to LfD, and uncovers a striking contrast between finite dual optimality and infinite trade-offs.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ As a pure theory paper, it delivers complete, tight proofs across finite, infinite, and noisy regimes; a per-class combinatorial dimension or full Pareto frontier would make it even stronger.
- Writing Quality: ⭐⭐⭐⭐⭐ Motivated by a crisp opening counterexample, structured cleanly from general recipe to trade-offs and noise, with clear separation between main-text intuition and appendix proofs.
- Value: ⭐⭐⭐⭐⭐ Establishes cumulative error (analogous to total hallucinations) as a first-class theoretical metric for language generation and frames three concrete open problems for follow-up research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Limitations on Autoregressive Token Generation via Sequential Sampling](limitations_on_autoregressive_token_generation_via_sequential_sampling.md)
- [\[ICLR 2027\] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections](tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in.md)
- [\[ICLR 2027\] Parallelism, critical windows, and separations among diffusion language models](parallelism_critical_windows_and_separations_among_diffusion_language_models.md)
- [\[ICLR 2026\] Tokenisation over Bounded Alphabets is Hard](../../ICLR2026/learning_theory/tokenisation_over_bounded_alphabets_is_hard.md)
- [\[NeurIPS 2026\] Contrastive Identification and Generation in the Limit](../../NeurIPS2026/learning_theory/contrastive_identification_and_generation_in_the_limit.md)

</div>

<!-- RELATED:END -->

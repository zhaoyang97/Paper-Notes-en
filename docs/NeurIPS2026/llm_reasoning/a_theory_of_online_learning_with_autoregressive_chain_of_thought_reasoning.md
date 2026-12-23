---
date: 2026-10-28
content_hash: d94b8652ef532457
description: '[NeurIPS 2026][Reasoning][Online Learning] This paper develops the theoretical
  foundations of online learning with autoregressive chain-of-thought reasoning, establishing
  an exact taxonomy of end-to-end mistake bound growth from constant to logarithmic
  $\Theta(L(F)\log M)$ in generation horizon $M$, while proving that full chain-of-thought
  feedback completely eliminates any dependence on $M$.'
tags:
- NeurIPS 2026
- Reasoning
- Online Learning
- Chain-of-Thought Reasoning
- Autoregressive Generation
- Littlestone Dimension
- Mistake Bounds
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/a_theory_of_online_learning_with_autoregressive_chain_of_thought_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/a_theory_of_online_learning_with_autoregressive_chain_of_thought_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# A Theory of Online Learning with Autoregressive Chain-of-Thought Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06819](https://arxiv.org/abs/2605.06819)  
**OpenReview**: [https://openreview.net/forum?id=CfGmJlnoFa](https://openreview.net/forum?id=CfGmJlnoFa)  
**Area**: Reasoning  
**Keywords**: Online Learning, Chain-of-Thought Reasoning, Autoregressive Generation, Littlestone Dimension, Mistake Bounds  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/a_theory_of_online_learning_with_autoregressive_chain_of_thought_reasoning/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/a_theory_of_online_learning_with_autoregressive_chain_of_thought_reasoning/)  

## TL;DR
This paper develops the theoretical foundations of online learning with autoregressive chain-of-thought reasoning, establishing an exact taxonomy of end-to-end mistake bound growth from constant to logarithmic $\Theta(L(F)\log M)$ in generation horizon $M$, while proving that full chain-of-thought feedback completely eliminates any dependence on $M$.

## Background & Motivation
Modern large language models are fundamentally autoregressive systems that generate responses token by token. In interactive and sequential deployment regimes, learning is not simply a static, batch process; learners continuously observe a stream of prompts, receive feedback, adapt their internal parameters, and are subsequently evaluated on future interactions. This interactive setup is naturally formalized by online learning. Concurrently, supervision signals vary dramatically in granularity: in the End-to-End (e2e) regime, the learner only observes the final answer after $M$ autoregressive steps, while in the Chain-of-Thought (CoT) regime, the learner is provided with the complete multi-step generation trajectory.

This setting creates a fundamental theoretical challenge: how does the worst-case mistake bound for learning the induced input-output map scale with the generation horizon $M$, and to what extent does intermediate chain-of-thought supervision reduce this sample/mistake complexity? While recent work studied these questions within the distributional PAC framework, the online mistake-bound setting under adversarial prompt sequences remained uncharacterized. Online learnability is deeply governed by the Littlestone dimension $L(F)$, yet multi-step autoregressive composition severely reshapes the combinatorial structure of hypothesis classes, rendering traditional single-step analysis inapplicable.

The authors approach this problem by lifting the autoregressive process into the geometry of Littlestone decision trees and version space shrinkage. **The core idea is to prove that for any base class with finite Littlestone dimension $L(F)$, the end-to-end online mistake bound exhibits an unavoidable logarithmic ceiling $O(L(F)\log(ML(F)))$ while realizing a full spectrum of sub-logarithmic rates, whereas chain-of-thought supervision completely eliminates the dependence on the generation horizon $M$, ensuring the mistake bound never exceeds $L(F)$.**

## Method

### Overall Architecture
The online autoregressive learning game runs between a deterministic learner $\text{Lrn}$ and an adversary $\text{Adv}$ over $T$ rounds. A base next-token generator is a function $f: \Sigma^\star \to \Sigma$ (focusing on the binary alphabet $\Sigma = \{0,1\}$). The apply-and-append operator is defined as $\bar{f}(x) = x \circ f(x)$. Iterating $\bar{f}$ for $M$ steps produces the $M$-step trajectory $f^{\text{CoT}-M}(x)$ and the final end-to-end token $f^{\text{e2e}-M}(x) = f^{\text{CoT}-M}(x)[-1]$. At each round $t$, $\text{Adv}$ supplies an instance $x_t \in \Sigma^\star$, $\text{Lrn}$ predicts a label $\hat{y}_t \in \{0,1\}$, and $\text{Adv}$ reveals either only $f_\star^{\text{e2e}-M}(x_t)$ (in the e2e model) or the full trajectory $f_\star^{\text{CoT}-M}(x_t)$ (in the CoT model).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input instance x_t & Target generator f*"] --> B["Chain-of-Thought Generation Tree Search<br/>Maximize branch Littlestone dimension in CoT-SOA"]
    B -->|CoT full trajectory feedback| C["Version Space Dimension Contraction<br/>Single-step ambiguity resolution guarantees strictly decreasing L(V)"]
    A --> D["End-to-End Inflated Tree Analysis<br/>Expand decision tree to depth mM and apply tree-variant SSP lemma"]
    D -->|e2e final token feedback| E["Growth Rate Hierarchy & Randomized Class<br/>Attain arbitrary sub-log rates and matching logarithmic lower bound"]
    A --> F["Dual Latch Mechanism Design<br/>Lock prefix base output across two state bits for all future steps"]
    F -->|Linear threshold classifier analysis| G["Autoregressive Linear Class Unified Bound<br/>Eliminate multi-step dispersion and establish tight Theta(d^2) bound"]
```

### Key Designs

**1. Chain-of-Thought Generation Tree Search: Eliminating Horizon Dependence via Version Space Contraction**
In the CoT-supervision regime, the learner utilizes the exposed intermediate tokens to aggressively eliminate inconsistent generators. The learner maintains a version space $V_{t-1} \subseteq F$ of all base generators consistent with all past trajectory feedback. Upon receiving instance $x_t$, the learner constructs the depth-$M$ generation tree $T_M(x_t)$ and inspects the Littlestone dimension of the restricted version space $V_{t-1}|_{x_t \to b}$ for every candidate path $b \in B(T_M(x_t))$. The learner selects and predicts the path $b^\star$ that maximizes this dimension:
$$b^\star = \arg\max_{b \in B(T_M(x_t))} L(V_{t-1}|_{x_t \to b})$$
The core mechanism rests on a structural impossibility: there cannot exist two distinct computation paths $b_0, b_1$ that both retain the full Littlestone dimension $L(V_{t-1})$. If two such paths existed, one could shatter a perfect Littlestone tree of depth $L(V_{t-1}) + 1$ rooted at their first branching vertex, contradicting the optimality of $L(V_{t-1})$. Consequently, whenever the learner makes an error on either intermediate tokens or the final label, the updated version space strictly satisfies $L(V_t) \le L(V_{t-1}) - 1$. Telescoping over all mistake rounds guarantees that the total mistakes under CoT supervision cannot exceed $L(F)$, completely decoupling the online mistake bound from the generation horizon $M$.

**2. End-to-End Inflated Tree Analysis: Tree Inflation and Sauer-Shelah-Perles Combinatorial Bounds**
When feedback is restricted to the final token, intermediate reasoning steps are hidden from the learner, requiring direct online learning of the compound class $F^{\text{e2e}-M}$. To upper-bound $L(F^{\text{e2e}-M})$, the analysis takes an arbitrary Littlestone tree $T$ of depth $m$ shattered by $F^{\text{e2e}-M}$ and systematically inflates it. Specifically, each internal node and its outgoing edges are replaced by the full $M$-step generation tree $T_M(x)$, producing an inflated tree $T_F$ of total depth $mM$. Because $T$ is shattered, the base class $F$ must realize at least $2^m$ distinct computation branches in $T_F$:
$$2^m \le |B_F(T_F)|$$
At the same time, by the Sauer-Shelah-Perles (SSP) lemma generalized to tree topologies, the number of realizable branches in any depth-$mM$ tree for a class with Littlestone dimension $L(F)$ is strictly bounded:
$$|B_F(T_F)| \le \binom{mM}{\le L(F)} \le (mM)^{2L(F)}$$
Combining $2^m \le (mM)^{2L(F)}$ and solving for $m$ yields $L(F^{\text{e2e}-M}) = O(L(F)\log(ML(F)))$. This establishes an inescapable logarithmic ceiling: even without any trajectory visibility, the online mistake bound of autoregressive reasoning cannot grow faster than logarithmic in $M$.

**3. Growth Rate Hierarchy & Randomized Class: Sub-Logarithmic Realization and Logarithmic Lower Bound**
To examine whether this logarithmic upper bound is tight and what intermediate behaviors can arise, two foundational families of classes are constructed. First, for any well-behaved sub-logarithmic rate $r(M) \le \frac{1}{4}\log M$ satisfying non-decreasing and sub-additive properties (such as $\lceil\sqrt{\log M}\rceil$ or $\lceil\log\log M\rceil$), a base class $F$ is constructed by perturbing a baseline function $f$ at specific prefixes $0^s 1 0^k$. While $L(F) = 1$, the $M$-step autoregressive computation encodes a binary search over $2^{r(M)}$ possible addresses, forcing any online learner to make $\Theta(r(M))$ mistakes via Halving. Second, for the logarithmic limit, a randomized base class $F_{d,M}$ of size $M^{10d}$ is constructed with an extreme majority bias (majority label with probability $1 - 1/M$, minority label with $1/M$). While $L(F_{d,M}) = O(d)$, the composition of $M$ steps restores balance between majority and minority branches, enabling the class to shatter a set of size $\Omega(d\log M)$ in end-to-end output. Applying a coordinate-shifting gluing lemma uniformly across all horizons establishes $\text{VC}(F^{\text{e2e}-M}) = \Omega(L(F)\log M)$.

**4. Dual Latch Mechanism Design: State Freezing for Autoregressive Linear Classifiers**
For continuous geometric classes—specifically the class of autoregressive linear threshold classifiers $F_{d,\text{lin}}$ in $\mathbb{R}^d$ where decisions depend on the most recent $d$ tokens—the authors prove the Latch Lemma. By sacrificing only 2 dimensions (setting $m = d - 2$), a weight vector $w = (v, B, 2A)$ and bias $b = c - B$ are constructed. When provided with an instance ending in $z 1 0$ ($z \in \{0,1\}^m$), the first autoregressive step computes $f_{v,c}(z)$. If the result is 0, the state transitions into $p = q = 0$, where an offset ensures $U - B < 0$, forcing all subsequent $M$ steps to output 0. If the result is 1, the state transitions into $q = 1$, where the large coefficient $2A$ ensures $B - L + 2 > 0$, locking all subsequent steps to output 1. Because this latch mechanism drags the base prediction through all $M$ steps identically, CoT feedback provides no additional information over e2e feedback, establishing that the optimal mistake bound is $\Theta(d^2)$ under both feedback regimes.

### Loss & Training
In the agnostic online learning regime, where the data stream is not perfectly realizable by any function in $F$, performance is measured by the cumulative regret against the best fixed generator in hindsight:
$$\text{Reg}_T = \sum_{t=1}^T \mathbb{I}[\hat{y}_t \neq y_t] - \min_{f \in F} \sum_{t=1}^T \mathbb{I}[f^{\text{e2e}-M}(x_t) \neq y_t]$$
By applying the minimax regret characterization of Ben-David et al., the optimal agnostic regret bound for end-to-end learning is shown to be $O(\sqrt{T L(F) \log M})$ generally, achieving $\Theta(\sqrt{T \cdot r(M)})$ for well-behaved sub-logarithmic rates and $\Theta(\sqrt{T d \log M})$ for the logarithmic extreme.

Computationally, learning autoregressive linear thresholds without CoT supervision is computationally intractable under standard cryptographic assumptions (hardness of learning $\text{TC}^0$ circuits). In contrast, under CoT supervision, combining an online trajectory reduction with the classical Maass-Turán cutting-plane algorithm achieves a deterministic polynomial-time online learner with mistake bound $O(d^2 \log d)$.

## Key Experimental Results

### Main Results
Because this is a pure learning theory paper, the main contributions consist of proved information-theoretic bounds, minimax rates, and separation theorems. The table below summarizes the core theoretical guarantees established in this work compared to prior baselines:

| Theoretical Setting & Problem Formulation | Feedback Regime & Class Conditions | This Work's Guarantee | Prior Known Bound / Reference | Theoretical Significance |
|---|---|---|---|---|
| Any finite Littlestone base class $F$ | Strong: CoT online mistake bound $L(F^{\text{CoT}-M})$ | $L(F^{\text{CoT}-M}) \le L(F)$ | No online bound (PAC bound had $L(F)\log M$) [26] | Completely eliminates $M$ dependence; resolves open problem |
| Any finite Littlestone base class $F$ | Weak: End-to-end online mistake bound $L(F^{\text{e2e}-M})$ | $O(L(F)\log(M L(F)))$ | Unknown worst-case scaling rate | Establishes universal logarithmic ceiling in online learning |
| Extreme logarithmic base class construction | End-to-end VC dimension lower bound $\text{VC}(F^{\text{e2e}-M})$ | $\Omega(L(F)\log M)$ | $O(L(F)\log M)$ tightness was open [26] | Confirms that logarithmic growth is tight in the worst case |
| Sub-logarithmic rates $r(M) \le \frac{1}{4}\log M$ | End-to-end mistake bound realization | Exists $L(F)=1$ with $L = \Theta(r(M))$ | No prior intermediate hierarchy | Establishes a complete taxonomy of online learning growth rates |
| $d$-dimensional linear thresholds $F_{d,\text{lin}}$ | e2e & CoT online mistake bounds | Exactly $\Theta(d^2)$ for both | Upper bound $O(d^2)$, no lower bound [26] | Latch lemma establishes tight lower bound matching upper bound |
| $d$-dimensional linear thresholds $F_{d,\text{lin}}$ | CoT PAC sample complexity | Proven lower bound $\Omega(d)$ | Upper bound $O(d)$ [20], no lower bound | First tight lower bound for $M \ge 2$, proving PAC bound tight |
| Computational efficiency ($\text{TC}^0$ hardness) | e2e vs CoT polynomial-time learnability | e2e intractable; CoT in $O(d^2\log d)$ | PAC setting had similar separation [26] | Extends computational/information separation to online setting |

### Ablation Study
The authors investigate the necessity of foundational assumptions (finite Littlestone dimension, deterministic vs. stochastic generators) through structural counterexamples and separations:

| Theoretical Variant / Configuration | Evaluated Property & Metric | Theoretical Outcome & Counterexample Insight |
|---|---|---|
| Finite Littlestone class ($L(F) < \infty$) | Mistake bound stability across horizons $M$ | Retains $O(L(F)\log M)$ ceiling; stable monotone behavior |
| Infinite Littlestone class ($L(F) = \infty$) | Horizon sequence $M_i = i + 4$ parity behavior | $i$ odd $\implies L = 0$ (trivial); $i$ even $\implies L = \infty$ (unlearnable even with CoT) |
| Deterministic CoT autoregression | Regret / mistake scaling with horizon $M$ | Mistakes bounded by $L(F)$; completely independent of $M$ |
| Stochastic autoregressive next-token generator | Next-token vs. $M$-step e2e expected regret | Next-token has $O(1)$ regret; $M$-step e2e incurs $\Omega(2^M)$ regret at $T=\Theta(4^M)$ |
| Linear latch without $2A$ weight dominance | State dragging across $M$ iterations | Fails to lock state; intermediate bit flips back to baseline |

### Key Findings
- **Unavoidable Logarithmic Ceiling**: Under end-to-end supervision, the generation horizon $M$ can amplify the online mistake bound by at most a logarithmic factor $\log M$; polynomial or exponential growth is impossible for any finite Littlestone class.
- **CoT Trajectory Erases Horizon Penalty**: Exposing intermediate reasoning tokens completely decouples the online mistake bound from the generation horizon $M$, matching the single-step base class complexity $L(F)$.
- **Stochastic Autoregression Induces Exponential Blowup**: The benign behavior of deterministic autoregression does not extend to stochastic next-token generators. Even if single-step stochastic prediction has $O(1)$ regret, multi-step end-to-end regret can blow up exponentially as $\Omega(2^M)$, highlighting theoretical vulnerabilities in non-greedy sampling regimes.

## Highlights & Insights
- **Geometric Nature of CoT Disambiguation**: Chain-of-thought feedback does not merely supply "more tokens"; from a version-space perspective, it prevents multiple competing sub-hypotheses from simultaneously preserving full Littlestone dimension, enforcing strict monotonic decrease $L(V_t) \le L(V_{t-1}) - 1$.
- **The Latch Lemma (Lemma 3.1)**: By setting extreme weights in just 2 extra dimensions, a hyperplane classifier can be configured to permanently drag its initial decision bit across an arbitrary number of autoregressive steps, seamlessly porting lower bounds from static classification to dynamic autoregressive processes.
- **Resolution of Open Questions**: Solves the open problem posed by Malach (2023) regarding the necessity of $\log M$ factors in PAC sample complexity, eliminating it for CoT and proving its necessity for end-to-end learning.

## Limitations & Future Work
- **Multiclass Alphabet Bounds**: The tight logarithmic upper bound relies on a binary token alphabet $\Sigma = \{0,1\}$; extending to large vocabularies ($|\Sigma| \approx 10^5$) currently introduces an extra $\log|\Sigma|$ factor whose necessity remains unresolved.
- **Partial and Bandit Feedback Models**: Real-world deployment often involves feedback between full CoT and sparse e2e (e.g., bandit feedback or process reward models); online learnability under general feedback graphs remains unexplored.
- **Structured Hypothesis Classes**: Specific Boolean and geometric classes (such as decision lists, conjunctions, or bounded-depth decision trees) may exhibit sharper, class-specific mistake bounds below the worst-case logarithmic ceiling.

## Related Work & Insights
- **vs. Malach (2023) [26]**: Malach introduced the PAC framework for autoregressive generation but left open whether $L(F)\log M$ was tight for e2e and whether $\log M$ could be removed in CoT. This work resolves both questions in the strictly stronger online model.
- **vs. Moran & Yehudayoff (2024) [20]**: Moran and Yehudayoff established a linear taxonomy in the statistical PAC setting. This work demonstrates a fundamental distinction in online learning: the end-to-end horizon dependence saturates at a logarithmic ceiling rather than a linear one.
- **vs. Maass & Turán (1994) [33]**: Leverages classical geometric online algorithms for Boolean halfspaces, demonstrating that CoT feedback enables polynomial-time online learnability where end-to-end learning is computationally hard.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first comprehensive online learning theory for autoregressive chain-of-thought reasoning, resolving key open questions.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Pure theory paper featuring complete matching upper and lower bounds, randomized constructions, computational hardness, and stochastic counterexamples.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant narrative structure, transparent proof sketches, and clear intuitive exposition of deep combinatorial ideas.
- Value: ⭐⭐⭐⭐⭐ Provides foundational learning-theoretic guidance for online interactive adaptation, reasoning length scaling, and supervision design in language models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Learning What Reinforcement Learning Can't: Interleaved Online Fine-Tuning for Hardest Questions](../../ICLR2026/llm_reasoning/learning_what_reinforcement_learning_cant_interleaved_online_fine-tuning_for_har.md)
- [\[AAAI 2026\] LLMs for Game Theory: Entropy-Guided In-Context Learning and Adaptive CoT Reasoning](../../AAAI2026/llm_reasoning/llms_for_game_theory_entropy-guided_in-context_learning_and_adaptive_cot_reasoni.md)
- [\[ICML 2026\] Clustering as Reasoning: A $k$-Means Interpretation of Chain-of-Thought Graph Learning](../../ICML2026/llm_reasoning/clustering_as_reasoning_a_k-means_interpretation_of_chain-of-thought_graph_learn.md)
- [\[ACL 2026\] Learning to Edit Knowledge via Instruction-based Chain-of-Thought Prompting](../../ACL2026/llm_reasoning/learning_to_edit_knowledge_via_instruction-based_chain-of-thought_prompting.md)
- [\[ICLR 2026\] FastGRPO: Accelerating Policy Optimization via Concurrency-aware Speculative Decoding and Online Draft Learning](../../ICLR2026/llm_reasoning/fastgrpo_accelerating_policy_optimization_via_concurrency-aware_speculative_deco.md)

</div>

<!-- RELATED:END -->

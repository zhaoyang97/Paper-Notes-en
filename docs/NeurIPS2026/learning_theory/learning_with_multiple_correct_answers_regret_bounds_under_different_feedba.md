---
title: >-
  [Paper Note] Learning with Multiple Correct Answers: Regret Bounds under Different Feedback Models
description: >-
  [NeurIPS 2026][Reinforcement Learning][Online Learning] We formalize online learning with multiple correct answers under mistake-unknown, mistake-known, and set-valued feedback, characterizing optimal mistake bounds via novel combinatorial dimensions and uncovering linear, sublinear, and constant regret rates.
tags:
  - NeurIPS 2026
  - Reinforcement Learning
  - Online Learning
  - Littlestone Dimension
  - Regret Bounds
date: 2026-10-30
content_hash: 027152e889abc622
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/learning_with_multiple_correct_answers_regret_bounds_under_different_feedba/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/learning_with_multiple_correct_answers_regret_bounds_under_different_feedba/) for clean math rendering, diagrams, and cross-venue search.

# Learning with Multiple Correct Answers: Regret Bounds under Different Feedback Models

**Conference**: NeurIPS 2026  
**arXiv**: [2602.09402](https://arxiv.org/abs/2602.09402)  
**Area**: Learning Theory  
**Keywords**: online learning, multiple correct answers, feedback models, regret bounds, Littlestone dimension  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/learning_with_multiple_correct_answers_regret_bounds_under_different_feedba/](https://en.papernotes.org/NeurIPS2026/learning_theory/learning_with_multiple_correct_answers_regret_bounds_under_different_feedba/)  

## TL;DR
This paper formalizes online learning with multiple correct answers under mistake-unknown, mistake-known, and set-valued feedback, establishes tight minimax mistake bounds in the realizable setting via tree-based combinatorial dimensions, and reveals a separation of linear, sublinear, and constant regret rates in the agnostic setting.

## Background & Motivation
Modern predictive paradigms—most notably open-ended text completion, dialogue generation, and instruction following in large language models—regularly admit multiple acceptable responses for any given query. In these settings, task correctness is fundamentally set-valued rather than single-valued: an output is valid as long as it belongs to the target set of acceptable completions. However, the supervisory feedback available during real-world interactions varies drastically across applications. While pre-training or instruction tuning often supplies only a single demonstrated completion without indicating whether the learner's own attempt was acceptable (mistake-unknown feedback), interactive human-in-the-loop alignment frequently provides both a reference and an acceptance bit (mistake-known feedback), and idealized oracle audits provide the entire set of valid labels (set-valued feedback).

Prior theoretical treatments of prediction with multiple correct answers have largely remained restricted to finite hypothesis classes, relied on flawed benchmark regret definitions that favor trivial over-inclusive hypotheses, or adopted single-valued concept classes that cannot capture multi-valued outputs. In classical single-label online classification, realizable learnability tightly implies agnostic learnability with standard $\tilde{\Theta}(\sqrt{T})$ minimax regret governed by the Littlestone dimension. Whether this fundamental link persists in multi-label prediction with set-valued correctness, and how varying feedback granularities dictate cumulative loss and generalization, remained an open challenge without formal combinatorial foundations for general, possibly infinite classes.

This work addresses this foundational question by formulating online multi-label learning against adversarial sequences, introducing bespoke tree-based dimensions for each feedback paradigm, and investigating the transition from realizable mistake bounds to agnostic regret. **The core idea is to introduce three novel combinatorial parameters $\mathsf{LDunknown}$, $\mathsf{LDknown}$, and $\mathsf{LDset}$ to achieve optimal realizable mistake bounds via Standard Optimal Algorithms, while demonstrating that in agnostic online learning, the three feedback models exhibit a sharp separation into linear, sublinear $\tilde{O}(\sqrt{T})$, and constant $O(1)$ regret regimes.**

## Method

### Overall Architecture
In each round $t \in [T]$, the adversary selects an instance $x_t \in \mathcal{X}$ and an acceptable target set $S_t \subseteq \mathcal{Y}$, revealing $x_t$ to the learner. The learner outputs a single prediction $\hat{y}_t \in \mathcal{Y}$ and incurs the indicator mistake loss $\mathbb{I}[\hat{y}_t \notin S_t]$. Subsequently, feedback is revealed according to the governing model: mistake-unknown feedback reveals a predetermined correct label $y_t \in S_t$; mistake-known feedback reveals $(y_t, b_t)$ where $b_t = \mathbb{I}[\hat{y}_t \notin S_t]$; and set-valued feedback reveals the full set $S_t$. The learner aims to minimize cumulative mistake loss in the realizable setting ($S_t = h^*(x_t)$) and minimize regret against the optimal target hypothesis in the agnostic setting.

The overall theoretical pipeline proceeds across four integrated phases: defining feedback-specific combinatorial dimensions via game trees; constructing Standard Optimal Algorithms (SOAs) via version-space minimax elimination in the realizable case; deriving agnostic regret bounds via reduction to non-stochastic bandits and weighted majority updates; and establishing PAC sample complexity bounds for batch learning through martingale online-to-batch conversion.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Instance & Multi-Label Environment<br/>x_t and target set S_t ⊆ Y"] --> B["Multi-Model Combinatorial Dimensions<br/>LDunknown / LDknown / LDset"]
    B --> C["Realizable Standard Optimal Algorithm<br/>Minimax version-space pruning & offset updates"]
    C --> D["Agnostic Online Regret Analysis<br/>EXP4 bandit reduction & set-valued WMU"]
    D --> E["Batch PAC Sample Complexity Derivation<br/>Freedman martingale Online-to-Batch"]
```

### Key Designs

**1. Multi-Model Combinatorial Dimensions: Tree Shattering and Dynamic Mistake Offsets**

To capture the learnability limits under different feedback regimes, three distinct tree-based combinatorial dimensions are introduced. For set-valued and mistake-known models, the game is represented as complete $|\mathcal{Y}|$-ary trees where internal nodes host unlabeled instances, branches reflect learner predictions $\hat{y}_t$, and target sets/labels ensure consistency and mistakes ($\hat{y}_t \notin h_\sigma(\nu_x(\sigma_{<t}))$). The maximum depths of shattered trees define $\mathsf{LDset}(\mathcal{H})$ and $\mathsf{LDknown}(\mathcal{H})$, respectively. However, in the mistake-unknown setting, observing a single label $y_t \in S_t$ cannot immediately confirm whether the learner erred when $\hat{y}_t \neq y_t$. To resolve this information deficit, a dynamic offset function $\mathsf{off}: \mathcal{H} \to \mathbb{N} \cup \{0\}$ is incorporated into the shattering criterion:
$$\sum_{t=1}^T \mathbb{I}[\hat{y}_t \notin h_\sigma(\nu_x(\sigma_{<t}))] + \mathsf{off}(h_\sigma) \geq d$$
The offset $\mathsf{off}(h)$ explicitly tracks how many times hypothesis $h$ has already been proven incorrect along the interaction history, transforming hidden mistakes into explicit remaining mistake budgets. This yields the dimension $\mathsf{LDunknown}(\mathcal{H}, \mathbf{0})$, extending multi-label mistake characterization from finite to arbitrary infinite hypothesis classes.

**2. Realizable Standard Optimal Algorithm: Minimax Version-Space Elimination**

Under the realizable assumption ($S_t = h^*(x_t)$ for some $h^* \in \mathcal{H}$), a Standard Optimal Algorithm (SOA) is designed for each feedback model. For mistake-unknown feedback, the algorithm maintains the active version space $V_t$ and mistake offsets $\mathsf{off}_t$. Upon receiving $x_t$, for each candidate action $\hat{r} \in \mathcal{Y}$, it evaluates the worst-case future dimension over all possible revealed labels $r \in \mathcal{Y}$ on the updated subset $V_t^{(r)} = \{h \in V_t: r \in h(x_t)\}$ and updated offsets $\mathsf{off}_t^{(\hat{r})}(h) = \mathsf{off}_t(h) + \mathbb{I}[\hat{r} \notin h(x_t)]$, outputting the minimax choice:
$$\hat{y}_t = \arg\min_{\hat{r} \in \mathcal{Y}} \max_{r \in \mathcal{Y}} \mathsf{LDunknown}(V_t^{(r)}, \mathsf{off}_t^{(\hat{r})})$$
By inductive subtree-gluing arguments, $\mathsf{LDunknown}(V_t, \mathsf{off}_t)$ is guaranteed to be non-increasing over rounds, strictly bounding total mistakes by $\min(\mathsf{LDunknown}(\mathcal{H}), T)$. For mistake-known and set-valued SOAs, every actual mistake decreases the active dimension by at least 1, terminating when the dimension hits 0 where the common intersection of remaining hypotheses is guaranteed non-empty.

**3. Agnostic Online Regret Analysis: Linear Lower Bounds to Non-Stochastic Bandits and Constant Regret**

In the agnostic setting, the three feedback models undergo profound behavioral divergence. Under mistake-unknown feedback, a 3-hypothesis class over a singleton domain with $\mathsf{LDunknown}=1$ is proven to suffer unavoidable linear regret $\Omega(T)$ (specifically at least $T/9$) because an adversary sampling positive demonstrations uniformly at random conceals the true unrevealed set $S_t$. Conversely, under mistake-known feedback, although feedback remains partial, the learner forms a set of $|\mathcal{E}| \leq (eT/\mathsf{LDknown})^{\mathsf{LDknown}}$ candidate expert SOAs indexed by historical mistake subsets $I \subseteq [T]$ and feeds them into the EXP4 non-stochastic multi-armed bandit algorithm. This bypasses unobserved counterfactuals and achieves a sublinear regret bound:
$$\mathcal{R}_{\mathcal{A}}^{\mathrm{known}}(T, \mathcal{H}) \leq O\left(\sqrt{\mathsf{LDknown}(\mathcal{H}) |\mathcal{Y}| T \log T}\right)$$
Most remarkably, under set-valued feedback, for classes satisfying the intersection condition $2|h'(x) \setminus h(x)| \leq |h(x)|$, a probabilistic multiplicative weight algorithm (Algorithm 4) doubles consistent hypotheses on mistakes and halves inconsistent ones on correct rounds, maintaining a non-increasing expected weight potential. This secures a constant regret bound $O(\log |\mathcal{H}|)$ completely independent of $T$, while general classes achieve $O(\sqrt{\mathsf{LDset}(\mathcal{H}) T \log T})$ free from any dependence on label space cardinality $|\mathcal{Y}|$.

**4. Batch PAC Sample Complexity Derivation: Online-to-Batch Conversion via Freedman Martingales**

To transfer sequential learning guarantees to batch PAC learning, an online-to-batch conversion algorithm $\mathcal{A}_{\mathrm{o2b}}$ is deployed, selecting a random historical hypothesis uniformly over $m$ sample steps. Applying Freedman's martingale concentration inequality to the sequence of martingale differences $M_t = \mathsf{err}_{\mathcal{D}}(f_t) - \ell_t$, the batch generalization error is bounded with high probability:
$$\mathbb{P}_{x \sim \mathcal{D}_{\mathcal{X}}}\left[\mathcal{A}_{\mathrm{o2b}}(U)(x) \notin h^*(x)\right] \leq \frac{1 + \sum_{t=1}^m \ell_t + 12 \log\left(\frac{2 \log m}{\delta}\right)}{m}$$
This yields a sample complexity bound $m = O(\varepsilon^{-1}(\mathsf{LDunknown}(\mathcal{H}) + \log(1/\varepsilon\delta)))$ for realizable mistake-unknown learning, improving prior results from finite classes to general infinite classes and settling an open question in the literature.

## Key Experimental Results

### Main Results
The theoretical guarantees across the three feedback models in both realizable and agnostic settings are established through comprehensive mathematical characterization:

| Feedback Model | Feedback Information ($z_t$) | Realizable Mistake Bound | Agnostic Regret Bound | Label Set Size Dependence ($|\mathcal{Y}|$) |
|---|---|---|---|---|
| Mistake-Unknown | Single positive label $y_t \in S_t$ | $\min(\mathsf{LDunknown}(\mathcal{H}), T)$ | Linear lower bound $\Omega(T)$ ($\geq T/9$) | Unbounded / Degenerate under agnostic adversary |
| Mistake-Known | Single label $y_t$ + mistake bit $b_t$ | $\min(\mathsf{LDknown}(\mathcal{H}), T)$ | $\tilde{O}\left(\sqrt{\mathsf{LDknown}(\mathcal{H}) |\mathcal{Y}| T \log T}\right)$ | Sublinear dependence $O(\sqrt{|\mathcal{Y}|})$ |
| Set-Valued | Full label set $S_t \subseteq \mathcal{Y}$ | $\min(\mathsf{LDset}(\mathcal{H}), T)$ | $\tilde{O}\left(\sqrt{\mathsf{LDset}(\mathcal{H}) T \log T}\right)$ or $O(1)$ | Fully independent of $|\mathcal{Y}|$ |

### Ablation Study
The paper analyzes the specific impact of feedback components, regret metric formulations, and structural assumptions using targeted analytical constructions:

| Configuration / Assumption Setting | Key Metric / Theoretical Bound | Analytical Role & Contrast |
|---|---|---|
| Class $\mathcal{H}_3$ under Mistake-Unknown | Cumulative Regret $\mathcal{R}_{\mathcal{A}}^{\mathrm{unknown}} \geq T/9$ | $\mathsf{LDunknown}=1$, but partial observation allows adversary to force linear regret |
| Class $\mathcal{H}_3$ under Set-Valued (Algorithm 4) | Cumulative Regret $\mathcal{R}_{\mathcal{A}}^{\mathrm{set}} \leq \log_2(3) \approx 1.585$ | $\mathsf{LDset}=1$; full set feedback yields constant regret independent of horizon $T$ |
| Mistake-Known via EXP4 Bandit Reduction | Regret $O\left(\sqrt{\mathsf{LDknown} |\mathcal{Y}| T \log T}\right)$ | Handles partial bandit feedback where unchosen actions' mistake statuses are unknown |
| Regret Definition Ablation: Subset Loss (Eq. 2.8) | Cumulative Regret $\geq T/2$ | Defining benchmark loss as $h(x) \nsubseteq S_t$ allows adversary to inject noise, rendering feedback useless |
| Batch Conversion: Finite vs Infinite Classes | Sample Complexity $O(\varepsilon^{-1}(\mathsf{LD} + \log(1/\varepsilon\delta)))$ | Replaces $\log |\mathcal{H}|$ with $\mathsf{LDunknown}$, enabling infinite class PAC learning |

### Key Findings
- Structural Dimension Hierarchy: For any finite multi-label hypothesis class, the dimensions satisfy $\mathsf{LDset}(\mathcal{H}) \leq \mathsf{LDknown}(\mathcal{H}) \leq \mathsf{LDunknown}(\mathcal{H}) \leq \log_2 |\mathcal{H}|$. All three dimensions collapse to zero if and only if all hypotheses share a common valid label for every input.
- Realizable vs Agnostic Dichotomy: While mistake-unknown learning is fully realizable-learnable when $\mathsf{LDunknown} < \infty$, it fails completely in the agnostic setting with linear regret $\Omega(T)$, breaking the classic single-label principle that realizability implies agnostic learnability.
- Label Space Independence: Set-valued feedback eliminates all dependence on $|\mathcal{Y}|$, supporting infinite label spaces, whereas mistake-known feedback incurs an explicit $O(\sqrt{|\mathcal{Y}|})$ factor due to bandit exploration constraints.

## Highlights & Insights
- Formulating the mistake-unknown dimension with a dynamic offset function $\mathsf{off}(h)$ offers an elegant mechanism to convert latent historical error states into explicit remaining mistake budgets on game trees.
- The discovery of a constant regret bound $O(1)$ under set-valued feedback highlights that learning with multiple acceptable answers can sometimes be strictly easier than single-label online learning, where regret is strictly lower-bounded by $\Omega(\sqrt{T})$.
- The reduction of partial mistake-known online learning to a non-stochastic multi-armed bandit problem solved by EXP4 provides a bridge connecting online classification theory and adversarial bandit algorithms.

## Limitations & Future Work
- The Standard Optimal Algorithms rely on evaluating combinatorial tree shatterings across version-space partitions at each round, which is computationally intractable (NP-hard or higher) for complex continuous hypothesis spaces.
- The evaluation assumes an exact binary inclusion metric $\mathbb{I}[\hat{y}_t \notin S_t]$, which does not capture non-binary semantic quality or continuous reward landscapes common in language generation.
- The adversarial model assumes arbitrary worst-case input sequences without accounting for structured state transitions or Markovian environments typical in full reinforcement learning.

## Related Work & Insights
- **vs Joshi et al. (2025) [11]**: Joshi et al. explored learning from correct demonstrations but restricted their theory to finite classes and employed an asymmetric regret benchmark prone to rewarding over-permissive hypotheses; this work provides minimax optimal characterizations for arbitrary classes and fixes the benchmark definition.
- **vs Raman et al. (2024) [20]**: Raman et al. studied set-valued feedback for single-label hypothesis classes; this paper extends the framework to true multi-label hypothesis classes $h: \mathcal{X} \to 2^{\mathcal{Y}}$ and discovers the constant regret regime under geometric overlap conditions.
- **vs Daniely et al. (2015) [5] & Hanneke et al. (2023) [6]**: Standard multiclass online classification forces an $\Omega(\sqrt{T})$ lower bound tied to the Littlestone dimension; this paper demonstrates that multiple valid answers enable a trichotomy of regret behaviors ranging from linear to constant.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first unified combinatorial dimensions for multi-answer online learning and discovers the constant regret phenomenon.
- Experimental Thoroughness: ⭐⭐⭐⭐ Pure theoretical paper with rigorous proofs, tight counterexamples, and explicit matching bounds, though lacking empirical simulations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured with clear conceptual motivations, precise mathematical definitions, and intuitive theorem proofs.
- Value: ⭐⭐⭐⭐⭐ Lays foundational statistical learning theory for RLHF, instruction alignment, and generative AI with multi-candidate evaluations.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Regret–Oracle Complexity Tradeoffs in Agnostic Online Learning](https://en.papernotes.org/NeurIPS2026/learning_theory/regretoracle_complexity_tradeoffs_in_agnostic_online_learning/)
- [\[NeurIPS 2026\] The Sample Complexity of Multiple Change Point Identification under Bandit Feedback](https://en.papernotes.org/NeurIPS2026/learning_theory/the_sample_complexity_of_multiple_change_point_identification_under_bandit_feedb/)
- [\[NeurIPS 2026\] Online Set Learning from Precision and Recall Feedback](https://en.papernotes.org/NeurIPS2026/learning_theory/online_set_learning_from_precision_and_recall_feedback/)
- [\[NeurIPS 2026\] From Average Sensitivity to Small-Loss Regret Bounds under Random-Order Model](https://en.papernotes.org/NeurIPS2026/learning_theory/from_average_sensitivity_to_small_loss_regret_bounds_under_random_order_model/)
- [\[NeurIPS 2026\] Learning Distributions from Multiple Data Providers](https://en.papernotes.org/NeurIPS2026/learning_theory/learning_distributions_from_multiple_data_providers/)

</div>

<!-- RELATED:END -->

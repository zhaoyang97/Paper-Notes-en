---
title: >-
  [Paper Note] How Does RL Post-training Induce Skill Composition? A Case Study on Countdown
description: >-
  [NeurIPS 2026][Reinforcement Learning][Skill Composition] Disentangles length and compositional generalization in RL post-training using expression trees on Countdown, uncovering that tree balance and lookahead bottlenecks govern reasoning difficulty.
tags:
  - NeurIPS 2026
  - Reinforcement Learning
  - Skill Composition
  - Compositional Generalization
  - Countdown Task
  - Lookahead Bottleneck
date: 2026-10-26
content_hash: 1449b51e3d6158ed
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/how_does_rl_post-training_induce_skill_composition_a_case_study_on_countdown/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/how_does_rl_post-training_induce_skill_composition_a_case_study_on_countdown/) for clean math rendering, diagrams, and cross-venue search.

# How Does RL Post-training Induce Skill Composition? A Case Study on Countdown

**Conference**: NeurIPS 2026  
**arXiv**: [2512.01775](https://arxiv.org/abs/2512.01775)  
**Code**: [https://github.com/princeton-pli/rl-skill-composition](https://github.com/princeton-pli/rl-skill-composition)  
**Area**: Reinforcement Learning  
**Keywords**: RL Post-training, Skill Composition, Compositional Generalization, Countdown Task, Lookahead Bottleneck  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/how_does_rl_post-training_induce_skill_composition_a_case_study_on_countdown/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/how_does_rl_post-training_induce_skill_composition_a_case_study_on_countdown/)  

## TL;DR
By formalizing Countdown arithmetic solutions as canonical binary expression trees and eliminating dataset simplicity biases, this paper disentangles length generalization from compositional generalization in RL post-training, demonstrating that computational structure (balanced trees are vastly easier than right-heavy ones) rather than sequence length governs learning difficulty and induces an autoregressive lookahead bottleneck.

## Background & Motivation
Reinforcement learning (RL) post-training has emerged as the cornerstone technique for unlocking complex reasoning and chain-of-thought capabilities in large language models. However, the exact algorithmic mechanisms underpinning these capability gains remain poorly understood. Prevailing hypotheses suggest that RL primarily sharpens the policy distribution over pre-existing reasoning paths or facilitates in-context exploration by rewarding longer generation traces. Crucially, contemporary evaluations conflate two fundamentally distinct modes of generalization: length generalization (the ability to tackle larger problem instances by repeatedly chaining a known procedure) and compositional generalization (the ability to synthesize a novel reasoning topology by recombining known atomic skills within a fixed problem scale). Conventional coarse metrics such as Pass@k cannot disentangle these axes, obscuring what RL actually teaches models algorithmically.

In open-ended natural language reasoning benchmarks, structural depth naturally correlates with output token length, creating severe confounding. Furthermore, widely used algorithmic testbeds like the Countdown game suffer from acute distributional biases in practice. Algebraic properties like commutativity and associativity cause symmetric, additive patterns to be generated orders of magnitude more frequently than asymmetric, multiplicative ones under naive random sampling. Filtering for integer targets in a small range further suppresses division and multiplication by up to tenfold. As a consequence, high aggregate accuracies reported by models are largely driven by simple additive heuristics rather than genuine compositional reasoning.

To resolve these confounders, this paper leverages the Countdown game as an isomorphic testbed for binary expression trees, treating each sub-tree as an identifiable, reusable subtask skill. **Core idea: by mapping arithmetic solutions to unique canonical trees and building a strictly debiased uniform dataset, the paper decouples length generalization from compositional generalization, revealing that skill acquisition order is governed by compositional balance rather than problem size, with right-heavy trees exposing an inherent lookahead bottleneck in autoregressive generation.**

## Method

### Overall Architecture
The methodology formalizes generated mathematical solutions into unique canonical patterns, strips away dataset simplicity biases via constrained inverse generation, and tracks the progression of policy skills under GRPO post-training from initial presence to reliable mastery.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Model Generated Expression<br/>e.g., 8 + (2 × 9) ÷ 3"] --> B["Canonical Pattern Normalization<br/>Eliminate associativity / commutativity"]
    B --> C["Tree Shape Signature Parsing<br/>Root operator & operand leaves [x] ∘ [y]"]
    C --> D["Debiased Balanced Benchmark<br/>Uniform inverse pattern generation"]
    D --> E["GRPO Post-training & Skill Tracking<br/>Monitor presence vs high-precision reliability"]
    E --> F["Dual Generalization & Bottleneck Analysis<br/>Length vs compositional / lookahead bottleneck"]
```

### Key Designs

**1. Canonical Pattern Normalization via Signed n-ary Trees: Resolving Algebraic Equivalence**

In arithmetic reasoning, syntactically disparate expressions can encode identical computational graphs due to commutativity, associativity, and parenthetical conventions. To collapse these surface differences into a unique canonical pattern, the method converts an input binary expression tree into a signed $n$-ary tree. Internal nodes represent homogeneous chains of addition/subtraction ($\oplus$) or multiplication/division ($\otimes$), where incoming edges carry positive signs (addition/multiplication) or negative signs (subtraction/division). By recursively merging parent-child chains of the same family and sorting child branches deterministically by edge sign, subtree weight (number of leaf operands), and internal sign parity, expressions like $(A+B)+C$, $(B+A)+C$, and $C+(A+B)$ map uniquely to $A+B+C$. Each canonical pattern is then characterized by its root operator $\circ$ and subtree leaf counts $x$ and $y$ as a structural signature $[x] \circ [y]$, categorized into left-heavy ($x > y$), balanced ($x \approx y$), and right-heavy ($x < y$).

**2. Distribution-Controlled Dataset Generation: Eliminating Simplicity Biases**

Standard Countdown pipelines randomly generate binary trees, draw random operands, and filter for solutions evaluating to integers in $[1, 99]$. This introduces crippling structural bias (an additive tree $A+B+C+D$ can be generated in $4! \times C_3 = 120$ ways, whereas $A/(B-C/D)$ has exactly 1 valid expression) and selection bias (addition/subtraction lands within $[1, 99]$ roughly 50% of the time, while multiplication/division does so only 5% of the time). Consequently, 18 of 114 possible patterns never appear in standard training sets. The paper reverses this protocol: for each target canonical pattern, it uniformly samples candidate input numbers and verifies if the target evaluate to a valid integer in $[1, 99]$. Repeating this yields up to 4,000 distinct balanced instances per pattern across all $n=3$ and $n=4$ structures, ensuring that aggregate evaluation reflects true compositional competency rather than pattern frequency artifacts.

**3. Dual-Metric Skill Diagnostics: Distinguishing Pattern Presence from Reliable Mastery**

Coarse trajectory metrics like Pass@k conceal the failure modes of intermediate learning dynamics. To track how skills mature, the authors introduce a dual-metric diagnostic framework. "Pattern Coverage" measures the fraction of all canonical patterns that the policy generates at least once across the evaluation set (labeled "Present"). "Per-Pattern Precision" measures the fraction of generations for a specific pattern that actually yield mathematically correct answers. A pattern is deemed "Reliable" (or high-precision) when its per-pattern precision exceeds 80%. Tracking both metrics during RL post-training reveals a pronounced lag: models learn to produce the structural syntax of complex patterns early in training, but take hundreds of gradient steps—or fail entirely—to execute them with valid intermediate computations.

**4. The Lookahead Bottleneck: Structural Hurdles for Autoregressive Generation**

When fixing the problem length to $n=4$, a stark difficulty hierarchy emerges across computational shapes. Balanced trees ($[2] \circ [2]$, e.g., $(A \times B) + (C / D)$), which divide the workload into two independent sub-problems of depth 2, are discovered and mastered rapidly. In contrast, right-heavy trees ($[1] \circ [3]$, e.g., $A / (B - C/D)$) exhibit persistent fragility and drastically lower precision. Under autoregressive generation in standard infix notation, the model generates tokens from left to right. Outputting the root operator (such as $\div$) requires committing to a division plan before the complex 3-operand denominator has even begun to be generated. This necessity of committing ahead of an unexpanded nested subroutine constitutes a fundamental "Lookahead Bottleneck" that severely impairs policy gradient optimization.

### A Worked Example
Consider solving for target 24 with input numbers $[8, 3, 8, 3]$. A human-like solution is:
$$8 \div (3 - 8 \div 3) = 24$$
During autoregressive generation in standard infix notation, the model first emits the operand $8$ and the root operator $\div$. At this exact juncture, the right operand sub-expression has not yet been decoded. The model must commit to division ahead of time, which implicitly requires knowing that the remaining numbers $[3, 8, 3]$ can form $3 - 8/3 = 1/3$ such that $8 / (1/3) = 24$.
The canonicalization pipeline parses this expression:
1. Recognizes the nested operation $8 \div 3$, evaluating to the non-integer intermediate value $8/3$;
2. Constructs a signed tree rooted at division, with a left leaf weight of 1 and a right subtree weight of 3;
3. Assigns the signature $[1] \div [3]$ and canonical pattern $A / (B - C / D)$.
In biased datasets, because $8 \div 3$ yields a fraction, standard pipelines reject this example entirely. In the authors' debiased dataset, retaining this pattern exposes the severe failure rate of LLMs on right-heavy lookahead structures.

### Loss & Training
The models are trained using GRPO (Group Relative Policy Optimization) on Qwen-2.5 (1.5B, 3B, and 7B) across sizes $n \in \{3, 4\}$. For each prompt, $G=4$ rollouts are sampled. The reward function provides a verifiable, rule-based reward: $0.1$ for formatting the output within valid tags, and an additional $0.9$ if the arithmetic expression evaluates correctly to the target integer.
Optimization uses a learning rate of $10^{-6}$ and KL penalty coefficient of $10^{-3}$ with the low-variance $k_3$ estimator. Following recent recommendations, advantages are not normalized by within-group standard deviation, preventing spurious response lengthening driven by negative gradients. To counteract the "formatting-only shortcut" where smaller models (1.5B/3B) bypass thinking tokens to greedily collect the $0.1$ format reward, training begins with an expanded rollout group size ($G=16$ for 1.5B, $G=8$ for 3B) until a phase transition occurs and CoT reasoning re-emerges, before transitioning back to $G=4$.

## Key Experimental Results

### Main Results
Models are trained exclusively on problem sizes $n \in \{3, 4\}$ and evaluated on in-distribution sizes as well as held-out, longer problem sizes $n \in \{5, 6\}$ using $k=32$ samples at temperature 0.6.

| Model Size | n=3 (Pass@32) | n=4 (Pass@32) | n=5 (Held-out Pass@32) | n=6 (Held-out Pass@32) |
|---|---|---|---|---|
| 1.5B (Base) | 0.42 | 0.00 | 0.02 | 0.01 |
| **1.5B (GRPO Final)** | **1.00** | **0.93** | **0.68** | **0.41** |
| 3B (Base) | 0.66 | 0.20 | 0.03 | 0.00 |
| **3B (GRPO Final)** | **1.00** | **0.94** | **0.68** | **0.45** |
| 7B (Base) | 0.88 | 0.36 | 0.08 | 0.02 |
| **7B (GRPO Best)** | **1.00** | **0.98** | **0.75** | **0.45** |

### Ablation Study
To isolate the effect of computational shape on reasoning difficulty holding problem length constant at $n=4$, the table below reports Per-Pattern Precision across root operators and subtree shapes.

| Root Operator / Subtree Shape Signature | 1.5B (GRPO) | 3B (GRPO) | 7B (GRPO Best) | Structural Properties & Precision Analysis |
|---|---|---|---|---|
| **Root Operator: Addition (+)** | 0.86 | 0.85 | 0.91 | Symmetric, associative; lowest planning load |
| **Root Operator: Subtraction (-)** | 0.83 | 0.80 | 0.86 | Asymmetric; intermediate difficulty |
| **Root Operator: Multiplication (×)** | 0.90 | 0.86 | 0.91 | Factorization provides clear target decomposition |
| **Root Operator: Division (÷)** | 0.75 | 0.78 | 0.83 | Strict divisibility constraints; hardest root |
| **Subtraction Subtree: Left-heavy [3] - [1]** | 0.81 | 0.78 | 0.84 | Complex left term solved first; easier to plan |
| **Subtraction Subtree: Balanced [2] - [2]** | **0.92** | **0.89** | **0.90** | Shallow subtrees (depth 2); highest precision |
| **Subtraction Subtree: Right-heavy [1] - [3]** | 0.73 | 0.76 | 0.86 | Requires lookahead commitment; noticeable drop |
| **Division Subtree: Left-heavy [3] ÷ [1]** | 0.77 | 0.77 | 0.83 | Dividend generated sequentially; moderate |
| **Division Subtree: Balanced [2] ÷ [2]** | **0.88** | **0.85** | **0.91** | Decomposes cleanly into two 2-operand terms |
| **Division Subtree: Right-heavy [1] ÷ [3]** | 0.61 | 0.76 | 0.80 | Severe lookahead bottleneck; 1.5B struggles heavily |

### Key Findings
- **RL Induces Genuine Compositional Generalization**: Holding length constant, when the base pattern $A/B+C$ and all 14 of its $n=4$ derivative structures are completely excised from training, RL-trained models still reconstruct the held-out family with high accuracy. Learning dynamics show that models master the simpler $n=3$ subpattern before composing it into complex $n=4$ shapes.
- **Topological Balance Trumps Problem Size**: Within $n=4$, balanced trees $[2] \circ [2]$ are mastered with substantially higher precision and speed than unbalanced ones. This difficulty hierarchy directly transfers to out-of-distribution $n=5$ puzzles, proving that tree balance governs difficulty across sequence lengths.
- **Prefix Notation Confirms the Lookahead Bottleneck**: When the Countdown task is formulated in prefix notation (where operators precede all operands, e.g., `div(A, sub(B, div(C, D)))`), operators in both left-heavy and right-heavy trees must be declared in advance. Under prefix notation, the performance gap between left-heavy and right-heavy patterns vanishes, confirming that the right-heavy deficit in standard infix notation stems from autoregressive planning limits.
- **Structure-Induced Shifts in Formal Theorem Proving**: In Lean 4 theorem proving, binary-split tactics (`constructor`, `And.intro`) naturally decompose proofs into left and right subgoals. Evaluating Goedel-Prover-V2-32B shows that RL post-training systematically amplifies balanced proofs ($51\% \to 56\%$) and suppresses right-heavy proofs ($35\% \to 29\%$), with the suppression even more pronounced on out-of-distribution mathlib proofs ($35\% \to 13\%$).

## Highlights & Insights
- **Canonical Tree Representation as a Diagnostic Probe**: Converting free-form reasoning paths into normalized signed $n$-ary trees provides a principled way to audit whether an LLM is truly composing skills or simply memorizing superficial surface patterns.
- **Disentangling the Lookahead Bottleneck**: The study pinpoints why autoregressive models fail on right-nested expressions: without test-time search or backtracking, committing to an early high-level operator before generating its deep right-hand dependency leads to catastrophic policy failure.
- **Actionable Curriculum Design Insights**: The finding implies that sorting reasoning training data purely by sequence length is suboptimal. Post-training curricula should prioritize structurally hard near-frontier topologies (such as right-heavy subroutines) to maximize sample efficiency.

## Limitations & Future Work
- **Primary Domain Restricted to Countdown**: While the study provides validation on Lean 4 theorem proving, this was performed post-hoc on pre-existing checkpoints without fine-grained training trajectory tracking.
- **Absence of Test-Time Tree Search**: The experiments evaluate greedy and temperature-based autoregressive sampling without test-time tree search (MCTS) or explicit backtracking, leaving open how test-time compute interacts with the lookahead bottleneck.
- **Curriculum Learning Remains a Hypothesis**: The paper proposes dynamically injecting structurally hard instances to push reasoning frontiers, but does not empirically benchmark a dynamic RL curriculum pipeline.

## Related Work & Insights
- **vs. Yuan et al. (2025) / Sun et al. (2025)**: Prior studies on RL skill composition largely equated compositionality with sequential chaining or depth, ignoring tree topology and operator asymmetry; this work proves that structural balance and operator identity are the true determinants of difficulty.
- **vs. DeepSeek-R1 (2025) / Setlur et al. (2025)**: Literature on reasoning exploration often treats sequence length as the universal proxy for task hardness; this work demonstrates that models do not fail simply because a sequence is long, but because its composition structure imposes severe lookahead demands.
- **vs. Opedal et al. (MathGAP, 2025)**: MathGAP explored how proof tree depth and width influence transformer generalization but restricted analysis to near-balanced binary trees; this work extends the structural spectrum to highly asymmetric, right-heavy topologies under RL.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates canonical expression trees to decouple length and compositional generalization, formalizing the lookahead bottleneck in RL post-training.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous experiments across 1.5B/3B/7B models, featuring zero-shot pattern holdouts, prefix notation ablations, SFT controls, and Lean 4 theorem proving validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Extremely lucid narrative, mathematically precise definitions, and transparent presentation of learning dynamics.
- Value: ⭐⭐⭐⭐⭐ Provides foundational insights into how RL shapes LLM reasoning architectures, offering direct guidance for curriculum learning and synthetic data synthesis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] How Reasoning Evolves from Post-Training Data: An Empirical Study Using Chess](../../ICML2026/reinforcement_learning/how_reasoning_evolves_from_post-training_data_an_empirical_study_using_chess.md)
- [\[ACL 2026\] Why Does Reinforcement Learning Generalize? A Feature-Level Mechanistic Study of Post-Training in Large Language Models](../../ACL2026/reinforcement_learning/why_does_reinforcement_learning_generalize_a_feature-level_mechanistic_study_of_.md)
- [\[NeurIPS 2026\] Unifying Goal-Conditioned RL and Unsupervised Skill Learning via Control-Maximization](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/unifying_goal-conditioned_rl_and_unsupervised_skill_learning_via_control-maximiz/)
- [\[ACL 2026\] Scaling Behaviors of LLM Reinforcement Learning Post-Training: An Empirical Study](../../ACL2026/reinforcement_learning/scaling_behaviors_of_llm_reinforcement_learning_post-training_an_empirical_study.md)
- [\[ICLR 2026\] RL Grokking Recipe: How Does RL Unlock and Transfer New Algorithms in LLMs?](../../ICLR2026/reinforcement_learning/rl_grokking_recipe_how_does_rl_unlock_and_transfer_new_algorithms_in_llms.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Murphy: Feedback-Aware GRPO with Retrospective Credit Assignment for Multi-Turn Code Generation
description: >-
  [NeurIPS 2026][Code Intelligence][GRPO] Murphy extends single-turn GRPO to feedback-conditioned rollout trees and propagates terminal refinement rewards retrospectively, achieving up to +6.20 pp pass@1 gains in multi-turn self-correction.
tags:
  - "NeurIPS 2026"
  - "Code Intelligence"
  - "code generation"
  - "GRPO"
  - "credit assignment"
  - "multi-turn refinement"
date: 2026-10-26
content_hash: 7091d1d97e20f986
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/murphy_feedback-aware_grpo_with_retrospective_credit_assignment_for_multi-turn_c/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/murphy_feedback-aware_grpo_with_retrospective_credit_assignment_for_multi-turn_c/) for clean math rendering, diagrams, and cross-venue search.

# Murphy: Feedback-Aware GRPO with Retrospective Credit Assignment for Multi-Turn Code Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2511.07833](https://arxiv.org/abs/2511.07833)  
**Code**: [https://github.com/huggingface/trl](https://github.com/huggingface/trl)  
**Area**: Code Intelligence  
**Keywords**: code generation, reinforcement learning, GRPO, credit assignment, multi-turn self-correction  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/murphy_feedback-aware_grpo_with_retrospective_credit_assignment_for_multi-turn_c/](https://en.papernotes.org/NeurIPS2026/code_intelligence/murphy_feedback-aware_grpo_with_retrospective_credit_assignment_for_multi-turn_c/)  

## TL;DR

Murphy extends single-turn GRPO to feedback-conditioned rollout trees and applies retrospective credit assignment (MaRS/MeRS) combined with variance-aware tree pruning, achieving up to a 6.20 percentage point pass@1 gain over prior execution-feedback methods across multi-turn self-correction benchmarks.

## Background & Motivation

Large language models (LLMs) are increasingly deployed as interactive coding agents that refine programs iteratively against executor feedback such as compiler errors, failing unit tests, or execution trace exceptions. Inference-time scaffolds such as Reflexion, LATS, and DoT substantially boost multi-turn performance by re-prompting the model with error messages and previous attempts. However, these frameworks leave the underlying policy unchanged, treating execution feedback purely as inference-time prompt context. To close this gap, recent training methods have attempted to integrate feedback into policy optimization: RLEF incorporates PPO with execution-grounded rewards, $\mu$Code relies on expert-iteration imitation learning with an auxiliary learned verifier, and ReVeal co-trains an internal self-verifier alongside generation. Despite their efficacy, these approaches require substantial auxiliary machinery—such as learned value critics, verifier models, or test synthesis components—that adds significant computational overhead and obscures the core reinforcement learning formulation.

Meanwhile, in Reinforcement Learning with Verifiable Rewards (RLVR), Group Relative Policy Optimization (GRPO) has emerged as an efficient and scalable post-training algorithm by computing advantages from group-relative reward normalization without a separate value critic. Yet, standard GRPO is inherently single-turn: it samples isolated responses for a static prompt and scores them with terminal rewards. A naive multi-turn adaptation, GRPO-MT, simply treats multi-turn dialogues as linear trajectories and broadcasts the final outcome reward across all tokens in the trajectory. This coarse trajectory-level credit assignment suffers from a critical limitation in code generation: failed programs are treated as uniformly negative. In practice, an initial incorrect program may reveal a crucial edge case, runtime failure, or failing test case that directly enables subsequent refinements to succeed. GRPO-MT cannot distinguish informative failures from uninformative ones when they share the same terminal outcome.

To resolve the tension between sparse intermediate rewards in multi-turn environments and the architectural minimalism of critic-free RLVR, this work extends GRPO to feedback-rich interactions. **Core idea: construct feedback-conditioned rollout trees and propagate rewards retrospectively from later successful refinements to earlier attempts, enabling the model to credit failed solutions that surface informative execution feedback within standard group-relative policy optimization.**

## Method

### Overall Architecture

Murphy formalizes multi-turn code generation as a feedback-conditioned rollout tree. Given an input prompt, the model generates a group of initial programs. Solved solutions terminate immediately as leaves, whereas failed solutions are combined with execution feedback into new feedback-conditioned prompts to sample candidate refinements in subsequent turns. Once the rollout tree is generated and evaluated, retrospective credit assignment propagates rewards backward from descendant leaves to ancestral nodes. Finally, a node-wise GRPO objective optimizes the policy on local response groups across the tree using credit-adjusted rewards.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Problem Prompt Input"] --> B["First-Turn Candidate Sampling"]
    B --> C["Executor Evaluation: Scalar Reward & Feedback"]
    C -->|All Tests Passed| D["Solved Solution Terminates: Retained as Leaf"]
    C -->|Test Failures / Errors| E["Feedback-Conditioned Rollout Tree<br/>Concat Prompt + Failed Code + Feedback"]
    E --> F["Subsequent-Turn Refinement Sampling & Execution"]
    F --> G["Pre-Optimization Pruning: IntraP / InterP<br/>Filter Low-Variance Trajectories"]
    G --> H["Retrospective Credit Assignment: MaRS / MeRS<br/>Propagate Descendant Rewards to Ancestors"]
    H --> I["Node-Wise GRPO Policy Clipped Update"]
```

### Key Designs

**1. Feedback-Conditioned Rollout Tree Construction: Preserving Causal Interaction Topologies**

Rather than treating interaction as isolated linear paths, Murphy builds a tree $\mathcal{T}$ that preserves the causal chain among attempted programs, runtime feedback, and subsequent refinements. In turn $s=1$, the policy samples $G_1$ candidate solutions for initial prompt $q_{(1)}$. Executing candidate $o_{\{q_{(1)}, j\}}$ produces scalar reward $r$ (fraction of unit tests passed) and feedback $f$ (failing test cases, stdout/stderr, tracebacks, or timeout notices). Programs achieving the maximum reward $r=1.0$ become terminal leaf nodes. Any unsolved program is expanded into a feedback-conditioned prompt by textual concatenation:
$$q_{(2, j)} = [q_{(1)},\, o_{\{q_{(1)}, j\}},\, f_{\{q_{(1)}, j\}}]$$
The policy then samples $G_2$ refinement candidates conditioned on $q_{(2, j)}$. This procedure extends recursively across multiple turns, producing a tree where each branch records the exact feedback context that motivated a subsequent code change.

**2. Retrospective Credit Assignment: MaRS and MeRS Backward Reward Backups**

To reward early exploratory attempts that surface informative errors, Murphy executes a bottom-up recursion over $\mathcal{T}$ after rollout completion. Leaves retain their immediate rewards $\tilde{r}(v) = r(v)$, while internal nodes update their credit based on immediate reward and descendant outcomes. The paper introduces two complementary credit assignment rules:
- **Max Reward Strategy (MaRS)**: Computes an optimistic backup taking the maximum between the node's immediate reward and the best adjusted reward among its descendants:
$$\tilde{r}(v) = \max\left(r(v),\, \max_{u \in \mathcal{C}(v)} \tilde{r}(u)\right)$$
In sparse-reward code generation governed by an existential success criterion, an early failure is valuable as long as its feedback enables at least one descendant path to solve the task. MaRS prevents rare high-reward corrections from being diluted by neighboring failed attempts.
- **Mean Reward Strategy (MeRS)**: Computes a discounted expectation-like backup:
$$\tilde{r}(v) = \frac{r(v) + \gamma \cdot \frac{1}{|\mathcal{C}(v)|}\sum_{u \in \mathcal{C}(v)} \tilde{r}(u)}{Z(v)}$$
where $\gamma \in [0, 1]$ is a discount factor and $Z(v)$ is a depth-dependent normalizer ($Z=2$ for unsolved internal nodes in two-turn settings, $Z=1$ for terminal leaves), smoothing reward estimates over realized refinements while preventing reward inflation across tree depths.

**3. Compute-Aware Pruning Mechanisms: IntraP and InterP Variance Filtering**

Full rollout tree expansion can scale exponentially as $G^S$ in the worst case. Murphy introduces post-rollout, pre-optimization pruning $\mathcal{T}' = \text{Prune}(\mathcal{T})$ to keep training tractable. Pruning filters sequences after rollouts and execution rewards are obtained, ensuring that execution feedback is fully collected while restricting gradient updates to high-signal subtrees:
- **Intra-Group Pruning (IntraP)**: For each response group $\mathcal{C}(q)$, IntraP retains a budget $b_{\text{traj}}$ of trajectories with the highest marginal contribution to within-group reward variance $\Delta_{\text{Var}}(u; \mathcal{C}(q))$, discarding low-contrast generations.
- **Inter-Group Pruning (InterP)**: Across child groups $\mathcal{G}_s$ spawned by failed nodes at turn $s$, InterP retains the top $b_{\text{grp}}$ groups ranked by within-group reward variance $\text{Var}(\{r(u): u \in g\})$. Refinement groups where all children solve the task or all fail offer minimal contrast for group-relative normalization, whereas mixed-outcome groups provide rich preference gradients for learning effective self-correction.

### Loss & Training

Following credit assignment and pruning, Murphy applies node-wise GRPO to each retained response group $\mathcal{C}_{\mathcal{T}'}(q)$ under prompt $q \in \mathcal{Q}(\mathcal{T}')$. Group-normalized advantages are computed as:
$$\hat{A}^{\text{Murphy}}_q(u) = \frac{\tilde{r}(u) - \text{mean}_{w \in \mathcal{C}_{\mathcal{T}'}(q)} \tilde{r}(w)}{\text{std}_{w \in \mathcal{C}_{\mathcal{T}'}(q)} \tilde{r}(w)}$$
The overall policy objective aggregates token-level clipped surrogate losses over all expanded response groups with a KL penalty against reference policy $\pi_{\text{ref}}$:
$$\mathcal{J}^{\text{pruned}}_{\text{Murphy}}(\theta) = \mathbb{E}_{\mathcal{T} \sim \pi_{\theta_{\text{old}}}}\left[\sum_{q \in \mathcal{Q}(\mathcal{T}')} \mathcal{J}_{\text{GRPO}}\left(\theta; q, \mathcal{C}_{\mathcal{T}'}(q), \hat{A}^{\text{Murphy}}_q\right)\right]$$
Training is implemented on HuggingFace TRL with vLLM rollouts (prefix caching enabled). Experiments utilize 8 NVIDIA H100 GPUs (2 dedicated to vLLM rollout generation and 6 for model parameter updates), with AdamW learning rate $10^{-6}$ and KL coefficient $\beta = 0.04$.

## Key Experimental Results

### Main Results

Evaluations are conducted on HumanEval, MBPP, and the contamination-resistant LiveCodeBench-v6 (LCB-v6) benchmark using models fine-tuned on a 1,000-sample subset of KodCode. Evaluated models are integrated into the multi-turn Reflexion framework and assessed on pass@1 under Iter-1 (single-turn baseline), Iter-3, and Iter-5 inference budgets.

| Model | Benchmark | Turn Budget | Base | GRPO-MT | $\mu$Code | ReVeal | Murphy (Ours) |
|---|---|---|---|---|---|---|---|
| OLMo-2-7B | HumanEval | Iter-1 | 37.20±0.86 | 39.02±0.00 | 35.17±0.35 | - | **45.53±0.70** |
| OLMo-2-7B | HumanEval | Iter-3 | 46.04±0.43 | 41.87±0.93 | 41.46±1.06 | - | **52.24±1.96** |
| OLMo-2-7B | MBPP | Iter-1 | 19.90±0.42 | 28.33±0.31 | 22.47±0.42 | - | **29.33±0.90** |
| OLMo-2-7B | MBPP | Iter-3 | 29.60±0.28 | 33.60±0.69 | 31.60±0.60 | - | **39.67±1.29** |
| Qwen3-1.7B | HumanEval | Iter-3 | 80.07±1.27 | 82.11±0.35 | 83.34±0.70 | - | **86.58±1.06** |
| Qwen3-1.7B | MBPP | Iter-3 | 53.93±3.52 | 58.53±1.03 | 56.20±0.60 | - | **62.00±1.91** |
| Qwen3-4B | HumanEval | Iter-3 | 93.49±0.93 | 93.80±1.00 | 94.10±1.54 | - | **95.73±0.31** |
| Qwen3-4B | MBPP | Iter-3 | 70.93±1.01 | 71.40±0.70 | 71.93±0.12 | - | **73.33±1.31** |
| Qwen3-4B | LCB-v6 Hard | Iter-1 | 10.76±0.59 | 11.05±1.00 | 11.95±2.64 | 11.43±1.59 | **14.33±0.41** |
| Qwen3-4B | LCB-v6 Hard | Iter-3 | 16.19±1.72 | 18.29±0.58 | 18.10±1.08 | 18.13±1.28 | **21.29±0.43** |
| Qwen3-4B | LCB-v6 Hard | Iter-5 | 19.15±1.03 | 19.14±0.99 | 20.09±1.46 | 19.14±0.86 | **24.29±0.38** |

### Ablation Study

Ablations on Qwen3-1.7B evaluate reward propagation rules (MaRS vs. MeRS) and pruning strategies (IntraP vs. InterP) alongside compute profiling:

| Dimension | Variant | Retained Traj. | HumanEval Iter-1 (%) | HumanEval Iter-3 (%) | MBPP Iter-3 (%) | Optimization Time / Per-Step Speedup |
|---|---|---|---|---|---|---|
| Credit Backup | MaRS (Optimistic Max) | - | 79.67±3.01 | **86.58±1.06** | **62.00±1.91** | Baseline timing |
| Credit Backup | MeRS ($\gamma=0.9$) | - | 78.66±2.11 | 84.76±1.22 | 60.53±1.79 | - |
| Credit Backup | MeRS ($\gamma=1.0$) | - | 78.46±0.70 | 85.57±0.35 | 60.93±1.29 | - |
| Tree Pruning | Unpruned (MaRS) | 72 | 79.67±3.01 | 86.58±1.06 | 62.00±1.91 | Opt time 17.49s (Total 72.74s) |
| Tree Pruning | IntraP (Within-group) | 36 | 82.34±1.03 | 84.28±2.01 (-2.30) | 59.87±1.70 (-2.13) | Halved sequences per group |
| Tree Pruning | InterP (Across-group) | 40 | 77.43±2.20 | **86.17±0.70** (-0.41) | **61.20±1.39** (-0.80) | Opt time 4.53s (-74.1%, Total -21.4%) |

### Key Findings

- **MaRS Consistently Outperforms MeRS**: In sparse-reward programming environments, taking the maximum descendant reward preserves rare successful refinements. MeRS averages descendant outcomes, which dilutes high-value breakthrough trajectories when most sister refinements fail. For OLMo-2-7B on HumanEval Iter-3, MaRS outperforms MeRS by +10.37 percentage points.
- **InterP Delivers Superior Efficiency-Quality Trade-Offs**: By pruning uniform-reward refinement groups that provide negligible contrastive gradients in GRPO, InterP cuts gradient optimization time by 74.1% and total step time by 21.4%, while maintaining Iter-3 performance within 0.41–0.80 pp of the unpruned baseline. Conversely, IntraP degrades multi-turn self-correction by over 2.1 pp because it distorts local contrast.
- **Gains Amplify on Harder Problems and Longer Iterations**: On LiveCodeBench-v6, Murphy achieves moderate gains on Easy tasks (+0.96 pp at Iter-5), but expands its lead on Medium (+4.38 pp at Iter-5) and Hard problems (+4.20 pp at Iter-5), demonstrating that retrospective credit assignment specifically reinforces iterative debugging under difficult algorithmic constraints.

## Highlights & Insights

- **Critic-Free Retrospective Reinforcement Learning**: Murphy proves that complex agentic self-correction does not inherently mandate learned value networks or auxiliary verifier models; tree-structured reward propagation within standard GRPO suffices to align feedback utilization.
- **Variance-Targeted Post-Rollout Pruning**: Leveraging the mathematical insight that GRPO advantages zero out on uniform reward distributions, InterP prunes uninformative feedback branches prior to backpropagation without truncating the environment exploration horizon.
- **Scaffold-Agnostic Correction Capabilities**: Without any additional fine-tuning, models trained with Murphy maintain substantial improvements across different multi-turn evaluation frameworks (Reflexion, LATS, and DoT), indicating genuine acquisition of feedback-reasoning skills rather than overfitting to specific prompt structures.

## Limitations & Future Work

- **Rollout Generation Overhead**: While InterP accelerates the gradient computation phase by 74.1%, expanding multi-turn rollout trees during forward sampling still incurs noticeable compute and sandbox execution time.
- **Reliance on Deterministic Verifiable Rewards**: The tree expansion and credit propagation formulation relies on deterministic test suites with clear pass/fail feedback; extending Murphy to open-ended dialogue, messy tool interactions, or noisy heuristic environments remains an open challenge.

## Related Work & Insights

- **vs GRPO-MT**: GRPO-MT propagates terminal rewards uniformly across linear interaction sequences, failing to differentiate productive failures from dead-end errors; Murphy constructs tree branches and credits earlier nodes via descendant success.
- **vs $\mu$Code / ReVeal**: $\mu$Code requires an external learned verifier for trajectory filtering, and ReVeal co-trains a self-verification model that doubles training wall-clock time (23 hours vs. 11 hours for Murphy on matched 8×H100 hardware); Murphy maintains architectural simplicity and high throughput.
- **vs TreeGRPO**: TreeGRPO propagates normalized leaf advantages across branching denoising steps in visual diffusion models; Murphy branches on environment execution feedback across multi-turn programming attempts, propagating raw execution rewards prior to local group normalization.

## Rating

- Novelty: ⭐⭐⭐⭐☆ Elegantly integrates tree-structured retrospective credit assignment and variance-based pruning into critic-free GRPO.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 3 model families, 3 standard benchmarks, multiple inference scaffolds, and end-to-end efficiency profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical framing, disciplined mathematical formulations, and compelling ablation insights.
- Value: ⭐⭐⭐⭐⭐ Establishes a minimalist and practical RLVR recipe for post-training multi-turn coding and agentic models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] MARS2: Scaling Multi-Agent Tree Search via Reinforcement Learning for Code Generation](../../ACL2026/code_intelligence/mars2_scaling_multi-agent_tree_search_via_reinforcement_learning_for_code_genera.md)
- [\[ICLR 2026\] Code Aesthetics with Agentic Reward Feedback](../../ICLR2026/code_intelligence/code_aesthetics_with_agentic_reward_feedback.md)
- [\[ICLR 2026\] WebGen-Agent: Enhancing Interactive Website Generation with Multi-Level Feedback and Step-Level Reinforcement Learning](../../ICLR2026/code_intelligence/webgen-agent_enhancing_interactive_website_generation_with_multi-level_feedback_.md)
- [\[NeurIPS 2026\] Veri-Sure: Multi-Agent RTL Code Generation with Temporal Tracing, Slicing and Formal Verification](veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form.md)
- [\[NeurIPS 2026\] Solver-Aware Decompositions for Programming-by-Example: When Dividing Requires Knowing How to Conquer](https://en.papernotes.org/NeurIPS2026/code_intelligence/solver-aware_decompositions_for_programming-by-example_when_dividing_requires_kn/)

</div>

<!-- RELATED:END -->

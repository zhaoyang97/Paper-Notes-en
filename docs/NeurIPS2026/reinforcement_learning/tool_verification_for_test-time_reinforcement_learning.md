---
title: >-
  [Paper Note] Tool Verification for Test-Time Reinforcement Learning
description: >-
  [NeurIPS 2026][Reinforcement Learning][Test-Time Reinforcement Learning] To mitigate false-popular mode collapse in test-time reinforcement learning caused by unverified consensus, T3RL introduces external executable tool verification into weighted majority voting, achieving up to 31.6% relative gain on AIME 2024.
tags:
  - NeurIPS 2026
  - Reinforcement Learning
  - Test-Time Reinforcement Learning
  - Tool Verification
  - Large Language Models
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/tool_verification_for_test-time_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/tool_verification_for_test-time_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# Tool Verification for Test-Time Reinforcement Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2603.02203](https://arxiv.org/abs/2603.02203)  
**OpenReview**: [https://openreview.net/forum?id=Jd7P3rhNnN](https://openreview.net/forum?id=Jd7P3rhNnN)  
**Code**: [https://github.com/mayhugotong/T3RL](https://github.com/mayhugotong/T3RL)  
**Area**: Reinforcement Learning  
**Keywords**: test-time reinforcement learning, tool verification, code execution, false-popular mode collapse, large reasoning models  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/tool_verification_for_test-time_reinforcement_learning/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/tool_verification_for_test-time_reinforcement_learning/)  

## TL;DR
Addressing the vulnerability where majority voting in test-time reinforcement learning (TTRL) collapses into frequent but incorrect answers due to systematic errors, T3RL introduces an external verifier and sandbox code execution to evaluate sampled rollouts, employing verification-weighted voting to establish grounded pseudo-labels and substantially boost reasoning performance with minimal compute overhead.

## Background & Motivation
In recent research, test-time scaling and test-time reinforcement learning (TTRL) have emerged as foundational pillars for recursive self-improving AI and the self-evolution of large reasoning models (LRMs). Operating on unlabeled test inputs without ground-truth supervision, standard TTRL generates multiple candidate rollouts per query, derives a pseudo-label via majority voting (self-consensus) as a proxy for correctness, and applies reinforcement learning algorithms such as GRPO to reinforce outputs matching this consensus. When the ground-truth solution constitutes the dominant mode of the model's sampling distribution, this label-free training signal effectively sharpens output probabilities and enhances test-time performance.

However, relying strictly on self-consensus forms a fragile, closed feedback loop: the model generates candidate answers, tallies votes over its own distribution, and updates its weights using rewards derived entirely from those internal votes. Under complex reasoning tasks or systematic model inductive biases, distinct rollouts frequently fall into identical calculation slips or hallucinations, producing a spurious consensus on an incorrect answer. In these scenarios, unverified majority voting mistakes popularity for ground truth, assigning positive rewards to widespread errors while suppressing correct minority rollouts. This failure mode—termed "false-popular mode collapse"—triggers an escalating feedback loop across iterative RL updates: reinforced wrong answers become increasingly probable in subsequent rollouts, entrenching the model in an uncorrectable echo chamber. Empirical analyses show that the frequency of unverified majority failures escalates dramatically with problem difficulty.

Breaking this closed loop requires grounding the learning process in deterministic external evidence beyond the model's internal sampling distribution. Crucially, structured reasoning domains such as mathematics and logic exhibit a fundamental asymmetry: they are challenging to solve yet straightforward to verify via deterministic computation and constraint checking. The central intuition is therefore to decouple solution generation from verification by introducing an external auditor. **Core idea: integrate an external tool verification mechanism into the aggregation phase of test-time reinforcement learning, compiling candidate reasoning traces into executable code to obtain deterministic execution feedback and reweighting majority voting, thereby converting unlabeled rollouts into verified, high-fidelity synthetic training data on the fly.**

## Method

### Overall Architecture
T3RL aims to prevent false-popular mode collapse during label-free test-time self-improvement by anchoring reward estimation in deterministic external tool execution. Given an unlabeled test prompt $x$, the policy model samples $N$ reasoning rollouts. Rather than performing unweighted majority voting directly, an external LLM verifier compiles the computational logic of each trace into executable code. A deterministic verification tool (such as a sandboxed Python interpreter or an SMT solver) executes the code and provides empirical execution evidence. T3RL then conducts a verification-weighted majority vote to derive a robust consensus pseudo-label $\tilde{y}^*$, which determines the binary reward signal driving policy updates via GRPO.

The architecture decouples the generation of reasoning traces from the mechanics of tool execution, preventing execution errors from polluting the policy rollout. The end-to-end pipeline is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt x"] --> B["Policy Model Sampling<br/>Generate N reasoning rollouts"]
    B --> C["External Verifier Compilation<br/>Extract candidate answer a_i and generate executable code"]
    C --> D["Deterministic Sandbox Execution<br/>Code interpreter executes script and returns output t_i"]
    D --> E["Validity Assessment & Weighted Voting<br/>Compare t_i with a_i and assign vote weight w_i"]
    E --> F["Verification-Aware Consensus & GRPO Update<br/>Form pseudo-label y_star and optimize policy parameters"]
```

### Key Designs

**1. External Verifier Compilation: Generating Executable Verification Code**
Allowing the policy model to invoke tools directly during generation (as in TTRL-Agent) conflates reasoning mistakes with brittle tool-syntax or formatting failures, magnifying noise during reinforcement. T3RL decouples generation from tool use by maintaining a pure-text policy and introducing an external LLM verifier $\mathcal{V}$. For each sampled rollout $y_i$, the verifier extracts the candidate answer $\hat{a}_i = \text{Extract}(y_i)$ and translates the underlying computational rationale into a lightweight, standalone Python script. The verifier's system instructions explicitly enforce independent recomputation: the model is instructed never to assume the rollout is correct and forbidden from hardcoding the candidate answer, treating the reasoning trace merely as a semantic hint to guide programmatic verification against the original problem statement.

**2. Deterministic Sandbox Execution: Gathering Empirical Tool Evidence**
LLM-based self-reflection remains prone to confirmation bias and ungrounded hallucinations. T3RL offloads verification to an external, deterministic tool $\mathcal{T}$ (e.g., a sandboxed Python execution environment or a Z3 SMT solver):
$$t_i = \mathcal{T}(\text{Code}(x, y_i))$$
The sandbox execution introduces minimal overhead (averaging roughly 49 ms per code snippet, accounting for less than 1% of total training time), yet yields unambiguous, objective ground-truth execution results $t_i$. The verifier contrasts $t_i$ against the extracted answer $\hat{a}_i$ to assign a binary validity indicator:
$$v_i = \mathbf{1}[t_i = \hat{a}_i]$$
If execution fails, times out, or produces a discrepancy, $v_i = 0$; the rollout receives $v_i = 1$ only when the code successfully executes and reproduces the candidate answer.

**3. Verification-Weighted Majority Voting: Balancing Diversity with Verification Reliability**
Converting verification into hard filtering (setting weight $\omega \to \infty$ by discarding all unverified rollouts) degrades performance because LLM code generation is imperfect (a 1.5B verifier achieves around 73.2% accuracy), meaning syntactically flawed scripts can inadvertently discard valid solutions. T3RL addresses this with a soft verification-weighted voting mechanism. Unverified rollouts maintain a baseline unit vote mass of 1, whereas verified traces receive an upweighted vote mass of $\omega \ge 1$:
$$w_i = (1 - v_i) \cdot 1 + v_i \cdot \omega$$
The verification-aware consensus pseudo-label $\tilde{y}^*$ is selected by maximizing the cumulative weighted vote mass:
$$\tilde{y}^* = \arg\max_{a \in \mathcal{A}} \sum_{i=1}^N w_i \cdot \mathbf{1}[\hat{a}_i = a]$$
When verified traces carry sufficient cumulative weight, this mechanism decisively flips false-popular unverified consensus answers (achieving flip rates of 5.40% on AIME 2024, 10.75% on AMC, and 12.87% on MATH-500), steering test-time learning away from deceptive modes.

**4. Verification-Aware Consensus & GRPO Optimization**
Grounded by the robust pseudo-label $\tilde{y}^*$, the binary reward for the $i$-th rollout is defined as:
$$r_i^{\text{v}} = \mathbf{1}[\hat{a}_i = \tilde{y}^*]$$
The policy is optimized using the reinforcement learning objective:
$$\max_{\theta} \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \left[ r^{\text{v}}(y, \tilde{y}^*) \right]$$
In practice, optimization is performed via Group Relative Policy Optimization (GRPO). For each test query, 64 responses are initially sampled to estimate the consensus label, after which 32 rollouts are downsampled for policy gradient updates via AdamW with a cosine learning rate schedule. This architecture effectively functions as an online verified synthetic data generator, providing stable gradient updates without requiring ground-truth supervision.

### A Worked Example
Consider a challenging combinatorial counting problem from a competitive math exam:
1. **Sampling Stage**: The policy model generates 16 candidate rollouts. Due to an arithmetic carry error in the final multiplication step, 11 rollouts arrive at an identical incorrect answer $A = 1260$, while 5 rollouts execute the arithmetic correctly to reach $B = 1320$.
2. **Vanilla TTRL Failure**: Under unweighted voting, $A$ wins with 11 votes over $B$'s 5 votes. The system assigns $A$ as the pseudo-label, reinforcing the 11 incorrect traces and penalizing the 5 correct ones, cementing false-popular collapse.
3. **T3RL Intervention**: The verifier translates the counting constraints into a Python script that programmatically enumerates valid permutations. The sandbox executes the code and outputs $t = 1320$.
4. **Verification Evaluation**: The 11 rollouts yielding $A$ fail the execution check ($v = 0$), retaining unit weight $w = 1$. The 5 rollouts yielding $B$ match the execution output ($v = 1$), receiving an upweighted factor $\omega = 5$.
5. **Vote Inversion**: The total vote mass for $A$ is $11 \times 1 = 11$, while the total vote mass for $B$ is $5 \times 5 = 25$. The verification-weighted tally selects $\tilde{y}^* = 1320$ as the pseudo-label, correctly inverting the majority decision and driving positive policy updates.

### Loss & Training
The framework is optimized under GRPO with the following configuration:
- **Optimizer**: AdamW with a cosine learning rate schedule, setting a peak learning rate of $\eta = 5 \times 10^{-7}$.
- **Sampling Protocol**: Vote-then-sample strategy; 64 rollouts are generated for consensus estimation and downsampled to 32 for gradient updates (temperature 0.6, top-$p$ 0.95).
- **Sequence Length**: Policy generation is capped at 2,560 tokens; the verifier code generation is capped at 1,024 tokens (temperature 0.6).
- **Verification Weight**: Hyperparameter $\omega = 5$ (performance remains stable across $\omega \in [2, 10]$).
- **Training Epochs**: Scaled by dataset size: 10 episodes for MATH-500, 30 episodes for AMC, and 80 episodes for AIME 2024 on 8 NVIDIA A100 GPUs.

## Key Experimental Results

### Main Results
T3RL is evaluated across five language models spanning mathematical specialization, vanilla foundation architectures, and instruction tuning across 1B to 4B parameters. Performance is measured using Pass@1 (averaged across 16 independent evaluations for AIME 2024 and 4 runs for AMC and MATH-500).

| Model / Architecture | Method | AIME 2024 | AMC | MATH-500 | Average (Avg) |
|---|---|---|---|---|---|
| **Qwen-2.5-Math-1.5B** | Base Model | 7.7 ± 2.0 | 28.6 ± 4.5 | 32.7 ± 2.7 | 23.0 ± 1.9 |
| Qwen-2.5-Math-1.5B | w/ TTRL | 15.8 ± 2.1 | 48.9 ± 1.6 | 73.0 ± 3.8 | 45.9 ± 1.5 |
| Qwen-2.5-Math-1.5B | **w/ T3RL (Ours)** | **20.8 ± 1.6** | **50.9 ± 2.7** | **74.6 ± 3.2** | **48.8 ± 1.5** |
| **Qwen-2.5-1.5B (Vanilla)** | Base Model | 0.2 ± 1.2 | 0.6 ± 2.2 | 7.7 ± 2.0 | 2.8 ± 1.1 |
| Qwen-2.5-1.5B | w/ TTRL | 3.5 ± 1.2 | 28.6 ± 4.5 | 63.2 ± 3.5 | 31.8 ± 1.9 |
| Qwen-2.5-1.5B | **w/ T3RL (Ours)** | **4.1 ± 1.2** | **30.7 ± 3.7** | **65.0 ± 2.1** | **33.3 ± 1.5** |
| **Qwen-3-4B (Vanilla)** | Base Model | 0.0 ± 0.0 | 12.5 ± 4.4 | 50.4 ± 3.5 | 21.0 ± 1.9 |
| Qwen-3-4B | w/ TTRL | 36.4 ± 1.9 | 71.7 ± 3.0 | 88.4 ± 1.4 | 65.5 ± 1.3 |
| Qwen-3-4B | **w/ T3RL (Ours)** | **40.0 ± 1.6** | **74.2 ± 2.8** | **89.5 ± 1.4** | **67.9 ± 1.2** |
| **Llama-3.2-1B-Instruct** | Base Model | 0.8 ± 0.0 | 4.2 ± 2.6 | 4.4 ± 1.5 | 3.1 ± 1.0 |
| Llama-3.2-1B-Instruct | w/ TTRL | 7.5 ± 2.5 | 16.9 ± 1.6 | 40.0 ± 1.6 | 21.5 ± 1.1 |
| Llama-3.2-1B-Instruct | **w/ T3RL (Ours)** | **8.3 ± 2.4** | **19.9 ± 0.9** | **42.2 ± 2.6** | **23.5 ± 1.2** |
| **Llama-3.2-3B-Instruct** | Base Model | 6.0 ± 1.4 | 19.4 ± 1.8 | 43.9 ± 2.1 | 23.1 ± 1.0 |
| Llama-3.2-3B-Instruct | w/ TTRL | 13.3 ± 3.8 | 31.3 ± 4.0 | 61.6 ± 5.1 | 35.4 ± 2.5 |
| Llama-3.2-3B-Instruct | **w/ T3RL (Ours)** | **17.1 ± 1.2** | **34.2 ± 2.7** | **63.3 ± 3.3** | **38.2 ± 1.5** |

### Ablation Study

#### 1. Ablation of Verifier, Tools, and Weighting Strategy (Qwen-2.5-Math-1.5B)
The table below isolates the individual contributions of text-only verification, sandbox tool execution, and soft vs. hard weighting:

| Config | AIME 2024 | AMC | MATH-500 | Note |
|---|---|---|---|---|
| **Full T3RL Model (External Coder-1.5B + Sandbox)** | **20.8** | **50.9** | **74.6** | Full model with verification weight $\omega = 5$ |
| w/o Tool Execution (LLM verifier only, no sandbox) | 18.3 | 49.8 | 73.8 | Verifier alone lacks deterministic ground truth |
| w/ Self-Verification (Policy model acts as its own verifier) | 16.7 | 49.5 | 73.5 | Gains stem from verification, not cross-model distillation |
| w/ Hard Filtering ($\omega \to \infty$) | 18.8 | 49.1 | 72.8 | Drops rollouts on compilation errors, hurting diversity |
| Baseline: TTRL (No verification, $\omega = 1$) | 15.8 | 48.9 | 73.0 | Unweighted consensus suffers false-popular collapse |
| Baseline: TTRL-Agent (Direct tool execution in rollouts) | 14.2 | 47.1 | 71.5 | Conflates reasoning errors with tool execution failures |

#### 2. MATH-500 Performance Breakdown Across Difficulty Levels (L1: Easiest, L5: Hardest)

| Difficulty Level | Base Model | w/ TTRL | w/ T3RL (Ours) | Relative Gain over TTRL |
|---|---|---|---|---|
| **Level 1** | 25.9 | 95.0 | **95.2** | +0.2% |
| **Level 2** | 33.0 | 88.0 | **88.2** | +0.2% |
| **Level 3** | 36.3 | 85.0 | **87.3** | +2.7% |
| **Level 4** | 32.5 | 69.7 | **72.0** | +3.3% |
| **Level 5** | 22.3 | 47.0 | **49.0** | **+4.3%** |

### Key Findings
- **Universal Superiority on Difficult Tasks**: T3RL outperforms TTRL across all 15 paired benchmark-backbone comparisons. On the hardest competition benchmark, AIME 2024, Qwen-2.5-Math-1.5B improves from 15.8 to 20.8 (+31.6% relative gain) and Llama-3.2-3B-Instruct improves from 13.3 to 17.1 (+28.6% relative gain). The difficulty breakdown on MATH-500 demonstrates that gains scale monotonically with problem difficulty, peaking on Level 5 where long reasoning chains typically accumulate arithmetic drift.
- **Decoupled Verification Outperforms Agentic Tool Calling**: Assigning tools to an external post-hoc verifier (T3RL) significantly outperforms allowing the policy to call tools directly during rollouts (TTRL-Agent, achieving only 14.2 on AIME). TTRL-Agent mixes syntactic coding slips with logical reasoning flaws, generating noisy execution signals that destabilize reinforcement learning.
- **Drastic Training and Inference Compute Efficiency**: T3RL@16 (using only 16 rollouts with tool verification) achieves 20.0 on AIME, outperforming TTRL@64 (15.8) while slashing training tokens by 59.8%, wall-clock training time by 61.3%, and total TFLOPs by 62.5%. During inference, T3RL amortizes verification gains directly into model weights, requiring standard single-pass generation (1,630 tokens/query), whereas inference-time scaling baselines (such as BoN-RR or T1+PRM) consume 96K–243K tokens per query to achieve comparable accuracy.
- **Soft Reweighting Mitigates Verifier Noise**: Sweeping the verification weight $\omega$ reveals that finite values ($\omega \in [2, 10]$) consistently improve accuracy, whereas hard filtering ($\omega \to \infty$) degrades performance due to false rejections from occasional code compilation errors (verifier accuracy is ~73.2%). Soft reweighting gracefully balances verification confidence with sampling diversity.
- **Cross-Domain Generalization to Symbolic Logic**: On non-mathematical Knights-and-Knaves logical puzzles, using an external SMT-LIB2 compiler paired with the Z3 solver elevates model accuracy from 52.13% (base) to 78.50% (+26.38 points), while standard TTRL drops to 48.58%, confirming that the tool-verification paradigm generalizes robustly to symbolic reasoning domains.

## Highlights & Insights
- **Reinterpreting Test-Time RL as Online Verified Data Synthesis**: Rather than viewing test-time RL as a closed self-consistency search, T3RL treats the pipeline as an online data synthesizer that pairs ungrounded reasoning rollouts with deterministic execution checks, effectively creating verified labeled training instances on the fly.
- **Noise-Tolerant Soft Consensus**: By acknowledging that neural code generators are inherently noisy, T3RL avoids brittle binary pruning in favor of a soft-weighted aggregation scheme, providing enough leverage to flip false majorities while preserving exploration entropy.
- **Amortizing Test-Time Verification Compute**: Instead of paying massive per-query computational costs during inference via repetitive search and reranking, T3RL incorporates verification feedback into model weights during test-time adaptation, enabling $\mathcal{O}(1)$ inference efficiency.

## Limitations & Future Work
- **Reliance on Deterministic Verifiability**: The framework is bounded by tasks that admit deterministic, programmatic verification (e.g., math calculations, code execution, formal logic). Applying T3RL to open-ended generation, creative writing, or soft commonsense reasoning remains challenging without reliable external checkers.
- **Sensitivity to Verifier Capacity Thresholds**: Using an underpowered verifier (such as Qwen-Coder-0.5B) degrades performance below standard TTRL (Table 8). Weak verifiers frequently fail instruction following, hallucinating hardcoded print statements or syntax errors that inject noise into the reward signal.
- **Scaling to Multi-Step Interactive Tools**: The current framework primarily explores single-turn Python execution and SMT verification; extending the verification layer to multi-turn tool loops, interactive web environments, and physical simulation engines represents an important future direction.

## Related Work & Insights
- **vs TTRL (Zuo et al., 2025)**: TTRL relies purely on unverified majority voting to construct pseudo-labels, making it vulnerable to false-popular mode collapse on difficult benchmarks; T3RL integrates external executable feedback into a weighted voting mechanism, stabilizing online RL dynamics.
- **vs Test-Time Scaling with Verifiers (BoN-RR, T1, ToolVerifier)**: Prior tool-assisted methods operate predominantly as inference-time rerankers, requiring hundreds of thousands of forward tokens per evaluation instance; T3RL amortizes verification compute into policy parameters through online RL, achieving $\mathcal{O}(1)$ inference cost.
- **vs Agentic Policy Training (TTRL-Agent / ToRA)**: Direct policy tool-use often conflates environment interaction errors with mathematical reasoning failures; T3RL preserves a pure reasoning policy while restricting tools to an objective post-hoc auditing role.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Introduces external executable verification into test-time RL pseudo-labeling, providing an elegant solution to false-popular mode collapse.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 5 heterogeneous backbone models, multiple competition-level math benchmarks, symbolic logic tasks, and compute-cost analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured narrative, lucid problem formulation, intuitive diagrams, and transparent failure-mode analysis.
- Value: ⭐⭐⭐⭐⭐ Offers a practical, high-efficiency paradigm for reliable online adaptation and recursive self-improvement in large reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning](test-time_gradient_guidance_of_flow_policies_in_reinforcement_learning.md)
- [\[ICML 2025\] ReVISE: Learning to Refine at Test-Time via Intrinsic Self-Verification](../../ICML2025/reinforcement_learning/revise_learning_to_refine_at_test-time_via_intrinsic_self-verification.md)
- [\[ACL 2026\] SCRL: What If Consensus Lies? Selective-Complementary Reinforcement Learning at Test Time](../../ACL2026/reinforcement_learning/what_if_consensus_lies_selective-complementary_reinforcement_learning_at_test_ti.md)
- [\[NeurIPS 2026\] One More Time: Revisiting Neural Quantum States from a Reinforcement Learning Perspective](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/one_more_time_revisiting_neural_quantum_states_from_a_reinforcement_learning_per/)
- [\[NeurIPS 2026\] DiPO: Disentangled Perplexity Policy Optimization for Fine-grained Exploration-Exploitation Trade-Off](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/dipo_disentangled_perplexity_policy_optimization_for_fine_grained_exploration_ex/)

</div>

<!-- RELATED:END -->

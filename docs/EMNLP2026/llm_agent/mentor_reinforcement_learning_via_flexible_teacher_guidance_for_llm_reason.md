---
title: >-
  [Paper Note] MENTOR: Reinforcement Learning via Flexible Teacher Guidance for LLM Reasoning
distinctions: [Oral]
description: >-
  [EMNLP 2026][LLM Agent][Tool-Integrated Reasoning] Addressing the dilemma between uninformative outcome signals and overly restrictive trajectory replication in tool-use distillation, MENTOR introduces an on-policy reinforcement learning framework with flexible, set-based teacher alignment and strict execution verification, significantly improving out-of-domain reasoning and tool generalization for small language models.
tags:
  - "EMNLP 2026"
  - "LLM Agent"
  - "Tool-Integrated Reasoning"
  - "Policy Distillation"
  - "Reinforcement Learning"
  - "Flexible Rewards"
  - "Small Language Models"
date: "2026-11-10"
content_hash: "0000000000000000"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/mentor_reinforcement_learning_via_flexible_teacher_guidance_for_llm_reason/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/mentor_reinforcement_learning_via_flexible_teacher_guidance_for_llm_reason/) for clean math rendering, diagrams, and cross-venue search.

# MENTOR: Reinforcement Learning via Flexible Teacher Guidance for LLM Reasoning

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1286/)  
**Code**: [https://github.com/choics2623/MENTOR-RL/](https://github.com/choics2623/MENTOR-RL/)  
**Area**: LLM Agent  
**Keywords**: Tool-Integrated Reasoning, Policy Distillation, Reinforcement Learning, Flexible Rewards, Small Language Models  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/mentor_reinforcement_learning_via_flexible_teacher_guidance_for_llm_reason/](https://en.papernotes.org/EMNLP2026/llm_agent/mentor_reinforcement_learning_via_flexible_teacher_guidance_for_llm_reason/)  

## TL;DR
Addressing the dilemma between uninformative outcome signals and overly restrictive trajectory replication in tool-use distillation, MENTOR introduces an on-policy reinforcement learning framework with flexible, set-based teacher alignment and strict execution verification, significantly improving out-of-domain reasoning and tool generalization for small language models.

## Background & Motivation
Integrating large language models (LLMs) with external tools such as code interpreters, calculators, and retrieval APIs has become a primary paradigm for solving complex multi-step reasoning tasks. However, the prohibitive inference costs and computational demands of frontier models with hundreds of billions of parameters severely hinder their deployment in resource-constrained, latency-sensitive, and on-device environments. This friction has motivated a substantial research effort aimed at distilling tool-use capabilities from advanced LLMs into compact small language models (SLMs). Historically, knowledge distillation has relied predominantly on supervised fine-tuning (SFT) through off-policy imitation, training students to strictly replicate static teacher-generated trajectories. Yet due to their limited representational capacity, SLMs trained via rigid token-level matching tend to memorize surface-level trajectory distributions rather than internalizing the underlying strategic planning logic, rendering them fragile when encountering out-of-domain (OOD) tasks or novel tools.

To overcome the inherent limitations of static imitation, reinforcement learning (RL) provides an interactive trial-and-error alternative where models refine their policies dynamically through feedback from the tool environment. Nonetheless, formulating reward signals for capacity-limited SLMs poses a critical dilemma. On one hand, sparse, outcome-only rewards provide feedback solely upon final task success; in complex action spaces, this faint guidance frequently causes SLMs to fail early in exploration and adopt degenerate, tool-avoidant policies. On the other hand, enforcing rigid trajectory matching—as seen in prior frameworks like ToolRL—requires position-wise alignment of actions, parameters, and invocation sequences against teacher traces. This excessive optimization constraint overwhelms the SLM's limited capacity, severely penalizing benign variations in problem-solving and triggering an escalating cascade of invalid tool invocations.

Empirical investigation into SLM exploration reveals that this performance disparity stems not from an unwillingness to invoke tools—SLMs often call tools at higher frequencies than LLMs—but from a severe lack of execution resilience. While a large teacher model easily recovers from an execution error with negligible performance drop, a single malformed tool call causes an SLM's accuracy to plunge by nearly thirty percentage points, trapping the model in destructive loops of self-doubt and erroneous re-verification. Consequently, effective policy distillation requires moving beyond literal action cloning toward structural flexibility that accommodates the model's operational boundaries while maintaining process guidance. **Core idea: replace rigid sequential trajectory imitation with a set-based flexible teacher-alignment reward, pairing high-level strategic guidance with rigorous tool-execution validation within an on-policy GRPO framework to steer small models toward resilient and generalizable tool-use reasoning.**

## Method

### Overall Architecture
MENTOR is an on-policy reinforcement learning distillation framework designed for tool-integrated reasoning (TIR). Given an instruction-guided problem dataset, the framework first employs a capable thinking teacher model (Qwen3-235B-Thinking) to generate solution trajectories, filtering for instances where the teacher reaches the ground-truth outcome. The student model then engages in on-policy exploration by generating groups of rollout trajectories for each problem. Rather than computing token-level logit losses or enforcing strict position-wise sequence matching, MENTOR evaluates each student rollout via a composite reward function balancing task correctness, strategic tool set alignment, and execution validity, subsequently updating the student policy through Group Relative Policy Optimization (GRPO).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query and Instructions"] --> B["Reference Trajectory Generation<br/>Teacher generates verified execution paths"]
    A --> C["On-Policy Group Rollouts<br/>Student samples G candidate trajectories"]
    B --> D["Flexible Set-Based Alignment<br/>Compare tool sets regardless of execution order"]
    C --> D
    C --> E["Tool Call Execution Validation<br/>Detect sandbox errors and malformed calls"]
    C --> F["Final Answer Correctness Check<br/>Compare student outcome with ground truth"]
    D --> G["Composite Reward Computation<br/>Weighted integration of correctness alignment validity"]
    E --> G
    F --> G
    G --> H["Group Advantage and Masked Policy Update<br/>GRPO optimization with environment observation masking"]
```

### Key Designs
**1. Flexible Set-Based Alignment: Rigid sequence matching suffocates exploratory autonomy -> Unordered tool-set equivalence reward -> Balances strategic guidance with reasoning path diversity**

Prior trajectory-matching RL methods force the student to duplicate the exact sequential ordering and token format of the teacher's tool calls. However, many valid mathematical and analytical reasoning paths admit multiple equivalent action sequences (such as executing two independent intermediate calculations in reverse order). Imposing position-wise constraints penalizes viable solutions and unnecessarily restricts the student's optimization landscape. To resolve this, MENTOR introduces the teacher-alignment reward $R_a$, which assesses tool usage as an unordered set. By extracting the set of unique tools invoked by the student $S(\tau^{(s)}) = \{t \mid t \in \tau^{(s)}\}$ and comparing it to the teacher's set $S(\tau^{(t)})$, the reward awards full credit whenever the student discovers and executes the same core set of tools:
$$R_a = \mathbb{I}\left[ S(\tau^{(s)}) = S(\tau^{(t)}) \right]$$
This binary set-matching formulation shifts the distillation focus to high-level strategic tool selection. It permits trajectory variations, parameter permutations, and non-penalized benign tool repetitions, providing an explicit and informative guidance signal that directs the student model toward optimal tool choice without imposing the burden of literal imitation.

**2. Tool Call Execution Validation: Execution errors trigger catastrophic re-verification cascades -> Binary sandbox validation reward -> Eradicates malformed syntax and invalid parameters**

A critical vulnerability of capacity-limited SLMs is their fragile error recovery: whereas teacher models self-correct upon tool syntax errors, a single invalid invocation causes an SLM's accuracy to collapse from 73.2% to 43.4% as the model enters redundant, conflicting verification loops. When order constraints are relaxed, it is imperative to enforce strict execution viability. The tool validation reward $R_v$ monitors the remote execution sandbox across the entire student trajectory $\tau^{(s)}$, granting positive reinforcement only if every invoked tool executes successfully without raising syntax, argument mismatch, or runtime exceptions:
$$R_v = \mathbb{I}\left[ \forall o^{(s)} \in \tau^{(s)}, o^{(s)} \text{ is valid} \right]$$
By penalizing malformed calls directly during the early rollouts of RL training, $R_v$ rapidly suppresses non-executable tool generation, guiding the model toward clean execution syntax and preventing downstream reasoning corruption.

**3. Balanced Composite Process Reward: Objective imbalance induces policy drift and collapse -> Multi-dimensional normalized weighting scheme -> Stabilizes training dynamics and cross-domain generalization**

In multi-reward policy optimization, disproportionate component weighting leads to pathological behaviors: over-weighting correctness results in tool avoidance, excessive alignment stifles task utility, and omitting validation leads to runaway execution failures. MENTOR balances these competing demands through a unified composite formulation $R(O^{(s)}, O^{(t)}) = w_c R_c + w_a R_a + w_v R_v$, where $R_c = \mathbb{I}[\hat{y}^{(s)} = \hat{y}^{(t)}]$ assesses final answer correctness against ground truth. Through comprehensive sensitivity sweeps, MENTOR identifies $(w_c, w_a, w_v) = (0.7, 0.3, 0.1)$ as the optimal operating balance. Here, $w_c = 0.7$ drives task success, a moderated $w_a = 0.3$ avoids the classical alignment-utility degradation trade-off, and a modest $w_v = 0.1$ effectively eliminates execution errors without making the agent overly conservative.

### Loss & Training
Policy optimization is performed using Group Relative Policy Optimization (GRPO), eliminating the need for an explicit value critic. For each input problem $x_i$, the previous student policy $\pi_{\text{old}}$ generates a group of $G=10$ rollouts $\{O^{(s)}_j\}_{j=1}^G$. The composite reward is computed for each rollout and normalized across the group to calculate relative advantages $\hat{A}_{j,k}$. The optimization objective incorporates clipped importance sampling and a KL penalty relative to the initial reference policy $\pi_{\text{ref}}$:
$$J_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{j=1}^G \left( \frac{1}{\sum_{k} I(\tau_{j,k})} \sum_{k=1}^{|\tau_j^{(s)}|} \min\left( r_{j,k}(\theta) \hat{A}_{j,k}, \text{clip}(r_{j,k}(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_{j,k} \right) I(\tau_{j,k}) \right) - \beta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) \right]$$
where $r_{j,k}(\theta) = \frac{\pi_\theta(\tau_{j,k} \mid \tau_{j,<k}, x_i)}{\pi_{\text{old}}(\tau_{j,k} \mid \tau_{j,<k}, x_i)}$, clipping threshold $\epsilon = 0.2$, and $\beta = 0.001$. Crucially, an indicator function $I(\tau_{j,k})$ implements exact loss masking: gradients are accumulated strictly over tokens generated by the language model (reasoning thoughts and tool-call invocations, where $I=1$), while tokens returned by the tool execution environment (tool outputs and sandbox observations, where $I=0$) are completely masked out.

## Key Experimental Results

### Main Results
Experiments were conducted on an 8× NVIDIA H100 (80GB) node using Qwen3-235B-Thinking as the teacher across four student models from the Qwen2.5 (1.5B, 7B) and Qwen3 (1.7B, 8B) series. The evaluation spans six in-domain mathematical reasoning benchmarks along with the Berkeley Function Calling Leaderboard (BFCL-v4) and multi-hop retrieval-augmented generation (RAG) benchmarks for out-of-domain tool evaluation.

| Model & Scale | Method | Math In-Domain (Acc %) | BFCL-v4 OOD Tools (Acc %) | RAG OOD Retrieval (EM %) | Alignment Score (AS) |
|---|---|---|---|---|---|
| **Qwen3-235B** | Teacher (Thinking) | 52.06 | 50.13 | 39.57 | 100.0 |
| **Qwen2.5-1.5B** | Vanilla | 1.70 | 24.00 | 1.66 | - |
| | SFT | 3.17 | 24.59 | 2.43 | - |
| | Outcome-based RL | 6.69 | 25.12 | 7.59 | - |
| | Strict RL | 6.95 | 24.85 | 6.39 | - |
| | **MENTOR (Ours)** | **9.89** | **25.70** | **8.39** | - |
| **Qwen2.5-7B** | Vanilla | 21.32 | 26.38 | 14.05 | 74.20 |
| | SFT | 22.48 | 26.50 | 14.57 | 78.60 |
| | Outcome-based RL | 26.13 | 32.94 | 18.89 | 82.51 |
| | Strict RL | 26.64 | 33.15 | 19.10 | 85.87 |
| | **MENTOR (Ours)** | **28.63** | **33.52** | **20.73** | **88.63** |
| **Qwen3-1.7B** | Vanilla | 33.37 | 29.81 | 16.53 | - |
| | SFT | 36.34 | 30.13 | 17.45 | - |
| | Outcome-based RL | 38.62 | 30.65 | 18.18 | - |
| | Strict RL | 38.94 | 30.95 | 18.42 | - |
| | **MENTOR (Ours)** | **40.90** | **31.20** | **19.23** | - |
| **Qwen3-8B** | Vanilla | 39.12 | 41.35 | 31.83 | - |
| | SFT | 41.47 | 42.16 | 34.14 | - |
| | Outcome-based RL | 45.19 | 42.78 | 34.81 | - |
| | Strict RL | 45.77 | 42.95 | 34.66 | - |
| | **MENTOR (Ours)** | **48.26** | **43.39** | **35.44** | - |

### Ablation Study
The ablation study on Qwen2.5-7B evaluates the role of individual reward components, reward weight sensitivities, and alternative teacher-alignment formulations.

| Configuration / Alignment Variant | Math Overall (Acc %) | BFCL-v4 Overall (Acc %) | RAG Overall (EM %) | Alignment Score (AS) | Note |
|---|---|---|---|---|---|
| (1) $R_c$ (Outcome-based RL) | 25.94 | 30.71 | 18.22 | 82.51 | Sparse reward leads to tool avoidance and low usage |
| (2) $R_c + R_v$ | 26.71 | 30.58 | 8.61 | 81.70 | Validation suppresses errors but lacks strategic guidance |
| (3) $R_a + R_v$ | 24.63 | 26.91 | 14.02 | 78.66 | Omits correctness signal, damaging task performance |
| (4) $R_c + R_{\text{strict format}}$ (Strict RL) | 26.37 | 29.92 | 15.61 | 86.28 | Rigid sequence matching impairs OOD adaptability |
| (5) $R_c + R_{\text{strict format}} + R_v$ | 26.82 | 30.47 | 18.19 | 85.87 | Adding validity to strict RL yields marginal gains |
| **(6) $R_c + R_a + R_v$ (MENTOR)** | **27.95** | **31.52** | **21.08** | **88.63** | Full model achieves optimal performance and alignment |
| *Ordered matching* | 26.98 | 30.21 | 19.48 | - | Preserves sequential order, penalizing valid permutations |
| *Multiset matching* | 27.21 | 30.74 | 20.18 | - | Enforces exact invocation counts, over-constraining rollouts |
| *Recall-only* | 27.05 | 30.49 | 19.96 | - | Fails to penalize unnecessary or redundant tool calls |
| *F1 (graded set)* | 27.43 | 31.04 | 20.61 | - | Partial credit softens pressure to recover key tools |

### Key Findings
- **High Correlation Between Policy Alignment and Generalization**: A strong positive correlation (Pearson $r = 0.85$) exists between downstream task accuracy and the alignment score (AS). While Strict RL attains relatively high AS, its rigid constraints yield diminishing returns on out-of-domain tasks. MENTOR achieves both the highest alignment (88.63) and superior OOD performance, surpassing Strict RL by +2.89% on RAG.
- **Validation Reward Eliminates Cascading Failures**: Configurations lacking the validation reward $R_v$ (Settings 1 and 4) suffer from persistent, unstable execution error rates throughout training. Introducing $R_v$ rapidly suppresses invalid tool calls to near zero within 20 steps, preventing the catastrophic error cascades that typically cripple SLM reasoning.
- **Superiority of Unordered Set Matching**: Across alternative flexible formulations, binary set matching consistently outperforms multiset, ordered, and recall-only variants. This confirms that small models benefit most from mastering which core tools to select rather than being micromanaged on call order or repetition counts.

## Highlights & Insights
- **From Token Replication to Strategic Guidance**: Conventional SFT enforces strict logit matching over static demonstration paths, whereas MENTOR decouples high-level tool selection from microscopic generation, providing flexible process-aware guidance that respects the capacity limits of small models.
- **Robust Zero-Shot Transfer Across Tool Modalities**: Models trained purely on mathematical reasoning with a calculator sandbox smoothly generalize to out-of-domain retrieval APIs (RAG) and multi-turn function calling (BFCL-v4), demonstrating that strategic tool selection and error avoidance constitute a universal, transferable meta-skill.
- **High Computational Efficiency for Practical Deployment**: MENTOR requires only a one-time generation of 1.27k teacher trajectories (taking ~1 hour), while the per-step overhead of set comparison and sandbox execution checks is practically negligible relative to RL rollouts, providing a highly cost-effective pipeline for distilling on-device agent capabilities.

## Limitations & Future Work
- **Cold-Start Dependency on Non-Reasoning Backbones**: The primary experiments rely on the Qwen family, whose reasoning-oriented pretraining provides basic tool-calling format adherence. When extending to general non-reasoning backbones (e.g., LLaMA), a brief SFT warm-up is required to ground the tool-call syntax before RL can take effect.
- **Controlled Sandboxes vs. Open Interactive Environments**: The framework is validated in controlled environments with deterministic tool feedback. Extending MENTOR to open-ended interactive environments (e.g., web navigation, desktop GUIs, or operating system control) will require integrating state tracking, long-horizon error recovery, and environmental perceptual grounding.
- **Suboptimality of Teacher References**: Trajectory filtering currently considers only final answer correctness. If teacher demonstrations contain inefficient, redundant tool invocations, the student may internalize these suboptimal patterns; future iterations could incorporate Pareto-optimal efficiency penalties.

## Related Work & Insights
- **vs Supervised Fine-Tuning (e.g., ToRA, ToolLlama)**: SFT relies on off-policy behavioral cloning, causing SLMs to memorize static token distributions and fail under distribution shifts; MENTOR uses on-policy RL to internalize adaptive planning through trial and error.
- **vs Outcome-Based RL (e.g., ReTool)**: Relying exclusively on final answer correctness creates an initial exploration bottleneck where capacity-limited models drift toward tool avoidance; MENTOR provides teacher-guided process rewards to sustain active tool engagement.
- **vs Strict Trajectory RL (e.g., ToolRL)**: Rigid sequential matching over-constrains policy exploration and triggers high execution error rates; MENTOR balances exploration autonomy with execution resilience via set-based matching and validation rewards.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pinpoints the core reward dilemma in SLM tool use and presents an elegant, set-based flexible reward framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across four model scales, in-domain math, out-of-domain function calling, RAG, extensive reward ablations, and cross-model family validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition with excellent progression from failure mode analysis to methodological formulation and empirical validation.
- Value: ⭐⭐⭐⭐⭐ Highly actionable and computationally efficient recipe for building robust, compact tool-integrated agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] On Information Self-Locking in Reinforcement Learning for Active Reasoning of LLM Agents](../../ICML2026/llm_agent/on_information_self-locking_in_reinforcement_learning_for_active_reasoning_of_ll.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] APEx: Distillation of Agent Procedural Experience for Adaptive Deep Research Question Answering
description: >-
  [EMNLP 2026][LLM Agent][Procedural Experience Distillation] APEx builds a hierarchical experience framework decoupling instance traces from category procedural skills, optimized via three-stage alternating GRPO and skill-guided test-time RL for deep research QA.
tags:
  - EMNLP 2026
  - LLM Agent
  - Procedural Experience Distillation
  - Test-Time Reinforcement Learning
  - Deep Research Agent
date: 2026-11-10
content_hash: 16c5474553c4a45a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/apex_distillation_of_agent_procedural_experience_for_adaptive_deep_research_q/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/apex_distillation_of_agent_procedural_experience_for_adaptive_deep_research_q/) for clean math rendering, diagrams, and cross-venue search.

# APEx: Distillation of Agent Procedural Experience for Adaptive Deep Research Question Answering

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1105/)  
**Code**: [https://github.com/J-Ding519/APEx](https://github.com/J-Ding519/APEx)  
**Area**: LLM Agent  
**Keywords**: Deep Research Agents, Procedural Experience Distillation, Three-Stage Alternating GRPO, Test-Time Reinforcement Learning, Hierarchical Memory  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/apex_distillation_of_agent_procedural_experience_for_adaptive_deep_research_q/](https://en.papernotes.org/EMNLP2026/llm_agent/apex_distillation_of_agent_procedural_experience_for_adaptive_deep_research_q/)  

## TL;DR
APEx establishes a hierarchical experience framework that decouples instance trajectories from category-level procedural skills, optimizing an Executor-Distiller-Planner loop via three-stage alternating GRPO and skill-guided test-time RL to beat closed-source frontiers on deep research benchmarks.

## Background & Motivation
Deep research agents (DRAs) augment large language models with external search engines, image analysis tools, and computational calculators to resolve open-ended, long-horizon research inquiries through multi-turn iterative reasoning. While multi-step tool orchestration and dynamic information gathering are central to deep research, agents operating without persistent learning mechanisms consistently repeat historical failures, execute redundant queries, and easily get derailed by noisy intermediate search findings. Without effective experience accumulation and transfer, even capable foundation models fail to build upon past successes in complex research workflows.

To equip agents with continuous learning capabilities, prior approaches have explored episodic, reflective, and procedural memory mechanisms. Episodic memory retains raw execution trajectories and retrieves full interaction logs; however, these traces are verbose, task-specific, and noisy, overwhelming the decision context and forcing the model to infer general strategies under strict context budgets. Reflective memory compresses past interactions into natural language summaries, yet these summaries are typically generated via rigid hand-crafted prompts and lack explicit optimization toward downstream planning utility. Meanwhile, existing procedural memory systems treat reusable skills as passive, external static documentation rather than dynamic policy priors that actively steer inference-time parameter updates. Consequently, conventional agent memory remains a one-way retrieval artifact rather than a self-evolving closed loop.

The core tension lies in the mismatch between verbose, task-bound interaction logs and the need for compact, generalizable procedural guidance that directly guides parametric policy adaptation. **Core idea: APEx introduces a hierarchical experience utilization framework that decouples history into concrete instance-level memories and abstract category-level procedural skills, orchestrates an Executor-Distiller-Planner loop via three-stage alternating GRPO, and regularizes test-time reinforcement learning with distilled procedural skills to enable ground-truth-free policy self-improvement.**

## Method

### Overall Architecture
The APEx framework integrates four foundational pillars: a hierarchical experience memory bank (Memory), an experience-to-action multi-agent pipeline (Framework), a three-stage alternating policy optimization paradigm (Optimization), and skill-guided test-time reinforcement learning (TTRL).

When presented with an open-ended research query $q$, the system routes the query into a predefined category-modality bucket. It performs dual-channel retrieval to fetch instance-level trajectory memories $R_M(q)$ (partitioned into verified successes and failures) alongside category-level procedural skills $R_S(q)$, constructing a structured context $E(q) = R_S(q) \oplus R_M(q)$. Conditioned on $q$ and $E(q)$, the Planner $\pi_{\text{plan}}^\psi$ produces an initial atomic action plan. The Executor $\pi_{\text{exec}}^\theta$ executes multi-turn tool interactions according to this plan to obtain an execution trajectory and answer. The Planner then inspects the execution trace to decide whether replanning is warranted. Following task completion, successful and failed trajectories are consolidated into instance-level memory, and when sufficient evidence accumulates, the Distiller $\pi_{\text{dist}}^\phi$ evolves category-level skills. The overarching pipeline is shown below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query q & Modality"] --> B["Dual-Channel Hierarchical Retrieval & Confidence Gating<br/>Fetch Instance Traces & Procedural Skills"]
    B --> C["Planner Strategic Plan Generation<br/>Grounding on Recommended Steps & Failure Pitfalls"]
    C --> D["Executor Multi-Turn Tool Orchestration<br/>Text/Image Multi-Source Tool Calling"]
    D --> E["Reflection Decision & Dynamic Replanning<br/>Inspect Trace to Terminate or Revise Plan"]
    E --> F["Procedural Skill Evolution & Distillation<br/>Synthesize/Refine/Create/Skip Operations"]
    F --> G["No-Ground-Truth Multi-Judge Test-Time Self-Evolution<br/>Skill-Alignment Regularization Updates Planner"]
    G --> H["Output Verified Research Answer & Updated Memory"]
```

### Key Designs

**1. Dual-Channel Hierarchical Retrieval & Confidence Gating: Mitigating Context Bloat and Noise in Flat Memory**
Flat episodic memory systems directly dump verbose interaction logs into the agent's context, causing severe attention degradation. APEx structures experience into complementary tiers: instance-level memories $m_i = (q_i, \xi_i, y_i, w_i)$ storing query $q_i$, workflow summary $\xi_i$, correctness outcome $y_i \in \{\text{correct}, \text{incorrect}\}$, and historical win rate $w_i$; and category-level skills $s_{c,d} = (P_{c,d}, F_{c,d}, w_{c,d}, n_{c,d}, \text{desc}_{c,d})$ abstracting recommended plan steps $P_{c,d}$, common failure pitfalls $F_{c,d}$, supporting evidence count $n_{c,d}$, and skill win rate $w_{c,d}$. During instance retrieval, APEx computes a dual-channel similarity score across query text and image captions weighted with past win rate: $f(q, m_i) = \alpha \cdot \text{sim}_{\text{norm}}(q, m_i) + (1-\alpha) w_i$, retrieving top-$k$ successful and failed trajectories separately to expose both proven patterns and cautionary traps. For category-level skills, injection into the Planner context is strictly gated by skill confidence:
$$\gamma_{c,d} = w_{c,d} \cdot \min\left(\frac{n_{c,d}}{N_{\text{threshold}}}, 1\right)$$
Only skills exceeding a threshold $\gamma_{c,d} > \epsilon_s$ ($\epsilon_s = 0.1, N_{\text{threshold}} = 10$) are injected, ensuring that premature or unreliable rules do not pollute planning while drastically trimming token consumption.

**2. Planner Strategic Plan Generation: Bridging Abstract Procedures to Actionable Execution**
Without disciplined procedural guidance, agents attempting complex deep research frequently execute disorganized, myopic queries. The Planner $\pi_{\text{plan}}^\psi$ ingests the structured context $E(q)$ to generate an atomic, step-by-step action plan $p_1$ specifying precise tool intents, logical deductions, and fact-checking actions. The Planner is trained via Group Relative Policy Optimization (GRPO) through a complete plan-execute-evaluate-replan trajectory with a composite reward:
$$R_{\text{plan}} = \alpha_1 R_{\text{acc}}(\hat{y}_2) + \alpha_2 R_{\text{acc}}(\hat{y}_1) + \alpha_3 R_{\text{fmt}} + \alpha_4 R_{\text{dec}}$$
Here, $R_{\text{dec}}$ evaluates the binary replanning decision $d \in \{0, 1\}$, explicitly rewarding the Planner for terminating when the initial execution succeeds and triggering a targeted revised plan $p_2$ when the initial attempt fails. This internalizes strategic reflection directly into the Planner's parametric knowledge.

**3. Executor Multi-Turn Tool Orchestration: Enforcing Action Validity and Syntactic Rigor**
To navigate diverse multimodal web environments, the Executor leverages Qwen2.5-VL-7B as its backbone to interact with offline text retrieval and visual similarity search engines. To prevent premature hallucinated answers and avoid infinite unproductive tool-calling loops, the Executor's GRPO objective incorporates task accuracy, valid tool invocation, and format compliance:
$$R_{\text{exec}}(\tau) = \lambda_1 R_{\text{acc}}(\tau) + \lambda_2 R_{\text{tool}}(\tau) + \lambda_3 R_{\text{fmt}}(\tau)$$
The tool-use reward $R_{\text{tool}}(\tau) = \frac{1}{|V|} \sum_{v \in V} \mathbb{I}[\exists t_{\text{valid}} \in v]$ verifies that each segment $v$ partitioned by replanning boundaries contains at least one valid tool call, while $R_{\text{fmt}}$ enforces strict tagging across `<think>`, `<tool_call>`, and `<answer>` blocks to ensure robust execution across long trajectories.

**4. Procedural Skill Evolution & Distillation: Rewarded Synthesis Beyond Fixed Prompts**
Standard reflective agents rely on heuristic prompt templates to summarize errors, which fail to generalize across task instances or reflect downstream planning value. In APEx, the Distiller $\pi_{\text{dist}}^\phi$ is formulated as an autonomous parametric policy taking accumulated memories $M_t^{c,d}$ and previous skill $s_t^{c,d}$ to output an operation $o \in \{\text{synthesize}, \text{refine}, \text{create}, \text{skip}\}$ and an updated structured JSON skill document $s_{t+1}^{c,d}$. Its training is guided by multi-faceted distillation rewards:
$$R_{\text{dist}}(o, s_{t+1}^{c,d}) = \mu_1 R_{\text{quality}}(s_{t+1}^{c,d}) + \mu_2 R_{\text{fmt}}(s_{t+1}^{c,d}) + \mu_3 R_{\text{evolve}}(o, s_{t+1}^{c,d}, s_t^{c,d})$$
The evolution reward $R_{\text{evolve}}$ enforces conservative editing principles: successful trajectories act as invariants preserving validated steps, failed trajectories pinpoint specific repair targets, and existing pitfalls remain intact unless proven obsolete.

**5. No-Ground-Truth Multi-Judge Test-Time Self-Evolution: Preventing Unsupervised Adaptation Drift**
During test-time deployment on novel, unlabeled research problems, agents lack ground-truth supervision. Direct pseudo-labeling via majority voting frequently locks models onto degenerate solutions. APEx introduces a multi-judge evaluation committee: Evaluator $E_1$ checks reasoning consistency and logical progression, Evaluator $E_2$ checks factual grounding against retrieved trajectory evidence to penalize hallucination, and Evaluator $E_3$ verifies answer validity and completeness. An Arbiter $A$ synthesizes these assessments into a composite score $R_{\text{nogt}}$. To anchor online policy updates against catastrophic drift, APEx incorporates a skill-alignment regularization reward $R_{\text{align}} = \mathcal{J}_{\text{align}}(p, P_{c,d}, F_{c,d})$ assessing whether the generated plan conforms to proven procedures while dodging known pitfalls:
$$R_{\text{final}} = (1 - \lambda_s) R_{\text{nogt}} + \lambda_s R_{\text{align}}, \quad \lambda_s = \lambda_{\text{base}} \cdot w_{c,d} \cdot \min\left(\frac{n_{c,d}}{N_{\text{threshold}}}, 1\right)$$
For mature skills with high confidence and extensive historical backing, a skill-gated mechanism assigns equal rewards to all rollouts, driving group-normalized advantages to zero ($\hat{A}_i = 0$) and bypassing unnecessary parametric updates to safeguard verified capabilities.

### Loss & Training
APEx utilizes the veRL framework under a three-stage alternating GRPO scheme to resolve credit assignment conflicts across modules:
- **Stage 1 (Executor Training)**: Freezes Distiller and Planner; trains Qwen2.5-VL-7B on FVQA-train multi-turn tool interactions using $R_{\text{exec}}$ (learning rate $1 \times 10^{-6}$, group size $G=8$, batch size 128, 8 epochs).
- **Stage 2 (Distiller Training)**: Freezes Executor and Planner; trains Qwen3-8B in single-turn mode to generate structured skill JSONs using $R_{\text{dist}}$ (learning rate $1 \times 10^{-6}$, group size $G=8$, batch size 64, 8 epochs).
- **Stage 3 (Planner Training)**: Freezes Executor and Distiller; trains Qwen3-8B on FVQA-train and MATPO data over a plan-execute-evaluate-replan loop using $R_{\text{plan}}$ (learning rate $1 \times 10^{-6}$, group size $G=4$, batch size 48, 5 epochs).
- **Online TTRL**: Adapts only the Planner parameters $\psi$ on test batches (learning rate $2 \times 10^{-7}$, batch size 8, group size $G=4$), consolidating memories and evolving skills asynchronously after each batch.

## Key Experimental Results

### Main Results
APEx was evaluated across 7 diverse benchmarks, comprising 5 multimodal image-text benchmarks (FVQA-test, SimpleVQA, LiveVQA, InfoSeek, MMSearch) and 2 multi-hop text-only QA benchmarks (HotpotQA, 2Wiki).

| Method | Paradigm | FVQA-test | HotpotQA | 2Wiki | SimpleVQA | LiveVQA | InfoSeek | MMSearch | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| GPT-5.4 | Naive LLM | 51.3 | 60.2 | 64.9 | 55.9 | 22.8 | 45.6 | 47.4 | 49.7 |
| Gemini-3-Flash | Naive LLM | 68.4 | 66.2 | 68.4 | **72.3** | 25.7 | 66.5 | **67.9** | 62.2 |
| Qwen2.5-VL-7B | Naive LLM | 20.7 | 12.6 | 20.5 | 30.2 | 8.3 | 23.6 | 7.2 | 17.6 |
| Qwen2.5-VL-7B+ReAct | Search Agent | 34.2 | 23.7 | 31.2 | 35.4 | 10.6 | 28.1 | 21.3 | 26.4 |
| MMSearch-R1 | Search Agent | 58.3 | 39.2 | 48.3 | 55.2 | 28.6 | 49.5 | 43.3 | 46.1 |
| Mem0 | Memory Agent | 54.9 | 49.3 | 54.9 | 56.9 | 24.3 | 48.2 | 43.1 | 47.4 |
| ExpeL | Memory Agent | 64.2 | 56.3 | 62.9 | 62.5 | 34.1 | 58.8 | 61.3 | 57.2 |
| Memento | Memory Agent | 66.1 | 55.2 | 64.3 | 61.7 | 36.7 | 57.3 | 61.4 | 57.5 |
| MIA | Memory Agent | 65.3 | 64.0 | 71.6 | 63.8 | 39.7 | 64.7 | 60.6 | 61.4 |
| **APEx (Ours)** | **Adaptive Procedural Experience** | **68.7** | **67.8** | **75.2** | 66.3 | **42.4** | **66.9** | 63.8 | **64.4** |

### Ablation Study
The authors conducted systematic ablations across four representative benchmarks covering both image-text and text-only tasks:

| Configuration | FVQA | SimpleVQA | HotpotQA | 2Wiki | Avg. (4 sets) | Degradation ($\Delta$) |
|---|---|---|---|---|---|---|
| **APEx Full Model** | **68.7** | **66.3** | **67.8** | **75.2** | **69.5** | - |
| w/o Mem. (Remove instance memories) | 67.4 | 64.8 | 65.7 | 72.9 | 67.7 | $\downarrow 1.8$ |
| w/o Skill (Remove procedural skills) | 64.9 | 62.7 | 65.6 | 72.3 | 66.4 | $\downarrow 3.1$ |
| w/o Both (Remove all experience) | 58.6 | 55.0 | 58.4 | 65.5 | 59.4 | $\downarrow 10.1$ |
| w/o Dis. (Distiller without GRPO) | 66.4 | 63.7 | 65.8 | 72.7 | 67.2 | $\downarrow 2.3$ |
| w/o Plan. (Planner without GRPO) | 66.8 | 63.9 | 66.2 | 74.0 | 67.7 | $\downarrow 1.8$ |
| w/o Exec. (Executor without GRPO) | 61.0 | 58.0 | 58.2 | 67.2 | 61.1 | $\downarrow 8.4$ |
| w/o TTRL (No test-time RL) | 64.6 | 60.8 | 63.5 | 72.4 | 65.3 | $\downarrow 4.2$ |
| w/o Iter. (Single distillation pass) | 66.0 | 64.1 | 64.7 | 73.3 | 67.0 | $\downarrow 2.5$ |

### Key Findings
- **Procedural skills yield superior generalization over flat traces**: Disabling procedural skills drops accuracy by 3.1 points, whereas removing instance memories causes only a 1.8-point drop. Furthermore, the APEx (Skill Only) variant retains 67.7 average accuracy (beating the strongest baseline MIA by 1.5 points) while slashing injected memory tokens by 45.6% and overall inference token consumption by 36.8%, proving the exceptional context efficiency of distilled procedural knowledge.
- **Executor policy training is non-negotiable**: Replacing the GRPO-trained Executor with base Qwen2.5-VL-7B precipitates an 8.4-point collapse in average accuracy, underscoring that multi-step tool calling syntax and stopping conditions require dedicated reinforcement learning.
- **Closed-loop adaptation drives continual improvement**: Removing TTRL incurs a 4.2-point degradation, and freezing skill evolution without iterative updates drops performance by 2.5 points, demonstrating that test-time adaptation and dynamic distillation form a mutually reinforcing flywheel.
- **Model-agnostic generalization**: When replacing the open-source executor with proprietary frontiers (Gemini-3-Flash, GPT-5.4, Claude-Sonnet-4-6) without additional training, APEx outperforms standard ReAct by 11.0% on HotpotQA and 7.0% on LiveVQA, confirming plug-and-play architectural compatibility.

## Highlights & Insights
- **From context stuffing to parametric procedural assimilation**: Rather than passively concatenating previous raw conversations into prompts like conventional RAG, APEx abstracts experiences into procedural priors that directly guide test-time parametric updates, turning external memory into internal reflexes.
- **Skill-gated regularization solves unsupervised drift**: Incorporating multi-judge evidence grounding combined with confidence-based skill gating stabilizes test-time RL without ground truth, preventing policy degradation on novel tasks.
- **Small open models outperforming proprietary giants**: A collaborative pipeline of 7B and 8B open-source models attains 64.4% average accuracy, outperforming the raw 7B backbone by 46.8 points and surpassing GPT-5.4 (49.7%), establishing a potent paradigm for lightweight, cost-effective deep research.

## Limitations & Future Work
- **Sequential alternating training overhead**: The three-stage alternating GRPO optimization decouples credit assignment effectively but requires sequential training passes for Executor, Distiller, and Planner, incurring high training time and missing potential end-to-end multi-agent joint gradients.
- **Limited tool spectrum**: Current environments are primarily restricted to offline text/image search tools and basic calculations, without covering code interpreters, specialized academic APIs, or formal theorem provers.
- **Judge hallucination under extreme domain shift**: While the multi-evaluator committee mitigates false positives, completely ungrounded test-time adaptation on highly niche academic questions could still suffer from correlated judge hallucinations, suggesting future exploration of human-in-the-loop checkpoints or formal verification.

## Related Work & Insights
- **vs MIA / Memento**: While MIA introduces hierarchical agent roles and episodic memories, it relies on flat retrieval of concrete trajectories, incurring heavy context overhead; APEx distills traces into structured procedural skills via RL, cutting token costs by over 36% while boosting task accuracy.
- **vs ExpeL / Reflexion**: ExpeL and Reflexion extract rules or verbal feedback via static prompt templates decoupled from downstream execution rewards; APEx treats the Distiller as an RL-trained policy optimized against structured evolution criteria.
- **vs Standard TTRL**: Standard TTRL relies on majority voting across rollouts, which fails on open-ended scientific tasks lacking single consensus answers; APEx introduces evidence-grounded multi-judge evaluations regularized by skill alignment, eliminating drift.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers hierarchical procedural distillation coupled with three-stage alternating GRPO and skill-guided test-time RL]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive validation across 7 multimodal and text QA benchmarks with in-depth token efficiency, ablation, and proprietary generalization analyses]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous formal definitions, clear structural decoupling, and comprehensive appendix detailing prompts and hyperparameters]
- Value: ⭐⭐⭐⭐⭐ [Provides a foundational, reproducible blueprint for building self-evolving, context-efficient deep research agents]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Counterfactual Distillation: Internalizing Reflective Experience into LLM Agent](../../NeurIPS2026/llm_agent/counterfactual_distillation_internalizing_reflective_experience_into_llm_agent.md)

</div>

<!-- RELATED:END -->

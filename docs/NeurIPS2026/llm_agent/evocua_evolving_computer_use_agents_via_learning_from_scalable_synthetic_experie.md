---
title: >-
  [Paper Note] EvoCUA: Evolving Computer Use Agents via Learning from Scalable Synthetic Experience
description: >-
  [NeurIPS 2026][LLM Agent][Computer Use Agent] EvoCUA introduces a verifiable synthesis engine, high-throughput sandbox infrastructure, and an iterative evolving experience learning cycle, achieving a state-of-the-art 56.7% success rate on OSWorld.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Computer Use Agent
  - Verifiable Data Synthesis
  - Step-Level Preference Optimization
date: 2026-10-30
content_hash: 9d89694a30b20ea5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/evocua_evolving_computer_use_agents_via_learning_from_scalable_synthetic_experie/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/evocua_evolving_computer_use_agents_via_learning_from_scalable_synthetic_experie/) for clean math rendering, diagrams, and cross-venue search.

# EvoCUA: Evolving Computer Use Agents via Learning from Scalable Synthetic Experience

**Conference**: NeurIPS 2026  
**arXiv**: [2601.15876](https://arxiv.org/abs/2601.15876)  
**OpenReview**: [https://openreview.net/forum?id=MpUzZIp5jZ](https://openreview.net/forum?id=MpUzZIp5jZ)  
**Code**: [https://github.com/meituan/EvoCUA](https://github.com/meituan/EvoCUA)  
**Area**: LLM Agent  
**Keywords**: Computer Use Agent, Embodied Interaction, Verifiable Data Synthesis, Rejection Sampling Fine-Tuning, Step-Level Reinforcement Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/evocua_evolving_computer_use_agents_via_learning_from_scalable_synthetic_experie/](https://en.papernotes.org/NeurIPS2026/llm_agent/evocua_evolving_computer_use_agents_via_learning_from_scalable_synthetic_experie/)  

## TL;DR
EvoCUA overcomes the scalability bottlenecks and causal feedback deficit of static training data in native Computer Use Agents by integrating a verifiable synthesis engine, a high-concurrency sandbox infrastructure, and an evolving experience learning cycle, achieving an open-source state-of-the-art 56.7% success rate on the OSWorld benchmark.

## Background & Motivation
Developing native multimodal agents capable of mastering Graphical User Interfaces (GUIs) represents a critical milestone toward artificial general intelligence. Unlike text-centric tools, computer use agents must perceive complex visual displays and execute long-horizon workflows across heterogeneous desktop software. Although modern vision-language models have advanced end-to-end perception-to-action pipelines, achieving human-grade reliability remains elusive. The root limitation stems from the diminishing returns of scaling with static, passive demonstration datasets, which cannot capture the causal dynamics and environmental feedback inherent in real-world interactive workflows.

Overcoming this limitation requires shifting from static imitation to experience scaling powered by massive interactive rollouts. However, establishing such a self-improving loop encounters three acute technical hurdles. First, ungrounded synthetic text queries induce severe hallucinations without verifiable execution-level reward signals. Second, massive online rollout demands an elastic infrastructure capable of scheduling tens of thousands of isolated desktop sandboxes with low latency and high fidelity. Third, unstructured exploration across vast GUI action spaces is computationally prohibitive, and conventional trajectory-level reinforcement learning fails to provide granular credit assignment for long-horizon multi-step errors.

To address these challenges, this paper unifies data generation, high-throughput interaction, and policy optimization into a self-sustaining evolutionary framework. **Core idea: establish an evolving experience cycle combining a "generation-as-validation" task synthesis engine, a high-concurrency virtualization gymnasium, and step-level evolutionary optimization (structured cold start, dynamic-budget RFT, and causal fork-point DPO/STEPO) to continuously turn synthetic compute into robust agent capabilities.**

## Method

### Overall Architecture
EvoCUA formulates computer use as a Partially Observable Markov Decision Process (POMDP) coupled with explicit internal reasoning, and refines the policy through a three-stage progressive curriculum: initializing foundational behavior priors via a unified action and structured thought schema, consolidating positive behaviors via rejection sampling fine-tuning with dynamic compute budgets, and rectifying execution failures through step-level preference optimization at critical causal branching points.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Space & Environment Setup<br/>Domain taxonomy + Hybrid resource injection"] --> B["Dual-Stream Task Architect<br/>Co-generates instruction g and validator Vg"]
    B --> C["High-Concurrency Sandbox Gymnasium<br/>QEMU-KVM & container orchestration"]
    C --> D["Structured Cold Start & Unified Space<br/>Stateful actions + 5-stage reasoning schema"]
    D --> E["Dynamic-Budget Rejection Sampling<br/>Pass@k-guided compute allocation & step denoising"]
    E --> F["Dual-Paradigm Step-Level DPO<br/>Causal fork localization: correction & reflection"]
    F --> G["Evolving Iterative Policy<br/>OSWorld Open-Weights SOTA (56.7%)"]
```

### Key Designs

**1. Verifiable Synthesis Engine: Eliminating Semantic Reward Ambiguity**
To overcome the hallucination and reward hacking prevalent in text-only generation, the authors implement a "generation-as-validation" paradigm. The system first constructs a structured task space by decomposing desktop applications into transferable atomic capability primitives (e.g., formula computation, sorting, charting in spreadsheets) and injecting both parametric synthetic documents and noisy, realistic public web files. An agentic ReAct task architect then executes dual-stream generation: producing a natural language instruction $g$ alongside an executable Python validator script $V_g$. The validator is immediately executed inside a real sandbox to catch runtime errors and verify feasibility, forming a closed execution-feedback loop. High-fidelity pairs are then isolated from benchmark leakage via a tri-fold decontamination protocol covering semantic instructions, application configurations, and evaluation logic.

**2. Structured Cold Start: Unified Native Actions and Explicit Reasoning Schema**
To resolve action fragmentation across diverse desktop software and eliminate ungrounded planning, EvoCUA standardizes the action and thought spaces. Physical interactions (mouse moves, clicks, keystrokes) are augmented with execution-flow primitives (`wait` for async rendering, `terminate` for formal task completion). Crucially, discrete key actions are decoupled into stateful `key_down` and `key_up` events, enabling sustained key-holding operations such as multi-item selection and complex keyboard shortcuts. In the thought space, the policy is conditioned on a 5-stage cognitive schema: initial goal clarification $z_0$, observation consistency summary $z_{\text{obs}}$, action reasoning, self-verification $z_{\text{check}}$, and evidence-grounded termination reasoning $z_T$. Training applies a hindsight reasoning mechanism over the most recent 5 multimodal screenshots while compressing earlier history into text-only semantic actions.

**3. Dynamic-Budget Rejection Fine-Tuning: Boundary-Focused Experience Consolidation**
To prevent computational waste caused by uniform sampling across tasks of disparate difficulty, the framework incorporates dynamic compute budgeting. Given a synthetic instruction $g$, the scheduler dynamically searches across a budget spectrum $\mathcal{K}=\{k_1, \dots, k_n\}$ with descending success thresholds $\Lambda=\{\tau_1, \dots, \tau_n\}$ to identify the minimal sufficient rollout budget:
$$K^* = k_{i^*}\quad \text{where} \quad i^* = \min\{i \mid \text{SR}(k_i) \ge \tau_i\}$$
This design truncates exploration on trivial, already-mastered tasks while concentrating rollouts on boundary queries where the policy exhibits high variance. Successful trajectories undergo step-level denoising to strip cyclic actions and redundant clicks; for impossible tasks, intermediate exploration is pruned to enforce direct termination on failure, populating a high-signal experience pool $\mathcal{B}$.

**4. Step-Level Preference Optimization & STEPO: Causal Forking and Dual-Paradigm Fault Tolerance**
Because standard trajectory-level preference optimization suffers from severe state misalignment over long horizons, EvoCUA introduces Step-Level Direct Preference Optimization (DPO). By comparing a failed rollout $\tau^-$ with a successful reference $\tau^+$, a reference-guided diagnostic mechanism pinpoints the exact critical deviation step $t^*$ where the policy departs from the optimal manifold, creating two complementary preference paradigms:
- **Paradigm I (Action Correction at step $t^*$)**: Marks the faulty output $(z_l, a_l)=(z_{t^*}^-, a_{t^*}^-)$ as the rejected sample and adopts the reference-aligned or VLM-synthesized correct step $(z_w, a_w)$ as the chosen sample.
- **Paradigm II (Reflection and Recovery at step $t^*+1$)**: Addresses the post-error state by penalizing blind continuation and rewarding a structured reflection trace $z_{\text{reflect}}$ that observes the unexpected screen state and formulates an active recovery plan.
To further eliminate training-inference discrepancy during online reinforcement learning with rolling context compression, the authors formulate Step-Level Policy Optimization (STEPO), which normalizes group advantage values across trajectory lengths ($\hat{A}_{i, t} = \hat{A}_i / T_i$), driving high-reward runs to execute fewer steps and low-reward runs to explore thoroughly.

### Loss & Training
The step-level preference optimization updates the policy parameter $\theta$ by minimizing the objective:
$$\mathcal{J}(\theta) = -\mathbb{E}_{(h_t, o_t, (z, a)_w, (z, a)_l) \sim \mathcal{D}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(z_w, a_w \mid h_t, o_t)}{\pi_{\text{ref}}(z_w, a_w \mid h_t, o_t)} - \beta \log \frac{\pi_\theta(z_l, a_l \mid h_t, o_t)}{\pi_{\text{ref}}(z_l, a_l \mid h_t, o_t)}\right)\right]$$
where $\beta$ controls the KL penalty relative to reference policy $\pi_{\text{ref}}$, and $h_t$ encodes the 5-step visual context paired with compressed historical actions. The entire curriculum is trained progressively: lightweight cold start $\to$ multi-round RFT $\to$ offline DPO $\to$ iterative evolutionary feedback.

## Key Experimental Results

### Main Results
Evaluated on the full OSWorld-Verified benchmark for open-ended computer use, EvoCUA achieves the leading performance among open-weights foundation agents:

| Model | Type | Max Steps | Success Rate (Pass@1) |
|---|---|---|---|
| OpenCUA-72B | Specialized Open | 100 | 45.0% |
| Qwen3-VL-32B-Thinking (Base) | General Open | 100 | 41.0% |
| Qwen3-VL-8B-Thinking (Base) | General Open | 100 | 30.6% |
| UI-TARS-2-2509 | General Closed | 100 | 53.1% |
| Claude-4.5-Sonnet | General Closed | 50 | 58.1% |
| Claude-4.5-Sonnet | General Closed | 100 | 62.9% |
| **EvoCUA-8B (Ours)** | General Open | 50 | **46.1%** |
| **EvoCUA-32B (Ours)** | General Open | 50 | **56.7%** |

### Ablation Study
Incremental stage-wise ablations using Qwen3-VL-32B-Thinking as the base checkpoint demonstrate monotonic gains across every component:

| Stage / Component | Gain ($\Delta$) | Cumulative Contribution & Insights |
|---|---|---|
| + Unified Action Space | +4.84% | Stateful key-holding events and execution meta-actions |
| + Cold Start | +2.62% | Structured reasoning schema and grounded atomic priors |
| + Rejection Fine-Tuning (RFT) | +3.13% | Dynamic-budget consolidation of high-fidelity successes |
| + Offline Step-Level DPO | +3.21% | Causal fork correction and reflection-based recovery |
| + Iterative Training Cycle | +1.90% | Recursive self-sustaining synthesis and policy refinement |

### Key Findings
- **Compact 8B Agent Surpasses 72B SOTA**: Constrained to a strict 50-step budget, EvoCUA-8B achieves a 46.1% success rate, outperforming the previous open-source champion OpenCUA-72B (45.0% with 100 steps) and beating its direct architectural peer Step-GUI-8B (40.2%) by +5.9%, isolating the efficacy of the evolutionary experience paradigm over pure supervised tuning.
- **Superior Step Efficiency**: EvoCUA-32B achieves 56.7% success within just 50 steps, closing the gap with Claude-4.5-Sonnet (58.1% at 50 steps) to 1.4% and exceeding UI-TARS-2-2509 (53.1% at 100 steps) by +3.6%, demonstrating sharper execution paths and fewer redundant actions.
- **Empirical Experience Scaling Laws**: Multi-round scaling experiments on OpenCUA-72B reveal that as the synthesized RFT dataset expands from 20k to 226k and 1M trajectories, performance gains steadily climb by +2.61%, +6.79%, and +8.12% respectively, proving that synthetic interactive rollouts scale predictably when filtered rigorously.

## Highlights & Insights
- **Generation-as-Validation Paradigm**: Synthesizing the task instruction alongside executable validator code grounded in sandbox runs eliminates reward hacking and enables high-precision outcome supervision without human annotation.
- **Causal Forking Step-Level Preference Alignment**: Isolating the single critical deviation step $t^*$ and coupling action correction with post-error reflection prevents state drift in long-horizon sequential execution, imbuing the agent with robust self-correction mechanisms.
- **Stateful Key Event Handling**: Decoupling continuous key presses into explicit `key_down` and `key_up` events solves essential but often overlooked native GUI operations, such as modifier-driven multi-selection and complex shortcuts.

## Limitations & Future Work
- **Distribution Mismatch in General Reasoning**: Incorporating non-thinking general multimodal datasets during post-training caused token truncation and moderate score drops on benchmarks like MMMU and ScreenSpot-Pro; aligning general data with explicit thinking patterns remains an active target.
- **Environmental Non-Determinism in Real GUIs**: GUI environments introduce rendering latency and network jitter where identical actions yield fluctuating transitions, indicating that future exploration must scale environmental diversity alongside data volume.
- **Computational Overhead of Online Step RL**: While STEPO resolves trajectory-level training-inference discrepancies, calculating updates across all intermediate steps multiplies compute budgets; identifying key causal steps for selective online updating is an important future direction.

## Related Work & Insights
- **vs OpenCUA / AgentNet**: Whereas OpenCUA focuses on static demonstration scaling across desktop benchmarks, EvoCUA pioneers an active, self-sustaining loop powered by verifiable synthetic experience and causal step-level policy updates.
- **vs UI-TARS-2**: Unlike UI-TARS-2 which applies standard multi-turn PPO directly over interactive trajectories, EvoCUA localizes causal deviation points for dual-paradigm DPO and normalizes step-level advantages via STEPO to avoid catastrophic policy shifts.
- **vs DeepSeek-R1 (RLVR)**: EvoCUA generalizes the concept of Reinforcement Learning with Verifiable Rewards from textual and mathematical domains to multimodal computer use, relying on sandboxed code execution rather than soft generative judges.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a complete closed loop of verifiable task synthesis, elastic interaction sandboxes, and step-level causal policy evolution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning 8B to 72B scales on OSWorld, fine-grained UI grounding, and extensive ablation studies backed by 1M+ accelerator hours.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly structured, rigorous mathematical formulation, and packed with practical engineering insights on agentic training dynamics.
- Value: ⭐⭐⭐⭐⭐ Sets a new open-source state of the art on OSWorld and provides an open, generalizable blueprint for native computer use agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[NeurIPS 2026\] Computer Use at the Edge of the Statistical Precipice](https://en.papernotes.org/NeurIPS2026/llm_agent/computer_use_at_the_edge_of_the_statistical_precipice/)
- [\[ICLR 2026\] AgentSynth: Scalable Task Generation for Generalist Computer-Use Agents](../../ICLR2026/llm_agent/agentsynth_scalable_task_generation_for_generalist_computer-use_agents.md)
- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[ICLR 2026\] WebSailor-V2: Bridging the Chasm to Proprietary Agents via Synthetic Data and Scalable Reinforcement Learning](../../ICLR2026/llm_agent/websailor-v2_bridging_the_chasm_to_proprietary_agents_via_synthetic_data_and_sca.md)

</div>

<!-- RELATED:END -->

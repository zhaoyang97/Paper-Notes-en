---
title: >-
  [Paper Note] SkillMaster: Toward Autonomous Skill Mastery in LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][LLM agents] SkillMaster frames skill management as closed-loop tool calls within the agent's policy, providing dense skill-quality rewards via counterfactual utility evaluation on related probe tasks, and decouples task execution from skill learning using DualAdv-GRPO to achieve autonomous skill mastery.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "LLM agents"
  - "skill mastery"
  - "counterfactual utility evaluation"
  - "dual-stream advantage RL"
  - "autonomous self-improvement"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/skillmaster_toward_autonomous_skill_mastery_in_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/skillmaster_toward_autonomous_skill_mastery_in_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# SkillMaster: Toward Autonomous Skill Mastery in LLM Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08693](https://arxiv.org/abs/2605.08693)  
**OpenReview**: [https://openreview.net/forum?id=kB6WL1V53t](https://openreview.net/forum?id=kB6WL1V53t)  
**Code**: [https://github.com/sduyangmin/Skill-Master](https://github.com/sduyangmin/Skill-Master)  
**Area**: LLM Agent  
**Keywords**: LLM agents, skill mastery, counterfactual utility evaluation, dual-stream advantage RL, autonomous self-improvement  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/skillmaster_toward_autonomous_skill_mastery_in_llm_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/skillmaster_toward_autonomous_skill_mastery_in_llm_agents/)  

## TL;DR
SkillMaster frames skill management as closed-loop tool calls within the agent's policy, providing dense skill-quality rewards via counterfactual utility evaluation on related probe tasks, and decouples task execution from skill learning using DualAdv-GRPO to achieve autonomous skill mastery.

## Background & Motivation
Large language model (LLM) agents have demonstrated substantial promise across long-horizon decision-making domains such as embodied manipulation, web interaction, and complex multi-step reasoning. To transcend the limitations of purely episodic memory and facilitate cross-task knowledge transfer, recent paradigms introduce skill libraries as compact, reusable abstractions of procedural heuristics. However, prevailing skill-augmented frameworks (e.g., SkillRL) treat skills as external, passive resources: skill discovery, refinement, and pruning are governed by external teacher models or rigid heuristic pipelines, while the primary agent acts merely as a downstream consumer that retrieves and executes them. This externalized setup breaks the direct feedback loop between trial-and-error trajectory evidence and skill bank evolution, preventing agents from genuinely internalizing and adapting their own competencies.

Internalizing skill management as an autonomous agent capability faces three primary bottlenecks. First, evaluating candidate skill quality in a self-evolving loop is inherently difficult: sparse, binary task-completion rewards from the environment fail to indicate whether a specific skill edit confers genuine downstream utility, often miscrediting superficial or hallucinated rules. Second, task execution actions and skill modification decisions exhibit divergent semantics and timescales—execution actions alter immediate environment states, whereas skill edits exert delayed, cross-episode effects on future policies. Directly pooling these heterogeneous reward signals within a single policy gradient objective triggers severe gradient interference and training instability.

This work builds on the insight that high-quality procedural skills manifest two concrete downstream behavioral signatures: converting previously failing related tasks into successes and eliminating redundant interaction steps on already solvable tasks. **Core idea: formulate skill management as tool-integrated trajectory review, evaluate candidate skill mutations via counterfactual utility on related probe tasks, and stabilize joint optimization across heterogeneous phases using dual-stream advantage normalization (DualAdv-GRPO).**

## Method

### Overall Architecture
SkillMaster structures every training interaction into a heterogeneous two-phase episode: the Acting Phase and the Skill-Mastery Phase. During the Acting Phase, the agent retrieves task-relevant skills from its current skill bank to augment its observation prompt, interacts step-by-step with the environment, and collects an execution trajectory along with environment rewards. Upon episode completion, the agent enters the Skill-Mastery Phase, receiving a review context containing the task goal, retrieved skills, trajectory history, and final environment outcome. The agent then reasons briefly and outputs exactly one structured function call (`propose_skill`, `update_skill`, or `keep_skill`).

To provide explicit supervisory signals for skill edits, candidate mutations are evaluated on a suite of semantically related probe tasks through dual-rollout counterfactual comparisons, computing a composite utility reward based on success shifts and step-efficiency improvements. Finally, DualAdv-GRPO normalizes advantages separately for action tokens and skill-review tokens within the group, merging them via a scaling weight into a unified PPO-clipped objective to update the policy end to end.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task input + Skill bank B retrieval"] --> B["Acting Phase: Action generation<br/>Agent interacts with environment and collects trajectory"]
    B --> C["Trajectory review: Skill management tool call<br/>Outputs propose / update / keep decision"]
    C -->|keep_skill| D["Retain original skill bank B"]
    C -->|propose / update| E["Counterfactual probe utility evaluation<br/>Compares probe performance across B and B'"]
    E -->|Utility R_utility > 0| F["Commit persistent mutation to skill bank B'"]
    E -->|Utility R_utility <= 0| G["Discard candidate mutation"]
    B -.->|Environment reward r_env| H["DualAdv-GRPO dual advantage normalization<br/>Decouples action and skill advantages with weight gamma"]
    C -.->|Skill reward R_skill| H
    H --> I["Joint policy gradient update"]
```

### Key Designs

**1. Trajectory-informed skill review via tool-integrated reasoning**

Rather than delegating knowledge distillation to an auxiliary teacher or external batch script, SkillMaster grants the acting policy direct write access to its own memory bank through standard function calling. Three explicit operations are exposed: `propose_skill` (adds a new procedural heuristic), `update_skill` (refines guidance in an existing skill), and `keep_skill` (leaves the bank intact). At episode termination, the agent reviews the full interaction trajectory alongside retrieved skills and environment feedback. Through a concise reasoning chain, the agent generates exactly one structured tool call that translates trajectory diagnostics into a candidate skill edit. This operationalizes skill curation as an in-policy behavioral choice that can be directly guided by reinforcement learning.

**2. Counterfactual probe evaluation for dense downstream utility rewards**

Scalar environment outcomes from single episodes cannot accurately credit a skill modification because the value of a skill lies in cross-task transferability. SkillMaster implements a counterfactual utility evaluation mechanism on $K$ related probe tasks $p_i$ drawn from a held-out semantic pool (e.g., tasks sharing the same ALFWorld family or WebShop category). The system executes probe rollouts under the original bank $\mathcal{B}$ and the candidate bank $\mathcal{B}'$, scoring each run by both task success and step efficiency:
$$\text{score}(p_i, \mathcal{B}) = \mathbf{1}[\text{success}_i] + \frac{M - \text{steps}_i}{M} \cdot \mathbf{1}[\text{success}_i]$$
where $M$ denotes the step limit. Let $\delta_i = \text{score}(p_i, \mathcal{B}') - \text{score}(p_i, \mathcal{B})$ represent the per-probe performance delta. The downstream utility combines average improvement magnitude with a directional consistency term across all $K$ probes:
$$R_{\text{utility}} = \bar{\delta} + \alpha \cdot \frac{w - \ell}{K}$$
where $\bar{\delta}$ is the average delta, $w$ and $\ell$ count positive and negative probes respectively, and $\alpha$ regulates consistency. Candidate edits are committed to the persistent bank only if $R_{\text{utility}} > 0$. The overall mastery reward $R_{\text{skill}} = R_{\text{format}} + R_{\text{utility}}$ penalizes syntactic or tag formatting errors while strongly reinforcing genuine utility.

**3. DualAdv-GRPO: Decoupled advantage estimation across heterogeneous phases**

Standard GRPO pools all trajectory rewards across group rollouts and computes a single group-level mean and variance. This assumption fails in SkillMaster because environment rewards $r_{\text{env}}$ are sparse binary indicators, whereas skill-mastery rewards $R_{\text{skill}}$ are continuous values derived from tool compliance and probe utility. Conflating them distorts within-type preference rankings and destabilizes training. DualAdv-GRPO samples $G$ rollouts per prompt and computes separate empirical statistics: $(\mu_{\text{act}}, \sigma_{\text{act}})$ over $\{r_{\text{env}}^{(j)}\}$ and $(\mu_{\text{skill}}, \sigma_{\text{skill}})$ over $\{R_{\text{skill}}^{(j)}\}$, producing decoupled advantages:
$$A_{\text{act}}^{(j)} = \frac{r_{\text{env}}^{(j)} - \mu_{\text{act}}}{\sigma_{\text{act}} + \epsilon}, \qquad A_{\text{skill}}^{(j)} = \frac{R_{\text{skill}}^{(j)} - \mu_{\text{skill}}}{\sigma_{\text{skill}} + \epsilon}$$
At the token level, advantage assignments condition on whether token $l$ falls within acting steps $S_{\text{act}}^{(j)}$ or the skill-mastery step $S_{\text{skill}}^{(j)}$, scaled by coefficient $\gamma$:
$$A_{\text{DualAdv}}^{(j)}(l) = \begin{cases} A_{\text{act}}^{(j)}, & l \in S_{\text{act}}^{(j)} \\ \gamma \cdot A_{\text{skill}}^{(j)}, & l \in S_{\text{skill}}^{(j)} \end{cases}$$
This preserves exact within-category advantage rankings while enabling joint gradient descent across both action execution and knowledge evolution objectives under a single model checkpoint.

### Loss & Training
Optimization follows a token-level PPO-clipped surrogate objective augmented with a KL penalty against the reference policy, initialized via cold-start SFT:
$$\mathcal{L}(\theta) = \frac{1}{N} \sum_{j=1}^{N} \mathcal{L}^{(j)}(\theta) + \beta \cdot \mathcal{L}_{\text{KL}}(\theta)$$
$$\mathcal{L}^{(j)}(\theta) = -\frac{1}{L} \sum_{l=1}^{L} \min \left( r_l(\theta) A_{\text{DualAdv}}^{(j)}(l), \operatorname{clip}(r_l(\theta), 1-\varepsilon, 1+\varepsilon) A_{\text{DualAdv}}^{(j)}(l) \right)$$
where $r_l(\theta) = \pi_\theta(a_l \mid o_l) / \pi_{\text{old}}(a_l \mid o_l)$, $\beta = 0.01$, and $\varepsilon = 0.2$. Experiments use 8$\times$A100 GPUs via the Verl framework with vLLM rollouts, setting group size $G=8$, learning rate $1 \times 10^{-6}$, probe count $K=4$, and consistency weight $\alpha=0.3$.

## Key Experimental Results

### Main Results
On the embodied household benchmark ALFWorld (encompassing six manipulation families) and the online shopping environment WebShop, SkillMaster is benchmarked against closed-source LLMs, prompt/memory agents, and prior RL baselines.

| Benchmark & Sub-Family | Metric | SkillMaster | SkillRL (Prev. SOTA) | GPT-4o | Gain |
|---|---|---|---|---|---|
| **ALFWorld** Pick | Success (%) | **100.0** | 97.9 | 75.3 | +2.1% |
| ALFWorld Look | Success (%) | **100.0** | 71.4 | 60.8 | +28.6% |
| ALFWorld Clean | Success (%) | **100.0** | 90.0 | 31.2 | +10.0% |
| ALFWorld Heat | Success (%) | **97.1** | 90.0 | 56.7 | +7.1% |
| ALFWorld Cool | Success (%) | **95.7** | 95.5 | 21.6 | +0.2% |
| ALFWorld Pick2 | Success (%) | **100.0** | 87.5 | 49.8 | +12.5% |
| **ALFWorld Average (All)** | Success (%) | **98.7** | 89.9 | 48.0 | **+8.8%** |
| **WebShop** Score | Score | **95.0** | 85.2 | 31.8 | **+9.8** |
| **WebShop** Succ. | Success (%) | **82.0** | 72.7 | 23.7 | **+9.3%** |

On the SearchQA benchmark encompassing seven single-hop and multi-hop QA datasets, SkillMaster achieves an overall score of **48.0%**, outperforming SkillRL (47.1%) and Search-R1 (38.5%).

### Ablation Study
Ablations on ALFWorld and WebShop demonstrate the necessity of each component (reported as overall success rate):

| Config | ALFWorld Success (%) | WebShop Success (%) | Note |
|---|---|---|---|
| **SkillMaster (Full model)** | **98.7** | **82.0** | Complete system with utility reward & DualAdv-GRPO |
| w/o Utility Reward | 88.5 | 71.2 | Lacks counterfactual verification; admits low-utility edits |
| w/o Decoupled GRPO | 91.3 | 74.5 | Coupled advantage normalization corrupts reward signals |
| Random Probes | 93.4 | 76.8 | Unrelated probe tasks yield noisy utility feedback |
| w/o Cold-Start SFT | 82.1 | 64.3 | Policy fails basic tool syntax compliance |
| Static Initial Bank (SFT+GRPO) | 92.2 | 75.8 | Fixed skill bank without self-directed evolution |

### Key Findings
- **Evolutionary shift from exploration to consolidation**: During early RL training, the agent actively revises its knowledge base, with `propose` and `update` tool calls accounting for 18.76% of all operations. As the skill bank matures from 58 to 118 skills, `keep_skill` decisions rise to 97.66%, demonstrating an autonomous transition toward knowledge retention.
- **Robustness under degraded or absent skill initializations**: When the initial skill bank is pruned to 50%, 25%, or even 0% (empty bank), SkillMaster retains 94.1%, 92.5%, and 89.4% success on ALFWorld respectively. In contrast, teacher-dependent SkillRL plunges to 74.8% from an empty bank, highlighting SkillMaster's autonomous knowledge bootstrapping capacity.
- **Elimination of redundant operations via probe feedback**: In a case study on heating tasks, correcting an operational flaw in a microwave skill reduced probe interaction steps from 8 steps of confused exploration down to 2 direct steps, removing 6 redundant actions due to step-efficiency reward shaping.

## Highlights & Insights
- **From external maintenance to internal policy mastery**: Unifying task solving and skill bank modification within standard function calling eliminates reliance on external teacher models, turning self-improvement into a native RL policy behavior.
- **Counterfactual probe utility as a dependable quality signal**: By anchoring skill validation to tangible downstream effects—higher success and fewer steps on related probe tasks—SkillMaster bypasses reward sparsity and avoids superficial heuristic drift.
- **Decoupled advantage normalization for heterogeneous RL**: DualAdv-GRPO offers a general recipe for multi-phase or dual-objective RL (e.g., reasoning alongside action, or memory writing alongside task execution) where reward scales fundamentally differ.

## Limitations & Future Work
- **Computational overhead of probe rollouts**: Executing $K$ probe simulations per mutation increases training time by ~31.9% (from 12.13 min/step to 16.00 min/step on ALFWorld) and raises peak VRAM by ~9.2 GiB. Future work could incorporate learned value approximations to amortize rollout costs.
- **Reliance on predefined task grouping**: Probe selection currently leverages task families or product categories. Open-ended domains will require learned semantic task embeddings to retrieve relevant probes automatically.
- **Absence of autonomous skill pruning**: The framework currently supports addition and refinement; incorporating explicit deletion operators (`delete_skill`) is necessary to prevent unbounded memory growth over prolonged lifecycles.

## Related Work & Insights
- **vs. SkillRL (Xia et al., 2026)**: SkillRL relies on an external LLM teacher that batches trajectories into skills and trains agents solely on binary outcome rewards; SkillMaster internalizes skill review into the agent's own policy via RL guided by counterfactual probe utility.
- **vs. Mem0 / MemRL (Chhikara et al., 2025; Zhang et al., 2026c)**: Memory-based agents store raw interaction traces, incurring context bloat and noise; SkillMaster distills procedural, modular rules with verified causal utility across tasks.
- **vs. AutoTIR / AdaTIR (Wei et al., 2025; Fang & Sun, 2026)**: While standard tool-integrated reasoning trains agents to call external APIs for information retrieval or computation, SkillMaster repurposes tool calling to write to and adapt the agent's own persistent memory.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of internalized skill management, probe-based counterfactual rewards, and decoupled GRPO.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across embodied, web, and QA domains, supplemented by evolutionary dynamics and cold-start analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clearly structured, rigorous mathematical formulation, and tight alignment between narrative and empirical cases.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, end-to-end RL pathway toward autonomous, self-evolving LLM agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents](skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents.md)
- [\[NeurIPS 2026\] Defense-as-Skill: Evolving Runtime Guard Skill for Skill-Augmented Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/defense_as_skill_evolving_runtime_guard_skill_for_skill_augmented_agents/)
- [\[NeurIPS 2026\] Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries](group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries.md)
- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] SkillOrchestra: Learning to Route Agents via Skill Transfer](skillorchestra_learning_to_route_agents_via_skill_transfer.md)

</div>

<!-- RELATED:END -->

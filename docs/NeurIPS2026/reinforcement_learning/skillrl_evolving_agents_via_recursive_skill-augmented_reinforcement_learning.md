---
title: >-
  [Paper Note] SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning
description: >-
  [NeurIPS 2026][Reinforcement Learning][LLM agent] SkillRL introduces a skill-augmented reinforcement learning framework that distills diverse interaction trajectories into a compact, hierarchical skill library and recursively co-evolves the skills with the agent policy during GRPO training, significantly outperforming prior memory-based and RL baselines on ALFWorld and WebShop.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "LLM agent"
  - "skill distillation"
  - "recursive evolution"
  - "GRPO"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/skillrl_evolving_agents_via_recursive_skill-augmented_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/skillrl_evolving_agents_via_recursive_skill-augmented_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2602.08234](https://arxiv.org/abs/2602.08234)  
**OpenReview**: [https://openreview.net/forum?id=1BZdDrOyJH](https://openreview.net/forum?id=1BZdDrOyJH)  
**Code**: [https://github.com/aiming-lab/SkillRL](https://github.com/aiming-lab/SkillRL)  
**Area**: Reinforcement Learning  
**Keywords**: LLM agent, reinforcement learning, skill distillation, recursive evolution, GRPO  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/skillrl_evolving_agents_via_recursive_skill-augmented_reinforcement_learning/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/skillrl_evolving_agents_via_recursive_skill-augmented_reinforcement_learning/)  

## TL;DR
SkillRL introduces a skill-augmented reinforcement learning framework that distills diverse interaction trajectories into a compact, hierarchical skill library and recursively co-evolves the skills with the agent policy during GRPO training, significantly outperforming prior memory-based and RL baselines on ALFWorld and WebShop.

## Background & Motivation
Large language model (LLM) agents have demonstrated remarkable capabilities in complex, long-horizon decision-making tasks such as web navigation, embodied interaction, and multi-hop deep research. However, conventional agent implementations remain fundamentally episodic. Operating in isolation, these agents fail to accumulate experiential knowledge across task executions, which forces them to explore state spaces from scratch and repeatedly stumble over recurring obstacles.

Existing memory-based approaches attempt to bridge this knowledge gap by storing raw interaction trajectories directly into external vector databases, retrieving them as in-context demonstrations for similar subsequent queries (e.g., Mem0, ExpeL, and Reflexion). Nevertheless, raw trajectories are verbose and heavily contaminated with exploratory noise, backtracking, and trial-and-error artifacts, leading to severe context bloat and reasoning degradation. Recent efforts to compress trajectories or update memory banks via online tuning (such as MemRL or EvolveR) still largely mimic shallow action sequences or rely on coarse trajectory filtering without abstracting generalizable cognitive patterns or fundamentally adapting the agent's internal policy.

Human experts do not memorize raw step-by-step motor actions across every scenario; instead, they develop compact, reusable skills that capture the essential principles required to solve specific subtasks. Drawing inspiration from this abstraction principle, the central insight of this work is that effective experience transfer demands cognitive abstraction rather than literal trajectory storage, requiring an external skill library to dynamically co-evolve alongside the agent's policy as reinforcement learning progresses. **Core idea: distill multi-source interaction trajectories into a compact, hierarchical SkillBank via differential processing of successes and failures, and drive the recursive co-evolution of the external skill library and internal agent policy under a GRPO reinforcement learning framework guided by validation failure modes.**

## Method

### Overall Architecture
The SkillRL framework operates through three tightly coupled stages: experience-based skill distillation, hierarchical skill library (SkillBank) construction and retrieval, and recursive skill-policy co-evolution under reinforcement learning. Initially, a base agent explores the target environment to gather diverse trajectories, which a capable teacher model distills into structured skills by treating successes and failures differently. Next, the distilled knowledge is organized into a two-level hierarchy comprising universal strategic principles and domain-specific heuristics, accessible via adaptive semantic retrieval during inference. Finally, after an initial cold-start supervised fine-tuning (SFT) phase that aligns the base model with skill-guided chain-of-thought execution, the policy is optimized via Group Relative Policy Optimization (GRPO), while periodic failure analyses on validation rollouts trigger recursive skill discovery and refinement to establish a self-improving co-evolution loop.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment Interaction Rollouts<br/>Collect success and failure trajectories"] --> B["Differential Skill Distillation<br/>Extract key decision patterns and counterfactual lessons"]
    B --> C["Hierarchical Skill Library Construction<br/>General skills and task-specific skills"]
    C --> D["Cold-Start Supervised Fine-Tuning<br/>Inject skill interpretation and CoT execution"]
    D --> E["GRPO Policy Optimization<br/>Compute intra-group normalized advantage"]
    E -->|Validation accuracy Acc < δ| F["Failure Diagnostic & Recursive Evolution<br/>Stratified failure sampling to discover and refine skills"]
    F -->|Dynamic expansion and refinement| C
    E -->|Convergence| G["Final Evolved Agent Policy & Refined SkillBank"]
```

### Key Designs

**1. Differential Skill Distillation: transforming verbose rollouts into dense counterfactual heuristics**  
Traditional experience-augmented architectures either discard failed trajectories entirely or dump raw rollouts into context windows, incurring substantial token overhead and distracting the model with extraneous noise. SkillRL explicitly preserves both successful episodes $\mathcal{T}^+ = \{\tau_i : r(\tau_i)=1\}$ and failed episodes $\mathcal{T}^- = \{\tau_i : r(\tau_i)=0\}$ and processes them differentially through a teacher model $\mathcal{M}_T$. For successful trajectories $\tau^+$, the teacher extracts high-level strategic reasoning and generalizable decision-making paths: $s^+ = \mathcal{M}_T(\tau^+, d)$. For failed trajectories $\tau^-$, the distillation targets four diagnostic dimensions: the precise failure inflection point, the flawed reasoning or action, the counterfactual correct action, and general preventive principles: $s^- = \mathcal{M}_T(\tau^-, d)$. Each distilled skill is formatted into a standardized JSON record containing a concise title, an actionable principle, and explicit applicability conditions (`when_to_apply`), achieving a 10–20$\times$ token compression ratio while dramatically boosting informational density.

**2. Hierarchical SkillBank Organization & Adaptive Semantic Retrieval: balancing global strategic rules and local domain heuristics**  
To prevent semantic dilution and retrieval interference as the skill inventory scales, SkillBank organizes skills into two distinct tiers. The foundational level contains General Skills $\mathcal{S}_g$, which encapsulate domain-wide strategic heuristics such as systematic spatial exploration patterns, mandatory precondition checks prior to state-altering actions, and persistent goal tracking. The specialized level contains Task-Specific Skills $\mathcal{S}_k$, encoding fine-grained operational sequences, environmental constraints, and common failure pitfalls unique to specific task categories. During test-time inference on a task $d$, General Skills $\mathcal{S}_g$ are unconditionally integrated as universal background principles, whereas relevant Task-Specific Skills are retrieved based on embedding cosine similarity exceeding a threshold $\delta$:

$$\mathcal{S}_{\text{ret}} = \text{TopK} \left( \{s \in \mathcal{S}_k : \text{sim}(e_d, e_s) > \delta\}, K \right)$$

The agent then conditions its step-wise action selection on the concatenated context: $a_t \sim \pi_\theta(a_t | o_{\le t}, d, \mathcal{S}_g, \mathcal{S}_{\text{ret}})$, preserving prompt compactness while delivering focused procedural guidance.

**3. Cold-Start SFT & Recursive Skill Evolution: breaking static memory bottlenecks via co-evolution**  
An unadapted base LLM lacks the inherent capability to reliably parse and condition on abstract skill prompts, often ignoring injected heuristics or hallucinating invalid actions. SkillRL remedies this through a cold-start Supervised Fine-Tuning (SFT) phase, utilizing synthetic demonstrations $\mathcal{D}_{\text{SFT}}$ produced by the teacher model $\mathcal{M}_T$ that exhibit structured chain-of-thought reasoning within `<think>` tags followed by valid execution in `<action>` tags. The resulting fine-tuned policy $\pi_{\theta_{\text{sft}}}$ serves as both the initialization for reinforcement learning and the static reference model $\pi_{\text{ref}}$ for KL penalty regularization.

Crucially, a static skill repository cannot anticipate the distribution shifts and novel boundary failure modes encountered as the policy explores deeper into unfamiliar state spaces. SkillRL institutes a recursive skill evolution mechanism: following each validation epoch during RL, the agent's category-level success rate $\text{Acc}(C)$ is tracked. Whenever $\text{Acc}(C) < \delta$, a stratified diversity-aware sampling strategy extracts representative failed trajectories $\mathcal{T}_{\text{val}}^-$, prioritizing severe negative outcomes and categorical entropy. The teacher model inspects these failure patterns against the existing SkillBank:

$$\mathcal{S}_{\text{new}} = \mathcal{M}_T(\mathcal{T}_{\text{val}}^-, \textsc{SkillBank})$$

The teacher generates new skills to cover identified blind spots and refines obsolete or ineffective existing skills, seamlessly updating the library via $\textsc{SkillBank} \leftarrow \textsc{SkillBank} \cup \mathcal{S}_{\text{new}}$. This establishes a virtuous cycle where expanding policy capabilities expose nuanced failure modes, which in turn drive skill repository enrichment to propel subsequent policy improvements.

### Loss & Training
During the policy optimization phase, SkillRL employs Group Relative Policy Optimization (GRPO), eliminating the need for a separate critic model while delivering stable, low-variance advantage estimation through group-wise relative normalization.

1. **Cold-Start SFT Loss**: Standard autoregressive cross-entropy loss over teacher-generated skill-augmented traces:
   $$\mathcal{L}_{\text{CE}}(\mathcal{D}_{\text{SFT}}; \theta) = -\sum_{(d, \mathcal{S}, \tau^*) \in \mathcal{D}_{\text{SFT}}} \sum_{t} \log \pi_\theta(a_t^* | o_{\le t}, d, \mathcal{S})$$

2. **GRPO Policy Optimization Objective**: For a given task description $d$ and retrieved skills, the agent samples a group of $G$ complete trajectories $\{\tau^{(1)}, \dots, \tau^{(G)}\} \sim \pi_\theta$. With binary task completion rewards $R_i = r(\tau^{(i)}) \in \{0, 1\}$, the intra-group normalized advantage is defined as:
   $$A_i = \frac{R_i - \text{mean}(\{R_j\}_{j=1}^G)}{\text{std}(\{R_j\}_{j=1}^G)}$$

   Denoting the skill-conditioned probability ratio as $\rho_i = \frac{\pi_\theta(\tau^{(i)} | d, \mathcal{S}_g, \mathcal{S}_{\text{ret}})}{\pi_{\text{old}}(\tau^{(i)} | d, \mathcal{S}_g, \mathcal{S}_{\text{ret}})}$, the policy parameters $\theta$ are updated to maximize:
   $$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{d, \{\tau^{(i)}\}} \left[ \frac{1}{G} \sum_{i=1}^G \min \left( \rho_i A_i, \text{clip}(\rho_i, 1-\epsilon, 1+\epsilon) A_i \right) - \beta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) \right]$$

3. **Key Training Details**: Qwen2.5-7B-Instruct serves as the student base model and OpenAI o3 as the distillation teacher. SFT is conducted with a learning rate of $1 \times 10^{-4}$ for 3 epochs (7,500 examples for ALFWorld, 2,400 for WebShop). RL training uses a learning rate of $1 \times 10^{-6}$, global batch size 64 (micro-batch 16 with 4 gradient accumulation steps), group size $G=8$, KL penalty weight $\beta=0.01$, and an invalid action penalty coefficient of 0.1 over 150 training epochs.

## Key Experimental Results

### Main Results
SkillRL is thoroughly evaluated on ALFWorld (interactive embodied household tasks across 6 subcategories), WebShop (simulated multi-attribute e-commerce navigation), and 7 multi-hop search-augmented question-answering benchmarks. Baselines include leading frontier commercial LLMs, prompt/memory-based agents, standard RL algorithms, and memory-augmented RL methods.

**Table 1: Main performance comparison on ALFWorld and WebShop** (ALFWorld reports subtask and overall success rates in %; WebShop reports average score and purchase success rate in %)

| Category | Method / Model | ALFWorld-Pick | ALFWorld-Look | ALFWorld-Clean | ALFWorld-Heat | ALFWorld-Cool | ALFWorld-Pick2 | ALFWorld-All | WebShop-Score | WebShop-Succ. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Closed-Source Frontier** | GPT-4o | 75.3 | 60.8 | 31.2 | 56.7 | 21.6 | 49.8 | 48.0 | 31.8 | 23.7 |
| | Gemini-2.5-Pro | 92.8 | 63.3 | 62.1 | 69.0 | 26.6 | 58.7 | 60.3 | 42.5 | 35.9 |
| **Open-Source Base** | Qwen2.5-7B-Instruct | 33.4 | 21.6 | 19.3 | 6.9 | 2.8 | 3.2 | 14.8 | 26.4 | 7.8 |
| **Prompt / Memory Agents** | ReAct | 48.5 | 35.4 | 34.3 | 13.2 | 18.2 | 17.6 | 31.2 | 46.2 | 19.5 |
| | Reflexion | 62.0 | 41.6 | 44.9 | 30.9 | 36.3 | 23.8 | 42.7 | 58.1 | 28.8 |
| | Mem0 | 54.0 | 55.0 | 26.9 | 36.4 | 20.8 | 7.7 | 33.6 | 23.9 | 2.0 |
| | ExpeL | 21.0 | 67.0 | 55.0 | 52.0 | 71.0 | 6.0 | 46.3 | 30.9 | 11.2 |
| | MemP | 54.3 | 38.5 | 48.1 | 56.2 | 32.0 | 16.7 | 41.4 | 25.3 | 6.4 |
| | SimpleMem | 64.5 | 33.3 | 20.0 | 12.5 | 33.3 | 3.8 | 29.7 | 33.2 | 8.6 |
| **Standard RL** | RLOO | 87.6 | 78.2 | 87.3 | 81.3 | 71.9 | 48.9 | 75.5 | 80.3 | 65.7 |
| | GRPO | 90.8 | 66.1 | 89.3 | 74.7 | 72.5 | 64.7 | 77.6 | 79.3 | 66.1 |
| **Memory-Augmented RL** | MemRL | 62.8 | 38.5 | 22.2 | 12.5 | 8.0 | 0.0 | 21.4 | 29.5 | 9.2 |
| | EvolveR | 64.9 | 33.3 | 46.4 | 13.3 | 33.3 | 33.3 | 43.8 | 42.5 | 17.6 |
| | Mem0 + GRPO | 78.1 | 54.8 | 56.1 | 31.0 | 65.0 | 26.9 | 54.7 | 58.1 | 37.5 |
| | SimpleMem + GRPO | 89.5 | 36.3 | 60.0 | 50.0 | 64.9 | 26.3 | 62.5 | 67.8 | 46.9 |
| **Proposed Method** | **SkillRL (Ours)** | **97.9** | **71.4** | **90.0** | **90.0** | **95.5** | **87.5** | **89.9** | **85.2** | **72.7** |

**Table 2: Performance on search-augmented QA benchmarks** (SkillRL is trained on NQ and HotpotQA; † and ⋆ denote in-domain and out-of-domain datasets, respectively)

| Method | Single-Hop: NQ† | Single-Hop: TriviaQA⋆ | Single-Hop: PopQA⋆ | Multi-Hop: HotpotQA† | Multi-Hop: 2Wiki⋆ | Multi-Hop: MuSiQue⋆ | Multi-Hop: Bamboogle⋆ | Overall Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5 (Zero-shot) | 11.6 | 35.6 | 1.2 | 16.4 | 22.2 | 4.8 | 14.4 | 15.2 |
| CoT | 12.8 | 35.6 | 3.8 | 16.2 | 22.6 | 6.6 | 24.0 | 17.4 |
| RAG | 27.4 | 58.2 | 17.8 | 25.8 | 23.2 | 9.4 | 16.8 | 25.5 |
| Search-R1 | 39.3 | 61.0 | 39.7 | 37.0 | 40.1 | 14.6 | 36.8 | 38.5 |
| ZeroSearch | 43.6 | 61.8 | 51.5 | 34.6 | 35.2 | 18.4 | 27.8 | 39.1 |
| EvolveR | 43.5 | 63.4 | 44.6 | 38.2 | 42.0 | 15.6 | 54.4 | 43.1 |
| **SkillRL (Ours)** | **45.9** | **63.3** | **45.9** | **43.2** | **40.3** | **20.2** | **73.8** | **47.1** |

### Ablation Study
Systematic ablations isolate the individual contributions of the skill library structure, trajectory abstraction, and training stages:

**Table 3: Ablation study results** (Average success rate in % on ALFWorld and WebShop)

| Component Ablation | Configuration | ALFWorld Succ. (%) | WebShop Succ. (%) | Note |
| :--- | :--- | :---: | :---: | :--- |
| **Full Architecture** | **SkillRL (Full Model)** | **89.9** | **72.7** | Full framework with hierarchical library, SFT, and recursive evolution |
| **Skill Library Structure** | w/o Hierarchical | 76.8 | 61.4 | Removes universal general skills, dropping 13.1% and 11.3% |
| | w/o Skill Lib. (Raw Trajectories) | 61.7 | 50.2 | Replaces skills with raw trajectories; largest drop (22-28%), validating abstraction |
| **Training Pipeline** | w/o Cold-Start SFT | 65.2 | 46.5 | Base model cannot parse/apply skills without demonstration, dropping >24% |
| | w/o Dynamic Evolution | 84.4 | 70.3 | Static skill library fails to address emergent failure modes (-5.5% / -2.4%) |

### Key Findings
- **Skill Abstraction Outperforms Raw Trajectory Storage**: Replacing distilled skills with raw trajectories (w/o Skill Lib.) precipitates a severe performance drop of 28.2% on ALFWorld. Furthermore, the hybrid baseline Mem0+GRPO trails SkillRL by 35.2% in overall success rate, confirming that uncompressed trajectories inject detrimental noise that obfuscates policy learning.
- **Pronounced Advantages in Long-Horizon Subtasks**: On ALFWorld, SkillRL achieves its highest margins over standard GRPO on the most challenging, multi-step subtasks: Cool (+23.0%) and Pick2 (+22.8%). The structured guidance—such as verifying an object is held before looking for a receptacle—effectively prevents state tracking failures.
- **Context Footprint Reduction and Faster Convergence**: Compared to raw-memory baselines averaging $\sim$1,450 tokens, SkillRL maintains an average prompt length under 1,300 tokens (a 10.3% context reduction). Concurrently, recursive evolution accelerates convergence: SkillRL surpasses an 80% success rate within 60 RL steps, whereas non-evolving baselines require 90 steps to reach a lower asymptotic performance ceiling.
- **Robust Out-of-Domain Reasoning Transfer**: Despite training only on NQ and HotpotQA, SkillRL achieves 73.8% on the out-of-domain multi-hop Bamboogle benchmark (+19.4% over EvolveR), demonstrating that procedural skill distillation fosters domain-agnostic reasoning patterns.

## Highlights & Insights
- **Dual-Track Counterfactual Failure Distillation**: Rather than merely emulating successful trajectories, SkillRL extracts structured "failure point $\rightarrow$ flawed action $\rightarrow$ counterfactual correction $\rightarrow$ preventive principle" heuristics from failures, building effective guardrails against recurring pitfalls.
- **Bi-Directional Co-Evolution of Skills and Policy**: Unlike traditional RL frameworks where prompt context remains fixed, SkillRL dynamically co-evolves external symbolic skills with internal policy weights based on validation bottlenecks, synthesizing symbolic interpretability with neural adaptability.
- **Surpassing Massive Frontier Models with a 7B Base**: Empowered by SkillRL, the open-weight Qwen2.5-7B-Instruct substantially outperforms closed-source giants on ALFWorld, exceeding GPT-4o (89.9% vs. 48.0%) and Gemini-2.5-Pro (89.9% vs. 60.3%), highlighting the efficacy of structured experiential learning over raw model scale.

## Limitations & Future Work
- **Dependency on High-End Teacher Distillation**: Initial skill synthesis and cold-start demonstration generation rely on advanced proprietary models (OpenAI o3), making self-contained offline bootstrapping with small models an open challenge.
- **Scalability and Conflict in Massive Skill Inventories**: As environments become increasingly open-ended, the SkillBank expands (growing from 55 to 100 skills in experiments). Scaling to thousands of skills may introduce semantic retrieval conflicts, necessitating principled skill pruning and consolidation mechanisms.
- **Extension to Continuous Control and Complex Software Repositories**: The current evaluation is centered on discrete action environments (ALFWorld, WebShop, web search). Extending this paradigm to continuous physical robotics and full-scale software engineering agents represents an important future direction.

## Related Work & Insights
- **vs Reflexion / Mem0 / ExpeL**: Conventional memory-augmented agents store unstructured verbal reflections or raw trajectories in external stores without updating policy parameters. SkillRL achieves a 10–20$\times$ compression into modular skill primitives and directly optimizes the policy weights via RL.
- **vs EvolveR / MemRL**: MemRL freezes the base policy and only updates memory access via RL, while EvolveR relies on coarse trajectory pools. SkillRL provides a complete co-evolution pipeline spanning hierarchical distillation, cold-start grounding, GRPO optimization, and recursive failure-driven skill expansion.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant combination of counterfactual skill distillation with recursive policy-skill co-evolution in reinforcement learning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across embodied tasks, e-commerce, and 7 search-augmented benchmarks with detailed ablations and context efficiency analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive narrative structure, lucid methodological breakdown, and well-designed figures.
- Value: ⭐⭐⭐⭐⭐ Establishes a compelling and practical paradigm for developing self-evolving, sample-efficient agents through skill abstraction.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Q-MMR: Off-Policy Evaluation via Recursive Reweighting and Moment Matching](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/q-mmr_off-policy_evaluation_via_recursive_reweighting_and_moment_matching/)
- [\[NeurIPS 2026\] Auction-Based Online Policy Adaptation for Evolving Objectives](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/auction-based_online_policy_adaptation_for_evolving_objectives/)
- [\[ICLR 2026\] Self-Improving Skill Learning for Robust Skill-based Meta-Reinforcement Learning](../../ICLR2026/reinforcement_learning/self-improving_skill_learning_for_robust_skill-based_meta-reinforcement_learning.md)
- [\[NeurIPS 2026\] Dyna-Style Safety Augmented Reinforcement Learning: Staying Safe in the Face of Uncertainty](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/dyna_style_safety_augmented_reinforcement_learning_staying_safe_in_the_face_of_u/)
- [\[NeurIPS 2026\] Unifying Goal-Conditioned RL and Unsupervised Skill Learning via Control-Maximization](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/unifying_goal-conditioned_rl_and_unsupervised_skill_learning_via_control-maximiz/)

</div>

<!-- RELATED:END -->

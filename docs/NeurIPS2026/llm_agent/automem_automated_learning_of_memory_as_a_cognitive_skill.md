---
date: 2026-10-29
content_hash: 398b0ded6d8d6454
description: '[NeurIPS 2026][LLM Agent][metamemory] AutoMem reframes memory management
  as an agent''s self-directed cognitive skill over file-system primitives, employing
  two automated meta-LLM outer loops to optimize memory scaffold architecture and
  fine-tune a dedicated memory specialist, delivering a 2x to 4x performance boost
  on long-horizon games without altering the underlying world-action model weights.'
tags:
- NeurIPS 2026
- LLM Agent
- metamemory
- file-system external memory
- agent scaffold optimization
- memory specialist
- long-horizon decision-making agents
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/automem_automated_learning_of_memory_as_a_cognitive_skill/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/automem_automated_learning_of_memory_as_a_cognitive_skill/) for clean math rendering, diagrams, and cross-venue search.

# AutoMem: Automated Learning of Memory as a Cognitive Skill

**Conference**: NeurIPS 2026  
**arXiv**: [2607.01224](https://arxiv.org/abs/2607.01224)  
**OpenReview**: [https://openreview.net/forum?id=gOtWoYZuUo](https://openreview.net/forum?id=gOtWoYZuUo)  
**Code**: [https://github.com/autoLearnMem/AutoMem](https://github.com/autoLearnMem/AutoMem)  
**Area**: LLM Agent  
**Keywords**: metamemory, file-system external memory, agent scaffold optimization, memory specialist, long-horizon decision-making agents  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/automem_automated_learning_of_memory_as_a_cognitive_skill/](https://en.papernotes.org/NeurIPS2026/llm_agent/automem_automated_learning_of_memory_as_a_cognitive_skill/)  

## TL;DR
AutoMem reframes memory management as an agent's self-directed cognitive skill over file-system primitives, employing two automated meta-LLM outer loops to optimize memory scaffold architecture and fine-tune a dedicated memory specialist, delivering a 2x to 4x performance boost on long-horizon games without altering the underlying world-action model weights.

## Background & Motivation
In LLM-based autonomous agent research, sustaining robust decision-making over long horizons spanning thousands or tens of thousands of steps remains a major challenge. When human working memory is overwhelmed, people rely on metamemory—the metacognitive skill of deciding what is worth remembering, when to retrieve it, and how to structure external media like notes, indexes, and files. Conversely, prevailing LLM systems typically treat memory as an immutable, hand-engineered engineering module, such as vector databases with fixed retrieval top-$k$, sliding summary buffers, or static scratchpads. These approaches enforce rigid storage and lookup protocols, depriving the model of autonomy over its memory processes and frequently causing severe memory bloat, irrelevant retrievals, and lost critical historical facts in complex, non-stationary environments.

Fostering authentic metamemory in agents requires advancement along two complementary dimensions: the organizational scaffold supporting the memory skill (prompts, file schemas, validation logic, and action vocabulary) and the parametric proficiency of the model executing those operations. Yet both dimensions fiercely resist manual heuristic tuning in long-horizon environments. An episode may unfold across tens of thousands of turns, where an unnoticed memory error committed at step 50 (such as logging corrupted coordinates or failing to register a vital item) may only manifest hundreds of steps later as wandering, confusion, or catastrophic failure. The extreme temporal delay between cause and effect renders manual human analysis of massive long-horizon trajectories utterly intractable.

The core insight of this paper is that a capable large language model can serve as an automated meta-reviewer, auditing full execution logs spanning thousands of steps to diagnose systemic memory defects just as an expert code reviewer would. **Core idea: promote memory management to first-class file-system operations on equal footing with world actions, establishing two automated outer loops: an initial loop where a meta-LLM iteratively refactors the code and prompt scaffold via trajectory-level diagnosis to raise structural limits, followed by a second loop where a meta-training engine curates the agent's own experience and fine-tunes a dedicated memory specialist to surpass parametric proficiency ceilings.**

## Method

### Overall Architecture
AutoMem consists of an inner-loop agent coupled with two decoupled, automated outer optimization loops. In each turn of an episode, the inner-loop agent integrates standard operating system primitives (`<|APPEND|>`, `<|READ|>`, `<|SEARCH|>`, `<|UPSERT_MAP|>`) directly into its action space, sequentially executing a LOG routine (deciding whether and how recent environmental observations should be recorded into external files) and a PLAN routine (retrieving relevant context from memory files and committing the next physical action).

The two outer loops systematically optimize structural design and parametric capability in sequence. Outer Loop 1 (Scaffold Optimizer) employs a high-capacity meta-LLM to review the agent's complete trajectory logs, dynamically refactoring prompts, code checks, and file schemas. Outer Loop 2 (Proficiency Training Engine) takes the converged scaffold, harvests an extensive pool of self-generated trajectory experiences, and uses the meta-LLM to jointly filter clean memory demonstrations and search LoRA hyperparameters. This produces a dedicated memory specialist model that operates alongside a frozen gameplay model at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long-horizon execution traces & memory directory logs"] --> B["Outer Loop 1: Trajectory-level diagnosis & scaffold refactoring<br/>Meta-LLM audits full logs and evolves schemas & prompts"]
    B --> C["Converged optimal memory scaffold v_final"]
    C --> D["Outer Loop 2: Joint self-experience curation & LoRA engine<br/>Meta-LLM filters pure memory samples and tunes LoRA configs"]
    D --> E["Decoupled two-model inference deployment<br/>Memory specialist handles LOG/PLAN + frozen base model"]
```

### Key Designs

**1. Memory as file-system operations: first-class cognitive actions in a unified space**
To address the inflexibility of hard-coded memory modules in non-stationary environments, AutoMem elevates file-system operations to first-class citizens alongside world actions. Rather than querying an opaque black-box vector database, the agent directly interacts with a structured on-disk directory via generated special tokens. During the LOG phase, the agent evaluates whether the latest observation holds long-term utility, executing file creation, overwriting, or appending commands. During the PLAN phase, it initiates search queries against specific files to ground its current observation before deciding on a world action. Unifying memory and task decisions into a single trace grants full behavioral observability, enabling the outer loops to trace, attribute, and refine every memory choice across the entire trajectory.

**2. Outer Loop 1: automated memory scaffold refactoring via trajectory-level audits**
Addressing the delayed-consequence barrier where humans cannot manually audit massive logs to identify subtle memory mistakes, Outer Loop 1 employs Claude Opus as an automated code auditor. The meta-LLM receives complete traces spanning up to tens of thousands of steps, inspecting intermediate memory directory states alongside the agent's Python scaffold. It autonomously identifies bottlenecks; for example, in NetHack, it detected that an append-only map file amassed thousands of redundant coordinate lines, rapidly exhausting the context window. The meta-LLM resolved this by creating the coordinate-keyed `<|UPSERT_MAP|>` operation to ensure clean deduplication, while offloading inventory and status tracking to programmatic scaffold updates. Revisions must pass a strict performance gate on fixed-seed evaluation runs to be retained, typically converging within 2 to 5 iterations to exhaust the structural ceiling.

**3. Outer Loop 2: joint data curation and hyperparameter search for the memory specialist**
Once scaffold modifications reach their performance ceiling, the remaining bottleneck shifts to the model's parametric capacity to reason over memory operations. Outer Loop 2 tackles this by training a dedicated memory specialist entirely on the agent's self-generated experience, eliminating reliance on human annotations. The meta-training engine analyzes unlabeled traces gathered under the optimized scaffold, acting as an exacting filter rather than a generative teacher. The meta-LLM jointly determines data selection thresholds, dataset composition, and LoRA hyperparameters (rank, learning rate, batch size). Training data undergoes deterministic post-processing: actions consisting solely of gameplay moves without memory reasoning are discarded, and composite samples are trimmed to strip out physical action strings, ensuring gradient updates target memory proficiency directly.

**4. Decoupled two-model inference architecture**
To prevent fine-tuning from corrupting the model's task-action formatting or degrading its generalized gameplay reasoning, AutoMem implements a decoupled inference setup. During test deployment, a single unified conversation history is maintained across two distinct model instances: the fine-tuned LoRA memory specialist executes the LOG routine and handles initial memory file search during the PLAN routine; control is then seamlessly transferred to the frozen base model (Gameplay Model) via a concise handoff prompt, allowing it to issue optional further reads before executing the final physical action. This division of labor enforces a disciplined consult-before-write retrieval behavior while preserving the open-weight base model's zero-shot planning robustness.

### Loss & Training
For Outer Loop 2, the inner-loop base model is Qwen2.5-32B-Instruct. Training is conducted with DeepSpeed ZeRO-3, bf16 precision, a maximum context length of $16384$, the AdamW optimizer, and a cosine learning rate scheduler with a $5\%$ warmup ratio. The environment-specific optimal configurations searched by the meta-training engine are:
- **Crafter**: 1,597 curated examples, LoRA $r=256$, $\alpha=512$, effective batch size $=32$, learning rate $=5\times 10^{-5}$, trained for 4 epochs (targeting attention modules).
- **MiniHack**: 444 curated examples, LoRA $r=128$, $\alpha=256$, effective batch size $=16$, learning rate $=5\times 10^{-5}$, trained for 3 epochs.
- **NetHack**: 800 curated examples, LoRA $r=256$, $\alpha=512$, effective batch size $=32$, learning rate $=5\times 10^{-5}$, trained for 1 epoch.

## Key Experimental Results

### Main Results
Evaluated on the BALROG long-horizon benchmark across Crafter (survival and crafting, 22 achievements), MiniHack (8 navigation and puzzle tasks), and NetHack (procedurally generated rogue-like dungeons spanning $10^4 \sim 10^5$ steps), performance is measured by the game progression rate (scaled to 0–100%).

| Agent / Model | Context / Memory Architecture | Crafter (%) | MiniHack (%) | NetHack (%) |
|---|---|---|---|---|
| Gemini-3-Pro | BALROG Frontier Leaderboard | $57.3 \pm 4.4$ | $40.0 \pm 7.7$ | $6.8 \pm 3.2$ |
| Gemini-3.1-Pro-Thinking | BALROG Frontier Leaderboard | $55.0 \pm 6.4$ | $27.5 \pm 7.1$ | $2.6 \pm 0.3$ |
| Claude-Opus-4.5 | BALROG Frontier Leaderboard | $49.5 \pm 3.1$ | $27.5 \pm 7.1$ | $2.0 \pm 0.5$ |
| DeepSeek-R1 (671B) | BALROG Frontier Leaderboard | $36.4 \pm 3.8$ | $25.0 \pm 6.8$ | $1.4 \pm 0.5$ |
| Qwen2.5-72B-Instruct | BALROG Frontier Leaderboard | $27.3 \pm 3.6$ | $5.0 \pm 3.4$ | $0.3 \pm 0.3$ |
| Qwen2.5-32B-Instruct | Sliding Window (16 steps) | $19.55 \pm 3.46$ | $2.50 \pm 2.47$ | $0.00 \pm 0.00$ |
| Qwen2.5-32B-Instruct | Sliding Window + Chain-of-Thought | $17.27 \pm 2.71$ | $10.00 \pm 4.74$ | $0.00 \pm 0.00$ |
| **Qwen2.5-32B-Instruct (AutoMem)** | **Base File-System Memory v0** | $25.00 \pm 5.50$ | $7.50 \pm 4.16$ | $0.42 \pm 0.37$ |
| **Qwen2.5-32B-Instruct (AutoMem)** | **+ Scaffold Optimization (Loop 1)** | $47.27 \pm 2.05$ | $27.50 \pm 7.06$ | $1.57 \pm 0.35$ |
| **Qwen2.5-32B-Instruct (AutoMem)** | **+ Memory Training (Loop 2)** | **$51.36 \pm 3.81$** | **$30.00 \pm 7.25$** | **$1.85 \pm 0.44$** |

### Ablation Study
The paper rigorously assesses behavioral metrics tracking how scaffold evolution (v0 to the converged version) improves gameplay and memory mechanics:

| Diagnostic Metric & Domain | Initial Baseline (v0) | Converged Scaffold (Scaffold Opt.) | Quantitative Shift / Trend |
|---|---|---|---|
| Crafter Unproductive Action Rate (stuck/oscillating) | Frequent oscillation | Decisive progression | Relative drop of $\sim 35\%$ |
| MiniHack Unproductive Action Rate (stuck/oscillating) | Aimless wandering | Coherent navigation | Relative drop of $\sim 65\%$ |
| NetHack Unproductive Action Rate (stuck/oscillating) | Wall bumping | Goal-oriented descent | Relative drop of $\sim 32\%$ |
| Crafter Redundant Memory Writes | Continuous append | Lean updates | Relative reduction of $\sim 68\%$ |
| NetHack Redundant Memory Writes | Coordinate explosion | `<\|UPSERT_MAP\|>` deduplication | Relative reduction of $\sim 83\%$ |
| NetHack Per-step Memory Growth | 138 chars/step | 6 chars/step | Size compressed by $95\%$ |
| Crafter Empty-Search Rate (SEARCH with no match) | Frequent misses | Accurate targeting | Relative drop of $\sim 50\%$ |

Furthermore, the impact of Outer Loop 2 fine-tuning on internalized memory discipline is measured by the write-to-search ratio during the LOG phase (lower values indicate more retrieval validation before modifying memory):
- **Crafter**: Base model $0.84 \to$ Fine-tuned specialist $0.39$ ($-54\%$).
- **MiniHack**: Base model $2.89 \to$ Fine-tuned specialist $0.82$ ($-72\%$).
- **NetHack**: Base model $4.66 \to$ Fine-tuned specialist $1.31$ ($-72\%$).

### Key Findings
- **Memory optimization yields higher leverage than model scaling**: Optimizing the memory scaffold alone without altering model weights enables the 32B model to outperform the 72B version of the same family by a wide margin, and even surpasses the 671B DeepSeek-R1. This demonstrates that structured memory management provides greater leverage than raw parameter count in long-horizon domains.
- **Cross-space synergy between memory and task behavior**: Restructuring memory schemas and deduplicating map entries cuts unproductive agent actions (getting stuck or oscillating) by $32\% \sim 65\%$. The saved environment steps translate directly into exploration and resource crafting.
- **Specialist training internalizes consult-before-write discipline**: Focused supervised loss in Outer Loop 2 prompts the memory specialist to search existing files extensively before appending content, decreasing the write-to-search ratio by $54\% \sim 72\%$ across all environments.

## Highlights & Insights
- **Formulating metamemory as an active, trainable skill**: Rather than viewing external memory as a static infrastructure module, the authors cast memory encoding, updating, and retrieval as cognitive actions in a unified space, providing a clean conceptual framework for agent self-regulation.
- **Dual-loop complementary optimization**: Outer Loop 1 uses code refactoring to advance structural ceilings, while Outer Loop 2 applies LoRA fine-tuning on self-experience to overcome parametric proficiency limits, establishing an effective synergy.
- **Decoupled deployment preserves core competence**: Training only the memory specialist while keeping the gameplay model frozen prevents catastrophic forgetting and formatting degradation, ensuring memory gains stack cleanly onto existing capabilities.

## Limitations & Future Work
- **Episodic boundary constraint**: External memory resets at the start of each episode, leaving cross-episode continual learning and lifelong skill retention for future work.
- **Environment-specific scaffold specialization**: Because mechanics vary greatly across games, separate scaffolds and specialists were evolved for each environment. Developing a domain-agnostic, generalizable memory scaffold remains an open problem.
- **Heavy dependence on proprietary meta-LLMs**: Scaffold auditing and training curation rely on high-capacity models like Claude Opus 4.6 and 4.7; less capable meta-reviewers may struggle to extract meaningful causal signals from massive traces.

## Related Work & Insights
- **vs MemGPT / A-MEM**: MemGPT employs OS-inspired virtual paging, and A-MEM incorporates agentic forgetting mechanisms, but both rely on predefined, hard-coded heuristics. AutoMem enables agents to manage flexible file-system operations and dynamically evolves those interaction rules via meta-LLMs.
- **vs ADAS / AFlow / EvolveMem**: ADAS and AFlow focus on general code-based agentic workflow search, while EvolveMem optimizes retrieval configurations for short-horizon QA. AutoMem addresses multi-thousand-step interactive trajectories via joint code refactoring and model fine-tuning.
- **vs MeMo**: MeMo trains a dedicated memory model for static document question-answering. AutoMem trains a dynamic memory specialist tailored for embodied, long-horizon decision-making tasks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering reformulation of metamemory as learned file-system operations optimized via dual meta-LLM loops]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive evaluations across three challenging BALROG benchmarks with rigorous behavioral ablation studies]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptional clarity, rigorous logical flow, and highly effective qualitative and quantitative presentations]
- Value: ⭐⭐⭐⭐⭐ [Demonstrates a high-leverage pathway for open-weight models to match proprietary frontier systems on long-horizon tasks]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SkillOrchestra: Learning to Route Agents via Skill Transfer](skillorchestra_learning_to_route_agents_via_skill_transfer.md)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] Defense-as-Skill: Evolving Runtime Guard Skill for Skill-Augmented Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/defense_as_skill_evolving_runtime_guard_skill_for_skill_augmented_agents/)
- [\[NeurIPS 2026\] From History to State: Constant-Context Skill Learning for LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/from_history_to_state_constant_context_skill_learning_for_llm_agents/)

</div>

<!-- RELATED:END -->

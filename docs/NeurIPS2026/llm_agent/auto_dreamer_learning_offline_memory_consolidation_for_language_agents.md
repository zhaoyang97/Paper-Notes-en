---
title: >-
  [Paper Note] Auto-Dreamer: Learning Offline Memory Consolidation for Language Agents
description: >-
  [NeurIPS 2026][LLM Agent][Memory Consolidation] Decouples fast per-session writing from learned offline region rewriting with counterfactual RL reward, achieving state-of-the-art agent performance with up to 12x smaller memory banks.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Language Agents
  - Memory Consolidation
  - Reinforcement Learning
date: 2026-10-29
content_hash: fc33843d0480a897
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/auto_dreamer_learning_offline_memory_consolidation_for_language_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/auto_dreamer_learning_offline_memory_consolidation_for_language_agents/) for clean math rendering, diagrams, and cross-venue search.

# Auto-Dreamer: Learning Offline Memory Consolidation for Language Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.20616](https://arxiv.org/abs/2605.20616)  
**OpenReview**: [https://openreview.net/forum?id=SR1n2zkaBO](https://openreview.net/forum?id=SR1n2zkaBO)  
**Area**: LLM Agent  
**Keywords**: language agents, offline memory consolidation, region rewriting, reinforcement learning, counterfactual utility reward  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/auto_dreamer_learning_offline_memory_consolidation_for_language_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/auto_dreamer_learning_offline_memory_consolidation_for_language_agents/)  

## TL;DR
Inspired by complementary learning systems theory, Auto-Dreamer decouples fast per-session memory writing from slow offline region rewriting, using GRPO with a counterfactual utility reward to boost agent success rates while compressing active memory banks by up to 12×.

## Background & Motivation
When language agents are deployed over continuous streams of related tasks, long-term memory serves as far more than a retrieval cache for past entities or user preferences; it is the fundamental mechanism for converting raw experience into reusable skills, environmental knowledge, and behavioral priors that enhance future decision-making. Existing memory frameworks typically couple memory acquisition and consolidation into a single online update step following each interaction session. Operating with such a localized view prevents the agent from observing cross-session invariant structures, abstracting shared procedures, resolving contradictory factual claims, or pruning redundant and noisy notes. Furthermore, existing reinforcement learning-based memory managers primarily focus on online construction or retrieval policies without explicit downstream utility objectives, making them unable to discern which memory items are truly load-bearing versus redundant overhead.

The core tension underlying this problem is that a memory system must maintain high plasticity and low latency for rapidly capturing raw session observations, while simultaneously requiring global evidence across multiple sessions for slow reorganization and abstraction. Conventional entry-level CRUD (Create, Read, Update, Delete) operations allow past memories to persist indefinitely by default unless explicitly deleted. Consequently, memory stores expand monotonically over time, precipitating severe retrieval competition, token bloat, and context degradation.

Drawing inspiration from the complementary learning systems (CLS) theory in cognitive neuroscience—where a fast hippocampal system encodes individual episodes while a slower neocortical system gradually extracts shared structure across episodes—Auto-Dreamer translates this principle into an operational memory design. **Core idea: explicitly decouple memory into a two-timescale architecture of fast local writing and slow offline region rewriting, framing consolidation as a provenance-grounded region replacement operator trained via GRPO with counterfactual utility rewards that induce cross-session abstraction, deduplication, and forgetting by default.**

## Method

### Overall Architecture
Auto-Dreamer keeps the downstream task agent, the retriever, the per-session writer, and the memory schema frozen, learning exclusively an offline consolidator policy. In the online regime, a prompted writer appends typed memory entries (semantic facts and procedural how-tos) to the bank after each session, embedding provenance links pointing back to the raw source trajectories. At a regular cadence of $k$ completed sessions, the system extracts a dynamic working region comprising recently written entries and recently retrieved older entries. The consolidator then executes a bounded multi-step tool-use rollout over this working region and its provenance evidence, synthesizing a fresh, compact replacement set that supersedes the original region in the memory bank. During training, the consolidator policy is optimized offline using GRPO on local banks evaluated against downstream tasks, with credit assigned via task performance and counterfactual masking rewards.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: task trajectory stream τ"] --> B["Stage 1: Fast online local memory writing<br/>Append-only typed entries with provenance links"]
    B --> C["Stage 2: Dynamic working region selection<br/>Union of newly written and recently retrieved entries"]
    C --> D["Stage 3: Bounded tool rollout & provenance grounding<br/>Inspect evidence via search, check, and get_source_trace"]
    D --> E["Stage 4: Region rewriting & replacement semantics<br/>Synthesized replacement set supersedes working region"]
    E --> F["Stage 5: GRPO training with counterfactual utility reward<br/>Downstream return + random masking credit penalty"]
    F --> G["Output: compact, generalizable long-term memory bank"]
```

### Key Designs

**1. Two-timescale memory separation: balancing plastic recording with global synthesis**

Attempting to resolve conflicts and compress memories within the online loop causes high per-step latency and risks overwriting still-evolving context. Auto-Dreamer enforces a clean temporal division: the online writer operates strictly locally, without searching or editing past memory, appending typed entries with short names $n$, bodies $s$, and trajectory pointers. This guarantees high plasticity and rapid experience logging. Slower cross-session challenges—such as general procedure induction, contradiction resolution, and obsolete detail pruning—are delegated entirely to the offline consolidator operating on global evidence across multiple sessions.

**2. Region rewriting operator: structural compactness via replacement semantics**

In traditional CRUD memory models, existing memories persist indefinitely unless a controller explicitly issues deletion commands, making memory reduction an uphill battle. Auto-Dreamer reformulates consolidation as region rewriting:
$$\mathrm{Write}(\mathcal{B},\mathcal{R},\mathcal{T}_{\mathcal{R}})=(\mathcal{B}\setminus\mathcal{R})\cup C_{\theta}(\mathcal{R},\mathcal{T}_{\mathcal{R}})$$
where $\mathcal{R}\subseteq\mathcal{B}$ denotes the active working region, $\mathcal{T}_{\mathcal{R}}$ is its provenance trajectory set, and $C_\theta$ synthesizes a fresh replacement set $\mathcal{S}$ that completely supersedes $\mathcal{R}$. Under this replacement semantics, old entries are treated merely as read-only evidence. Information survives into future sessions if and only if it is re-synthesized into the replacement set. Consequently, abstraction, deduplication, conflict resolution, and omission-based forgetting become default structural properties of the operator rather than auxiliary tasks.

**3. Bounded tool-use rollout with provenance grounding: grounding abstractions in raw traces**

To avoid hallucination during cross-session summarization and to verify conflicting claims, the consolidator operates as an interactive tool-using agent rather than a single-pass generator. Within a bounded turn budget, it navigates the reference bank using `search_memory` and `check_memory`, and calls `get_source_trace` to retrieve full observation-action traces for concrete verification. Once high-level regularities are corroborated across multiple traces, it issues `synthesize` calls with explicit provenance citations and terminates with `terminate`. Provenance analysis shows that synthesized entries cite an average of five source entries, validating that the consolidator distills multi-session consensus rather than transcribing local entries.

**4. Local bank GRPO training with counterfactual utility rewards: identifying load-bearing knowledge**

Training the consolidator on a growing global bank causes severe credit assignment diffusion. Auto-Dreamer trains the consolidator on self-contained local banks $\mathcal{B}_g^\star = \mathcal{S}_g$, directly matching the unit of credit assignment to the candidate replacement set produced by rollout $g$. The policy is updated using GRPO with a composite reward:
$$r_g = U_{\mathcal{V}}(\mathcal{S}_g) + \alpha\, r_{\mathrm{cf}}(\mathcal{S}_g; \mathcal{V})$$
where $U_{\mathcal{V}}(\mathcal{S})$ denotes the mean downstream task return on evaluation set $\mathcal{V}$, and $r_{\mathrm{cf}}$ computes the counterfactual performance margin under random uniform entry masking:
$$r_{\mathrm{cf}}(\mathcal{S}_g; \mathcal{V}) = U_{\mathcal{V}}(\mathcal{S}_g) - \mathbb{E}_{\widetilde{\mathcal{S}}\sim q_{\rho}(\cdot\mid\mathcal{S}_g)}\left[U_{\mathcal{V}}(\widetilde{\mathcal{S}})\right]$$
When an entry is truly load-bearing, masking it incurs a steep drop in downstream return, yielding a large positive counterfactual reward. Conversely, redundant duplicate entries leave downstream performance unaffected under masking, receiving zero bonus, while harmful misguidance yields a negative score when removed. This counterfactual shaping guides the policy toward high-utility, compact representations.

### A Worked Example
Consider the `find-animal` task family in ScienceWorld, where the agent starts in a kitchen containing prominent distractors like apples, oranges, and refrigerators:
1. **Fast writing**: During initial failed exploration, the local writer appends separate episodic notes: "focusing on banana failed", "focusing on apple failed", and "failed to find animal in kitchen".
2. **Working region & provenance review**: At consolidation cadence $k=10$, these entries enter the working region. The consolidator calls `get_source_trace` to inspect the trajectories, recognizing that in each episode the agent failed because it interacted with salient distractors in the spawn room before locating the target.
3. **Region rewriting**: The consolidator retires the instance-specific entries and synthesizes two clean rules: a procedural recipe `find-entity-general-procedure-synthesized` (directing the agent to teleport outside first, focus on and pick up the animal, and teleport to the destination room) and a critical negative semantic rule `avoid-wrong-focus` (warning that salient fruit in the spawn room are distractors that trigger immediate episode failure).
4. **Task inference**: On a new held-out episode `find-animal::254`, the agent retrieves these rules, avoids the distractor banana on the kitchen table, teleports outside to collect a toad, and completes the goal in 5 steps.

### Loss & Training
The consolidator is initialized from Qwen3-14B and trained via GRPO on ScienceWorld offline trajectories. The policy is optimized using AdamW with a constant learning rate of $1\times 10^{-6}$ and a low-variance KL coefficient of $\beta=1\times 10^{-3}$ over 200 steps. Training batches comprise 16 prompts with a rollout group size of $G=8$. Counterfactual masking evaluates a fraction $\rho=0.5$ with weight $\alpha=0.5$, accompanied by a format penalty of 0.5. The consolidator is never retrained or tuned on ALFWorld or WebArena.

## Key Experimental Results

### Main Results
In continual-memory deployment across an evolving task stream, the active memory starts empty and updates dynamically. Auto-Dreamer achieves state-of-the-art success rates (SR, %), lowest active memory token counts (#Tok), and highest area under the cumulative success curve (AUC):

| Environment | Metric | Auto-Dreamer (Ours) | Strongest Baseline | Baseline Name | Margin / Ratio |
|---|---|---|---|---|---|
| ScienceWorld | Success Rate (SR, %) | **41.1** | 34.1 | UMEM | +7.0 pp |
| ScienceWorld | Active Memory Tokens (#Tok) | **6,947** | 80,918 | UMEM | **11.6× smaller** |
| ScienceWorld | Cumulative Success AUC | **0.411** | 0.353 | UMEM | +0.058 |
| ALFWorld | Success Rate (SR, %) | **60.2** | 58.4 | UMEM | +1.8 pp |
| ALFWorld | Active Memory Tokens (#Tok) | **10,954** | 62,947 | UMEM | **5.7× smaller** |
| ALFWorld | Cumulative Success AUC | **0.585** | 0.566 | Mem-$\alpha$ | +0.019 |
| WebArena | Success Rate (SR, %) | **52.3** | 52.0 | LightMem / AWM | +0.3 pp |
| WebArena | Active Memory Tokens (#Tok) | **927** | 370,874 | LightMem | **400× smaller** |
| WebArena | Cumulative Success AUC | **0.628** | 0.597 | AWM | +0.031 |

In the controlled single-pass consolidation study (Panel B, isolating the consolidation operator on a fixed pre-built bank $\mathcal{B}_0$), Auto-Dreamer reaches **72.7%** SR (634 tokens) on ALFWorld, exceeding ExpeL (70.1%, 2,942 tokens); on ScienceWorld, it reaches **44.3%** SR (539 tokens), surpassing Mem0 (42.0%, 1,609 tokens).

### Ablation Study
The ablation isolates the impact of offline consolidation, reinforcement learning, and counterfactual utility:

| Configuration | ScienceWorld SR (%) | ScienceWorld #Tok | ALFWorld SR (%) | ALFWorld #Tok | Description |
|---|---|---|---|---|---|
| Full Auto-Dreamer | **41.1** | 6,947 | **60.2** | 10,954 | Full model (region rewriting + GRPO + $r_{\mathrm{cf}}$) |
| Auto-Dreamer (Untrained) | 31.4 | **5,700** | 59.2 | **6,900** | Pipeline with region rewriting, but without RL training |
| Writer-only (No consolidation) | 29.6 | 61,679 | 48.0 | 50,735 | Online per-session writer only, no consolidation |
| w/o $r_{\mathrm{cf}}$ (No counterfactual reward) | Similar raw env reward | Monotonically expanding | Similar raw env reward | Monotonically expanding | Omitting $r_{\mathrm{cf}}$ causes memory bank bloat during training |

Cadence sweeps ($k \in \{1, 5, 20\}$) demonstrate that $k=10$ provides the optimal balance on ScienceWorld: $k=1$ lacks cross-session evidence for abstraction, while $k=20$ overwhelms the consolidator context with oversized working regions.

### Key Findings
- **Region rewriting drives structural compression**: The untrained consolidator immediately reduces memory size by 6–11× compared to writer-only baselines, confirming that region replacement semantics intrinsically enforce deduplication and pruning.
- **GRPO provides high-leverage qualitative abstraction**: RL training yields substantial downstream success gains (+9.7 pp on ScienceWorld), teaching the model to identify transferable procedures and critical negative constraints.
- **Counterfactual utility bounds bank expansion**: Without $r_{\mathrm{cf}}$, GRPO greedily accumulates memory items to maximize reward, causing bank explosion; $r_{\mathrm{cf}}$ shapes the policy to converge on compact, load-bearing cores.
- **Robust zero-shot cross-domain & cross-backbone transfer**: Trained exclusively on ScienceWorld, the consolidator generalizes out-of-the-box to ALFWorld and WebArena, and seamlessly operates over writer backbones shifting from Qwen3-14B to Gemini-3.1-flash-lite-preview.

## Highlights & Insights
- **Replacement semantics make forgetting the default**: Rather than managing explicit delete operations across thousands of historical entries, treating working regions as read-only evidence ensures that only re-synthesized knowledge survives.
- **Counterfactual masking provides self-supervised credit**: Measuring the downstream performance drop caused by masking synthesized memories offers an elegant, label-free reward for isolating load-bearing knowledge and penalizing redundancy.
- **Negative lessons are as crucial as positive recipes**: Unlike success-only template induction systems (e.g., AWM), synthesizing warnings from failed trajectories shields agents from lethal initial-step distractions.

## Limitations & Future Work
- **Textual observation scope**: Experiments are currently limited to text-mediated environments (ALFWorld, ScienceWorld, WebArena AXTree), leaving multimodal integration with vision frames or continuous embodied trajectories unexplored.
- **Local bank surrogate objective**: Training evaluates local replacement sets independently, whereas online deployment integrates them into an evolving global bank; exploring long-range hierarchical bank structures remains promising.
- **Over-compression of instance-specific details**: On tasks requiring granular spatial memorization (such as `look_at_obj_in_light` in ALFWorld), excessive procedural abstraction can discard beneficial episodic location details.

## Related Work & Insights
- **vs LightMem**: While LightMem adopts a two-timescale philosophy, its offline consolidation relies on prompted entry-by-entry CRUD decisions that fail to merge surface-level variations, resulting in banks that are hundreds of times larger.
- **vs AWM / Memp**: AWM and Memp derive action workflows exclusively from successful trials; Auto-Dreamer consolidates across both successes and failures, producing essential negative constraints and higher-level abstractions.
- **vs UMEM / Mem-$\alpha$**: Prior RL-trained memory controllers perform updates within the fast online loop, lacking access to cross-session global evidence and raw source trajectories.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates offline memory consolidation as provenance-grounded region rewriting with counterfactual utility rewards inspired by CLS theory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across three standard benchmarks, evaluating both continual streaming and controlled fixed-bank regimes alongside detailed ablations and case studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Methodologically rigorous, mathematically formalized, and lucidly argued.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational architectural blueprint for sustainable lifelong memory in autonomous language agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[ACL 2026\] RecMem: Recurrence-based Memory Consolidation for Efficient and Effective Long-Running LLM Agents](../../ACL2026/llm_agent/recmem_recurrence-based_memory_consolidation_for_efficient_and_effective_long-ru.md)
- [\[NeurIPS 2026\] Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model](https://en.papernotes.org/NeurIPS2026/llm_agent/democratizing_tool_learning_with_environments_fully_simulated_by_a_free_8b_langu/)
- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] Learning to Continually Learn via Meta-Learning Agentic Memory Designs](learning_to_continually_learn_via_meta_learning_agentic_memory_designs.md)

</div>

<!-- RELATED:END -->

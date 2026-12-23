---
title: >-
  [Paper Note] Memory as a Controlled Process: Learned Adaptive Memory Management for LLM Agents
description: >-
  [ICLR 2027][LLM Agent][Agent Memory] MemCon formulates LLM agent memory access and maintenance as an online Memory MDP solved by a zero-extra-LLM-call tabular UCB bandit, improving six-benchmark mean success over G-Memory by 2.6-4.2 points while cutting input tokens by 10.9-24.1% on GPT-4.1-mini.
tags:
  - ICLR 2027
  - LLM Agent
  - Agent Memory
  - Adaptive Retrieval
  - Contextual Bandit
date: 2026-12-19
content_hash: 326561544f34ebef
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/memory_as_a_controlled_process_learned_adaptive_memory_management_for_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/memory_as_a_controlled_process_learned_adaptive_memory_management_for_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Memory as a Controlled Process: Learned Adaptive Memory Management for LLM Agents

**Conference**: ICLR 2027  
**arXiv**: [2607.13591](https://arxiv.org/abs/2607.13591)  
**OpenReview**: [https://openreview.net/forum?id=ADB8Hdq0Q6](https://openreview.net/forum?id=ADB8Hdq0Q6)  
**Code**: [https://github.com/ericjiang18/MemCon/](https://github.com/ericjiang18/MemCon/)  
**Area**: LLM Agent  
**Keywords**: agent memory, adaptive retrieval, contextual bandit, memory control, online learning  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/memory_as_a_controlled_process_learned_adaptive_memory_management_for_llm_agents/](https://en.papernotes.org/ICLR2027/llm_agent/memory_as_a_controlled_process_learned_adaptive_memory_management_for_llm_agents/)  

## TL;DR
MemCon is a backend-agnostic online control layer that formulates LLM agent memory access and maintenance as a Markov Decision Process and learns a lightweight tabular UCB policy during deployment with zero extra LLM calls, raising six-benchmark mean success over G-Memory by 2.6–4.2 points on GPT-4.1-mini while cutting average input-token usage by 10.9–24.1%.

## Background & Motivation
LLM agents operating over long-horizon interactive tasks and tool-use pipelines increasingly rely on external memory stores to carry experience across episodes. Recent work has explored diverse storage representations—flat vector stores (MetaGPT, MemoryBank), reusable skill libraries (Voyager), verbal reflections (ExpeL), hierarchical graph memories (G-Memory), and latent memory tokens (LatentMem). Yet almost all of these systems still treat memory access as a static pipeline: at every step they invoke the same query template, the same `top_k`, and the same graph hop depth, regardless of whether the memory store is nearly empty or holds thousands of trajectories, whether the goal type has been solved before, or whether the agent is stuck repeating an ineffective action.

This static design creates an inherent calibration tension across deployment regimes. Aggressive retrieval inflates prompt length and injects distracting context during cold-start episodes or straightforward QA queries, whereas conservative retrieval misses reusable plans and rules on complex tasks. When an agent falls into a repeated-action loop, re-reading the exact same `top_k` entries fails to break the stalemate; over long streams of hundreds of tasks, an unpruned memory store grows noisy and degrades retrieval precision. Existing adaptive alternatives either promote the LLM itself into the memory controller (as in MemGPT), incurring extra inference latency and token cost at every decision point, or fine-tune dedicated memory-management policies (such as Memory-R1), which requires offline training data and parameter updates rather than working out of the box with frozen API models.

Rather than inventing another storage backend or spending LLM inference on control, this paper separates what is stored from how it is accessed by inserting a thin, learned control layer on top of any compatible memory backend. **Core idea: formalize memory retrieval, plan reuse, alternative-query re-retrieval, and store maintenance as a Memory MDP, and learn an online tabular contextual bandit with UCB exploration, warm-start priors, and reverse-discounted terminal credit assignment directly from binary task outcomes without pretraining or additional LLM calls.**

## Method

### Overall Architecture
MemCon wraps any compatible memory backend (such as G-Memory, MemoryBank, or Voyager) through a minimal retrieve/store interface plus an optional maintenance hook, cleanly decoupling memory storage from access control. At each memory decision step, the controller extracts a compact discretized state key from task progress and memory status, selects an operation and parameter preset via table-lookup UCB, and delegates execution to the backend-agnostic wrapper—optionally prepending a generalized success plan or goal-decomposition hint before feeding the context to the frozen LLM. Once the episode finishes, the environment's binary outcome and step-efficiency bonus are propagated backward to all visited state-action pairs in the episode to update and persist the Q-table.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task step & memory store signals"] --> B["State Discretization & Memory MDP<br/>8-dim discrete key + 9 actions"]
    B --> C["Online UCB Policy & Reverse-Discounted Credit<br/>Warm-started table lookup"]
    C --> D["Backend-Agnostic Wrapper & Augmented Ops<br/>Inner retrieve / maintain + plan injection"]
    D --> E["Frozen LLM acts & completes episode"]
    E -->|Terminal reward feedback| C
```

### Key Designs

**1. State Discretization & Memory MDP: encoding task progress and store status into a compact tabular space**

Static retrievers fail to adapt because they are blind to both the agent's execution state and the maturity of the memory store. MemCon formulates memory control as an MDP $\mathcal{M}_{\text{mem}}=(\mathcal{S},\mathcal{A},\mathcal{T},\mathcal{R},\gamma)$ whose state combines task signals and memory signals into an 8-dimensional hashable key $\phi(s)$: the task side tracks goal type, binned step phase (early `<8`, mid `8–17`, late `>=18`), a stuck indicator triggered after two consecutive identical physical actions, capped held-object count (up to 2), and coarse unique-location bins (every 3 visited locations, capped at 4); the memory side tracks memory size (binned in multiples of 10, capped at 5), whether a generalized plan exists for the current goal type, and the learning phase (cold for the first 15 tasks, warm thereafter). Keeping this representation coarse is deliberate—it ensures states are revisited frequently enough for tabular online learning to converge within dozens of tasks. In the default QA configuration, interactive coordinates stay constant and the effective state reduces to memory size, plan availability, and learning phase.

The action space $\mathcal{A}$ pairs operation types with retrieval hyperparameters into 9 discrete presets: four retrieval depths—shallow (`top_k=1, insight_k=3, hop=1`), medium (`2/5/1`), deep (`3/8/2`), and insight-only (`1/2/0`)—alongside `PlanInject`, `Re-Retrieve` (which appends an alternative-approach query suffix to escape action loops), `Consolidate`, `Forget`, and `NoOp`. Feedback arrives only at the end of an episode, rewarding task success and shorter trajectories while penalizing failure to deter counterproductive retrieval:

$$r(\tau_i) = r_{\text{succ}} \cdot \mathbf{1}[\text{success}] + \lambda \cdot \max\!\left(0,\, 1 - T_i / T_{\max}\right) - r_{\text{fail}} \cdot \mathbf{1}[\text{failure}]$$

With fixed constants $r_{\text{succ}}=1.0$, $r_{\text{fail}}=0.5$, and $\lambda=0.3$, every episode return is strictly bounded in $[-0.5, 1.3]$.

**2. Online UCB Policy & Reverse-Discounted Credit: zero-extra-LLM-call adaptation during deployment**

Because environment transitions are governed by an opaque LLM backbone and calling the LLM just to pick memory settings would defeat efficiency, MemCon adopts a contextual-bandit approximation and learns a tabular value function $Q(\phi(s), a)$ online. At each decision point, the controller chooses an action with a single table lookup using state-specific UCB exploration:

$$a_t = \arg\max_{a \in \mathcal{A}} \left[\, Q(\phi(s_t), a) + c \sqrt{\frac{\ln N(\phi(s_t))}{N_a(\phi(s_t))}} \,\right]$$

Here $N(\phi(s_t))$ and $N_a(\phi(s_t))$ count total and per-action visits at that state key. Unvisited actions receive an infinite exploration bonus, with ties broken by human-readable warm-start priors (`+0.5` for `Retrieve`, `+0.3` for `PlanInject`, `+0.1` for `Re-Retrieve`, `0.0` for `Consolidate`, `-0.1` for `Forget`, and `-0.2` for `NoOp`). These mild priors steer early exploration away from harmful actions during cold start while allowing empirical rewards to quickly override them.

Since a multi-step episode invokes memory multiple times before observing a single terminal reward $r_i$, MemCon assigns credit across all $|\text{ep}|$ memory decisions using a reverse-discounted Monte-Carlo update at episode end:

$$Q(\phi_j, a_j) \leftarrow Q(\phi_j, a_j) + \alpha \left[\, \gamma^{|\text{ep}| - j - 1} \cdot r_i - Q(\phi_j, a_j) \,\right]$$

Decisions closer to episode termination receive near-undiscounted credit while earlier calls decay geometrically by $\gamma$. Using a constant step size $\alpha$ rather than a diminishing sample-mean step size lets the Q-table track non-stationary shifts as the memory store grows and improves. The table is flushed to disk (`./memcon/policy_q.json`) every 5 updates so learned policies persist across sessions.

**3. Backend-Agnostic Wrapper & Augmented Ops: decoupling storage from control with long-horizon aids**

MemCon interfaces with any inner store through two required methods (`retrieve` and `store`) and an optional `maintain` hook. Unsupported retrieval parameters (such as `hop` or `insight_k` on flat vector stores) are silently dropped, and `Consolidate`/`Forget` gracefully degrade to no-ops when a backend exposes no maintenance hook. This thin contract lets the same controller wrap flat vector stores, skill libraries, trajectory summarizers, latent-memory stores, and graph-structured memories without modifying their internals.

To address two recurring failure modes in long-horizon interactive tasks, the wrapper also supports two text-concatenation augmentations. First, **generalized plan injection (`PlanInject`)**—an explicit learnable MDP action—extracts the action sequence of a solved task, replaces instance-specific identifiers with categorical placeholders via a regex rewriter (e.g., `shelf 3` $\to$ `[shelf]`, `mug 1` $\to$ `[mug]`, with a lexicon-free suffix-stripping variant for unseen vocabularies), stores the template in a lightweight JSON index keyed by goal type, and prepends it to retrieved context on recurring goals. Second, **goal decomposition**—a deterministic heuristic outside the MDP—detects composite two-object tasks (such as ALFWorld's `puttwo`), injects an instruction to complete all steps for object 1 before repeating for object 2, and additionally retrieves the single-object template if available.

### A Worked Example
Consider an ALFWorld deployment stream running sequentially. During the first 15 tasks (cold phase, store size $<10$), the policy favors shallow retrieval or `NoOp` (41.0% combined in cold states vs. 20.3% in warm states), avoiding prompt dilution when the store has little relevant history. Mid-episode, if the agent emits the same physical action twice in a row, `is_stuck` flips to true and the controller selects `Re-Retrieve` 51.3% of the time (compared to 4.3% when not stuck), appending an alternative-approach query suffix to pull fresh context and break the loop. Once a task of a given household type succeeds and deposits a generalized template (`go to [shelf] -> take [mug] ...`), `plan_available` becomes true on future tasks of that type and `PlanInject` is triggered 59.4% of the time. Later in a 400-task stream, once memory size reaches $\ge 30$, maintenance (`Consolidate` or `Forget`) rises from 1.4% to 11.9%, pruning low-value insights so retrieval stays sharp.

### Loss & Training
MemCon keeps the LLM backbone completely frozen and requires zero controller pretraining. Per-backbone policy hyperparameters $(\alpha, \gamma, c)$ are selected once via a small grid search on a held-out 30-task ALFWorld subset under Lobster—yielding $(0.15, 0.90, 1.4)$ for GPT-4.1-mini, $(0.12, 0.92, 1.2)$ for Claude Sonnet-4, and $(0.18, 0.88, 1.6)$ for DeepSeek-V3.2—and reused unchanged across all six benchmarks and three runners. Reward constants ($r_{\text{succ}}=1.0, r_{\text{fail}}=0.5, \lambda=0.3$), warm-start priors, and discretization thresholds are shared across all backbones. Interactive benchmarks run with temperature 0 and a 30-step horizon, while QA benchmarks use their default budgets; main-table numbers reflect single realistic online deployment streams where both memory and Q-table evolve continuously.

## Key Experimental Results

### Main Results
Evaluation spans 6 benchmarks—3 interactive environments (ALFWorld, PDDL, ScienceWorld) and 3 knowledge/web/tool-use QA benchmarks (TriviaQA, WebWalkerQA, GAIA)—across 3 agent frameworks (Lobster, LangGraph, Microsoft Agent-Framework) and 3 primary backbones (GPT-4.1-mini, Claude Sonnet-4, DeepSeek-V3.2), plus appendix evaluations on GPT-6-Luna, Qwen-3.8-27B, and Tencent WorkBuddy Bench. In the main grid, MemCon wraps G-Memory, making MemCon vs. G-Memory the controlled comparison with identical inner storage. Below is the summary for GPT-4.1-mini (Success/Accuracy % and average input tokens per task):

| Runner | Memory | ALFWorld | PDDL | SciWorld | TriviaQA | WebQA | GAIA | Mean S/A | Mean Input Tok |
|--------|--------|----------|------|----------|----------|-------|------|----------|----------------|
| Lobster | Empty | 43.3 | 33.3 | 28.0 | 69.5 | 17.9 | 20.6 | 35.4 | 29K |
| Lobster | G-Memory (static inner) | 59.7 | 31.7 | 34.0 | 66.5 | 19.0 | 21.2 | 38.7 | 41K |
| Lobster | ExpBank (strongest other) | 59.0 | 33.3 | 30.0 | 69.0 | 17.8 | 20.0 | 38.2 | 40K |
| Lobster | **MemCon (Ours)** | **67.9** | **35.0** | **38.0** | **71.5** | **20.6** | **22.4** | **42.6** | 36K (-10.9%) |
| LangGraph | Empty | 31.3 | 30.0 | 39.0 | 67.5 | 18.6 | 19.4 | 34.3 | 31K |
| LangGraph | G-Memory (static inner) | **68.7** | 28.3 | 38.0 | 69.0 | **20.9** | 20.0 | 40.8 | 40K |
| LangGraph | Voyager | 59.7 | 33.3 | **40.0** | 67.5 | 17.5 | 20.0 | 39.7 | 38K |
| LangGraph | **MemCon (Ours)** | **68.7** | **40.0** | **40.0** | 69.0 | 20.2 | **22.4** | **43.4** | 36K (-11.0%) |
| Agent-FW | Empty | 38.1 | 33.3 | 26.0 | **69.0** | 18.1 | 16.4 | 33.5 | 30K |
| Agent-FW | G-Memory (static inner) | 70.2 | 33.3 | 28.0 | 66.0 | 19.4 | 20.0 | 39.5 | 40K |
| Agent-FW | OAgent | 63.4 | 30.0 | 37.0 | **69.0** | 18.1 | 18.2 | 39.3 | 40K |
| Agent-FW | **MemCon (Ours)** | **71.0** | **40.0** | **38.0** | **69.0** | **20.9** | **23.0** | **43.7** | 30K (-24.1%) |

Across all 54 runner–backbone–benchmark cells on GPT-4.1-mini (14/18), Claude Sonnet-4 (15/18), and DeepSeek-V3.2 (15/18), MemCon ranks best or tied-best in 44/54 cells. On Claude Sonnet-4, its six-benchmark means reach 52.4 / 53.0 / 54.8 across the three runners (versus 38.9 / 39.1 / 32.5 for G-Memory and 49.1 / 51.0 / 51.2 for LatentMem); on DeepSeek-V3.2, it leads all 9 interactive cells (means 65.0 / 66.5 / 65.2 vs. G-Memory's 57.1 / 60.6 / 55.7). On the newer GPT-6-Luna and Qwen-3.8-27B backbones, MemCon achieves the highest score in all 18/18 cells (5.8–9.9 points above G-Memory), and on Tencent WorkBuddy Bench (DeepSeek-V4.1-Flash-1017) it improves Web and Code tracks by +2.8 and +3.8 points. Input-token cost drops relative to G-Memory in all 18 GPT-4.1-mini cells (e.g., Lobster–TriviaQA falls from 288 to 58 tokens per question while lifting accuracy from 66.5% to 71.5%).

### Ablation Study
The tables below summarize the five-variant component ablation on GPT-4.1-mini with Lobster (Table 2) and long-stream maintenance diagnostics over 400 tasks (Table 3 & Appendix Tables 13–14):

| Config | ALFWorld (%) | GAIA (%) | Note |
|--------|--------------|----------|------|
| Static backend (G-Memory) | 59.7 | 21.2 | Fixed retrieval parameters, no controller |
| + learned UCB | 64.9 | 22.4 | Controller alone accounts for 5.2/8.2 pts (~63%) of ALFWorld gain |
| + plan injection | 66.4 | 22.4 | +1.5 pts on interactive tasks |
| + goal decomposition | 67.2 | 22.4 | Helps composite two-object (`puttwo`) tasks |
| Full MemCon | **67.9** | **22.4** | +8.2 pts total on ALFWorld; 100% of GAIA gain from controller |

| 400-Task Stream Config | Insights / Mean Score | Precision@3 | Input Tok / Task | Block 301–400 S/A | Overall S/A |
|------------------------|-----------------------|-------------|------------------|-------------------|-------------|
| Static backend | 412 / 1.87 | 41.2% | 68K | 45.0% | 46.0% |
| No maintenance | 398 / 1.92 | 43.8% | 61K | 56.0% | 53.8% |
| Full MemCon | **176 / 3.41** | **62.5%** | **44K** | **64.0%** | **56.8%** |

### Key Findings
- **Learned access control drives the majority of gains**: On ALFWorld, adding only the UCB controller accounts for roughly 63% of the total improvement (59.7% $\to$ 64.9%), and on GAIA all +1.2 points come purely from the controller without relying on plan injection or goal decomposition. On the same shared store and Lobster harness, MemCon outperforms SimpleMem-style (+5.2 ALF), xMemory-style (+3.7 ALF), and MemGPT-style LLM controllers (+4.5 ALF) with zero extra LLM calls and fewer input tokens (39K vs. 47K–58K).
- **Consistent gains across five distinct memory backends**: Holding the wrapper and hyperparameters fixed, MemCon improves MetaGPT (flat vector), ChatDev (summary), Voyager (skills), MemoryBank (decay), and G-Memory (graph) by +4.5 to +8.2 points on ALFWorld (mean +5.7) and +1.2 points each on GAIA, though absolute performance still depends heavily on inner-store quality.
- **Compact state representation is critical for online convergence**: Appending only the previous memory operation increases visited states from 312 to 704 and slightly lifts ALFWorld (68.7%) and ScienceWorld (39.0%), whereas adding a full operation-count histogram inflates visited states to 5,930, prevents convergence, and drops ALFWorld to 62.7%. Overly fine discretization bins (3,420 states) similarly degrade sample efficiency.
- **Warm-start priors speed up early learning without capping recovery, and policies transfer across domains**: Cold start ($Q_0=0$) and adversarial sign-flipped priors trail warm start in tasks 1–30 (33.3% / 26.7% vs. 46.7%) but catch up over tasks 31–134 (73.1% / 71.2% vs. 74.0%), still beating static G-Memory overall. Transferring an ALFWorld Q-table (especially without `goal_type`) to ScienceWorld, PDDL, and GAIA with continued online adaptation halves convergence time and yields slightly higher final scores.
- **Maintenance pays off most in long streams, while statistical strength varies by domain**: Over 400 tasks, enabling consolidation and forgetting cuts retained insights by more than half, boosts Precision@3 by nearly 19 points, and widens the success gap over no-maintenance to +8.0 points in the final 100-task block. Three-trial task-order/sampling runs confirm statistically significant gains on ALFWorld ($p=0.004$) and ScienceWorld ($p=0.011$), whereas GAIA ($p=0.087$) shows a modest positive trend; UCB beats $\epsilon$-greedy ($\epsilon=0.1$) by only 2 tasks out of 134, showing that the exploration rule's own margin is mild.

## Highlights & Insights
- **Orthogonal storage-control decoupling**: Wrapping existing memory stores behind a thin two-method plus maintenance interface turns adaptive memory control into a drop-in layer that requires neither rebuilding vector/graph indices nor fine-tuning the backbone LLM. This architecture is directly portable to production agent frameworks such as LangGraph and Microsoft Agent-Framework.
- **Low-sample pragmatism of tabular bandits**: Rather than introducing neural RL or heavy value approximation on deployment streams of ~100–400 tasks, MemCon pairs an 8-dimensional discretized state with warm-start priors and constant-step-size reverse-discounted updates. The lesson transfers cleanly to other low-sample online agent decisions such as tool routing, RAG depth selection, and reflection frequency control.
- **Unusually transparent theoretical and empirical scoping**: The authors explicitly separate idealized stationary UCB1 regret bounds from their non-stationary constant-step-size implementation, acknowledge that single-episode credit assignment does not propagate long-term maintenance rewards, and refrain from overclaiming significance on small QA margins.

## Limitations & Future Work
- **Missing cross-task credit assignment for maintenance**: The default update (Eq. 7) credits `Consolidate` and `Forget` only with the current episode's terminal reward, even though pruning mainly benefits tasks dozens of episodes later. An appendix experiment with a length-5 cross-task eligibility trace ($\eta=0.8$) nudges 400-task success from 56.8% to 57.3%, leaving principled long-horizon maintenance credit assignment open.
- **Domain-specific feature engineering and augmentation heuristics**: In the main QA runs, all five interactive state coordinates collapse to constants until manually replaced with tool-call counts, repeated tool calls, unique URLs, and open files (which lifts GAIA from 22.4% to 23.6%). Likewise, regex slot rewriting and `puttwo` goal decomposition carry interactive-benchmark assumptions that require adaptation for open-ended workflows.
- **Small tuning split and redundant action aliases**: Per-backbone $(\alpha, \gamma, c)$ are tuned on a single 30-task ALFWorld subset without resampling stability checks. Moreover, when a simpler inner store ignores unsupported parameters, distinct action presets collapse to identical behaviors yet are still explored independently as separate arms; capability-aware action pruning or lightweight shared-feature bandits (linear/contextual) would improve sample efficiency.

## Related Work & Insights
- **vs MemGPT / Query-Adaptive Retrieval (SimpleMem, xMemory)**: MemGPT uses the LLM itself as an OS-like memory controller, and SimpleMem/xMemory spend extra LLM calls to gauge query complexity or reader uncertainty. MemCon achieves higher accuracy at lower token cost with zero extra controller LLM calls on the same store, at the expense of not dynamically synthesizing free-form semantic queries.
- **vs G-Memory / Voyager / MemoryBank / LatentMem**: Those systems innovate on memory representations (hierarchical graphs, executable skills, decay-weighted vectors, latent tokens). MemCon operates orthogonally on top of them, controlling when and how deeply to query or prune rather than competing as another storage format.
- **vs Memory-R1 / MemAct**: Both fine-tune dedicated memory-management or context-curation policies via outcome-driven RL, offering richer expressive control but requiring offline training and weight updates. MemCon keeps the LLM frozen and learns online from scratch during deployment, making it directly usable with closed-weight API backbones.

## Rating
- Novelty: ⭐⭐⭐⭐ Cleanly reframes agent memory access and maintenance as a backend-agnostic Memory MDP solved by a lightweight zero-LLM-call online bandit.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluation across 6 benchmarks, 3 frameworks, 5 backbones, 5 inner backends, 400-task streams, state-granularity sweeps, cross-domain transfer, and multi-trial significance tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, transparent implementation details, and notably disciplined framing of theoretical boundaries and statistical caveats.
- Value: ⭐⭐⭐⭐⭐ Immediately practical drop-in design for long-horizon LLM agents that improves both task success and token efficiency without extra inference calls.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2027\] Controlled Memory Interference in Continual LLM Agents](../../AAAI2027/llm_agent/controlled_memory_interference_in_continual_llm_agents.md)
- [\[ICLR 2027\] RPMem: Learning Long-Term Recurrent Parametric Memory Across Sessions for LLM Agents](rpmem_learning_long-term_recurrent_parametric_memory_across_sessions_for_llm_age.md)
- [\[ICLR 2027\] Learning What to Remember: Long-horizon Counterfactual Memory Optimization](learning_what_to_remember_long-horizon_counterfactual_memory_optimization.md)
- [\[ICLR 2027\] LongHarness: Advancing Agentic Reasoning over 100M-Token Corpora via Stateful Evidence Management](longharness_advancing_agentic_reasoning_over_100m-token_corpora_via_stateful_evi.md)
- [\[ICML 2026\] AdaMEM: Test-Time Adaptive Memory for Language Agents](../../ICML2026/llm_agent/adamem_test-time_adaptive_memory_for_language_agents.md)

</div>

<!-- RELATED:END -->

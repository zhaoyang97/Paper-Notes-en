---
title: >-
  [Paper Note] Context Language Models
description: >-
  [ICLR 2027][LLM Agent][Context Management] Exposes live context as an editable file so language models natively manage context via code, skill evolution, stepwise GRPO, and Suffix Cache Reuse, beating harness baselines at lower FLOPs.
tags:
  - ICLR 2027
  - LLM Agent
  - Context Management
  - Reinforcement Learning
  - KV Cache Reuse
date: 2026-12-18
content_hash: e69338d647ce8da4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/context_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/context_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Context Language Models

**Conference**: ICLR 2027  
**arXiv**: [2609.37725](https://arxiv.org/abs/2609.37725)  
**OpenReview**: [https://openreview.net/forum?id=U1ObEVC4A7](https://openreview.net/forum?id=U1ObEVC4A7)  
**Code**: [https://github.com/facebookresearch/context-language-models](https://github.com/facebookresearch/context-language-models)  
**Area**: LLM Agent  
**Keywords**: context management, long-horizon agents, reinforcement learning, skill evolution, suffix cache reuse  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/context_language_models/](https://en.papernotes.org/ICLR2027/llm_agent/context_language_models/)  

## TL;DR
This paper introduces Context Language Models (CLMs), which mirror a language model's live context as an editable file so the model natively manages its own context via code, and pairs this interface with in-context skill evolution, stepwise GRPO, and Suffix Cache Reuse to outperform harness-based baselines at substantially lower compute across long-horizon tasks.

## Background & Motivation
Context is the primary substrate through which language models retain information across multi-turn interactions, yet context management has rarely been treated as a native model capability. Mainstream agent systems rely on external harnesses with fixed schedules—such as Codex, Cursor, and Terminus2 summarizing history at a predefined length threshold, or MEM1 rewriting state on every turn. Recent action-based methods (AutoCompact, Self-Compact, ACM, Sculptor) grant models greater autonomy by exposing compaction, offloading, or retrieval tools, but the underlying operations remain constrained to a human-designed action space. Meanwhile, Recursive Language Models (RLMs) externalize long inputs as REPL variables for selective reading, yet still append retrieved outputs into a monotonically growing live context.

To isolate context management from reasoning and domain knowledge, the authors build ContextBench—a four-task diagnostic suite testing verbatim retention, surgical in-place updates, and exact offloading/retrieval under up to $24\times$ context pressure at a 32K limit. The pilot study exposes a sharp tension: long-horizon workloads demand wildly different memory operations, from lossless preservation of key facts to fine-grained in-place state edits and immediate eviction of verbose logs. Fixed summarization drops or hallucinates details, harnesses without in-place editing must regenerate entire states on tiny updates, and standard shell tools can write files to disk without being able to evict stale messages from the live context. Human-engineered policies simply cannot anticipate every task's optimal context transition.

Echoing Sutton's *The Bitter Lesson*, the paper shifts context control out of the harness and into the model itself. **Core idea: mirror an LM's live context as a writable file editable through general Bash/code commands with immediate server synchronization, turning context management into a native model capability that can be steered in context, evolved as textual skills, and internalized via reinforcement learning.**

## Method

### Overall Architecture
Whereas standard language models evolve their context strictly by appending new tokens, a CLM treats the live context as a mutable artifact maintained directly by the model. Before each turn, the live context is mirrored to a workspace file whose path is provided in the system prompt; the model can either generate tokens normally (defaulting to append-only behavior) or execute Bash/Python commands to rewrite the file, with every modification immediately synchronized to the serving engine for the next turn. Built around this primitive is an end-to-end stack covering multi-agent orchestration, compute-aware evaluation via prefix-reuse FLOPs, in-context skill evolution, online RL via stepwise GRPO, and Suffix Cache Reuse (SCR) for efficient serving.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long-Horizon Task & Live Context"] --> B["Context-as-a-File & Multi-Agent Extension<br/>Mirror context to file; edit via Bash & sync"]
    B --> C["Prefix-Reuse FLOPs & In-Context Skill Evolution<br/>Track re-prefill cost; evolve textual skills"]
    B --> D["Stepwise GRPO with Success-Gated Efficiency<br/>Reward low-FLOP trajectories among successes"]
    C --> E["Suffix Cache Reuse (SCR) Serving<br/>Relocate surviving KV spans & recurrent snapshots"]
    D --> E
    E --> F["Compute-Efficient Long-Horizon Execution"]
```

### Key Designs

**1. Context-as-a-File & Multi-Agent Extension: replacing append-only transitions with unrestricted model edits**

Standard LMs obey an append-only update $c_{t+1} = c_t \oplus f_\theta^{\mathrm{LM}}(c_t)$, while CLMs generalize this transition to an arbitrary model-controlled transformation:

$$c_{t+1} = f_\theta^{\mathrm{CLM}}(c_t)$$

The live context is mirrored into storage as a file that the model can inspect and modify through standard Bash or Python commands. Whenever the model leaves the file untouched, newly generated tokens are appended as usual to preserve standard cache behavior; whenever it edits the file, the updated text immediately replaces the live context sent to the server on the next turn. Qualitatively, this unrestricted interface unlocks emergent strategies zero-shot—models build compact in-context scoreboards updated in place, invent custom message roles such as `role=notes`, write regex loops to prune irrelevant search hits, and define reusable helper functions like `compact_turns`. Extending to multi-agent workloads requires no extra protocol: coexisting context files coordinate parallel agent swarms, and creating or deleting files spawns or terminates subagents.

**2. Prefix-Reuse FLOPs & In-Context Skill Evolution: accounting for re-prefill cost and optimizing strategies without weight updates**

Allowing mid-context edits breaks standard prefix caching at the first mismatched token, forcing the server to re-prefill the entire trailing suffix. Measuring efficiency purely by context length therefore hides heavy recomputation costs. The authors introduce prefix-reuse FLOPs to quantify trajectory-wide inference compute under standard prefix-cached serving:

$$\mathrm{FLOPs}_{\mathrm{prefix\text{-}reuse}} = \mathrm{FLOPs}_{\mathrm{prefill}}(\text{unmatched context suffix}) + \mathrm{FLOPs}_{\mathrm{decode}}(\text{generated tokens})$$

Because context management now lives inside model behavior, a single natural-language instruction $s$ appended to the prompt steers the policy zero-shot ($c_{t+1} = f_\theta^{\mathrm{CLM}}(c_t; s)$), reliably shifting compaction thresholds, triggering edits at semantic question boundaries, or enforcing pre-compaction backups. Beyond manual steering, the paper applies a GEPA-style prompt-evolution loop that maximizes expected trajectory reward over a textual skill document $s$: a proposer model—either a stronger external model (assisted evolution) or the agent itself (self-evolution)—inspects successful and failed rollouts on a training split, proposes rewritten skills, and expands the accuracy-versus-FLOPs Pareto frontier on a development split.

**3. Stepwise GRPO with Success-Gated Efficiency Advantage: internalizing compact, cache-friendly editing in weights**

Smaller models struggle to decide when and how to edit context zero-shot, motivating online RL to internalize context management in weights. Because context edits overwrite earlier history, the final prompt no longer contains the inputs under which earlier turns were generated. The authors adopt stepwise GRPO: for each prompt, a group of full trajectories is rolled out while preserving every intermediate pre-edit context, and each trajectory's outcome advantage is broadcast to all constituent segments without differentiating through the edits.

Outcome rewards alone give weak credit assignment for context edits, whereas directly rewarding edit frequency or deleted tokens invites reward hacking that discards vital facts or thrashes the prefix cache. To avoid both pitfalls, the paper introduces a success-gated efficiency advantage. Letting $c_i$ denote the prefix-reuse FLOPs of trajectory $\tau_i$ and $\bar{c}_g$ the mean FLOPs over the successful trajectories $\mathcal{G}_g^+$ in group $g$:

$$A_i^{\mathrm{eff}} = \begin{cases} \operatorname{clip}\!\left(\dfrac{\bar{c}_g - c_i}{\bar{c}_g}, -1, 1\right), & i \in \mathcal{G}_g^+, \\ 0, & i \notin \mathcal{G}_g^+. \end{cases}$$

When fewer than two trajectories succeed in a group, $A_i^{\mathrm{eff}}$ is zeroed out for all rollouts; otherwise it is combined with the outcome advantage as $A_i = A_i^{\mathrm{out}} + w_{\mathrm{eff}} A_i^{\mathrm{eff}}$. This strictly re-ranks correct trajectories by real server-side FLOPs, preventing failed runs from earning efficiency bonuses while teaching the policy to balance information retention against cache reuse.

**4. Suffix Cache Reuse (SCR) for Serving: eliminating redundant suffix re-prefilling in SGLang**

Even with disciplined editing, replacing a middle span $B$ with $B'$ in context $[A\,B\,C]$ causes standard radix-tree prefix caching to match only $A$ and re-prefill both $B'$ and the unchanged suffix $C$. Implemented as an SGLang patch, SCR diffs each incoming prompt against the session's previous prompt, identifies surviving post-edit spans, and relocates up to the $K$ longest spans ($K=6$ by default) into session-private cache slots. For full-attention layers, SCR reuses the cached keys and values of each surviving span and re-rotates their RoPE embeddings to the new positions, prefilling only newly inserted or appended tokens.

For hybrid models such as Qwen3.6-27B (48 linear-attention Gated DeltaNet layers interleaved with 16 full-attention layers), linear-attention layers store fixed-size recurrent states rather than per-token KV caches. SCR snapshots the pre-edit recurrent state and continues from it, letting the 16 full-attention layers recompute $B'$ and propagate its effect into downstream linear layers. Capping relocations at $K$ bounds approximation error per edit. Notably, standard reasoning-model chat templates strip prior reasoning blocks on subsequent turns; SCR treats this stripping as a context edit and reuses the preserved suffix cache, delivering compute savings even without agent-initiated edits.

### Loss & Training
Online RL post-trains Qwen3.5-9B for 70 GRPO steps on 3,040 OpenResearcher deep-research prompts (8 prompts per step, 32 rollouts per prompt) using truncated importance sampling, a low-variance KL penalty of 0.01, dynamic filtering of zero-variance groups, learning rate $10^{-6}$, weight decay 0.1, and clipping range $[0.2, 0.28]$. Rollouts run on SGLang with thinking enabled, temperature 0.7, top-$p$ 0.95, up to 4,096 output tokens per turn, a 28K context budget (2,048-token reserve), and an 80-turn cap excluding edit turns. A GPT-5.4-nano judge provides binary task rewards under the DeepSearchQA rubric, while the efficiency advantage ($w_{\mathrm{eff}}=0.25$) is applied to context-management tokens alongside penalties for failed tool calls and malformed outputs. Training uses 16 H200 GPUs for policy updates and 48 for rollout generation; checkpoints are selected on 500 held-out OpenResearcher validation prompts and evaluated on all 830 BrowseComp-Plus questions. For textual skill evolution on ContextBench (32K budget), candidate skills are screened on 6+12 training instances, selected on 102 development instances, and evaluated once on 102 held-out test instances across three seeds.

## Key Experimental Results

### Main Results
Evaluated zero-shot without task-specific training, CLMs outperform harness-defined (Codex-style Summary, MEM1), action-based (Self-Compact, ACM, RLM), and specialized evolutionary (OpenEvolve) baselines across deep research, terminal coding, mathematical optimization, 12-hour single-repository optimization, and 24-hour multi-repository agent swarms.

| Benchmark / Task | Model & Budget | Metric | Ours (CLM) | Strongest Baseline | Gain / Comparison |
|---------|--------|--------|------------|--------------------|-------------------|
| BrowseComp-Plus (830 Qs) | Qwen3.6-27B, 32K | Acc. / FLOPs | 59.4% | Summary | +11.4% relative acc., -21.5% FLOPs (-28.9% vs. MEM1) |
| TerminalBench 2.1 (89 tasks) | Qwen3.6-27B, 32K | Pass rate / FLOPs | Matches Summary | Summary | Matched acc. at 70% of Summary FLOPs (-29.5%) |
| TBLite | Qwen3.6-27B, 32K | Mean verifier / FLOPs | 73.7% | Summary (67.0%) | +6.7 pts at 91% of Summary FLOPs |
| Math: Circle Packing (↑) | Claude 4.6 Sonnet, 32K | Best score | 2.618 / 2.636 (SA) | OE (2.541) | +3.0% (CLM), +3.7% (CLM SA) |
| Math: Heilbronn (↑) | Claude 4.6 Sonnet, 32K | Best score | 0.03653 / 0.03617 (SA) | OE (0.03127) | +16.8% (CLM) |
| Math: Min-max/min-dist (↑) | Claude 4.6 Sonnet, 32K | Best score | 0.07758 / 0.07758 (SA) | OE-Agent (0.07724) | Outperforms OE (0.07690) & OE-Agent |
| Math: Erdős Overlap (↓) | Claude 4.6 Sonnet, 32K | Best score (lower better) | 0.38094 / 0.38109 (SA) | OE (0.38123) | Outperforms OE & OE-Agent (0.38167) |
| EdgeBench-10 (12h, 32K) | Qwen3.6-27B | Best-of-3 / PFLOPs | 44.6 (179 PF) | Summary: 42.3 (437 PF) | +5% higher score, -59% FLOPs |
| EdgeBench-10 (12h, 32K) | Claude 4.6 Sonnet | Best-of-3 | 51.0 / 50.4 (SA) | Summary: 42.3 | +8.7 pts over Summary |
| Software World (24h, 6 repos) | GPT-5.6-Sol, 272K | 17 unseen downstream speedups | Higher speedup at matched spend | Summary swarm | +65% greater end-to-end speedup gain over initial releases |

### Ablation Study
The table below summarizes learning (online RL and textual skill evolution), budget/subagent scaling, and SCR serving ablations.

| Setting / Variant | Benchmark & Model | Key Metric | Note |
|--------|---------|--------|------|
| RL: Summary baseline (task reward only) | BrowseComp-Plus, Qwen3.5-9B | 34.7% → 42.1%, 4.01 → 2.19 PFLOPs/Q | Strong accuracy gain, high residual compute |
| RL: CLM (with success-gated efficiency) | BrowseComp-Plus, Qwen3.5-9B | 28.8% → 42.5%, 1.52 → 1.34 PFLOPs/Q | +47.6% relative acc., -12% FLOPs; +0.4 pts & -38.8% FLOPs vs. trained Summary |
| Skill evolution: Needle Retention (dev) | ContextBench, Qwen3.6-27B | 97.6% → 100.0% | Assisted evolution (Claude Fable 5.1 proposer) |
| Skill evolution: Sudoku Sketchpad (dev) | ContextBench, Qwen3.6-27B | 45.3% → 65.8% | Improved surgical in-place board updates |
| Skill evolution: KV Store (dev / test) | ContextBench, Qwen3.6-27B | 22.3% → 83.8% (dev) / 38.3% → 74.2% (test) | +35.9 pts on held-out test split at lower cost |
| Skill evolution: Log Triage (dev) | ContextBench, Qwen3.6-27B | 0.0% → 100.0% | Evolves from complete failure to exact recall |
| 128K budget & subagents (EdgeBench-10) | Qwen3.6-27B, 128K | CLM(SA) 50.2 (219 PF) vs. CLM 47.3 (142 PF) | Subagents pull ahead at 128K, beating Summary 47.8 (222 PF) |
| Serving: SGLang + SCR ($K=6$) | BrowseComp-Plus, Qwen3.6-27B | Matched acc., 65.0% empirical FLOPs | 35% server-side savings; 5.3% of 7.8% extra reused tokens come from stripped reasoning |

### Key Findings
- **Zero-shot gains scale with base model capability, while RL closes the gap for smaller models**: On TerminalBench 2.1, Qwen3.6-27B edits its context 2.6 times per task (median peak 17.6K tokens), whereas Qwen3.5-9B edits only 1.4 times (never editing in half the tasks, median peak 30.2K) and initially trails Summary by 6 points on BrowseComp-Plus. Online RL with the efficiency advantage lifts the 9B CLM past the trained Summary baseline at 38.8% lower compute.
- **Subagent benefits depend on context budget and task structure**: At a tight 32K budget on single-repository EdgeBench-10, CLM with subagents (44.2) performs nearly identically to single-agent CLM (44.6), but at 128K it climbs to 50.2 versus 47.3 for single-agent CLM and 47.8 for Summary, and excels on the multi-repository Software World swarm.
- **Single-sentence instructions reliably steer context policies**: Appending one sentence to the prompt shifts Claude 4.6 Sonnet's first compaction threshold to 16K/24K/32K, concentrates compactions around semantic question boundaries, or triggers full pre-edit context backups without any harness modifications.
- **Current LMs have poor intrinsic context-length awareness**: Probing experiments (Appendix G) show models output recurring bucketed estimates (e.g., 6.2K, 9.8K, 10.4K) at long lengths, with Claude 4.6 Sonnet underestimating and GPT-5.4 best calibrated; nearby environmental token-count anchors dramatically reduce estimation error.
- **Hybrid-model prefix caching remains a serving bottleneck**: Under SCR, most redundant suffix re-prefilling disappears, leaving unchanged-prefix recomputation as the dominant residual cost because SGLang checkpoints linear-attention recurrent states only at request boundaries rather than message boundaries.

## Highlights & Insights
- **A minimal file abstraction unlocks unbounded context strategies**: Replacing bespoke compaction/retrieval primitives with a writable context file lets capable models invent trackers, custom roles, and reusable compression scripts zero-shot, while naturally unifying single-agent, subagent, and swarm architectures.
- **Aligning RL rewards with real prefix-cache economics**: Prefix-reuse FLOPs and the success-gated efficiency advantage directly penalize cache-thrashing edits that naive token-length metrics miss, ensuring learned policies are genuinely cheaper to serve.
- **Broad applicability of Suffix Cache Reuse beyond CLMs**: Because 5.3 of the 7.8 percentage points of extra prompt tokens reused by SCR stem from chat templates stripping earlier reasoning blocks, the SGLang patch provides immediate compute savings for standard reasoning-model serving as well.

## Limitations & Future Work
- **New safety and prompt-injection surfaces**: Giving models write access to live context creates a persistent channel where injected or self-generated unauthorized instructions can survive across turns, echoing recent findings on self-generated injections in compaction summaries and requiring dedicated integrity defenses.
- **Reliance on external budget reminders and rollbacks**: Because current LMs cannot accurately self-estimate long context lengths, CLM still relies on an editing reminder 2,048 tokens before the limit and up to 6–50 turn rollbacks on overflow; future post-training should instill native length awareness.
- **Approximation and hybrid-checkpoint constraints in SCR**: Relocating KV states computed under a pre-edit prefix and snapshotting linear-attention recurrent states introduces bounded approximation error, while SGLang's request-boundary recurrent checkpoints limit prefix hits on hybrid architectures.
- **Distilling existing harnesses into CLM weights**: Expressing specialized harnesses as procedural skills and distilling them into CLMs via scaled RL offers a promising path toward general-purpose, harness-free long-horizon agents.

## Related Work & Insights
- **vs. Codex / Cursor / MEM1 (Harness-Scheduled Compaction)**: These systems compact history on fixed length thresholds or every turn via prescribed prompts; CLMs delegate both timing and transformation logic to the model via code, achieving higher accuracy and lower FLOPs on 12–24 hour horizons.
- **vs. AutoCompact / Self-Compact / ACM / Sculptor (Constrained Action Spaces)**: Prior agentic context managers expose predefined tools for compaction, offloading, or fragment hiding; CLMs remove the fixed action space entirely by offering a Turing-complete file-editing interface.
- **vs. Recursive Language Models (RLMs)**: RLMs store long inputs in a REPL variable to control what is read into context, but leave the live context append-only; CLMs make the live context itself read-write, making the two approaches directly complementary.
- **vs. CacheBlend / EPIC / PIE / Memento (Non-Prefix KV Cache Reuse)**: Prior cache-reuse work targets RAG chunk fusion, code-completion edits, or evicted reasoning summaries; SCR integrates multi-span RoPE-corrected relocation and linear-attention state snapshotting into SGLang for agent-driven live context edits.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing live context as a writable file and co-designing skill evolution, success-gated stepwise GRPO, and SCR serving is remarkably clean and original.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans diagnostic tasks, deep research, terminal coding, math discovery, 12h/24h software optimization, online RL, and real SGLang serving benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, clear formalization, rich qualitative examples, and thorough appendices on FLOPs accounting, hybrid-layer SCR, and length awareness.
- Value: ⭐⭐⭐⭐⭐ Directly reshapes how long-horizon agents and serving engines should be co-designed, with practical open-source code and immediate transferability of SCR.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Co-Evolving Acting and Forecasting for Language Agents](co-evolving_acting_and_forecasting_for_language_agents.md)
- [\[ICLR 2027\] From Fixed Keys to Readable Schemas: Small Language Models for Vehicle Agent Function Calls](from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func.md)
- [\[ICLR 2026\] Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models](../../ICLR2026/llm_agent/agentic_context_engineering_evolving_contexts_for_self-improving_language_models.md)
- [\[ICLR 2027\] Pack Light, CarryOn: Building Object-Oriented Context for Long-Horizon Agents](pack_light_carryon_building_object-oriented_context_for_long-horizon_agents.md)
- [\[ICLR 2027\] OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models](osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew.md)

</div>

<!-- RELATED:END -->

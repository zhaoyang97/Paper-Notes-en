---
title: >-
  [Paper Note] Schema: Discovering Unknown Environments via Agentic Program Induction
description: >-
  [ICLR 2027][LLM Agent][Interactive Program Induction] Schema equips frozen LLMs with a persistent executable program workspace and four core operations—hypothesize, certify, plan, and act with verification—reaching 99.2% RHAE on ARC-AGI-3, 100% win rate on DiG-bench, and top-50 human median on MazeBench.
tags:
  - ICLR 2027
  - LLM Agent
  - Interactive Program Induction
  - Executable World Model
  - Agentic Harness
date: 2026-12-19
content_hash: 2a1816b3f1371921
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/schema_discovering_unknown_environments_via_agentic_program_induction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/schema_discovering_unknown_environments_via_agentic_program_induction/) for clean math rendering, diagrams, and cross-venue search.

# Schema: Discovering Unknown Environments via Agentic Program Induction

**Conference**: ICLR 2027  
**arXiv**: [2609.39140](https://arxiv.org/abs/2609.39140)  
**OpenReview**: [https://openreview.net/forum?id=3IWnGo30Hq](https://openreview.net/forum?id=3IWnGo30Hq)  
**Paper**: [Project Page](https://schema-harness.github.io/)  
**Area**: LLM Agent  
**Keywords**: interactive program induction, agentic harness, executable world model, unknown environment exploration, runtime verification  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/schema_discovering_unknown_environments_via_agentic_program_induction/](https://en.papernotes.org/ICLR2027/llm_agent/schema_discovering_unknown_environments_via_agentic_program_induction/)  

## TL;DR
Schema introduces interactive program induction as an agentic harness that enables frozen LLMs to encode unknown environment dynamics as persistent executable programs—combining full-history certification, in-program planning, and step-by-step verified execution to achieve human-level mechanism discovery across ARC-AGI-3, DiG-bench, and MazeBench.

## Background & Motivation
Frontier LLM agents excel on tasks with known procedures and explicit specifications, such as software engineering (SWE-bench), command-line workflows (Terminal-bench), and tool use ($\tau$-bench). However, when dropped into unfamiliar environments with no rules or instructions provided upfront—such as ARC-AGI-3, DiG-bench, and MazeBench—even the strongest frontier models trail far behind human players under official basic harnesses and general-purpose coding harnesses like Claude Code or Codex.

This performance gap stems from how knowledge is represented and maintained over time. Humans discover unknown mechanics through scientific experimentation, distilling scattered observations into explicit, predictive, and reusable theories. By contrast, standard LLM agents store discoveries as free-form prose inside context windows or editable text memory. As interaction horizons stretch across thousands of steps and context compactions accumulate, prose notes degrade, lose precision, and cannot be mechanically checked against past evidence. Meanwhile, earlier code world model methods such as WorldCoder and CWM synthesize Python dynamics, but confine the LLM to acting as a code-editing operator inside rigid external search loops (e.g., REx or MCTS) over pre-supplied state representations, leaving the agent unable to direct its own state abstraction, experimentation, and planning.

This paper reframes environment discovery around a single persistent, executable theory controlled directly by the LLM agent. **Core idea: introduce interactive program induction (IPI) and its harness Schema, allowing a frozen LLM to autonomously orchestrate a closed loop of hypothesizing executable programs, certifying them against the full interaction history, planning inside the program at zero environment cost, and executing actions under step-by-step prediction verification.**

## Method

### Overall Architecture
Schema keeps the underlying LLM frozen and provides a persistent program workspace—retaining the environment program $P$, helper scripts, notes, and the append-only interaction history $\mathcal{H}_t$ across turns, levels, and context compactions—paired with a compact set of interfaces for four core operations: Hypothesize, Certify, Plan, and Act with Verification. The LLM freely decides which operation to invoke next: it encodes state grounding and transition rules into $P$, runs full-history backtests to expose counterexamples, searches inside $P$ for goal-reaching or diagnostic action sequences without spending environment steps, and commits plans under step-by-step prediction checks that immediately abort and return new evidence upon any mismatch.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Env["Unknown Environment & History"] --> Hyp["Hypothesize<br/>Encode state grounding & rules in P"]
    Hyp --> Cert["Certify<br/>Replay full history H_t for mismatches"]
    Cert -->|counterexamples found| Hyp
    Cert -->|history consistent| Plan["Plan<br/>Zero-cost search inside simulator P"]
    Plan --> Act["Act with Verification<br/>Step-by-step prediction check"]
    Act -->|predictions match| Done["Advance task & append history"]
    Act -->|first mismatch interrupts| Hyp
```

### Key Designs

**1. Hypothesize: Encoding unknown mechanics as a unified executable program**

Prose notes drift across long horizons and cannot be executed to test quantitative or geometric claims. Schema requires the agent to express its evolving theory of the environment as an executable program $P$ in the persistent workspace, composed of two parts: state grounding (parsing raw observations into structured objects, attributes, relations, and carried-over latent state) and transition rules (modeling how actions and object interactions update the state and trigger completion or failure feedback). The harness interacts with $P$ through a uniform prediction interface:

$$(\hat{o}_{t+1}, z_{t+1}) = P(z_t, o_t, a_t)$$

where $z_t$ is the program's internal state (reconstructed by replaying relevant history at level entries or resets) and $\hat{o}_{t+1}$ is the predicted next observation including task feedback. Equipped with file tools and `read_history`, the agent inspects past transitions by level or event type and iteratively edits both its state representation and transition logic. Because the agent defines state grounding itself rather than relying on hand-engineered features, the same harness adapts seamlessly across 64$\times$64 color grids, text-string rule puzzles, and 3D ASCII rooms.

**2. Certify: Counterexample-guided replay over the full interaction history**

Fixing a rule locally for the current level frequently breaks behavior that worked on earlier levels. Drawing from counterexample-guided inductive synthesis (CEGIS), Schema provides `backtest` and `model_predict` interfaces that replay the entire recorded history $\mathcal{H}_t$ under $P$ and compare every predicted outcome against the true environment output (written $\hat{o}_{i+1}^P \simeq o_{i+1}$):

$$\mathcal{M}(P, \mathcal{H}_t) = \{i < t : \hat{o}_{i+1}^P \not\simeq o_{i+1}\}, \qquad \mathrm{Cert}(P, \mathcal{H}_t) \Longleftrightarrow \mathcal{M}(P, \mathcal{H}_t) = \emptyset$$

Whenever mismatches occur, backtesting reports exact step indices along with predicted versus observed outcomes, giving the LLM concrete counterexamples to guide targeted repairs. The agent can also validate candidate program files before adopting them. Requiring global consistency across all accumulated history forces isolated findings to consolidate into a coherent, regression-free rule set.

**3. Plan: Using the induced program as a zero-cost simulator for solving and experimentation**

Even an accurate world model yields poor action efficiency if the LLM attempts to work out long multi-step trajectories purely in its head. Because Equation 1 is closed-loop, Schema turns $P$ directly into a local simulator: the agent specifies a target predicate $g$ over simulated states and observations, selects a search procedure $\sigma$ (either built-in BFS, DFS, A*, and greedy search, or custom search code and heuristics written in the workspace), sets a compute budget $b$, and invokes:

$$\pi \leftarrow \textsc{Search}_{\sigma}(P, z_t, o_t, g; b), \qquad \pi = (a_t, \ldots, a_{t+k-1})$$

This search consumes zero environment actions. Crucially, the target predicate $g$ is not limited to level completion—it can also specify an intermediate waypoint or a diagnostic configuration designed to distinguish competing hypotheses. Planning therefore unifies task execution and active experiment design, while search exhaustion or budget feedback signals when to refine heuristics or inspect the model for bugs.

**4. Act with Verification: Event-triggered execution that halts on the first surprise**

Executing an open-loop multi-step plan blindly wastes actions and lives whenever an early assumption proves wrong. Inspired by event-triggered model predictive control (MPC), Schema's `commit_actions` interface runs committed actions one step at a time: before each action $a_t$, the harness queries $P$ for its prediction, executes $a_t$ in the environment, and appends the transition to $\mathcal{H}_t$. As long as observations match predictions, execution continues automatically without another LLM call, saving inference latency and tokens. At the first prediction mismatch (or upon level completion/failure), the harness discards all remaining actions and returns the unexpected transition to the agent, immediately converting every surprise into high-value evidence for the next revision.

### A Worked Example
Two recorded runs illustrate how Schema operates over both short puzzles and multi-hour exploration:

In ARC-AGI-3 `LS20` level 3, the agent commits a planned sequence; at step 139 (action 2), the program predicts the carried key stays orange, whereas an unmodeled color rotator turns it blue. Runtime verification halts the plan immediately and returns the counterexample. Running `backtest` reports `138/139` transitions correct with a single mismatch at `#139`. After adding the color-rotator rule, backtesting reaches `139/139` (0 mismatches). The agent then runs BFS inside $P$, expanding 2,496 nodes (795 distinct states) to find a 15-step winning plan that executes to completion without error.

In MazeBench, Schema first encounters ice sliding in room `IxG` at action 2,629 (sliding until hitting a wall or ordinary floor), validates the rule with 9 probes, and certifies all 2,638 recorded transitions. Roughly 25,000 actions later—after more than 35 context compactions—it enters a new ice maze in room `NxE` at action 27,486. All 58 top-level functions and classes remain untouched; the agent simply registers the new room's geometry, runs A* at action 27,490 to obtain a 38-action route, and executes all 38 steps with zero mismatches to collect the gem at action 27,528.

## Key Experimental Results

### Main Results
Schema is evaluated across three distinct unknown-environment benchmarks using frozen frontier models matched against their own baselines: **ARC-AGI-3** (25 public visual grid games, 183 levels; primary metric RHAE, where human baseline = 100%), **DiG-bench** (21 public text-based rule-discovery games across 7 difficulty tiers, 193 levels), and **MazeBench** (ASCII track of a 3D open world with 256 rooms and 100 gems, compared against the top-50 human median of 29.0% gems and 137 rooms / 53.5% coverage).

| Benchmark & Base Model | Metric | Basic Harness | Coding Harness (Claude Code / Codex) | Schema (Ours) | Gain vs. Strongest Baseline |
|---|---|---|---|---|---|
| ARC-AGI-3 (Claude Fable 5) | RHAE / Games Won / 100% RHAE | 20.2% / — / — | 58.7% / 14/25 / 7 | **99.2%** / **25/25** / **19** | +40.5% RHAE |
| ARC-AGI-3 (GPT-5.6 Sol max) | RHAE / Games Won / 100% RHAE | — | 62.3% / 15/25 / 7 | **96.7%** / **25/25** / **21** | +34.4% RHAE |
| ARC-AGI-3 (GPT-5.6 Sol xhigh) | RHAE / Games Won | — | 57.4% / — | **91.8%** / **24/25** | +34.4% RHAE |
| ARC-AGI-3 (Claude Opus 4.8) | RHAE / Games Won | 1.2% / 0/25 | 45.4% / — | **86.1%** / **22/25** | +40.7% RHAE |
| DiG-bench (GPT-6 Astra, medium) | Games Won / Lives Lost | 11/21 / 96 | — | **19/21** / **34** | +8 games, -64.6% lives lost |
| DiG-bench (GPT-6 Astra, max) | Games Won / Tier 6–7 Win Rate | 19/21 / 66.7% | — | **21/21** / **100%** | +33.3% on hardest tiers |
| MazeBench (GPT-6 Astra, 20,673 steps) | Gems Collected / Rooms Visited | — | 23 / 113 | **30** / **133** | +7 gems, +20 rooms |
| MazeBench (GPT-6 Astra, 36h full run) | Gems Collected / Rooms Visited | — | — | **33** / **139** (27,819 steps) | Exceeds top-50 human median (29 / 137) |

On ARC-AGI-3, Claude Fable 5 in Schema beats the human action count on every single one of the 25 games, clearing all 183 levels in just 57% of total human actions (9,835 vs. 17,135). Across three repeated runs on DiG-bench (Table 9), Schema averages 19.3 / 19.7 / 20.3 wins at medium / high / max reasoning effort (versus 8.7 / 15.0 / 18.0 for the basic harness) while lowering average token cost per cleared level by ~15% ($3.40 vs. $4.00).

### Ablation Study
Evaluated with Claude Opus 4.8 on the 10 hardest ARC-AGI-3 games (75 levels, 2,000-action budget per game) by replacing executable programs with prose or removing each interface individually:

| Config | RHAE (%) | Delta vs. Full | Observed Behavioral Breakdown |
|---|---|---|---|
| Schema (full model) | **72.9** | — | Full loop achieves 99.6% history agreement (267/268) on AR25 |
| w/o certification | 62.3 | -10.6 | Local edits cause regressions; AR25 history agreement drops from 97.7% to 65.2% |
| w/o planning | 59.2 | -13.7 | Passes all 252 history checks, but manual planning on LS20 level 5 takes 233 steps (vs. 65) |
| prose model | 58.8 | -14.1 | Prose rules drift; CN04 level 5 takes 1,219 steps of trial-and-error (vs. 279) |
| w/o verification | 52.4 | -20.5 | Largest drop; continues 42 wasted steps after mismatch on LS20 level 2 (58% of all actions across 10 games) |

### Key Findings
- **Runtime verification delivers the single largest gain, and every component matters**: Removing step-by-step verification causes a 20.5-point drop in RHAE because blind continuation after a mismatch wastes 58% of all environment actions across the 10 hardest games. Replacing programs with prose (-14.1%) and removing in-program planning (-13.7%) follow closely, while removing certification (-10.6%) introduces severe cross-level regressions.
- **The bottleneck for frontier models is the harness, not base capability**: Moving the exact same frozen models from the official basic harness to Schema raises ARC-AGI-3 RHAE from 1.2–20.2% to 86.1–99.2%, and still yields a 34.4–40.7 percentage-point jump over coding harnesses that already have shell execution and persistent notes.
- **Upfront modeling overhead pays off in later levels**: On DiG-bench, Schema spends more tokens on early levels while inducing rules, but achieves lower mean token cost on every level from index 9 to 14, cutting overall cost per cleared level by 15% ($3.40 vs. $4.00) and matching the basic harness's max-effort win count at medium effort.
- **Executable knowledge stays compact and survives dozens of context compactions**: Around 20,000 actions into MazeBench, Schema's program contains 2,012 non-comment lines versus 6,133 lines of notes in the prose variant, while transitions explained per line and call sites per function steadily climb. Past 10,000 actions, Schema sustains 54% board-state novelty (vs. 40% for Codex), discovering 38 new rooms and 13 gems in the next 10,000 steps (vs. 18 rooms and 5 gems).

## Highlights & Insights
- **Elevating code world models from rigid external loops to agent-directed workflows**: Rather than trapping the LLM inside a fixed REx or MCTS scaffold with pre-defined state features, Schema gives the agent full autonomy over state grounding, model revision, search algorithm selection, and experiment design.
- **CEGIS-style full-history backtesting eliminates memory drift and rule regressions**: Unlike verbal reflection frameworks (Reflexion, ACE), replaying the entire interaction history against an executable program supplies deterministic, unambiguous regression tests that preserve knowledge across 35+ context compactions.
- **Unifying task planning and active experiment design under one interface**: Letting the agent search for arbitrary target predicates $g$ inside $P$ allows the same planner to both compute optimal winning trajectories and steer the environment into informative states that disambiguate competing hypotheses.
- **High transferability to real-world interactive domains**: The pattern of persistent executable state machines + full-history regression replay + event-triggered prediction interruption maps naturally to exploring undocumented APIs/CLIs, web and GUI automation, automated scientific simulators, and reverse-engineering software systems.

## Limitations & Future Work
- **Reliance on deterministic, symbolizable environments**: The strict certification criterion ($\mathcal{M}(P, \mathcal{H}_t) = \emptyset$) fits discrete, deterministic rule environments like ARC-AGI-3, DiG-bench, and MazeBench well, but faces substantial friction in stochastic, noisy, partially observable, or continuous pixel-level real-world environments.
- **Public-subset evaluation and runtime/model-capability requirements**: ARC-AGI-3 and DiG-bench evaluations are limited to their public splits (as private splits are held out), MazeBench requires a 36-hour run for long-horizon exploration, and the harness relies heavily on strong base-model coding and abstraction abilities.
- **Promising extensions**: Relaxing exact replay matching into probabilistic or statistical certification (akin to PoE-World), integrating vision foundation models for perceptual state grounding in continuous domains, and adding cross-environment library learning (akin to DreamCoder) could broaden Schema's applicability.

## Related Work & Insights
- **vs. General Agent Harnesses & Verbal Memory (ReAct / CodeAct / Reflexion / ACE / Claude Code / Codex)**: Prior harnesses rely on free-form reasoning loops, tool use, or natural-language playbooks. Schema demonstrates that having code execution and text notes is not enough—forcing discoveries into a single certified, simulatable program yields a 34–41 percentage-point RHAE leap over Claude Code and Codex on ARC-AGI-3.
- **vs. Code World Models (WorldCoder / CWM / TheoryCoder / PoE-World)**: These methods also synthesize Python world models via LLMs, but embed the LLM as an operator within fixed external learning loops over pre-specified state representations. Schema transfers end-to-end control of state grounding, revision, experimentation, and planning to the LLM agent itself.
- **vs. Concurrent ARC-AGI-3 Systems (EWM / OPINE-World / NOOA / Tycho / Twin)**: Concurrent works similarly explore executable modeling and planning on ARC-AGI-3; Schema distinguishes itself by framing interactive program induction as a general agentic design paradigm and validating its generality and component-level causality across visual grids, text rule puzzles, and 3D open-world exploration.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly unifies agent-directed program induction, CEGIS full-history certification, and MPC-style runtime verification into a cohesive harness paradigm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans three diverse, demanding benchmarks with matched frozen baselines, repeated runs, token cost curves, ablations, and detailed trace case studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, restrained formalization, and illuminating case studies (LS20, AR25, P-3, MazeBench ice reuse) that make every design choice concrete.
- Value: ⭐⭐⭐⭐⭐ Demonstrates that harness design alone can unlock human-level environment discovery from frozen frontier models, offering a directly reusable blueprint for autonomous agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CAVEAT: Towards Robust Computer-Use Agents in Incentive-Misaligned Environments](caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments.md)
- [\[ICLR 2027\] OpenMobile-2: Building Versatile Mobile Agents with Scalable Environments and App-Native Tools](openmobile-2_building_versatile_mobile_agents_with_scalable_environments_and_app.md)
- [\[ACL 2026\] How Adversarial Environments Mislead Agentic AI](../../ACL2026/llm_agent/how_adversarial_environments_mislead_agentic_ai.md)
- [\[EMNLP 2026\] Dockerless: Environment-Free Program Verifier for Coding Agents](../../EMNLP2026/llm_agent/dockerless_environment_free_program_verifier_for_coding_agents.md)
- [\[ICML 2026\] Lifting Traces to Logic: Programmatic Skill Induction with Neuro-Symbolic Learning for Long-Horizon Agentic Tasks](../../ICML2026/llm_agent/lifting_traces_to_logic_programmatic_skill_induction_with_neuro-symbolic_learnin.md)

</div>

<!-- RELATED:END -->

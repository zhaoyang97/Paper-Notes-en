---
title: >-
  [Paper Note] LongPuzzleBench: Evaluating GUI Agents on Long-Horizon Visual Puzzles
description: >-
  [ICLR 2027][LLM Agent][GUI Agents] Introduces LongPuzzleBench, a 114-level native GUI visual puzzle benchmark, and controlled state interventions showing that agents judge moves by visible progress rather than preserved future options.
tags:
  - ICLR 2027
  - LLM Agent
  - GUI Agents
  - Long-Horizon Reasoning
  - Visual Puzzles
date: 2026-12-19
content_hash: 2ee924ec2fdc19ef
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles/) for clean math rendering, diagrams, and cross-venue search.

# LongPuzzleBench: Evaluating GUI Agents on Long-Horizon Visual Puzzles

**Conference**: ICLR 2027  
**arXiv**: [2609.34769](https://arxiv.org/abs/2609.34769)  
**OpenReview**: [https://openreview.net/forum?id=V83SUr7fnZ](https://openreview.net/forum?id=V83SUr7fnZ)  
**Code**: [https://github.com/AzureStarz/LongPuzzleBench](https://github.com/AzureStarz/LongPuzzleBench)  
**Area**: LLM Agent  
**Keywords**: GUI agents, long-horizon visual reasoning, visual puzzle benchmark, dead-end recovery, controlled diagnostics  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles/](https://en.papernotes.org/ICLR2027/llm_agent/longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles/)  

## TL;DR
This paper introduces LongPuzzleBench, a 114-level native GUI benchmark across six persistent visual puzzle games, and uses controlled state interventions across 14 agents to show that current models fail on hard, long-horizon boards because they optimize for immediate visible progress instead of preserving future options.

## Background & Motivation
GUI agents operate by reading rendered screens and issuing pointer or keyboard inputs, yet existing benchmarks rarely isolate long-horizon visual reasoning from confounding factors. Standard computer-use suites such as VisualWebArena, OSWorld, and AndroidWorld involve multi-step workflows, but individual actions can usually be verified immediately against an instruction and legal moves are not structured to silently ruin downstream solvability. Static visual puzzle benchmarks like PuzzleVQA and PuzzleBench evaluate single unchanging configurations without persistent state transitions, whereas interactive game suites such as BALROG, VideoGameBench, GameWorld, and ARC-AGI-3 either act through abstract commands rather than pixel-level GUI inputs, mix planning with real-time timing and motor control, or delegate episode resets to the evaluation harness rather than the agent.

A long trajectory alone does not guarantee a long reasoning horizon; what defines genuine long-horizon demand is causal coupling across moves, where a legal action that appears to make progress silently destroys solvability several moves later. Evaluating this cleanly in GUI environments has been difficult because real software rarely provides deterministic, replayable persistent states with certified dead ends, and because code-enabled computer-use agents (CUAs) can transcribe boards and run offline search algorithms, blurring visual reasoning with programmatic search. By reproducing deterministic browser puzzle games from visual references with private progress potentials and dead-end certificates, the authors construct a self-paced native GUI testbed whose exact intermediate states can be restored for causal diagnostics.

**Core idea: evaluate GUI agents on persistent visual puzzles where early moves silently constrain later solvability, separate pure visual solving (Native GUI Actions) from programmatic search (Code Execution CUA), and run four controlled interventions on restored board states to pinpoint why agents lose solvable boards and fail to recover.**

## Method

### Overall Architecture
LongPuzzleBench consists of three tightly coupled components: a 114-level browser puzzle suite grouped into 16 game–difficulty objectives, a self-directed dual-channel evaluation protocol, and a checkpoint-based diagnostic suite (RQ1–RQ4). Starting from the suite home screen under a single 60-minute wall-clock budget, an agent receives only a one-sentence objective and action schema—no rule manual, navigation guide, or evaluator feedback—and must enter games, solve up to ten sequential levels, decide when to undo or restart, and declare completion purely through rendered 1280×900 screenshots. Performance is measured across two action channels (Native GUI Actions vs. Code Execution CUA) against a human reference, and because the evaluator records deterministic prefixes and private board certificates, any intermediate state can be restored pixel-for-pixel to isolate failure causes under controlled interventions.

### Key Designs

**1. Persistent Coupled-Decision Boards at Two Horizon Scales: anchoring horizon in causal dependency rather than step count**

The benchmark spans six self-paced puzzle games covering clicks, drags, and directional swipes, where every legal move can consume a scarce resource needed later: free holding holes in Bolt Unscrew, empty storage stacks in Nut and Bolt, open lanes in Rush Hour, shared grid space in Color Connect, and feasible departure orders in Truck Escape, while Maze Paint forces late-stage sliding moves across already painted cells that show zero visible progress. Crucially, Bolt Unscrew and Nut and Bolt (7 of the 16 objectives) admit unannounced dead ends: once a fatal move is played, the game displays no warning and subsequent moves simply stop working. The evaluator privately certifies deadlocks in Bolt Unscrew (`no_available_hole`) and classifies every settled Nut and Bolt board via exhaustive search. Horizon is tested at two scales: within-level causal depth (a single Nut and Bolt Nightmare level requires 1,106 pointer presses from the human reference) and cross-level endurance (15 of 16 objectives chain 3–10 levels in catalogue order under one clock, with a human median of 204 presses per objective). Candidate levels are generated from visual references by a coding model, playtested by GUI agents, checked by solvers where available (including exact optimal slide counts for all 30 Maze Paint levels), manually verified for solvability, and designed for snapshot-based catalogue refreshes.

**2. Self-Directed Gameplay Across Dual Action Channels: disentangling visual reasoning from offline algorithmic search**

To prevent external scaffolding from hiding recovery failures, all session lifecycle decisions—game entry, level advancement, undos, restarts, and termination—belong strictly to the agent, while access to game source, DOM/accessibility trees, page variables, and external retrieval is prohibited and audited. The authors compare two action channels sharing the same browser, seed-0 layouts, and 3,600-second budget. Under Native GUI Actions, agents interact solely via coordinate-based primitives (`click`, `double_click`, `drag`, `press_key`, `type_text`, `scroll`, `wait`, and literal coordinate batches) with a fresh screenshot returned after every call, directly measuring visual solving without computation. Under Code Execution CUA, agents additionally have a persistent JavaScript runtime to process screenshots or run search algorithms, though every board change must still pass through coordinate GUI inputs. The study evaluates ten general-purpose multimodal models (six proprietary, four open-weight) in the Codex scaffold under both settings, plus four GUI-specialized models (UI-TARS-1.5-7B and three Qwen3-VL-Thinking variants) in an autonomous Native GUI harness.

**3. Multi-Dimensional Completion, Horizon, and Behavioral Metrics: measuring endurance, early abandonment, and search reliance**

All completion metrics are averaged across objectives within each game and then macro-averaged equally across the six games. Alongside the primary objective success rate (OSR, requiring every target level in an objective to be won) and level completion (LC), the benchmark computes fine-grained progress (FGP) using game-specific private progress potentials $P_g(s)\in[0,1]$ on the stopping level, and $\mathrm{LC}_{\mathrm{hard}}$ restricted to tiers above each game's easiest difficulty. To capture sustained multi-level reliability, the authors track the level pass rate (LPR) on reached levels and the 50% level horizon $\mathrm{H}_{50}$ over the eight ten-level objectives:

$$S(k)=\frac{1}{|O_{10}|}\sum_{o\in O_{10}}\frac{1}{|E_o|}\sum_{e\in E_o}\mathbf{1}[d_e\ge k],\qquad \mathrm{H}_{50}=\max\{k\in\{0,\dots,10\}:S(k)\ge 0.5\}$$

Behaviorally, the premature exit rate (PER) measures the share of episodes voluntarily abandoned or falsely declared complete while time remains, and the native GUI action ratio $\mathrm{NGAR}=100\,N_{\mathrm{native}}/(N_{\mathrm{native}}+N_{\mathrm{other}})$ quantifies what fraction of Code Execution CUA steps are purely visual observation or coordinate GUI input rather than programmatic solving.

**4. Controlled Interventions on Restored Checkpoints (RQ1–RQ4): isolating planning, attribution, memory, and rule use**

Because end-to-end scores conflate perception, rule discovery, and planning, the authors replay deterministic action prefixes to restore identical screenshots and board states, varying one factor at a time across four diagnostics. RQ1 measures capacity consumption in Bolt Unscrew retries and productive versus state-revisiting moves across board-coverage bins in Maze Paint, paired with a same-state single-move intervention testing whether replacing one costly move with a shortest-path move rescues completion. RQ2 takes over 24 certified Bolt Unscrew dead ends (and 12 solvable controls) under no hint (A), a truthful statement that the board is unsolvable and requires recovery (B), or B plus the restart button label (C). RQ3 branches 72+54 matched retries from identical restarted boards while clearing prior history (M0), keeping native history (M1), or supplying an agent-written structured failure summary (M2). RQ4 crosses an explicit game-mechanics rule card (K1 vs. K0) with a deterministic controller for game entry and level advancement (P1 vs. P0) across all 16 objectives, paired with isolated rule probes to separate declarative rule knowledge from planning competence.

## Key Experimental Results

### Main Results
The table below summarizes core results across 384 scored episodes (16 objectives per agent per setting; all values in % except $\mathrm{H}_{50}$ in levels).

| Agent | Setting | OSR ↑ | LC ↑ | FGP ↑ | $\mathrm{LC}_{\mathrm{hard}}$ ↑ | $\mathrm{H}_{50}$ ↑ | PER ↓ | NGAR ↑ |
|-------|---------|-------|------|-------|------|------|-------|--------|
| Human reference | Native GUI | 100.0 | 100.0 | 100.0 | 100.0 | 10+ | 0.0 | – |
| **GPT-6-Astra** | Native GUI | **91.7** | **94.8** | **94.8** | **87.5** | **10+** | **0.0** | – |
| GPT-6-Sol | Native GUI | 82.8 | 91.0 | 92.2 | 80.3 | 10+ | 0.0 | – |
| GPT-5.6-Sol | Native GUI | 71.1 | 84.3 | 86.0 | 64.7 | 10+ | 6.2 | – |
| Kimi-k3 (open) | Native GUI | 56.7 | 64.4 | 67.2 | 30.7 | 10+ | 0.0 | – |
| DeepSeek 4.1 Flash (open) | Native GUI | 53.9 | 72.0 | 74.9 | 48.0 | 10+ | 12.5 | – |
| Qwen3.8 Flash (open) | Native GUI | 53.9 | 67.2 | 71.5 | 37.0 | 10+ | 0.0 | – |
| GPT-5.6-Terra | Native GUI | 48.3 | 61.3 | 64.7 | 32.5 | 5 | 56.2 | – |
| GPT-6-Luna | Native GUI | 33.9 | 40.0 | 43.8 | 9.0 | 2 | 68.8 | – |
| UI-TARS-1.5-7B (GUI-spec.) | Native GUI | 0.0 | 5.5 | 6.6 | 0.0 | 0 | 87.5 | – |
| Qwen3-VL-32B-Thinking (GUI-spec.) | Native GUI | 0.0 | 1.1 | 6.4 | 0.0 | 0 | 0.0 | – |
| **GPT-6-Astra** | Code Exec CUA | **91.7** | **95.8** | **96.7** | **90.0** | **10+** | **0.0** | 65.7 |
| GPT-5.6-Sol | Code Exec CUA | 88.3 | 91.6 | 91.9 | 80.8 | 10+ | 0.0 | 8.5 |
| GPT-6-Sol | Code Exec CUA | 80.0 | 82.2 | 83.6 | 58.3 | 10+ | 18.8 | 41.1 |
| Qwen3.8 Flash (open) | Code Exec CUA | 76.1 | 81.0 | 82.6 | 64.2 | 10+ | 0.0 | 17.5 |
| Kimi-k3 (open) | Code Exec CUA | 70.6 | 77.6 | 78.7 | 59.0 | 10+ | 0.0 | 59.3 |
| DeepSeek 4.1 Flash (open) | Code Exec CUA | 67.2 | 76.6 | 79.2 | 56.8 | 10+ | 6.2 | 11.7 |

### Ablation Study
Controlled interventions (RQ2–RQ4) show that targeted hints, failure memory, and rule cards strongly shift intermediate behaviors while leaving level completion largely unresolved.

| Diagnostic & Condition | Scope | Targeted Behavior | Completion Outcome | Note |
|------------------------|-------|-------------------|--------------------|------|
| RQ2-A: No hint on dead ends | GPT-5.6-Sol (24 dead ends) | Timely restart 4.2% / Verified recovery 33.3% | Same-level win 0/24 (0.0%) | 16/24 blame missed clicks for rejected moves |
| RQ2-B: Truthful unsolvable hint | GPT-5.6-Sol (24 dead ends) | Timely restart 91.7% / Verified recovery 95.8% | Same-level win 0/24 (0.0%) | Click blame drops to 3/24; 0/12 false restarts on solvable controls |
| RQ2-C: Hint + Restart label | GPT-5.6-Sol (24 dead ends) | Timely restart 91.7% / Verified recovery 91.7% | Same-level win 0/24 (0.0%) | Naming control adds nothing; 34/45 recovered B/C runs deadlock again |
| RQ3: M0 / M1 / M2 memory retries | Sol/Terra/Luna (126 retries) | 24/24 M2 summaries blame execution/observation | Same-level win 0/126 (0.0%) | 79% rebuild the exact source dead end; 0/24 cite hole exhaustion |
| RQ4: K0P0 → K1P0 rule card | GPT-5.6-Sol (16 objectives) | Final rule probe accuracy 43% → 88% | LC 50% → 60% | Rule knowledge doubles, yet 7/16 perfect-probe sessions leave levels unsolved |
| RQ4 cross-model K1–K0 (P0 / P1) | Sol/Terra/Luna (18 units) | Completions 5→8 (P0) / 6→8 (P1) | $\Delta$LC +8.6 / +9.6 pp | Modest average gain with high variance across objectives |
| RQ4 cross-model P1–P0 (K0 / K1) | Sol/Terra/Luna (18 units) | Model actions cut by 29.4 / 19.1 per session | $\Delta$LC -2.5 / -1.5 pp | Automated entry/advancement does not reliably raise completion |

### Key Findings
- **Sharp collapse on harder tiers and complete failure of GUI-specialized models**: Under Native GUI Actions, 7 of 10 general-purpose agents solve no objective harder than Medium ($\mathrm{LC}_{\mathrm{hard}}$ 9.0–48.0%), and no agent in either setting completes Bolt Unscrew Hard (best LC 50.0% with code, 37.5% native). All four GUI-specialized models finish 0 objectives (only 8 levels cleared across 64 episodes, FGP 2.5–6.6%), demonstrating that screen-grounding training alone does not transfer to long-horizon puzzle planning.
- **Code Execution CUA confounds visual solving with algorithmic search**: Enabling code raises OSR for 6 of 10 agents, but gains do not scale with code reliance. Top CUA improvers such as GPT-5.6-Sol (NGAR 8.5%), DeepSeek 4.1 Flash (11.7%), and Qwen3.8 Flash (17.5%) offload solving to offline BFS/DFS over transcribed boards, cutting matched-level time to 60% of native play; meanwhile GPT-6-Sol, GPT-5.6-Terra, and GPT-5.6-Luna actually score lower with code due to higher premature exits.
- **Human–agent crossover between state bookkeeping and capacity preservation**: On Nut and Bolt Nightmare, GPT-6-Astra solves the level in 65 stack-state changes with zero resets, far more directly than the human (431 changes, 17 resets). Bolt Unscrew Hard flips the ranking completely—the human solves all 8 levels while every agent stalls—because Nut and Bolt rewards explicit state tracking toward visible stacks, whereas Bolt Unscrew demands preserving invisible free capacity.
- **Local visible-progress bias and execution misattribution reinforce each other**: In Bolt Unscrew retries with one free hole left, 75% of agent moves (55/73) fill it and deadlock immediately, with 28 of 55 rationales mistakenly predicting a board release. In the final fifth of Maze Paint coverage, unsolved attempts make only 15% productive moves and revisit exact prior states 30% of the time (versus 50% and 6% in solved attempts). At dead ends, models default to blaming missed clicks, which then contaminates their failure summaries and causes them to rebuild the same dead end after restarting.

## Highlights & Insights
- **Operationalizing long-horizon reasoning through silent, irreversible constraints**: Rather than equating horizon with action count or relying on harness-triggered resets, LongPuzzleBench makes early legal decisions silently destroy future solvability. This cleanly exposes whether an agent can reason about preserved options and infer world failure from visual consequences alone.
- **Dual-channel evaluation paired with NGAR exposes solver-offloading in CUA benchmarks**: Allowing unrestricted code execution in GUI benchmarks routinely mixes visual planning with programmatic search. Measuring Native GUI Actions as the visual baseline and reporting Code Execution CUA alongside NGAR is a practical protocol that transfers directly to any multimodal agent benchmark.
- **Checkpoint-based causal interventions move beyond leaderboard scores**: By restoring exact board states and testing state hints, Reflexion-style summaries, rule cards, and workflow controllers independently, the authors demonstrate that each intervention strongly fixes its surface behavior yet barely moves completion—proving that the bottleneck is forward option-preservation rather than missing prompts or rules.

## Limitations & Future Work
- **Single human reference and concentration of dead-end diagnostics**: The human baseline comes from one player per objective, which cannot capture human variance; furthermore, only two of the six games (Bolt Unscrew and Nut and Bolt) support certified unsolvable states, so RQ2 and RQ3 diagnostics primarily reflect mechanics from those two games.
- **System-level confounds across harnesses and settings**: As the authors note, Native GUI Actions and Code Execution CUA differ in tool latency in addition to action channels, and the four GUI-specialized models run in a separate autonomous harness with only the two most recent screenshots rather than the full Codex scaffold—meaning cross-group comparisons reflect full agent systems rather than backbones in isolation.
- **Language asymmetry and potential mechanics familiarity**: The browser interface and Codex prompts are in Chinese while the GUI-specialized models receive English instructions, which may introduce prompt-language variance; although snapshot refreshes mitigate fixed-instance memorization, familiar casual-puzzle mechanics still warrant cutoff-aware contamination checks in future releases.
- **Promising research directions**: Bridging this gap will likely require explicit forward-looking world models or search over implicit constraints (such as remaining free capacity and visited-state history), alongside causal attribution mechanisms that distinguish execution errors from unreachable world states before summarizing failures into memory.

## Related Work & Insights
- **vs OSWorld / VisualWebArena / AndroidWorld**: Real-world desktop, web, and mobile GUI benchmarks evaluate grounding and instruction-following across multi-step workflows, but steps are locally checkable and rarely create silent dead ends. LongPuzzleBench complements them by isolating coupled long-horizon planning and agent-owned recovery on persistent visual states, at the cost of abstracting away real-application semantics.
- **vs BALROG / VideoGameBench / GameWorld / ARC-AGI-3**: Existing game suites introduce delayed consequences and dead ends, yet BALROG and ARC-AGI-3 operate through abstract game actions instead of native GUI coordinates, while VideoGameBench and GameWorld mix real-time control with planning and often rely on harness resets. LongPuzzleBench uniquely combines all five properties—visual puzzle state, delayed consequences, unannounced dead ends, agent-owned recovery, and native GUI actions—in a self-paced setting.
- **vs Reflexion / PlanBench / LLM Self-Correction**: Prior studies showed that text models fail to plan reliably even given full rules and explored verbal reflection across trials. LongPuzzleBench extends this insight to visual GUI agents, showing that when dead ends must be inferred from accumulated visual consequences, execution-error attribution corrupts verbal memory so that Reflexion-style summaries fail to prevent repeated deadlocks.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp problem framing that isolates irreversible visual decision coupling and cleanly disentangles native visual solving from code-assisted search.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 14 agents (384 episodes) backed by four rigorously controlled checkpoint intervention studies and transparent per-objective reporting.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined progression from benchmark design to empirical breakdown and causal diagnosis, with well-structured figures and detailed appendices.
- Value: ⭐⭐⭐⭐⭐ Delivers both a high-headroom GUI reasoning benchmark and strong empirical evidence that prompt hints, rule cards, and failure memory alone cannot substitute for option-preserving planning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Focused Omni-Modal GUI Agents](focused_omni-modal_gui_agents.md)
- [\[ICLR 2027\] Emergent Collusion in Long-Horizon LLM Agent Interaction](emergent_collusion_in_long-horizon_llm_agent_interaction.md)
- [\[ICLR 2027\] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks](osworld_20_benchmarking_computer_use_agents_on_long-horizon_real-world_tasks.md)
- [\[ICLR 2027\] Pack Light, CarryOn: Building Object-Oriented Context for Long-Horizon Agents](pack_light_carryon_building_object-oriented_context_for_long-horizon_agents.md)
- [\[ICLR 2027\] Long-Horizon Analog Design Bench: Benchmarking Agents on Hours-Long Analog and Mixed-Signal Circuit Design Tasks](long-horizon_analog_design_bench_benchmarking_agents_on_hours-long_analog_and_mi.md)

</div>

<!-- RELATED:END -->

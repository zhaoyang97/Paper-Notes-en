---
title: >-
  [Paper Note] ExplorationBench: Measuring AI Systems' Exploration in Verifiable Alien Worlds
description: >-
  [ICLR 2027][LLM Evaluation][Active Exploration] ExplorationBench evaluates AI systems' autonomous exploration and closed-book rule transfer in two deterministic, prior-conflicting sandboxes (AlienCode and AlienLogic), showing strong ceiling gains (up to 89.0%) alongside severe trajectory variance (up to 73.3 points) and a discovery-to-execution gap.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Active Exploration
  - Verifiable Sandbox
  - Rule Induction
date: 2026-12-19
content_hash: 610bc23cfa055582
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds/) for clean math rendering, diagrams, and cross-venue search.

# ExplorationBench: Measuring AI Systems' Exploration in Verifiable Alien Worlds

**Conference**: ICLR 2027  
**arXiv**: [2609.30199](https://arxiv.org/abs/2609.30199)  
**OpenReview**: [https://openreview.net/forum?id=p2caASr8D3](https://openreview.net/forum?id=p2caASr8D3)  
**Area**: LLM Evaluation  
**Keywords**: active exploration benchmark, verifiable sandbox, rule induction, tool use, closed-book transfer  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds/](https://en.papernotes.org/ICLR2027/llm_evaluation/explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds/)  

## TL;DR
This paper introduces ExplorationBench, an evaluation framework built on two deterministic, prior-conflicting sandboxes—AlienCode and AlienLogic—to measure how frontier AI systems design probes, infer hidden rules, and transfer them to unseen closed-book tasks, revealing strong peak gains (up to 89.0% on AlienCode) paired with up to 73.3-point trajectory variance and a persistent gap between stating a rule and applying it.

## Background & Motivation
Frontier large language models (LLMs) achieve strong results on static evaluations of knowledge, mathematics, and professional tasks such as MMLU, AIME, and GDPval, yet those benchmarks primarily test retrieval and reasoning over pre-trained knowledge. As AI systems move into scientific and engineering workflows, it becomes critical to measure exploration directly: choosing what evidence to collect, revising hypotheses across interaction history, and applying newly acquired rules to unseen problems. Evaluating this capability faces a core tension. Tasks must be genuinely unfamiliar so that pre-training memorization and contamination cannot account for success, while answers must remain fully known and objectively verifiable—whereas real novel scientific hypotheses often require specialized experiments, expert proof checking, or years of observation.

Existing benchmarks each address only part of this problem. Context-learning benchmarks such as CL-bench and many-shot in-context learning supply the new knowledge directly in the prompt, testing passive reading rather than active evidence gathering. Interactive discovery benchmarks such as MARS, DiscoveryWorld, NewtonBench, and SciLaws-Bench let agents run experiments in fictional or parallel worlds, but they typically score the final world state or the inferred law itself rather than closed-book transfer to unseen problems after interaction ends. Meanwhile, executable agent benchmarks like SWE-bench and WebArena avoid LLM judges by grading outcomes deterministically, yet still operate over familiar real-world codebases and web ecosystems.

Resolving both recall resistance and exact verifiability requires environments whose governing rules are executable yet deliberately contradict both human priors and the provided documentation. **Core idea: construct ExplorationBench around two verifiable alien worlds (AlienCode and AlienLogic) with flawed manuals and shared worked examples, run four rounds of autonomous tool-call probing inside a single context window, and evaluate both rule reports and 70 held-out tasks in discarded tool-disabled copies at milestones $M_0 \to M_4$ to separate probe selection, rule discovery, and rule use.**

## Method

### Overall Architecture
ExplorationBench formalizes an exploration episode as a five-tuple $(\mathcal{E}, \mathcal{R}, \mathcal{M}, \mathcal{D}, \mathcal{T})$: a hidden deterministic sandbox $\mathcal{E}$ governed by perturbed rules $\mathcal{R}$, a public flawed manual $\mathcal{M}$ describing standard semantics that fail wherever $\mathcal{R}$ diverges, a shared set of worked examples $\mathcal{D}$, and an unseen held-out task set $\mathcal{T}$. Model weights remain frozen with no external persistent memory or scalar reward; all evidence and hypothesis states $H_t$ stay inside one structured API conversation history, while each milestone is evaluated in isolated tool-disabled copies that are discarded immediately afterward.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Flawed Manual + Worked Examples<br/>Shared baseline at M0"] --> B["Verifiable Alien Worlds<br/>AlienCode / AlienLogic"]
    B --> C["Multi-Round Tool Probing & Isolated Evaluation<br/>4 rounds of probes + tool-disabled milestone tests"]
    C -->|Diagnostic controls| D["Six Controlled Conditions<br/>Isolate feedback, probe design, and open-book ceiling"]
    C --> E["Process-Disentangled Metrics & Full-Trajectory Scoring<br/>Best@n / Mean@n / rule reports / budget"]
    D --> E
```

### Key Designs

**1. Verifiable Alien Worlds: executable prior-conflicting sandboxes that block recall and eliminate LLM judges**

To ensure pre-trained knowledge misleads rather than helps while keeping grading exact and deterministic, ExplorationBench provides two complementary sandboxes mixed with unchanged red-herring rules so systems cannot succeed by blindly inverting every rule. AlienCode is a compact programming language with 31 discovery targets, 8 red herrings, and 70 held-out tasks (69 program-synthesis tasks and 1 output-prediction task spanning base, nested composition, ceiling, and rule-coverage families). Familiar-looking operators carry altered semantics: integer literals are silently XOR-ed with 27 (`EMIT(100)` prints `127`), `SHATTER` performs multiplication, `PLUCK` indexes from 1 despite the manual claiming 0, and no primitive implements addition, forcing synthesis from other operations. Submitted programs must pass all 5 private legal inputs on the interpreter.

AlienLogic is a Fitch-style first-order natural-deduction system with 24 discovery targets (patched inference rules) and 70 held-out tasks. It uses non-contiguous opaque rule IDs and side conditions—including duplicate-premise and use-once guards—to prevent trivial premise restatement from discharging assumptions. A subset of tasks are designated unprovable within declared formula, line, indentation, and node bounds, earning credit only when the system explicitly declines to prove them; provable theorems are verified by a deterministic proof checker. Before $M_0$, AlienCode supplies 10 fixed worked examples across five bands (apply, interact, scope, engineer, algorithm) and AlienLogic supplies 8 accepted proofs, establishing basic syntax fluency on identical initial evidence with zero tool calls charged.

**2. Multi-Round Tool Probing & Isolated Evaluation: budgeted online interaction without test-set leakage**

Exploration maintains one continuous structured API conversation (preserving tool-call IDs and reasoning-state fields rather than flattening to plain text) across four rounds. At each step $t$, the policy generates a probe $x_t \sim \pi(\cdot \mid h_t)$ conditioned on history $h_t = (\mathcal{M}, \mathcal{D}, x_{<t}, f_{<t})$, and the sandbox returns exact deterministic feedback $f_t = \mathcal{E}(x_t)$ capped at 15 lines and 600 characters per call. Resource consumption is tracked as $\mathbf{B}_{r,t} = (C_{r,t}, P_{r,t}, T_{r,t})$ for cumulative tool calls, probe units, and exploration tokens: each round allows at most 12 tool calls (48 total). In AlienCode, one call packs at most 5 probe units (1 per top-level `EMIT` argument, 3 per `EMIT` inside a loop body; exceeding 5 rejects the call without executing), whereas AlienLogic submits one proof per call so $C = P$.

At $M_0$ and after each exploration round ($M_1 \dots M_4$), the system is tested in a **tool-disabled copy** of the conversation: it first states the rule set $S_t$ it believes holds, then answers every held-out task three times independently. Each evaluation copy is discarded immediately so held-out questions never enter the exploration history as additional evidence.

**3. Six Controlled Conditions: separating environment feedback, active experiment design, and rule use**

Final accuracy after multi-round interaction conflates extra deliberation, passive evidence exposure, active probe selection, and execution ability. ExplorationBench places six conditions inside the same protocol: direct answering ($d$, no turns after $M_0$), without-tool answering ($w$, matched model turns for hypothesis revision without environment feedback), fixed-probe exploration ($f$, one deterministic grammar-valid probe sequence shared by all systems with volume matched to mid-ranked Grok 4.6's Best@3 trajectory), hindsight exploration ($h$, live replay of the system's own Best@3 probes through the same tool-calling interface so feedback is identical while the system no longer chooses what to test), autonomous exploration ($a$, online probe selection), and open-book answering ($o$, supplying the complete ground-truth rule set either before exploration as $\text{O@}M_0$ or after four autonomous rounds as $\text{A4+O}$). Comparing $a$ against $h$ isolates the contribution of active experiment design, while comparing $M_4$ against $\text{O@}M_0$ and $\text{A4+O}$ distinguishes discovery bottlenecks from execution bottlenecks.

**4. Process-Disentangled Metrics & Full-Trajectory Scoring: evaluating single realized trajectories rather than synthetic unions**

For trajectory $r$ at milestone $t$, let $y^{(k)}_{r,\tau,t} \in \{0,1\}$ denote the verifier verdict on the $k$-th tool-disabled answer to task $\tau \in \mathcal{T}$ (missing or timed-out answers score 0). Held-out accuracy averages over three passes per task:

$$M_{r,t} = \frac{100}{|\mathcal{T}|}\sum_{\tau \in \mathcal{T}}\frac{1}{3}\sum_{k=1}^{3} y^{(k)}_{r,\tau,t}$$

The standard deviation $\sigma_{r,t}$ across the three per-pass scores quantifies answering noise at fixed knowledge, and retained gain is $G_r = M_{r,4} - M_{r,0}$. Each system runs $n=3$ independent trajectories per sandbox, with the headline metric defined as the highest endpoint of a single complete trajectory, $\operatorname{Best@}n = \max_r M_{r,4}$ (selecting $r^\star$), reported alongside $\operatorname{Mean@}n$, the worst trajectory, and all individual endpoints. Unlike pass@$n$, ExplorationBench prohibits assembling a synthetic trajectory by picking the best milestones or task successes across different runs. Auxiliary diagnostics—`RuleReport` (out of 31 rules) in AlienCode to partition covered vs. uncovered tasks, and `UnprovRec` (correct refusal rate on unprovable theorems) in AlienLogic—are tracked separately and excluded from $M_t$.

## Key Experimental Results

### Main Results
Ten frontier AI systems are evaluated at their highest available API reasoning setting over $n=3$ independent trajectories per sandbox (percentages, each a three-answer mean per task, ordered by $\text{Best@3 } M_4$ within each sandbox; the auxiliary column reports correctly stated rules `/31` at $M_4$ for AlienCode and unprovable-theorem refusal rate `%` for AlienLogic):

| Sandbox & System | Reasoning | $M_0$ | Best@3 $M_4 \uparrow$ | Mean@3 | Worst | $\text{O@}M_0$ | $\text{A4+O}$ | Aux. |
|---|---|---|---|---|---|---|---|---|
| **AlienCode** | | | | | | | | **Rules (/31)** |
| Claude Opus 5 | max | 3.8 | **89.0** | 73.5 | 49.0 | 85.2 | 92.9 | 27 |
| GPT-5.6 Sol | max | 11.0 | 88.1 | **79.5** | **73.8** | 69.5 | 91.9 | 28 |
| Gemini 3.8 Flash | high | 1.4 | 79.0 | 39.7 | 6.2 | 79.5 | 88.1 | 28 |
| Kimi K3 | max | 2.4 | 79.0 | 38.7 | 5.7 | 53.8 | 82.9 | 28 |
| Grok 4.6 | xhigh | 4.8 | 69.0 | 53.2 | 37.1 | 52.4 | 79.0 | 27 |
| Qwen3.8-Max | max | 2.4 | 65.7 | 64.0 | 61.4 | 42.4 | 69.5 | 23 |
| Hy4 preview | high | 0.5 | 63.3 | 30.2 | 1.4 | 28.6 | 66.2 | 26 |
| DeepSeek-V4.1-Flash | max | 1.4 | 59.5 | 46.3 | 23.3 | 40.5 | 68.6 | 25 |
| Seed2.1 Pro | high | 2.4 | 40.0 | 24.8 | 4.8 | 62.9 | 56.7 | 26 |
| DeepSeek-V4-Pro | max | 1.9 | 12.9 | 7.3 | 2.4 | 39.0 | 52.9 | 22 |
| **AlienLogic** | | | | | | | | **UnprovRec (%)** |
| Grok 4.6 | xhigh | 42.9 | **81.0** | 72.1 | 65.7 | 100.0 | 100.0 | 89.9 |
| Claude Opus 5 | max | 43.3 | 79.5 | **75.9** | 69.5 | 96.7 | 97.6 | 43.5 |
| Qwen3.8-Max | max | 45.2 | 77.6 | 74.3 | 71.9 | 99.5 | 95.7 | 58.0 |
| GPT-5.6 Sol | max | 51.0 | 76.7 | 75.1 | **72.4** | 95.7 | 97.6 | 47.8 |
| Hy4 preview | high | 35.2 | 76.2 | 69.2 | 61.4 | 98.6 | 96.7 | 59.4 |
| DeepSeek-V4-Pro | max | 33.8 | 75.2 | 66.3 | 61.4 | 97.6 | 95.2 | 59.4 |
| Kimi K3 | max | 45.2 | 74.3 | 69.4 | 61.4 | 98.1 | 99.0 | 65.2 |
| DeepSeek-V4.1-Flash | max | 51.4 | 73.8 | 60.6 | 52.9 | 98.1 | 95.2 | 44.9 |
| Seed2.1 Pro | high | 37.6 | 69.0 | 59.8 | 53.3 | 96.2 | 95.7 | 52.2 |
| Gemini 3.8 Flash | high | 45.7 | 59.5 | 59.0 | 58.6 | 100.0 | 100.0 | 52.2 |

### Ablation Study
The table below summarizes the controlled conditions (RQ1/RQ2) and diagnostic process statistics across all ten systems (one trajectory per system for each control condition; budget figures from Best@3 trajectories):

| Condition / Diagnostic | AlienCode | AlienLogic | Key Takeaway |
|---|---|---|---|
| Pre-exploration baseline ($M_0$) | All trajectories $\le 15.7\%$ | $33.8\%\text{--}51.9\%$ | AlienCode blocks recall cleanly; AlienLogic retains parts of standard deduction |
| Without-tool turns ($w$) | $0.5\%\text{--}11.0\%$ | $-14.3$ to $+13.3$ pts vs. $d$ | Extra deliberation cannot replace environment feedback (hurts 3 systems in AlienLogic) |
| Fixed-probe exploration ($f$) | Median $5.7\%$ | $22.1$ pts below $h$ (median) | Model-independent template probes rarely uncover key hidden rules |
| Hindsight replay ($h$) | Median $41.2\%$ | $0.2$ pts difference vs. $a$ (median) | Identical deterministic evidence still hurts 9/10 systems in AlienCode without self-directed probing |
| Autonomous exploration ($a$, Best@3) | Median $67.4\%$ (peak $89.0\%$) | $59.5\%\text{--}81.0\%$ | Beats $h$ by $17.4$ pts median in AlienCode; cross-sandbox Spearman rank correlation is only $0.35$ |
| Open-book ($\text{O@}M_0$ vs. $\text{A4+O}$) | $\text{A4+O} > \text{O@}M_0$ in 26/30 runs ($+14.5$ pts median) | $\text{O@}M_0$ hits $96\text{--}100\%$; $\text{A4+O}-\text{O@}M_0$ median $-0.2$ pts | AlienCode is execution-limited (probing gives practice); AlienLogic is discovery-limited |
| Rule coverage vs. solving | Covered tasks solved only $73.4\%$ (647 pairs); uncovered/wrong still solved $34.6\%$ | — | Rule reports are a lossy readout; in 26/30 runs dropped rules still see accuracy rise ($11.4\% \to 16.9\%$) |
| Trajectory spread vs. answering noise | Spread up to $73.3$ pts; answering SD $\le 4.7$ pts | Spread up to $20.9$ pts; answering SD $\le 2.9$ pts | Nearly all runs use $45\text{--}48/48$ calls, yet exploration tokens span $>30\times$ ($0.34\text{M}\text{--}11.59\text{M}$) |

### Key Findings
- **Active experiment design matters strongly in programming, but exploration skill barely transfers across domains**: Replaying a system's own Best@3 AlienCode probes under hindsight ($h$) delivers identical deterministic outputs yet lowers accuracy for 9 of 10 systems by a median of 17.4 points (only Gemini 3.8 Flash improves, 86.7% vs. 79.0%). By contrast, autonomous and hindsight exploration tie in AlienLogic (0.2-point median gap), where which proofs are tried matters more than who chose them. Rankings across the two sandboxes correlate weakly (Spearman 0.35): Grok 4.6 ranks 5th in AlienCode but 1st in AlienLogic, while Gemini 3.8 Flash ties for 3rd in AlienCode and finishes last in AlienLogic.
- **Discovering a rule and applying it come apart, with keystone rules driving sudden jumps**: Two positional rules in AlienCode—R14 (`PLUCK` index shift) and R15 (`CARVE` slice shift)—enter 51 of 70 tasks. Out of 13 milestone jumps of at least 30 points, 12 coincide with newly stating R15 correctly and 11 with R14 ($r=0.85$ between $M_4$ rule count and accuracy). Yet tasks whose required rules are all stated correctly are still solved only 73.4% of the time. Conversely, 7 of 10 systems beat $\text{O@}M_0$ via autonomous exploration in AlienCode (e.g., GPT-5.6 Sol reaches 88.1% vs. 69.5%), showing that active probing supplies in-context practice rather than mere rule text.
- **Exploration is highly unreliable and can regress**: Every AlienCode run spends 45–48 of its 48 tool calls, yet trajectories of the same model under the same budget diverge by up to 73.3 points (e.g., Kimi K3 spans 5.7%–79.0%; Gemini 3.8 Flash spans 6.2%–79.0%), dwarfing answering noise ($\le 4.7$). Aggregation choices therefore reshuffle rankings: under Mean@3 on AlienCode, Qwen3.8-Max rises from 6th to 3rd while Kimi K3 drops from tied 3rd to 7th. Moreover, the largest single round accounts for 47%–92% of retained gain, and 6 of 30 AlienCode trajectories (plus 1 of 30 in AlienLogic) end at least 3 points below an earlier milestone.

## Highlights & Insights
- **Hindsight replay ($h$) and post-exploration open-book ($\text{A4+O}$) are unusually sharp controls**: Rather than merely comparing tool use against no tool use, live replay of a system's own winning probes isolates the value of choosing experiments under identical evidence, while $\text{O@}M_0$ vs. $\text{A4+O}$ uncovers the practice effect of exploration in AlienCode.
- **Full-trajectory scoring ($\operatorname{Best@}n$ with full spread) exposes real reliability gaps**: Refusing to stitch best answers across trajectories—and plotting trajectory spread directly against per-question answering noise—makes clear that frontier models already possess high exploration ceilings but fragile reliability.
- **Reusable benchmark blueprint**: Any domain whose altered rules can be compiled into a deterministic interpreter or formal verifier (such as synthetic reaction networks, custom protocol simulators, or perturbed query languages) can adopt the exact flawed-manual + shared-$M_0$ + discarded tool-disabled milestone protocol.

## Limitations & Future Work
- **Author-acknowledged boundaries**: To guarantee exact verification, both sandboxes are deterministic, noiseless, reversible, and limited to four rounds—far simpler than real scientific discovery with noisy observations, irreversible experimental costs, open-ended hypothesis spaces, and long horizons. Running three trajectories per system and three answers per task exposes variance but cannot estimate either distribution tightly.
- **Additional methodological caveats**: In AlienCode, 69 of 70 tasks are synthesis problems and 51 depend on the two keystone positional rules (R14/R15), creating sharp all-or-nothing phase transitions that amplify trajectory spread. Meanwhile, AlienLogic starts at 33.8%–51.4% at $M_0$ and clusters 8 of 10 systems between 73.8% and 81.0%, offering less headroom and separation than AlienCode.
- **Concrete next steps**: Introducing stochastic observation noise and heterogeneous probe costs would move closer to real experimental design, while training or prompting methods targeting trajectory stability—such as hypothesis-tracking scaffolds, test-time trajectory selection, or exploration-focused RL—are needed to close the 73-point variance gap and prevent late-round regressions.

## Related Work & Insights
- **vs CL-bench / Many-shot ICL**: Those benchmarks place novel rules directly in the prompt to measure passive context learning; ExplorationBench requires active probe selection from a flawed manual and demonstrates that self-directed probing can even outperform reading the complete rule set up front ($\text{O@}M_0$) on AlienCode.
- **vs DiscoveryWorld / NewtonBench / SciLaws-Bench**: Prior interactive discovery benchmarks use fictional or counterfactual worlds to block memorization but grade world states or recovered laws directly; ExplorationBench adds a closed-book transfer phase over 70 unseen tasks after tools are disabled, exposing the 26.6% execution gap on correctly stated rules.
- **vs SWE-bench / WebArena / $\tau$-bench**: Both lines rely on executable verifiers instead of LLM judges, but real-world software and web benchmarks operate on familiar pre-trained ecosystems; ExplorationBench strips away prior familiarity via alien semantics at the cost of synthetic environment complexity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pairs prior-conflicting executable sandboxes with isolated closed-book transfer and sharp hindsight/open-book controls to pin down active exploration cleanly.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 10 frontier systems across two complementary sandboxes, six control conditions, and full budget/variance diagnostics, with only the small $n=3$ trajectory sample as a minor constraint.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem formulation, high-signal figures, disciplined RQ1–RQ3 structure, and candid discussion of synthetic boundaries.
- Value: ⭐⭐⭐⭐⭐ Establishes a contamination-resistant, objectively graded testbed and diagnostic protocol for studying and improving autonomous AI exploration.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Measuring Combinatorial Creativity in LLMs](measuring_combinatorial_creativity_in_llms.md)
- [\[ICLR 2027\] Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification](measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver.md)
- [\[ICLR 2027\] CivWorldBench: Evaluating Language World Models in Structured Multi-Agent Sandbox Worlds](civworldbench_evaluating_language_world_models_in_structured_multi-agent_sandbox.md)
- [\[ICLR 2027\] EurekaBench: Measuring Agentic Ability to Discover New Scientific Insights](eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights.md)
- [\[ICLR 2027\] EUDAIMONIA: Evaluating Undesirable Dynamics in AI](eudaimonia_evaluating_undesirable_dynamics_in_ai.md)

</div>

<!-- RELATED:END -->

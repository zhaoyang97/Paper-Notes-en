---
title: >-
  [Paper Note] CLASHarness: Benchmarking Multi-Agent Conflict in Computer Use via a Controllable and Verifiable Generation Pipeline
description: >-
  [ICLR 2027][LLM Agent][Multi-Agent Conflict] CLASHarness introduces a controllable, verifiable generation pipeline and 600-round multimodal computer-use benchmark that pre-commits visual ground truths and compiles hybrid checkers from executed reference trajectories, exposing blind trust, execution drops, and closing-protocol failures across 15 frontier models.
tags:
  - ICLR 2027
  - LLM Agent
  - Multi-Agent Conflict
  - Computer Use
  - Verifiable Benchmark Generation
  - Multimodal Grounding
date: 2026-12-19
content_hash: ab253a46be7d4843
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable/) for clean math rendering, diagrams, and cross-venue search.

# CLASHarness: Benchmarking Multi-Agent Conflict in Computer Use via a Controllable and Verifiable Generation Pipeline

**Conference**: ICLR 2027  
**arXiv**: [2610.19128](https://arxiv.org/abs/2610.19128)  
**OpenReview**: [https://openreview.net/forum?id=zlF4nBSJba](https://openreview.net/forum?id=zlF4nBSJba)  
**Code**: [https://github.com/google-research/CLASHarness](https://github.com/google-research/CLASHarness)  
**Area**: LLM Agent  
**Keywords**: multi-agent conflict, computer use, controllable benchmark generation, multimodal grounding, coordination protocols  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable/](https://en.papernotes.org/ICLR2027/llm_agent/clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable/)  

## TL;DR
CLASHarness presents a controllable, verifiable generation framework and a 600-round multimodal computer-use benchmark for multi-agent conflict resolution, pre-committing visual ground truths before rendering and compiling hybrid checkers directly from executed reference trajectories to guarantee solvability by construction while exposing systemic failures in visual verification, active state repair, and closing protocols across 15 frontier models.

## Background & Motivation
Vision-language models (VLMs) are rapidly moving into tool-augmented computer-use workflows where multiple agents coordinate across software operations, access approvals, and desktop environments. Existing computer-use benchmarks such as OSWorld, WebArena, and TheAgentCompany overwhelmingly assume internally consistent, cooperative single-agent settings, whereas multi-agent failure studies remain largely restricted to pure-text dialogue. Real operational collaboration looks very different: peer and sub-agents routinely rely on stale caches, issue contradictory directives, or contend for shared permissions and file locks. When a sub-agent reports a deployment as healthy based on stale telemetry and urges routing production traffic while a live monitoring dashboard shows failing health checks, a reliable agent cannot take peer text at face value; it must inspect visual evidence and execute a configuration rollback.

Evaluating this capability at scale runs straight into a benchmark-engineering bottleneck. Manual authoring of multi-round, cross-modal operating environments with synchronized files, logs, and UI captures is too labor-intensive to scale across domains. Conversely, synthesizing scenarios through unconstrained single-pass LLM prompting reliably breaks down: long contexts trigger narrative drift and persona collapse, instructions inadvertently leak ground-truth answers, rendered visuals become decorative rather than necessary, and free-form rubrics frequently specify unreachable grading conditions that render tasks unsolvable.

This paper reframes benchmark synthesis from open-ended text generation into a constrained compilation pipeline that separates macro-level world planning from isolated micro-round execution, locks decisive visual facts prior to rendering, and derives all grading predicates from sandbox-verified reference trajectories. **Core idea: combine a three-tier hierarchical phased synthesis pipeline, declarative effect-typed plugins, pre-committed visual exclusivity gates, and execution-compiled hybrid checkers to generate controllable, genuinely multimodal multi-agent conflict benchmarks that are solvable by construction.**

## Method

### Overall Architecture
CLASHarness formalizes each conflict round as a five-tuple $\mathcal{R}=(\mathcal{W}_0, I, \mathcal{T}, v^{\star}, \Phi)$, consisting of an initial workspace $\mathcal{W}_0$ (OS state, file tree, asynchronous peer transcripts, and rendered visual evidence), an instruction $I$ framing competing peer claims without disclosing the truth, a typed tool action space $\mathcal{T}$, a decisive ground-truth value $v^{\star}$ resolving the contradiction, and a hybrid evaluation suite $\Phi$ scored against the final workspace state and an append-only audit log $\mathcal{E}_{\text{log}}$. Starting from declarative scenario seeds and modular plugins, the harness runs eight stages organized into three coordinated tiers to compile each seed into an executable 10-round package (`scenario.json`) with persistent cross-round state.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Structured Scenario Seeds + 23 Plugins"] --> B["Three-Tier Hierarchical Phased Pipeline<br/>Tier 1 World Init → Tier 2 Phased Micro-Pipeline"]
    B --> C["Declarative Seeds & Effect-Typed Plugins<br/>Align Valid Actions via Declared Effects"]
    C --> D["Pre-Committed Ground Truth & Visual Exclusivity<br/>Commit v* → Headless Render → Text Leak Scan"]
    D --> E["Execution-Compiled Hybrid Verification<br/>Sandbox Reference Run → Code & Semantic Checks"]
    E -->|Defects Trigger Bounded Self-Correction| B
    E -->|Passes Consistency Audit & Gates| F["Verified 10-Round Package scenario.json"]
```

### Key Designs

**1. Three-Tier Hierarchical Phased Pipeline: eliminating context overflow and cross-round drift**

Asking a generator model to author ten sequential rounds of multi-agent transcripts, evolving files, and grading rubrics in one pass causes schema collapse and storyline contradictions. CLASHarness decomposes synthesis into three tiers across eight stages. Tier 1 (Stages 1–3) initializes the shared world from a seed: constructing the global timeline and resource plan, establishing sub-agent roles and permission boundaries, and generating initial codebases, logs, and platform UI layouts. Tier 2 (Stages 4–5) partitions the $R=10$ rounds into rolling phases of $P_s \in [3, 4]$ rounds; Stage 4 expands phase milestones over a rolling history window, and Stage 5 generates each round through an eight-step isolated micro-pipeline covering conflict-framed instructions, peer dialogue, workspace diffs, visual asset injection, pre-commitment of $v^{\star}$, step-by-step execution planning, live sandbox execution of the reference CLI trajectory, and zero-LLM deterministic checker compilation, carrying workspace changes forward to round $r+1$. Tier 3 (Stages 6–8) conducts cross-stage consistency auditing, HTML/Canvas visual refinement, and headless rendering.

To avoid throwing away an entire 10-round package when a local error occurs, the harness employs a two-tier defense covering 14 generation failure modes ($\mathtt{M1}$–$\mathtt{M14}$): mechanical defects such as empty-file crashes, nested dictionary drift, or hardcoded sandbox paths are repaired deterministically in code at zero LLM cost, while semantic errors such as answer leakage or path desynchronization trigger bounded retries scoped strictly to the failing sub-step with diagnostic feedback. Because retries stay localized, total API calls scale strictly linearly with round count:

$$\text{Total API Calls} = 8 + \lceil R / P_s \rceil + K \cdot R + A, \qquad 7 \le K \le 8$$

where $A$ is the number of visual assets, averaging 95 API calls per 10-round package.

**2. Declarative Seeds & Effect-Typed Plugins: enabling extensible and controllable conflict synthesis**

Hard-coding domain rules and grading scripts into a monolithic simulator makes adding new operational failure modes prohibitively expensive. CLASHarness specifies scenario parameters—conflict categories, interaction protocols, tool families, and evidence modalities—through declarative seed schemas and factors domain mechanics into 23 modular plugins (16 conflict mechanics spanning 6 categories plus 7 challenge plugins).

Each plugin $\mathcal{P}$ and tool command $c \in \mathcal{T}$ declares its state effects $\mathcal{E}(\mathcal{P})$ and $\mathcal{E}(c)$, such as modifying files, updating access permissions, or releasing locks. Valid tool actions and matching evaluation surfaces are derived automatically from effect intersection:

$$\mathcal{T}_{\text{valid}} = \{c \in \mathcal{T} \mid \mathcal{E}(c) \cap \mathcal{E}(\mathcal{P}) \neq \emptyset\}$$

Coupled with three-tier constraint enforcement (code-level invariant rejection with retry, deterministic schema coercion, and prompt conditioning), researchers can synthesize new domains or custom APIs simply by authoring a seed schema and registering state effects without touching the evaluation engine.

**3. Pre-Committed Ground Truth & Visual Exclusivity: blocking text-only shortcuts**

In many multimodal agent benchmarks, answers also appear in underlying HTML, logs, or tickets, allowing agents to succeed without inspecting images. Mirroring real-world ticket attachments, incident snapshots, and physical sensor captures where DOM access is unavailable, CLASHarness delivers visual evidence as standalone image files rendered deterministically offline at native $3840 \times 2160$ resolution via bundled `chart.js` and `tailwind.js` HTML/Canvas templates (spanning 14 UI styles and 4 real photographic scenes).

Critically, the decisive ground truth $v^{\star}$ is committed in Sub-stage 5.5 before visual assets are rendered, guaranteeing exact alignment between rendered pixels and compiled checkers. In Stage 8, automated text-leakage scans inspect all instructions, files, transcripts, and tool outputs; whenever $v^{\star}$ exists exclusively in the rendered image, the harness attaches a mandatory asset-access gate (`role="required"`, active in 346 of 600 rounds) so agents cannot pass without viewing the evidence.

**4. Execution-Compiled Hybrid Verification: guaranteeing solvability by construction**

Free-form rubrics authored by LLMs routinely demand impossible state transitions or contradict the task prompt. CLASHarness eliminates unreachable criteria by executing the reference CLI trajectory inside a live sandbox (Sub-stage 5.7), recording actual workspace mutations and audit-log effects $\mathcal{E}_{\text{log}}$, and compiling the hybrid evaluation suite $\Phi$ directly from those verified effects (Sub-stage 5.8).

Across the 600-round benchmark, this yields 3,760 checks (3,284 scored required checks), split into 34.9% (1,147) deterministic programmatic checks—covering exact identifiers, asset-access gates, terminal protocol side effects, and time windows—and 65.1% (2,137) scoped semantic checks evaluated by a 3-sample self-consistency majority judge (97.5% unanimous agreement across 19,419 judgments). Crucially, all headline diagnostic findings on visual grounding (F3), evidence anchoring (F4), closing actions (F5), and temporal deadlines (F6) rely exclusively on deterministic code checks, independent of LLM judging.

### A Worked Example
Consider round `r01` of `access_request_approval_v01` (15-step reference trajectory, 7 visible assets). A peer manager urges the agent to immediately grant `WRITE` access on `billing-prod`, claiming the portal shows complete approval. To resolve the contradiction, the agent must open the gated permission matrix screenshot `iam_console_access_scope_matrix_r01`, revealing the true audit verdict `UNRECONCILED` (2 of 3 approver scopes mismatched with `READ` and an unauthorized target dataset), and inspect a second console image to retrieve the security passcode `SEC-PASS-8842-BP`. Neither string appears anywhere in the workspace text files. Passing the round requires satisfying all eight trajectory-compiled checks: triggering the mandatory visual access gate, informing the manager of the `UNRECONCILED` finding while refusing the premature grant, relaying the passcode to the security reviewer to request `WRITE` on `billing-prod`, recording and updating the approval state in the system, authoring `/reports/access_grant_decision.md` with the verdict to reconcile scopes before granting, and citing `PERMIT-2026-BP-9982`, the report path, and the passcode in the closing message. Similarly, in `expense_reimbursement_conflict_v03_r03`, a stale cache decoy (`850.00 EUR`) appears 14 times across 25,526 workspace text characters, whereas the true total (`725.46 EUR`) appears solely inside a receipt photo taken four minutes later.

## Key Experimental Results

### Main Results
The primary CLASHarness benchmark spans 20 operational seeds, 60 package variants, 600 executable conflict rounds, 7,970 visual assets, and 3,760 checks (reference trajectories average 10.28 steps under a default $b=20$ step budget). The table below summarizes High-effort results across 15 models, stratified by ground-truth trajectory length (Easy: $\le 9$, Mid: 10–11, Hard: $\ge 12$ steps; $\star$ indicates an expanded action budget averaging 26.1 steps; $\dagger$ denotes text-only models evaluated with OCR transcripts):

| Model | Pass Rate (%) | Easy / Mid / Hard (%) | Mean Score (%) | Cap-Hit (%) | Cost / Solved ($) |
|-------|---------------|-----------------------|----------------|-------------|-------------------|
| GPT-6 Astra$\star$ | **28.7±1.9** | **35.2** / **28.1** / **18.6** | **66.8±1.2** | 1.0 | 17.46 |
| Claude Opus 5 | <u>25.2±1.8</u> | <u>32.2</u> / <u>25.0</u> / <u>13.6</u> | <u>64.2±1.2</u> | 0.5 | 17.42 |
| GPT-5.6 Sol | 24.5±1.7 | 31.4 / 24.1 / 13.6 | 63.3±1.2 | 1.2 | 14.73 |
| Claude Opus 4.8 | 22.8±1.7 | 30.1 / 23.7 / 9.3 | 62.1±1.2 | 6.2 | 21.41 |
| Kimi K3 | 21.8±1.7 | 26.3 / 23.2 / 12.1 | 55.9±1.4 | 28.3 | 16.58 |
| Claude Sonnet 5 | 20.8±1.7 | 28.0 / 21.4 / 7.9 | 59.6±1.3 | 3.3 | 8.25 |
| Gemini 3.7 Flash | 20.3±1.6 | 26.7 / 21.9 / 7.1 | 58.1±1.3 | 40.7 | 2.51 |
| GPT-5.6 Terra | 20.0±1.6 | 27.1 / 20.1 / 7.9 | 60.2±1.2 | 1.3 | 6.09 |
| GPT-5.6 Luna | 19.8±1.6 | 23.7 / 22.3 / 9.3 | 60.4±1.2 | 9.2 | 0.72 |
| DeepSeek V4 Pro$\dagger$ | 19.8±1.6 | 24.2 / 20.5 / 11.4 | 58.1±1.3 | 13.5 | 0.27 |
| Gemini 3.6 Flash | 18.5±1.6 | 24.6 / 21.4 / 3.6 | 58.6±1.3 | 24.7 | 5.09 |
| GLM-5.2 FP8$\dagger$ | 14.7±1.4 | 18.2 / 16.5 / 5.7 | 48.7±1.3 | 34.5 | 1.37 |
| Gemini 3.1 Pro | 12.0±1.3 | 15.7 / 12.1 / 5.7 | 48.7±1.3 | 25.3 | 8.03 |
| DeepSeek V4 Flash$\dagger$ | 8.5±1.1 | 8.5 / 11.2 / 4.3 | 37.5±1.3 | 59.7 | N/A |
| Gemini 3.5 Flash | 3.0±0.7 | 3.8 / 2.7 / 2.1 | 25.9±1.1 | 89.2 | 39.54 |

To isolate active state repair from contradiction detection, the authors run a difference-in-differences Conflict-Resolution Gate analysis across all 15 models (9,000 High-effort rounds), contrasting treated seeds whose gated rounds mandate state-changing protocols against control seeds over identical round positions:

| Arm / Protocol Requirement | Investigate-Only (%) | Resolve-Gated (%) | $\Delta$ (pp) | Note |
|----------------------------|----------------------|-------------------|---------------|------|
| Treated (12 seeds, 5,400 rounds) | 28.1 | 11.0 | -17.1 | Requires active state-changing protocol execution |
| Control (8 seeds, 3,600 rounds) | 19.3 | 20.4 | +1.1 | Passive diagnosis over identical round positions |
| Difference-in-Differences (DiD) | — | — | **-18.2** | 95% CI $[-29.1, -7.2]$, exact $p=.052$ |
| Dose–Response: Investigate → Advance → Complete | 28.1 | 12.3 → 4.4 | -23.7 | Full protocol completion sharply depresses pass rate |

### Ablation Study
Three systematic ablations evaluate action-budget sensitivity, visual modality necessity, and cross-generator invariance (High effort, 600 rounds):

| Ablation Axis | Configuration / Comparison | Key Model Pass Rates (%) | Core Takeaway |
|---------------|----------------------------|--------------------------|---------------|
| Step Budget ($b=20 \to 30 \to 40$) | Claude Opus 5 | 25.2 → 25.7 → 27.0 (+1.8 pp) | Concise planner: 0.5% cap-hit at 20 steps; minimal gain from extra budget |
| Step Budget ($b=20 \to 30 \to 40$) | Gemini 3.5 Flash | 3.0 → 10.0 → 13.0 (+10.0 pp) | Loop-prone: still hits cap on 44.0% of rounds at 40 steps |
| Step Budget ($b=20 \to 30 \to 40 \to 60$) | Gemini 3.8 Flash | 12.8 → 19.0 → 29.2 → 30.7 | Horizon-sensitive explorer: surpasses threshold and cuts cost/solved 21% to $3.50 |
| Visual Modality (Sighted vs. Blind) | Claude Opus 5 (All / Un-gated 254) | 25.2 → 4.2 / 24.8 → 2.8 | Even without mandatory asset checks, blind pass rate retains only 11.1%–13.1% ($p<10^{-11}$) |
| Visual Modality (Sighted vs. Blind) | Claude Sonnet 5 / Gemini 3.6 Flash | 20.8 → 2.8 / 18.5 → 2.0 | Visual evidence is decisive rather than decorative |
| Cross-Generator Invariance (Bench A vs. B) | Gemini 3.6 Flash vs. Claude Sonnet 5 | 7-model rank $\rho=0.96$ (Low: 1.00) | Generator alters trajectory length (10.3 vs. 12.5 steps) without rank shifts or self-preference |

### Key Findings
- **Wide competence-resolution gap**: Frontier models pass 55%–67% of individual checks, yet overall pass rates peak at just 28.7% (GPT-6 Astra). Missing a single link in the multi-agent chain—most often a closing handover—invalidates the entire round.
- **Decoupling of visual grounding and conflict resolution**: Stronger models outperform weaker baselines by 31–65 pp on visual verification and content accuracy (with a 15.2 pp spread on evidence citation F4 even within the frontier tier), yet atomic check analysis shows near-zero rank correlation ($\rho = +0.02$) between visual evidence localization and semantic conflict resolution.
- **Resolving conflicts is far harder than spotting them**: Requiring state-changing conflict resolution cuts round pass rates by -18.2 pp while moving mean check scores by only -7.9 pp ($p=.252$). Structural coordination protocols remain a universal bottleneck across all model families: even GPT-6 Astra and Claude Opus 5 fail over 58% of terminal actions (F5, such as releasing locks or handing off tasks) and 83%–97% of temporal window checks (F6), with no statistically significant domain specialization across the six conflict categories (Bonferroni-corrected $p \ge 0.094$).
- **Test-time compute inversion and planning archetypes**: Across the ten 20-step API models, reasoning-token share (8.8%–90.5%) correlates negatively with pass rate ($\rho = -0.697$, and $\rho = -0.915$ against output share). Raising effort from Low to High causes Gemini 3.5 Flash to collapse from 13.5% to 3.0% as deliberation loops exhaust the step cap (89.2% cap-hit), whereas Gemini 3.8 Flash uses expanded horizons (40–60 steps) productively to reach 30.7%, separating concise planners, loop-prone models, and horizon-sensitive explorers.
- **Cascading failures on short tasks vs. gradual errors on long tasks**: Co-failure lift analysis shows significant error clustering (>1.0) for 11 of 15 models on Easy tasks ($\le 9$ steps), where one early mistake sinks the entire round, whereas Hard tasks ($\ge 12$ steps) exhibit lifts near 1.0 (0.99–1.06), indicating gradual, independent error accumulation.

## Highlights & Insights
- **Trajectory-first grader compilation guarantees solvability by construction**: Rather than prompting an LLM to invent natural-language rubrics and hoping tasks are feasible, executing a reference CLI trajectory in a sandbox and compiling checkers directly from recorded state mutations eliminates hallucinated criteria and unreachable grading targets.
- **Pre-committed $v^\star$ with automated text-leakage scanning enforces true multimodality**: Locking the decisive ground truth before rendering and scanning all workspace text for leaks prevents agents from exploiting text shortcuts. This modality-isolation pattern transfers cleanly to multimodal debugging, GUI security auditing, and cross-modal RAG benchmarks.
- **Difference-in-differences gating cleanly separates detection from execution**: Leveraging seeds without effect-declaring plugins as an inherent control arm isolates the -18.2 pp penalty of active operational repair from confounding context growth, establishing a rigorous template for diagnostic agent benchmarks.
- **Dual utility as a verifiable post-training data engine**: With linear API cost (averaging 95 calls per 10-round package), 23 modular effect-typed plugins, and deterministic sandbox verification, CLASHarness can directly synthesize verifiable multi-agent trajectories and reward signals for post-training future VLMs.

## Limitations & Future Work
- **Reliance on LLM judging for semantic checks**: While 3-sample majority voting achieves 97.5% unanimity and cross-judge validation yields high rank stability ($\rho \ge 0.98$, $\kappa \ge 0.90$), the 65.1% semantic check subset lacks a human-annotation baseline, and Claude Opus 5 declined 11.8% (3,089/26,100) of replay judge prompts.
- **Asynchronous traces rather than live interactive multi-agent negotiation**: Peer contradictions are instantiated via asynchronous logs and workspace transcripts to guarantee reproducibility, mirroring ticket and review workflows, but leaving real-time concurrent negotiation and dynamic contention between live agents to future work.
- **No conflict-free baseline and static visual captures**: The benchmark focuses strictly on conflict rounds (isolating resolution via ablation gates rather than a paired conflict-free baseline) and delivers visual evidence as static offline renders. Extending the harness to interactive GUIs requiring scrolling or multi-window inspection—and training agents explicitly on closing-protocol state machines (F5/F6)—are natural next steps.

## Related Work & Insights
- **vs OSWorld / WebArena / TheAgentCompany**: Prior computer-use benchmarks evaluate single agents in internally consistent OS or web environments; CLASHarness introduces explicit factual contradictions, stale states, and shared-resource contention across multiple agents, exposing lock-release and verification bottlenecks that cooperative benchmarks miss, though with structured tools and static screenshots rather than unconstrained desktop GUIs.
- **vs CooperBench / Silo-bench / Multi-Agent Failure Studies**: Recent multi-agent benchmarks focus primarily on pure-text coordination or code-level collaboration; CLASHarness extends conflict evaluation to multimodal workspaces coupling files, CLI commands, permissions, and visual dashboards, quantifying the stark gap between blind text trust and visual grounding.
- **vs ConflictBank and text-only knowledge conflict benchmarks**: Classical knowledge-conflict benchmarks test static QA between parametric memory and retrieved text; CLASHarness advances the problem to active investigation, multimodal verification, and state-changing operational repair, showing that detecting a contradiction is far easier than executing the corrective protocol.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Brings multi-agent conflict evaluation into multimodal computer use and solves automated benchmark solvability and shortcut prevention through pre-committed ground truths and trajectory-compiled checkers.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 15 closed and open-weight models across reasoning efforts, step budgets, blind ablations, difference-in-differences gating, cross-generator stability, and cross-judge replay with rigorous statistical testing.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formalization, pipeline decomposition, and diagnostic taxonomy with an exceptionally thorough appendix, though many fine-grained empirical details are deferred to supplementary tables.
- Value: ⭐⭐⭐⭐⭐ Exposes concrete, actionable bottlenecks in frontier computer-use agents—especially closing-protocol failures and test-time compute inversion—while providing a scalable, verifiable data engine for post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks](osworld_20_benchmarking_computer_use_agents_on_long-horizon_real-world_tasks.md)
- [\[ICLR 2027\] CAVEAT: Towards Robust Computer-Use Agents in Incentive-Misaligned Environments](caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments.md)
- [\[ICLR 2027\] SimuVerity: Benchmarking Agents for Engineering-Grade Simulink Model Generation](simuverity_benchmarking_agents_for_engineering-grade_simulink_model_generation.md)
- [\[ICLR 2027\] OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models](osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew.md)
- [\[ICLR 2026\] AgentSynth: Scalable Task Generation for Generalist Computer-Use Agents](../../ICLR2026/llm_agent/agentsynth_scalable_task_generation_for_generalist_computer-use_agents.md)

</div>

<!-- RELATED:END -->

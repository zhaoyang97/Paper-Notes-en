---
title: >-
  [Paper Note] AgentBaton: Efficient Model Collaboration in Agentic Tasks
description: >-
  [ICLR 2027][LLM Agent][Model Handoff] AgentBaton trains a lightweight 2B online detector for one-time capable-to-efficient model handoffs in long-horizon agentic tasks, cutting API costs by 65.9% on average while preserving or improving accuracy by up to 8.8 percentage points.
tags:
  - ICLR 2027
  - LLM Agent
  - Model Collaboration
  - Agent Handoff
  - Cost-Efficient Inference
date: 2026-12-19
content_hash: cb788806314c6053
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/agentbaton_efficient_model_collaboration_in_agentic_tasks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/agentbaton_efficient_model_collaboration_in_agentic_tasks/) for clean math rendering, diagrams, and cross-venue search.

# AgentBaton: Efficient Model Collaboration in Agentic Tasks

**Conference**: ICLR 2027  
**arXiv**: [2610.35959](https://arxiv.org/abs/2610.35959)  
**OpenReview**: [https://openreview.net/forum?id=ka5dWKsjwi](https://openreview.net/forum?id=ka5dWKsjwi)  
**Area**: LLM Agent  
**Keywords**: Model Collaboration, Agent Handoff, Cost-Efficient Inference, Online Detector, Pareto Frontier  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/agentbaton_efficient_model_collaboration_in_agentic_tasks/](https://en.papernotes.org/ICLR2027/llm_agent/agentbaton_efficient_model_collaboration_in_agentic_tasks/)  

## TL;DR
This paper systematically studies handoff direction and context transfer for one-time model collaboration in long-horizon agentic tasks, and introduces AgentBaton, a lightweight 2B online detector for capable-to-efficient handoffs that reduces API costs by 65.9% on average across 11 model pairs on DeepSWE v1.1 and Terminal-Bench 2.1 while largely preserving accuracy or improving it by up to 8.8 percentage points.

## Background & Motivation
Long-horizon agentic tasks—such as repository-level software engineering and terminal system administration—require language agents to interact with an environment over many turns, invoking tools, observing feedback, and revising actions. Reliable state-of-the-art performance still depends on expensive cloud frontier models (e.g., Claude Opus 5, GPT-5.6 Sol, Kimi K3), whose repeated multi-turn invocations accumulate steep API costs. Meanwhile, efficient alternatives—including lower-tier cloud models like GPT-5.6 Luna and locally deployable open-weight models like Qwen 3.8 27B—cost far less (or zero API cost locally) but lag behind in standalone accuracy on hard long-horizon workflows. Prior heterogeneous-model work has largely focused on request-level routing and cascades (e.g., FrugalGPT, RouteLLM, RouterDC), assigning an entire task based only on its initial query, which fails when agent actions dynamically alter the workspace and shift capability requirements mid-trajectory.

Collaborating across capable and efficient models within a single agent trajectory raises two unresolved tensions. First, handoff direction: should an efficient model handle early exploration before escalating to a capable model, or should a capable model establish the core solution before handing off to an efficient model to finish? Second, context transfer: placing the full prior conversation directly in context preserves reasoning continuity but inflates prefill length on subsequent turns and risks carrying over unproductive assumptions, whereas offloading history to an inspectable logfile saves context overhead at the risk of losing implicit reasoning cues. Furthermore, simply prompting the capable model to self-handoff proves unreliable across providers (Kimi K3 hands off on 0/113 tasks, and GLM-5.3 on only 6/113).

Through controlled trajectory-replay experiments, the authors uncover a stark directional asymmetry: efficient-to-capable handoffs generally underperform capable-only execution with little or no cost savings, suggesting that frequent per-turn switching also suffers from compounding recovery overhead. By contrast, capable-to-efficient handoffs largely preserve—and occasionally surpass—capable-only accuracy once the capable model has produced a substantive artifact, received real execution feedback, and narrowed the remaining work to localized refinement. **Core idea: reduce heterogeneous agent collaboration to a single, well-timed capable-to-efficient handoff triggered online by AgentBaton, a lightweight 2B detector trained on recurring progress patterns, paired with source-matched in-context or logfile history transfer.**

## Method

### Overall Architecture
AgentBaton implements a one-time handoff loop in which a capable model starts the task, a lightweight detector monitors progress online, and an efficient model finishes execution. Inside the `mini-SWE-agent` shell scaffold, the capable model executes actions and modifies the workspace; after each tool-bearing turn, AgentBaton inspects the accumulated task instruction, actions, and tool observations to emit a binary handoff judgement. While the judgement remains not ready, control stays with the capable model; on the first ready signal, control transfers permanently to the efficient model, which inherits the modified workspace plus the execution history in the source model's preferred transfer format and runs until termination.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Instruction + Initial Workspace"] --> B["Capable-to-Efficient One-Time Handoff<br/>Capable model executes turn and tool calls"]
    C["Three-Condition Readiness Annotation<br/>4,000 trajectories annotated offline"] -.-> D["Lightweight Online Handoff Detector<br/>Qwen 3.5 2B evaluates trajectory per turn"]
    B --> D
    D -->|"HANDOFF_NOT_READY"| B
    D -->|"First HANDOFF_READY"| E["Source-Matched Context Transfer<br/>Shared workspace + In-Context / Logfile"]
    E --> F["Efficient model takes over until termination"]
```

### Key Designs

**1. Capable-to-Efficient One-Time Handoff: Exploiting one-way progress dependency to avoid recovery overhead**

To determine which collaboration direction and switching granularity work best in long-horizon environments, the authors replay single-model trajectories and test handoffs at 15% to 90% of the source model's baseline length. Efficient-to-capable handoffs consistently underperform capable-only execution on DeepSWE v1.1; even when accuracy holds up (e.g., Qwen handing off to GPT-5.6 Sol at 30% reaches 70.80% vs. 68.10% standalone), API cost drops by only 6.1%, and on Terminal-Bench Qwen-to-GLM actually costs more than GLM alone. Early missteps by the efficient model pollute the workspace and force the capable model to spend extra turns diagnosing and undoing prior work.

In the reverse direction, progress established by a capable model enables an efficient model to finish tasks it cannot solve independently—for instance, GLM-5.3 handing off to Qwen 3.8 27B at 30% matches standalone GLM accuracy (61.1%) while cutting cost by 82.4%. Because this dependency is strongly one-way, AgentBaton eschews per-turn routing—whose frequent switches risk accumulating trajectory errors—and adopts a single, irreversible capable-to-efficient handoff.

**2. Three-Condition Readiness Annotation: Turning qualitative trajectory patterns into leak-free supervision**

Fixed turn counts or progress ratios cannot adapt across tasks of varying length (and total trajectory length is unknown online), so the detector must judge readiness from execution evidence itself. Comparing checkpoints where Qwen 3.8 27B fails after an earlier handoff but succeeds after the next, the authors distill three joint readiness criteria: (1) a substantive implementation, runnable prototype, or task-required artifact already exists (exploration or unexecuted plans do not qualify); (2) the artifact has received real execution, compilation, testing, or inspection feedback—even a failed test qualifies if it isolates a concrete fault; and (3) the remaining work has narrowed to localized diagnosis, repair, hardening, validation, or final output preparation rather than choosing or rewriting the core approach.

To build training data at scale, the authors sample 2,000 tasks from SWE-rebench V2 and run two randomly chosen capable models per task from a pool of five (GPT-6 Astra, GPT-5.6 Sol, Claude Opus 5, Kimi K3, GLM-5.3), collecting 4,000 trajectories. Codex retrospectively reviews each trajectory to label the earliest tool-bearing turn satisfying all three conditions (or `no_clear_handoff_point` if none qualifies). Crucially, the annotator sees only the task description and chronological tool calls/outputs—private chain-of-thought, post-trajectory verifier rewards, and receiving-model continuation outcomes are strictly excluded to prevent label leakage or overfitting to a specific receiving model.

**3. Lightweight Online Handoff Detector: Miss-recovery multi-turn supervision and sliding-window inference**

Prompting the executing model to decide when to hand off fails inconsistently across models (Table 2 shows Kimi K3 hands off 0/113 times, GLM-5.3 only 6/113 times, and GPT-5.6 Sol hands off 113/113 times yet still costs $3.75 per task). AgentBaton instead fine-tunes an independent Qwen 3.5 2B detector (a 9B variant showed no clear gain) that processes a multi-turn conversation containing a system prompt, the task, and interleaved capable-model actions, tool observations, and prior judgements, emitting a strict JSON object (`{"judgement":"HANDOFF_NOT_READY"}` or `{"judgement":"HANDOFF_READY"}`) after each turn.

A key supervision trick makes online triggering robust to missed opportunities: for a trajectory annotated as ready at turn $h$, the detector is supervised to output `HANDOFF_NOT_READY` before turn $h$ and `HANDOFF_READY` at turn $h$, and every subsequent turn after $h$ generates an additional positive training example whose target is `HANDOFF_READY` while all preceding decision turns are filled with `HANDOFF_NOT_READY` and masked out of the loss. This balances positive and negative labels and teaches the detector to recover and trigger a handoff later if it missed the earliest point. At inference time, AgentBaton maintains its own growing history and, whenever context exceeds 32K tokens, keeps the system prompt and original task while discarding the oldest half of historical turns. Across 360 real inputs from 2K to 121K tokens on a single NVIDIA H100, median latency is 338 ms (P95: 1.11 s), adding negligible overhead to the agent loop.

**4. Source-Matched Context Transfer: Selecting In-Context vs. Logfile based on reasoning-trace visibility**

At handoff, the efficient model always inherits the live workspace state (all file edits and artifacts). For the accompanying interaction history, the authors compare two transfer interfaces: In-Context transfer directly injects the pre-handoff messages, tool calls, and outputs converted into the receiving model's chat format (omitting `reasoning_content` when unavailable), whereas Logfile transfer writes chronological JSON records (turn index, response, commands, return codes, stdout, stderr) to a `.jsonl` file in the workspace and instructs the receiving model to inspect the latest entries first via `cat`, `grep`, or `sed`.

Controlled comparisons show that Logfile transfer dominates for efficient-to-capable handoffs (reducing prefill cost and limiting bias from weak-model reasoning), whereas for capable-to-efficient handoffs the better format depends on the source model: models exposing full chain-of-thought (GLM-5.3, Kimi K3, Claude Opus 5, Gemini 3.8 Flash) perform better with In-Context transfer, while models that hide full reasoning traces (GPT-5.6 Sol, GPT-5.6 Luna) generally achieve higher accuracy with Logfile transfer. AgentBaton fixes the transfer interface per source model accordingly.

### A Worked Example
Consider the compressor encoding task from Figure 4 of the paper, which fails under standalone Qwen 3.8 27B but succeeds under a capable model. When handed off at an early checkpoint after initial repository exploration, no concrete encoding fault has been isolated yet; Qwen 3.8 27B takes over and fails to resolve the bug. After the capable model continues, produces a substantive implementation, and runs tests, a failing check pinpoints the exact encoding defect. At that turn, all three readiness criteria hold—a substantive artifact exists, real execution feedback has been observed, and the remaining work is localized repair—so AgentBaton triggers the handoff. Inheriting the workspace and diagnostic feedback, Qwen 3.8 27B reimplements the faulty encoder and passes verification, solving a task it could not handle alone while avoiding further capable-model API costs.

### Loss & Training
AgentBaton initializes from Qwen 3.5 2B and trains with standard autoregressive cross-entropy loss over the target JSON judgement tokens (with preceding `HANDOFF_NOT_READY` turns masked in the post-$h$ positive examples). Training runs for 2 epochs with a 32K maximum sequence length (splitting/truncating overlong trajectories and packing shorter ones) using NeMo Automodel on 16 NVIDIA H100 GPUs with FSDP2, `bfloat16` precision, and activation checkpointing. The global batch size is 16 packed sequences (1 per GPU), optimized with AdamW at learning rate $10^{-5}$, $\beta_1=0.9$, $\beta_2=0.95$, $\epsilon=10^{-8}$, and weight decay $0.1$.

## Key Experimental Results

### Main Results
Evaluations cover DeepSWE v1.1 (113 long-horizon open-source software engineering tasks) and Terminal-Bench 2.1 (diverse CLI workflows across software engineering, scientific computing, and system administration) using `mini-SWE-agent` v2.4.0 with a 2-hour timeout and 16K max generated tokens per turn. Locally deployable Qwen 3.8 27B is assigned zero API cost. Table 3 results are summarized below (parentheses show relative change vs. capable-only; GPT-5.6 Sol/Luna sources use Logfile transfer, others use In-Context):

| Capable (Source) | Efficient (Receiver) | DeepSWE Handoff | DeepSWE Acc. (%) | DeepSWE Cost ($) | TB 2.1 Handoff | TB 2.1 Acc. (%) | TB 2.1 Cost ($) |
|---|---|---|---|---|---|---|---|
| — | Qwen 3.8 27B | — | 29.2 | 0.00 | — | 69.7 | 0.00 |
| — | GPT-5.6 Luna | — | 60.2 | 0.40 | — | 82.2 | 0.07 |
| GPT-5.6 Sol | — (Capable-only) | — | 68.1 | 5.32 | — | 87.6 | 0.97 |
| GPT-5.6 Sol | Qwen 3.8 27B | 26.6% | 60.2 (-11.6%) | 1.02 (-80.8%) | 58.4% | 82.0 (-6.4%) | 0.43 (-55.7%) |
| GPT-5.6 Sol | GPT-5.6 Luna | 26.6% | 67.3 (-1.2%) | 1.39 (-73.9%) | 58.4% | 82.0 (-6.4%) | 0.47 (-51.5%) |
| Claude Opus 5 | — (Capable-only) | — | 67.3 | 9.91 | — | 84.3 | 2.83 |
| Claude Opus 5 | Qwen 3.8 27B | 36.6% | 61.9 (-8.0%) | 2.61 (-73.7%) | 55.6% | 87.6 (+3.9%) | 1.13 (-60.1%) |
| Claude Opus 5 | GPT-5.6 Luna | 36.6% | 76.1 (+13.1%) | 2.92 (-70.5%) | 55.6% | 86.5 (+2.6%) | 1.17 (-58.7%) |
| GLM-5.3 | — (Capable-only) | — | 61.1 | 3.16 | — | 86.5 | 1.02 |
| GLM-5.3 | Qwen 3.8 27B | 28.6% | 58.4 (-4.4%) | 0.49 (-84.5%) | 55.7% | 80.9 (-6.5%) | 0.27 (-73.5%) |
| GLM-5.3 | GPT-5.6 Luna | 28.6% | 66.4 (+8.7%) | 0.83 (-73.7%) | 55.7% | 79.8 (-7.7%) | 0.33 (-67.6%) |
| Kimi K3 | — (Capable-only) | — | 73.5 | 4.73 | — | 86.5 | 1.50 |
| Kimi K3 | Qwen 3.8 27B | 35.3% | 72.6 (-1.2%) | 1.28 (-72.9%) | 64.0% | 86.5 (0.0%) | 0.57 (-62.0%) |
| Kimi K3 | GPT-5.6 Luna | 35.3% | 77.0 (+4.8%) | 1.58 (-66.6%) | 64.0% | 80.9 (-6.5%) | 0.62 (-58.7%) |
| Gemini 3.8 Flash | — (Capable-only) | — | 65.5 | 6.15 | — | 86.5 | 1.02 |
| Gemini 3.8 Flash | Qwen 3.8 27B | 41.1% | 61.9 (-5.5%) | 1.21 (-80.3%) | 68.9% | 86.5 (0.0%) | 0.51 (-50.0%) |
| Gemini 3.8 Flash | GPT-5.6 Luna | 41.1% | 73.5 (+12.2%) | 1.71 (-72.2%) | 68.9% | 85.4 (-1.3%) | 0.56 (-45.1%) |
| GPT-5.6 Luna | Qwen 3.8 27B | 32.6% | 55.8 (-7.3%) | 0.10 (-75.0%) | 64.4% | 77.5 (-5.7%) | 0.04 (-42.9%) |

Across all 11 model pairs and two benchmarks (22 settings), AgentBaton reduces API costs by 65.9% on average, with 12 of 22 settings improving accuracy or losing less than 5% relative accuracy. On DeepSWE, pairing capable models with GPT-5.6 Luna outperforms capable-only execution for 4 out of 5 source models—Claude Opus 5 to GPT-5.6 Luna lifts accuracy from 67.3% to 76.1% (+8.8 percentage points) while cutting cost by 70.5%.

### Ablation Study
Table 4 compares AgentBaton against per-turn routing (MTRouter), an oracle-like fixed-progress baseline (using the future total trajectory length unavailable online), and a fixed-turn threshold baseline (all with Qwen 3.8 27B as receiver):

| Config (Source → Qwen 3.8 27B) | Method | DeepSWE Acc. (%) | DeepSWE Cost ($) | TB 2.1 Acc. (%) | TB 2.1 Cost ($) |
|---|---|---|---|---|---|
| GLM-5.3 → Qwen | MTRouter | 58.4 | 3.67 | 80.9 | 1.35 |
| GLM-5.3 → Qwen | Fixed progress (oracle length) | 59.3 | 0.52 | 78.7 | 0.38 |
| GLM-5.3 → Qwen | Fixed turn | 54.9 | 0.48 | 76.4 | 0.18 |
| GLM-5.3 → Qwen | **AgentBaton** | **58.4** | **0.49** | **80.9** | **0.27** |
| Kimi K3 → Qwen | MTRouter | 66.4 | 4.37 | 85.4 | 1.07 |
| Kimi K3 → Qwen | Fixed progress (oracle length) | 74.3 | 1.28 | 86.5 | 0.83 |
| Kimi K3 → Qwen | Fixed turn | 69.9 | 1.15 | 82.0 | 0.37 |
| Kimi K3 → Qwen | **AgentBaton** | **72.6** | **1.28** | **86.5** | **0.57** |

The authors also evaluate a fine-tuned Qwen 3.5 2B query-level router trained on 2,000 balanced SWE-rebench V2 rollouts: despite 99.55% training accuracy, it routes only a single test task to Qwen, collapsing to capable-only execution. Together with the prompt-based handoff failure (Table 2), this confirms the necessity of an external learned online detector.

### Key Findings
- **One-time capable-to-efficient handoff beats per-turn routing**: Relative to MTRouter, AgentBaton cuts API cost by 46.7%–86.6% across all four settings while matching or exceeding accuracy (e.g., 72.6% vs. 66.4% for Kimi K3 on DeepSWE), confirming that avoiding frequent switching and recovery overhead pays off.
- **Adaptive timing across benchmarks**: Without benchmark-specific retraining, AgentBaton triggers earlier on DeepSWE (26.6%–41.1% mean progress) and later on Terminal-Bench (55.6%–68.9%), consistently outperforming fixed-turn thresholds and approaching the oracle fixed-progress baseline at equal or lower cost.
- **Complementary to reasoning effort along the Pareto frontier**: Sweeping source reasoning efforts (`low` to `max`) on DeepSWE (Figure 1 and Table 6) shows AgentBaton extending the empirical accuracy–cost Pareto frontier across budgets—from low-cost Luna (`xhigh`) → Qwen matching standalone 56.6% accuracy at $0.06 vs. $0.21, up to Kimi K3 (`high`) → GPT-5.6 Luna reaching 79.6% at $1.60, surpassing the highest single-model accuracy in the sweep (Claude Opus 5 `xhigh` at 75.2% and $8.90).
- **Strong cross-model and cross-domain generalization**: Trained solely on SWE-rebench V2 trajectories from five capable models, the single 2B detector generalizes directly to unseen source models (Gemini 3.8 Flash, GPT-5.6 Luna) and non-SWE terminal workflows in Terminal-Bench 2.1.

## Highlights & Insights
- **Counterintuitive yet rigorous "capable-to-efficient" asymmetry**: Rather than having a cheap model do early exploration and escalate when stuck, controlled checkpoint replays show that long-horizon agent trajectories exhibit a strong one-way dependency—letting the capable model establish a verified foundation unlocks high-accuracy, low-cost completion by an efficient model.
- **Miss-recovery positive example construction**: Generating additional positive examples for every turn after the annotated handoff point $h$ (with prior judgements set to `HANDOFF_NOT_READY` and loss-masked) directly addresses the practical risk of an online classifier missing the exact optimal turn and never firing afterward; this recipe transfers cleanly to any streaming early-stopping or trigger-detection problem.
- **Linking CoT visibility to context-transfer interface**: Showing that hidden-CoT models (GPT-5.6 family) favor structured `.jsonl` logfile transfer while open-CoT models benefit from direct in-context transfer gives agent builders an actionable interface rule for heterogeneous model pipelines.
- **Cross-model collaboration can beat capable-only execution**: Multiple capable-to-Luna pairs outperform their standalone capable baselines on DeepSWE by up to +8.8 percentage points, suggesting complementary strengths between high-level architectural setup and localized debugging—or a fresh-perspective benefit from switching models mid-task.

## Limitations & Future Work
- **Irreversible one-time handoff without fallback**: Once control transfers to the efficient model, the system never escalates back; if localized repair uncovers a deeper architectural flaw or stalls, there is no recovery path. Exploring rare, high-threshold fallback triggers is a natural next step.
- **Manually specified context-transfer format per source**: The transfer interface is fixed per source model rather than chosen dynamically, even though Appendix Table 5 shows the optimal format can flip across benchmarks for the same source (e.g., GPT-5.6 Sol on Terminal-Bench performs better with In-Context than Logfile).
- **Unmodeled local compute cost and receiver capability gap**: Local Qwen 3.8 27B is accounted at zero API cost without hardware amortization or energy overhead, and the source-progress detector is agnostic to the receiving model's capability floor (e.g., GPT-5.6 Sol → Qwen drops 11.6% relative accuracy on DeepSWE). Receiver-aware threshold calibration could mitigate large capability gaps.
- **Evaluation scoped to linear shell-based agents**: Experiments use `mini-SWE-agent` on coding and CLI benchmarks; generalization to multi-agent trees, GUI environments, or stateful external services remains to be verified.

## Related Work & Insights
- **vs Request-level routing and cascades (FrugalGPT, RouteLLM, RouterDC)**: These methods make a static per-query assignment from the initial prompt; AgentBaton adapts to evolving workspace state mid-trajectory, where initial queries cannot predict intermediate difficulty.
- **vs Multi-round turn-level routing (MTRouter, Router-R1, ToolOrchestra)**: These frameworks choose among candidate models or tools every turn; AgentBaton decouples handoff timing from model selection and shows that a single learned capable-to-efficient handoff achieves strictly better accuracy–cost trade-offs than MTRouter on long-horizon coding and CLI tasks.
- **vs Escalation and trajectory-handoff studies (SWE-Router, TACIT-Switch, The Handoff Tax)**: SWE-Router and TACIT-Switch focus on small-to-large escalation, while The Handoff Tax analyzes predefined switch points; AgentBaton demonstrates the advantage of capable-to-efficient handoffs and replaces predefined checkpoints with an online learned detector.
- **vs Intra-generation reasoning switching (STEER, SplitReason, RelayGen)**: Those methods switch models at token or step boundaries inside a single reasoning output; AgentBaton operates across full agent turns involving tool execution, persistent filesystem changes, and cross-session history transfer.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clearly uncovers directional asymmetry in agentic handoffs and distills multi-turn routing into a clean, learnable one-time capable-to-efficient detector.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 11 model pairs, two demanding long-horizon benchmarks, both context-transfer modes, strong routing/fixed baselines, and a full reasoning-effort Pareto sweep.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, progressive narrative from controlled diagnostic analysis to qualitative case studies, detector design, and comprehensive evaluation.
- Value: ⭐⭐⭐⭐⭐ A 2B detector with 338 ms median latency cutting roughly two-thirds of cloud API costs offers immediate, low-friction practical value for deployed coding and CLI agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] SimuVerity: Benchmarking Agents for Engineering-Grade Simulink Model Generation](simuverity_benchmarking_agents_for_engineering-grade_simulink_model_generation.md)
- [\[ICLR 2027\] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks](osworld_20_benchmarking_computer_use_agents_on_long-horizon_real-world_tasks.md)
- [\[AAAI 2026\] AutoTool: Efficient Tool Selection for Large Language Model Agents](../../AAAI2026/llm_agent/autotool_efficient_tool_selection_for_large_language_model_agents.md)
- [\[NeurIPS 2025\] TrajAgent: An LLM-Agent Framework for Trajectory Modeling via Large-and-Small Model Collaboration](../../NeurIPS2025/llm_agent/trajagent_an_llm-agent_framework_for_trajectory_modeling_via_large-and-small_mod.md)
- [\[ICLR 2027\] AgentStream: How Well Do Self-Evolving LLM Agents Perform Under Streaming Tasks?](agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks.md)

</div>

<!-- RELATED:END -->

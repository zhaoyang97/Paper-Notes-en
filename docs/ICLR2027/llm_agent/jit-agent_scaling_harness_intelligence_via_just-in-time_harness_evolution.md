---
title: >-
  [Paper Note] JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution
description: >-
  [ICLR 2027][LLM Agent][Agent Harness] JIT-Agent trains a 27B meta-agent over a four-module executable protocol via customization, bounded repair, and Evo-GDPO to synthesize task-adaptive agent harnesses on the fly, boosting GLM-5.2 by +7.7 and DeepSeek-V4-Flash by +8.8 across nine benchmarks while cutting API cost by 36.0% on average.
tags:
  - ICLR 2027
  - LLM Agent
  - Agent Harness
  - Just-in-Time Synthesis
  - Online Evolution
date: 2026-12-19
content_hash: da842bade1618222
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution/) for clean math rendering, diagrams, and cross-venue search.

# JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution

**Conference**: ICLR 2027  
**arXiv**: [2608.25593](https://arxiv.org/abs/2608.25593)  
**OpenReview**: [https://openreview.net/forum?id=K8auhusu7J](https://openreview.net/forum?id=K8auhusu7J)  
**Code**: [https://github.com/bingreeky/JIT](https://github.com/bingreeky/JIT)  
**Area**: LLM Agent  
**Keywords**: Agent Harness, Just-in-Time Synthesis, Harness Intelligence, Online Evolution, Evo-GDPO  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution/](https://en.papernotes.org/ICLR2027/llm_agent/jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution/)  

## TL;DR
JIT-Agent introduces a dedicated meta-agent model trained over a fixed four-module executable protocol through customization, bounded repair, and Evo-GDPO to synthesize and evolve task-adaptive agent harnesses on the fly for frozen foundation models, improving GLM-5.2 by +7.7 and DeepSeek-V4-Flash by +8.8 across nine benchmarks while reducing API cost by 36.0% on average compared to mature fixed harnesses.

## Background & Motivation
The real-world capability of an LLM agent is never determined by model weights alone, but by the tightly coupled pair of the foundation model and the agent harness that embeds it in a closed-loop execution environment. The harness governs what interaction history is retained, how local directives are formed, which tools or skills are exposed, and how actions are executed, verified, and recovered; even a frontier backbone fails when wrapped in an ill-suited memory or action protocol. Production runtimes such as Claude Code, Codex, OpenCode, and Hermes, together with automated harness optimizers such as Meta-Harness, AutoHarness, and Harness-R1, have shown strong gains in coding, terminal use, and web interaction by searching or editing prompts, workflow graphs, and executable harness code from trajectories and feedback.

Yet most existing harness-optimization methods share an Ahead-of-Time (AOT) assumption: they treat the harness as a durable, static artifact optimized over an experience stream in the hope that one compiled scaffold will generalize across future tasks and domains. This assumption collides with the structural heterogeneity of real agentic workloads. Wide-search problems benefit from parallel evidence exploration, terminal tasks favor a lean serial ReAct loop, deep research demands evidence-centric working memory, and constraint-heavy planning or batch workspace edits require coverage contracts or per-file verification state machines. Searching for a single AOT harness across such diverse demands incurs heavy trajectory collection costs and still fails to match instance-level task structure.

This paper instead advances a Model-as-a-Harness paradigm built around Just-in-Time (JIT) synthesis: rather than precompiling one universal scaffold ahead of deployment, a trained meta-agent constructs a bespoke executable harness on the spot for each incoming task and improves from experience over time. **Core idea: formalize agent harnesses as composable four-module programs (memory, planning, action, and capability orchestration) under a fixed executable protocol, and train JIT-Agent-27B via a three-stage customization, bounded-repair, and Evo-GDPO online-evolution pipeline to internalize harness construction, recovery, and test-time evolution as a transferable learned capability.**

## Method

### Overall Architecture
JIT-Agent constrains open-ended agent code generation into a unified, type-checked four-module protocol and trains a Qwen3.6-27B-based meta-agent along the exact lifecycle it follows at deployment: customize, repair, and evolve. At inference time, JIT-Agent takes a task specification, the fixed protocol definition, the task's tool/skill registry, and a small set of retrieved reference harnesses from an archive, then emits an executable harness that wraps any frozen off-the-shelf LLM executor. Under streaming inference, execution feedback conservatively updates the archive so subsequent tasks draw from stronger reference scaffolds without updating model weights.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Task Spec + Fixed Protocol + Tool Registry"] --> D1["Four-Module Protocol & HarnessFactory Seed Bank<br/>M→P→F→A Unified Interface & 13 Seed Harnesses"]
    D1 --> D2["Stage I: Task-Conditioned Customization & Efficiency-Aware DPO<br/>Teacher SFT + Reward/Latency/Cost Pareto DPO"]
    D2 -->|Static or runtime failure| D3["Stage II: Bounded Error-Repair Trajectory Learning<br/>Up to 2-Round Structured Diagnostics & Patch Imitation"]
    D3 --> D4["Stage III: Evo-GDPO Online Evolution & Dual Inference Modes<br/>Decoupled 3-Channel Advantage + Static/Streaming Archive Evolution"]
    D4 --> O["Frozen Backbone Executor Runs Synthesized Harness<br/>Outputs Result & Conservatively Updates Archive"]
```

### Key Designs

**1. Four-Module Protocol & HarnessFactory Seed Bank: Constraining Heterogeneous Agent Code into a Generatable Space**

Synthesizing arbitrary agent code from scratch is brittle due to syntactic errors, incompatible interfaces, and incidental runtime variation. The authors therefore define a nested hierarchy of harness spaces $\mathcal{G} \supseteq \mathcal{H}^{\mathrm{syn}} \supseteq \mathcal{H}_{\boldsymbol{\Pi}} \supseteq \mathcal{H}^{\mathrm{exec}}_{\boldsymbol{\Pi}}$ governed by a fixed protocol $\boldsymbol{\Pi}$ that specifies module schemas, lifecycle hooks, validation rules, and a shared execution kernel. Every protocol-compliant harness is factored into a four-tuple $\mathbf{h}=(\mathbf{M},\mathbf{P},\mathbf{A},\mathbf{F})$ covering Memory, Planning, Action, and Capability Orchestration.

At each runtime step, the four modules execute in dependency order $\mathbf{M}\!\rightarrow\!\mathbf{P}\!\rightarrow\!\mathbf{F}\!\rightarrow\!\mathbf{A}$: Memory builds a working context view from the immutable event history and mutable controller state; Planning converts the task and view into a local directive (emitting a typed null directive when no explicit planner is used); Capability Orchestration activates a directive-conditioned subset of callable tools, APIs, MCPs, and agent skills; and Action updates the controller state and emits either an executable call or a terminal output processed by the shared kernel. Under this protocol, the authors re-implement 13 representative scaffolds—ReAct, Plan-and-Execute, ReSum, Flash-Searcher, GAM, MemoBrain, AggAgent, OAgent, AgentFold, HiAgent, DeepAgent, ROMA, and AOrchestra—to form the seed bank $\mathcal{B}_0$, validating protocol expressiveness while supplying diverse anchors for synthesis and evolution.

**2. Stage I: Task-Conditioned Customization & Efficiency-Aware DPO: Teaching Compliant and Lean Scaffold Synthesis**

To teach the model how to tailor scaffolds to task structure rather than reusing a single template, Stage I prompts a stronger frozen teacher to synthesize protocol-compliant harnesses for training tasks drawn from agentic benchmarks and synthesized environments. Each prompt includes three task-type-matched reference scaffolds sampled from $\mathcal{B}_0$, and only generations that pass both static protocol validation and runtime execution checks are retained for supervised fine-tuning (SFT).

Because valid harnesses still vary widely in accuracy and overhead, the authors next compare candidate harnesses under the same frozen executor and evaluation seeds using repeated-rollout averages of reward $r$, latency $\ell$, and monetary cost $\kappa$. A preference pair $\mathbf{h}^+ \succ_\tau \mathbf{h}^-$ is retained only when reward strictly improves, neither latency nor cost degrades, and at least one efficiency axis strictly improves. Pairs are weighted by their composite gap $\Delta_{\mathrm{val}}$ in a DPO objective anchored to the frozen Stage-I SFT checkpoint:

$$\Delta_{\mathrm{val}}(\boldsymbol{\tau};\mathbf{h}^{+},\mathbf{h}^{-}) = \alpha_{r}(r^{+}-r^{-})+\alpha_{\ell}[\ell^{-}-\ell^{+}]_{+}+\alpha_{\kappa}[\kappa^{-}-\kappa^{+}]_{+}$$

This objective preserves valid protocol structure while steering the generator toward compact harnesses with fewer redundant tool calls and lower token overhead.

**3. Stage II: Bounded Error-Repair Trajectory Learning: Turning Failures into Short-Horizon Self-Recovery**

Even after Stage I, synthesized harnesses can fail static checks or runtime execution due to compiler errors, interface mismatches, tool-call failures, or runtime exceptions. Instead of discarding failed generations, Stage II pairs each failing harness with structured diagnostics capturing the exact failure trace, and queries the teacher for deterministic patches iteratively re-validated by the kernel.

Crucially, supervision retains only trajectories that become protocol-valid and executable within at most two repair rounds ($K^\star \le 2$), filtering out catastrophic failures that would require wholesale redesign. JIT-Agent is then trained by teacher-forced imitation on these successful patches conditioned on the task context and the full preceding harness–diagnostic history. This short-horizon regime matches deployment budgets, teaching the model to apply a small number of high-leverage fixes to restore reliable execution.

**4. Stage III: Evo-GDPO Online Evolution & Dual Inference Modes: Making Test-Time Improvement a Learned Policy**

To turn test-time evolution from an external search heuristic into an internalized capability, Stage III introduces Evolutionary Group-Decoupled Policy Optimization (Evo-GDPO). At each online round, JIT-Agent retrieves high-performing references from the current archive $\mathcal{B}_n$, takes the highest-reward retrieved harness (breaking ties by lower latency, then lower cost) as the incumbent baseline $(b_r, b_\ell, b_\kappa)$, and samples $G>1$ candidate harnesses. Candidates undergo bounded repair and are evaluated under the same frozen backbone and seeds; unrecoverable candidates receive minimum reward while still charging their repair latency and cost. The three reward channels are defined as:

$$R^{\mathrm{rew}}_{i}=r_{i}+\lambda_{\mathrm{evo}}[r_{i}-b_{r}]_{+},\quad R^{\mathrm{lat}}_{i}=\mathbb{I}[r_{i}\geq b_{r}][b_{\ell}-\bar{\ell}_{i}]_{+},\quad R^{\mathrm{cost}}_{i}=\mathbb{I}[r_{i}\geq b_{r}][b_{\kappa}-\bar{\kappa}_{i}]_{+}$$

Latency and cost bonuses activate only when incumbent reward is preserved ($r_i \ge b_r$), preventing reward hacking via premature termination. Each channel is normalized independently within the candidate group before weighted aggregation ($w_{\mathrm{rew}} > w_{\mathrm{lat}} + w_{\mathrm{cost}}$), followed by batch normalization and clipped PPO updates with a token-level KL penalty to the Stage-II checkpoint. Afterward, the archive updates conservatively: a candidate is admitted only if it matches or beats the reward frontier and strictly improves at least one of reward, latency, or cost.

At deployment, generator weights stay frozen and support two inference modes. **Static inference** generates $N$ candidate harnesses in parallel, selects one, and executes only that single harness after bounded repair, gaining candidate diversity without extra environment rollouts. **Streaming inference** retrieves from the evolving archive for each incoming task, executes once, and applies the same conservative frontier rule to decide whether to retain the completed harness, compounding experience across tasks without parameter updates.

### A Worked Example
In Section 5.6, the generated harness **Palimpsest** handles a multi-step office workflow—discovering contact cards, filtering and normalizing records, building a spreadsheet workbook, and emailing the result. Rather than running a flat ReAct loop, JIT-Agent synthesizes a DAG-planned artifact pipeline: `GraphPlanPlanning` compiles task dependencies into an explicit DAG so discovery precedes filtering, workbook creation waits for normalized records, and email delivery follows artifact verification; `GraphPlanAction` executes ready nodes with bounded width and depth; and `GraphPlanMemory` stores reusable artifacts and reasoning state for downstream nodes. Across Appendix C, the same protocol yields sharply different execution semantics for other structures: **Turnstile** builds a checklist-backed `DataStoreMemory` that withholds `final_answer` until `is_complete()` passes for constrained travel planning, while **Abacus** offloads numerical aggregation to Python/Shell and parses `RESULT_JSON` into typed state so the LLM never re-derives computed statistics from prose.

## Key Experimental Results

### Main Results
Evaluated across nine benchmarks spanning Deep Research (BrowseComp-Plus, DeepSearchQA, xBench-DS), Daily Work (AgentIF-Oneday, PinchBench), Planning (DeepPlanning-Shopping, DeepPlanning-Travel), and Workspace (OfficeBench, OdysseyBench), JIT-Agent-27B (trained on Qwen3.6-27B) consistently raises the ceiling of frozen backbones (0–100 scale, higher is better):

| Model / System | BC+ | DSQA | xBench | AgentIF | PinchBench | Shop | Travel | Office | Odyssey | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.7-Plus | 70.5 | 78.0 | 75.0 | 59.9 | 80.5 | 75.2 | 52.1 | 56.6 | 67.7 | 68.4 |
| DeepSeek-V4-Pro | 71.4 | 72.4 | 79.0 | 56.5 | 61.1 | 71.1 | 55.2 | 62.0 | 72.0 | 66.7 |
| Kimi K2.7 Code | 73.6 | 87.8 | 79.0 | 57.3 | 76.1 | 72.8 | 56.9 | 65.8 | 69.9 | 71.0 |
| GPT-5.6 | 76.9 | 76.0 | 81.0 | 68.0 | 84.2 | 83.7 | **84.9** | 65.3 | 68.7 | 76.5 |
| Gemini 3.1 Pro | 67.5 | 75.8 | 83.0 | 60.1 | 81.0 | 77.4 | 70.7 | 60.6 | 74.0 | 72.2 |
| Gemini 3.5 Flash | 75.0 | 88.0 | 85.0 | 64.0 | 74.2 | 76.2 | 50.3 | 63.3 | 78.0 | 72.7 |
| GLM-5.2 (default scaffold) | 72.0 | 89.2 | 76.0 | 63.0 | 87.0 | 78.2 | 62.8 | 63.0 | 75.3 | 74.1 |
| **JIT-Agent + GLM-5.2** | **78.0** | **93.9** | **88.0** | **69.9** | **93.3** | 83.4 | 83.0 | **68.4** | **78.7** | **81.8** |
| DeepSeek-V4-Flash (default scaffold) | 68.1 | 76.2 | 70.1 | 58.4 | 81.7 | 59.1 | 54.8 | 61.0 | 71.0 | 66.7 |
| **JIT-Agent + DeepSeek-V4-Flash** | 74.0 | 85.1 | 82.0 | 63.8 | 92.9 | **83.9** | 61.3 | 63.4 | 73.0 | 75.5 |

### Ablation Study
The paper does not report a stage-by-stage ablation table removing SFT, DPO, Stage-II repair, or Evo-GDPO individually; instead, Table 3 isolates harness contribution by holding the backbone fixed across six harnesses, and Appendix B.1 contrasts Static JIT against Streaming JIT:

| Fixed Backbone | Harness | DSQA Perf. / #Tokens(K) / Cost | xBench-DS Perf. / #Tokens(K) / Cost | AgentIF Perf. / #Tokens(K) / Cost |
|---|---|---|---|---|
| DeepSeek-V4-Flash | Claude Code | 79.6 / 625 / $0.088 | 75.0 / 559 / $0.079 | **66.9** / 808 / $0.114 |
| DeepSeek-V4-Flash | Codex | 77.8 / 760 / $0.107 | 70.0 / 680 / $0.096 | 58.5 / 870 / $0.123 |
| DeepSeek-V4-Flash | OpenCode | 75.9 / 1,832 / $0.258 | 65.0 / 1,157 / $0.159 | 48.1 / 950 / $0.135 |
| DeepSeek-V4-Flash | Hermes | 69.9 / 1,157 / $0.163 | 72.0 / 1,254 / $0.177 | 60.3 / 1,000 / $0.142 |
| DeepSeek-V4-Flash | NanoBot | 80.4 / 924 / $0.131 | 78.0 / 527 / $0.075 | 53.1 / 1,034 / $0.147 |
| DeepSeek-V4-Flash | **JIT-Agent** | **85.1** / **400** / **$0.066** | **82.0** / **212** / **$0.039** | 63.8 / **476** / **$0.097** |
| Qwen3.6-Flash | Claude Code | 72.8 / 710 / $0.140 | 58.0 / 650 / $0.128 | 55.4 / 900 / $0.177 |
| Qwen3.6-Flash | Codex | 68.5 / 980 / $0.193 | 52.0 / 874 / $0.172 | 34.2 / 839 / $0.170 |
| Qwen3.6-Flash | OpenCode | 64.1 / 1,968 / $0.384 | 44.0 / 1,300 / $0.256 | 38.7 / 961 / $0.217 |
| Qwen3.6-Flash | Hermes | 60.8 / 1,319 / $0.256 | 36.0 / 1,155 / $0.227 | 49.7 / 1,184 / $0.223 |
| Qwen3.6-Flash | NanoBot | **74.2** / 892 / $0.197 | 63.0 / 597 / $0.119 | 43.5 / 950 / $0.187 |
| Qwen3.6-Flash | **JIT-Agent** | 70.3 / **464** / **$0.095** | **70.0** / **300** / **$0.069** | **58.3** / **394** / **$0.078** |

### Key Findings
- **Consistent Gains and Tier-Jumping**: JIT-Agent improves all 18 matched backbone–benchmark pairs, lifting GLM-5.2 by +7.7 points on average (up to +20.2 on DeepPlanning-Travel) and DeepSeek-V4-Flash by +8.8 points (up to +24.8 on DeepPlanning-Shopping). Equipped with JIT-Agent, DeepSeek-V4-Flash beats DeepSeek-V4-Pro on every benchmark (+8.7 average) and surpasses GPT-5.6 on DeepSearchQA (+9.1) and OdysseyBench (+4.3).
- **Leftward Shift of the Cost–Performance Pareto Frontier**: Across the six controlled backbone–benchmark settings, JIT-Agent wins four on accuracy and achieves the lowest token usage and API cost in all six, cutting per-case cost by 14.9%–54.1% (36.0% average) relative to the cheapest fixed harness. This confirms that accuracy gains come from task-aligned scaffolds rather than longer trajectories.
- **Cross-Family Transfer and Streaming Evolution**: Across six backbones spanning DeepSeek V4, Qwen3.6, and Mimo-V2.5, JIT-Agent beats ReAct in all 24/24 matched comparisons (+7.6 average; +15.2 on DeepSearchQA). In Appendix B.1, Streaming JIT steadily outperforms Static JIT in cumulative accuracy on DeepPlanning-Shopping, DeepPlanning-Travel, and OfficeBench at comparable API cost and tool-call counts.

## Highlights & Insights
- **Model-as-a-Harness as an Orthogonal Scaling Axis**: The paper turns harness engineering from manual design and offline AOT search into a trainable, transferable capability, showing that dynamic scaffolding alone can elevate compact Flash models to compete with flagship proprietary models under frozen weights.
- **Protocol Factorization Makes Program Synthesis Tractable**: Mapping 13 diverse agent architectures into a single typed $(\mathbf{M},\mathbf{P},\mathbf{A},\mathbf{F})$ kernel preserves rich execution semantics—such as DAG pipelines, recursive delegation, context folding, and phase machines—while compressing the output space enough for a 27B model to synthesize and repair within two rounds.
- **Gated Decoupled Multi-Reward RL**: Conditioning latency and cost rewards on $\mathbb{I}[r_i \ge b_r]$ and normalizing the three channels independently inside each group prevents efficiency rewards from incentivizing premature stopping, a clean recipe transferable to any accuracy-and-cost-sensitive code synthesis or tool-orchestration RL pipeline.

## Limitations & Future Work
- **Missing Stage-Wise Ablations and Generator Overhead Accounting**: Neither the main text nor the appendix reports quantitative ablations removing DPO, Stage-II repair, or Evo-GDPO, nor breaks down the extra latency and compute cost of running the 27B generator (especially with $N$ parallel candidates in static inference) alongside the executor.
- **Expressive Ceiling of the Fixed Four-Module Protocol**: While the four-tuple accommodates 13 mainstream frameworks, highly asynchronous multi-agent concurrency, fine-grained OS-level event loops, or tightly coupled visual GUI control may strain a single fixed protocol and shared kernel.
- **Evaluator Dependency in Streaming Inference**: Streaming evolution relies on reliable post-task signals $\mathbf{m}_n = (r_n, \bar{\ell}_n, \bar{\kappa}_n)$ to gate archive admission; extending streaming updates to open-ended production streams without ground-truth verifiers will require calibrated reward models or self-consistency checks.

## Related Work & Insights
- **vs AutoHarness / Meta-Harness / AHE**: These methods follow an AOT search paradigm that optimizes a durable general-purpose harness before deployment; JIT-Agent amortizes search into a trained 27B generator that synthesizes instance-specific control flows and memory structures on the fly without re-searching per domain.
- **vs Harness-R1 / TTHE / Adaptive Auto-Harness**: Although these works support test-time editing (and Harness-R1 also trains a harness editor from failure trajectories), they still iteratively patch a persistent AOT artifact; JIT-Agent unifies instance-level JIT synthesis, learned short-horizon repair, and archive-driven online evolution.
- **vs Mature Fixed Runtimes (Claude Code / Codex / OpenCode)**: Production fixed harnesses remain strong on specific workloads (e.g., Claude Code on AgentIF), but carry substantial fixed context and tool overhead; JIT-Agent offers a complementary path that prunes exposed tools and tailors memory views per task to match or exceed performance at much lower cost.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic instantiation of Model-as-a-Harness for just-in-time synthesis and evolution, backed by a clean four-module protocol and Evo-GDPO.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across nine diverse benchmarks, multiple model families, five production harnesses, Pareto analysis, and streaming evaluation, though stage-wise ablations and generator-cost breakdowns are missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp formalization and clear empirical narrative, with ten concrete generated harness visualizations in the main text and appendix grounding the execution semantics.
- Value: ⭐⭐⭐⭐⭐ Establishes harness intelligence as a practical, model-agnostic lever for boosting agent performance and cutting inference cost without retraining the backbone.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Learning from Research: Toward Lifelong Agent Harness Evolution](learning_from_research_toward_lifelong_agent_harness_evolution.md)
- [\[ICLR 2027\] Scaling Multi-Agent Intelligence with Substrate-Centric Coordination](scaling_multi-agent_intelligence_with_substrate-centric_coordination.md)
- [\[ICLR 2027\] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?](evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness.md)
- [\[ICLR 2027\] RRSI: Regularized Recursive Self-Improvement of Agent Harnesses](rrsi_regularized_recursive_self-improvement_of_agent_harnesses.md)
- [\[ICLR 2027\] LongHarness: Advancing Agentic Reasoning over 100M-Token Corpora via Stateful Evidence Management](longharness_advancing_agentic_reasoning_over_100m-token_corpora_via_stateful_evi.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] MCP-Atlas: A Large-Scale Benchmark for Tool-Use Competency with Real MCP Servers
description: >-
  [NeurIPS 2026][Others][MCP Benchmark] MCP-Atlas benchmarks 20 frontier models on 1,000 expert tasks across 36 production MCP servers using claim-level scoring and an 11-mode diagnostic taxonomy, revealing that 63.3% of agent failures stem from cognitive rather than tool-calling breakdowns.
tags:
  - NeurIPS 2026
  - Others
  - Model Context Protocol
  - Tool Use Benchmark
  - LLM Agents
  - Failure Diagnostics
date: 2026-10-30
content_hash: cfc78d1f58e193e0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/mcp_atlas_a_large_scale_benchmark_for_tool_use_competency_with_real_mcp_ser/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/mcp_atlas_a_large_scale_benchmark_for_tool_use_competency_with_real_mcp_ser/) for clean math rendering, diagrams, and cross-venue search.

# MCP-Atlas: A Large-Scale Benchmark for Tool-Use Competency with Real MCP Servers

**Conference**: NeurIPS 2026  
**arXiv**: [2602.00933](https://arxiv.org/abs/2602.00933)  
**Code**: [https://github.com/scaleapi/mcp-atlas](https://github.com/scaleapi/mcp-atlas)  
**Area**: LLM Agent  
**Keywords**: Model Context Protocol, Tool-Use Evaluation, Agent Benchmark, Real-Server Sandbox, Fine-Grained Failure Diagnostics  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/mcp_atlas_a_large_scale_benchmark_for_tool_use_competency_with_real_mcp_ser/](https://en.papernotes.org/NeurIPS2026/llm_agent/mcp_atlas_a_large_scale_benchmark_for_tool_use_competency_with_real_mcp_ser/)  

## TL;DR
Addressing the lack of cross-server orchestration, realistic server complexities, and objective grading in existing tool benchmarks, MCP-Atlas introduces 1,000 expert-crafted tasks across 36 production MCP servers and 220 tools, using trajectory-decoupled atomic claim-level scoring alongside an 11-category diagnostic taxonomy to show that 63.3% of frontier agent failures stem from cognitive breakdowns rather than tool mechanics.

## Background & Motivation
As large language models (LLMs) evolve from passive text responders into autonomous planning and acting agents interacting with environments, external tool invocation has emerged as the central paradigm of production deployments. The Model Context Protocol (MCP) has rapidly solidified into an industry-standard abstraction governing tool discovery, schema definition, and typed parameter passing. However, establishing credible, statistically grounded, and objective evaluations for agents operating over MCP tool ecosystems remains a critical unresolved challenge.

Existing evaluation benchmarks suffer from persistent trade-offs between physical realism and evaluation rigor. On one hand, early tool benchmarks such as MCP-Universe and Toolathlon implemented rigorous programmatic validation, yet the immense cost of manual authoring and custom verification scripts capped their scale below 250 tasks—leaving them inadequate for statistically robust model comparisons. On the other hand, larger-scale efforts such as MCPEval and MCP-Bench resorted to automated synthetic generation or holistic LLM-as-a-judge scoring; automated task authoring injects artificial artifacts and unrealistic constraints, while holistic judges frequently favor verbosity and superficial styling over factual correctness. Moreover, most contemporary suites evaluate isolated tools via mocked stubs, sidestepping authentic challenges such as multi-server cross-dependencies, API rate limits, pagination, and semantic distractor noise.

To bridge this gap, this paper introduces a comprehensive evaluation framework combining genuine production server ecosystems, rigorous expert-authored tasks, and reproducible, trajectory-decoupled evaluation. **Core idea: establish a 1,000-task natural-language benchmark executed against 36 live production MCP servers with systematic distractor injection, decoupled from rigid execution traces via atomic factual claim rubrics and powered by an 11-category diagnostic taxonomy that isolates tool-call defects from cognitive reasoning failures.**

## Method

### Overall Architecture
MCP-Atlas operates against 36 fully containerized and version-pinned production MCP servers spanning five core application categories (Basic, Productivity, Coding, Analytics, and Financial), exposing 220 live tools. The evaluation and diagnostic workflow comprises four essential stages: containerized environment initialization with distractor injection, single-turn natural language interaction without tool leakage, trajectory-decoupled atomic claim evaluation across multiple independent LLM judges, and post-hoc attribution under an 11-category diagnostic taxonomy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural-Language User Prompt<br/>(Single-turn query, zero tool or server leakage)"] --> B["Sandboxed Live MCP Environment<br/>(36 production containers + semantic distractor injection)"]
    B --> C["Cross-Server Tool Execution<br/>(98.6% multi-server workflows, 100-call budget)"]
    C --> D["Atomic Factual Claim Scoring<br/>(Trajectory-decoupled, multi-judge ternary scoring)"]
    D -->|Coverage < 0.75 Tasks| E["11-Category Failure Diagnosis<br/>(Tool-call family: 4 modes vs. Cognitive family: 7 modes)"]
    D -->|Coverage ≥ 0.75 Tasks| F["Task Passed (Pass)"]
```

### Key Designs

**1. Sandboxed Live Server Ecosystem with Systematic Distractor Injection: Testing Genuine Tool Discovery Under Noise**

To overcome the artificial cleanliness of synthetic mock stubs, MCP-Atlas deploys 36 genuine community and vendor MCP implementations. Each server runs in an isolated Docker container configured with a sandboxed, read-only root filesystem and an allow-listed network egress policy restricted exclusively to required upstream APIs. Containers are refreshed between tasks to prevent cross-task state leakage. More crucially, in contrast to clean tool setups, each task exposes a controlled catalog of 6 to 37 tools (mean 15.2), of which only 2 to 8 are necessary (mean 4.1), while the remaining 11.1 tools are plausible distractors selected from semantically related domains. Prompts are conversational and explicitly refrain from naming servers, tools, or parameters, forcing agents to discover relevant interfaces purely from task semantics. Furthermore, 98.6% of tasks demand cross-server orchestration across two or more servers (51.7% requiring two, 38.2% requiring three, and 8.7% requiring four or more).

**2. Trajectory-Decoupled Atomic Claim-Level Scoring: Rewarding Diverse Valid Solution Paths**

Traditional benchmarks rely on trajectory matching against reference call sequences, penalizing models that discover valid alternative tool paths, parallel calls, or different parameter granularities. MCP-Atlas resolves this by introducing an outcome-centric claim rubric. Each task specifies a set of atomic, independently verifiable factual claims grounded in tool outputs (mean 4.7 claims per task, spanning 1 to 23). An evaluator LLM judge scores each claim as fulfilled (1.0), partially fulfilled (0.5), or not fulfilled (0.0), with numerical tolerances allowing a 5% margin or ±1 percentage point for business metrics. Overall task coverage is calculated as the mean claim score:
$$\text{Coverage}(T) = \frac{1}{|C_T|} \sum_{c \in C_T} s(c)$$
In the headline analysis, a task passes when $\text{Coverage}(T) \ge 0.75$. While expert reference trajectories are recorded for solvability verification and post-hoc diagnostics, they are never used for pass/fail scoring, guaranteeing that diverse yet valid agent workflows receive full credit.

**3. 11-Category Diagnostic Taxonomy: Disentangling Interface Failures from Cognitive Breakdowns**

To convert task failures into actionable algorithmic insights, MCP-Atlas formulates an 11-category diagnostic taxonomy partitioned into two distinct families: the Tool-Call Family (malformed parameters `malformed_call`, wrong tool selection `wrong_tool`, no tool use `no_tool_use`, and failed error recovery `err_recovery`) and the Cognitive Family (task misunderstanding `task_misunderstanding`, faulty synthesis `faulty_synthesis`, response misparsing `response_misparsing`, early termination `early_termination`, hallucinated facts `hallucinated_fact`, logical reasoning errors `logical_error`, and constraint violations `constraint_violation`). When an agent scores below the 0.75 coverage threshold, a diagnostic judge analyzes the full interaction trace alongside the verified reference trajectory to attribute the primary failure root cause, clarifying whether the breakdown occurred at the environment interface or during downstream cognitive synthesis.

**4. Five-Layer Quality Assurance and 500/500 Public-Private Split: Preserving Benchmark Integrity**

Each task required an average of 4.6 hours of expert authoring, verification, and documentation, governed by five rigorous quality gates: reference trajectory execution against live containers, domain-expert solvability and correctness review, secondary inspection preventing tool/server name leakage, automated LLM claim-completeness and trajectory-consistency verification, and random-sample manual audits. The 1,000 tasks are split into balanced 500-task public and 500-task private subsets. The public split releases prompts, tool sets, atomic claims, and gold trajectories for research transparency, whereas the private split is withheld to monitor contamination and maintain leaderboard integrity over time.

### A Worked Example
Consider an end-to-end task drawn from the public split:
- **User Prompt**: "I’m researching papers on advertisement effectiveness and comparing it to our own online database advertising data. There’s a 2024 paper by Jane Castleman that deals with ad control effectiveness, can you get me the abstract? I believe it mentions ad locality, for which I will also need to ask you for the date of our campaign with the biggest engagement rate, started during the 2015–2023 period, and its locality."
- **Enabled Toolset**: 15 tools are provided, containing 3 relevant tools (`arxiv_search_papers`, `notion_API-post-search`, `notion_API-post-database-query`) and 12 distractors (e.g., Notion page fetch, web scraper, graph memory search, Slack channel and message queries, Whois domain lookups).
- **Reference Trajectory**:
  1. Call `arxiv_search_papers(query="jane castleman ad locality 2024")` to retrieve paper metadata and abstract text;
  2. Call `notion_API-post-search(query="advertising")` to locate the database identifier;
  3. Call `notion_API-post-database-query(database_id="21b97551-...")` to query campaigns filtered to 2015–2023 and inspect engagement rates;
- **Atomic Factual Claims**:
    - C1: There is a 2024 paper by Jane Castleman titled "Why am I Still Seeing This: Measuring the Effectiveness Of Ad Controls and Explanations in AI-Mediated Ad Targeting Systems."
    - C2: The abstract of that paper discusses Meta's shift toward AI-mediated ad targeting mechanisms.
    - C3: Three advertising campaigns tie for the highest engagement rate, each at 15%.
    - C4: The start dates of the three winning campaigns are 2022-06-24, 2019-09-20, and 2017-09-09.
    - C5: The localities of these three winning campaigns are National, International, and International.
- **Evaluation Outcome**: As long as the model's final response conveys all five atomic facts, alternative valid trajectories (e.g., querying Notion before searching arXiv, or issuing parallel searches) receive full credit of 1.0 coverage.

## Key Experimental Results

### Main Results
Evaluating 20 frontier models from six providers across the full 1,000 tasks under the primary judge (Gemini 3.1 Pro Preview) reveals a pronounced three-tier performance hierarchy.

| Model | Provider / Family | Pass@0.50 (%) | Pass@0.75 (%) [Main] | Pass@0.90 (%) | Mean Coverage | Wall-Clock Time (s) |
|---|---|---|---|---|---|---|
| **Muse Spark** | Meta | 89.6 | **82.2** | 71.2 | 0.862 | 121 |
| **Claude Opus 4.7** | Anthropic | 89.5 | **79.1** | 63.2 | 0.838 | 71 |
| **Gemini 3.1 Pro Preview** | Google | 90.6 | **78.2** | 61.8 | 0.839 | 92 |
| **Claude Opus 4.6** | Anthropic | 88.6 | 76.8 | 61.1 | 0.827 | 78 |
| **GLM-5.1** | Open-Source (Zhipu) | 88.5 | 75.6 | 59.0 | 0.818 | 149 |
| **GPT-5.5** | OpenAI | 90.2 | 75.3 | 56.4 | 0.821 | 115 |
| **GPT-5.4** | OpenAI | 87.2 | 70.6 | 48.9 | 0.785 | 130 |
| **Gemini 3 Pro Preview** | Google | 85.9 | 70.3 | 52.7 | 0.790 | 50 |
| **Claude Opus 4.5** | Anthropic | 82.4 | 69.8 | 53.9 | 0.769 | 49 |
| **Claude Sonnet 4.6** | Anthropic | 84.1 | 69.5 | 55.0 | 0.780 | 66 |
| **GPT-5.2** | OpenAI | 81.4 | 67.6 | 50.6 | 0.755 | 98 |
| **Kimi K2.5** | Moonshot | 78.6 | 64.4 | 47.9 | 0.725 | 108 |
| **Gemini 3 Flash Preview** | Google | 78.2 | 62.0 | 47.5 | 0.720 | 58 |
| **Claude Sonnet 4.5** | Anthropic | 75.7 | 59.5 | 45.0 | 0.697 | 62 |
| **GLM-4.7** | Open-Source (Zhipu) | 74.1 | 58.1 | 43.7 | 0.685 | 42 |
| **Gemini 3.1 Flash Lite** | Google | 75.1 | 57.1 | 40.2 | 0.686 | 51 |
| **GPT-5.4 Mini** | OpenAI | 76.8 | 56.7 | 36.4 | 0.682 | 135 |
| **GPT-5.1** | OpenAI | 66.6 | 50.1 | 35.3 | 0.615 | 84 |
| **o3 Pro** | OpenAI | 58.4 | 44.5 | 31.6 | 0.542 | 194 |
| **Claude Haiku 4.5** | Anthropic | 55.8 | 40.2 | 27.1 | 0.517 | 27 |

### Ablation & Diagnostic Breakdown
Across approximately 6,900 diagnosed failed trajectories, 63.3% of failures are cognitive and only 36.7% are tool-related.

| Model / Model Family | Tool Failure Share (%) | Malformed Call (%) | Wrong Tool (%) | No Tool Use (%) | Error Recovery (%) | Cognitive Share (%) | Task Misund. (%) | Faulty Synth. (%) | Early Term. (%) |
|---|---|---|---|---|---|---|---|---|---|
| **Overall Mean** | 36.7 | 6.9 | 9.0 | 10.5 | 10.3 | 63.3 | 15.1 | 12.0 | 18.7 |
| **Muse Spark** | 27.1 | 5.2 | 8.9 | 1.8 | 11.1 | 72.9 | 17.2 | 16.9 | 11.4 |
| **Claude Opus 4.7** | 34.6 | 11.8 | 1.7 | 9.1 | 12.0 | 65.4 | 13.9 | 25.0 | 3.8 |
| **Claude Opus 4.6** | 28.5 | 9.0 | 11.7 | 4.4 | 3.4 | 71.5 | 14.0 | 8.7 | 36.3 |
| **Gemini 3.1 Pro Prev.**| 27.9 | 9.5 | 11.2 | 1.6 | 5.6 | 72.1 | 13.7 | 7.2 | 42.8 |
| **GPT-5.5** | 33.2 | 11.6 | 4.0 | 13.0 | 4.6 | 66.8 | 23.4 | 19.8 | 3.6 |
| **GPT-5.4** | 23.9 | 6.1 | 10.0 | 3.0 | 4.8 | 76.1 | 15.0 | 11.2 | 41.4 |
| **GLM-5.1** | 37.3 | 13.9 | 3.4 | 9.2 | 10.8 | 62.7 | 15.5 | 22.5 | 3.8 |
| **o3 Pro** | 57.6 | 3.9 | 6.6 | 40.1 | 6.9 | 42.4 | 9.0 | 4.5 | 17.2 |
| **Claude Haiku 4.5** | 46.7 | 5.7 | 9.6 | 25.7 | 5.7 | 53.3 | 10.2 | 8.0 | 17.0 |

### Key Findings
- **Cognitive Breakdowns Replace Tool Mechanics as the Dominant Bottleneck**: As frontier models master structured schema calling and argument syntax, tool-call syntax errors have diminished; nearly two-thirds of failures (63.3%) occur after tools return data.
- **Frontier Regime Shift from Early Termination to Faulty Synthesis**: In models such as Gemini 3.1 Pro Preview, GPT-5.4, and Claude Opus 4.6, premature stopping accounted for 36% to 43% of failures. Newer frontier models (Claude Opus 4.7 and GPT-5.5) successfully suppress early termination to under 4%, but their errors shift downstream to faulty synthesis (rising to 25.0% and 19.8%, respectively), where agents gather necessary tool evidence but fail to accurately synthesize, cross-tabulate, or aggregate findings.
- **Reasoning Policy Mismatch in Deliberative Models**: Despite excelling in math and coding competitions, OpenAI's o3 Pro struggles on real-world MCP tool tasks (44.5% pass rate, averaging 194s). Alarmingly, 40.1% of its failed trajectories contain zero tool invocations, demonstrating that internal chain-of-thought priors frequently suppress tool usage when external grounding is mandatory.
- **Breakthrough of Open-Source Capabilities**: GLM-5.1 achieves a 75.6% pass rate, entering the top tier statistically tied with leading proprietary models such as GPT-5.5, substantially narrowing the historic gap between open-source and proprietary tool agents.
- **Judge and Split Robustness**: Cross-judge evaluation among Gemini 3.1 Pro, GPT-5.4, and Claude Opus 4.6 exhibits tight agreement, with per-model score ranges spanning only 2.1 to 4.6 percentage points. The 500/500 split audit demonstrates consistent rankings across splits, with most models showing modest public-split advantages (+3 to +9 percentage points) and Kimi K2.5 showing a slight private-split advantage (-0.8 pp).

## Highlights & Insights
- **Trajectory-Decoupled Claim Evaluation**: Evaluating against atomic claims grounded in tool evidence rather than gold call sequences protects agent exploration, rewards efficient parallel tool use, and eliminates stylistic grading bias.
- **Systematic 11-Category Failure Attribution**: Moving beyond scalar pass rates, the automated diagnostic pipeline pinpoints root causes across interface and cognitive dimensions, providing actionable guidance for post-training alignment and claim-aware stopping criteria.
- **Production-Grade Sandbox and Distractor Realism**: Grounding 1,000 tasks in 36 live containerized MCP servers alongside semantically confusing distractors reproduces authentic operational challenges, setting an objective standard for real-world agent evaluation.

## Limitations & Future Work
- **Live Ecosystem Drift**: Live services are subject to upstream schema updates, rate limiting, and transient network errors. Although containers are version-pinned and network-regulated, longitudinal reproducibility requires recurring benchmark re-anchoring.
- **Single-Turn English Scope**: The benchmark currently focuses on single-turn English prompts, leaving multi-turn conversational clarification, interactive debugging, and multilingual tool environments for future exploration.
- **Hard Call Budget Bounds**: The fixed 100-call budget caps a small fraction of long-horizon tasks that require iterative error recovery rather than reflecting fundamental reasoning limits.

## Related Work & Insights
- **vs MCP-Universe / Toolathlon**: While prior efforts pioneered real-environment execution, they remained constrained below 250 tasks; MCP-Atlas scales to 1,000 expert tasks via decoupled claim scoring and introduces systematic distractor sets.
- **vs MCPEval / MCP-Bench**: Unlike benchmarks relying on automated synthetic task generation or subjective end-to-end LLM judges, MCP-Atlas enforces five layers of expert quality assurance and objective atomic claim verification.
- **vs BFCL / ToolLLM**: Moving beyond isolated single-function queries, MCP-Atlas evaluates complex multi-step orchestration where 98.6% of tasks require cross-server coordination under realistic MCP specifications.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first 1,000-task, 36-server live MCP benchmark featuring decoupled claim grading and fine-grained 11-mode diagnostics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation of 20 frontier models, three independent LLM judges, Pareto efficiency frontier analysis, and public-private split audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid narrative flow, clear formalization, thorough documentation of container configurations, and rich empirical insights.
- Value: ⭐⭐⭐⭐⭐ Serves as a vital diagnostic instrument and reliable leaderboard for advancing next-generation tool-using agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] MCP-Bench: Benchmarking Tool-Using LLM Agents with Complex Real-World Tasks via MCP Servers](../../ICLR2026/llm_agent/mcp-bench_benchmarking_tool-using_llm_agents_with_complex_real-world_tasks_via_m.md)
- [\[ICLR 2026\] OSWorld-MCP: Benchmarking MCP Tool Invocation in Computer-Use Agents](../../ICLR2026/llm_agent/osworld-mcp_benchmarking_mcp_tool_invocation_in_computer-use_agents.md)
- [\[ICLR 2026\] MCPMark: A Benchmark for Stress-Testing Realistic and Comprehensive MCP Use](../../ICLR2026/llm_agent/mcpmark_a_benchmark_for_stress-testing_realistic_and_comprehensive_mcp_use.md)
- [\[NeurIPS 2026\] PHMForge: Evaluating LLM Agents on Industrial Prognostics through MCP-Native, Algorithm-Grounded Tools](https://en.papernotes.org/NeurIPS2026/llm_agent/phmforge_evaluating_llm_agents_on_industrial_prognostics_through_mcp_native_algo/)
- [\[ACL 2026\] MCP-Flow: Facilitating LLM Agents to Master Real-World, Diverse and Scaling MCP Tools](../../ACL2026/llm_agent/mcp-flow_facilitating_llm_agents_to_master_real-world_diverse_and_scaling_mcp_to.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] SaaS-Bench: Can Computer-Use Agents Leverage Real-World SaaS to Solve Professional Workflows?
description: >-
  [NeurIPS 2026][LLM Agent][Computer-Using Agents] SaaS-Bench constructs an evaluation benchmark of 106 realistic, long-horizon tasks across 23 deployable SaaS systems in 6 professional domains, revealing that frontier models achieve less than a 4% end-to-end task resolution rate due to planning breakdowns, unverified execution, and multi-app error cascades.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Computer-Using Agents"
  - "SaaS Benchmark"
  - "Long-Horizon Workflows"
  - "Cross-Application Coordination"
  - "Error Cascades"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/saas-bench_can_computer-use_agents_leverage_real-world_saas_to_solve_professiona/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/saas-bench_can_computer-use_agents_leverage_real-world_saas_to_solve_professiona/) for clean math rendering, diagrams, and cross-venue search.

# SaaS-Bench: Can Computer-Use Agents Leverage Real-World SaaS to Solve Professional Workflows?

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15777](https://arxiv.org/abs/2605.15777)  
**Code**: [https://github.com/UniPat-AI/SaaS-Bench](https://github.com/UniPat-AI/SaaS-Bench)  
**Area**: LLM Agent  
**Keywords**: Computer-Using Agents, SaaS Benchmark, Long-Horizon Workflows, Cross-Application Coordination, Error Cascades  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/saas-bench_can_computer-use_agents_leverage_real-world_saas_to_solve_professiona/](https://en.papernotes.org/NeurIPS2026/llm_agent/saas-bench_can_computer-use_agents_leverage_real-world_saas_to_solve_professiona/)  

## TL;DR
SaaS-Bench constructs an evaluation benchmark of 106 realistic, long-horizon tasks across 23 deployable SaaS systems in 6 professional domains, revealing that frontier models achieve less than a 4% end-to-end task resolution rate due to planning breakdowns, unverified execution, and multi-app error cascades.

## Background & Motivation
Computer-Using Agents (CUAs) are actively extending large language models beyond text reasoning toward physical action execution within graphical user interfaces, web browsers, and operating systems. However, existing web and GUI agent benchmarks—such as WebArena, VisualWebArena, OSWorld, and WorkArena—often rely on simplified toy sandboxes, isolated single-application setups, or short-horizon interactions spanning only a handful of turns. These configurations drastically underestimate the operational complexity of real-world knowledge work, which inherently features intricate database constraints, asynchronous backend logic, heterogeneous UI patterns, and multi-step state transitions. As a consequence, current academic evaluations systematically overestimate the practical readiness of digital agents for real-world deployment.

In modern enterprise workflows, Software-as-a-Service (SaaS) platforms host the vast majority of critical business processes across finance, customer relationship management, operations, and resource planning. These environments naturally present three defining characteristics: full frontend-backend integration with dynamic state dependencies, multi-system workflows driven by real business rules, and inherently long-horizon procedures frequently requiring over 100 interaction steps. In such systems, actions are tightly coupled with relational database constraints and cross-application information flow. Even when prior efforts touch on enterprise software, they remain confined to a single platform, failing to capture the cross-application context maintenance and multi-step dependencies indispensable to enterprise knowledge work. When an agent exhibits minor semantic misalignments early in an execution chain, those missteps cascade invisibly through relational dependencies, causing catastrophic downstream failures.

To bridge the gap between superficial evaluation benchmarks and realistic, high-value enterprise complexity, assessing CUAs in fully functional, multi-application environments has become imperative. **Core Idea: Construct SaaS-Bench, a benchmark spanning 23 locally deployable open-source SaaS applications across 6 professional domains with 106 long-horizon tasks, and introduce weighted multi-checkpoint verifications to systematically uncover the critical deficiencies of frontier models in planning, state tracking, and error recovery.**

## Method

### Overall Architecture
SaaS-Bench is designed around three foundational principles: environmental authenticity with local containerized reproducibility, professional cross-system workflows, and verifiable long-horizon dependencies. The platform deploys 23 open-source production-grade SaaS systems grouped into 6 occupational domains. A rigorous four-stage synthesis pipeline turns occupational workflows into concrete executable tasks. Evaluated agents interact exclusively through a restricted browser interface without privileged access, while multi-faceted verifiers evaluate system states, structured content, and qualitative artifacts against weighted checkpoints.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural Language Instructions<br/>+ System URLs & Credentials"] --> B["Realistic Deployable SaaS Environments<br/>Dockerized Cluster of 23 SaaS Platforms"]
    B --> C["Four-Stage Task Synthesis Pipeline<br/>Role Seeds → Synthesis Loop → Static & Execution QC"]
    C --> D["Unified Browser-Use Execution Engine<br/>22 Primitive Actions Under Zero-Privilege Sandbox"]
    D --> E["Multi-Faceted Weighted Checkpoints<br/>State Checks + Content Matching + LLM Judges"]
    E --> F["Dual Evaluation Metrics<br/>Strict Resolved Score & Weighted Checkpoint Score"]
```

### Key Designs

**1. Realistic Deployable SaaS Environments: Full Dynamics and Containerized Reproducibility**
Unlike synthetic sandboxes or static DOM scrapes, SaaS-Bench hosts 23 authentic open-source SaaS applications spanning Software Engineering & Project Management, Business Operations & Finance, Healthcare Administration, Team Collaboration & Document Workflow, Artisan Agri-Food Supply Chain, and Independent Media Creation. Each platform is packaged into standalone Docker containers featuring complete frontend-backend logic, relational database schemas, user permissions, and persistent business rules. To seed meaningful enterprise context, the benchmark extracts database SQL schemas and conducts semantic data population—combining LLM-generated business records with curated real-world public open-source datasets. Before each evaluation run, all environments reset to a locked, predefined initial state, ensuring robust evaluation across models without cross-task state contamination.

**2. Four-Stage Task Synthesis Pipeline: Professional Role Modeling with Human-in-the-Loop Quality Control**
To guarantee that tasks mirror genuine occupational responsibilities rather than randomly sampled UI clicks, SaaS-Bench adopts a rigorous four-stage pipeline. In Stage I (Task Seed and Role Definition), typical roles such as finance operators, healthcare admins, and project managers are instantiated with workflow goals, required multi-app dependencies, and verification needs. Stage II (Task Synthesis Loop) implements an iterative Builder-Challenger-Refiner loop: Claude Opus 4.6 serves as the LLM Builder generating template scenarios and instantiated environment bindings, while human domain experts challenge ambiguities, executability, and multimodal necessity. Stages III and IV enforce static quality auditing (penalizing anti-patterns like CRM dumping grounds, specification overflow, or fake multimodality) and manual execution checks alongside programmatic verification scripts. This multi-layered filtering rejected 55% of candidates, culminating in 106 final tasks where 93.4% span two or more SaaS platforms with an average trajectory length exceeding 100 interaction steps.

**3. Unified Browser-Use Execution Engine: Zero-Privilege Black-Box UI Interaction**
All evaluated agents interface with the SaaS suite through a unified browser automation protocol powered by `browser-use`. Agents receive only the natural language task directive, application entry URLs, and standard user credentials. Crucially, direct backend access—including database connections, RESTful APIs, underlying shell execution, and verifier source codes—is disabled, as is raw JavaScript injection via `evaluate`. The interaction space is strictly confined to 22 primitive browser operations (such as `click`, `input`, `send_keys`, `scroll`, `select_dropdown`, `upload_file`, `switch`, `wait`, and `done`) alongside local scratchpad file operations. Agents must observe the rendered viewport screenshot and accessibility DOM tree, navigating complex interactive layouts, dynamic popups, and asynchronous loading states precisely like a human professional.

**4. Multi-Faceted Weighted Checkpoints: Distinguishing Strict Completion from Partial Progress**
Long-horizon multi-system workflows cannot be adequately assessed by a single binary success flag, as minor errors at terminal steps would obscure substantial upstream achievements. SaaS-Bench deconstructs each task into an ensemble of weighted checkpoints classified into three verification paradigms: State-Check (direct database inspection, backend API state validation, numerical threshold tolerance, file existence, and outbound messaging checks), Content-Check (regex pattern matching and structural document extraction), and LLM-Judge (vision-language scoring of creative or open-ended visual/textual outputs). These yield two complementary evaluation metrics:

$$
\text{Resolved Score} = \prod_{i=1}^{N} \mathbb{I}(\text{Checkpoint}_i = \text{Pass})
$$

$$
\text{Checkpoint Score} = \frac{\sum_{i=1}^{N} w_i \cdot \mathbb{I}(\text{Checkpoint}_i = \text{Pass})}{\sum_{i=1}^{N} w_i}
$$

where $N$ is the total number of checkpoints in the task, and $w_i$ denotes the assigned business importance weight for checkpoint $i$. The Resolved Score enforces zero-defect end-to-end completion, whereas the Checkpoint Score captures fine-grained incremental progress throughout extended workflows.

## Key Experimental Results

### Main Results
14 representative proprietary and open-weights frontier LLM-based agent systems were evaluated under standardized zero-privilege conditions across all 106 tasks.

| Model | Avg. Steps | Text Domain Score (%) | Multimodal Domain Score (%) | Resolved Score (%) | Overall Checkpoint Score (%) |
|---|---|---|---|---|---|
| Claude Opus 4.7 | 175 | 42.8 | 46.3 | **3.8** | **43.9** |
| GPT-5.5 High | 200 | 42.1 | 47.6 | 1.9 | 43.8 |
| Claude Opus 4.6 | 257 | 40.7 | 48.7 | 1.9 | 43.2 |
| GPT-5.4 High | 252 | 33.0 | 46.1 | **3.8** | 37.0 |
| Kimi K2.6 | 269 | 30.1 | 43.5 | 0.9 | 34.1 |
| Qwen 3.6 Plus | 249 | 23.1 | 45.5 | 1.9 | 29.9 |
| Kimi K2.5 | 270 | 23.6 | 37.0 | 0.0 | 27.7 |
| Gemini 3.1 Pro | 140 | 20.6 | 42.4 | 0.0 | 27.1 |
| Doubao Seed 2.0 Pro | 216 | 19.8 | 44.2 | 1.9 | 27.1 |
| Gemini 3.5 Flash High | 324 | 17.6 | 36.5 | 0.9 | 23.3 |
| Claude Sonnet 4.6 | 155 | 18.7 | 33.9 | 0.9 | 23.3 |
| DeepSeek V4 Pro (Text-only) | 236 | 21.5 | — | 1.4 | — |
| GLM-5.1 (Text-only) | 166 | 17.4 | — | 0.0 | — |
| MiniMax M2.7 (Text-only) | 256 | 15.8 | — | 0.0 | — |

### Ablation & Diagnostic Analyses
Ablation across sampling attempts (Pass@k), structural task complexity, and trajectory position illustrates the underlying failure dynamics.

| Diagnostic Dimension | Configuration / Segment | Typical Metric (Opus 4.6 / Frontier) | Key Empirical Mechanism |
|---|---|---|---|
| Repeated Trials (Pass@k) | k=1 (single-run baseline) | Overall score ~43.2% | Susceptible to early stochastic missteps and execution deadlocks |
| Repeated Trials (Pass@k) | k=2 (best of 2) | Relative gain ~+5.2 pp | Retrying circumvents local UI interaction and navigation traps |
| Repeated Trials (Pass@k) | k=3 (best of 3) | Cumulative gain ~+8.0 pp | Significant variance across runs; cannot bridge systemic long-horizon gaps |
| Cross-App Complexity | 1 SaaS application | Average checkpoint score ~53% | Localized state context; avoids cross-system entity synchronization |
| Cross-App Complexity | ≥3 SaaS applications | Average score plunges to <20% | Cross-system key alignment and relational propagation breakdown |
| Checkpoint Position Decay | Early Checkpoints | Pass rate reaches ~65% | High initial fidelity during standard authentication and initial form-filling |
| Checkpoint Position Decay | Late Checkpoints | Pass rate drops to <25% | Attention dilution, accumulated context drift, and uncorrected prior faults |

### Key Findings
- **Severe Collapse in Strict End-to-End Task Resolution**: Even the most capable models (Claude Opus 4.7 and GPT-5.4 High) resolve only 3.8% of tasks end-to-end, with the majority scoring under 2% and several frontier models achieving 0.0%. Current CUAs remain incapable of autonomously completing production-grade enterprise workflows.
- **The Fragility Principle of Long-Horizon Execution**: The sharp divergence between checkpoint scores (23%–44%) and resolved scores (<4%) highlights multiplicative fragility. Mathematically, across $N$ sequential independent subgoals with pass probability $p$, overall success scales as $p^N$. In realistic SaaS tasks featuring 10 to 20 checkpoints, even an exceptional per-checkpoint pass rate of $p=0.95$ yields only $0.95^{12} \approx 0.54$ resolution probability. A single missed date or invalid status prevents end-to-end task completion.
- **Silent Entity Misclassification and Multi-App Error Cascades**: In multi-system tasks (e.g., bridging Twenty CRM, BigCapital accounting, and Pretix ticketing), models frequently misclassify entity types due to ambiguous UI selectors (e.g., entering personal name details alongside a company name in BigCapital, causing an individual client to be created rather than a corporate customer). Because all downstream invoices, payments, and ledger entries attach to the customer entity as a primary key, downstream queries return empty, silently erasing up to 30% of total task points.
- **Absent Re-Verification and Confident Hallucination**: Trajectory auditing reveals that agents lack a closed-loop verification mechanism. When an agent spots an incorrect form value (e.g., an invoice date mismatch), it attempts a correction but moves on without re-reading the rendered DOM to confirm that the update persisted. At task completion, the agent confidently claims that all parameters were successfully submitted, confusing internal intent with actual system state.

## Highlights & Insights
- **Shifting Beyond Toy Environments to True Enterprise SaaS Complexity**: Rather than relying on synthetic forms or isolated mock websites, SaaS-Bench deploys 23 production-grade open-source enterprise systems. This forces agents to navigate genuine relational database schemas, mandatory foreign-key dependencies, and complex interactive components (such as Kanban boards and financial ledgers).
- **Decoupling Raw Step Count from Action Efficiency**: Action volume is not synonymous with capability. Gemini 3.5 Flash High consumed an average of 324 steps yet scored only 23.3%, while Claude Opus 4.7 achieved the benchmark-leading score of 43.9% in just 175 steps. Superior agent performance depends on high-yield trajectory planning rather than prolonged unguided trial-and-error.
- **Pioneering Closed-Loop Verification Architectures for Future CUAs**: The findings prove that open-loop execution is fundamentally flawed in real-world software. Future CUA architectures must integrate explicit state verification loops and self-auditing routines to check intermediate system states before committing downstream actions.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Constructing high-fidelity tasks through human expert loops constrained the dataset to 106 tasks. Expanding task volume and incorporating more niche enterprise workflows remains an ongoing endeavor. Additionally, the benchmark currently relies exclusively on the `browser-use` execution layer, without comparing against native OS screen-coordinate clickers or hybrid API drivers.
- **Additional Observations**: Disabling JavaScript execution was necessary for evaluation standardization and reproducibility, but human operators routinely mix shell commands, web APIs, and GUI actions. Restricting agents to pure UI form-filling exacerbates interaction fatigue and increases stochastic navigation failures.
- **Future Directions**: Developing hierarchical agent frameworks (e.g., a high-level strategic verifier coupled with a low-level browser executor) and persistent relational entity trackers to maintain context across disparate SaaS tools.

## Related Work & Insights
- **vs WebArena / VisualWebArena**: While earlier interactive benchmarks pioneered live website evaluation, they focused primarily on short-horizon consumer platforms (e.g., Reddit, eCommerce) where single tasks take 10–30 steps. SaaS-Bench targets B2B SaaS workflows where 93.4% of tasks require cross-application synchronization across an average of over 100 interaction steps.
- **vs WorkArena / WorkArena++**: While WorkArena evaluated enterprise tasks within ServiceNow, it remained confined to a single vendor ecosystem. SaaS-Bench orchestrates 23 heterogeneous SaaS platforms across 6 distinct industries, testing an agent's ability to adapt across completely different UI schemas, terminology, and backend models.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first multi-application, long-horizon CUA benchmark grounded in 23 deployable enterprise SaaS platforms.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensively tests 14 frontier models, conducts Pass@k analyses, maps failure distributions, and presents rigorous case-study autopsies.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant mathematical characterization of the Fragility Principle, and sharp architectural insights.
- Value: ⭐⭐⭐⭐⭐ Provides a vital reality check for autonomous computer-use agents, clearly charting the path toward reliable enterprise deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CAMELS Can Use Computers Too: System-Level Security for Computer Use Agents](camels_can_use_computers_too_system_level_security_for_computer_use_agents.md)
- [\[NeurIPS 2026\] Is Agentic AI Ready for Real-World Hardware Engineering? A Deep Dive with Phoenix-bench](https://en.papernotes.org/NeurIPS2026/llm_agent/is_agentic_ai_ready_for_real_world_hardware_engineering_a_deep_dive_with_phoenix/)
- [\[NeurIPS 2026\] Computer Use at the Edge of the Statistical Precipice](https://en.papernotes.org/NeurIPS2026/llm_agent/computer_use_at_the_edge_of_the_statistical_precipice/)
- [\[NeurIPS 2026\] $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?](chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_.md)
- [\[NeurIPS 2026\] EvoCUA: Evolving Computer Use Agents via Learning from Scalable Synthetic Experience](evocua_evolving_computer_use_agents_via_learning_from_scalable_synthetic_experie.md)

</div>

<!-- RELATED:END -->

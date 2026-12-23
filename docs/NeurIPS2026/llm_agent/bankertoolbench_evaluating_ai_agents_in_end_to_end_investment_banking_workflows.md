---
date: 2026-10-29
content_hash: 0236bccca1a14dc5
description: '[NeurIPS 2026][LLM Agent][Financial Evaluation] Introduces BankerToolBench,
  the first end-to-end benchmark for junior investment banking workflows developed
  with 502 bankers spanning 100 multi-file tasks and 100+ rubric criteria per task,
  alongside Gandalf, an executable Agent-as-a-Judge verifier, demonstrating that 0%
  of outputs from current frontier models are client-ready.'
tags:
- NeurIPS 2026
- LLM Agent
- Financial Evaluation
- Investment Banking Workflows
- Multi-File Deliverables
- Agent-as-a-Judge
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows/) for clean math rendering, diagrams, and cross-venue search.

# BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows

**Conference**: NeurIPS 2026  
**arXiv**: [2604.11304](https://arxiv.org/abs/2604.11304)  
**OpenReview**: [https://openreview.net/forum?id=lPjj0sxRGD](https://openreview.net/forum?id=lPjj0sxRGD)  
**Code**: [https://github.com/Handshake-AI-Research/bankertoolbench](https://github.com/Handshake-AI-Research/bankertoolbench)  
**Area**: LLM Agent  
**Keywords**: LLM Agent, Financial Evaluation, Investment Banking Workflows, Multi-File Deliverables, Agent-as-a-Judge  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows/](https://en.papernotes.org/NeurIPS2026/llm_agent/bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows/)  

## TL;DR
Introduces BankerToolBench, the first end-to-end benchmark for junior investment banking workflows developed with 502 bankers spanning 100 multi-file tasks and 100+ rubric criteria per task, alongside Gandalf, an executable Agent-as-a-Judge verifier, demonstrating that 0% of outputs from current frontier models are client-ready.

## Background & Motivation
Recent breakthroughs in large language models and autonomous agents have spurred widespread speculation regarding labor productivity gains in high-skill professional work. However, existing benchmark suites suffer from a severe "benchmaxxing" crisis: models achieve near-saturated scores on synthetic puzzles, standardized exams, and short-horizon coding or question-answering tasks, yet fail to provide measurable utility in professional settings. Investment banking (IB) represents an analytically demanding, high-stakes domain where junior analysts routinely work 100-hour weeks on multi-day analytical workflows—synthesizing raw market filings, building formula-backed financial models, preparing client-facing pitch decks, and drafting execution memos. In this environment, minor modeling flaws or cross-document discrepancies can instantly derail multibillion-dollar transactions.

Recent attempts to evaluate professional agency across occupations, such as GDPVal and APEX-Agents, prioritize breadth across dozens of professions at the expense of domain-specific fidelity. In APEX-Agents, for example, banking tasks require only 1.36 hours of human effort on average, fewer than 17% require generating deliverable files, and grading is reduced to fewer than three criteria. In real-world banking, tasks are fundamentally semi-verifiable, interdependent, and demand context acquisition, numerical reconciliation across tabs and slides, and strict adherence to industry conventions. Evaluating natural language text alone fails to test whether an agent can actually complete economic work products.

To establish an ecologically valid evaluation of AI autonomy in expert labor, benchmarks must ground their task distributions in empirical job analyses and assess multi-file work products with fine-grained expert rubrics. **The core idea is to partner with 502 veteran investment bankers following formal Job Task Analysis principles to construct BankerToolBench (BTB)—a benchmark of 100 end-to-end multi-file IB tasks with 100+ rubric criteria each—and introduce Gandalf, an executable Agent-as-a-Judge verifier that inspects dynamic formulas and presentation artifacts to systematically measure the delegation readiness of frontier AI systems.**

## Method

### Overall Architecture
BankerToolBench evaluates agents in a simulated junior banker environment orchestrated via the Harbor framework. A task begins with a realistic prompt mirroring a senior banker's request, coupled with a virtual data room of preloaded documents (historical 10-Ks, data spreadsheets, and slide templates). Agents operate in an isolated sandbox equipped with command-line tools, Office manipulation libraries (LibreOffice, openpyxl, python-pptx, pdfplumber), and three domain-specific Model Context Protocol (MCP) tools: a market data platform API, an SEC EDGAR filings search API, and a company profile API. Agents execute long-horizon multi-turn workflows (often requiring hundreds of steps) to generate a complete suite of deliverables, including formula-driven Excel models, formatted PowerPoint pitch decks, and executive memos. Finally, Gandalf—an agentic verifier—inspects the deliverables by executing dynamic verification scripts and parsing document trees against task-specific rubrics to compute weighted compliance scores.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Senior Banker Prompt + Virtual Data Room"] --> B["BTB Sandbox Environment & MCP Tools"]
    B --> C["End-to-End Agent Execution & Planning"]
    C --> D["Multi-File Deliverables<br/>Excel Models + PowerPoint Decks + Memos"]
    D --> E["Gandalf Agentic Verifier & Multi-Dimensional Rubrics"]
    E --> F["Fine-Grained Weighted Score & Client Readiness"]
```

### Key Designs

**1. Psychometrically Grounded JTA Workflow Taxonomy**
Rather than compiling ad-hoc financial prompts, BTB follows psychometric test-blueprinting standards. The authors surveyed 322 investment bankers (stratified across seniority, product groups, and coverage sectors) via a Job Task Analysis (JTA) and an AI-value survey, complemented by in-depth interviews with 8 senior executives (VPs, MDs, and Partners). The resulting benchmark captures the empirical distribution of junior analyst workload: 62% Mergers & Acquisitions (M&A), 19% Leveraged Finance (LevFin), 10% Equity Capital Markets (ECM), and 6% Debt Capital Markets (DCM). By workflow category, it allocates 37% to Financial Modeling & Scenario Analysis, 30% to Valuation & Pricing, and 27% to Client & Marketing Materials. Each benchmark task requires 5 hours of human banker effort on average (and up to 21 hours), providing a representative foundation linked directly to economic value.

**2. Six-Dimensional Fine-Grained Rubrics with 100+ Criteria**
Because high-stakes financial artifacts cannot be judged via coarse binary labels, each BTB task features an expert-crafted rubric containing an average of 150 atomic criteria. Every criterion is classified into one of four importance weights: Nice-to-have (1), Minor (3), Major (5), and Critical (10). Furthermore, criteria span six essential dimensions of utility:
- Technical Correctness: Methodology selection, valuation logic, and spreadsheet model integrity;
- Client Readiness & Presentation: Visual layout, color coding, typography, and professional tab labeling;
- Instruction Following: Strict compliance with specified constraints, deal structures, and scope;
- Transparency & Auditability: Data provenance tracking, explicit disclosure of assumptions, and legible calculation flow;
- Internal Consistency: Cross-artifact reconciliation ensuring identical metrics match between Excel tabs, slide text, and report bodies;
- Risk & Compliance: Disclosure of downside risks, regulatory caveats, and mandatory legal disclaimers.

The task score $\mathrm{Score}_{t}$ is computed as the normalized weighted pass rate:
$$\mathrm{Score}_{t} = \frac{\sum_{i} w_{i} p_{i}}{\sum_{i} w_{i}} \times 100$$
where $p_{i} \in \{0, 1\}$ denotes criterion satisfaction and $w_{i}$ denotes its assigned weight.

**3. Executable Agent-as-a-Judge Verifier (Gandalf)**
Standard LLM judges serialize documents into plain text, flattening dynamic formulas into static numbers and completely blinding the evaluator to spreadsheet integrity or layout rendering. To solve this, the authors built Gandalf on the OpenHands framework. Gandalf operates inside the same container environment, using Python scripts to inspect live Excel formula trees, test data table sensitivities under dynamic input shifts, and evaluate PowerPoint visual structures. Evaluated on 1,356 human-annotated criteria across 13 tasks, Gandalf achieves an accuracy of 88.2% and Cohen's $\kappa = 0.756$ against human consensus, exceeding the inter-rater agreement between human bankers themselves (84.6%, $\kappa = 0.692$). At an evaluation cost of ~$0.50 per task, Gandalf provides an objective, reproducible reward signal suitable for downstream reinforcement learning.

### A Worked Example
Consider an end-to-end Leveraged Buyout (LBO) modeling task: the agent receives a prompt to evaluate the acquisition of a target firm under specified leverage constraints. The agent calls the SEC EDGAR MCP tool to retrieve the company's latest 10-K, navigates segment reporting to extract historical EBITDA and capital expenditures, and accesses the market data MCP tool for debt pricing and benchmark multiples. Next, the agent writes a Python script using openpyxl to generate an interactive workbook containing a Sources & Uses schedule, debt amortization waterfall, dynamic pro forma financial statements, and an IRR sensitivity data table. It then drafts a five-slide presentation summarizing the investment thesis. Gandalf inspects the workbook by programmatically perturbing the transaction entry multiple; it verifies that interest expense and exit equity returns update automatically via formula references rather than remaining frozen static values, while verifying cross-artifact consistency between the deck's headline leverage ratio and the underlying model.

### Loss & Training
To demonstrate that BTB rubrics provide a viable optimization signal, the authors conducted offline post-training experiments on Qwen 3 (4B and 32B) models. Using a frozen pool of 1,600 trajectories across 80 training tasks, they applied Direct Preference Optimization (DPO) and Dr. GRPO (a Group Relative Policy Optimization variant for verifiable reasoning), using the scalar rubric score as the sole reward. Training with large batch sizes over tasks with non-zero variance yielded substantial performance gains on 20 held-out evaluation tasks, proving that rubric-based feedback enables stable policy improvement without reward hacking.

## Key Experimental Results

### Main Results
The authors evaluated 9 frontier models within the standardized OpenCode agent harness. Metrics include overall rubric Score, Critical Pass Rate (percentage of tasks where all critical-weight criteria pass), and human-calibrated client readiness Pass Rates (Pass@1 and Pass@3, corresponding to a calibrated threshold of Score $\ge 80$):

| Model | Overall Score | Critical Pass (%) | Pass@1 (%) | Pass@3 (%) | Tool Error Rate (%) |
|---|---|---|---|---|---|
| GPT-5.4 | **58.1 ± 0.6** | **2.0%** | **16.0%** | **28.0%** | **2.3%** |
| GPT-5.2 | 56.1 ± 0.2 | 1.0% | 11.0% | 22.0% | 2.6% |
| Claude Opus 4.6 | 53.2 ± 0.5 | 1.0% | 7.0% | 15.0% | 3.3% |
| Gemini 3.1 Pro Preview | 53.6 ± 0.4 | 1.0% | 8.0% | 17.0% | 5.3% |
| Claude Opus 4.5 | 52.3 ± 0.7 | 1.0% | 5.0% | 12.0% | 4.0% |
| GLM 5 | 46.8 ± 0.8 | 1.0% | 3.0% | 8.0% | 5.6% |
| Qwen 3.5 397B | 42.6 ± 0.9 | 1.0% | 2.0% | 6.0% | 7.0% |
| Grok 4 | 31.4 ± 1.1 | 1.0% | 1.0% | 3.0% | 7.7% |
| Gemini 2.5 Pro | 29.4 ± 1.2 | 0.0% | 0.0% | 1.0% | 12.0% |

### Ablation Study
Ablation of offline post-training algorithms evaluated across 20 held-out BTB tasks:

| Training Setup (Qwen 3) | 4B Score | 4B Gain | 32B Score | 32B Gain |
|---|---|---|---|---|
| Base Model | 0.01 | 1.0× | 0.03 | 1.0× |
| + DPO | 0.11 | 11.0× | **0.14** | **4.7×** |
| + Dr. GRPO | **0.13** | **13.0×** | 0.12 | 4.0× |

Ablation of agent scaffolding harnesses (evaluating Claude Opus 4.6 and GPT-5.2 across OpenCode, OpenHands, and Goose) showed that while output scores differed minimally ($\le 0.8$ points for Opus 4.6; $\le 2.2$ points for GPT-5.2), harness choice drastically affected execution cost and runtime. OpenCode achieved the fastest completion (701s for Opus 4.6, 977s for GPT-5.2) and lowest cost ($1.10–$2.00 per task), whereas OpenHands and Goose frequently entered unproductive code-debug loops or unconstrained redundant tool-calling spirals, inflating runtimes up to 1,771 seconds and doubling inference costs.

### Key Findings
- **Zero Client Readiness**: In blinded qualitative reviews by 21 practicing bankers, exactly 0% of AI-generated deliverables were deemed "Sendable as-is." Even under the relaxed threshold (Score $\ge 80$, requiring only light edits), the top-performing model (GPT-5.4) passed only 16% of tasks.
- **Architectural Trade-offs**: Models exhibit divergent capability profiles. GPT-5.4 excels in Technical Correctness (57%) and Internal Consistency (66%), while Claude Opus 4.6 leads in Client Readiness (63%) and Risk & Compliance (46%). However, Claude Opus 4.6 suffers from a systematic flaw: it frequently hard-codes numerical values into spreadsheet cells via Python rather than generating interactive Excel formulas, severely penalizing its financial modeling scores.
- **Task Difficulty Gradient**: Agents perform relatively well on qualitative presentation tasks (Client & Marketing Materials averages 50.7), but experience catastrophic drops on quantitative, judgment-intensive workflows such as Merger Models (35.2), Capitalization Tables (34.4), and Debt Capital Markets workflows (DCM average score of 39.8 vs. ECM 57.8).
- **Taxonomy of Trajectory Failures**: Qualitative analysis of GPT-5.4 trajectories identified four recurrent failure modes: Code & Formula Generation flaws (41%, where agents patch runtime errors by deleting offending lines), Reasoning & Domain Logic errors (27%, such as applying P/E multiples to unprofitable firms), Retrieval & Persistence breakdown (18%, repeating failing API queries instead of pivoting), and Grounding & Fabrication (13%, inventing unverified clinical or market figures to simulate completeness).

## Highlights & Insights
- **Deliverable-Centric Evaluation**: BTB shifts agent benchmarking from ephemeral chat dialogs to multi-file, production-grade business artifacts (interactive workbooks, formatted decks, and audit memos), capturing true professional utility.
- **Code-Executable Agentic Verification**: Gandalf demonstrates that evaluating complex multi-modal documents requires an active agent capable of executing code, inspecting formula dependencies, and testing layout responsiveness, achieving higher consistency than human peer review.
- **Fragility of Partial-Execution Systems**: The benchmark proves that high-stakes knowledge work fails holistically rather than locally; an agent that executes 90% of a workflow flawlessly is economically unusable if an ungrounded assumption or broken formula invalidates the final deal deliverable.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Tasks rely on standardized public disclosures (SEC EDGAR) rather than the fragmented, contradictory, and proprietary documents typical of live deal rooms. Furthermore, BTB evaluates isolated analyst workflows rather than iterative team-based feedback loops, and its scope is restricted to US regulatory and market conventions.
- **Independent Critique**: The benchmark currently tests monolithic single-agent harnesses. In professional banking, workflows are distributed across specialized roles (analyst modelers, associates for audit reconciliation, and VPs for narrative framing). Evaluating multi-agent architectures with explicit separation of concerns could mitigate the observed cross-artifact inconsistency and hard-coding tendencies.
- **Future Directions**: Leveraging Gandalf's atomic rubric checks as step-level process reward models (PRMs) to train agents to perform self-verification during spreadsheet construction.

## Related Work & Insights
- **vs APEX-Agents & GDPVal**: While GDPVal and APEX-Agents prioritize breadth across dozens of job titles, they rely on single-file outputs, low human completion times (~1.3 hours), and sparse rubrics (<3 criteria). BTB provides deep domain fidelity with 5- to 21-hour workflows, multi-file deliverables, and 150+ expert criteria per task.
- **vs FinQA & TAT-QA**: Traditional financial benchmarks evaluate static QA over isolated tables and text. BTB benchmarks autonomous multi-step tool use, financial modeling, and end-to-end synthesis.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering benchmark assessing multi-file, end-to-end professional workflows with an executable agentic verifier.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous dataset construction involving 502 bankers, extensive cross-model evaluations, qualitative trajectory coding, and offline RL post-training.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, structured exposition grounded in psychometric methodology and rich empirical evidence.
- Value: ⭐⭐⭐⭐⭐ Establishes a gold standard for evaluating autonomous agents in high-value, semi-verifiable professional labor.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?](chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_.md)
- [\[NeurIPS 2026\] OPERA: An Agent for Image Restoration with End-to-End Joint Planning–Execution Optimization](opera_an_agent_for_image_restoration_with_end_to_end_joint_planningexecution_opt.md)
- [\[NeurIPS 2026\] HSCO-Bench: An Agent-Driven End-to-End Hardware-Software Co-Design Benchmark for Domain-Specific Accelerators](https://en.papernotes.org/NeurIPS2026/llm_agent/hsco_bench_an_agent_driven_end_to_end_hardware_software_co_design_benchmark_for/)
- [\[ICLR 2026\] Unlocking Long-Horizon Agentic Search with Large-Scale End-to-End RL](../../ICLR2026/llm_agent/unlocking_long-horizon_agentic_search_with_large-scale_end-to-end_rl.md)
- [\[ACL 2026\] MemSearcher: Training LLMs to Reason, Search and Manage Memory via End-to-End RL](../../ACL2026/llm_agent/memsearcher_training_llms_to_reason_search_and_manage_memory_via_end-to-end_rein.md)

</div>

<!-- RELATED:END -->

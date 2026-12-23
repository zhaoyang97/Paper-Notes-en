---
title: >-
  [Paper Note] LLM-based Multi-Agent Blackboard System for Information Discovery in Data Science
description: >-
  [NeurIPS 2026][llm_agent][Blackboard Architecture] A decentralized multi-agent blackboard framework where a main agent broadcasts requests and autonomous sub-agents volunteer responses, outperforming master-slave baselines by 13%-57% in data lake discovery.
tags:
  - NeurIPS 2026
  - llm_agent
  - Blackboard Architecture
  - Multi-Agent Collaboration
  - Data Discovery
date: 2026-10-26
content_hash: a8caf6fdc3ce9f91
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/llm_based_multi_agent_blackboard_system_for_information_discovery_in_data_scienc/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/llm_based_multi_agent_blackboard_system_for_information_discovery_in_data_scienc/) for clean math rendering, diagrams, and cross-venue search.

# LLM-based Multi-Agent Blackboard System for Information Discovery in Data Science

**Conference**: NeurIPS 2026  
**arXiv**: [2510.01285](https://arxiv.org/abs/2510.01285)  
**Area**: LLM Agent  
**Keywords**: Blackboard Architecture, Multi-Agent Collaboration, Data Discovery, Data Science, Autonomous Volunteer Mechanism  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/llm_based_multi_agent_blackboard_system_for_information_discovery_in_data_scienc/](https://en.papernotes.org/NeurIPS2026/llm_agent/llm_based_multi_agent_blackboard_system_for_information_discovery_in_data_scienc/)  

## TL;DR
Addressing the context-window saturation of single agents and the rigid task-assignment bottlenecks of master-slave multi-agent systems in heterogeneous data lakes, this paper introduces a decentralized blackboard multi-agent system where a central coordinator broadcasts requirements and specialized helper agents volunteer solutions based on local data understanding, achieving 13%–57% relative gains in end-to-end task completion and up to 9% higher file discovery F1 scores.

## Background & Motivation
Recent advancements in large language models (LLMs) have substantially expanded their applicability to automated code generation and data analysis. However, prevailing research predominantly operates under an idealized assumption where clean, well-curated, and directly aligned datasets are provided upfront. In real-world enterprise and scientific data science, practitioner effort is overwhelmingly dominated by the preliminary phase of locating relevant data within large, heterogeneous data lakes containing thousands of loosely organized, poorly documented files across various scientific and tabular formats. Without accurately identifying and loading the ground-truth data sources, all subsequent downstream analytics, feature engineering, and statistical modeling are fundamentally obstructed.

Current methodologies tackling data lakes suffer from severe architectural limitations. Single-agent systems attempt to append all candidate schemas or contents into the model's prompt, which rapidly exhausts the context window and induces catastrophic attention degradation due to overwhelming noise. While Retrieval-Augmented Generation (RAG) offers an alternative by pre-filtering files, dense vector retrievers trained on plain text fail notoriously when evaluating tabular schemas, column distributions, and specialized scientific file formats such as NetCDF, NPZ, or multi-sheet workbooks. Conversely, multi-agent frameworks predominantly adopt a centralized master-slave orchestration paradigm, requiring a single controller to maintain an exact mental model of every subordinate agent's domain expertise and explicitly route tasks. In open-world data lakes, subordinate knowledge boundaries are dynamic and opaque to the coordinator; this rigid routing leads to assignment ambiguity, brittle execution of erroneous coordinator directives, and compounding downstream failures.

To resolve this fundamental tension in centralized coordination, this paper draws inspiration from the classic AI blackboard architecture: rather than forcing the coordinator to know who can solve what, the system decouples task declaration from execution capability. **Core idea: abandon rigid centralized task routing in favor of a decentralized blackboard multi-agent paradigm where a main agent posts information requests to a shared board, and autonomous helper agents managing data partitions or external search volunteer responses based on self-evaluated competence.**

## Method

### Overall Architecture
The system models the data science problem-solving pipeline over a data lake $\mathbb{D}=\{d_i\}_{i=1}^N$ given a query $q$ as an asynchronous decentralized collaboration between a main agent $\pi_m$ and a set of helper agents $\Pi_{\text{helper}}$ mediated by a shared blackboard $\beta$. The pipeline consists of two primary operational phases: an offline semantic clustering and schema profiling stage over the data lake, followed by an online ReAct-based problem-solving loop. The main agent broadcasts information requirements to the blackboard without targeting specific subordinates; helper agents independently inspect requests, formulate executable loading code and preprocessing recipes, and write their outputs to an isolated response board $\beta_r$ for synthesis and sandboxed Python execution by the main agent.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["User Query q + Data Lake D"] --> B["Data Lake Semantic Partitioning & Subordinate Profiling<br/>Filename/E5 embedding clustering and schema inspection"]
    B --> C["Main Agent Planning & Reasoning<br/>ReAct cycle: goal decomposition and requirement identification"]
    C --> D["Decentralized Blackboard Broadcast & Volunteer Mechanism<br/>Post structured information requests to shared board"]
    D --> E{"Subordinate Agents Self-Evaluate Feasibility"}
    E -->|Cluster Data Match| F["File Agents Submit File Paths, Load Code & Schemas"]
    E -->|External Knowledge Needed| G["Search Agent Retrieves Web Docs & Algorithmic Background"]
    E -->|Irrelevant / Incompetent| H["Remain Silent (No distracting noise)"]
    F --> I["Isolated Response Board Aggregation<br/>Prevents cross-agent anchoring bias; delivers only to Main Agent"]
    G --> I
    I --> J["Main Agent Integrates Candidates & Generates Python Program"]
    J --> K{"Interactive Sandbox Execution"}
    K -->|Runtime Error / Missing Data| C
    K -->|Execution Success| L["Output Final Executable Program p & Answer"]
```

### Key Designs

**1. Decentralized Blackboard Broadcast & Volunteer Mechanism: Eliminating Centralized Task-Routing Bottlenecks**

Addressing the breakdown of centralized master-slave orchestrators that lack complete visibility over dynamic sub-agent knowledge bases, this mechanism completely eliminates top-down task assignment. The main agent $\pi_m$ operates under the ReAct framework across five atomic actions: Planning, Reasoning, Executing Code, Requesting Help, and Answering. When encountering data gaps or algorithmic uncertainties during reasoning, the main agent formulates an information request $r$ specifying expected columns, data types, and interpretation goals, broadcasting it onto the shared blackboard $\beta$ without directing any specific worker. Helper agents continuously monitor $\beta$ and independently assess whether their assigned data partitions or tools can satisfy the criteria. Competent agents voluntarily submit concrete data-loading plans, while non-matching agents remain completely silent. This eliminates the need for the central controller to maintain fragile mental models of sub-agent specializations and naturally scales to large numbers of distributed workers.

**2. Data Lake Semantic Partitioning & Subordinate Profiling: Mitigating Context Saturation and Heterogeneous Noise**

To prevent single-agent context exhaustion and noise vulnerability when confronting thousands of heterogeneous files, the data lake $\mathbb{D}$ is partitioned offline into $C$ cohesive subsets $\mathbb{D}_1, \dots, \mathbb{D}_C$ using LLM filename categorization (Gemini 2.5 Pro) or semantic content embeddings (E5-Large with KMeans). Each partition is assigned to an autonomous file agent $\pi_{f_i}$. During an offline initialization step, each file agent performs selective structural profiling using format-aware inspectors—extracting header rows and data types from CSVs and spreadsheets via Pandas, parsing vector layers from GeoPackages, reading metadata dictionaries from NPZ arrays, and extracting global attributes from CDF files. Through this offline inspection, the file agent constructs a compact mental summary of its cluster's schema. When an online request matches, the file agent immediately supplies accurate file paths, optimized Python data-loading snippets, and transformation recommendations, sheltering the main agent from massive raw file dumps.

**3. Specialized Search Agent & Isolated Response Board: Bridging External Knowledge Gaps and Shielding Groupthink**

Scientific discovery tasks frequently require external algorithmic knowledge or domain standards (such as wildfire danger indices or astronomical ephemeris formulas) absent from local data files. The system incorporates a dedicated search agent $\pi_s$ into the helper pool that exclusively monitors requests for general concepts and domain knowledge, strictly decoupled from local file retrieval. Operating over a configured search engine across up to $T_{\text{search}}=3$ iterative query turns, it extracts and distills web documentation using BeautifulSoup into formal algorithmic guidance. Furthermore, to prevent cascading confirmation bias and anchoring effects among helper agents, sub-agent responses are never posted back to the public blackboard $\beta$. Instead, they are routed to an isolated response board $\beta_r$, which is exclusively readable by the main agent. This structural decoupling ensures that every helper agent reasons with full epistemic independence.

### A Worked Example
Consider a biomedical task from KramaBench investigating the correlation between patient age and APP-Z scores across varied clinical cohorts:
1. **Main Agent Planning**: The main agent $\pi_m$ determines that solving the query requires two specific data components: clinical patient age records and normalized amyloid precursor protein (APP) Z-scores. Not knowing which files hold these fields, it posts a request on $\beta$: "Locate datasets containing patient demographic records (Age) and normalized Alzheimer's APP-Z scores or relative protein abundance."
2. **Asynchronous Volunteering**: File agent $\pi_{f_1}$ (managing clinical demographic records) identifies that `mmc1.xlsx` contains patient baseline tables with an `Age` column and provides `pd.read_excel('mmc1.xlsx')` loading code. File agent $\pi_{f_3}$ (managing targeted proteomics) identifies that `mmc7.xlsx` specifically includes normalized `APP_Z_score` metrics and supplies extraction logic. Crucially, file agent $\pi_{f_2}$ holds `mmc2.xlsx` containing raw `APP_log2_abundance`, but explicitly notes that this represents raw uncalibrated abundance rather than the requested Z-score.
3. **Synthesis & Execution**: The main agent receives proposals from $\pi_{f_1}$ and $\pi_{f_3}$ via $\beta_r$, generates an integration script joining both dataframes on patient ID, and computes the Pearson correlation in the Python sandbox, achieving the exact ground-truth value of 60. Conversely, a master-slave baseline mistakenly assigned the task to $\pi_{f_2}$, extracting the raw abundance column and outputting an erroneous result of 74.

### Loss & Training
The framework operates entirely at inference time without modifying underlying LLM parameters:
- **Action Budget**: The main agent's maximum action horizon is capped at $T = 10$ sequential steps to prevent runaway exploration loops;
- **Sampling Parameters**: Nucleus sampling (Top-$p$) is applied with temperature $\tau = 0.1$ to enforce deterministic code generation and identifier matching; single-step generation is capped at 8,192 tokens;
- **Model Evaluation**: Evaluated across proprietary LLMs (Gemini 2.5 Pro, Gemini 2.5 Flash, Claude 4 Opus) and open-source models (Qwen3-Coder-30B-A3B-Instruct served via vLLM on dual NVIDIA A100 80GB GPUs).

## Key Experimental Results

### Main Results
The framework is evaluated across three benchmarks requiring explicit data discovery: KramaBench (1,746 files spanning archaeology, astronomy, biomedical, environmental, legal, and wildfire domains), repurposed DS-Bench, and DA-Code. End-to-end program execution accuracy (%) across different backbone models is presented below:

| Backbone Model | Method | KramaBench (Avg) | DS-Bench | DA-Code | Macro Average |
|---|---|---|---|---|---|
| **Qwen3-Coder** | DS-GRU (Single-Agent) | 3.64% | 0.00% | 0.00% | 1.21% |
| | RAG (E5-large) | 5.30% | 6.32% | 0.00% | 3.87% |
| | Master-Slave | 7.56% | 7.55% | 0.00% | 5.03% |
| | **Blackboard (Ours)** | **8.39%** | **14.22%** | **1.11%** | **7.90%** |
| **Gemini 2.5 Flash** | DS-GRU (Single-Agent) | 7.44% | 5.53% | 0.00% | 4.32% |
| | RAG (E5-large) | 17.90% | 22.92% | 2.75% | 14.52% |
| | Master-Slave | 16.46% | 26.48% | 0.55% | 14.49% |
| | **Blackboard (Ours)** | **21.01%** | **28.06%** | **0.55%** | **16.54%** |
| **Gemini 2.5 Pro** | DS-GRU (Single-Agent) | 19.18% | 3.95% | 0.00% | 7.71% |
| | RAG (E5-large) | 28.26% | 27.27% | 0.00% | 18.51% |
| | Master-Slave | 32.16% | 34.38% | 5.49% | 24.01% |
| | **Blackboard (Ours)** | **37.53%** | **38.73%** | **9.34%** | **28.53%** |
| **Claude 4 Opus** | DS-GRU (Single-Agent) | 8.78% | 3.55% | 0.00% | 4.11% |
| | RAG (E5-large) | 29.58% | 35.57% | 3.85% | 23.00% |
| | Master-Slave | 34.31% | 45.84% | 2.75% | 27.63% |
| | **Blackboard (Ours)** | **37.37%** | **49.80%** | **7.14%** | **31.43%** |

### Ablation Study: File Discovery Metrics & Advanced Baselines
To evaluate whether performance gains stem directly from data discovery accuracy, the table below reports precision, recall, and F1 scores in discovering ground-truth files (with Gemini 2.5 Pro), alongside end-to-end task comparisons against Data Interpreter and AutoGen:

| Evaluation Dimension | Metric / Baseline | KramaBench (Avg) | DS-Bench | DA-Code | Macro Average |
|---|---|---|---|---|---|
| **RAG** (File Discovery) | Recall / Precision / F1 | 0.396 / 0.471 / 0.401 | 0.035 / 0.047 / 0.034 | 0.257 / 0.456 / 0.307 | 0.229 / 0.324 / 0.247 |
| **Master-Slave** (File Discovery) | Recall / Precision / F1 | 0.578 / 0.673 / 0.596 | 0.323 / 0.503 / 0.358 | 0.546 / 0.767 / 0.584 | 0.482 / 0.647 / 0.513 |
| **Blackboard** (File Discovery) | Recall / Precision / F1 | **0.598** / **0.677** / **0.603** | **0.402** / **0.584** / **0.438** | **0.600** / **0.837** / **0.643** | **0.533** / **0.699** / **0.561** |
| **Data Interpreter** (End-to-End) | Accuracy (%) | 30.34% (Wildfire 59.67%, Astronomy 12.72%) | - | - | - |
| **AutoGen** (End-to-End) | Accuracy (%) | 19.30% (Wildfire 41.76%, Astronomy 4.39%) | - | - | - |
| **Blackboard** (End-to-End) | Accuracy (%) | **37.53%** (Wildfire 62.88%, Astronomy 17.95%) | - | - | - |

### Key Findings
- **Data Discovery Directly Determines Downstream Execution**: The Blackboard system achieves a macro file discovery F1 score of 0.561 (versus 0.513 for Master-Slave and 0.247 for RAG), reaching 0.837 precision on DA-Code. Accurate schema and file localization directly prevents hallucinations in code synthesis.
- **Scalability Correlates Positively with Data Lake Scale**: On the two largest data lakes—Astronomy (1,556 files) and DA-Code (145 files)—the relative performance gains of the Blackboard system over Master-Slave reach **211%** and **70%**, respectively. Regression analysis confirms that relative advantage expands as repository scale increases.
- **Latency Parity via Sub-Agent Parallelization**: End-to-end execution latency remains nearly identical across all three paradigms (132.0–145.2 seconds per problem) because the blackboard broadcast naturally parallelizes subordinate evaluations. While monetary token costs are higher (2.3× of RAG and 1.8× of Master-Slave), the investment yields an 18.8%–54.1% relative gain in answer accuracy.
- **Semantic Content Partitioning Outperforms Rule-Based Heuristics**: When clustering files using E5-Large embeddings with KMeans, scaling clusters from 2 to 16 monotonically improves accuracy, and content-based semantic partitioning substantially outperforms both random grouping and filename-only clustering.

## Highlights & Insights
- **Decoupling Task Specification from Execution Routing**: While conventional multi-agent systems focus on constructing ever more intricate routing prompts for the central orchestrator, this work demonstrates that decentralized volunteer bidding based on local knowledge offers superior scalability and accuracy.
- **Isolated Response Board Prevents Anchoring Effects**: Physically partitioning the broadcast channel ($\beta$) from the return channel ($\beta_r$) eliminates conversational peer pressure and premature convergence among worker agents.
- **Broad Model Agnosticism**: The decentralized architecture yields consistent relative improvements across proprietary leaders (Gemini 2.5 Pro / Claude 4 Opus) and open-source models (Qwen3-Coder-30B), demonstrating plug-and-play adaptability.

## Limitations & Future Work
- **Increased Inference Token Consumption**: Broadcasting requests to multiple worker agents incurs redundant evaluation tokens, increasing cost per question by approximately 80% compared to centralized master-slave setups.
- **Static Schema Assumptions**: The current framework assumes an offline, static data lake. Dynamic environments with real-time data streaming or schema migrations will require adaptive clustering updates.
- **Absence of Sub-Agent Cross-Arbitration**: When multiple file agents offer competing schemas for the same concept, resolution currently relies entirely on the main agent's internal reasoning without peer debate protocols.

## Related Work & Insights
- **vs DS-GRU / Long-Context Single-Agent**: Feeding raw file catalogs into an extended context window causes severe attention dilution in repositories with hundreds of tables; the blackboard model partitions the search space into bounded, manageable domains.
- **vs Table-RAG / Dense Retrievers**: Standard dense embedding retrievers lack schema comprehension over non-textual files (F1 score of 0.247); file agents execute format-aware inspectors to bridge this gap.
- **vs Centralized Master-Slave Frameworks (AutoKaggle / MetaGPT)**: Central orchestrators struggle when worker competencies overlap or evolve; the blackboard model removes routing ambiguity by allowing informed workers to self-select.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Adapts classical AI blackboard coordination to address real-world data lake discovery with decentralized agent autonomy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 3 benchmarks, 4 model families, detailed file discovery metrics, and latency/cost trade-offs.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, detailed architectural descriptions, and thorough empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Establishes a robust blueprint for applying LLMs to complex, noisy, and uncurated scientific data environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] UMAS: System-Level Uncertainty Quantification for Multi-Agent LLM Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/umas_system_level_uncertainty_quantification_for_multi_agent_systems/)
- [\[ICLR 2026\] Towards Multimodal Data-Driven Scientific Discovery Powered by LLM Agents](../../ICLR2026/llm_agent/towards_multimodal_data-driven_scientific_discovery_powered_by_llm_agents.md)
- [\[ACL 2026\] Memory-Augmented LLM-based Multi-Agent System for Automated Feature Generation on Tabular Data](https://en.papernotes.org/ACL2026/llm_agent/memory-augmented_llm-based_multi-agent_system_for_automated_feature_generation_o/)
- [\[NeurIPS 2026\] When Do Multi-Agent Systems Help? An Information Bottleneck Perspective](when_do_multi_agent_systems_help_an_information_bottleneck_perspective.md)
- [\[NeurIPS 2026\] FlowMAS: Learning Multi-Agent Workflow Topology via Information-guided Generative Flow Network](https://en.papernotes.org/NeurIPS2026/llm_agent/flowmas_learning_multi_agent_workflow_topology_via_information_guided_generative/)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] MiroEval: Benchmarking Multimodal Deep Research Agents in Process and Outcome
description: >-
  [NeurIPS 2026][Multimodal VLM][Deep Research Agents] MiroEval establishes an evolving benchmark of 100 authentic research tasks (70 text-only, 30 multimodal) and a decoupled three-dimensional evaluation framework across adaptive synthesis quality, agentic factuality, and process-centric auditing, exposing critical bottlenecks across 13 leading systems.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Deep Research Agents"
  - "Process Evaluation"
  - "Factuality Verification"
  - "Traceability Audit"
date: 2026-10-30
content_hash: eb5f7c1ac15e0f21
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/miroeval_benchmarking_multimodal_deep_research_agents_in_process_and_outcome/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/miroeval_benchmarking_multimodal_deep_research_agents_in_process_and_outcome/) for clean math rendering, diagrams, and cross-venue search.

# MiroEval: Benchmarking Multimodal Deep Research Agents in Process and Outcome

**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/miroeval_benchmarking_multimodal_deep_research_agents_in_process_and_outcome/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/miroeval_benchmarking_multimodal_deep_research_agents_in_process_and_outcome/)  

> English edition. Edited following the standardized glossary with rigorous bilingual consistency and quality audit.

**Conference**: NeurIPS 2026  
**arXiv**: [2603.28407](https://arxiv.org/abs/2603.28407)  
**OpenReview**: [https://openreview.net/forum?id=iGWauw47NW](https://openreview.net/forum?id=iGWauw47NW)  
**Code**: [https://github.com/MiroMindAI/MiroEval](https://github.com/MiroMindAI/MiroEval)  
**Area**: Multimodal VLM  
**Keywords**: Deep Research Agents, Multimodal Benchmarking, Process Evaluation, Factuality Verification, Dynamic Benchmark

## TL;DR
Addressing the critical limitations of static, report-only benchmarks that lack multimodal grounding, MiroEval establishes an evolving benchmark of 100 real-world tasks (70 text-only, 30 multimodal) alongside a decoupled three-dimensional evaluation framework covering adaptive synthesis quality, agentic multi-source factuality checking, and process-centric causal trajectory auditing across 13 frontier research systems.

## Background & Motivation
The rapid maturation of Large Language Models and Multimodal Large Language Models is accelerating a paradigm shift from passive single-turn assistants to autonomous agentic systems capable of long-horizon planning, iterative tool usage, and multifaceted synthesis—commonly referred to as deep research agents. These systems are increasingly entrusted with high-stakes, evidence-intensive investigations across financial analysis, scientific synthesis, healthcare due diligence, and legal policymaking. However, contemporary evaluation methodologies remain fundamentally disconnected from authentic research demands: existing benchmarks (such as DRBench or ReportBench) evaluate solely the final deliverable using fixed, domain-agnostic scoring rubrics, while treating the underlying investigation as an uninspected black box. Consequently, an agent that merely paraphrases shallow search results or produces hallucinated yet stylistically fluent prose can easily achieve inflated scores, obscuring deep procedural pathologies such as circular querying, superficial retrieval, and evidentiary fabrication.

Furthermore, existing benchmarks suffer from severe modality bottlenecks and rapid temporal staleness. Real-world professional inquiries rarely arrive as sterile text snippets; they are inherently multimodal, accompanied by dense financial spreadsheets, scientific charts, and technical slide decks. Yet multimodal evaluation has largely remained confined to short-form visual question answering, failing to capture long-form, multi-source report generation grounded in non-textual attachments. Simultaneously, static datasets constructed from synthetic or academic queries quickly decay as real-world knowledge evolves, falling prey to benchmark contamination and stale data. Ensuring whether deep research systems conduct thorough, traceable investigations rather than generating polished yet ungrounded artifacts requires decoupling procedural auditing from outcome evaluation within an evolvable testing framework.

The core idea is to **decouple the final research deliverable from the investigative procedure, curating an evolving dual-path benchmark of 100 authentic and trend-grounded tasks, and diagnosing deep research agents across three complementary dimensions: adaptive synthesis quality, agentic multi-source factuality verification, and process-centric trajectory auditing with bidirectional traceability.**

## Method

### Overall Architecture
The MiroEval framework integrates two foundational pillars: a dynamically refreshable dual-path benchmark curation pipeline and a multi-layered evaluation suite. On the benchmark side, the system pairs 65 privacy-preserved queries rewritten from authentic user testing sessions (35 text-only and 30 multimodal) with 35 trend-grounded text-only queries generated via real-time search context, spanning 12 specialized domains and 10 representative reasoning patterns. On the evaluation side, the framework dismantles the traditional black-box paradigm into three complementary layers: report-level adaptive synthesis evaluation with task-tailored criteria, atomic claim-level agentic factuality checking across open-web and attachment sources, and structured process trajectory auditing measuring intrinsic procedural rigor alongside bidirectional traceability.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Task Q=(I, A)<br/>Natural Language Instruction + Multimodal Attachments"] --> B["Dual-Path Evolvable Benchmark<br/>User-Derived Rewriting (65) + Trend-Grounded Generation (35)"]
    B --> C["Evaluated Deep Research Agent<br/>Autonomous Planning, Iterative Search, Cross-Source Synthesis"]
    C -->|Deliverable Layer| D["Adaptive Synthesis Quality Evaluation<br/>Dynamic Dimension D_dynamic + Extracted Key Fact Anchors"]
    C -->|Evidentiary Layer| E["Agentic Factuality Verification<br/>Atomic Claim Decomposition + Web/Attachment 4-Way Checking"]
    C -->|Trajectory Layer| F["Process-Centric Trajectory Auditing<br/>Structured Atomic Units + Bidirectional Alignment P-to-R / R-to-P"]
    D --> G["Holistic Diagnostic Profile<br/>Synthesis Quality, Factual Precision, and Procedural Rigor"]
    E --> G
    F --> G
```

### Key Designs

**1. Dual-Path Task Construction and Inverse Quality Filtering: Uniting Authentic Complexity with Live Refresh**
To guarantee that benchmark instances reflect genuine user challenges while remaining resistant to obsolescence, MiroEval introduces a dual-path curation methodology. The user-derived path distills query patterns from internal testing deployments across both text and multimodal attachments (PDFs, spreadsheets, images). After automated privacy filtering and realistic named-entity anonymization, queries are categorized across 8 target capabilities and routed to 6 difficulty-stratified rewriting strategies (incorporating hard-tier challenges such as embedded factual contradictions and false premises). The automated path grounds task generation in real-time web trends across 12 domains and 36 subtopics, adopting diverse professional personas. Crucially, to prevent benchmark problems from being trivially answered by internal parametric memory, the pipeline enforces a three-stage filter culminating in inverse quality assessment: an initial zero-search response is elicited at $T=0.3$ and evaluated for quality score $\sigma(q) \in [0,1]$ and categorical grade $\ell(q)$, retaining only instances where parametric knowledge provably fails:
$$\mathcal{Q}_{\text{gen}} = \left\{ q \;\middle|\; \sigma(q) \leq 0.75 \;\wedge\; \ell(q) \neq \text{high} \;\wedge\; \text{requires\_search}(q) \right\}$$
Both paths operate on refreshable data sources, enabling periodic re-execution to preserve the benchmark as a live, non-saturating diagnostic tool.

**2. Adaptive Synthesis Quality Evaluation and Multimodal Key Fact Grounding: Overcoming Static Scoring Blind Spots**
Recognizing that comprehensive research deliverables vary widely across distinct professional domains, MiroEval rejects static rubrics in favor of dynamically constructed dimension spaces:
$$D = D_{\text{fixed}} \cup D_{\text{dynamic}}(Q)$$
The fixed subspace $D_{\text{fixed}}$ encapsulates universal report criteria—Coverage, Insight, Instruction-following, and Clarity. The dynamic subspace $D_{\text{dynamic}}(Q)$ tailors 1 to 3 domain-specific criteria to the specific instruction (e.g., "Policy Pragmatism" for cross-border regulatory studies). For multimodal queries containing attachments, an upstream extractor compresses non-textual materials (tables, image layouts, structured document text) into verifiable factual anchors, which are synthesized into composite "Grounding & Task-specific Expertise" dimensions. These checkpoints penalize cosmetic quoting and enforce analytical integration of visual data. Evaluators assign dimension weights $W_d$ and criterion weights $w_{d,c}$ under normalization constraints $\sum_{d\in D} W_d = 1$ and $\sum_c w_{d,c} = 1$, computing the final synthesis score via $S_{\text{quality}} = \sum_{d\in D} W_d \sum_c w_{d,c} s_{d,c}$.

**3. Agentic Factuality Verification and Four-Way Consistency Assessment: Resolving Cross-Source Evidentiary Conflicts**
To reliably verify claims within long-form deliverables, MiroEval establishes an agentic factuality pipeline driven by MiroFlow. The report is first decomposed into an atomic statement set $\mathcal{S}(Q,R) = \{s_1, \dots, s_n\}$. For each statement $s$, an evaluation agent autonomously queries two distinct evidence streams, constructing $E(s) = E_{\text{search}}(s) \cup E_{\text{attach}}(s)$. The attachment retrieval module employs a hybrid mechanism: native multimodal reasoning directly over visual images and document layouts for Vision-Language Models, and chunked vector retrieval for tabular sheets and presentation slides. Crucially, rather than collapsing factual evaluation into binary true/false judgments, the framework introduces a four-way consistency classification:
$$y(s) \in \{\text{RIGHT}, \text{WRONG}, \text{CONFLICT}, \text{UNKNOWN}\}$$
The $\text{CONFLICT}$ label explicitly isolates instances where authoritative external web evidence directly contradicts the user-provided attachment, evaluating whether the agent responsibly detects and flags cross-source divergence rather than silently suppressing inconsistencies.

**4. Process-Centric Trajectory Auditing and Bidirectional Alignment: Bridging the Procedural-Outcome Traceability Gap**
To verify whether high-quality reports stem from rigorous investigation rather than ungrounded hallucination or redundant search loops, the framework parses raw execution traces into structured sequences of atomic functional units (information acquisition, evidence inspection, intermediate synthesis, planning, revision, and error recovery). The intrinsic process evaluation quantifies five dimensions: Search Breadth, Analytical Depth, Progressive Refinement, Critical Thinking, and Efficiency. Complementing intrinsic metrics, the framework measures semantic alignment across both directions and cross-source conflict resolution:
- **Process-to-Report ($P\to R$)**: Measures whether salient intermediate findings uncovered during investigation successfully materialize within the deliverable, identifying procedural findings that were omitted or underutilized.
- **Report-to-Process ($R\to P$)**: Traces conclusions asserted in the deliverable back to verifiable investigative steps in the trajectory, penalizing ungrounded claims, black-box leapfrogging, and post-hoc rationalizations.
- **Contradiction Detection ($\text{Contr}$)**: Audits how effectively the system identifies and reconciles mutually conflicting data encountered during search.
The combined process score integrates both perspectives via $S_{\text{process}} = \alpha S_{\text{intrinsic}}(P) + (1-\alpha) S_{\text{align}}(P,R)$.

### A Worked Example
Consider an investment analysis task: "Evaluate global solid-state battery commercialization trajectories and estimate the 2027 manufacturing cost parity timeline utilizing the attached pre-IPO financial spreadsheet."
1. **Anchor Extraction & Dynamic Scoping**: The upstream module extracts key data points from the spreadsheet (e.g., "$42/kWh for lithium-sulfur composite electrolyte procurement"). The dynamic rubric generates domain criteria: "Supply Chain Resilience" and "Cost Model Fidelity."
2. **Agentic Fact Checking**: The evaluated agent asserts that "commercial deployment will commence in late 2026 at $60/kWh." The checking agent retrieves press releases verifying the 2026 deployment timeline ($\text{RIGHT}$), but finds that the spreadsheet's scrap rate calculation diverges from verified industry standards, triggering a $\text{CONFLICT}$ label and penalizing unaddressed discrepancies.
3. **Trajectory & Traceability Audit**: Trace analysis reveals the agent issued 14 search queries, but 6 were redundant paraphrases, depressing its Efficiency score (58.0). Furthermore, while the trajectory explored cathode yield bottlenecks, the final report failed to incorporate this insight ($P\to R$ penalized); conversely, an asserted "European regulatory subsidy discount" was completely absent from the search logs ($R\to P$ plummeted to 42.0), exposing a severe procedural traceability deficit.

## Key Experimental Results

### Main Results
The evaluation benchmarks 13 leading commercial and open-weight deep research systems, including OpenAI Deep Research, Gemini-3.1-Pro Deep Research, Claude-Opus-4.6 Research, Kimi-K2.5, Manus-1.6-Max, and the MiroThinker series. Tasks are partitioned into Text-Only (70 tasks) and MultiModal (30 tasks) tracks. All metrics are normalized to a 100-point scale.

| Model | Text Synthesis | Text Factuality | Text Process | Text Overall | MM Synthesis | MM Factuality | MM Process | MM Overall | All-Task Overall |
|---|---|---|---|---|---|---|---|---|---|
| MiroThinker-H1 | **76.7** | 81.1 | **74.7** | **77.5** | **71.5** | **78.5** | **73.5** | **74.5** | **76.6** |
| OpenAI Deep Research | 73.8 | **83.3** | 73.1 | 76.7 | 66.7 | 77.0 | 66.8 | 70.2 | 74.8 |
| MiroThinker-1.7 | 74.3 | 79.4 | 72.7 | 75.5 | 69.0 | 78.4 | 67.4 | 71.6 | 74.3 |
| Gemini-3.1-Pro Deep Research | 71.2 | 71.3 | 67.1 | 69.9 | 66.4 | 73.7 | 64.1 | 68.1 | 69.3 |
| Claude-Opus-4.6 Research | 67.3 | 69.8 | 66.0 | 67.7 | 62.5 | 70.7 | 65.9 | 66.4 | 67.3 |
| MiniMax-M2.5 Research | 63.3 | 71.8 | 67.1 | 67.4 | 56.7 | 71.0 | 62.2 | 63.3 | 66.2 |
| ChatGLM Agent | 63.2 | 68.6 | 65.6 | 65.8 | 61.6 | 71.6 | 57.7 | 63.6 | 65.1 |
| Manus-1.6-Max Wide Research | 55.4 | 72.6 | 64.2 | 64.0 | 54.3 | 70.0 | 61.8 | 62.0 | 63.4 |
| Qwen-3.5-Plus Deep Research | 60.0 | 73.1 | 61.1 | 64.7 | 44.6 | 69.9 | 53.8 | 56.1 | 62.1 |
| Grok Deep Research | 58.7 | 63.7 | 58.3 | 60.2 | 56.3 | 71.5 | 53.9 | 60.5 | 60.3 |
| Kimi-K2.5 Deep Research | 75.7 | 65.4 | 64.2 | 68.4 | – | – | – | – | – |
| MiroThinker-1.7-mini | 74.0 | 76.2 | 68.5 | 72.9 | – | – | – | – | – |
| Doubao Deep Research | 64.2 | 64.9 | 53.1 | 60.7 | – | – | – | – | – |

### Ablation Study & In-Depth Diagnostic Analysis
To understand the structural causes of performance variations, the table below highlights granular comparisons across output-level sub-metrics (Coverage, Insight, Instruction, Clarity, Specificity) and process-level indicators (Search Breadth, Analytical Depth, Efficiency, Bidirectional Traceability):

| Diagnostic Sub-Metric | Top System & Score | Baseline Industry Average | Lowest System & Score | Key Empirical Finding & Performance Gap |
|---|---|---|---|---|
| Deliverable Specificity | MiroThinker-H1 (70.0) | 57.3 | Manus-1.6-Max (48.1) | Universal bottleneck; all systems score 10-14 points below their Coverage scores due to vague summaries |
| Analytical Insight | MiroThinker-H1 (80.3) | 68.2 | Manus-1.6-Max (54.8) | Most discriminative deliverable metric; 25.5-point gap separating mere aggregation from deep synthesis |
| Factuality Ratio | OpenAI Deep Research (83.3) | 71.8 | Grok Deep Research (63.7) | Pronounced precision-volume trade-off; OpenAI logs only 170 false claims, whereas others exceed 500 errors |
| Breadth vs. Depth Gap | Breadth: Claude-Opus (79.1) | Breadth: 72.4 / Depth: 60.3 | Depth: Doubao (41.6) | Pervasive structural imbalance; systems search broadly (>70) but fail to execute targeted iterative probing |
| Process-to-Report ($P\to R$) | MiroThinker-H1 (87.0) | 76.4 | Qwen-3.5-Plus (59.6) | High overall realization; substantive findings uncovered during investigation generally reach final reports |
| Report-to-Process ($R\to P$) | MiroThinker-H1 (63.3) | 48.9 | Doubao (36.8) | Alarming systemic traceability deficit; massive fractions of report assertions lack evidentiary backing in traces |
| Contradiction Resolution | MiroThinker-H1 (86.4) | 70.8 | Doubao (54.2) | 32-point performance spread; trailing systems routinely ignore or concatenate mutually conflicting evidence |

### Key Findings
- **Orthogonality of Evaluation Dimensions**: Polished synthesis does not imply factual discipline or rigorous exploration. For example, Kimi-K2.5 achieves an outstanding Synthesis score of 75.7, yet suffers a mediocre Factuality Ratio of 65.4 with 595 verifiable errors. Conversely, Manus-1.6-Max registers a weak Synthesis score (55.4) due to deficient Insight (54.8), yet maintains a high Factuality Ratio of 72.6. Relying on any single dimension yields severely skewed conclusions.
- **Process Quality Predicts Overall Outcomes**: Procedural rigor correlates strongly with combined outcome quality ($r=0.88$). The top three systems in Process (MiroThinker-H1 at 74.7, OpenAI at 73.1, MiroThinker-1.7 at 72.7) dominate the final overall rankings, whereas the lowest process system (Doubao at 53.1) finishes near the bottom overall.
- **Asymmetric Traceability Gap ($P\to R$ vs. $R\to P$)**: While $P\to R$ realization is robust across models (averaging 76.4), $R\to P$ scores plunge below 50 for most systems, creating a gaping 23-to-30-point deficit. Current systems routinely introduce ungrounded claims, unlogged leaps, or hallucinations that cannot be traced back to their documented research traces.
- **Multimodal Performance Degradation**: Transitioning from text-only to multimodal tasks incurs an average 3.1-point decline, with certain systems degrading dramatically (Qwen-3.5-Plus drops 8.6 points overall, plunging 15.4 points in Synthesis). Crucially, Factuality Ratios remain stable (dropping only 0.2 points), proving that multimodal degradation is driven primarily by deficient visual analytical synthesis and shallow procedural reasoning rather than factual inaccuracy.
- **Authentic Complexity Gap**: User-derived queries prove systematically more difficult than auto-generated trend queries across all systems (with overall performance drops ranging from 1 to 7 points), validating the necessity of grounding benchmarks in messy, real-world user needs.

## Highlights & Insights
- **Decoupled Three-Dimensional Evaluation Paradigm**: Replacing monolithic, black-box grading with an interconnected suite across adaptive task rubrics, multi-source agentic verification, and causal trajectory auditing provides an interpretable diagnostic harness for autonomous research systems.
- **Parametric-Aware Inverse Quality Filtering**: Leveraging baseline zero-search elicitation to dynamically discard queries solvable by internal model memory ensures that benchmark instances enforce genuine, multi-step web investigation.
- **Explicit Conflict Modeling via Four-Way Factuality**: The inclusion of the $\text{CONFLICT}$ label operationalizes cross-source evidence disagreements, establishing an evaluation standard for handling evidentiary contradictions between local files and web knowledge.
- **Bidirectional Traceability Forensics**: The $P\to R$ versus $R\to P$ discrepancy provides developers with an actionable debugging signature, cleanly separating "wasted exploration" from "unsupported confabulation."

## Limitations & Future Work
- **Dependency on Transparent Execution Logs**: The process-centric evaluation requires structured intermediate action traces, restricting its full diagnostic power when evaluating proprietary systems that restrict access to their execution reasoning chains.
- **Passive Conflict Flagging Without Arbitration**: The current factuality suite identifies discrepancies between external web evidence and uploaded attachments via the $\text{CONFLICT}$ tag, but does not yet resolve which conflicting source possesses higher epistemic credibility.
- **Static Multimodal Material Scope**: Current multimodal benchmarks are restricted to static documents (images, PDFs, spreadsheets, slides), leaving dynamic modalities such as video streams and interactive computational sandboxes for future extensions.

## Related Work & Insights
- **vs. DRBench / DeepResearchBench**: Previous benchmarks rely on static, human-authored criteria evaluated purely on final text; MiroEval introduces adaptive, task-specific rubric generation, native multimodal attachment support, and explicit procedural trajectory auditing.
- **vs. ReportBench / DeepFact**: Prior fact-checking approaches focus primarily on cited assertions or single-source verification; MiroEval deploys autonomous checking agents retrieving evidence from both open-web and uploaded attachments, resolving cross-source discrepancies via a four-way classification.
- **vs. BrowseComp / MM-BrowseComp**: Browsing benchmarks evaluate short-horizon question-answering accuracy or navigational actions; MiroEval focuses on long-form, multi-source deep research deliverables, assessing synthesis depth, structural rigor, and factual integrity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Pioneering framework decoupling research process from deliverable quality with dynamic live benchmarking)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Extensive evaluation across 13 major commercial and open frontier systems across text and multimodal tracks)
- Writing Quality: ⭐⭐⭐⭐⭐ (Exceptionally well-structured paper with rigorous formulations and highly informative analytical breakdowns)
- Value: ⭐⭐⭐⭐⭐ (Provides an urgently needed diagnostic benchmark to transition deep research agents toward trustworthy, auditable execution)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] EpiBench: Benchmarking Multi-turn Research Workflows for Multimodal Agents](https://en.papernotes.org/ECCV2026/multimodal_vlm/epibench_benchmarking_multi-turn_research_workflows_for_multimodal_agents/)
- [\[NeurIPS 2026\] Towards On-Policy Data Evolution for Visual-Native Multimodal Deep Search Agents](towards_on-policy_data_evolution_for_visual-native_multimodal_deep_search_agents.md)
- [\[NeurIPS 2026\] CogArena: Benchmarking Multimodal Agents on Interactive Behavioral Experiments](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/cogarena_benchmarking_multimodal_agents_on_interactive_behavioral_experiments/)
- [\[NeurIPS 2026\] Beyond Modality Fusion: Deep Ensembles for Multimodal Classification](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_modality_fusion_deep_ensembles_for_multimodal_classification/)
- [\[NeurIPS 2026\] MMSkills: Towards Multimodal Skills for General Visual Agents](mmskills_towards_multimodal_skills_for_general_visual_agents.md)

</div>

<!-- RELATED:END -->

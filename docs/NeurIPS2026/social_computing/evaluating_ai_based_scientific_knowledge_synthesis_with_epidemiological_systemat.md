---
title: >-
  [Paper Note] Evaluating AI-based Scientific Knowledge Synthesis with Epidemiological Systematic Reviews
description: >-
  [NeurIPS 2026][Others][Systematic Literature Reviews] AgentSLR establishes an expert-annotated benchmark across 16,248 WHO priority pathogen articles to evaluate LLMs on epidemiological systematic reviews via decoupled screening and bipartite matching extraction.
tags:
  - NeurIPS 2026
  - Others
  - Systematic Literature Reviews
  - LLM Evaluation
  - Information Extraction
date: 2026-10-30
content_hash: 6887d0a5f35f2cf7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/social_computing/evaluating_ai_based_scientific_knowledge_synthesis_with_epidemiological_systemat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/social_computing/evaluating_ai_based_scientific_knowledge_synthesis_with_epidemiological_systemat/) for clean math rendering, diagrams, and cross-venue search.

# Evaluating AI-based Scientific Knowledge Synthesis with Epidemiological Systematic Reviews

**Conference**: NeurIPS 2026  
**arXiv**: [2603.22327](https://arxiv.org/abs/2603.22327)  
**Code**: [https://github.com/oxrml/agent-slr](https://github.com/oxrml/agent-slr)  
**Area**: Social Computing  
**Keywords**: Systematic Literature Reviews, Epidemiology, LLM Evaluation, Structured Data Extraction, Bipartite Graph Matching  
**Web**: [https://en.papernotes.org/NeurIPS2026/social_computing/evaluating_ai_based_scientific_knowledge_synthesis_with_epidemiological_systemat/](https://en.papernotes.org/NeurIPS2026/social_computing/evaluating_ai_based_scientific_knowledge_synthesis_with_epidemiological_systemat/)  

## TL;DR
Collaborating with the Pathogen Epidemiology Review Group (PERG), this paper introduces AgentSLR, a large-scale benchmark of 16,248 expert-annotated articles on WHO priority pathogens that decouples retrieval, multi-stage screening, and schema-constrained tool-calling extraction to expose structured synthesis bottlenecks across frontier reasoning LLMs.

## Background & Motivation
Systematic literature reviews (SLRs) represent the highest standard of evidence synthesis in clinical medicine and public health, requiring researchers to retrieve, screen, and extract quantitative parameters across thousands of peer-reviewed articles. Although large language models (LLMs) have demonstrated impressive performance on isolated scientific Q&A and short-horizon benchmark tasks, their dependability across multi-step research synthesis workflows remains unproven. In citation screening, models frequently incur irrecoverable false exclusions that drop crucial evidence; in summarization, they routinely strip conditioning qualifiers and report overly generalized findings. When deployed in agentic multi-stage pipelines, early errors compound down the review funnel, posing grave risks to high-stakes public health decision-making.

Infectious disease epidemiology provides an exceptionally stringent and ecologically valid evaluation domain for scientific evidence synthesis. Unlike generic biomedical entity extraction, epidemiological reviews demand accurate capture of continuous transmission parameters such as basic reproduction numbers ($R_0$), serial intervals, incubation periods, and case-fatality ratios. These metrics are often reported under disparate observational designs, fragmented across demographic strata (age brackets, sex, geographic jurisdictions), and accompanied by complex uncertainty bounds. Prior benchmarks predominantly target clinical intervention trials or sentence-level retrieval, lacking ground-truth alignment with peer-reviewed human review standards for priority pathogens.

To address this gap, this work collaborates with the Pathogen Epidemiology Review Group (PERG) at Imperial College London, leveraging human-annotated evidence from published systematic reviews on WHO-designated priority pathogens. **Core idea: construct AgentSLR, an end-to-end evaluation harness and an expert-annotated corpus of 16,248 articles that isolates review stages and introduces an optimal bipartite matching metric via the Jonker-Volgenant algorithm to systematically diagnose model failure modes across screening and structured epidemiological data extraction.**

## Method

### Overall Architecture
The AgentSLR evaluation framework emulates the rigorous multi-stage workflow of human systematic reviews in epidemiology. The pipeline accepts domain-specific Boolean queries across major bibliographic databases, filters papers through title/abstract and full-text screening funnels, performs high-fidelity document layout reconstruction, and executes multi-stage schema-validated tool-calling extraction across three core epidemiological data modalities.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Article Retrieval & Deduplication<br/>OpenAlex / PubMed / Europe PMC"] --> B["Staged Article Screening<br/>Title/Abstract & Strict Full-text"]
    B --> C["Document Layout Reconstruction<br/>OCR Rendering to Markdown"]
    C --> D["Multi-stage Schema Extraction<br/>Tool-Calling for Parameters/Models/Outbreaks"]
    D --> E["Decoupled Evaluation Protocol<br/>Flagging / Count / Bipartite Extraction"]
    E --> F["Downstream Report & Expert Audit<br/>Synthesis Artefacts & Human Validation"]
```

The workflow operates across five principal stages:
1. **Article Search and Deduplication**: Queries OpenAlex, PubMed, and Europe PMC using tailored Boolean strings across core epidemiological domains, followed by a hierarchical five-level deduplication algorithm (DOI, PMID, PMCID, OpenAlex ID, and Title-Year).
2. **Staged Article Screening**: Implements a prompt framework incorporating study objectives, strict inclusion/exclusion criteria, and chain-of-thought instructions across initial title/abstract screening and subsequent full-text screening.
3. **PDF-to-Markdown Layout Reconstruction**: High-resolution page-wise rasterization coupled with specialized document OCR to preserve hierarchical typography, LaTeX formulas, and complex epidemiological tables.
4. **Schema-Constrained Multi-Stage Extraction**: Employs agentic tool-calling with JSON schema enforcement modeled after PERG REDCap surveys, standardizing parameter values, statistical methods, uncertainty intervals, and population context.
5. **Decoupled Evaluation Protocol**: Decomposes structured extraction into article-level presence detection, volume counting, and record-level bipartite matching.

### Key Designs

**1. Stage-Isolated Screening Strategy and Evidence Funnel Control**

In evidence synthesis, false exclusions in screening permanently eliminate candidate studies from all downstream analysis. AgentSLR decouples screening into independent, evaluable stages: title/abstract screening and full-text screening. To quantify the propagation of screening errors versus operational trade-offs, the harness implements three operational configurations: fully automated two-stage screening (AI abstract $\rightarrow$ AI full-text), expert-conditioned screening (human abstract $\rightarrow$ AI full-text), and direct AI full-text screening. This modularization isolates the filtering sensitivity of the language model from OCR and extraction errors, enabling researchers to measure the survival rate of primary scientific evidence across varying levels of human-AI triage.

**2. Multi-Stage Tool-Calling with Strict Enum-Constrained Schemas**

Epidemiological parameters exhibit extreme structural heterogeneity, spanning 9 distinct parameter classes and 47 specific parameter types (e.g., reproduction numbers, human delay intervals, mutation rates, seroprevalence). To prevent unstructured or invalid free-form responses, AgentSLR designs a two-phase tool-calling workflow. First, the model performs presence flagging to determine which data modalities exist in an article. Second, the system activates dedicated, type-specific function signatures governed by JSON Schema definitions aligned with the PERG REDCap instrument. Restricted enum types constrain categorical attributes (such as transmission routes, statistical estimation approaches, and model compartmental structures), while continuous values require companion unit, uncertainty, and population context definitions. This design ensures syntactic validity while shifting the evaluation entirely to semantic and contextual fidelity.

**3. Optimal Bipartite Matching via Jonker-Volgenant Assignment**

A single scientific paper often reports multiple parameter estimates or transmission models without unique identifiers linking machine outputs to human reference records. Exact matching is overly punitive and fails to capture partial utility, while naive ordered matching causes severe misalignment error propagation. AgentSLR introduces a three-construct evaluation framework:
- **Flagging**: Evaluates binary detection accuracy of evidence types per article, computing precision and recall on $\langle\text{article}, \text{data\_type}\rangle$ pairs.
- **Count**: Measures volume alignment independent of field content, allocating partial credit where an article with $n$ reference records and $\hat{n}$ generated records yields:
  $$\mathrm{TP} = \min(n, \hat{n}), \quad \mathrm{FP} = \max(0, \hat{n} - n), \quad \mathrm{FN} = \max(0, n - \hat{n})$$
- **Extraction**: Measures field-level fidelity through bipartite graph matching. For reference record $E$ and candidate extraction $\hat{E}$, pairwise similarity over key fields $\mathcal{F}$ with normalized weights $w_k$ ($\sum_k w_k = 1$) is formulated as:
  $$s(E, \hat{E}) = \sum_{k \in \mathcal{F}} w_k d_k(E[k], \hat{E}[k]), \quad d_k(v, \hat{v}) = \frac{|v \cap \hat{v}|}{|v \cup \hat{v}|}$$
  where single-value fields are treated as singleton sets (exact match indicator) and multi-value fields use Jaccard similarity. The modified Jonker-Volgenant algorithm optimizes linear assignment on the cost matrix $C = 1 - s$ to yield an optimal bijection $\pi^* = \arg\max_\pi \sum_i s(E_i, \hat{E}_{\pi(i)})$. Unmatched extractions incur penalties strictly under the Count metric, preventing over-extraction from distorting field-level precision and recall.

### A Worked Example
Consider an article describing mathematical transmission models for Ebola virus. The human reference standard (PERG) contains 2 annotated models:
- Reference $M_1$: `model_type` = `SIR`, `interventions` = `Vaccination`
- Reference $M_2$: `model_type` = `SEIR`, `interventions` = `Quarantine; Vaccination`

The evaluated LLM produces 3 candidate models:
- Generated $\hat{M}_1$: `model_type` = `SIR`, `interventions` = `Vaccination`
- Generated $\hat{M}_2$: `model_type` = `SIR`, `interventions` = `Treatment`
- Generated $\hat{M}_3$: `model_type` = `SEIR`, `interventions` = `Quarantine; Vaccination`

The harness executes the evaluation as follows:
1. **Count Calculation**: With $n=2$ and $\hat{n}=3$, the scoring assigns $\mathrm{TP}=2, \mathrm{FP}=1, \mathrm{FN}=0$. The volume error is isolated as 1 false positive.
2. **Similarity Matrix Computation**: Assigning equal 0.5 weights to `model_type` and `interventions`, the pairwise similarity matrix $S$ is computed:
    - $s(M_1, \hat{M}_1) = 0.5(1.0) + 0.5(1.0) = 1.00$
    - $s(M_1, \hat{M}_2) = 0.5(1.0) + 0.5(0.0) = 0.50$
    - $s(M_1, \hat{M}_3) = 0.5(0.0) + 0.5(0.5) = 0.25$
    - $s(M_2, \hat{M}_1) = 0.5(0.0) + 0.5(0.5) = 0.25$
    - $s(M_2, \hat{M}_2) = 0.5(0.0) + 0.5(0.0) = 0.00$
    - $s(M_2, \hat{M}_3) = 0.5(1.0) + 0.5(1.0) = 1.00$
3. **Linear Assignment**: Jonker-Volgenant assignment matches $M_1 \leftrightarrow \hat{M}_1$ ($s=1.00$) and $M_2 \leftrightarrow \hat{M}_3$ ($s=1.00$), yielding a total matched similarity of 2.00 out of 2.00. Candidate $\hat{M}_2$ remains unmatched. Field-level precision and recall for matched records achieve 1.00, whereas the surplus record $\hat{M}_2$ is penalized solely in Count, ensuring orthogonal failure attribution.

## Key Experimental Results

### Main Results
The benchmark evaluates five leading reasoning LLMs: gpt-oss-120b (open-weight), GPT-5.2, DeepSeek-V3.2, Kimi-K2.5, and GLM-4.7 across 16,248 matched records. Extractions span parameters, mathematical transmission models, and concluded outbreak events across four target pathogens (Ebola, Lassa, SARS-CoV-1, Zika).

| Model | Parameter Extraction Flag / Count / Ext ($F_1$) | Transmission Model Flag / Count / Ext ($F_1$) | Outbreak Extraction Flag / Count / Ext ($F_1$) | Overall Mean Ext. $F_1$ | Cost per Pathogen Run (USD) |
|---|---|---|---|---|---|
| **gpt-oss-120b** | 0.66 / 0.59 / 0.54 | 0.91 / 0.68 / 0.67 | 0.61 / 0.69 / 0.79 | 0.64 | **$13.9** |
| **GPT-5.2** | 0.66 / 0.50 / 0.59 | 0.90 / 0.72 / 0.67 | 0.66 / 0.80 / **0.84** | **0.67** | $1,348.2 |
| **DeepSeek-V3.2** | 0.60 / 0.56 / 0.50 | 0.87 / 0.92 / 0.65 | 0.65 / 0.78 / 0.75 | 0.61 | $73.6 |
| **Kimi-K2.5** | **0.72** / **0.62** / 0.56 | 0.92 / 0.81 / **0.68** | 0.64 / **0.87** / 0.78 | 0.65 | $277.0 |
| **GLM-4.7** | **0.72** / 0.61 / 0.54 | **0.93** / **0.93** / **0.68** | **0.68** / 0.72 / 0.77 | 0.64 | $811.0 |

Note: Evaluation of Claude Opus 4.5 and Sonnet 4.5 was impeded by persistent streaming refusals triggered by strict API-level content filters on epidemiological and pathogen terminology.

### Ablation Study
Using gpt-oss-120b, the authors investigated full-text screening operational strategies across seven priority pathogens to quantify the trade-off between evidence preservation, inference latency, and operational cost:

| Screening Configuration | Precision | Recall | Macro $F_1$ | Runtime (Hours) | OCR Cost (USD) | Operational Implication |
|---|---|---|---|---|---|---|
| **Human Abstract $\rightarrow$ AI Full-Text** | **0.83** | **0.92** | **0.87** | 4.16 | $36.6 | Highest recall; human triage prevents upstream evidence loss |
| **AI Abstract $\rightarrow$ AI Full-Text** | 0.75 | 0.81 | 0.77 | 4.16 | $36.6 | Fully automated funnel; prone to cascading false negative errors |
| **AI Direct Full-Text** | 0.68 | 0.89 | 0.73 | 9.55 | $303.2 | Bypasses abstract bottleneck; 2.3× runtime and 8.3× OCR expense |

### Key Findings
- **Structured extraction forms the universal bottleneck**: Across all five frontier reasoning models, no model exceeds a field-level extraction $F_1$ of 0.67. While models reliably flag document relevance (Flagging $F_1$ reaches 0.72–0.80), mapping heterogeneous scientific prose and tabular numbers into schema-grounded records with population context remains unsolved.
- **Scientific synthesis is not a unitary capability**: Different models excel at distinct review sub-tasks. Kimi-K2.5 leads in title/abstract screening ($F_1 = 0.77$) and parameter flagging; gpt-oss-120b dominates full-text screening recall ($0.81$) and $F_1$ ($0.77$); GLM-4.7 achieves superior transmission model extraction (average $F_1 = 0.85$); while GPT-5.2 achieves the highest outbreak extraction accuracy ($0.84$).
- **Severe cost-performance misalignment**: Operating costs diverge by up to $96\times$ without commensurate accuracy gains. gpt-oss-120b delivers competitive average accuracy ($F_1 = 0.70$) at an estimated $13.9 per pathogen run, whereas GPT-5.2 incurs $1,348.2 per run ($F_1 = 0.69$) due to massive token generation (91.1K output tokens per article) during parameter extraction.
- **Expert validation delineates the boundary of autonomy**: Holistic validation by six expert epidemiologists reveals competence ratings of 4.23 for parameters and 3.90 for outbreaks on a 1–7 scale, placing the pipeline at the threshold of "useful under moderate human supervision." In contrast, transmission model competence scored only 2.80, as models routinely fail to distinguish novel fitted models from cited background literature.

## Highlights & Insights
- **Grounding on real-world epidemiological gold standards**: AgentSLR bridges the divide between toy synthetic benchmarks and genuine scientific practice by directly evaluating against peer-reviewed WHO priority pathogen reviews produced by PERG.
- **Bipartite assignment solves unaligned extraction scoring**: By combining normalized attribute weighting, Jaccard multi-value set metrics, and the Jonker-Volgenant algorithm, AgentSLR provides an elegant mathematical solution to the long-standing challenge of evaluating unordered, multi-record scientific extractions.
- **Demonstrating the imperative of open-weight infrastructure**: The failure of proprietary frontier models due to aggressive safety refusals on public-health pathogens underscores that reproducible, auditable open-weight models (e.g., gpt-oss-120b) are essential infrastructure for scientific living reviews.

## Limitations & Future Work
- **Corpus accessibility and linguistic coverage**: The evaluation is confined to open-access articles accessible via queried bibliographic APIs (~27.0% of the complete PERG corpus) and enforces English-only screening criteria, omitting vital non-English regional outbreak reports.
- **Exclusion of statistical meta-analysis**: The benchmark currently concludes at structured data extraction and artifact generation, leaving downstream random-effects statistical pooling and narrative synthesis unmeasured.
- **Future directions**: Developing heterogeneous model routing architectures that dispatch tasks to specialized models, creating production-grade human-in-the-loop verification interfaces, and expanding AgentSLR to wider biomedical domains.

## Related Work & Insights
- **vs TrialReviewBench**: While TrialReviewBench evaluates clinical oncology trials centered on PICO intervention schemes, AgentSLR addresses transmission dynamics, non-linear mathematical modeling, and outbreak spatiotemporal records.
- **vs MetaBeeAI & otto-SR**: Prior review automation systems are customized to single domains (bee ecotoxicology or Cochrane reviews) with proprietary closed-weight workflows; AgentSLR is the first open-code, open-weight-compatible harness offering stage-isolated evaluations without LLM-as-a-judge confounding.
- **vs EvidenceBench & MedEvidence**: EvidenceBench and MedEvidence evaluate sentence retrieval or high-level conclusion matching, whereas AgentSLR tests complete evidence survival from initial bibliographic search through fine-grained schema extraction.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering expert-level evaluation harness for infectious disease systematic reviews with bipartite matching metrics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 16,248 papers, 7 priority pathogens, 5 frontier LLMs, and formal double-blind epidemiological expert audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Impeccably structured, clear operationalization of construct validity, and thorough documentation of failure modes.
- Value: ⭐⭐⭐⭐⭐ Provides crucial empirical evidence regarding the deployment limits of AI in high-stakes public health and living reviews.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Market Incentives for AI Safety Investment](https://en.papernotes.org/NeurIPS2026/social_computing/market_incentives_for_ai_safety_investment/)
- [\[ACL 2026\] Reheat Nachos for Dinner? Evaluating AI Support for Cross-Cultural Communication of Neologisms](../../ACL2026/social_computing/reheat_nachos_for_dinner_evaluating_ai_support_for_cross-cultural_communication_.md)
- [\[NeurIPS 2026\] Working with AI: Measuring the Applicability of Generative AI to Occupations](working_with_ai_measuring_the_applicability_of_generative_ai_to_occupations.md)
- [\[ACL 2026\] Justice in Judgment: Unveiling (Hidden) Bias in LLM-assisted Peer Reviews](../../ACL2026/social_computing/justice_in_judgment_unveiling_hidden_bias_in_llm-assisted_peer_reviews.md)
- [\[NeurIPS 2026\] AI-Mediated Communication Can Steer Collective Opinion](ai-mediated_communication_can_steer_collective_opinion.md)

</div>

<!-- RELATED:END -->

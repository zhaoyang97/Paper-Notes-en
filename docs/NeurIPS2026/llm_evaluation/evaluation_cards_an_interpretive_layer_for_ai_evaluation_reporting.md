---
title: >-
  [Paper Note] Evaluation Cards: An Interpretive Layer for AI Evaluation Reporting
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM Evaluation][AI evaluation reporting] To address the fragmentation and lack of contextual metadata in AI evaluation reporting, this paper introduces Evaluation Cards, an operational reporting framework and pipeline that unifies benchmark, run, and model metadata through a five-level rollout hierarchy and four interpretive signals, accompanied by an empirical audit of 5,816 models revealing widespread reproducibility and comparability gaps.
tags:
  - "NeurIPS 2026"
  - "LLM Evaluation"
  - "AI evaluation reporting"
  - "interpretive layer"
  - "reproducibility signals"
  - "cross-source comparability"
  - "evaluation cards"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/evaluation_cards_an_interpretive_layer_for_ai_evaluation_reporting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/evaluation_cards_an_interpretive_layer_for_ai_evaluation_reporting/) for clean math rendering, diagrams, and cross-venue search.

# Evaluation Cards: An Interpretive Layer for AI Evaluation Reporting

**Conference**: NeurIPS 2026  
**arXiv**: [2606.09809](https://arxiv.org/abs/2606.09809)  
**OpenReview**: [https://openreview.net/forum?id=jGvGY7wh7Q](https://openreview.net/forum?id=jGvGY7wh7Q)  
**Code**: [https://evalevalai.com/](https://evalevalai.com/)  
**Area**: LLM Evaluation  
**Keywords**: AI evaluation reporting, interpretive layer, reproducibility signals, cross-source comparability, evaluation cards  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/evaluation_cards_an_interpretive_layer_for_ai_evaluation_reporting/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/evaluation_cards_an_interpretive_layer_for_ai_evaluation_reporting/)  

## TL;DR
To address the fragmentation and lack of contextual metadata in AI evaluation reporting, this paper introduces Evaluation Cards, an operational reporting framework and pipeline that unifies benchmark, run, and model metadata through a five-level rollout hierarchy and four interpretive signals, accompanied by an empirical audit of 5,816 models revealing widespread reproducibility and comparability gaps.

## Background & Motivation
With the rapid proliferation of frontier large language models, AI evaluation results are being generated at unprecedented scale. However, these results are reported haphazardly across leaderboards, model cards, benchmark research papers, and corporate technical blogs in mutually incompatible formats. Published reports routinely omit critical runtime configurations required for interpretation—such as sampling temperature, maximum token limits, and prompt templates—while providing no standardized basis for comparing results across disparate sources. Model developers frequently engage in selective disclosure, creating evaluation blind spots that are notoriously difficult to detect. When key assumptions, task splits, and scoring rules remain opaque, an aggregate score cannot serve as an actionable claim for downstream deployment decisions or regulatory scrutiny.

The central tension lies in the mismatch between evidence and interpretation: downstream practitioners and policymakers urgently require dependable evaluation records to make high-stakes capability and safety assessments, but existing evaluation infrastructure focuses only on isolated slices of the evaluation lifecycle. Benchmark-level documentation artifacts (such as BenchmarkCards) or run-level schema repositories (such as Every Eval Ever) remain unintegrated proposals or static checklists. Such approaches impose an onerous cognitive burden on practitioners, generate disconnected information silos, and enforce a one-size-fits-all representation that overlooks the fundamentally distinct information needs of different audiences—technical researchers who demand granular reproducibility parameters versus policy actors who require plain-language provenance, risk context, and comparability caveats.

Rather than proposing another prescriptive, paper-bound checklist that evaluators will ignore, this work builds an automated, operational reporting layer on top of existing evaluation data stores. **Core idea: compose benchmark metadata, evaluation run logs, and model metadata into a five-level rollout hierarchy, compute four non-punitive interpretive signals (reproducibility, reporting completeness, provenance and risk, score comparability), and render them through calibrated reader modes for researchers and policy stakeholders.**

## Method

### Overall Architecture
Evaluation Cards functions as an open-source, operational reporting layer that canonicalizes heterogeneous evaluation data and surfaces interpretive signals. The backend pipeline operates across four stage groups: Ingest (loading and exploding raw records from upstream sources into atomic result rows), Standardize (resolving model, benchmark, and metric identities to canonical entities and joining benchmark metadata), Compute Signals (calculating per-result reproducibility, benchmark completeness, provenance attribution, and cross-source score divergence), and Output (materializing the rollout hierarchy, emitting versioned Parquet warehouse files, and rendering views via dual reader modes). Upstream inputs include Every Eval Ever (EEE) run data, Auto-BenchmarkCards meta-evaluations, and model catalogs from hub-stats and models.dev.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Heterogeneous Evaluation Sources<br/>EEE Run Data / Auto-BenchmarkCards / Model Metadata"] --> B["Ingest & Explode Stage<br/>Flatten into atomic per-result rows"]
    B --> C["Standardization & Entity Resolution<br/>Resolve canonical model, benchmark, and metric IDs"]
    C --> D["Five-Level Rollout Hierarchy<br/>Family → Composite → Benchmark → Split → Metric"]
    D --> E["Four Interpretive Signals Computation<br/>Reproducibility / Completeness / Provenance / Comparability"]
    E --> F["Dual Reader Modes & Warehouse Output<br/>Research Mode / Summary Mode / Parquet files"]
```

### Key Designs

**1. Five-Level Rollout Hierarchy: Resolving Granular Traceability**
Conventional evaluation reporting treats each result as a flat `(model, benchmark, score)` triple. This flattening obscures internal benchmark composition—such as subject-level splits in reasoning benchmarks (algebra vs. geometry in MATH), multi-language setups in SWE-bench, or composite aggregations across distinct sub-benchmarks on leaderboards. Evaluation Cards replaces flat triples with a structured five-level rollout hierarchy: Family (a cluster of methodologically related benchmarks, e.g., SWE-bench), Composite (an umbrella aggregation suite, e.g., Artificial Analysis Index), Benchmark (a standalone evaluation dataset and protocol, e.g., GSM8K or IFEval), Split (a subcategory or language slice, e.g., advanced-math), and Metric (the specific scoring rule, e.g., accuracy or pass@1). For instance, a reported GPT-5 MATH score resolves unambiguously to `MATH-family → artificial_analysis → MATH-500 → advanced-math → accuracy`. This design allows integrity warnings to attach directly to precise metric paths rather than broad benchmark names, enables readers to drill down and verify whether a high-level marketing claim is grounded in comprehensive evidence, and disambiguates measurements sharing a label but differing in setup.

**2. Multi-Pass Standardization and Entity Resolver: Unifying the Entity Space**
Because upstream repositories and company reports employ disparate naming conventions (e.g., `gpt-4`, `gpt-4-0613`, or `OpenAI GPT-4`), Evaluation Cards introduces a deterministic cleaning and registry lookup pipeline. The pipeline first applies surface normalization (lowercasing and collapsing delimiters), extracts family/version suffixes, and parses parameterized metrics (such as normalizing `pass@k` into a unified metric family with $k$ as a parameter). It then queries an entity registry containing alias tables and external registries (hub-stats and models.dev) across three tiered matching strategies: Exact Alias Match, Normalized Match, and Fuzzy Stem Match (which strips narrow, known packaging or quantization suffixes to prevent improper merging of distinct models). Unresolved strings flow through untouched for human curation. Evaluated on 200 randomly sampled entities per type, the resolver achieved 98.3% accuracy on models, 77.4% on benchmarks, and 86.7% on metrics.

**3. Four Interpretive Signals: Formalizing Evaluation Integrity**
The framework formalizes four non-punitive signals grounded in practitioner needs:
- **Reproducibility**: Defined over a minimal re-run sub-schema $F_{\text{repro}}=\{\text{temperature}, \text{max\_tokens}\}$ (extended with $\text{harness}, \text{eval\_plan}, \text{eval\_limits}$ for agentic evaluations). For any triple $r=(m, b, \mu)$, a reproducibility gap is flagged whenever any required parameter is omitted: $G_{\text{repro}}(r)=1-\prod_{f\in F_{\text{repro}}}\text{pop}(f,r)$, surfacing the exact missing fields in the UI.
- **Reporting Completeness**: Evaluated against an operationalized 28-field schema $F$ across the evaluation lifecycle. For benchmark $b$, the completeness score $C(b)=\frac{1}{28}\sum_{f\in F}s(f,b)$ assigns binary values to fully populated/reserved fields and fractional values $s(f,b)=\frac{1}{|\text{sub}(f)|}\sum_{f'\in\text{sub}(f)}\text{pop}(f',b)$ to partially populated multi-item fields.
- **Provenance & Risk**: Tracks the evaluator relationship $\rho(r)\in\{\text{first\_party}, \text{third\_party}, \text{collaborative}\}$ to detect developer-only reporting monopolies $\text{FPO}(m,b,\mu)$, while propagating downstream AI risk category tags $\mathcal{K}(b)$ derived from Auto-BenchmarkCards and IBM AI Atlas Nexus.
- **Comparability**: Across the metric scale $[\mu_{\min}, \mu_{\max}]$ using a uniform 5% spread threshold $\theta=0.05$, the system flags both variant divergence $D_{\text{var}}$ (differences across setups by the same party) and cross-party divergence $D_{\text{cp}}$:
$$D_{\text{cp}}(m,b,\mu)=\mathbf{1}\left(|\mathcal{P}(m,b,\mu)|>1 \land \frac{\max_p\sigma(p)-\min_p\sigma(p)}{\mu_{\max}-\mu_{\min}} > \theta\right)$$
Whenever $D_{\text{comp}}=\max(D_{\text{var}}, D_{\text{cp}})$ is active, the underlying mismatched configuration fields are surfaced alongside the scores.

**4. Dual Reader Modes: Calibrated for Researchers and Policymakers**
Recognizing that different stakeholders approach the same evaluation data with different questions, Evaluation Cards renders identical underlying records through two audience-calibrated modes. Research Mode exposes exhaustive methodological parameters, listing specific missing hyperparameters, unpacking LLM-as-a-judge system prompts and judge models, and highlighting nuanced configuration differences across runs. Conversely, Summary Mode prioritizes non-technical decision contexts and accountability. It translates technical flags into plain-language warnings (e.g., converting a reproducibility gap into "How this model was prompted during testing is not documented"), articulates risk tags and provenance narratives, compresses metric definitions into intuitive guidance ("Higher scores rank higher"), and highlights three standardized summary notes: What it measures, Main caveat, and Intended for.

### A Worked Example
Consider an evaluation record of OpenAI GPT-5 on MATH-500 ingested from three reporting organizations: LLM Stats (reporting 84.7%), a third-party audit (reporting 91.2%), and Artificial Analysis (reporting 98.9%). 
1. The standardization layer resolves the model string to `openai/gpt-5`, the benchmark to canonical `math_500`, and the metric to `accuracy`.
2. The rollout hierarchy maps the score to `MATH-family → artificial_analysis → MATH-500 → advanced-math → accuracy`.
3. The signal computation module observes a score spread of $(0.989 - 0.847) / 1.0 = 14.2\% > 5\%$, triggering the cross-party divergence flag $D_{\text{cp}}=1$.
4. Under Research Mode, the interface highlights the configuration discrepancy: Artificial Analysis utilized chain-of-thought (CoT) prompting with zero temperature, whereas LLM Stats omitted temperature and employed a zero-shot direct prompt. Under Summary Mode, the interface presents a clear narrative caution: "Scores for this model diverge significantly across reporting organizations (spread of 14.2%), and 95% of associated reports lack necessary prompt and generation settings."

## Key Experimental Results

### Main Results
The deployed Evaluation Cards monitoring platform audited 101,955 reported results across 5,816 models and 635 benchmarks contributed by 30 organizations. The analysis exposes structural reporting gaps across reproducibility, documentation completeness, reporting provenance, and cross-source comparability.

| Audit Dimension | Scope & Evaluated Unit | Primary Metric | Observed Value | Finding & Interpretation |
|---|---|---|---|---|
| Result-Level Reproducibility Gap | 50,461 (model, benchmark, metric) triples | Missing $\ge 1$ minimal repro field | **96.5%** | 48,698 triples fail basic re-executability criteria |
| Common Hyperparameter Omission | 50,461 triples | `max_tokens` / `temperature` missingness | **95.6% / 93.9%** | Standard generation settings are almost universally omitted |
| Agentic Parameter Omission | Agentic benchmark subset triples | `eval_plan` / `eval_limits` missingness | **100.0% / 100.0%** | Scaffolding, agent plans, and limits are entirely undocumented |
| 1st vs. 3rd Party Reproducibility | 180 paired (model, benchmark) reports | Mean base field completion rate | **0.0% vs. 16.6%** | Developer self-reports show complete absence of repro metadata |
| Benchmark Documentation Completeness| 635 canonical benchmarks | Median completeness score across 28 fields | **10.7%** | Metadata beyond the numeric score itself is systematically thin |
| Evaluation Provenance Monopoly | 49,865 (model, benchmark) pairs | Reported by a single organization | **98.2%** | Only 1.8% of model-benchmark pairs have multi-source reports |
| Cross-Party Score Divergence | 181 multi-organization metric groups | Score divergence exceeding 5% threshold | **51.9%** | Over half of multi-source evaluations show substantial score splits |

### Ablation Study
The table below details the performance of the entity standardization resolver across entity classes (evaluated on 200 uniformly sampled items each from the EEE corpus), alongside the breakdown of first-party reporting monopoly across benchmark domains.

| Evaluated Target / Domain Class | Sample Size / Basis | Metric | Observed Score | Description & Operational Insight |
|---|---|---|---|---|
| Model Entity Resolution | 200 random model identifiers | Resolution Accuracy | **98.3%** | Stem matching cleanly collapses quantization and format variants |
| Benchmark Entity Resolution | 200 random benchmark identifiers | Resolution Accuracy | **77.4%** | Degraded by diverse abbreviations and non-standard naming |
| Metric Entity Resolution | 200 random metric identifiers | Resolution Accuracy | **86.7%** | Successfully unbundles compound expressions (e.g., CoT accuracy) |
| Agentic Benchmark Provenance | Agentic evaluation pairs | First-party only reporting share | **15.1%** | High execution cost leads to developer monopoly in agent evaluations |
| General Benchmark Provenance | General capability pairs | First-party only reporting share | **12.5%** | Developers prioritize self-reporting unverified high scores on general suites |
| Safety Benchmark Provenance | Safety & red-teaming pairs | First-party only reporting share | **0.8%** | Safety reporting is dominated by independent third-party evaluations |

### Key Findings
- **Developer self-reporting represents the primary reproducibility blind spot**: On 180 paired model-benchmark evaluations reported by both first and third parties, first-party rows populated an average of 0.0% of base reproducibility fields (compared to 16.6% for third parties), demonstrating that corporate tech reports frequently withhold basic generation parameters.
- **High raw score availability conceals severe contextual deficits**: While numeric score fields achieved 100.0% population, benchmark preregistration (`preregistration_url`) and maintenance status (`lifecycle_status`) stood at 0.0%, driving median benchmark documentation completeness to just 10.7%.
- **Cross-source verification is rare and frequently contradictory**: 98.2% of model-benchmark evaluations rely on a single reporting organization. Where multiple evaluators report on the same model and benchmark, 51.9% of metric groups diverge by more than 5% of the metric range (for example, Llama 3.2 scores on MMLU-Pro differ by 40.9% between Hugging Face and Arcadia Impact).

## Highlights & Insights
- **Operationalization over paper checklists**: Unlike prior documentation frameworks that failed to gain adoption due to manual data-entry burdens, Evaluation Cards integrates directly with automated run logs (EEE) and LLM-extracted metadata (Auto-BenchmarkCards), enabling continuous, friction-free reporting at scale.
- **Non-judgmental diagnostic cues**: Evaluation Cards refrains from issuing punitive letter grades or pass/fail verdicts, choosing instead to present objective structural omissions and divergence flags that expose measurement fragility without alienating developers.
- **Audience-differentiated evidence presentation**: Decoupling the rendering layer into Research and Summary modes bridges the gap between deep technical auditing and actionable governance, providing tailored interfaces for practitioners and regulators alike.

## Limitations & Future Work
- **Vulnerability to upstream extraction noise**: Evaluation Cards acts as an integration and interpretive layer, meaning its completeness and comparability metrics inherit any inaccuracies or factual omissions present in Auto-BenchmarkCards or EEE.
- **Absence of structured data contamination fields**: Data contamination remains captured solely through unstructured free-text limitations rather than dedicated, queryable schema fields that contribute to completeness scores.
- **Restriction to English-centric text LLM benchmarks**: The current catalog focuses almost exclusively on English-language large language models, omitting multimodal models and non-English benchmarks.

## Related Work & Insights
- **vs. Model Cards / BenchmarkCards**: Earlier documentation artifacts addressed static, isolated components of the ML lifecycle and relied on manual population; Evaluation Cards dynamically connects benchmark metadata, run executions, and model descriptors into a unified traceable record.
- **vs. Every Eval Ever (EEE)**: EEE standardizes low-level execution logs but defers entity deduplication and contextual interpretation; Evaluation Cards provides the canonicalization, rollout hierarchy, and audience-facing interpretive layer that turns raw run logs into decision-ready insights.
- **vs. HELM / Open LLM Leaderboard**: Centralized leaderboards aggregate flat scores under proprietary or fixed harnesses; Evaluation Cards contextualizes scores across multiple independent evaluators, flagging hidden prompt variations and score divergence across organizations.

## Rating
- Novelty: ⭐⭐⭐⭐ [Introduces the first operational cross-layer interpretive framework with a five-level rollout hierarchy for AI evaluation reporting]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Exhaustive empirical audit spanning 5,816 models, 635 benchmarks, and over 100,000 evaluation results]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous formal definitions, extensive systematic literature synthesis (52 papers), and well-grounded stakeholder interviews]
- Value: ⭐⭐⭐⭐⭐ [Addresses an urgent coordination failure in the AI evaluation ecosystem with immediate relevance to AI governance and reproducible benchmarking]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Can We Trust Item Response Theory for AI Evaluation?](can_we_trust_item_response_theory_for_ai_evaluation.md)
- [\[NeurIPS 2026\] AI GAMESTORE: Scalable, Open-Ended Evaluation of Machine General Intelligence with Human Games](ai_gamestore_scalable_open-ended_evaluation_of_machine_general_intelligence_with.md)
- [\[NeurIPS 2026\] FinReasoning: A Hierarchical Benchmark for Reliable Financial Research Reporting](https://en.papernotes.org/NeurIPS2026/llm_evaluation/finreasoning_a_hierarchical_benchmark_for_reliable_financial_research_reporting/)
- [\[ICLR 2026\] Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation](../../ICLR2026/llm_evaluation/holistic_agent_leaderboard_the_missing_infrastructure_for_ai_agent_evaluation.md)
- [\[NeurIPS 2026\] AI Evaluation Should Require Standardized Item-Level Data Releases](ai_evaluation_should_require_standardized_item-level_data_releases.md)

</div>

<!-- RELATED:END -->

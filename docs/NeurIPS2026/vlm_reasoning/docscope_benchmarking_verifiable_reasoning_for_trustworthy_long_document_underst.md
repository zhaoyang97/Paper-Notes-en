---
title: >-
  [Paper Note] DocScope: Benchmarking Verifiable Reasoning for Trustworthy Long-Document Understanding
description: >-
  [NeurIPS 2026][VLM Reasoning][Multimodal Large Language Models] DocScope formulates long-document QA as a four-stage structured reasoning trajectory prediction task (pages, bounding boxes, facts, answer) and shows that even among correct answers, the complete evidence-chain rate tops out at only 29%, demonstrating that end-to-end accuracy cannot proxy for reasoning verifiability.
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "Multimodal Large Language Models"
  - "Long-Document QA"
  - "Verifiable Reasoning"
  - "Evidence Grounding"
  - "Fine-Grained Audit"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/docscope_benchmarking_verifiable_reasoning_for_trustworthy_long_document_underst/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/docscope_benchmarking_verifiable_reasoning_for_trustworthy_long_document_underst/) for clean math rendering, diagrams, and cross-venue search.

# DocScope: Benchmarking Verifiable Reasoning for Trustworthy Long-Document Understanding

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08888](https://arxiv.org/abs/2605.08888)  
**Code**: [https://github.com/MiliLab/DocScope](https://github.com/MiliLab/DocScope)  
**Area**: VLM Reasoning  
**Keywords**: Multimodal Large Language Models, Long-Document QA, Verifiable Reasoning, Evidence Grounding, Fine-Grained Audit  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/docscope_benchmarking_verifiable_reasoning_for_trustworthy_long_document_underst/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/docscope_benchmarking_verifiable_reasoning_for_trustworthy_long_document_underst/)  

## TL;DR
DocScope formulates long-document QA as a four-stage structured reasoning trajectory prediction task (pages, bounding boxes, facts, answer) and shows that even among correct answers, the complete evidence-chain rate tops out at only 29%, demonstrating that end-to-end accuracy cannot proxy for reasoning verifiability.

## Background & Motivation
Multimodal Large Language Models (MLLMs) have made tremendous strides in document processing and are increasingly deployed in high-stakes, document-intensive domains such as finance, healthcare, and legal compliance. In realistic long-document question answering, delivering a standalone text answer is no longer sufficient. Trustworthy decision-making demands auditable reasoning traces, where every assertion can be verified against specific grounding evidence in the source document.

However, existing evaluations suffer from three critical blind spots. First, prior multimodal citation benchmarks often rely on pre-filtered or fixed evidence pools, bypassing the realistic challenge of navigating 35–100 page visually rich documents where evidence is widely dispersed across pages. Second, evidence supervision has typically remained coarse—confined to document IDs, passages, or page-level citations—which fails to localize evidence within complex multi-column layouts containing interleaved tables, charts, and captions. Third, existing long-document benchmarks use evidence annotations merely for dataset curation or post-hoc inspection rather than requiring models to explicitly generate a complete, structured reasoning trajectory. Consequently, models frequently guess correct answers via spurious surface correlations without retrieving or understanding the true supporting evidence.

The angle of attack in this work is that long-document QA must be restructured as an explicit trajectory prediction problem audited via inter-stage decoupling. **The core idea is to formulate long-document QA as a four-stage structured reasoning trajectory prediction problem—outputting evidence pages, bounding-box regions, factual statements, and a final answer—supported by 1,124 human-annotated questions and a decoupled evaluation protocol that independently isolates retrieval, localization, perception, and reasoning bottlenecks.**

## Method

### Overall Architecture
DocScope models long-document question answering as structured prediction over full, visually rich PDF documents. Given a document $\mathcal{D}=\{p_1, \dots, p_N\}$ of $N$ pages and a natural language question $q$, the model must predict an explicit four-tuple reasoning trajectory:

$$y = (\mathcal{P}, \mathcal{R}, \mathcal{F}, a)$$

In this formulation, $\mathcal{P} \subseteq \{1, \dots, N\}$ specifies the page indices where evidence resides; $\mathcal{R}$ designates normalized bounding boxes $[x_1, y_1, x_2, y_2] \in [0,1]^2$ on those pages; $\mathcal{F}$ provides atomic factual statements distilled from those localized visual areas; and $a$ represents the final answer deduced from the extracted facts. Any defect across the chain—an omitted page, an off-target region, or a hallucinated fact—renders the reasoning trajectory unverifiable. Crucially, DocScope introduces inter-stage decoupling: downstream metrics for regions and facts are evaluated strictly on correctly retrieved pages $\hat{\mathcal{P}} = \mathcal{P} \cap \mathcal{P}^*$, preventing upstream retrieval misses from cascading into and confounding fine-grained perception metrics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Visually Rich Full PDF Pages<br/>Input Document & Question"] --> B["Page Localization Stage<br/>Predict Evidence Page Set"]
    B --> C["Inter-Stage Decoupling Filter<br/>Compute Correct Intersection Pages"]
    C --> D["Region Grounding Stage<br/>Predict Evidence Bounding Boxes"]
    D --> E["Fact Extraction Stage<br/>Extract Atomic Factual Statements"]
    E --> F["Answer Verification Stage<br/>Semantic Equivalence & Refusal Check"]
```

### Key Designs

**1. Structured Reasoning Trajectory Formulation & Inter-Stage Decoupling: Isolating Upstream Cascading Errors**

Traditional document QA benchmarks conflate retrieval failure with reasoning failure: if a model misses a page, all subsequent bounding-box and answering evaluations collapse, obscuring the root cause of error. DocScope addresses this by formalizing an explicit four-level trajectory and evaluating stages conditionally. Page localization is evaluated via exact-match Precision, Recall, and F1 between predicted pages $\mathcal{P}$ and ground truth $\mathcal{P}^*$. Downstream bounding-box and fact extraction metrics are conditioned strictly on the correctly recalled page intersection $\hat{\mathcal{P}} = \mathcal{P} \cap \mathcal{P}^*$. This inter-stage decoupling isolates within-page visual perception from long-context document search.

**2. Visual LLM-as-a-Judge for Region Grounding: Aligning with Human Spatial Tolerance**

Evaluating bounding boxes in dense document layouts with rigid geometric metrics like IoU severely penalizes acceptable spatial variations (e.g., tight text boxes vs. row-level table selections). DocScope deploys a calibrated multimodal judge (GPT-5.5, selected via human alignment studies with Cohen's $\kappa=0.821$) that inspects page renderings overlaid with gold (green) and predicted (red) boxes. The judge classifies each gold box into `covered`, `imprecise`, or `not_covered`. Let $c_{q,p}$ be covered boxes, $m_{q,p}$ be imprecise boxes, $|G_{q,p}|$ be total gold regions, and $n_{q,p}^{\mathrm{pred}}$ be predicted boxes on page $p \in \hat{\mathcal{P}}_q$. Defining $h=c$ for strict mode and $h=c+m$ for lenient mode, precision and recall are computed as:

$$\mathrm{R}=\frac{\sum_{q}\sum_{p \in \hat{\mathcal{P}}_q} h_{q,p}}{\sum_{q}\sum_{p \in \hat{\mathcal{P}}_q}|G_{q,p}|},\qquad\mathrm{P}=\frac{\sum_{q}\sum_{p \in \hat{\mathcal{P}}_q}\min(h_{q,p},\;n_{q,p}^{\mathrm{pred}})}{\sum_{q}\sum_{p \in \hat{\mathcal{P}}_q}n_{q,p}^{\mathrm{pred}}}$$

Capping the precision numerator by $n_{q,p}^{\mathrm{pred}}$ prevents models from artificially gaming recall through whole-page boxes or dense grid spamming.

**3. Atomic Fact Consistency & Semantic Answer Auditing: Penetrating Visual Hallucination**

To confirm whether models genuinely perceive information within predicted boxes rather than fabricating claims, DocScope extracts atomic factual statements $\mathcal{F}$. A calibrated text judge (Qwen3.6-Plus) audits each extracted claim against the gold facts on verified pages:

$$\mathrm{Consistency}=\frac{\sum_{q}\bigl|\{f\in\mathcal{F}_{q}\mid\ell(f)=\texttt{consistent}\}\bigr|}{\sum_{q}|\mathcal{F}_{q}|}$$

For final answer verification, the judge evaluates semantic equivalence against gold answers, strictly verifying numbers, entities, dates, and calculations while tolerating minor surface formatting. The benchmark also includes 78 unanswerable questions to rigorously audit ungrounded hallucinations and measure whether models can reliably abstain when supporting evidence is absent.

## Key Experimental Results

### Main Results
DocScope benchmarks 6 proprietary frontier models, 12 open-weight models (8B to 1T parameters, covering dense and MoE architectures), 2 Agentic RAG frameworks, and 3 end-to-end document-specific architectures.

| Model | Total Params | Act. Params | Page Loc. F1 | Region Strict F1 | Region Lenient F1 | Fact Cons. | ACC (All) |
|---|---|---|---|---|---|---|---|
| **Gemini 3.1 Pro** | – | – | 87.6 | 39.7 | 58.9 | 68.7 | 78.9 |
| **Gemini 3.1 Flash Lite** | – | – | 83.8 | 36.2 | 54.3 | 70.7 | 68.1 |
| **Claude Opus 4.7** | – | – | 86.0 | 42.9 | 63.0 | 77.4 | 76.0 |
| **Claude Sonnet 4.6** | – | – | 84.0 | 44.5 | 55.3 | 72.1 | 70.5 |
| **GPT-5.4** | – | – | 78.4 | 57.4 | 71.9 | 59.4 | 62.7 |
| **Qwen3.6 Plus** | – | – | 78.9 | 29.6 | 45.5 | 66.4 | 66.8 |
| **Qwen3.5-397B-A17B** | 397B | 17B | 74.1 | 24.3 | 48.8 | 58.7 | 63.8 |
| **Qwen3.5-27B** | 27B | 27B | 82.1 | 28.8 | 45.2 | 61.3 | 66.4 |
| **Qwen3-VL-235B-A22B** | 235B | 22B | 72.1 | 27.2 | 47.7 | 58.6 | 51.4 |
| **Gemma-4-31B** | 31B | 31B | 76.9 | 27.3 | 38.9 | 73.6 | 59.4 |
| **SimpleDoc (Agentic RAG)** | – | – | – | – | – | – | 50.5 |
| **Docopilot 8B (E2E)** | 8B | 8B | – | – | – | – | 7.4 |

### Ablation Study
The authors analyze evidence-chain completeness among answer-correct samples (taking the top-grounding model GPT-5.4 as a primary case) and perform an Oracle Evidence Access Study across cumulative stages.

| Evaluation Configuration / Condition | Metric / Ratio | Note |
|---|---|---|
| **GPT-5.4 Correct Answers: Fully Reliable Chain (P✓ B✓ F✓)** | 29.06% | Even the strongest grounding model has verifiable chains on <30% of correct answers |
| **GPT-5.4 Correct Answers: Partially Reliable Chain** | 51.92% | Pages found but regions or facts incomplete; relies on guesswork to answer |
| **GPT-5.4 Correct Answers: Completely Unreliable Chain (P✗ B✗ F✗)** | 19.02% | Zero gold evidence pages or regions recalled; purely hallucinated correct guesses |
| **Claude Sonnet 4.6 (Standard Full-Doc Setting)** | 70.5% ACC | Baseline requiring autonomous end-to-end retrieval and reasoning |
| **Claude Sonnet 4.6 (+ Oracle Gold Pages)** | 74.6% ACC (+4.1) | Eliminates page-search burden; modest accuracy gain |
| **Claude Sonnet 4.6 (+ Oracle Gold Regions)** | 75.8% ACC (+1.2) | Eliminates bounding-box localization burden; marginal improvement |
| **Claude Sonnet 4.6 (+ Oracle Gold Facts)** | 92.0% ACC (+16.2) | Eliminates visual perception and chart OCR burden; massive performance surge |

### Key Findings
- **Answer Accuracy Decouples from Evidence Reliability**: Across all evaluated models, the highest proportion of complete, verifiable evidence chains among correctly answered samples is only 29.06% (GPT-5.4). Nearly 20% of correct answers have no overlap with gold evidence pages. Relying solely on final answer accuracy substantially overestimates actual reliability.
- **Region Grounding is the Primary Trajectory Bottleneck**: Across all systems, scores plunge by over 40 percentage points between Page Localization F1 and Strict Region F1. Models locate the target page relatively well but struggle to isolate specific table rows, subfigures, or text blocks.
- **Fact Perception and Extraction Bounds Overall Reasoning**: Cumulative oracle access reveals that supplying oracle pages (+4.1 pp) or oracle regions (+1.2 pp) yields small gains, whereas supplying oracle facts surges accuracy to 92.0% (+16.2 pp on Claude Sonnet 4.6). Error analysis confirms that 76.5% of fact extraction failures stem directly from perceptual misreading of charts, tables, and dense OCR text.
- **Activated Parameter Count Matters More Than Total Scale**: Within the same model family, dense models consistently outperform their MoE counterparts despite having fewer total parameters (e.g., dense Qwen3.5-27B achieves 66.4% ACC vs. MoE Qwen3.5-122B-A10B at 63.6% ACC). Trajectory-level long-document reasoning demands sustained, dense compute capacity.
- **Evidence Dispersion Drives Difficulty More Than Raw Page Count**: Answer accuracy drops sharply when the gap between adjacent evidence pages widens and when evidence splits across disconnected document clusters, exposing weaknesses in long-range cross-page associative attention.

## Highlights & Insights
- **Four-Stage Decoupled Evaluation Protocol**: Decomposing long-document QA into page localization, region grounding, fact extraction, and answer verification with intersection-based decoupling prevents error cascading and provides a rigorous audit diagnostic for multimodal systems.
- **Conservative-to-Aggressive Strategy Shift**: In the oracle study, providing gold pages counter-intuitively lowered strict region F1 for frontier models. Under full documents, models conservatively predict large bounding boxes that encompass evidence by chance; once restricted to a single page, they attempt fine-grained row-level localization but mislocalize onto neighboring rows.
- **Model Refusal Capability is Scale-Independent**: Refusal accuracy on unanswerable questions correlates weakly with model scale; smaller open-weight models (e.g., Qwen3.5, Gemma-4) achieve refusal rates exceeding several proprietary systems, indicating that safety alignment on missing information is an orthogonal capability dimension.

## Limitations & Future Work
- **Lack of Minimal Evidence Uniqueness in Long Documents**: In 50–100 page documents, identical or semantically redundant facts frequently recur across multiple sections, making it challenging for human annotators to guarantee an exhaustive, strictly minimal ground-truth evidence set.
- **Single-Language Focus**: The current document corpus focuses exclusively on English-language PDFs; expanding to multi-lingual enterprise documents and dynamic multimodal formats represents a key next step.

## Related Work & Insights
- **vs. MMLongBench-Doc / LongDocURL**: Existing long-document benchmarks primarily evaluate final answer accuracy, utilizing evidence metadata solely for post-hoc analysis. DocScope enforces explicit end-to-end trajectory generation with independent multi-level verification.
- **vs. MCiteBench / MAVIS**: Prior multimodal attribution benchmarks rely on pre-retrieved pools or short isolated snippets. DocScope evaluates models on raw, native 35–100 page visually rich documents, exposing real-world multi-hop search and fine-grained visual parsing challenges.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates long-document QA as a four-stage verifiable trajectory prediction task with decoupled inter-stage auditing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 6 proprietary, 12 open-weight, and 5 specialized frameworks, supported by oracle ablations and manual error categorization.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly structured formulation, rigorous metric definitions, and lucid empirical insights.
- Value: ⭐⭐⭐⭐⭐ Exposes the substantial gap between answer correctness and evidence verifiability, establishing crucial standards for trustworthy multimodal systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] DocSeeker: Structured Visual Reasoning with Evidence Grounding for Long Document Understanding](../../CVPR2026/vlm_reasoning/docseeker_long_document_understanding.md)
- [\[AAAI 2026\] FinMMDocR: Benchmarking Financial Multimodal Reasoning with Scenario Awareness, Document Understanding, and Multi-Step Computation](../../AAAI2026/vlm_reasoning/finmmdocr_benchmarking_financial_multimodal_reasoning_with_scenario_awareness_do.md)
- [\[NeurIPS 2026\] MMOU: A Massive Multi-Task Omni Understanding and Reasoning Benchmark for Long and Complex Real-World Videos](mmou_a_massive_multi_task_omni_understanding_and_reasoning_benchmark_for_lo.md)
- [\[ACL 2025\] LongDocURL: a Comprehensive Multimodal Long Document Benchmark Integrating Understanding, Reasoning, and Locating](../../ACL2025/vlm_reasoning/longdocurl_multimodal_long_doc.md)
- [\[NeurIPS 2026\] GeoSym127K: Scalable Symbolically-Verifiable Synthesis for Multimodal Geometric Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/geosym127k_scalable_symbolically_verifiable_synthesis_for_multimodal_geometric_r/)

</div>

<!-- RELATED:END -->

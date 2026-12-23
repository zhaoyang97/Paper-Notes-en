---
title: >-
  [Paper Note] InFi-Check: Interpretable and Fine-Grained Fact-Checking of LLMs on Grounding Documents
description: >-
  [EMNLP 2026][llm_reasoning][Fact-Checking] Proposes InFi-Check, a controlled data synthesis and evaluation framework that equips 8B LLMs with fine-grained 6-type hallucination detection, grounding evidence extraction, justification reasoning, and factual correction.
tags:
  - EMNLP 2026
  - llm_reasoning
  - Fact-Checking
  - Hallucination Detection
  - Interpretability
date: 2026-11-10
content_hash: 8dae7d624958d417
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/infi_check_interpretable_and_fine_grained_fact_checking_of_llm/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/infi_check_interpretable_and_fine_grained_fact_checking_of_llm/) for clean math rendering, diagrams, and cross-venue search.

# InFi-Check: Interpretable and Fine-Grained Fact-Checking of LLMs on Grounding Documents

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1136/)  
**Code**: [https://github.com/Phosphor-Bai/InFi-Check](https://github.com/Phosphor-Bai/InFi-Check)  
**Area**: LLM Reasoning  
**Keywords**: Fact-Checking, Hallucination Detection, Fine-Grained Classification, Interpretability, Controlled Data Synthesis  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/infi_check_interpretable_and_fine_grained_fact_checking_of_llm/](https://en.papernotes.org/EMNLP2026/llm_reasoning/infi_check_interpretable_and_fine_grained_fact_checking_of_llm/)  

## TL;DR
Addressing the lack of interpretability and categorical oversimplification in document-grounded LLM fact-checking, InFi-Check introduces a controlled 5-stage synthesis pipeline yielding 15.6k training instances and the benchmark InFi-Check-FG, training 8B InFi-Checkers that simultaneously output grounding evidence, 6 fine-grained error types, chain-of-thought justifications, and corrections, outperforming GPT-4o and o3 by over 27% balanced accuracy.

## Background & Motivation
Large language models (LLMs) have substantially advanced document-grounded tasks such as question answering, abstractive summarization, and retrieval-augmented generation (RAG). Despite these capabilities, models frequently generate hallucinated statements that directly contradict or lack evidential support in reference documents, introducing severe safety and compliance hazards into high-stakes domains such as medicine and law. To address this risk, research on factuality evaluation has proliferated, spanning natural language inference (NLI), question-answering consistency, atomic fact decomposition, and synthetic data fine-tuning. However, the vast majority of current fact-checking approaches frame the task as a binary classification problem, outputting a coarse verdict indicating whether a generated response contains an error.

This binary formulation incurs two crippling bottlenecks. The first is a **severe lack of interpretability**: black-box binary verdicts provide neither the supporting citations in the source document nor the rationale explaining why a claim is unfaithful. Without explicit grounding citations and localized reasoning paths, end-users cannot verify the validity of the checker's verdict, and downstream post-editing modules cannot execute targeted factual corrections. The second limitation is the **complete absence of fine-grained error discrimination**: hallucinations in natural text stem from heterogeneous linguistic phenomena, spanning intra-propositional predicate distortions, entity substitutions, circumstance swaps, cross-sentence coreference misalignments, discourse relation reversals, and entirely extrinsic fabrications. Collapsing these distinct failure modes into an undifferentiated negative label obscures the underlying error mechanisms, hindering diagnostic model analysis and tailored hallucination mitigation.

Bridging these gaps requires a holistic fact-checking paradigm capable of identifying fine-grained error categories while providing transparent evidence attribution and corrections. Nevertheless, scaling human annotations for fine-grained linguistic errors with full explanatory rationales is prohibitively expensive, and vanilla LLM generations rarely cover long-tail discourse and temporal reasoning bugs with reliable balance. The key insight of this paper is that structured counterfactual perturbations guided by chain-of-thought prompting can systematically induce realistic, multi-level hallucinations while natively generating traceable justifications. **Core idea: construct a controlled 5-stage synthesis pipeline spanning 6 linguistic error categories and 9 generation strategies to produce verified grounded claims, explicit citations, diagnostic justifications, and corrections, training an end-to-end InFi-Checker that performs sentence-level fine-grained factuality verification.**

## Method

### Overall Architecture
The InFi-Check framework comprises two main pillars: a systematic, **controlled data synthesis pipeline** that constructs the large-scale training set InFi-Check-TR (15,660 samples) and the human-verified benchmark InFi-Check-FG (519 samples); and an end-to-end factuality verification model, **InFi-Checker**. Given a reference document and an evaluation claim, InFi-Checker conducts sentence-by-sentence verification and outputs a structured JSON diagnosis containing four essential components: grounding evidence sentences from the document, fine-grained error classification, a natural language justification of the error, and a concrete factual correction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source Document & Initial Context"] --> B["Multi-Model Cross-Verified Grounded Claim & Evidence Extraction"]
    B --> C["Stratified Fine-Grained Hallucination Injection"]
    C --> D["Chain-of-Thought Structured Justification & Correction Synthesis"]
    D --> E["Conservative Dual-Stage Quality Filtering & Benchmark Curation"]
    E --> F["End-to-End Interpretable Fact-Checking Model InFi-Checker"]
```

### Key Designs
**1. Multi-Model Cross-Verified Grounded Claim & Evidence Extraction: Addressing Source Hallucinations and Generator Bias**  
Existing synthetic datasets typically perturb externally crawled summaries or raw claims, which often already suffer from latent factual unfaithfulness. InFi-Check instead starts directly from clean source documents (drawn from news and encyclopedic corpora) and generates grounded claims using a summarization objective. For each generated claim sentence, advanced LLMs extract the exact grounding sentences from the source document. To prevent self-preference bias and eliminate hallucinations in the base claims, a multi-model committee (combining Claude-3.7-Sonnet, Qwen-2.5, and Gemini-1.5/2.0) executes majority voting on whether each sentence is strictly supported. Sentences failing the threshold undergo constrained rewriting against the extracted evidence until unanimous factual support is achieved. This ensures that every seed claim is 100% factually grounded before error injection begins.

**2. Stratified Fine-Grained Hallucination Injection: Systematically Covering Semantic, Discourse, and Extrinsic Error Taxonomies**  
Moving beyond superficial entity-swapping tricks, InFi-Check adapts Frame Semantics and Linguistic Discourse Analysis to establish 6 major hallucination categories operationalized through 9 targeted perturbation strategies:
- **Semantic-Level Errors**:
    - *Predicate Errors (PredE)*: via relation swapping (Swap Relation) or modifying predictive assertions (Modifying Predictions, mutating modal verbs like "forecast" or "might" into definitive completed events).
    - *Entity Errors (EntE)*: via entity swapping (Swap Entities) or phrase compression (Compressing Phrases, over-simplifying nuanced domain expressions such as "net revenue attributable to the parent company" into broad "net revenue").
    - *Circumstance Errors (CircE)*: via circumstance swapping (Swap Circumstances, altering temporal, spatial, numerical, or participant attributes).
- **Discourse-Level Errors**:
    - *Co-reference Errors (CorefE)*: via pronoun swapping (Swap Pronouns, anonymizing entities into pronouns before swapping) or sentence merging (Merging Sentences, conflating attributes of distinct subjects into a single subject).
    - *Discourse Link Errors (LinkE)*: via logical relation reversal (Reverse Logic, flipping temporal or causal relationships between connected propositions).
- **Extrinsic-Level Errors (OutE)**:
    - Extrinsic addition (Add Extrinsic Information, injecting plausible yet entirely unsubstantiated entities, events, or numerical figures).

**3. Chain-of-Thought Structured Justification & Correction Synthesis: Constructing Transparent Diagnostic Records**  
Merely producing perturbed strings leaves models without explanatory capability. In InFi-Check, the error generator LLM is guided through an explicit chain-of-thought (CoT) reasoning prompt requiring four sequential intermediate outputs: (a) the chosen target element within the claim; (b) the precise perturbation strategy applied; (c) an explicit specification of the unfaithful information introduced; and (d) a contextual justification contrasting the modified assertion with the source document evidence. Because perturbations are systematically applied to known grounded text, the original unperturbed claim serves as a natural ground-truth correction. These elements are packaged into a unified sentence-by-sentence JSON schema, providing end-to-end supervision that couples category assignment with verifiable evidence and correction.

**4. Conservative Dual-Stage Quality Filtering & Benchmark Curation: Isolating Clean Evaluation from High-Volume Training**  
To construct the high-confidence InFi-Check-FG benchmark without contaminating training splits, separate document corpora are employed. Synthetic candidates undergo an automated conservative quality gate using an independent critic LLM (GPT-4.1) inspecting multiple error axes: flawed summary claims, ungrounded citations, false-negative labels, and taxonomy mismatches. Following the principle of prioritizing precision over recall, any candidate exhibiting ambiguous grounding or reasoning flaws is permanently discarded. Subsequent expert human auditing over sampled instances confirmed a 98.6% error validity rate, with all hallucinated instances strictly conforming to their assigned categories.

### Loss & Training
InFi-Checker is trained via standard supervised fine-tuning (SFT) over the unified structured output sequence. Given the source document and candidate claim, the model is optimized using cross-entropy loss over the target tokens:
$$\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=1}^{T} \log P_\theta(y_t \mid x, y_{<t})$$
where $x$ represents the tokenized prompt containing document and claim text, and $y$ denotes the target JSON serialization containing evidence citations, fine-grained error types, justifications, and corrections. Using Llama-3.1-8B-Instruct and Qwen3-8B as base backbones, InFi-Checker is trained for 3 epochs on InFi-Check-TR with a global batch size of 32 using the Adam optimizer. The learning rate follows a cosine decay schedule from $1\times 10^{-5}$ to $1\times 10^{-6}$ with a 0.1 warm-up fraction. Notably, InFi-Checker-Qwen is trained in standard generation mode ("no-think" setting), ensuring that reasoning occurs entirely inside the output schema rather than consuming unconstrained thinking tokens.

## Key Experimental Results

### Main Results
On the InFi-Check-FG benchmark, evaluation is conducted across the 6 error categories, the No-Error (NoE) class, and the Balanced Accuracy (BAcc, the macro average across all 7 categories). Baselines include frontier proprietary models tested in zero-shot and one-shot settings, as well as prompted open-source backbones.

| Model | PredE | EntE | CircE | CorefE | LinkE | OutE | NoE | BAcc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Llama-3.1-8B-Instruct (0-shot) | 18.82 | 9.52 | 31.03 | 3.13 | 0.00 | 0.00 | 61.11 | 17.66 |
| Llama-3.1-8B-Instruct※ (1-shot) | 32.94 | 4.76 | 13.79 | 26.56 | 0.00 | 0.00 | 88.49 | 23.79 |
| Qwen3-8B (0-shot) | 76.47 | 52.38 | 44.83 | 50.00 | 0.00 | 50.00 | 61.90 | 47.94 |
| Qwen3-8B※ (1-shot) | 76.47 | 52.38 | 24.14 | 70.31 | 0.00 | 50.00 | 80.16 | 50.49 |
| Claude-3.7-Sonnet※ (1-shot) | 68.24 | 71.43 | 34.48 | 21.88 | 23.33 | 78.95 | 46.03 | 49.19 |
| DeepSeek-V3.2-NoThink※ (1-shot) | 75.29 | 71.43 | 55.17 | 15.62 | 13.33 | 89.47 | **94.05** | 59.19 |
| GPT-4o※ (1-shot) | 84.71 | 61.90 | 44.83 | 75.00 | 0.00 | 94.74 | 91.67 | 64.69 |
| GPT-4.1※ (1-shot) | 85.88 | 76.19 | 41.38 | 56.25 | 3.33 | 68.42 | 80.95 | 58.91 |
| GPT-5※ (1-shot) | 63.53 | 61.90 | 51.72 | 45.31 | 13.33 | 47.37 | 41.27 | 46.35 |
| o3※ (1-shot) | 81.18 | 57.14 | 58.62 | 56.25 | 3.33 | 81.58 | 87.30 | 60.77 |
| **InFi-Checker-Llama (Ours)** | **95.29** | 90.48 | 79.31 | 95.31 | 86.67 | **100.00** | 89.29 | 90.91 |
| **InFi-Checker-Qwen (Ours)** | 93.51 | **91.67** | **87.50** | **100.00** | **88.89** | 96.77 | 88.01 | **92.34** |

In out-of-distribution (OOD) binary evaluations across six diverse datasets (ClaimVerify, ExpertQA, Factcheck-Bench, REVEAL, MediaSum, MeetingBank), InFi-Checker-Qwen achieved an average Macro-F1 of **83.7%**, outperforming its 8B base model (72.5%), surpassing all specialized binary checkers (MiniCheck 81.4%, AlignScore-large 80.5%, FactCG 80.3%, ClearCheck 79.4%), and rivaling closed-source frontiers (GPT-4.1 at 84.8%, GPT-5 at 85.9%).

### Ablation Study
Ablations on InFi-Checker-Llama investigate the relative impact of the structured output components: Justifications and Corrections (J), Evidence Extraction (E), and Sentence-by-sentence analysis (S).

| Configuration | Just. + Corr. (J) | Evidence (E) | Sentence-Level (S) | BAcc (%) | Impact & Description |
| :---: | :---: | :---: | :---: | :---: | :--- |
| JES (Full) | ✓ | ✓ | ✓ | **90.91** | Full proposed model with full interpretability and top accuracy |
| ES | - | ✓ | ✓ | 75.02 | Removing justification and correction causes a 15.89% drop |
| JS | ✓ | - | ✓ | 69.85 | Removing grounding evidence drops performance by 21.06% |
| JE | ✓ | ✓ | - | 61.17 | Removing sentence-level structure (document-level direct output) drops 29.74% |
| E | - | ✓ | - | 53.76 | Evidence only without sentence-level parsing or reasoning |
| J | ✓ | - | - | 36.95 | Reasoning only without evidence citations or sentence breakdown |
| S | - | - | ✓ | 30.02 | Direct sentence-level classification without evidence or explanations |
| raw | - | - | - | 20.59 | Vanilla coarse classification baseline |

Further decomposing component J reveals that retaining both Justification and Correction yields 90.91% BAcc, whereas Justification-only achieves 86.30%, Correction-only yields 83.17%, and omitting both drops the score to 75.02%, confirming strong mutual synergy.

### Key Findings
- **Frontier LLMs exhibit near-zero capability on discourse-level errors**: On Discourse Link Errors (LinkE), GPT-4o (1-shot) scored 0.00%, o3 scored 3.33%, and GPT-5 reached only 13.33%. Similarly, DeepSeek-V3.2 scored only 15.62% on Co-reference Errors (CorefE). Frontier models routinely overlook reversed causal/temporal logic and pronoun conflations across sentence boundaries. In contrast, InFi-Checker achieved 88.89% on LinkE and 100.00% on CorefE.
- **Fine-grained supervision catalyzes binary factuality generalization**: When trained on binary-collapsed labels (InFi-Check-Qwen-Binary), the model dropped to 82.7% BAcc on InFi-Check-FG and deteriorated sharply on downstream benchmarks (e.g., dropping from 78.5% to 63.5% on MeetingBank). Learning to discriminate nuanced error categories fundamentally sharpens the model's global sensitivity to hallucinations.
- **High reasoning-to-verdict consistency (SAR)**: Sentence Alignment Ratio (SAR)—the proportion of correctly classified instances that also pinpoint the exact erroneous sentence—reached **94.92%** for InFi-Checker-Qwen. This confirms that the model's high balanced accuracy reflects genuine logical grounding rather than surface heuristic guesses.

## Highlights & Insights
- **Linguistically grounded synthesis paradigm**: Grounding error construction in Frame Semantics and Discourse Analysis expands synthetic data beyond elementary entity perturbations to encompass subtle phrase compressions and temporal/causal reversals.
- **Full-loop interpretable diagnostics**: In a single inference pass, InFi-Checker provides evidence attribution, sentence localization, taxonomy labeling, rationale explanation, and actionable text revision.
- **8B open model matching proprietary frontier APIs**: InFi-Checker-Qwen (8B) achieves 94.61% parse robustness, a low 0.93% correction error rate under LLM-judge auditing, and state-of-the-art verification accuracy, matching or beating models 50x its size.
- **Substantial inference cost efficiency**: Evaluating InFi-Check-FG costs only $3.9 to $4.4 per full benchmark run on commodity GPUs, cutting operational expenses by over 80% compared to GPT-5 ($23.9) and o3 ($12.4) while maintaining 34-38s per-instance latency.

## Limitations & Future Work
- **Single dominant error modeling**: The current taxonomy and training design assign a single dominant error category per sentence, limiting diagnostic fidelity when a single sentence contains both an entity swap and a circumstantial distortion.
- **Context window truncation in extended claims**: Due to the 4096-token training limit, approximately 2.5% to 3.3% of long-context instances experience generation truncation, which can be mitigated by scaling to 8k/32k context windows in production.
- **Sensitivity boundary on valid semantic compression**: Qualitative false-positive audits show that InFi-Checker occasionally flags valid human summarization compression as an Entity or Coreference error due to its heightened sensitivity.

## Related Work & Insights
- **vs MiniCheck / FactCG / AlignScore**: While existing specialized verifiers optimize binary classifiers using NLI or graph synthesis, they cannot localize specific error types or supply corrections. InFi-Checker surpasses their binary Macro-F1 (83.7% vs 81.4%) while delivering rich multi-field diagnostic interpretability.
- **vs ClearCheck**: ClearCheck incorporates multi-task training and reasoning prefixes but remains restricted to binary outputs. InFi-Check embeds structured reasoning directly into a 6-class linguistic diagnostic schema without unparsed chain-of-thought overhead.
- **vs FRANK / FActScore**: FRANK pioneered fine-grained manual error taxonomy for summarization but lacks an automated synthesis engine; FActScore focuses on atomic precision. InFi-Check scales FRANK's linguistic principles into an automated, high-coverage synthetic data and verification pipeline.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first unified, interpretable fine-grained fact-checking framework with linguistically principled controlled data synthesis.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly evaluated across 7-class main setups, 6 out-of-distribution benchmarks, alternative synthesis families (DeepSeek-V3.2), SAR metrics, and LLM-as-judge audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual structure, coherent narrative progression, and complete mathematical and empirical self-consistency.
- Value: ⭐⭐⭐⭐⭐ Provides an immediately deployable, cost-effective, and fully transparent fact-checking solution for enterprise document-grounded AI systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] Advancing Fact-Checking for Large Language Models via Argumentative Reasoning](advancing_fact_checking_for_large_language_models_via_argument.md)

</div>

<!-- RELATED:END -->

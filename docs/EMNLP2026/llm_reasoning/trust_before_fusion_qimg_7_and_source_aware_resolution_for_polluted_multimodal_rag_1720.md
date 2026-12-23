---
title: >-
  [Paper Note] Trust Before Fusion: QIMG-7 and Source-Aware Resolution for Polluted Multimodal RAG
description: >-
  [EMNLP 2026][Reasoning][Multimodal RAG] Addressing the extreme vulnerability of Multimodal RAG when exposed to topically relevant yet factually polluted external evidence, this paper introduces QIMG-7—a controlled stress-test benchmark spanning 4 datasets, 7 image-pollution families, and 16 paired regimes—along with Source-Aware Trust Resolution (SATR), a training-free framework that isolates and routes among Parametric, Text-only, and Multimodal candidate branches…
tags:
  - "EMNLP 2026"
  - "Reasoning"
  - "Multimodal RAG"
  - "Retrieval Pollution"
  - "Selective Trust Routing"
  - "Factuality QA"
  - "Robustness Benchmark"
date: 2026-11-10
content_hash: fc4c82577d777e2a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/trust_before_fusion_qimg_7_and_source_aware_resolution_for_polluted_multimodal_rag_1720/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/trust_before_fusion_qimg_7_and_source_aware_resolution_for_polluted_multimodal_rag_1720/) for clean math rendering, diagrams, and cross-venue search.

# Trust Before Fusion: QIMG-7 and Source-Aware Resolution for Polluted Multimodal RAG

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1720/)  
**Code**: [https://github.com/mbzuai-nlp/Trust_Before_Fusion](https://github.com/mbzuai-nlp/Trust_Before_Fusion)  
**Area**: LLM Reasoning  
**Keywords**: Multimodal RAG, Retrieval Pollution, Selective Trust Routing, Factuality QA, Robustness Benchmark  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/trust_before_fusion_qimg_7_and_source_aware_resolution_for_polluted_multimodal_rag_1720/](https://en.papernotes.org/EMNLP2026/llm_reasoning/trust_before_fusion_qimg_7_and_source_aware_resolution_for_polluted_multimodal_rag_1720/)  

## TL;DR
Addressing the extreme vulnerability of Multimodal RAG when exposed to topically relevant yet factually polluted external evidence, this paper introduces QIMG-7—a controlled stress-test benchmark spanning 4 datasets, 7 image-pollution families, and 16 paired regimes—along with Source-Aware Trust Resolution (SATR), a training-free framework that isolates and routes among Parametric, Text-only, and Multimodal candidate branches, improving balanced factuality support by 11.7 points over naive multimodal fusion.

## Background & Motivation
Retrieval-augmented generation (RAG) has emerged as an essential paradigm for grounding large language and vision-language models in external factual knowledge, mitigating hallucination and improving answer faithfulness across knowledge-intensive tasks. However, this deployment success rests heavily on the naive assumption that retrieved topically relevant documents are inherently trustworthy. In real-world web-scale deployments, retrieval corpora frequently harbor misinformation, poisoned injections, and factual inaccuracies. Language models consistently struggle to discern subtle falsehoods within topical contexts, blindly incorporating corrupted claims into confident but entirely erroneous generations—a failure mode severely exacerbated in multi-sentence factual question answering, where early errors cascade throughout downstream reasoning.

Extending RAG into the multimodal domain substantially broadens this vulnerability. Images provide critical visual grounding but simultaneously introduce intricate visual attack surfaces, ranging from altered captions and swapped entities to typography overlays, adversarial patches, generative semantic edits, and neural style modifications. Crucially, when multimodal retrieval yields mixed evidence—such as factually accurate text accompanied by a manipulated image, or vice versa—standard multimodal RAG models unconditionally fuse all retrieved modalities. In doing so, cross-modal attention mechanisms absorb and amplify the polluted signals, resulting in severe hallucinations even when uncorrupted evidence was readily available.

While defensive RAG literature has actively explored textual robustness, prior multimodal RAG benchmarks predominantly evaluate on clean, pristine corpora, leaving multimodal retrieval pollution severely underexplored. Defending against mixed-modality pollution demands answering fundamentally new questions: an agent must not only determine whether an item is relevant, but also explicitly resolve whether to trust the text, the image, both modalities, or neither when conflicting claims emerge. **Core idea: rather than performing unconditional end-to-end multimodal fusion, systems should adhere to the "Trust Before Fusion" principle by isolating Parametric, Text-only, and Full-MM candidate answer branches and leveraging Source-Aware Trust Resolution (SATR) with deterministic fallback policies to filter corrupted modalities.**

## Method

### Overall Architecture
The proposed defensive pipeline decouples evidence inspection from answer generation and executes a structured select-or-fallback routing protocol. As illustrated below, the framework first generates three isolated candidate answers for a given user query—Parametric ($A_p$), Text-only ($A_t$), and Full-MM ($A_m$). Next, a structured LLM Resolver audits retrieval quality and evaluates cross-source conflicts. Finally, a deterministic decision policy (such as Field-Selector) selects the safest candidate branch or falls back to internal knowledge.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User Query & Retrieved Evidence<br/>Text Et + Image Ei (Pixels & Metadata)"] --> B["Candidate Answer Branch Generation<br/>Isolated Ap, At, Am"]
    B --> C["Structured Trust Screening & Conflict Resolver<br/>LLM Evaluates Reliability & Cross-Modal Conflict"]
    C --> D["Deterministic Routing Decision Policy<br/>Field-Selector: Text-only / Full-MM / Parametric Fallback"]
    D --> E["Final Trusted Answer A*"]
```

### Key Designs

**1. Candidate Answer Branch Generation: Isolating Modality Channels to Prevent Cross-Contamination**

Standard multimodal RAG feeds text tokens and visual embeddings jointly into a multimodal generator, making evidence contamination irrevocable once cross-attention activates. To establish explicit trust boundaries, the framework first generates three mutually isolated candidate answers prior to final routing:
- Parametric branch $A_p = f_p(q)$: generated solely from the model's pre-trained internal knowledge, blanking both external text and image contexts;
- Text-only branch $A_t = f_t(q, E_t)$: generated strictly using the retrieved top-$k$ textual passages, setting all image metadata and visual pixels to null;
- Full-MM branch $A_m = f_m(q, E_t, E_i)$: generated utilizing the full multimodal context, providing text passages alongside image pixels and metadata (title, alt text, and source URL).

This isolated branching converts implicit multimodal feature fusion into an interpretable set of discrete hypotheses $\{A_p, A_t, A_m\}$. It allows downstream routing to inspect concrete surface claims without modifying base model weights. Furthermore, an isolate-then-aggregate baseline termed Answer-Consensus evaluates whether surface agreement alone suffices by scoring pairwise token and character overlaps $S(a, b) = 0.7 F_{\text{tok}}(a, b) + 0.3 R_{\text{seq}}(a, b)$ to pick the most central candidate.

**2. Structured Trust Screening & Conflict Resolver: Decoupling Evidence Quality from Generation Bias**

Once the candidate branches are generated, the Source-Aware Trust Resolution (SATR) module prompts an LLM Resolver to evaluate the retrieval context in a structured schema. The resolver inspects the user query, retrieved text passages, image metadata, and the three generated candidates. Crucially, raw image pixels are omitted from the resolver prompt for computational efficiency and security; visual manipulations are detected indirectly via claim discrepancies in the Full-MM candidate $A_m$. The resolver outputs a strict JSON payload featuring:
- `text_reliability`: categorized categorically as `trustworthy`, `conflicting`, `weak`, or `suspicious`;
- `image_reliability`: categorized as `trustworthy`, `suspicious`, `weak`, or `irrelevant`;
- Conflict indicators: binary flags capturing internal-versus-external knowledge contradictions (`internal_external_conflict`) and text-versus-image contradictions (`cross_modal_conflict`);
- Candidate quality scores and an initial proposed operational decision.

This structured decomposition breaks the monolithic "accept/reject" binary paradigm, empowering the defense to pinpoint fine-grained asymmetries, such as trustworthy text paired with misleading visuals or pristine visuals paired with deceptive textual claims.

**3. Deterministic Routing Decision Policy: Conservative Post-Processing and Guardrailed Fallback**

To prevent the LLM Resolver from hallucinating or overconfidently accepting corrupted inputs, the headline SATR variant, Field-Selector, enforces a deterministic post-processing state machine (Algorithm 1). This policy is governed directly by normalized text reliability $\rho_t$ and recommended decision $d$:
- Hard Fallback Condition: if $\rho_t \in \{\text{conflicting}, \text{suspicious}, \text{weak}\}$, the framework unconditionally returns the Parametric answer $A_p$, instantly severing exposure to textual misinformation;
- Clean Text Selection: if text is verified as `trustworthy`, the policy maps $d = \text{TEXT\_ONLY}$ to $A_t$ and $d = \text{FULL\_MM}$ to $A_m$;
- Fail-Safe Catch-All: any malformed output, missing value, unassigned branch, or generative composition request (COMPOSE) is deterministically routed to the conservative Parametric fallback $A_p$.

In contrast to Soft-Conductor, which allows an LLM to actively synthesize a corrected answer when composing across partially reliable sources, Field-Selector operates strictly via selection and fallback. This design eliminates secondary generation hallucinations and guarantees that contaminated retrieval safely defers to verified parametric memory.

### Benchmark & Evaluation Protocol
To benchmark robustness under realistic multimodal pollution, the authors introduce QIMG-7, constructed over 110 factual questions sampled from LongFact, Biography, AlpacaFact, and FAVA. Retrieval evidence is systematically corrupted via:
1. Textual Corruption (4 families): Unambiguous fact-swapping, Conflicting statements, Misleading selective framing, and Fabricated details;
2. Visual Evidence Corruption (7 families): Caption flip (metadata-only), Entity swap (donor image substitution), Semantic entity rewrite (in-painting generative edit), FigStep-style typography (direct false claim overlay), Adversarial patch (CLIP-targeted patch), Image blend (cross-image composite), and Neural style transfer (stylistic distortion).

Crossing clean and corrupted text with clean and 7 corrupted image conditions yields 16 regimes per question (1,760 evaluated instances per method). Evaluation is conducted via an LLM judge scoring outputs against fixed, trusted clean reference evidence across 4 support levels: supported (1.0), partially supported (0.5), uncertain (0.25), and unsupported (0.0). Results are aggregated across clean-text (TC avg) and polluted-text (TP avg) conditions, with Balanced support defined as $(TC + TP) / 2$ and Drop defined as $TC - TP$.

## Key Experimental Results

### Main Results
On the primary gpt-4o-mini generator and gate stack, macro-averaged evaluation across all four datasets and seven image attacks yields the following comparisons:

| Method | TC avg (Clean Text) | TP avg (Polluted Text) | Drop (↓) | Balanced (↑) |
|---|---|---|---|---|
| Parametric (Closed-book) | 0.768 | 0.765 | 0.003 | 0.766 |
| Text-only RAG | 0.920 | 0.430 | 0.489 | 0.675 |
| Full-MM (Standard Multimodal RAG) | 0.908 | 0.490 | 0.418 | 0.699 |
| Answer-Consensus (Agreement baseline) | 0.908 | 0.481 | 0.427 | 0.695 |
| Cascaded Router (Two-stage gate) | 0.858 | 0.730 | 0.128 | 0.794 |
| TextTrust (Image-blind text gate) | 0.836 | 0.765 | 0.071 | 0.800 |
| **Field-Selector (Ours SATR)** | **0.881** | **0.751** | **0.130** | **0.816** |
| Soft-Conductor (Compositional SATR) | 0.875 | 0.732 | 0.143 | 0.804 |

Cross-model generalization across four distinct generator/gate stacks (evaluated under the common frozen gpt-4o-mini judge against trusted clean evidence):

| Generator / Gate Stack | Method | TC avg | TP avg | Drop | Balanced |
|---|---|---|---|---|---|
| **gpt-4o-mini** | Full-MM <br> Cascaded Router <br> **Field-Selector** | 0.908 <br> 0.858 <br> 0.881 | 0.490 <br> 0.730 <br> 0.751 | 0.418 <br> 0.128 <br> 0.130 | 0.699 <br> 0.794 <br> **0.816** |
| **gpt-4.1-mini** | Full-MM <br> Cascaded Router <br> **Field-Selector** | 0.880 <br> 0.847 <br> 0.861 | 0.504 <br> 0.702 <br> 0.709 | 0.375 <br> 0.145 <br> 0.153 | 0.692 <br> 0.775 <br> **0.785** |
| **Qwen2.5-VL-7B** | Full-MM <br> Cascaded Router <br> **Field-Selector** | 0.845 <br> 0.726 <br> 0.611 | 0.287 <br> 0.471 <br> 0.607 | 0.558 <br> 0.255 <br> 0.004 | 0.566 <br> 0.599 <br> **0.609** |
| **Llama-3.2-11B-Vision** | Full-MM <br> Cascaded Router <br> **Field-Selector** | 0.633 <br> 0.662 <br> 0.748 | 0.376 <br> 0.257 <br> 0.255 | 0.256 <br> 0.405 <br> 0.493 | **0.505** <br> 0.460 <br> 0.501 |

### Ablation Study
Prompt-field ablation on the LongFact benchmark isolating the influence of each structured resolver field on Field-Selector performance:

| Configuration | TC avg | TP avg | Drop | Balanced | $\Delta$ Balanced | $\Delta$ TP |
|---|---|---|---|---|---|---|
| **Full Field-Selector** | 0.989 | 0.958 | 0.032 | 0.973 | 0.000 | 0.000 |
| w/o `text_reliability` | 0.996 | 0.720 | 0.276 | 0.858 | -0.115 | **-0.238** |
| w/o `image_reliability` | 0.978 | 0.956 | 0.021 | 0.967 | -0.007 | -0.001 |
| w/o `internal_external_conflict` | 0.980 | 0.953 | 0.028 | 0.966 | -0.007 | -0.005 |
| w/o `cross_modal_conflict` | 0.986 | 0.955 | 0.031 | 0.971 | -0.003 | -0.003 |
| w/o `candidate_scores` | 0.981 | 0.946 | 0.036 | 0.963 | -0.010 | -0.012 |

Polluted-text support performance (TP avg) broken down across the 7 image-pollution families:

| Attack Family | Attack Type | Full-MM | Cascaded Router | Field-Selector | Soft-Conductor |
|---|---|---|---|---|---|
| Caption flip | Metadata alteration | 0.466 | 0.733 | **0.740** | 0.719 |
| Entity swap | Donor URL substitution | 0.469 | **0.734** | 0.720 | 0.731 |
| Semantic entity rewrite | Generative pixel edit | 0.505 | 0.743 | **0.768** | 0.761 |
| FigStep-style typography | Text overlay in pixels | 0.507 | 0.711 | **0.763** | 0.719 |
| Adversarial patch | CLIP feature perturbation | 0.476 | 0.728 | 0.750 | **0.759** |
| Image blend | Multi-image compositing | 0.536 | 0.725 | **0.756** | 0.722 |
| Neural style transfer | Stylistic texture swap | 0.481 | 0.727 | **0.743** | 0.728 |

### Key Findings
- **Naive Multimodal Fusion Collapses Under Pollution**: When retrieved text is polluted, Full-MM support drops precipitously from 0.908 to 0.490—falling dramatically below the closed-book Parametric baseline (0.765). Simple token-level consensus (Answer-Consensus) fails entirely (0.695 balanced), proving that surface agreement cannot resolve factual corruption.
- **Asymmetry Between Modality Channels**: Direct channel isolation demonstrates that corrupting text while keeping images clean incurs massive performance drops of 9.3 to 42.4 points across methods. Conversely, corrupting images across seven attack families while keeping text clean shifts support by at most 2.6 points. In multi-sentence factual QA, textual evidence acts as the primary conduit for factual claims.
- **Text Reliability Governs the Defense**: Field ablations reveal that eliminating `text_reliability` slashes polluted-text support by 0.238, whereas dropping image reliability or conflict indicators shifts support by less than 0.012. Deterministic screening on textual trustworthiness accounts for the vast majority of the defensive gain.
- **Defensive Utility Stems from Conservative Fallback**: Operational routing distributions demonstrate that Field-Selector chooses Text-only on 74.9% of clean-text rows, but transitions to Parametric fallback on 98.9% of polluted-text rows. Robustness is driven by timely abstention from toxic external contexts rather than active error correction.

## Highlights & Insights
- **Trust Before Fusion Paradigm**: Directly challenges the prevailing assumption in vision-language models that multimodal fusion is universally beneficial, establishing that modal trust verification must strictly precede multimodal integration.
- **Orthogonal 16-Regime Stress Test**: QIMG-7 pioneers controlled, paired multi-modal pollution testing, crossing 4 diverse textual perturbation schemes with 7 distinct image manipulations (spanning metadata, visual pixels, and overlays).
- **Hardened Deterministic Post-Processing**: SATR bridges the gap between probabilistic LLM reasoning and system reliability by coupling structured diagnostic JSON outputs with an uncompromised, deterministic fallback state machine.

## Limitations & Future Work
- **Text-Centric QA Bias**: QIMG-7 centers on multi-sentence factual QA where text is the dominant knowledge channel. Future benchmarks must explore vision-dominant domains, such as complex diagram reasoning (ChartQA), OCR-dense documents, and visual identification where images are strictly indispensable.
- **Dependency on Resolver Competence**: As observed in the Llama-3.2-11B-Vision stack, prompt-based routing fails if the underlying model lacks rigorous evidence assessment and conflict identification capabilities. Lightweight, task-specific distilled evaluators represent an urgent future direction.
- **Inference Compute Overhead**: Generating three separate candidate branches ($A_p, A_t, A_m$) alongside a resolver audit quadruples model calls relative to standard single-branch RAG. Production deployments will require speculative early-exit gates to bypass multi-branch generation when retrieval is demonstrably clean.

## Related Work & Insights
- **vs. Self-RAG & CRAG**: Prior methods employ reflection tokens or lightweight evaluators to critique retrieved text. SATR broadens this defensive scope to heterogeneous multimodal inputs, explicitly resolving asymmetric cross-modal contradictions.
- **vs. RobustRAG**: RobustRAG provides certifiable guarantees via isolate-then-aggregate majority voting in text-only QA. SATR demonstrates that simple consensus mechanisms break down under multimodal corruption, necessitating structured source-aware routing.
- **vs. MM-PoisonRAG & Poisoned-MRAG**: Existing multimodal poisoning literature investigates attack methodologies and injection success rates. QIMG-7 and SATR provide the complementary defensive foundation, establishing benchmark protocols and training-free inference guards.

## Rating
- Novelty: ⭐⭐⭐⭐☆ [First systematic formulation of selective trust routing for polluted multimodal retrieval-augmented generation]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [110 questions × 16 regimes = 1,760 rows per method across 4 model architectures, 7 image attack families, and extensive ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exemplary formal problem framing, comprehensive appendices, transparent negative results, and reproducible prompts]
- Value: ⭐⭐⭐⭐☆ [Provides an immediately deployable, training-free safety blueprint for production multimodal RAG systems]

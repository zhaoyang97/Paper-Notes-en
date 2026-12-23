---
date: 2026-10-29
content_hash: 0396a2fd7912127c
description: '[NeurIPS 2026][VLM Reasoning][Multimodal Retrieval] Presents ARK, the
  first multimodal retrieval benchmark that explicitly decouples knowledge domains
  from reasoning skills across 17 subtypes and 6 reasoning dimensions, revealing severe
  bottlenecks of current retrievers in fine-grained visual and spatial reasoning.'
tags:
- NeurIPS 2026
- VLM Reasoning
- Multimodal Retrieval
- Dual-Axis Benchmark
- Visual Reasoning
- Hard Negatives
- Retrieval-Augmented Generation
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/ark_a_dual-axis_multimodal_retrieval_benchmark_along_reasoning_and_knowledge/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/ark_a_dual-axis_multimodal_retrieval_benchmark_along_reasoning_and_knowledge/) for clean math rendering, diagrams, and cross-venue search.

# ARK: A Dual-Axis Multimodal Retrieval Benchmark along Reasoning and Knowledge

**Conference**: NeurIPS 2026  
**arXiv**: [2602.09839](https://arxiv.org/abs/2602.09839)  
**OpenReview**: [https://openreview.net/forum?id=3BQmlx6S58](https://openreview.net/forum?id=3BQmlx6S58)  
**Code**: [https://huggingface.co/datasets/XLearning-SCU/ARK-Bench](https://huggingface.co/datasets/XLearning-SCU/ARK-Bench)  
**Area**: VLM Reasoning  
**Keywords**: Multimodal Retrieval, Dual-Axis Benchmark, Visual Reasoning, Hard Negatives, Retrieval-Augmented Generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/ark_a_dual-axis_multimodal_retrieval_benchmark_along_reasoning_and_knowledge/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/ark_a_dual-axis_multimodal_retrieval_benchmark_along_reasoning_and_knowledge/)  

## TL;DR
Presents ARK, the first multimodal retrieval benchmark that explicitly decouples knowledge domains from reasoning skills across 17 subtypes and 6 reasoning dimensions, revealing severe bottlenecks of current retrievers in fine-grained visual and spatial reasoning.

## Background & Motivation
Multimodal retrieval is a fundamental capability underpinning modern AI paradigms, including multimodal retrieval-augmented generation (RAG), visual recommender systems, and Deep Research agents. However, conventional benchmarks have predominantly centered around semantic similarity matching across everyday photographic imagery. In these settings, queries and candidates can be paired via coarse object co-occurrences or superficial semantic cues, masking deep diagnostic failures when systems confront expert-level, highly structured real-world information.

Recent benchmarks such as MRMR and MR2-Bench have begun addressing higher-complexity retrieval scenarios, yet their queries are largely converted from knowledge-heavy VQA datasets. Consequently, they heavily conflate domain factual recall (e.g., taxonomic biology or cuisine facts) with multi-step structured reasoning over visual evidence. This conflation creates an attribution dilemma: when a retriever fails, it is virtually impossible to discern whether the failure is caused by missing domain concepts or by an inability to execute relational, geometric, topological, or abstract visual inference.

To resolve this ambiguity, this paper takes the angle of explicitly disentangling cognitive demands into two orthogonal evaluation axes—knowledge domains and reasoning skills—while pairing queries with targeted adversarial hard negatives to systematically prohibit shortcut matching. **Core idea: construct ARK, a dual-axis multimodal retrieval benchmark that decouples 5 knowledge domains (17 subtypes) from 6 reasoning skills over 16 heterogeneous visual data formats, leveraging targeted structural hard negatives to diagnose failure modes across perception, domain knowledge, and multi-step inference.**

## Method

### Overall Architecture
ARK evaluates multimodal retrieval across both unimodal and multimodal queries and candidates. Given a query $q$ and a gallery corpus $\mathcal{D}=\{d_{i}\}_{i=1}^{N}$, the objective is to rank all candidates such that the unique ground-truth relevant item $d^{+}$ is placed as close to the top as possible. The benchmark comprises 1,750 carefully curated queries and 36,858 gallery candidates spanning 5 broad knowledge domains (Visual Cognition, Natural Science, Formal Science, Humanities & Social Science, and Engineering & Technology) across 17 fine-grained subtypes and 16 heterogeneous visual data formats (such as ultra-high-resolution native photos, vector code graphics, chemical molecular structures, circuit schematics, cognitive maps, and metro route topologies).

The curation pipeline integrates taxonomy-driven collection, reasoning-aligned query refinement, adversarial hard-negative generation, and multi-expert panel verification.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Source Authoritative & Expert Data Collection"] --> B["Taxonomy-Driven Candidate Pool Construction<br/>5 Knowledge Domains·17 Subtypes·16 Visual Formats"]
    B --> C["Reasoning-Aligned Refinement & Hard Negative Mining<br/>Eliminating Trivial Shortcuts·Structural Perturbation Distractors"]
    C --> D["Dual-Axis & Cognitive Demand Multi-Label Annotation<br/>Domain Expert Reviews·6 PhD Independent Adjudication"]
    D --> E["Multi-Phase Systematic Evaluation & Diagnosis<br/>Cross-Domain/Cross-Skill Profiling·Rewrite & Re-rank Boost"]
```

### Key Designs

**1. Orthogonal Dual-Axis Taxonomy: Disentangling Knowledge Recall from Multimodal Reasoning**

To overcome the inability of prior benchmarks to identify whether failure stems from missing domain knowledge or inadequate reasoning, ARK assigns each retrieval instance independent labels along both knowledge and reasoning dimensions. On the knowledge axis, instances span five domains subdivided into 17 specialized subtypes. On the reasoning axis, ARK defines six cognitive operational skills:
- Knowledge Reasoning: requiring deduction grounded in specific factual background rather than shallow entity recognition;
- Spatial Reasoning: encompassing relative spatial layouts, 3D projections, folding, rotation, and topological route networks;
- Fine-grained Visual Reasoning: necessitating deliberate inspection of localized, subtle visual cues in ultra-high-resolution images (embodying "thinking with images");
- Logical Reasoning: handling explicit conditions, disjunctions, negations, and Boolean truth tables;
- Symbolic Reasoning: grounding formal program syntax, mathematical plots, or molecular formulas into corresponding visual geometries;
- Conceptual Abstraction: decoding higher-level metaphors, historical political cartoons, and empirical scientific trends.
Furthermore, each instance is categorized by its global cognitive demand as Perception-Only, Knowledge-Intensive, Reasoning-Intensive, or Both Knowledge- and Reasoning-Intensive, enabling fine-grained attribution of retrieval degradation.

**2. Targeted Hard Negatives & Anti-Shortcut Query Refinement: Prohibiting Surface-Level Shortcuts**

Standard retrievers frequently exploit background co-occurrence, salient color palettes, or explicit keywords to cheat during evaluation. To prevent shortcut matching, ARK implements a multi-step safeguard. On the query side, multimodal LLMs rewrite original questions and descriptions to purge trivial keywords while preserving core contextual premises and causal constraints, compelling models to perform multi-step visual reasoning to satisfy all conditions.

On the candidate side, ARK designs targeted adversarial perturbations tailored to specific visual domains: for spatial cognitive maps (Spatial-Cogmap), coordinates of adjacent objects are swapped on a standardized $10 \times 10$ grid while preserving object types and total counts; for TikZ code diagrams (Code-Drawing), a single-line perturbation edits coordinates or connections to recompile visually identical yet geometrically conflicting distractor images; for digital circuits (Electronics), schematic layouts are preserved while logic gate symbols or truth table entries are perturbed; for biology, morphologically proximate species within the same genus are curated; for historical comics, queries state the historical event and viewpoint without visual descriptions. Finally, candidate pools are searched with an up-to-date dense retriever to extract top-50 nearest neighbors, followed by expert human inspection to eliminate false negatives.

**3. Heterogeneous Visual Formats & Ultra-High-Resolution Imagery: Moving Beyond Daily Photos**

Unlike traditional benchmarks confined to low-resolution natural snapshots, ARK incorporates 16 diverse visual representations to evaluate real-world technical and cognitive versatility. Crucially, it introduces native ultra-high-resolution images averaging $5960 \times 3900$ pixels in the Fine-Grained category (DIV8K) and complex urban subway network diagrams averaging $9858 \times 9057$ pixels in the Metro category. These settings test whether retrievers can maintain structural fidelity across multi-scale pixel contexts and resolve fine-grained topological queries without suffering from aggressive downsampling distortion.

### Loss & Training
As a benchmark and diagnostic evaluation study, no dedicated loss function is introduced. The benchmark systematically profiles 25 representative retrieval architectures across:
- Captioning-based text retrieval pipelines: generating textual descriptions via Qwen3-VL-8B-Instruct and retrieving via text embedding models including BGE-M3 (0.6B), Diver-Embed (1.7B/4B), Qwen3-Embed (4B/8B), and ReasonIR (8B);
- Multimodal dense embedding models: CLIP (0.4B), BGE-VL (0.4B), SigLIP2 (0.9B), MetaCLIP2 (2B), VLM2VecV2 (2B), Ops-MM-Embed-v1 (2B/7B), Qwen3-VL-Embed (2B/8B), LamRA-Ret (7B), RzenEmbed (7B), EVA-CLIP (18B), and Doubao Seed1.6-embedding;
- Inference-time interventions: query rewriting via GPT-5.2 and two-stage re-ranking via cross-modal rerankers (BGE-Reranker 600M, Jina-Reranker 2B, Qwen3-VL-Reranker 8B). The primary metric is Recall@1 alongside Recall@k and nDCG@k evaluated per dedicated subtype corpus.

## Key Experimental Results

### Main Results
The performance of representative retrievers evaluated across the 5 broad knowledge domains on ARK (Recall@1 macro-averaged per domain and globally) is summarized below:

| Model | Params | Visual Cognition | Natural Science | Formal Science | Humanities & Social | Engineering & Tech | Macro Avg. R@1 |
|---|---|---|---|---|---|---|---|
| BGE-M3 (Captioning) | 0.6B | 9.87 | 16.16 | 2.65 | 10.63 | 11.92 | 10.71 |
| Diver-Embed (Captioning) | 4B | 12.01 | 21.71 | 8.24 | 15.70 | 19.08 | 15.61 |
| Qwen3-Embed (Captioning) | 8B | 12.01 | 22.74 | 8.25 | 12.75 | 18.92 | 14.90 |
| CLIP | 0.4B | 10.39 | 12.60 | 1.16 | 5.94 | 6.26 | 7.66 |
| SigLIP2 | 0.9B | 17.98 | 13.13 | 2.31 | 6.00 | 11.87 | 10.68 |
| MetaCLIP2 | 2B | 16.62 | 18.54 | 2.16 | 9.94 | 9.63 | 12.06 |
| Qwen3-VL-Embed | 2B | 17.73 | 16.64 | 5.62 | 10.95 | 12.92 | 13.29 |
| Ops-MM-Embed-v1 | 7B | 17.44 | 20.33 | 7.61 | 16.73 | 20.21 | 17.08 |
| Qwen3-VL-Embed | 8B | 18.18 | 23.27 | 11.94 | 15.63 | 22.20 | 18.30 |
| EVA-CLIP | 18B | 17.11 | 21.26 | 1.83 | 9.10 | 14.05 | 13.08 |
| Seed1.6-embedding | Commercial API | 18.36 | 17.96 | 14.92 | 19.53 | 24.55 | **19.32** |

Breakdowns across cognitive demand levels and reasoning skills reveal acute performance disparities:
- Cognitive demand degradation: Taking Qwen3-VL-Embed (8B) as an example, performance drops steeply from 68.64% on Perception-Only to 17.73% on Knowledge-Intensive, 11.94% on Reasoning-Intensive, and 15.95% on Both;
- Reasoning skill collapse: Retrievers suffer catastrophic drops on Fine-Grained Visual Reasoning (Qwen3-VL-Embed scores 0.77%, with the highest model Ops-MM-Embed-7B achieving only 6.92%) and Spatial Reasoning (cross-model average below 5%), while maintaining relatively stronger scores on Conceptual Abstraction (up to 33.33%) and Knowledge Reasoning.

### Ablation Study
Ablation on inference-time interventions (GPT-5.2 query rewriting and top-50 re-ranking over Seed1.6-embedding):

| Configuration | Knowledge R@1 | Knowledge R@5 | Knowledge N@10 | Reasoning R@1 | Reasoning R@5 | Reasoning N@10 | Note |
|---|---|---|---|---|---|---|---|
| Seed1.6 Baseline (Dense Retrieval) | 19.32 | 37.60 | 32.28 | 15.30 | 31.69 | 26.71 | Single-stage embedding baseline |
| + GPT-5.2 Query Rewrite | 23.42 | 43.85 | 37.52 | 17.49 | 35.09 | 29.53 | Consistent gain (+4.10% on knowledge, +2.19% on reasoning) |
| + BGE-Reranker (600M) | 12.23 | 23.95 | 21.05 | 8.19 | 18.35 | 15.88 | Small text reranker causes severe negative transfer |
| + Jina-Reranker (2B) | 23.90 | 43.06 | 37.16 | 17.14 | 33.48 | 28.81 | Capable reranker yields substantial positive gain |
| + Jina-Reranker + Rewrite | 27.77 | 47.47 | 41.50 | 21.21 | 38.27 | 33.14 | Complementary synergy between rewrite and rerank |
| + Qwen3-VL-Reranker (8B) | 29.33 | 49.20 | 42.86 | 23.89 | 41.76 | 35.90 | Multimodal reranker achieves superior pairwise ranking |
| + Qwen3-VL-Reranker + Rewrite | **34.51** | **51.45** | **46.23** | **28.31** | **42.76** | **38.29** | Establishes overall state-of-the-art performance |

### Key Findings
- **Severe benchmark performance deflation**: Leading models achieving $>75\%$ Recall@1 on standard leaderboards (e.g., MMEB-v2) plunge to only $18\%\sim19\%$ on ARK, exposing how surface semantic alignment fails to generalize to complex reasoning.
- **Vision-centric reasoning as the primary bottleneck**: Models exhibit dramatic weaknesses in high-resolution visual grounding (DIV8K) and spatial-geometric reasoning (3D projections and cognitive maps). Captioning-based pipelines fail because text summaries lose subtle coordinate and structural evidence, while dense multimodal embeddings lose localized detail through global pooling.
- **Model scaling alone does not resolve reasoning gaps**: Increasing model capacity from 2B to 18B (e.g., EVA-CLIP-18B) yields marginal returns on broad semantic recall but fails to uplift geometric, code-diagram, or symbolic reasoning. Conversely, explicit inference-time interventions (query rewriting to clarify implicit constraints and cross-modal reranking for pairwise alignment) offer substantial, cost-effective improvements.

## Highlights & Insights
- **Dual-axis decoupling provides unambiguous diagnostic clarity**: Separating knowledge breadth from reasoning depth allows researchers to pin down whether retrieval failure is caused by concept ignorance or relational reasoning collapse.
- **Controlled programmatic perturbations define anti-shortcut standards**: Constructing hard negatives via single-line TikZ code edits and topological coordinate swaps sets a rigorous precedent for mitigating shortcut learning in multimodal evaluation.
- **Complementarity of inference-time interventions**: Query rewriting clarifies underspecified user constraints (achieving the largest gains in logical reasoning), while cross-modal rerankers provide deep pairwise cross-attention over candidate evidence, outlining a pragmatic blueprint for multimodal RAG pipelines.

## Limitations & Future Work
- **Author-acknowledged limitations**: Due to the labor-intensive nature of domain expert data curation, adversarial distractor synthesis, and PhD-level multi-label adjudication, ARK's 1,750 queries are smaller in scale than uncurated web-crawled corpora; additionally, evaluation is constrained to single-positive retrieval.
- **Deeper diagnostic constraints**: Current items are primarily static images and single-page diagrams, leaving continuous 3D representations and multi-page temporal document reasoning for future expansion; captioning baselines remain vulnerable to prompt sensitivity and hallucination.
- **Future directions**: Integrating "thinking with images" (System 2 visual reasoning) to generate query-guided, reasoning-aware visual descriptions prior to retrieval, fundamentally addressing the bottleneck in localized geometric and topological modeling.

## Related Work & Insights
- **vs MRMR (ICLR 2026) & MR2-Bench**: While MRMR and MR2-Bench pioneered reasoning-oriented multimodal retrieval, their queries inherit QA formats where domain knowledge and reasoning steps are deeply intertwined; ARK establishes an explicit dual-axis taxonomy with 6 distinct reasoning skills and 16 heterogeneous visual data formats.
- **vs MMEB / ViDoRe**: MMEB focuses on broad classification and text-image matching on natural images, while ViDoRe targets document layout parsing; ARK introduces adversarial geometric, topological, and symbolic hard negatives that completely eliminate reliance on background co-occurrence or prominent OCR cues.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering orthogonal decoupling of knowledge and reasoning axes in multimodal retrieval with principled anti-shortcut perturbation curation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarking of 25 text and multimodal models across 17 specialized subtypes, 6 reasoning skills, and inference-time interventions.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous task formalization, crystal-clear taxonomy design, thorough failure analysis, and highly informative diagnostic breakdowns.
- Value: ⭐⭐⭐⭐⭐ Exposes critical vision-centric and spatial reasoning blind spots in multimodal retrieval, establishing an essential diagnostic benchmark for next-generation multimodal RAG and agentic search.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] MathNet: A Global Multimodal Benchmark for Mathematical Reasoning and Retrieval](../../ICLR2026/vlm_reasoning/mathnet_a_global_multimodal_benchmark_for_mathematical_reasoning_and_retrieval.md)
- [\[CVPR 2026\] RMIR: A Benchmark Dataset for Reasoning-Intensive Multimodal Image Retrieval](../../CVPR2026/vlm_reasoning/rmir_a_benchmark_dataset_for_reasoning-intensive_multimodal_image_retrieval.md)
- [\[ICCV 2025\] Taming the Untamed: Graph-Based Knowledge Retrieval and Reasoning for MLLMs to Conquer the Unknown](../../ICCV2025/vlm_reasoning/taming_the_untamed_graph-based_knowledge_retrieval_and_reasoning_for_mllms_to_co.md)
- [\[ECCV 2026\] SyncLoop: A Multimodal Dual-Loop Framework for Self-Improving Mathematical Reasoning](https://en.papernotes.org/ECCV2026/vlm_reasoning/syncloop_a_multimodal_dual-loop_framework_for_self-improving_mathematical_reason/)
- [\[ACL 2025\] Progressive Multimodal Reasoning via Active Retrieval](../../ACL2025/vlm_reasoning/progressive_multimodal_reasoning_via_active_retrieval.md)

</div>

<!-- RELATED:END -->

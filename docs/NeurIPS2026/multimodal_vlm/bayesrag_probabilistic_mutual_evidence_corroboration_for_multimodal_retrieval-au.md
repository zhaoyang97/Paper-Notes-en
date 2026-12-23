---
title: >-
  [Paper Note] BayesRAG: Probabilistic Mutual Evidence Corroboration for Multimodal Retrieval-Augmented Generation
description: >-
  [NeurIPS 2026][Multimodal VLM][Multimodal RAG] Reconceptualizing multimodal retrieval as Bayesian evidence fusion with Dempster-Shafer theory to penalize cross-modal conflicts and boost multimodal document QA.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Multimodal RAG
  - Evidence Theory
  - Bayesian Inference
date: 2026-10-29
content_hash: ed7cca6f30c524e0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/bayesrag_probabilistic_mutual_evidence_corroboration_for_multimodal_retrieval-au/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/bayesrag_probabilistic_mutual_evidence_corroboration_for_multimodal_retrieval-au/) for clean math rendering, diagrams, and cross-venue search.

# BayesRAG: Probabilistic Mutual Evidence Corroboration for Multimodal Retrieval-Augmented Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2601.07329](https://arxiv.org/abs/2601.07329)  
**Code**: [https://github.com/TioeAre/BayesRAG](https://github.com/TioeAre/BayesRAG)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal RAG, Evidence Theory, Bayesian Inference, Cross-Modal Corroboration, Document Understanding  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/bayesrag_probabilistic_mutual_evidence_corroboration_for_multimodal_retrieval-au/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/bayesrag_probabilistic_mutual_evidence_corroboration_for_multimodal_retrieval-au/)  

## TL;DR
To tackle cross-modal isolation and spurious relevance in visually rich documents, BayesRAG reformulates multimodal retrieval as Bayesian evidence fusion, combining Dempster-Shafer evidence theory with graph topology and layout priors to dynamically penalize modality conflicts and significantly enhance retrieval recall and downstream QA accuracy.

## Background & Motivation
Multimodal Retrieval-Augmented Generation (Multimodal RAG) has emerged as an essential paradigm for grounding Large Language Models in domain-specific knowledge bases. However, in real-world scenarios such as academic papers, industrial technical reports, and legal filings, critical knowledge naturally resides in visually rich documents. In these environments, visual artifacts—such as complex charts, plots, and diagrams—are tightly intertwined with surrounding textual descriptions to convey sophisticated technical arguments. Existing multimodal RAG frameworks typically follow a naive "bag-of-evidence" paradigm: text chunks, isolated image crops, and full-page screenshots are treated as decoupled retrieval targets, with systems relying solely on widening the Top-$k$ window and performing an unweighted union of single-modality candidate lists. This decoupled formulation fails to capture semantic interactions across modalities, leaving the retrieval engine incapable of discerning whether an image and a text chunk are logically corroborated or merely happen to share statistical surface similarities (such as common entity names used in divergent contexts).

To bridge the modality divide, some contemporary approaches adopt Image-to-Text transduction or linearize document elements into textual Knowledge Graphs. However, these linearization strategies induce irreversible information and structural degradation. Information-dense diagrams and charts encode ineffable visual relations that resist lossless textual transcription, and linearization inherently erases document layout. A document layout is not a superficial aesthetic choice; it serves as an implicit topological navigation map carefully structured by the human author. Standard text chunking and isolated image cropping disrupt spatial proximity, severing the natural logical bonds between adjacent textual explanations and visual figures. When unimodal retrieval encounters polysemous or homonymous queries (for example, text retrieval returning the fruit "apple" while image retrieval surfaces the "Apple Inc." corporate logo), both candidates yield deceptively high cosine similarities, yet their underlying semantic contradiction injects fatal noise into downstream generators, inducing hallucinations.

Consequently, building a trustworthy multimodal RAG system requires overcoming the absence of a unified fusion mechanism that preserves native multimodal fidelity, enforces cross-modal semantic verification, and respects layout and topological context. **The core idea of this paper is to formalize multimodal retrieval as a probabilistic evidence fusion process under Bayesian inference, modeling embedding similarities via Dempster-Shafer evidence theory as the likelihood and cross-modal semantic consistency and layout topology as the prior belief, thereby dynamically computing conflict coefficients to penalize contradictory evidence and assign high posterior confidence exclusively to mutually corroborating multimodal tuples.**

## Method

### Overall Architecture
The objective of BayesRAG is to retrieve multimodal evidence tuples $E = (t, v, s)$ from a document corpus $\mathcal{D}$ that are both strongly relevant to the user query $Q$ and internally self-consistent, where $t$ denotes a text chunk, $v$ denotes a cropped visual component, and $s$ denotes a page-level screenshot capturing global layout. Rather than computing an unweighted linear sum of unimodal embedding scores, the system optimizes the posterior association probability $P(E|Q) \propto P(Q|E) \cdot P(E)$. The end-to-end pipeline operates in three distinct phases: first, parallel multimodal coarse retrieval retrieves candidate pools across modalities; second, Dempster-Shafer evidence theory maps normalized similarities into basic probability assignments and recursively fuses them while calculating conflict coefficients to estimate the semantic likelihood $P(Q|E)$; concurrently, intrinsic coherence priors $P(E)$ are derived from knowledge graph topologies or bounding-box layout geometry; finally, candidates are re-ranked according to their posterior probability $P(E|Q)$ to form the final generation context.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User Multimodal Query Q + Document Corpus D"] --> B["Parallel Three-Way Coarse Retrieval<br/>Text Top-1024 / Image & Screenshot Top-512"]
    B --> C["Metadata Constraints & Sparse Pruning<br/>Same-document verification + low-probability pruning"]
    C --> D["D-S Evidential Likelihood Estimation<br/>BPA mapping + recursive combination + conflict penalty"]
    C --> E["Topological & Layout Prior Modeling<br/>KG path saturation / BBox spatial proximity"]
    D --> F["Bayesian Posterior Computation & Re-ranking<br/>P(E|Q) ∝ P(Q|E) · P(E)"]
    E --> F
    F --> G["Context Assembly & Downstream VLM Generation"]
```

### Key Designs

**1. Conflict-Aware Likelihood Estimation via Dempster-Shafer Theory: Mitigating Heterogeneous Score Inconsistency and Hallucinations**
Standard multimodal fusion methods commonly apply linear weighted averaging across cosine similarities from disparate dense retrieval models. This approach breaks down under modality conflicts: if a retrieved text is highly similar to the query but the paired image is completely irrelevant, an arithmetic average still assigns an inflated composite score, concealing the logical mismatch. To model retrieval confidence and epistemic uncertainty rigorously, BayesRAG incorporates Dempster-Shafer (D-S) evidence theory. For each modality $i \in \{t, v, s\}$, raw retrieval scores are min-max normalized into $\tilde{s}_i \in [0, 1]$. The system defines a Frame of Discernment $\Theta = \{\text{Y}, \text{N}\}$ representing whether the candidate is Relevant ($\text{Y}$) or Irrelevant ($\text{N}$), constructing a Basic Probability Assignment (mass function $m_i$):
$$m_i(\text{Y}) = \alpha \cdot \tilde{s}_i, \quad m_i(\text{N}) = \beta \cdot (1 - \tilde{s}_i), \quad m_i(\Omega) = 1 - m_i(\text{Y}) - m_i(\text{N})$$
where hyperparameters $\alpha=0.7$ and $\beta=0.6$ calibrate trust in the retriever's positive and negative discriminative power, and $\Omega$ explicitly captures uncertainty or ignorance. Evidence across modalities is subsequently aggregated recursively via Dempster's Rule of Combination. If the accumulated mass $m_{curr}$ and the incoming modality $m_{new}$ contradict each other, the conflict coefficient $K = m_{curr}(\text{Y})m_{new}(\text{N}) + m_{curr}(\text{N})m_{new}(\text{Y})$ approaches 1; whenever extreme conflict ($K \ge 0.999$) occurs, the likelihood is immediately clamped to zero. Finally, the Pignistic Probability Transformation converts the fused belief distribution into a probabilistic likelihood: $P(Q|E) \approx \text{BetP}(\text{Y}) = m_{final}(\text{Y}) + \frac{m_{final}(\Omega)}{2}$, ensuring high likelihood only when all modalities provide mutually corroborating, conflict-free support.

**2. Knowledge Graph Topology and Layout Geometric Priors: Quantifying Contextual Coherence**
The prior term $P(E) = f_{consistency}(t, v, s)$ quantifies the intrinsic, query-independent physical and semantic coherence of an evidence tuple—verifying whether the text chunk, image element, and screenshot genuinely cohere in the source document. The authors introduce two complementary implementations:
First, the **Graph-Topology Prior ($P(E)_{graph}$)**. Multimodal entities and relations are extracted from parsed text and visual elements using a large vision-language model to build a document knowledge graph. For any candidate node pair $(u, v)$, connection strength is aggregated over all intervening relations as $S_{uv} = \sum_{r \in \mathcal{R}_{u,v}} w_r$. This unbounded weight is transformed into an edge probability via an exponential saturation function: $P_{edge}(u, v) = 1 - \exp(-\kappa \cdot S_{uv})$ (with scaling factor $\kappa=0.1$), modeling diminishing returns as evidence accumulates. The prior score is then calculated as the arithmetic mean of the three pairwise edge probabilities: $P(E)_{graph} = \frac{p_{12} + p_{23} + p_{13}}{3}$, effectively capturing deep semantic co-occurrence.
Second, the **Layout Prior ($P(E)_{layout}$)**. Leveraging bounding box (BBox) coordinates from document layout parsers, physical proximity is verified: if all three components stem from the identical document, satisfy spatial center distance constraints ($d(t,v) < \tau \cdot L_{diag}$), and reside on the same or adjacent pages, the prior is assigned $1.0$; otherwise, an explicit penalty $\epsilon = 0.1$ is applied. While the layout prior provides a rapid geometric filter, the graph-topology prior captures deep semantic associations that transcend physical page boundaries.

**3. Sparse-Pruning Posterior Re-ranking: Bypassing the Visual Reranking Bottleneck**
A fundamental operational challenge in multimodal RAG is the computational asymmetry between modalities: while textual cross-encoder rerankers (such as bge-reranker-v2-m3) process thousands of chunks in milliseconds, mature visual rerankers remain absent, and prompting full multimodal LLMs as rerankers is prohibitively expensive. Consequently, existing pipelines are forced to restrict initial visual candidates to a shallow window (e.g., Top-20), burying low-salience visual evidence in the long tail. BayesRAG circumvents this limitation by expanding the initial visual candidate pool to Top-512. Although combining text, image, and screenshot candidates across a Top-512 search space theoretically induces a combinatorial explosion ($512^3 \approx 1.34 \times 10^8$ tuples), BayesRAG enforces hard document-identity constraints (restricting tuples strictly to the same document source) and prunes low-probability combinations prior to fusion. This transforms the dense combinatorial tensor into a highly sparse candidate set, allowing the lightweight closed-form Bayesian probability update to execute in approximately 10 seconds per query. The framework thus functions as an ultra-efficient soft visual reranker without incurring expensive LLM inference overhead.

### A Worked Example
Consider a complex financial document question-answering task where the user asks: "What was the revenue percentage contribution of the Smartphone business in fiscal year 2024?" The target document contains a dedicated "Smartphone Segment Breakdown Table and Chart" on page 15, while page 42 features a visually identical "Mobile Phone Shipment Distribution Bar Chart" acting as a distractor.
1. **Parallel Retrieval & Candidate Expansion**: The text retriever retrieves the revenue description chunk on page 15. The visual embedding retriever, matching coarse visual bar patterns, ranks both the true chart on page 15 and the distractor chart on page 42 within the expanded Top-512 candidate pool.
2. **Evidential Combination & Conflict Penalty**: When forming candidate tuples, the tuple containing the page 42 distractor yields high visual similarity ($\tilde{s}_v \approx 0.82$) but low textual similarity ($\tilde{s}_t \approx 0.15$) with respect to the query. In the D-S fusion stage, $m_t(\text{N})$ conflicts heavily with $m_v(\text{Y})$, causing the conflict coefficient $K$ to surge, which drastically suppresses the resulting likelihood $P(Q|E)$. Furthermore, because the distractor entities lack shared relational edges with the query terms in the knowledge graph, its prior $P(E)_{graph}$ collapses near zero.
3. **Posterior Convergence**: Conversely, the page 15 tuple exhibits unanimous positive support across text, image, and screenshot modalities ($P(Q|E) \approx 0.89$), while spatial proximity and a strong connecting edge ("Smartphone_Segment") yield a prior $P(E) \approx 0.95$. Consequently, the posterior probability $P(E|Q)$ separates decisively from all competitors, elevating the verified multimodal tuple to the Top-1 position and enabling the downstream generator to produce an accurate factual response.

## Key Experimental Results

### Main Results
Evaluations are conducted on two demanding long-context multimodal benchmarks: DocBench (229 long documents averaging 66 pages and ~46k tokens, 1,102 QA pairs) and MMLongBench-Doc (135 documents spanning 7 domain categories, 1,082 QA pairs). All systems utilize GPT-4o-mini as the standard answer generator.

| Dataset | Metric | BayesRAG (Ours) | Prev. SOTA (RAGAnything / ViDoRAG) | Gain |
|---|---|---|---|---|
| **DocBench (Overall)** | Accuracy (%) | **51.2** | 48.7 (RAGAnything) | +2.5% |
| DocBench - News | Accuracy (%) | **66.8** | 57.5 (RAGAnything) | +9.3% |
| DocBench - Government | Accuracy (%) | **56.0** | 43.2 (RAGAnything) | +12.8% |
| DocBench - Finance | Accuracy (%) | **37.5** | 69.1 (ViDoRAG) / 42.3 (RAGAnything) | Complex long tables |
| **MMLongBench-Doc (Overall)** | Accuracy (%) | **38.8** | 37.1 (RAGAnything) | +1.7% |
| MMLongBench-Doc (Overall) | LLM-Score (%) | **44.1** | 41.5 (RAGAnything) | +2.6% |
| MMLongBench-Doc - Tutorials | LLM-Score (%) | **53.6** | 46.0 (RAGAnything) | +7.6% |
| MMLongBench-Doc - Guidebooks | Accuracy (%) | **41.6** | 37.3 (RAGAnything) | +4.3% |

On page-level retrieval recall evaluated on MMLongBench-Doc, BayesRAG demonstrates substantial improvements over standard Vector Retrieval:

| Retrieval Method | Recall@1 (%) | Recall@3 (%) | Recall@5 (%) | Recall@10 (%) | Recall@20 (%) |
|---|---|---|---|---|---|
| Vector Retrieval (Baseline) | 24.4 | 41.7 | 46.4 | 51.6 | 56.6 |
| **BayesRAG (Ours)** | **27.5** | **44.3** | **54.7** | **61.7** | **76.6** |
| **Gain** | **+3.1%** | **+2.6%** | **+8.3%** | **+10.1%** | **+20.0%** |

### Ablation Study
Ablations on MMLongBench-Doc dissect the respective impacts of the evidential likelihood fusion mechanism and the structural prior configurations (evaluated by domain LLM-Score %):

| Config | Likelihood Mechanism | Prior Modeling | Overall Score (%) | Tutorials | Financial | Note |
|---|---|---|---|---|---|---|
| **Embedding-RAG** | Independent retrieval | None | 32.7 | 27.9 | 19.8 | Baseline with Top-20 visual candidates |
| **BayesRAG (Layout Prior)** | Dempster-Shafer theory | BBox Geometric Proximity | 36.8 | 33.5 | 27.2 | Enforcing physical layout (+4.1%) |
| **BayesRAG (Linear Fusion)** | Linear Weighted Average | Knowledge Graph Topology | 40.6 | 41.3 | 35.7 | Lacks explicit conflict penalty |
| **BayesRAG (Full)** | **Dempster-Shafer theory** | **Knowledge Graph Topology** | **44.1** | **53.6** | **48.6** | **Full model resolving conflicts & topology** |

### Key Findings
- **D-S Evidence Theory Outperforms Linear Fusion by Resolving Modality Conflicts**: Dempster-Shafer evidential fusion outperforms standard linear weighted combination by 3.5% overall (44.1% vs. 40.6%) and by a remarkable 12.3% on Tutorials (53.6% vs. 41.3%). This confirms that calculating the conflict coefficient $K$ and redistributing mass away from contradictory evidence is strictly superior to naive linear averaging, which inadvertently preserves conflicting distractors.
- **Semantic Graph Priors Surpass Geometric Spatial Priors**: While enforcing bounding-box spatial constraints alone provides a +4.1% boost over the embedding baseline (36.8% vs. 32.7%), modeling semantic entity connectivity via knowledge graph topology achieves 44.1%. This reveals that deep semantic co-occurrence is necessary to resolve long-range figure-text references and multi-column document structures that exceed localized geometric distance thresholds.
- **Unlocking Long-Tail Visual Evidence**: BayesRAG's recall advantages scale dramatically as $k$ expands: while Recall@1 improves by 3.1%, Recall@20 surges by 20.0% (56.6% $\to$ 76.6%). This proves that the Bayesian consistency prior acts as an effective filter to rescue low-salience visual targets that are typically obscured by OCR noise or visual embedding dispersion.
- **Disproportionate Gains with Stronger Generators**: When substituting the generator from GPT-4o-mini to Qwen3-VL-32B, RAGAnything improves by 5.6% on MMLongBench-Doc (41.5% $\to$ 47.1%), whereas BayesRAG surges by 15.3% (44.1% $\to$ 59.4%). On DocBench, the margin widens from 2.5% to 9.3% (61.7% vs. 52.4%). This confirms that BayesRAG eliminates the retrieval bottleneck by providing rich, high-fidelity context that advanced multimodal LLMs can fully exploit.

## Highlights & Insights
- **Reconceptualizing Multimodal Retrieval as Probabilistic Evidence Fusion**: Instead of relying on heuristic score addition or brittle concatenation, BayesRAG formulates multimodal retrieval through Bayesian probability and Dempster-Shafer evidence theory, establishing a mathematically sound framework to penalize cross-modal discordance.
- **Cost-Effective Soft Visual Reranking**: By coupling an expanded candidate pool (Top-512) with metadata constraints and closed-form evidential calculation, the framework sidesteps the prohibitive latency and GPU memory overhead of calling end-to-end vision-language models for iterative visual reranking (adding only ~0.85s over text reranking).
- **Reusable Topo-Geometric Prior Modeling**: The proposed dual priors—formulating bounding box distances into step-penalty distributions and knowledge graph relation weights into exponential saturation probabilities—offer versatile building blocks that can be directly adapted to multimodal agent workflows, visual document QA, and infographic analysis.

## Limitations & Future Work
- **Retrieval-Generation Gap and Query Ambiguity**: Despite achieving 76.6% Recall@20, overall generation performance remains bounded at 44.1% under GPT-4o-mini. Error analysis indicates that 51% of remaining failures originate from ambiguous queries in long-document benchmarks (e.g., questions lacking document-identifying context), which misleads the downstream generator even when relevant pages are retrieved.
- **Diminished Advantages in Pure-Text and Dense Table Regimes**: In document domains dominated by uninterrupted tabular data or dense financial text without accompanying visualizations, the advantages of cross-modal evidence corroboration are naturally attenuated, leaving standard chunking fragmentation issues unsolved.
- **Dependence on Upstream Knowledge Graph Quality**: The graph-topology prior relies on offline relation extraction using Qwen3-VL-32B, meaning upstream parsing errors or missed entity linkages can propagate into sub-optimal prior estimation.

## Related Work & Insights
- **vs. VisRAG / M3DocRAG**: Visual-centric frameworks discard text parsing and treat all document pages strictly as images. While this perfectly retains visual layout, it introduces substantial memory consumption and loses fine-grained textual readability, causing VisRAG to obtain only 21.3% accuracy on MMLongBench-Doc. BayesRAG integrates textual chunks, cropped figures, and page screenshots concurrently, preserving both local textual fidelity and global layout context.
- **vs. ViDoRAG / MDocAgent**: Agentic architectures employ iterative LLM/VLM multi-turn loops (such as Explore, Summarize, and Reflect) to verify evidence validity. However, repeated API invocations generate extreme token consumption and inference latency. BayesRAG executes evidence verification via closed-form probabilistic updates, reducing verification latency to seconds.
- **vs. RAGAnything**: RAGAnything combines vector similarity with knowledge graph traversal using linear heuristic weighting. BayesRAG elevates graph paths into a formal Bayesian prior belief and couples it with Dempster-Shafer likelihood fusion, delivering theoretical robustness against cross-modal hallucinations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Elegant, mathematically sound integration of Dempster-Shafer evidence theory and Bayesian inference into multimodal RAG)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Comprehensive evaluations across DocBench and MMLongBench-Doc, detailed component ablations, and cross-generator scalability comparisons)
- Writing Quality: ⭐⭐⭐⭐⭐ (Rigorous problem formulation, transparent mathematical derivations, and crystal-clear presentation of trade-offs)
- Value: ⭐⭐⭐⭐⭐ (Provides an ultra-lightweight, high-recall blueprint for enterprise document QA and multimodal RAG pipelines)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Utility-Oriented Visual Evidence Selection for Multimodal Retrieval-Augmented Generation](../../ACL2026/multimodal_vlm/utility-oriented_visual_evidence_selection_for_multimodal_retrieval-augmented_ge.md)
- [\[ACL 2026\] UniversalRAG: Retrieval-Augmented Generation for Multimodal Corpora](../../ACL2026/multimodal_vlm/universalrag_retrieval-augmented_generation_over_corpora_of_diverse_modalities_a.md)
- [\[NeurIPS 2025\] Windsock is Dancing: Adaptive Multimodal Retrieval-Augmented Generation](../../NeurIPS2025/multimodal_vlm/windsock_is_dancing_adaptive_multimodal_retrieval-augmented_generation.md)
- [\[NeurIPS 2026\] Do Composed Image Retrieval Benchmarks Require Multimodal Composition?](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/do_composed_image_retrieval_benchmarks_require_multimodal_composition/)
- [\[ACL 2026\] MM-BizRAG: Rethinking Multimodal Retrieval-Augmented Generation for General Purpose Enterprise Q&A](../../ACL2026/multimodal_vlm/mm-bizrag_rethinking_multimodal_retrieval-augmented_generation_for_general_purpo.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] Bridging Modalities, Spanning Time: Structured Memory for Ultra-Long Agentic Video Reasoning
description: >-
  [NeurIPS 2026][LLM Reasoning][Ultra-Long Video Reasoning] A training-free structured memory framework pairing a Multimodal Memory Graph and Narrative Memory Chain for agentic multi-round reasoning across days-to-weeks videos.
tags:
  - NeurIPS 2026
  - LLM Reasoning
  - Ultra-Long Video Reasoning
  - Multimodal Memory Graph
  - Personalized PageRank
date: 2026-10-29
content_hash: 5202e8fe4fb9fcab
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/bridging_modalities_spanning_time_structured_memory_for_ultra_long_agentic_video/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/bridging_modalities_spanning_time_structured_memory_for_ultra_long_agentic_video/) for clean math rendering, diagrams, and cross-venue search.

# Bridging Modalities, Spanning Time: Structured Memory for Ultra-Long Agentic Video Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08271](https://arxiv.org/abs/2605.08271)  
**Code**: [https://github.com/MAGIC-Video/MAGIC-Video](https://github.com/MAGIC-Video/MAGIC-Video)  
**Area**: VLM Reasoning  
**Keywords**: ultra-long video reasoning, egocentric video, multimodal memory graph, narrative memory chain, Personalized PageRank  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/bridging_modalities_spanning_time_structured_memory_for_ultra_long_agentic_video/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/bridging_modalities_spanning_time_structured_memory_for_ultra_long_agentic_video/)  

## TL;DR
For ultra-long video understanding spanning days to weeks, MAGIC-Video introduces a training-free framework that combines a Multimodal Memory Graph and a Narrative Memory Chain, enabling cross-modal retrieval via Personalized PageRank and top-down cross-time fact injection for multi-round agentic reasoning.

## Background & Motivation
Ultra-long video streams—such as egocentric lifelogs, continuous multi-week livestreams, and surveillance recordings—span days, weeks, or even months. These recordings contain rich temporal dynamics, including how entity states evolve over time, which habits recur across weeks, and how multi-day plans are formulated and executed. However, even state-of-the-art multimodal LLMs with million-token context windows can only accommodate tens of minutes of densely sampled video. When confronting week- or month-long footage, fitting raw frames into the context window requires severe temporal downsampling, discarding the majority of fine-grained evidence before reasoning begins.

To circumvent context limits, recent research has explored building offline external memory stores and retrieving query-relevant snippets at inference time (e.g., WorldMM, EGAgent). Nevertheless, existing memory-augmented systems encounter two fundamental bottlenecks when handling ultra-long video. First, cross-modal retrieval remains fragmented: different modalities are stored in separate indices or accessed via isolated tool invocations, lacking a unified graph topology that can directly bridge text mentions and visual clips within a single traversal to answer joint cross-modal queries. Second, standard bottom-up aggregation dilutes long-horizon details: recursive hierarchical summarization inevitably abstracts away fine-grained entity appearances and discrete steps of activities into broad window descriptions, leaving no mechanism to track multi-day activity evolutions coherently without losing daily precision.

Addressing these challenges requires a memory substrate that simultaneously guarantees structural cross-modal reachability at any given instant and preserves long-horizon temporal threads across days. **Core idea: construct a Multimodal Memory Graph (MMG) unifying visual, episodic, and semantic evidence with typed cross-modal edges, coupled with a top-down Narrative Memory Chain (NMC) distilling entity biographies and multi-day events, driving multi-round agentic reasoning via cross-modal Personalized PageRank and narrative fact injection.**

## Method

### Overall Architecture
MAGIC-Video is a training-free structured memory framework operating in two phases: offline memory construction and online agentic retrieval-reasoning. In the offline phase, raw video is preprocessed into multi-granularity captions (30s, 3min, 10min, 1h), named entities, semantic triples, clip-level visual embeddings, and a BM25 index. From these components, the system builds two complementary structures: the Multimodal Memory Graph (MMG) and the Narrative Memory Chain (NMC). In the online phase, given a question and an optional timestamp constraint, an agentic controller alternates between cross-modal PPR retrieval over MMG and narrative fact injection from NMC, dynamically accumulating time-ordered multimodal evidence until the reasoning backbone commits to an answer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Ultra-Long Video (Days / Weeks)"] --> B["Offline Multi-Granularity Preprocessing<br/>ASR + Visual Captioning + Entity/Triple Extraction"]
    B --> C["Multimodal Memory Graph Construction<br/>4 Node Types + 6 Typed Spatio-Temporal Edges"]
    B --> D["Narrative Memory Chain Distillation<br/>Topic Biography Chains + Multi-Day Event Chains"]
    E["User Spatio-Temporal Query q (Time Bound t)"] --> F["Agentic Retrieval Controller<br/>Multi-Round Decision Loop"]
    C --> G["Cross-Modal PPR Retrieval<br/>Multi-Channel Seed Vector Propagation"]
    D --> H["Narrative Memory Chain Injection<br/>Tier-1 Entity Regex + Tier-2 Semantic Cosine"]
    F --> G
    F --> H
    G --> I["Temporal Evidence Fusion & Deduplication<br/>Merged Multimodal Context Construction"]
    H --> I
    I -->|Refine Search| F
    I -->|Commit Answer| J["Reasoning Backbone Generation<br/>Qwen3.5-Flash End-to-End Answer"]
```

### Key Designs

**1. Multimodal Memory Graph Construction: Unifying Modalities in a Heterogeneous Topology**
Prior graph-RAG methods operate predominantly over text-only nodes, while multimodal video agents query visual and textual indices independently. MMG represents all video evidence inside a single heterogeneous graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ with four node types: Episode nodes (hierarchical captions at 30s, 3min, 10min, 1h), Visual-clip nodes (16-frame uniform sample encoded into 3584-d vectors by VLM2Vec), Entity nodes (canonical named entities), and Semantic nodes (timestamped OpenIE triples). To enable multi-hop cross-modal traversals in a single walk, MMG defines six typed edges:
- `mentioned_in`: connects an entity to the episode caption naming it;
- `co_clip`: connects an episode caption to its same-window visual clip;
- `appeared_in`: provides a cross-modal shortcut from an entity directly to a visual clip (derived via `mentioned_in` $\to$ `co_clip`);
- `has_property`: connects an entity to semantic triples where it serves as subject or object;
- `temporal_next`: connects adjacent episodes at the same granularity, weighted by temporal decay $w = \frac{1}{\Delta t_{\text{sec}} + 1}$;
- `contains`: connects coarse-granularity episodes to the finer-granularity episodes they encompass.
Text embeddings are stored only on Episode and Semantic nodes, whereas Entity and Visual-clip nodes hold zeroed text embeddings and act as topological PageRank conduits, allowing textual query seeds to naturally diffuse into visual clips or semantic triples across typed boundaries.

**2. Narrative Memory Chain Distillation: Top-Down Extraction of Lifecycles and Multi-Day Events**
Bottom-up summarization tends to erase fine-grained temporal trajectories as window sizes coarsen. NMC remedies this through an offline, top-down LLM distillation pipeline that extracts two distinct types of cross-time threads. First, Topic Chains trace the lifecycle of individual entities: the system collects all 30-second captions mentioning recurrent entities and prompts an LLM to extract an ordered sequence of timestamped, action-bearing facts $\mathcal{N}_e = \{(t_i, f_i)\}_i$. Second, Event Chains capture multi-day activity progressions: the LLM first identifies broad daily routines from 10-minute summaries, links them across days into thematic storylines (e.g., preparing ingredients, baking, and decorating a cake), and enriches each step with fine-grained 30-second captions to produce dated step trajectories $\mathcal{S}_k = \{(t_j^{\text{start}}, t_j^{\text{end}}, d_j)\}_j$ alongside associated key entities.

**3. Cross-Modal PPR Retrieval: Multi-Channel Seed Propagation Across Modalities**
When querying the time-bounded subgraph $\mathcal{G}_{\le t}$ with question $q$, MAGIC-Video forms a hybrid reset vector $\mathbf{r} \in \mathbb{R}^{|\mathcal{V}|}$ driven by three complementary seed channels:
$$
\mathbf{s}^{\text{text}}(q) = \alpha \mathbf{s}^{\text{cap}}(q) + (1-\alpha) \mathbf{s}^{\text{BM25}}(q), \qquad \mathbf{r} = \gamma \mathbf{s}^{\text{vis}}(q) + (1-\gamma) \mathbf{s}^{\text{text}}(q)
$$
Here, $\mathbf{s}^{\text{cap}}$ denotes dense text similarity via Qwen3-Embedding-4B, $\mathbf{s}^{\text{BM25}}$ captures sparse lexical matches, and $\mathbf{s}^{\text{vis}}$ projects $q$ into the 3584-d visual space using the text-encoder of VLM2Vec to measure cosine similarity against visual-clip nodes directly. Scores are max-normalized before running undirected Personalized PageRank power iteration:
$$
\boldsymbol{\pi} = d \tilde{A}^\top \boldsymbol{\pi} + (1-d) \mathbf{r}
$$
Nodes are reranked by combining PageRank stationary probability with semantic cosine similarity to resolve ties among structurally close but semantically drifting nodes:
$$
\text{score}(v) = \pi(v) \cdot \frac{\cos(\mathbf{q}, \mathbf{e}_v) + 1}{2}
$$
Because visual-clip and entity nodes carry no text embedding, they rank directly by their topological mass $\pi(v)$, enabling unified cross-modal recall.

**4. Online Narrative Injection & Agentic Multi-Round Reasoning: Dynamic Context Synthesis**
During each retrieval round, candidate topic and event chains are filtered based on anchoring: a chain must have its entity or time interval hit by the current round's 30-second PPR retrievals. Qualified chains are selected via a two-tier admission scheme: Tier 1 matches query entities via case-insensitive regex, while Tier 2 admits chains exceeding a cosine similarity threshold against the query. Retrieved facts are time-filtered by $t$, deduplicated against retrieved episodes, and merged with PPR evidence into an explicit time-ordered context:
$$
\mathcal{C} = \text{TimeOrdered}\left(\bigcup_{r=1}^R \mathcal{P}_r \cup \mathcal{F}_r \cup \mathcal{T}_r \cup \mathcal{H}_r\right)
$$
comprising episode passages $\mathcal{P}$, visual frames $\mathcal{F}$, semantic triples $\mathcal{T}$, and narrative facts $\mathcal{H}$. The agentic controller (gpt-oss-120b) inspects the accumulated context and decides whether to emit another targeted search query $q_{r+1}$ or commit to an answer. Upon termination (or reaching the 5-round cap), the reasoning backbone (Qwen3.5-Flash) generates the final response over the complete context.

## Key Experimental Results

### Main Results
On EgoLifeQA (a 7-day continuous egocentric video recording spanning 51.9 hours) and MM-Lifelong (Month split, spanning 51 days of livestream footage across 105.6 hours), MAGIC-Video consistently outperforms frontier general MLLMs, long-video models, and agentic baselines.

| Dataset | Metric | MAGIC-Video (Ours) | Prior Best Baseline | Gain |
|---|---|---|---|---|
| EgoLifeQA (Overall) | MC Accuracy (%) | **67.6** | 57.5 (EGAgent-Gemini 2.5 Pro) | +10.1 |
| EgoLifeQA (EntityLog) | MC Accuracy (%) | **67.2** | 54.4 (EGAgent-Gemini 2.5 Pro) | +12.8 |
| EgoLifeQA (TaskMaster) | MC Accuracy (%) | **74.6** | 74.6 (EGAgent) / 60.3 (WorldMM) | +14.3 (vs matched backbone) |
| Ego-R1 (Avg.) | MC Accuracy (%) | **64.7** | 57.3 (WorldMM-Qwen3.5-Flash) | +7.4 |
| MM-Lifelong (Month) | GPT-5 Judge Accuracy (%) | **24.5** | 18.6 (ReMA-GPT-5) | +5.9 |
| MM-Lifelong (Causal Reasoning) | Accuracy (%) | **29.4** | 15.4 (GPT-5 Mini) / 7.9 (Long-Video SOTA) | +14.0 |
| MM-Lifelong (Temporal Reasoning)| Accuracy (%) | **27.1** | 13.9 (VideoChat-Flash-7B) | +13.2 |

### Ablation Study
Starting from an Independent Retrieval (IR) baseline modeled after WorldMM's separate per-modality indices, components were cumulatively added to isolate the impacts of MMG and NMC:

| Config | EgoLifeQA (Acc. %) | Ego-R1 (Acc. %) | MM-Lifelong (Acc. %) | Note |
|---|---|---|---|---|
| Independent Retrieval (IR Baseline) | 56.0 | 57.3 | OOM (Out of Memory) | Separate indices exhaust 128GB host RAM on 51-day livestream data |
| + Multimodal Memory Graph (MMG) | 64.4 (+8.4) | 61.3 (+4.0) | 21.4 (Restored) | Unifies graph topology and PPR, eliminating index redundancy and boosting visual retrieval |
| + Narrative Memory Chain (NMC, Full) | **67.6** (+3.2) | **64.7** (+3.4) | **24.5** (+3.1) | Injects multi-day narrative facts; both modules act complementarily |

### Key Findings
- **Cross-modal graph edges empower fine-grained grounding**: MMG delivers its largest performance jumps on EntityLog (+12.0 pp) and EventRecall (+11.1 pp), subtasks that demand associating a text entity with its exact visual occurrence via the `mentioned_in` $\to$ `co_clip` path in a single PPR pass.
- **Narrative chains overcome multi-day temporal reasoning bottlenecks**: When stratifying queries by chain firing status, queries activating any narrative chain on EgoLifeQA achieve a +5.6 gain. Questions triggering both topic and event chains register substantial gains (+11.1 on EgoLifeQA, +20.0 on Ego-R1), demonstrating the efficacy of pre-distilled cross-day biographies.
- **Topological consolidation eliminates memory bloat**: On the 51-day MM-Lifelong corpus, standard multi-index HippoRAG setups crashed due to duplicate memory footprint across granularities. In contrast, MMG unifies all time scales into one graph with edge decay and temporal filtering, maintaining a modest serialized size (~523MB) while requiring fewer agentic search rounds than the baseline (3.33 vs. 3.49 rounds).

## Highlights & Insights
- **Unified graph schema for seamless cross-modal traversal**: Treating visual clips as first-class nodes alongside text episodes and semantic triples allows undirected Personalized PageRank to propagate relevance across modality boundaries without expensive inter-agent modality routing.
- **Complementary top-down distillation against information dilution**: While standard RAG systems suffer from detail loss in bottom-up summaries, offline top-down extraction of topic and event chains provides pre-computed narrative super-highways spanning multiple days.
- **High efficiency and generalizability**: The framework is entirely training-free and modular. The hybrid seed vector formulation ($\mathbf{s}^{\text{BM25}}$, $\mathbf{s}^{\text{cap}}$, $\mathbf{s}^{\text{vis}}$) can readily generalize to embodied lifelong memory, robotic event logging, and long-horizon document graph search.

## Limitations & Future Work
- **Upper-bounded by initial caption quality**: Retrieval and narrative distillation rely entirely on the initial 30-second captions. Subtle objects or rapid interactions omitted by the initial captioner cannot be recovered via graph traversal alone. Future iterations could integrate on-demand active visual zooming tools.
- **Offline construction hinders streaming deployment**: Graph construction and chain distillation are executed in an offline batch mode. Adapting the system for real-time online video streaming requires developing incremental graph updates and localized re-ranking mechanisms.
- **Context expansion and potential signal dilution**: Injecting multimodal nodes and narrative chains increases the average prompt context by $\sim 1.78\times$ (from 3.5K to 6.2K tokens). On open-ended questions with low baseline signal, compounding multiple chains can occasionally dilute the target answer context.

## Related Work & Insights
- **vs WorldMM**: WorldMM maintains separate stores for episodic, semantic, and visual memory, relying on an agent to switch tools. In contrast, MAGIC-Video unifies all modalities into a single graph where cross-modal PPR retrieves both visual and textual evidence in a single step.
- **vs EGAgent**: EGAgent relies on a text-only entity graph coupled with external visual search tools, struggling with multi-day narrative tracking. MAGIC-Video integrates visual nodes directly and introduces top-down Narrative Memory Chains, outperforming EGAgent by 10.1 points on EgoLifeQA.
- **vs HippoRAG & GraphRAG**: While HippoRAG and GraphRAG operate purely on text-entity graphs, MAGIC-Video introduces visual clips as first-class nodes with temporal decay edges, pioneering graph-based Personalized PageRank for ultra-long multimodal video reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework to introduce visual clips into a unified PPR graph retrieval scheme alongside top-down narrative chains for ultra-long video.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluations on EgoLifeQA, Ego-R1, and the 51-day MM-Lifelong benchmark with thorough subtask ablations and memory efficiency profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, crystal-clear architectural illustrations, and comprehensive appendix detailing graph statistics and failure cases.
- Value: ⭐⭐⭐⭐⭐ Provides an effective, reproducible, and training-free blueprint for long-horizon agentic video understanding and personal assistant lifelogs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] VideoARM: Agentic Reasoning over Hierarchical Memory for Long-Form Video Understanding](../../CVPR2026/vlm_reasoning/videoarm_agentic_reasoning_over_hierarchical_memory_for_long-form_video_understa.md)
- [\[NeurIPS 2026\] VISD: Enhancing Video Reasoning via Structured Self-Distillation](visd_enhancing_video_reasoning_via_structured_self-distillation.md)
- [\[NeurIPS 2026\] Temporal Backtracking Search for Test-time Generative Video Reasoning](temporal_backtracking_search_for_test-time_generative_video_reasoning.md)
- [\[ECCV 2026\] Reasoning with Memory: A Temporal Granularity-Adaptive Framework for Training-Free Long Video Understanding](https://en.papernotes.org/ECCV2026/vlm_reasoning/reasoning_with_memory_a_temporal_granularity-adaptive_framework_for_training-fre/)
- [\[NeurIPS 2026\] SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning](spatialclaw_rethinking_action_interface_for_agentic_spatial_reasoning.md)

</div>

<!-- RELATED:END -->

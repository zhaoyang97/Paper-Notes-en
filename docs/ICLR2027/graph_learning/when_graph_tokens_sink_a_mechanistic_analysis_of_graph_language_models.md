---
title: >-
  [Paper Note] When Graph Tokens Sink: A Mechanistic Analysis of Graph Language Models
description: >-
  [ICLR 2027][Graph Learning][Graph Language Models] Mechanistic audit of LLaGA and TEA-GLM revealing that graph sink tokens emerge as early-position activation outliers yet carry neither dominant query attention nor essential graph semantics.
tags:
  - ICLR 2027
  - Graph Learning
  - Graph Language Models
  - Attention Sinks
  - Mechanistic Interpretability
date: 2026-12-19
content_hash: a4315105d923e081
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/graph_learning/when_graph_tokens_sink_a_mechanistic_analysis_of_graph_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/graph_learning/when_graph_tokens_sink_a_mechanistic_analysis_of_graph_language_models/) for clean math rendering, diagrams, and cross-venue search.

# When Graph Tokens Sink: A Mechanistic Analysis of Graph Language Models

**Conference**: ICLR 2027  
**arXiv**: [2606.03712](https://arxiv.org/abs/2606.03712)  
**OpenReview**: [https://openreview.net/forum?id=iT6uf1KolE](https://openreview.net/forum?id=iT6uf1KolE)  
**Area**: Graph Learning  
**Keywords**: Graph Language Models, Attention Sinks, Mechanistic Interpretability, Massive Activations, Logit Lens  
**Web**: [https://en.papernotes.org/ICLR2027/graph_learning/when_graph_tokens_sink_a_mechanistic_analysis_of_graph_language_models/](https://en.papernotes.org/ICLR2027/graph_learning/when_graph_tokens_sink_a_mechanistic_analysis_of_graph_language_models/)  

## TL;DR
This paper conducts a mechanistic audit of representative Graph Language Models (LLaGA and TEA-GLM), showing that graph sink tokens emerge as sparse, early-position activation outliers that neither dominate query-to-graph attention nor carry critical graph semantics, exposing a fundamental decoupling between activation saliency and structural utility.

## Background & Motivation
Graph Language Models (GLMs) adapt large language models (LLMs) to relational tasks by converting graph topology and node attributes into discrete or soft "graph tokens," enabling joint processing of structured graphs and textual instructions across benchmarks such as node classification and link prediction. Despite strong empirical results, these models rely on a largely unverified representational assumption: that non-Euclidean graph structure can be flattened into a sequential token stream and faithfully parsed by a Transformer without triggering known sequential pathologies.

This assumption collides with well-documented Transformer dynamics. Mechanistic interpretability studies in text and vision-language models have repeatedly uncovered "attention sinks"—specific tokens that accumulate extreme hidden activations or disproportionate attention weights not to convey semantics, but to stabilize internal computation. Graph tokens are injected specifically to transmit topological information, yet they remain exposed to the same non-semantic hijacking dynamics. Although preliminary work has noted sink-like attention patterns on graph inputs, a deeper question remains unanswered: when a graph token becomes internally "loud" inside an LLM, is the model using it for topological reasoning, or merely exploiting the tokenized graph block as an architectural artifact?

This work audits the internal activation mechanics of two representative GLM families—node-aligned graph tokens (LLaGA) and encoder-generated graph tokens (TEA-GLM)—through an end-to-end diagnostic pipeline spanning observation, causal intervention, and latent decoding. **Core idea: define graph sink tokens via massive hidden-state activations on specific sink dimensions, then combine attention profiling, pruning/swapping/repositioning interventions, and logit lens decoding to demonstrate that activation-level saliency is decoupled from graph-semantic utility in current GLMs.**

## Method

### Overall Architecture
The paper builds a four-stage mechanistic auditing pipeline targeting fixed-length graph-token sequences in LLaGA ($K=111$ for node classification, $K=222$ for link prediction) and TEA-GLM ($K=5$ for both tasks), supplemented by a prototyping check on InstructGLM in the appendix. Starting from a forward pass over a mixed text-and-graph prompt, the pipeline first locates graph sink tokens via activation magnitude spikes along identified sink dimensions, next profiles pre-fill query-to-graph and layer-wise attention to test whether activation saliency translates into attention dominance, then applies causal token interventions (pruning, swapping, repositioning) alongside sparsity and post-pruning re-detection analyses to measure downstream utility, and finally projects layer-wise graph-token states through the LM head via logit lens decoding to inspect what semantic information they expose.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Mixed Prompt Sequence<br/>Text Instruction + Graph Tokens"] --> B["Activation-Based<br/>Sink Detection"]
    B --> C["Query-to-Graph Attention Auditing<br/>Query-Offset & Layer-Wise Maps"]
    C --> D["Causal Graph-Token Interventions<br/>Prune / Swap / Reposition & Re-detect"]
    D --> E["Logit Lens Semantic Decoding<br/>Layer-Wise Vocabulary Projection"]
    E --> F["Mechanistic Diagnosis<br/>Activation Saliency vs. Semantic Utility"]
```

### Key Designs

**1. Activation-Based Sink Detection: decouple sink identification from attention weights by probing hidden-dimension outliers**

Prior studies often equate sinks with high attention weights, yet massive activations and attention dominance do not always coincide in graph modalities. Following activation-centric definitions from text and vision-language models, let $\mathcal{I}_g$ denote the indices of graph tokens in a mixed sequence and $\mathbf{x}^l_j \in \mathbb{R}^d$ be the hidden state of token $j$ at layer $l$. A graph token is flagged as a sink at layer $l$ whenever its normalized activation on a set of sink dimensions $\mathcal{D}_{\mathrm{sink}}$ exceeds threshold $\tau$:

$$\widehat{\mathcal{I}}^l_g = \left\{ j \in \mathcal{I}_g \;\middle|\; \phi(\mathbf{x}^{l-1}_j) \ge \tau \right\}, \quad \phi(\mathbf{x}^{l-1}_j) = \max_{\bar{d} \in \mathcal{D}_{\mathrm{sink}}} \left| \mathrm{RMSNorm}(\mathbf{x}^{l-1}_j)_{\bar{d}} \right|$$

The main experiments fix $\tau = 15.0$ for both GLMs ($\tau = 10$ for InstructGLM). This formulation separates inherited LLM sinks from graph-induced ones: beyond the known LLaMA2-7B sink dimension 2533 (observed in LLaGA node classification), dimension 1512 consistently emerges as the dominant sink dimension across both LLaGA and TEA-GLM, all three datasets, and both tasks, indicating that mapping graphs into the LLM space induces new outlier channels. Because both models use fixed-length graph blocks, the detector also reveals a strong early-position bias: TEA-GLM sinks cluster at slots 0 and 1, while LLaGA's top-2 magnitude sinks are always `[PAD]` tokens across every dataset and task—whereas the center node at index 0 is never flagged as a sink.

**2. Query-to-Graph Attention Auditing: test whether activation saliency dictates information routing**

To determine whether internally loud graph tokens actually attract the bulk of query attention, the authors extract pre-fill query-to-graph attention weights averaged across heads and test samples (500 per dataset for LLaGA, 300 for TEA-GLM) and inspect both query-offset maps and layer-wise attention profiles.

Both views refute the assumption that activation outliers act as classical attention sinks. In TEA-GLM, sinks reside primarily at indices 0 and 1, yet average query attention is consistently stronger on later graph tokens (indices 2–4), particularly in lower and middle layers. In LLaGA, attention forms narrow vertical bands across query offsets and layers, but these bands span both sink and non-sink positions without clear query specificity—and since the strongest sinks are `[PAD]` tokens, this static routing does not reflect meaningful neighborhood retrieval.

**3. Causal Graph-Token Interventions: isolate functional contribution, sparsity coupling, and post-pruning dynamics**

Because observational maps cannot establish causal necessity, the authors freeze each sample's detected sink indices and execute three controlled interventions plus a positional stress test: Top-2 Sink pruning (removing the two highest-magnitude sink tokens), Non-sink control pruning (removing two random non-sink graph tokens, averaged over 15 seeds), Swap (exchanging two sink positions with two random non-sink positions, averaged over 5 seeds), and LLaGA Repositioning (moving Top-2 or all sink tokens to the front of the graph sequence, disrupting the ND template's fixed positional encoding of topology).

Two follow-up diagnostics clarify why sinks form and how they behave once removed. First, correlating the fraction of non-padded graph tokens in LLaGA with average attention to the top-2 sink tokens shows a monotonic decrease across all three datasets: sparser graphs with more `[PAD]` slots push more attention onto padding sinks. Second, re-running sink detection after pruning all detected sinks exposes divergent dynamics: LLaGA redistributes new sink activations broadly across remaining positions, whereas TEA-GLM's overall activation magnitudes drop and remaining tokens rarely meet the sink threshold, confirming that TEA-GLM sinks are localized activation artifacts.

**4. Logit Lens Semantic Decoding: inspect what latent information graph-token states encode**

To probe the internal semantics of graph tokens directly, the authors apply logit lens analysis to TEA-GLM on node classification, taking advantage of its compact, position-aligned $K=5$ token block. Selecting samples where sinks occur at $g_0$ and $g_1$, they project each layer's graph-token hidden state through the LM head and record the most frequent top-1 decoded vocabulary token alongside its average probability.

Across layers and positions, decoded tokens are predominantly fragmented subwords, punctuation, or generic words with low confidence rather than class labels or structural descriptors. The one cross-dataset pattern is that from roughly layer 20 onward, sink slots $g_0$ and $g_1$ repeatedly decode to the generic citation word `paper` on Arxiv, Cora, and PubMed alike. Because TEA-GLM is pretrained on Arxiv and transferred zero-shot to Cora and PubMed, these early sink slots appear to preserve coarse pretraining domain priors rather than dataset-specific topology or discriminative node semantics.

### Loss & Training
No new training loss is introduced; all evaluations use deterministic greedy decoding (`do_sample=False`, `temperature=0.0`, `num_beams=1`, `max_new_tokens=1024`, seed 42) with KV caching enabled on two NVIDIA A100 GPUs. LLaGA uses the public `vicuna-7b-v1.5-16k` checkpoint with 4096-d SimTeG node embeddings and the Neighborhood Detail (ND) template (fan-out 10, max 2 hops). TEA-GLM freezes `vicuna-7b-v1.5` and trains a pretrained two-layer GraphSAGE encoder (hidden 2048, output 4096), cross-modal linear projector, and $K=5$ learnable graph tokens on ogbn-Arxiv for 50 epochs (AdamW, lr $1\times 10^{-4}$, cosine schedule, warmup ratio 0.03, per-device batch size 8, gradient accumulation 2), followed by zero-shot evaluation on Cora and PubMed.

## Key Experimental Results

### Main Results
Node classification accuracy under graph-token interventions (Table 1; Non-sink averaged over 15 seeds, Swap over 5 seeds):

| Model | Intervention | Arxiv | Cora | PubMed |
|-------|--------------|-------|------|--------|
| LLaGA | Baseline | 77.00 | 88.40 | 94.60 |
| LLaGA | Top-2 Sink Pruning | 77.00 | 88.00 | 95.00 |
| LLaGA | Non-sink Pruning (Control) | 74.36±1.44 | 80.48±2.47 | 89.16±4.58 |
| LLaGA | Swap | 76.64±0.27 | 87.74±0.39 | 94.12±0.27 |
| TEA-GLM | Baseline | 56.67 | 13.33 | 83.67 |
| TEA-GLM | Top-2 Sink Pruning | 56.67 | 13.00 | 83.67 |
| TEA-GLM | Non-sink Pruning (Control) | 44.40±1.13 | 12.80±1.72 | 83.40±1.09 |
| TEA-GLM | Swap | 56.40±0.43 | 12.87±0.18 | 83.27±0.43 |

### Ablation Study
Supplementary link prediction interventions (Appendix Table 2) and LLaGA sink-repositioning results (Appendix Table 3):

| Task & Model | Config | Arxiv | Cora | PubMed | Note |
|--------------|--------|-------|------|--------|------|
| Link Pred · LLaGA | Baseline | 91.40 | 83.60 | 87.00 | original performance |
| Link Pred · LLaGA | Top-2 Sink Pruning | 90.80 | 83.60 | 87.60 | negligible change or slight gain |
| Link Pred · LLaGA | Non-sink Pruning | 90.76±0.39 | 82.04±0.39 | 87.08±0.37 | larger drop than sink pruning on Cora |
| Link Pred · TEA-GLM | Baseline | 57.33 | 63.67 | 62.33 | original performance |
| Link Pred · TEA-GLM | Top-2 Sink Pruning | 52.67 | 60.33 | 60.67 | moderate drop |
| Link Pred · TEA-GLM | Non-sink Pruning | 54.04±3.22 | 59.20±2.35 | 61.42±2.62 | larger drop than sink pruning on Cora |
| Node Cls · LLaGA | Top-2 / All Sink to Front | 77.00 / 76.40 | 87.60 / 88.20 | 95.00 / 94.60 | minimal impact despite broken template order |
| Link Pred · LLaGA | Top-2 / All Sink to Front | 91.60 / 89.80 | 82.80 / 82.00 | 87.40 / 85.20 | minor drop only when moving all sinks |

### Key Findings
- **Pruning ordinary non-sink tokens hurts more than pruning top sinks**: On node classification, pruning LLaGA's top-2 sink tokens leaves performance nearly intact (PubMed even edges up from 94.60 to 95.00), whereas pruning two random non-sink tokens drops accuracy by 2.64, 7.92, and 5.44 points on Arxiv, Cora, and PubMed. For TEA-GLM on Arxiv, top-2 sink pruning preserves 56.67 while non-sink pruning drops accuracy by 12.27 points.
- **Graph-token sparsity drives sink attention in LLaGA**: Across Arxiv, Cora, and PubMed, attention to the top-2 sink (`[PAD]`) tokens decreases monotonically as the proportion of non-padded graph tokens rises, showing that padding slots absorb excess attention when real neighborhood content is scarce.
- **Divergent post-pruning recovery reveals architectural causes**: After removing all detected sinks, LLaGA spawns replacement sink activations spread across the sequence, whereas TEA-GLM's activation magnitudes diminish and rarely re-trigger the sink threshold—distinguishing sequence-level compensation from localized projector artifacts.
- **Weak zero-shot graph reliance in TEA-GLM**: On Cora (13.33 baseline) and PubMed (83.67 baseline), even pruning non-sink tokens barely alters TEA-GLM predictions, aligning with the logit lens finding that sink states mainly emit low-confidence generic tokens like `paper`.

## Highlights & Insights
- **Separating activation spikes from attention dominance**: Rather than assuming attention sinks transfer directly to graphs, the authors define graph sinks via RMSNorm outlier dimensions first and independently audit attention, cleanly exposing that extreme activation saliency does not imply routing dominance.
- **Uncovering graph-induced sink dimensions and `[PAD]` hijacking**: Discovering that dimension 1512 emerges consistently across two distinct GLM architectures—and that LLaGA's loudest tokens are always `[PAD]` rather than the center node—pinpoints concrete flaws in fixed-tree padding and cross-modal projection.
- **Reusable four-stage audit blueprint**: Combining outlier detection, attention profiling, controlled causal interventions, and logit lens decoding forms a portable diagnostic toolkit applicable to other non-text modality adapters (e.g., time-series, molecular, tabular, or point-cloud LLMs) where apparent alignment may mask low semantic utilization.

## Limitations & Future Work
- **Narrow backbone and architectural coverage**: Main experiments center on Vicuna-7B (LLaMA-family) instantiations of LLaGA and TEA-GLM; while InstructGLM is checked for activation and position bias in the appendix, other LLM families (e.g., Qwen, Mistral) and deeply fused graph-text architectures remain untested.
- **Citation-only benchmarks and diagnostic scope**: All evaluations use homophilous citation graphs (Cora, Arxiv, PubMed), leaving open whether logit lens patterns generalize to molecular, heterogeneous, or knowledge graphs; moreover, the paper stops at diagnosis without proposing or evaluating concrete architectural remedies.
- **Concrete next steps**: Template-based GLMs like LLaGA could adopt variable-length graph blocks or explicit attention masking on `[PAD]` tokens to prevent padding sinks, while projector-based GLMs like TEA-GLM could incorporate topology-aware supervision and outlier regularization during alignment so early slots carry structural rather than generic domain signals.

## Related Work & Insights
- **vs LLaGA / TEA-GLM**: LLaGA encodes local neighborhoods via fixed-position tree templates and TEA-GLM compresses GNN embeddings into learnable soft graph tokens; this paper introduces no new GLM, instead auditing both paradigms under a unified mechanistic lens to reveal that neither automatically produces topology-aware internal representations.
- **vs Text & Multimodal Attention Sink Studies (Sun et al. 2024/2026, Kang et al. 2025, Luo et al. 2025)**: Prior work showed that massive activations and attention sinks often co-occur without strict coupling in text and vision-language models, and explored sink repositioning as a mitigation; this work extends the inquiry to non-Euclidean graph tokens, showing that graph sinks neither dominate query attention nor respond meaningfully to repositioning, cautioning against importing text/vision sink assumptions wholesale.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic mechanistic audit of graph sink behavior in GLMs, cleanly demonstrating the decoupling of activation saliency from structural utility.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers two representative GLM families, two tasks, three datasets, multiple causal interventions, and logit lens decoding, though restricted to citation graphs and Vicuna backbones.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, well-structured narrative moving logically from activation detection through attention, interventions, and latent decoding.
- Value: ⭐⭐⭐⭐☆ Exposes concrete blind spots in graph-token construction, padding, and alignment while offering a practical diagnostic framework for future GLM design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Learning Concept Bottleneck Models from Mechanistic Explanations](../../ICLR2026/graph_learning/learning_concept_bottleneck_models_from_mechanistic_explanations.md)
- [\[ICML 2026\] When Do Graph Foundation Models Transfer? A Data-Centric Theory](../../ICML2026/graph_learning/when_do_graph_foundation_models_transfer_a_data-centric_theory.md)
- [\[CVPR 2026\] Mario: Multimodal Graph Reasoning with Large Language Models](../../CVPR2026/graph_learning/mario_multimodal_graph_reasoning_with_large_language_models.md)
- [\[ICML 2025\] Graph Attention is Not Always Beneficial: A Theoretical Analysis of Graph Attention Mechanisms via Contextual Stochastic Block Models](../../ICML2025/graph_learning/graph_attention_is_not_always_beneficial_a_theoretical_analysis_of_graph_attenti.md)
- [\[ICLR 2027\] GraphVec: Cross-Domain Graph Vectorization for Graph-Level Representation Learning](graphvec_cross-domain_graph_vectorization_for_graph-level_representation_learnin.md)

</div>

<!-- RELATED:END -->

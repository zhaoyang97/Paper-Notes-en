---
title: >-
  [Paper Note] LLM as GNN: Graph Vocabulary Learning for Text-Attributed Graph Foundation Models
description: >-
  [EMNLP 2026][Graph Learning][text-attributed graphs] PromptGFM replaces traditional decoupled embedding-based GNN-LLM architectures by replicating the complete GNN workflow—neighbor sampling, aggregate-update, and contrastive optimization—entirely within the text space via structured prompting, and establishes an OOV-free language-based graph vocabulary paired with prefix tree constrained decoding for versatile cross-graph and cross-task foundation modeling.
tags:
  - "EMNLP 2026"
  - "Graph Learning"
  - "text-attributed graphs"
  - "graph foundation models"
  - "prompt-based GNN"
  - "graph vocabulary learning"
  - "prefix tree constrained decoding"
content_hash: 93be0c9ec5b10eaf
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/graph_learning/llm_as_gnn_graph_vocabulary_learning_for_text_attributed_graph_foundation_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/graph_learning/llm_as_gnn_graph_vocabulary_learning_for_text_attributed_graph_foundation_models/) for clean math rendering, diagrams, and cross-venue search.

# LLM as GNN: Graph Vocabulary Learning for Text-Attributed Graph Foundation Models

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.929/)  
**Code**: [https://github.com/agiresearch/PromptGFM](https://github.com/agiresearch/PromptGFM)  
**Area**: Graph Learning  
**Keywords**: text-attributed graphs, graph foundation models, prompt-based GNN, graph vocabulary learning, prefix tree constrained decoding  
**Web**: [https://en.papernotes.org/EMNLP2026/graph_learning/llm_as_gnn_graph_vocabulary_learning_for_text_attributed_graph_foundation_models/](https://en.papernotes.org/EMNLP2026/graph_learning/llm_as_gnn_graph_vocabulary_learning_for_text_attributed_graph_foundation_models/)  

## TL;DR
PromptGFM replaces traditional decoupled embedding-based GNN-LLM architectures by replicating the complete GNN workflow—neighbor sampling, aggregate-update, and contrastive optimization—entirely within the text space via structured prompting, and establishes an OOV-free language-based graph vocabulary paired with prefix tree constrained decoding for versatile cross-graph and cross-task foundation modeling.

## Background & Motivation
Text-Attributed Graphs (TAGs), including academic citation networks, e-commerce co-purchase/co-view systems, and biomedical relationship graphs, inherently integrate complex topological dependencies with rich node-level text descriptions. To construct generalizable Graph Foundation Models (GFMs) capable of transferring across disparate graphs and tasks, recent approaches have predominantly explored two decoupled GNN-LLM integration paradigms: "GNN for LLM", where GNNs act as structural encoders producing soft prompt embeddings for LLMs, and "LLM for GNN", where LLMs extract textual features or generate pseudo-labels to supervise downstream GNN training. However, both paradigms rely on loose, two-stage alignment in latent embedding spaces, which restricts mutual synergy and fails to achieve seamless graph-text alignment.

A more severe structural bottleneck stems from the conventional practice of treating graph nodes as out-of-vocabulary (OOV) virtual tokens. Because node IDs are strictly graph-specific, assigning specialized ID embeddings leads to uncontrollable vocabulary explosion. Furthermore, these graph-specific ID embeddings and the LLM's native language token embeddings reside in entirely disparate latent spaces, inducing severe semantic misalignment during autoregressive generation. Consequently, prior models struggle with zero-shot transfer across distinct domains and datasets, and when applied to generative tasks like link prediction, they frequently hallucinate non-existent node identifiers.

To overcome these fundamental limitations, this work shifts graph-text alignment entirely into the native natural language space. Since human language inherently possesses compositional expressiveness, universal interpretability, and cross-domain transferability, an LLM can directly execute the fine-grained message-passing mechanisms of a GNN over pure text. **Core idea: operate the LLM as a GNN (LLM as GNN) within the text space through layered prompting of neighbor sampling, aggregation-update, and contrastive optimization, distilling node representations into a universal language-based graph vocabulary for multi-instruction fine-tuning and hallucination-free prefix tree decoding.**

## Method

### Overall Architecture
PromptGFM consists of two interconnected modules: the **Graph Understanding Module** and the **Graph Inference Module**. In the understanding stage, given an arbitrary TAG, the prompt-based GNN prompts an LLM layer by layer to emulate traditional message passing, condensing verbose raw text attributes into concise, structure-aware textual descriptions. In the inference stage, the resulting representations are converted into language-based IDs to establish a universal graph vocabulary, and diverse graph tasks are unified into pure-language instructions for multi-task LLM fine-tuning, with prefix tree search enforcing valid constrained decoding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Text-Attributed Graph<br/>(Node text attributes + Edge topology)"] --> B["1. Prompt-Based GNN: Layered Message Passing in Text Space"]
    B --> C["2. Language-Based Graph Vocabulary: OOV-Free Sequence IDs"]
    C --> D["3. Multi-Instruction Fine-Tuning: Unified Text-to-Text Graph Tasks"]
    D --> E["4. Constrained Decoding: Prefix Tree Search for Hallucination Suppression"]
    E --> F["Output: Node Classification Labels / Target Node IDs"]
```

### Key Designs

**1. Prompt-Based GNN: Layered Message Passing in Text Space**
Conventional GNNs rely on numeric matrix operations across continuous vector spaces, whereas previous LLM-as-GNN methods merely append textual neighbors heuristically without iterative layer-wise message passing. PromptGFM explicitly replicates the three core phases of a standard GNN layer—sampling, aggregation-update, and optimization—in text space:
First, raw text attributes are initialized into concise summaries $X_i^{(0)}$. At the $l$-th layer, neighbor sampling yields a subset $\mathcal{N}_i^{(l)}$. Then, a structured prompt instructs the LLM to aggregate neighbor semantics and update the target node representation:
$$X_i^{(l)} \leftarrow \text{Prompt}_{\text{agg-update}}(\{X_j^{(l-1)} \mid v_j \in \mathcal{N}_i^{(l)}\}, X_i^{(l-1)})$$
To emulate unsupervised contrastive graph learning without computing explicit embedding loss, natural language instructions are embedded into the prompt (e.g., "Note connected nodes should share similar semantics and vice versa"). Stacking $L$ layers iteratively distills initial verbose text (approx. 400 tokens) into compact, high-density representations $T_i = X_i^{(L)}$ (approx. 8–10 tokens) that preserve higher-order topological dependencies.

**2. Language-Based Graph Vocabulary: OOV-Free Sequence IDs**
To eliminate the OOV token explosion and cross-domain vocabulary mismatch inherent in prior GFMs, PromptGFM establishes a universal graph vocabulary grounded exclusively in the LLM's native language dictionary. Because the final textual representation $T_i$ encapsulates essential semantic attributes and multi-hop topological context, it is directly tokenized into a finite sequence of standard natural language tokens:
$$F : V \to \mathcal{T}, \quad T_i = [t_1^i, t_2^i, \dots, t_{m_i}^i], \quad t_k^i \in \mathcal{X}$$
where $\mathcal{X}$ denotes the vocabulary of natural language tokens. Since each node ID is composed entirely of native tokens, it shares the exact semantic space of the pre-trained LLM. This design guarantees full coverage across arbitrary datasets without retraining embedding matrices, ensuring out-of-the-box cross-graph transferability and scalability to unseen nodes.

**3. Multi-Instruction Fine-Tuning: Unified Text-to-Text Graph Tasks**
To unify heterogeneous graph learning tasks under a shared foundation model, node classification (NC) and link prediction (LP) are reformulated into a coherent text-to-text generative paradigm. Task-oriented instruction templates integrate the target node's language-based ID along with its one-hop and two-hop neighbor IDs:
$$\mathcal{T}_{\text{inst}} \leftarrow \text{Prompt}_{\text{template}}(\mathcal{T}, G)$$
The LLM backbone (e.g., Flan-T5 or Llama3-8B) is fine-tuned via standard autoregressive sequence loss:
$$\mathcal{L} = -\sum_{s=1}^{|Y|} \log \Pr(y_s \mid \mathcal{T}_{\text{inst}}, Y_{<s})$$
This readable instruction interface also enables effortless co-training with auxiliary self-supervised graph tasks, such as Node Discrimination (ND) and Link Discrimination (LD), substantially boosting structural generalization.

**4. Constrained Decoding: Prefix Tree Search for Hallucination Suppression**
In generative graph tasks such as generative link prediction, unconstrained LLM generation often outputs hallucinated tokens that do not correspond to any valid graph entity. PromptGFM exploits the discrete, tokenized nature of its language-based IDs by constructing a prefix tree (Trie) over the valid IDs of all candidate nodes. During autoregressive decoding, token selection at each step is strictly restricted to valid branching paths in the prefix tree. This limits the overall search complexity to $\mathcal{O}(|V| \times \bar{m})$, where $\bar{m}$ is the average ID length, guaranteeing $100\%$ valid node generation while maintaining linear scalability.

### A Worked Example
Tracing the paper *Evaluating Neural Network Predictors by Bootstrapping* from the Cora citation network:
1. **Round 0 (Initialization)**: The multi-hundred-word raw abstract is summarized into an initial text focusing on evaluating neural network predictors for NYSE financial time-series forecasting via bootstrap methods.
2. **Round 1 (Layer 1 Update)**: The model samples its 1-hop citation neighbors (including *A comparison of some error estimates for neural network models*). The aggregation prompt instructs the LLM to blend the neighbor context, producing an updated description highlighting error estimation and data clearing.
3. **Round 2 (Layer 2 Update)**: Aggregating 2-hop neighbors injects theoretical concepts of local error bars in nonlinear regression, further compressing the core semantics.
4. **Round 3 (Final Language ID)**: The representation condenses into an 8-token high-density language ID: `"Bootstrap method refines neural forecasts, integrates error bars, enhances accuracy."`
5. **Downstream Inference**: In a generative link prediction prompt, this ID serves as the central entity. The prefix tree decoder evaluates candidates step by step, strictly decoding only valid candidate papers from the citation corpus.

## Key Experimental Results

### Main Results
PromptGFM was evaluated on node classification (NC) across seven benchmark datasets spanning Computer Science (Cora, Citeseer, PubMed, Ogbn-arxiv, WikiCS) and E-commerce co-purchase graphs (Amazon History, Amazon Photo), outperforming GNN, LM, and hybrid baselines.

| Method | Cora | Citeseer | PubMed | Ogbn-arxiv | History | Photo | WikiCS |
|---|---|---|---|---|---|---|---|
| GCN | 82.47 | 76.11 | 77.36 | 66.15 | 81.93 | 78.58 | 76.33 |
| GAT | 82.92 | 77.30 | 74.36 | 65.29 | 82.85 | 82.38 | 78.21 |
| GraphSAGE | 83.69 | 73.17 | 83.22 | 68.78 | 82.12 | 80.06 | 79.56 |
| RevGNN | 86.90 | 77.34 | 82.16 | 70.43 | 83.04 | 83.24 | 81.22 |
| LLaGA | 81.25 | 68.80 | 86.54 | 76.05 | 82.55 | 85.34 | 80.74 |
| ENGINE | 91.48 | 78.46 | 90.24 | 76.02 | 82.46 | 83.75 | 81.56 |
| GraphText | 88.23 | 76.64 | 85.19 | 76.80 | 81.47 | 82.26 | 81.49 |
| **PromptGFM (Flan-T5)** | 91.72 | 84.49 | 92.83 | 80.58 | 82.33 | 85.41 | 81.49 |
| **PromptGFM (Llama3-8B)** | **92.42** | **85.32** | **94.65** | **83.78** | **86.72** | **86.61** | **84.66** |
| *p-value* (vs strongest baseline) | 4e-3 | 2.73e-8 | 3.21e-7 | 4.48e-10 | 2.64e-6 | 3.62e-2 | 9.93e-4 |

For link prediction (LP), PromptGFM demonstrates clear superiority in both discriminative accuracy and generative hit ratio (HR@1):

| Task & Metric | Method | Cora | Citeseer | PubMed |
|---|---|---|---|---|
| **Discriminative LP (Acc %)** | GraphSAGE | 85.31 | 87.15 | 83.22 |
| | GraphPrompter | 90.10 | 91.67 | 80.49 |
| | **PromptGFM (Llama3-8B)** | **91.68** | **93.46** | **88.12** |
| **Generative LP (HR@1 %)** | GraphSAGE | 6.59 | 8.73 | 0.45 |
| | InstructGLM | 6.65 | 7.13 | 0.58 |
| | KGT5-context | 8.03 | 8.41 | 1.17 |
| | **PromptGFM** | **8.21** | **8.90** | **1.21** |

### Ablation Study
The essential roles of the Graph Understanding and Graph Inference modules were isolated on Cora, Citeseer, and PubMed:

| Config | Description | Cora | Citeseer | PubMed |
|---|---|---|---|---|
| **PromptGFM (Full Model)** | Prompt-based GNN + Multi-instruction FT | **91.72** | **84.49** | **90.16** |
| **w/o understanding** | Replaces GNN ID with central-node summary ID | 78.17 (-13.55) | 71.84 (-12.65) | 74.68 (-15.48) |
| **w/o inference** | Uses GNN IDs in zero-shot prompting without fine-tuning | 49.72 (-42.00) | 44.26 (-40.23) | 41.64 (-48.52) |
| **w/o both** | Directly prompts LLM with raw text attributes | 18.54 (-73.18) | 12.16 (-72.33) | 27.64 (-62.52) |

The Controlled Neighbor Study further confirmed that real graph connectivity is irreplaceable:
- **True neighbors**: Cora 91.72% / Citeseer 84.49% Acc.
- **Central text only**: Cora drops to 78.17% / Citeseer to 74.68%, proving the critical role of neighborhood structure.
- **Semantic non-neighbors**: S-BERT closest unconnected nodes yield 82.54% on Cora and 75.24% on Citeseer, showing that text similarity cannot substitute for genuine topology.
- **Degree-preserving rewired**: Random rewiring collapses performance to 61.13% on Cora and 62.48% on Citeseer (below central-text alone), indicating that corrupted structural priors severely confuse LLM reasoning.

### Key Findings
- **Understanding and Inference are Strongly Complementary**: Removing multi-instruction fine-tuning precipitates a drop over 40%, indicating that general-purpose LLMs cannot tackle domain categorization out-of-the-box. Removing the prompt-based GNN leads to a 12%–15% drop, verifying that textual message passing successfully infuses structural context.
- **Robustness Against Over-smoothing**: As the prompt-based GNN depth increases from layer 1 to layer 3, the similarity margin between connected and disconnected node pairs expands from 0.135 to 0.274 on Cora, while disconnected pair similarity remains bounded around 0.03. This indicates that textual refinement avoids the feature collapse common in dense numeric GNNs.
- **In-Domain Scaling Enhances Transferability**: Pre-training on Ogbn-arxiv before zero-shot evaluation on Citeseer achieves 60.34% accuracy (vs. 51.63% from Cora pre-training and 27.64% zero-shot), demonstrating that pre-training on larger graphs substantially boosts transferable foundation representations.

## Highlights & Insights
- **Seamless Graph-to-Text Workflow Translation**: Replaces matrix-level convolutions and contrastive vector losses with natural language instructions, demonstrating that LLMs can emulate message passing natively without vector projection bottlenecks.
- **Language-Based Universal IDs**: Resolves the ubiquitous OOV token explosion in graph foundation models by defining node identities as native token sequences, enabling genuine cross-graph and cross-task transferability.
- **Prefix Tree Constrained Decoding**: Effectively eliminates generative hallucinations on graph reasoning tasks with an efficient $\mathcal{O}(|V| \times \bar{m})$ search space constraint.

## Limitations & Future Work
- **Reliance on Closed-Source LLMs for Understanding**: The initial graph understanding stage utilizes GPT-4o mini, incurring one-time API costs. Exploring open-source local LLMs for offline distillation remains an important next step.
- **Context Constraints on Ultra-Dense Nodes**: High-degree nodes ($>300$ connections) risk exceeding input token limits. Incorporating hierarchical neighborhood summarization could enhance scaling on dense networks.
- **Early Stage Dynamic Graph Adaptation**: While localized incremental update rules demonstrate promising results on dynamic benchmarks, continuous streaming graph adaptation with real-time latency warrants further investigation.

## Related Work & Insights
- **vs. LLaGA & GraphPrompter**: LLaGA and GraphPrompter project numeric GNN embeddings into the LLM token space via soft prompts or linear projectors, which suffer from cross-modal misalignment and OOV token explosion. PromptGFM operates entirely within the native text domain.
- **vs. GFT (Graph Foundation Model with Tree Vocabulary)**: GFT builds discrete tree vocabularies from computation graphs, which lack semantic portability across domains. PromptGFM leverages natural language as a universally compatible lexicon.
- **vs. GraphText**: GraphText reasons over syntax trees in text space without explicit multi-layer message aggregation. PromptGFM faithfully reproduces multi-hop GNN message passing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering paradigm that replicates the complete GNN workflow within pure text space and establishes an OOV-free language-based graph vocabulary.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across seven TAG benchmarks, covering cross-domain/cross-task transfer, ablation studies, controlled neighbor comparisons, and Trie decoding analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual structure, clear alignment between mathematical GNN formulation and prompt design, and insightful case study tracing.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational, highly generalizable blueprint for unifying graph neural networks and large language models without modality gaps.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] GDGB: A Benchmark for Generative Dynamic Text-Attributed Graph Learning](../../ICLR2026/graph_learning/gdgb_a_benchmark_for_generative_dynamic_text-attributed_graph_learning.md)
- [\[NeurIPS 2025\] SSTAG: Structure-Aware Self-Supervised Learning Method for Text-Attributed Graphs](../../NeurIPS2025/graph_learning/sstag_structure-aware_self-supervised_learning_method_for_text-attributed_graphs.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] MemDefrag: Latent Memory Defragmentation for Large Language Models
description: >-
  [LLM Efficiency] MemDefrag identifies inherent target memory density in middle transformer layers and introduces a training-free inference-time defragmentation and informativeness-guided proportional forgetting framework, effectively resolving positional distortion and retrieval noise in lifelong latent memory LLMs.
tags:
  - "LLM Efficiency"
content_hash: f66c1a9252ddd3e4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_efficiency/memdefrag_latent_memory_defragmentation_for_large_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_efficiency/memdefrag_latent_memory_defragmentation_for_large_language_models/) for clean math rendering, diagrams, and cross-venue search.

# MemDefrag: Latent Memory Defragmentation for Large Language Models

**Title**: MemDefrag: Latent Memory Defragmentation for Large Language Models<br>
**Authors**: Ruiyi Yan, Zhuoyuan Mao, Yiwen Guo<br>
**Affiliation**: Kyoto University, LIGHTSPEED, Independent Researcher<br>
**Paper**: https://aclanthology.org/2026.emnlp-main.1043/<br>
**Code**: [https://github.com/ryehr/MemDefrag](https://github.com/ryehr/MemDefrag)<br>
**Area**: LLM Efficiency<br>  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_efficiency/memdefrag_latent_memory_defragmentation_for_large_language_models/](https://en.papernotes.org/EMNLP2026/llm_efficiency/memdefrag_latent_memory_defragmentation_for_large_language_models/)  

## TL;DR
MemDefrag identifies inherent target memory density in middle transformer layers and introduces a training-free inference-time defragmentation and informativeness-guided proportional forgetting framework, effectively resolving positional distortion and retrieval noise in lifelong latent memory LLMs.

## Background & Motivation

Continually acquiring new knowledge while retaining previously learned information remains an open challenge for Large Language Models (LLMs). The long-term latent memory paradigm (e.g., MemoryLLM, M+, NextMem) stores historical knowledge fragments as per-layer hidden states, circumventing the quadratic re-encoding overhead of long text contexts. However, existing latent memory methods suffer from severe degradation under continuous updates due to two key issues:
1. **Positional Encoding Misalignment**: When new memory fragments are concatenated, the stored hidden vectors are assigned positional indices that diverge from their initial creation coordinates, causing severe attention distortion across cumulative updates;
2. **Absence of Tracing Mechanism**: Current architectures treat all historical memory states as a flat, undifferentiated prefix, lacking any ability to filter out semantic noise or selectively route attention to query-relevant fragments.

To address these challenges, the authors probe the layer-wise attention density across transformer layers and uncover an intrinsic property: **middle transformer layers (consistently within the $[L/3, L/2]$ layer band) concentrate the highest attention density on the target knowledge fragment, acting as an inherent tracing signal.**

Based on this insight, the paper introduces **MemDefrag**, a training-free and model-agnostic framework featuring:
- **Inference-Time Memory Defragmentation**: Leveraging a single tracer layer to rank memory fragments by attention density, reorder them to place target fragments close to the prompt (exploiting recency bias and mitigating positional distortion), and filter only the Top-$K$ relevant fragments;
- **Informativeness-Guided Proportional Forgetting**: When memory reaches a fixed capacity limit ($N_{\max}$), eviction quotas are proportionally allocated across fragments, and tokens with the lowest self-information (highest redundancy) are evicted across all layers simultaneously;
- **Broad Model Compatibility**: Completely training-free and plug-and-play, demonstrating strong empirical gains across various LLMs (Llama-3.1, Qwen2.5, Mistral, Gemma, Yi) ranging from 7B to 34B parameters.


## Method

### Overall Architecture

MemDefrag separates updates to persistent memory from inference on a single query. Prefilling new text with the base model produces per-layer hidden states. If storage exceeds the budget, **proportional forgetting** allocates a quota to each historical fragment and uses self-information to select the same deletion positions across layers. At query time, **attention-density tracing** measures each fragment’s relevance to the prompt, and **inference-time defragmentation** temporarily reorders the states so that the most relevant fragments sit nearest the prompt. Irrelevant fragments are excluded from this query, and generation leaves the persistent ordering unchanged.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    subgraph Formation["Memory Updates and Proportional Forgetting"]
        X["New Knowledge Fragment x_n"] -->|Base Model Prefill| M["Hidden States Fragment m_n"]
        M --> EvalLen{"Current Total Length N_{n-1} + |x_n| <= N_max ?"}
        EvalLen -- Yes --> Cat["Concatenate: θ_n = concat(θ_{n-1}, m_n)"]
        EvalLen -- No --> Alloc["Proportional Quota Allocation: N_{forget,i}"]
        Alloc --> Prune["Prune Low Self-Information Tokens: f_forget"]
        Prune --> CatPruned["Concatenate: θ_n = concat(θ'_{n-1}, m_n)"]
    end

    subgraph Defrag["Attention-Density Tracing and Inference-Time Defragmentation"]
        Prompt["Prompt p"] & Pool["Stored Latent Memory θ_n"] --> TracerPass["Tracer Layer l* Forward Pass"]
        TracerPass --> AttnDensity["Compute Attention Density ρ_{l*, i}"]
        AttnDensity --> Sort["Ascending Sort: π = argsort(ρ)"]
        Sort --> Reorder["Reorder Across All Layers"]
        Reorder --> Filter["Truncate & Filter Top-K Fragments θ_n^p"]
    end

    Cat --> Pool
    CatPruned --> Pool

    subgraph Inference["Generation"]
        Filter --> Context["Prefix Sequence [bos; θ_n^p; H^p]"]
        Context --> Gen["Standard Autoregressive Generation"]
    end
```


### Key Designs

**1. Attention-density tracing: score fragments with one middle layer**

Consider an LLM $M_{\theta, \phi}$ parameterized by static model weights $\phi = \{\phi_l\}_{l=1}^L$ and dynamic memory hidden states $\theta = \{\theta^l\}_{l=1}^L$. For an incoming textual knowledge fragment $x_n = [x_n^{(0)}, \dots, x_n^{(|x_n|)}]$, its memory fragment $m_n = \{m_n^l\}_{l=1}^L$ is formed by prefilling through the base model without memory:
$$m_n^l = \phi_l(h_n^{l-1}) \in \mathbb{R}^{|x_n| \times d}$$
Under vanilla latent memory, updates proceed via concatenation: $\theta_n = \text{concat}(\theta_{n-1}, m_n)$.

At inference time, given a prompt $p$, the input hidden states at layer $l$ are prepended with the memory prefix:
$$H^l = [\text{bos}^l; m_1^l; \dots; m_n^l; H_p^l] \in \mathbb{R}^{S \times d}, \quad S = 1 + N_n + |p|$$
Computing multi-head self-attention between prompt queries and the sequence, followed by head-averaging, yields attention matrix $\bar{A}^l \in \mathbb{R}^{|p| \times S}$. Extracting the last row gives the per-position attention scores emitted by the final prompt token $\bar{a}_t^l = \bar{A}_{|p|, t}^l$. The **attention density** of memory fragment $x_i$ at layer $l$ is defined as the mean score over its assigned position set $P_i$:
$$\rho_i^l = \frac{1}{L_i} \sum_{t \in P_i} \bar{a}_t^l, \quad i = 1, \dots, n$$

Diagnostic probing shows that at a specific middle tracer layer $l^*$ (e.g., layer 13 in Llama-3.1-8B-Instruct), both Pearson and Spearman correlation coefficients between $\rho_i^{l^*}$ and question-answering accuracy across 20 update steps exceed 0.95, establishing attention density as a highly reliable tracing signal.

**2. Inference-time defragmentation: place relevant fragments next to the prompt**

To remove irrelevant semantic interference and counter accumulated positional distortion, MemDefrag reorganizes the latent memory on-the-fly per prompt:
- **Attention Density Ranking**: At the designated tracer layer $l^*$, all $n$ memory fragments are sorted in ascending order of their density values:
  $$\pi = \text{argsort}(\rho_1^{l^*}, \dots, \rho_n^{l^*}), \quad \text{such that } \rho_{\pi(1)}^{l^*} \le \dots \le \rho_{\pi(n)}^{l^*}$$
- **Full-Layer Memory Reordering**: Every layer's hidden states are permuted according to $\pi$:
  $$\tilde{\theta}_n^l = [m_{\pi(1)}^l; m_{\pi(2)}^l; \dots; m_{\pi(n)}^l], \quad l = 1, \dots, L$$
  This permutation places the most relevant memory fragments closest to the incoming prompt, capitalizing on the recency bias of causal self-attention.
- **Top-$K$ Filtering**: The reordered memory is truncated to keep only the $K$ highest-density fragments:
  $$(\theta_n^p)^l = [m_{\pi(n-K+1)}^l; \dots; m_{\pi(n)}^l] \in \mathbb{R}^{N_K \times d}, \quad N_K = \sum_{k=n-K+1}^n L_{\pi(k)}$$
The temporary memory prefix $\theta_n^p$ is used for forward generation and discarded afterwards, preserving the original memory pool $\theta_n$ intact.

**3. Self-information-guided proportional forgetting: prune the same positions across layers**

When total retained length exceeds memory capacity $N_{\max}$, $N_{\text{forget}} = N_{n-1} + |x_n| - N_{\max}$ hidden states must be evicted. Rather than randomly dropping vectors across layers independently (as in MemoryLLM and M+), MemDefrag applies a coordinated cross-layer pruning strategy:
- **Proportional Quota Allocation**: The pruning quota allocated to fragment $x_i$ is proportional to its current length:
  $$N_{\text{forget}, i} = \left\lfloor N_{\text{forget}} \cdot \frac{L_i}{N_{n-1}} \right\rfloor$$
  Fractional remainders are distributed in descending order.
- **Self-Information Token Pruning**: For each token position $t$ within fragment $x_i$, its self-information is calculated using the base language model:
  $$I(x_i^{(t)}) = -\log p_\phi(x_i^{(t)} \mid x_i^{(<t)})$$
  Tokens with lower self-information carry high predictability and redundancy. The $N_{\text{forget}, i}$ tokens with the lowest self-information are identified:
  $$D_i = \arg\text{topk}_{t \in \{1, \dots, L_i\}} \left( -I(x_i^{(t)}), N_{\text{forget}, i} \right)$$
  and removed consistently across all transformer layers $l \in \{1, \dots, L\}$.

---

## Architectural Comparison

| Dimension | Vanilla Latent Memory | MemoryLLM / M+ | MemDefrag (This Work) |
|---|---|---|---|
| **Memory Evolution** | Unbounded concatenation | Fixed compression (512:256) + continual training | Prefill formation + proportional self-information pruning |
| **Positional Distortion** | Unmitigated; performance collapses | Alleviated via self-updatable prefix adaptation | Mitigated at inference by reordering and proximity placement |
| **Retrieval / Tracing** | Flat prefix; all memory attended | Full prefix + auxiliary trained retriever (M+) | Intrinsic single-layer tracing signal + Top-$K$ filter |
| **Forgetting Strategy** | None (GPU memory blows up) | Independent random vector drop across layers | Structured cross-layer eviction based on self-information |
| **Training Requirement** | None | Costly continuous pre-training / fine-tuning | **Completely Training-Free & Plug-and-Play** |

---

## Experimental Results

### 1. 50-Step Knowledge Retention Benchmarks

Evaluated on NaturalQA and SQuAD across 50 sequential update steps (evaluating the retention of target knowledge $x_1$ under a capacity bound of $N_{\max} = 12,800$ tokens, using Llama-3.1-8B-Instruct):

**QA Accuracy (%) across Sequential Memory Updates**:

| Dataset | Method / Variant | $n=10$ | $n=20$ | $n=30$ | $n=40$ | $n=50$ |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **NaturalQA** | Vanilla Latent Memory | 16.4 | 9.4 | 5.2 | 3.8 | 2.6 |
| | MemoryLLM (8B) | 23.4 | 18.2 | 18.4 | 18.0 | 17.4 |
| | M+ (8B) | 26.2 | 19.6 | 21.0 | 17.2 | 17.6 |
| | **MemDefrag (Top-1)** | 66.0 | 67.2 | **63.2** | **53.2** | **43.0** |
| | **MemDefrag (Top-2)** | **66.8** | **67.4** | 62.2 | 50.0 | 37.8 |
| | MemDefrag (Top-3) | 62.8 | 62.0 | 59.2 | 44.6 | 36.2 |
| | MemDefrag (Top-4) | 59.0 | 59.2 | 52.6 | 41.6 | 33.6 |
| **SQuAD** | Vanilla Latent Memory | 32.8 | 19.0 | 12.4 | 8.2 | 5.6 |
| | MemoryLLM (8B) | 29.0 | 24.2 | 20.2 | 19.0 | 15.4 |
| | M+ (8B) | 44.0 | 36.4 | 33.2 | 29.6 | 20.2 |
| | **MemDefrag (Top-1)** | 76.6 | 67.6 | 54.2 | 35.0 | 21.6 |
| | **MemDefrag (Top-2)** | **78.2** | **74.0** | **60.8** | 40.0 | **27.2** |
| | MemDefrag (Top-3) | 76.8 | 73.8 | 60.2 | **41.6** | 25.0 |
| | MemDefrag (Top-4) | 72.0 | 73.0 | 59.2 | 37.2 | 23.2 |

*Note: Zero-memory borderline accuracy is 14.6% on NaturalQA and 7.4% on SQuAD. Vanilla memory degrades below the zero-memory borderline by step 20 due to accumulated positional distortion.*

### 2. LongBench Long-Context QA Evaluation

Evaluated across six challenging datasets from LongBench (context lengths up to 16,384 tokens):

| Dataset | Model / Method | String Match (%) | F1 Score | ROUGE-L | BERTScore |
|---|---|:---:|:---:|:---:|:---:|
| **2WikiMultihopQA** | MemoryLLM | 35.00 | 9.21 | 10.13 | 82.32 |
| | M+ | 35.60 | 9.41 | 9.79 | 81.81 |
| | **MemDefrag (Top-2)** | **36.00** | **9.51** | 9.53 | **83.82** |
| **HotpotQA** | MemoryLLM | 37.50 | 8.10 | 8.23 | 83.15 |
| | M+ | 38.00 | 8.56 | 8.34 | 82.84 |
| | **MemDefrag (Top-2)** | **39.00** | **8.88** | **8.43** | **84.22** |
| **MuSiQue** | MemoryLLM | 16.00 | 5.08 | 5.16 | 81.38 |
| | M+ | 19.50 | 6.03 | **5.84** | 81.37 |
| | **MemDefrag (Top-2)** | **20.00** | **6.16** | 5.65 | **83.49** |
| **MultiFieldQA-en** | MemoryLLM | 3.33 | 14.76 | 14.83 | **85.92** |
| | M+ | **6.00** | 14.11 | 14.41 | 85.06 |
| | **MemDefrag (Top-2)** | **6.00** | **15.74** | **15.51** | 85.37 |
| **NarrativeQA** | MemoryLLM | 9.84 | 3.37 | 3.79 | 81.27 |
| | M+ | 4.92 | 3.07 | 3.63 | 81.60 |
| | **MemDefrag (Top-2)** | **11.48** | **7.81** | **7.77** | **82.69** |
| **Qasper** | MemoryLLM | 17.77 | 8.58 | 8.14 | 81.81 |
| | M+ | 17.26 | 8.34 | 8.34 | 81.36 |
| | **MemDefrag (Top-2)** | **18.27** | **9.29** | **8.66** | **82.36** |

MemDefrag outperforms MemoryLLM and M+ in 20 out of 24 metric comparisons without requiring any task-specific fine-tuning.

### 3. Efficiency and Peak GPU Memory Footprint

- **Latency Analysis (50-Step Full Evaluation Group)**:
    - NaturalQA runtime: Vanilla (59.30s) < MemoryLLM (64.19s) < **MemDefrag Top-1 (75.07s) < Top-2 (76.49s)** < M+ (87.24s) < MemDefrag Top-all (103.67s).
    - MemDefrag with $K \in \{1, 2, 3, 4\}$ is faster than M+ while delivering substantial accuracy gains.
- **Peak Memory Consumption (Llama-3.1-8B at $N_{\max} = 12,800$)**:
    - Base resident cost (model weights + stored latent memory): 18.11 GB
    - Vanilla inference: 23.03 GB (transient working buffer: 4.92 GB)
    - **MemDefrag (Top-2)**: **19.73 GB** (transient working buffer: only 1.62 GB, reducing peak GPU usage by **3.30 GB / 14%** compared to Vanilla, lower than M+'s 20.7 GB).

### 4. Universality across Backbones (7B to 34B)

The middle-layer tracing capability consistently emerges within $[L/3, L/2]$:
- **Llama-3.1-8B-Instruct** (32 layers): Best tracer layer is **Layer 13** (Top-2 tracing accuracy 94.7%);
- **Qwen2.5-7B-Instruct** (28 layers): Best tracer layer is **Layer 14** (Top-2 tracing accuracy 95.2%);
- **Mistral-7B-Instruct-v0.3** (32 layers): Best tracer layer is **Layer 15** (Top-2 tracing accuracy 96.6%);
- **Gemma-2-9b-it** (42 layers): Best tracer layer is **Layer 15** (Top-2 tracing accuracy 99.3%).
- **Scalability to 24B–34B Backbones**: On NaturalQA at step 50, Top-1 achieves **35.0% on Qwen2.5-32B**, **49.2% on Mistral-Small-24B**, **43.4% on Gemma-2-27B**, and **35.2% on Yi-1.5-34B**, while Vanilla latent memory drops to near-zero (0.2%–4.4%).

---

## Limitations

1. **Static Top-$K$ Filtering**: The framework currently employs a fixed candidate count $K$ (typically $K=1$ or $2$). While concentrating attention density on very few fragments is overwhelmingly optimal for most models, long-term drifts in certain architectures (e.g., Gemma-2-9b after 20 steps) could benefit from an adaptive selection of $K$ based on attention-density distribution entropy.
2. **Two-Pass Latent Forward Overhead**: Computing the tracing signal requires a preliminary forward pass up to layer $l^*$ over the entire stored memory pool, introducing a mild latency overhead (15%–20%) before the truncated generation pass begins.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] IR3DE: A Linear Router for Large Language Models](../../ICML2026/llm_efficiency/ir3de_a_linear_router_for_large_language_models.md)
- [\[ACL 2026\] Lizard: An Efficient Linearization Framework for Large Language Models](../../ACL2026/llm_efficiency/lizard_an_efficient_linearization_framework_for_large_language_models.md)

</div>

<!-- RELATED:END -->

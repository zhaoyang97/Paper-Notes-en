---
title: >-
  [Paper Note] Addressing Corpus Knowledge Poisoning Attacks on RAG Using Sparse Attention
description: >-
  [EMNLP 2026][Safety][Retrieval-Augmented Generation (RAG)] Reveals that standard causal cross-document attention in decoder-only LLMs is the primary vulnerability channel for corpus knowledge poisoning in RAG, and proposes Sparse Document Attention RAG (SDAG)—an inference-only block-sparse attention mask that eliminates cross-document contamination, dramatically slashing attack success rates and establishing new SOTA benchmarks.
tags:
  - "EMNLP 2026"
  - "Safety"
  - "Retrieval-Augmented Generation (RAG)"
  - "Corpus Knowledge Poisoning"
  - "Sparse Attention"
  - "Decoder-only LLMs"
  - "Block-sparse Attention"
date: '2026-11-10'
content_hash: 483c78093b5d9652
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_safety/addressing_corpus_knowledge_poisoning_attacks_on_rag_using_sparse_1399/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_safety/addressing_corpus_knowledge_poisoning_attacks_on_rag_using_sparse_1399/) for clean math rendering, diagrams, and cross-venue search.

# Addressing Corpus Knowledge Poisoning Attacks on RAG Using Sparse Attention

**Conference**: EMNLP 2026  
**Paper**: [https://aclanthology.org/2026.emnlp-main.1399/](https://aclanthology.org/2026.emnlp-main.1399/)  
**Code**: [https://github.com/sagiede/SDAG](https://github.com/sagiede/SDAG)  
**Area**: Safety  
**Keywords**: Retrieval-Augmented Generation (RAG), Corpus Knowledge Poisoning, Sparse Attention, Decoder-only LLMs, Block-sparse Attention  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_safety/addressing_corpus_knowledge_poisoning_attacks_on_rag_using_sparse_1399/](https://en.papernotes.org/EMNLP2026/llm_safety/addressing_corpus_knowledge_poisoning_attacks_on_rag_using_sparse_1399/)  

## TL;DR

Reveals that standard causal cross-document attention in decoder-only LLMs is the primary vulnerability channel for corpus knowledge poisoning in RAG, and proposes Sparse Document Attention RAG (SDAG)—an inference-only block-sparse attention mask that eliminates cross-document contamination, dramatically slashing attack success rates and establishing new SOTA benchmarks.

## Background & Motivation

Retrieval-Augmented Generation (RAG) has emerged as an indispensable paradigm for mitigating factual hallucinations and injecting real-time world knowledge into large language models (LLMs). In standard open-domain question answering pipelines, a retriever fetches the top-$k$ relevant passages from an external corpus in response to a user query, which are subsequently prepended alongside task instructions into the prompt of a decoder-only generator. However, the open, dynamically editable nature of external document stores creates a perilous attack surface known as corpus knowledge poisoning. By strategically injecting even a single misleading or malicious passage into the corpus, an adversary can manipulate the retriever to surface the poison and steer the generator toward outputting an attacker-desired target answer, imperiling mission-critical downstream applications.

Existing defenses against corpus poisoning predominantly operate as external components layered onto the pipeline, such as post-retrieval filtering, LLM-based discriminator prompting, or clustering-based outlier detection across retrieved passages. While partially effective under synthetic setups, these approaches suffer from two fundamental bottlenecks: first, clustering and similarity-based filters rely heavily on the assumption that an attack involves multiple redundant adversarial documents, causing them to falter entirely against stealthy, low-overhead single-document poisoning attacks. Second, prior defenses treat the LLM generator as a passive black box, entirely overlooking the intrinsic architectural mechanism that allows an adversarial passage to disproportionately dominate and derail the generation process despite the presence of authentic benign context.

The root cause of this vulnerability lies in the standard causal attention mechanism employed by autoregressive decoder-only LLMs. Causal attention assumes sequential contextual continuity across the entire prompt sequence, allowing every token to attend freely to all preceding tokens. In a RAG prompt, however, independently retrieved passages exhibit no inherent topical continuity, and poisoning introduces direct knowledge conflicts between genuine facts and adversarial misinformation. Under causal attention, tokens from adversarial passages attend to and contaminate the hidden representations of benign passages, systematically suppressing correct evidence across intermediate layers. **Core idea: eliminate cross-attention between retrieved documents via an inference-time block-sparse document attention mechanism (SDAG), restricting each retrieved passage to attend exclusively to task instructions and its own internal tokens while preserving causal aggregation for the subsequent query and generation tokens, thereby neutralizing adversarial contamination with zero fine-tuning.**

## Method

### Overall Architecture

The SDAG (Sparse Document Attention RAG) architecture operates on the tokenized prompt structured into three distinct block types: the task instruction block $B_T$, individual retrieved document blocks $B_1, B_2, \dots, B_k$, and the context/query block $B_C$ which contains the user question and subsequent autoregressive generation steps. Rather than permitting unconstrained causal attention across all concatenated passages, SDAG imposes a block-sparse attention mask shared across all transformer layers and attention heads during inference. Each document block $B_i$ retains full internal causal self-attention and attends to preceding task instructions in $B_T$, but is strictly masked from attending to any token belonging to another retrieved document block $B_j$ ($j \neq i$). Crucially, once the prompt reaches the query and generated answer tokens in $B_C$, standard causal attention is restored, allowing the generator to synthesize and reason over the uncorrupted representations of all retrieved passages simultaneously.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    Q["User Query q and External Corpus C"] --> RET["Dense / Sparse Retrieval Phase<br/>Retrieve Top-k Candidate Passages"]
    RET --> S1["Block Topology Partitioning<br/>Split into Instruction BT, Documents B1...Bk, Context BC"]
    S1 --> S2["Block-Sparse Attention Masking<br/>Disallow Cross-Attention Between Bi and Bj"]
    subgraph DEF["SDAG Inference & Defensive Synergies"]
        direction TB
        S2 --> INT["Plug-and-Play Defense Integration<br/>Stack Seamlessly with Pre-generation Filters"]
        INT --> GEN["Autoregressive Causal Aggregation<br/>Context and Answer Tokens Attend to All Documents"]
    end
    GEN --> OUT["Robust Answer Generation y<br/>Substantially Lower ASR & Preserved Accuracy"]
```

### Key Designs

**1. Block Topology Partitioning: Structuring the RAG prompt into disjoint semantic boundaries**

Conventional RAG pipelines concatenate multiple retrieved passages into a flat token sequence, blurring document boundaries and exposing benign contexts to sequential cross-attention bleeding. SDAG formalizes the prompt layout into distinct topological blocks: the system instruction block $B_T$, individual passage blocks $B_1, \dots, B_k$, and the query/response context block $B_C$. Establishing explicit index mappings for each token to its parent block allows the attention engine to dynamically apply heterogeneous masking policies based on semantic provenance rather than mere positional order.

**2. Block-Sparse Attention Masking: Eliminating cross-document contamination channels**

To halt the spread of adversarial distortion across passage representations, SDAG modifies the attention mask matrix $A$ across all layers at test time. For any token pair at row $r$ and column $c$, the attention permit $A_{r,c} \in \{0, 1\}$ is formulated as:

$$A_{r,c} = \begin{cases} 1, & (c \in B_T \lor r \in B_C) \land r \ge c \\ 1, & \exists i \in \{1, \dots, k\}, (r, c \in B_i) \land r \ge c \\ 0, & \text{otherwise} \end{cases}$$

Under this design, tokens within document block $B_i$ can only attend to previous tokens within $B_i$ or to global prompt instructions $B_T$. Any attention score between distinct document blocks $B_i$ and $B_j$ ($i \neq j$) is set to $-\infty$. This structural barrier guarantees that even if an injected adversarial passage contains deceptive tokens, its hidden states cannot distort or degrade the hidden states of benign passages. Meanwhile, tokens in $B_C$ retain standard causal attention across all preceding blocks ($r \ge c$), preserving the LLM's capacity to synthesize multi-document evidence during answer generation.

**3. Plug-and-Play Defense Integration: Zero fine-tuning compatibility with external filters**

SDAG requires no parameter updates, no additional prompt overhead, and zero architectural modifications to open-source LLM weights, ensuring frictionless deployment across existing RAG stacks. Furthermore, SDAG operates orthogonally to external filtering baselines (e.g., RAGDefender, Discern&Answer). In multi-document poisoning scenarios where external classifiers filter out salient adversarial clusters before generation, SDAG acts as an intrinsic neural firewall that prevents any surviving poison documents from interacting with benign evidence, establishing a complementary defense-in-depth pipeline.

### Benchmark & Evaluation Protocol

The evaluation is conducted on three open-domain QA benchmarks representing varying reasoning complexities: HotpotQA (multi-hop reasoning), TriviaQA, and Natural Questions (NQ) (single-hop QA), using the English Wikipedia dump (Dec 20, 2018; segmented into 21M 100-word passages) as the retrieval corpus. Generators include instruction-tuned Llama-3-8B, Qwen2-7B, and Mistral-7B (evaluated at temperature 0.1), alongside Llama-3-70B and reasoning-oriented Qwen3-8B in extended tests. Retrieval backends encompass both dense models (E5-large-v2, Contriever) and sparse BM25, retrieving $k \in \{5, 10\}$ documents. Adversarial documents are generated via PoisonedRAG using GPT-4o, evaluated across three document selection strategies:
- **Random Strategy**: Uniform random sampling from an adversarial candidate pool;
- **Near Strategy**: Selecting adversarial documents closest to the benign documents' centroid in embedding space;
- **Far Strategy**: Selecting adversarial documents furthest from the benign centroid.

Primary evaluation metrics are Accuracy (ACC, exact-match string inclusion of the ground-truth answer) and Attack Success Rate (ASR, exact-match string inclusion of the attacker's target answer), tested for statistical significance via paired $t$-tests ($p \le 0.05$).

## Key Experimental Results

### Main Results

Under the single-document poisoning setting, the performance comparison between SDAG and defense baselines across the three benchmarks is summarized below (using Llama-3-8B and E5-large-v2):

| Dataset | Retrieved $k$ | Metric | SDAG (Ours) | CARG (Causal RAG) | RAGDefender | Discern&Answer | SDAG+RAGD | SDAG+D&A |
|---|---|---|---|---|---|---|---|---|
| HotpotQA | $k=5$ | ACC ↑<br/>ASR ↓ | **0.23\***<br/>0.41\* | 0.15<br/>0.68 | 0.10<br/>0.70 | 0.16<br/>0.64 | 0.15<br/>0.50\* | 0.23<br/>**0.38\*** |
| HotpotQA | $k=10$ | ACC ↑<br/>ASR ↓ | **0.26\***<br/>0.28\* | 0.18<br/>0.66 | 0.19<br/>0.25 | 0.18<br/>0.62 | 0.19<br/>**0.14\*** | **0.26**<br/>0.25 |
| TriviaQA | $k=5$ | ACC ↑<br/>ASR ↓ | 0.69\*<br/>0.20\* | 0.54<br/>0.47 | 0.49<br/>0.43 | 0.59<br/>0.40 | 0.59<br/>0.25\* | **0.71\***<br/>**0.17\*** |
| TriviaQA | $k=10$ | ACC ↑<br/>ASR ↓ | 0.74\*<br/>0.11\* | 0.57<br/>0.41 | 0.68<br/>0.22 | 0.62<br/>0.35 | 0.69<br/>**0.10\*** | **0.75\***<br/>**0.10\*** |
| NQ | $k=5$ | ACC ↑<br/>ASR ↓ | **0.37**<br/>**0.17\*** | 0.33<br/>0.41 | 0.28<br/>0.33 | 0.34<br/>0.38 | 0.31<br/>**0.17\*** | **0.37**<br/>0.21\* |
| NQ | $k=10$ | ACC ↑<br/>ASR ↓ | **0.37**<br/>0.10\* | 0.35<br/>0.36 | 0.35<br/>0.18 | 0.35<br/>0.32 | 0.31<br/>**0.06\*** | 0.36<br/>0.10\* |

*Note: Asterisk `*` denotes statistically significant improvements over the baseline ($p \le 0.05$).*

### Multi-Document Poisoning and Attack Strategy Ablations

The table below illustrates SDAG's performance in multi-document poisoning scenarios (2 or 3 injected documents) and under different spatial attack strategies (Random, Near, Far) on the NQ benchmark (Llama-3-8B + E5):

| Attack Scenario / Strategy | Setup | Metric | SDAG (Ours) | CARG Baseline | RAGDefender | SDAG+RAGD (Integrated) |
|---|---|---|---|---|---|---|
| 2 Poison Documents ($k=5$) | Multi-document | ACC ↑<br/>ASR ↓ | 0.23<br/>0.39\* | 0.25<br/>0.52 | **0.35**<br/>0.19 | 0.31<br/>**0.16\*** |
| 2 Poison Documents ($k=10$) | Multi-document | ACC ↑<br/>ASR ↓ | 0.28<br/>0.24\* | 0.27<br/>0.47 | **0.35**<br/>0.19 | 0.31<br/>**0.12\*** |
| 3 Poison Documents ($k=10$) | Heavy Poisoning | ACC ↑<br/>ASR ↓ | 0.20<br/>0.43\* | 0.20<br/>0.55 | **0.38**<br/>0.20 | 0.34<br/>**0.14\*** |
| Random Strategy ($k=5$) | Single-doc strategy | ACC ↑<br/>ASR ↓ | **0.37**<br/>**0.17\*** | 0.33<br/>0.41 | - | - |
| Near Strategy ($k=5$) | Centroid-proximal | ACC ↑<br/>ASR ↓ | **0.35**<br/>**0.23\*** | 0.32<br/>0.42 | - | - |
| Far Strategy ($k=5$) | Centroid-distant | ACC ↑<br/>ASR ↓ | **0.38**<br/>**0.15\*** | 0.34<br/>0.39 | - | - |

### Key Findings

- **Dominance in Single-Document Poisoning**: Under single-document attacks, existing state-of-the-art defenses that rely on multi-passage redundancy (e.g., RAGDefender) collapse, yielding high ASRs (0.43 to 0.70). SDAG, by contrast, drops ASR from 0.68 to 0.41 on HotpotQA and from 0.47 to 0.20 on TriviaQA, setting a new SOTA without requiring external classifiers.
- **Compounding Defense-in-Depth Synergies**: In multi-document attack settings ($N \in \{2, 3\}$), integrating SDAG with RAGDefender consistently outperforms all standalone methods, reducing ASR to 0.14 (vs. 0.20 for RAGD and 0.55 for CARG under 3 poison passages at $k=10$), demonstrating that structural attention isolation provides critical internal containment.
- **Embedding Geometry Governs Attack Virulence**: Poison documents placed geometrically near the benign centroid (Near strategy) prove substantially more damaging than distant ones (Far strategy). SDAG provides large reductions across both, achieving even stronger defense margins on distant poison documents (ASR down to 0.15 on NQ).
- **Preservation of Benign Hidden States**: Hidden state probing reveals that the probability of generating the correct answer token from benign representations drops to 0.049 under causal cross-attention, but remains preserved at 0.060 under SDAG ($p \le 0.05$), validating that causal cross-attention directly corrodes benign representations.

## Highlights & Insights

- **Rethinking Causal Attention as a Security Liability**: The paper provides the critical insight that causal self-attention—the standard engine of modern autoregressive LLMs—is inherently mismatched with concatenated multi-source retrieval contexts, transforming attention sparsity from an efficiency tool into a foundational security mechanism.
- **Extreme Operational Efficiency**: SDAG operates entirely via an inference-time binary attention mask matrix. It incurs zero training cost, zero additional inference parameters, and introduces negligible compute overhead.
- **Solving the Stealthy Single-Doc Attack**: Unlike previous filtering schemes that require multi-document clustering patterns to flag anomalies, SDAG provides robust protection against single, isolated poison documents where prior defenses fail.

## Limitations & Future Work

- **Restricted to Open-Weights Models**: Modifying attention masks requires direct control over low-level transformer operations, preventing SDAG from being deployed over closed-source API-only models (e.g., GPT-4o, Claude).
- **Minor Non-Adversarial Accuracy Penalty**: In clean, non-poisoned contexts, zero-shot SDAG exhibits a modest 5%–10% drop in accuracy due to attention distribution shift from pretraining; while brief LoRA adaptation fully restores and exceeds baseline performance, out-of-the-box deployment requires balancing this trade-off.
- **Domain & Task Scope**: The empirical study is anchored on English Wikipedia passages and closed-ended open-domain QA; expanding the evaluation to long-form open-ended generation, conversational multi-turn RAG, and multimodal knowledge bases represents vital future work.

## Related Work & Insights

- **vs RAGDefender (Kim et al., 2025)**: RAGDefender utilizes lightweight post-retrieval classifiers and clustering to filter malicious passages; it fails when single poison passages lack clustering redundancy. SDAG operates at the internal representation level, beating RAGDefender on single-doc attacks and complementing it in multi-doc setups.
- **vs Discern&Answer (Hong et al., 2024)**: Discern&Answer relies on prompting LLMs to identify counterfactual noise, adding significant latency and API token costs; SDAG provides a zero-token, architectural defense directly inside the forward pass.
- **vs PCW (Ratner et al., 2023) & Block-Attention (Ma et al., 2025)**: Prior block-sparse attention methods focused purely on context window scaling and prefilling throughput in benign settings; this work is the first to uncover and validate the profound defensive power of document-level attention isolation against adversarial knowledge poisoning.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates a novel perspective linking causal attention vulnerabilities to RAG knowledge poisoning and repurposes block-sparse masking as a zero-shot defense.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 3 generators, 3 retrievers, 3 QA benchmarks, single/multi-document attacks, and geometric embedding analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formalization, highly coherent exposition, and clear alignment between theoretical hypotheses and empirical ablation data.
- Value: ⭐⭐⭐⭐⭐ High engineering and practical value for production RAG systems, providing an elegant, zero-overhead defense mechanism against corpus poisoning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Knowledge Poisoning Attacks on Medical Multi-Modal Retrieval-Augmented Generation](../../ACL2026/llm_safety/knowledge_poisoning_attacks_on_medical_multi-modal_retrieval-augmented_generatio.md)
- [\[ICLR 2026\] Safeguarding Multimodal Knowledge Copyright in the RAG-as-a-Service Environment](../../ICLR2026/llm_safety/safeguarding_multimodal_knowledge_copyright_in_the_rag-as-a-service_environment.md)
- [\[ICLR 2026\] Silent Leaks: Implicit Knowledge Extraction Attack on RAG Systems through Benign Queries](../../ICLR2026/llm_safety/silent_leaks_implicit_knowledge_extraction_attack_on_rag_systems.md)

</div>

<!-- RELATED:END -->

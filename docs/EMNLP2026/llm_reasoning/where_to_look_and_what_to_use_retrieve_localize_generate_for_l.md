---
title: >-
  [Paper Note] Where to Look and What to Use: Retrieve–Localize–Generate for Long-Term Conversational Memory Question Answering
description: >-
  [EMNLP 2026][LLM Reasoning][Dialogue Memory RAG] MemLoc proposes a unified Retrieve-Localize-Generate framework for long-term dialogue QA, featuring entropy-based multi-granularity routing, cross-session PageRank graph propagation, an evidence locator trained via Self-reflective Hint Policy Optimization (SHPO), and lightweight ID-based cue guidance.
tags:
  - "EMNLP 2026"
  - "LLM Reasoning"
  - "Dialogue Memory"
  - "Retrieval-Augmented Generation"
  - "Evidence Localization"
  - "Reinforcement Learning"
  - "Personalized PageRank"
date: 2026-11-10
content_hash: 4d79d01c7c2f9c8d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/where_to_look_and_what_to_use_retrieve_localize_generate_for_l/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/where_to_look_and_what_to_use_retrieve_localize_generate_for_l/) for clean math rendering, diagrams, and cross-venue search.

# Where to Look and What to Use: Retrieve–Localize–Generate for Long-Term Conversational Memory Question Answering

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1211/)  
**Code**: [https://github.com/Nikol-coder/MemLoc](https://github.com/Nikol-coder/MemLoc)  
**Area**: LLM Reasoning  
**Keywords**: Long-term conversational memory, Multi-granularity retrieval, Evidence localization, Self-reflective hint policy optimization, Retrieval-augmented generation  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/where_to_look_and_what_to_use_retrieve_localize_generate_for_l/](https://en.papernotes.org/EMNLP2026/llm_reasoning/where_to_look_and_what_to_use_retrieve_localize_generate_for_l/)  

## TL;DR
MemLoc addresses the core challenges of cross-session evidence fragmentation and intra-session noise-induced "lost-in-the-middle" effects in long-term conversational memory QA through a unified Retrieve–Localize–Generate framework, integrating entropy-routed multi-granularity graph retrieval, a reasoning-based evidence locator trained via Self-reflective Hint Policy Optimization (SHPO), and lightweight location ID cue guidance.

## Background & Motivation
With the rapid deployment of large language models in personalized digital companions, customer service, and persistent autonomous agents, conversational systems must maintain consistent identity, preferences, and factual alignment across interaction histories spanning weeks or months. However, the bounded context window of current LLMs cannot directly ingest ever-expanding dialogue histories. Mainstream retrieval-augmented memory systems store historical interactions in an external repository and dynamically fetch relevant dialogue contexts during inference. Despite this promise, existing methodologies encounter severe performance degradation when deployed on realistic long-term conversations due to two fundamental structural bottlenecks: first, critical evidence is frequently fragmented across temporally dispersed sessions that traditional single-granularity or flat vector retrievers treat as isolated atomic units, lacking explicit mechanisms to model semantic evolution and chronological progression; second, even when the correct sessions are recalled, dialogue transcripts are inherently diluted with tangential chit-chat and distracting remarks, which inevitably triggers the "lost-in-the-middle" effect in downstream generators.

To alleviate context pollution, recent approaches have explored aggressive text compression, heuristics-based token pruning, or standalone LLM filtering. However, coarse compression irreversibly destroys subtle factual details or induces semantic drift, while existing single-turn LLM filters lack the relational awareness needed to assemble multi-hop evidence scattered across distant sessions. The underlying tension lies in the conflicting requirements of downstream generation: LLMs require a **compact, noise-free minimal supporting evidence set**, yet human conversational reasoning demands preserving the **broader narrative context and temporal coherence** across extended interactions without arbitrary truncation or unguided bloat.

To reconcile this dilemma, MemLoc re-architects the conventional "Retrieve–Generate" paradigm into a cohesive, structurally symmetric "Retrieve–Localize–Generate" framework. At the retrieval level, it adaptively routes user queries to the most discriminative representation granularity via Shannon entropy and propagates relevance across a cross-memory graph via Personalized PageRank to bridge temporal gaps. At the localization level, instead of destructively truncating the text, a reasoning-driven locator extracts atomic evidence segments and eliminates redundant sessions using strategic hints distilled from the model's own success-failure reflections, passing lightweight location cues to guide the final answer generation. **Core idea: Decouple conversational memory QA into a unified Retrieve–Localize–Generate architecture that captures cross-session dependencies via multi-granularity entropy routing and Personalized PageRank propagation, isolates fine-grained evidence via a two-level locator trained with Self-reflective Hint Policy Optimization (SHPO), and anchors response generation with lightweight location ID cues to ensure noise-resistant, context-preserving factual grounding.**

## Method

### Overall Architecture
MemLoc operationalizes conversational memory question answering through three tightly interconnected stages: Memory Retrieval with Multi-granularity Routing (MMR), Reasoning-based Evidence Locator (REL), and Cue-Guidance Generation. During offline preparation, each raw dialogue session is parsed into six complementary granularities, and an undirected memory graph is established via GMM-filtered semantic edges and chronological edges. Upon receiving an online query, the system dynamically weights the granularities using normalized Shannon entropy and executes Personalized PageRank over the graph to recall a coarse candidate set of top-$K$ sessions. Subsequently, a locator trained via supervised cold-start and self-reflective reinforcement learning performs intra-session atomic segment extraction followed by cross-session evidence chain reranking. Finally, the generator receives the full context of the reranked sessions alongside explicit supporting location IDs, guiding attention toward critical facts while maintaining contextual fidelity.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Q["Long-Term Query q"] --> S1["Stage 1: Multi-Granularity Memory Representation & Inner-Memory Entropy Routing<br/>6 Granularities · Shannon Entropy Adaptive Weighting"]
    S1 --> S2["Stage 2: Cross-Memory Graph Construction & PageRank Propagation<br/>GMM Semantic Edges + Chronological Edges · PPR Diffusion"]
    S2 --> S3["Stage 3: Reasoning-based Two-Level Evidence Localization & Reranking<br/>Inner-Memory Atomic Extraction + Cross-Memory Chain Reranking"]
    S3 --> S4["Stage 4: Lightweight Location Cue-Guidance Generation<br/>Preserved Session Context · Precise ID Anchoring"]
    S4 --> Out["Faithful Personalized Response a"]
```

### Key Designs

**1. Multi-Granularity Memory Representation & Inner-Memory Entropy Routing: Resolving granularity mismatch across diverse conversational intents**

Treating an entire conversation session or a single utterance as an atomic retrieval unit inevitably leads to severe information mismatch, as factual queries demand fine keywords while intent queries require high-level thematic summaries. MemLoc decomposes each dialogue session $s_i$ into six complementary granularities: session-level text, turn-level utterances, summary, keywords, structured event tables, and timestamps. Given query vector $q$, the system assesses the sharpness of similarity scores across sessions for each granularity $g$ by applying temperature-scaled softmax $p_g = \text{softmax}_i(s_g^i / \tau)$ and computing its Shannon entropy $H_g = -\sum_j p_{gj} \log p_{gj}$. A peaked, low-entropy distribution indicates that granularity $g$ offers strong discriminative power. MemLoc normalizes the entropy by the candidate pool size and assigns higher routing weights to sharper granularities:
$$w_g = \text{softmax}_g \left( 1 - \frac{H_g}{\log N_g} \right)$$
The composite inner-memory relevance score $r_i = \sum_{g=1}^6 w_g \cdot s_g^i$ serves as a query-adaptive seed signal for subsequent global graph propagation. Ablation studies confirm that event-level memory provides the strongest standalone signal, while dynamic entropy routing achieves superior multi-view recall.

**2. Cross-Memory Graph Construction & PageRank Propagation: Overcoming fragmented evidence scattered across temporally distant sessions**

Conversational topics and user behaviors naturally recur and evolve across temporally separated sessions, creating latent multi-hop dependency chains that flat retrieval fails to bridge. MemLoc constructs an undirected memory graph $G = (V, E)$ over memory unit nodes across sessions. The graph incorporates two edge topologies: **semantic edges**, created by identifying the top-$K_{\text{cand}}=20$ candidates of the same granularity for each node and retaining only those whose cosine similarity falls into the higher-mean component of a two-component Gaussian Mixture Model (GMM); and **temporal edges**, linking consecutive chronological sessions for each granularity to maintain temporal continuity. To diffuse relevance globally, the initial score vector $r$ is sparsified to its top-$K_0=15$ entries and propagated via Personalized PageRank:
$$\pi = (1 - d) A \pi + d \cdot r$$
where transition matrix $A_{ij} = 1 / |N(j)|$ for $(i, j) \in E$ and restart probability $d = 0.1$. The resulting stationary distribution $\pi$ aggregates multi-hop associations along both semantic clusters and timeline paths. Summing node scores across granularities yields final session relevance scores $S_i = \sum_{g=1}^6 \pi_g^i$ to retrieve the coarse top-$K$ candidates.

**3. Reasoning-based Two-Level Evidence Localization & Reranking: Eliminating intra-session noise while isolating the minimal cross-session evidence chain**

Directly feeding retrieved multi-turn sessions into an LLM causes severe distraction from conversational chatter. MemLoc deploys a specialized reasoning-based evidence locator that operates in two sequential tiers. In **inner-memory extraction**, each retrieved candidate session $M_i$ is decomposed into fine-grained atomic segments $\{m_{i,1}, \dots, m_{i,L_i}\}$ with local IDs, and the locator outputs query-relevant ID subsets $\text{eids}_i$ to form a purified evidence block $B_i$. In **cross-memory reranking**, the compact blocks are collected into a joint representation $M_{\text{in}} = \{B_1, \dots, B_K\}$, over which the locator executes multi-hop synthesis to select the minimal set of session IDs $sids \subseteq \{1, \dots, K\}$ necessary to resolve the query. This two-stage filtering purges intra-session noise while pruning redundant candidate sessions, producing a highly focused subset $M'_{K'}(q)$.

**4. Lightweight Location Cue-Guidance Generation: Mitigating lost-in-the-middle while preserving contextual narrative integrity**

Prior systems face a sharp trade-off: concatenating raw sessions drowns the generator in irrelevant text, while feeding isolated extracted snippets disrupts discourse coherence and causes grammatical hallucination. MemLoc establishes a dual-track grounding strategy. Rather than passing isolated fragments, the generator receives the full context of the reranked sessions $M'_{K'}(q)$ along with explicit local evidence IDs $\text{eids} = \{ \text{eids}_i \mid M_i \in M'_{K'}(q) \}$ appended as cue guidance. These lightweight ID markers act as attention anchors that steer the generator directly to the supporting evidence segments within the dialogue, neutralizing the lost-in-the-middle effect while leaving the natural conversational context intact.

### Loss & Training
The evidence locator is optimized through a specialized two-stage curriculum:
- **Stage 1: Supervised Fine-Tuning (SFT) Cold-Start**: Fine-tuned on 4,000 multi-hop reasoning instances (2–4 hops) from HotpotQA, MuSiQue, and 2WikiMultihopQA for 5 epochs (learning rate $10^{-5}$). Demonstrations format the target output as a structured tuple $y = \langle r, I, a \rangle$ containing step-by-step reasoning $r$, evidence index set $I$, and answer $a$, trained via cross-entropy loss:
  $$\mathcal{L}_{\text{sft}}(\theta) = -\mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{sft}}} [\log p_\theta(y \mid x)]$$
- **Stage 2: Self-Reflective Hint Policy Optimization (SHPO)**: Conducted on 6,000 conversational instances adapted from Time-Dialogue and HaluMem using group relative policy optimization (GRPO). The composite reward is defined as:
  $$r = \alpha \cdot r_{\text{ans}} + \beta \cdot r_{\text{evid}} + (1 - \alpha - \beta) \cdot r_{\text{fmt}}$$
  where format reward $r_{\text{fmt}} \in \{0, 1\}$ validates `<reason>`, `<id>`, `<answer>` delimiters; evidence reward $r_{\text{evid}} = |I_{\text{pred}} \cap I_{\text{gold}}| / |I_{\text{gold}}|$ evaluates index recall; and answer reward $r_{\text{ans}} \in \{0, 1\}$ checks substring accuracy ($\alpha=0.3, \beta=0.6$). Training runs over 3 stages (60 steps/stage, learning rate $10^{-6}$, rollout size $G=4$, KL penalty $\gamma=0.01$).
- **Reflective Hint Self-Distillation**: Crucially, SHPO focuses on mixed-outcome queries where rollout trajectories yield both successful ($r_{\text{evid}}=1$) and unsuccessful outcomes. The policy itself serves as a teacher model $T(o^+, o^-)$ to contrast correct rollout $o^+$ against failure rollout $o^-$, distilling a domain-general, non-leaking strategy hint (e.g., "Verify whether the event occurred or was merely planned; distinguish intent from completion"). The distilled hint is appended to the prompt for subsequent training stages $x^{(t+1)} = x^{(t)} \oplus h^{(t)}$, while advantages for mixed-outcome queries are preserved with weight $\eta(q)=1$ (and down-weighted for homogeneous queries), creating an autonomous self-correcting curriculum.

## Key Experimental Results

### Main Results
Evaluated across four demanding long-term conversational memory benchmarks (LongMemEval-S, LongMemEval-M, LoCoMo, and Long-MT-Bench+) using GPT-4o mini as the standard generator. Performance is judged via GPT-4o-as-a-Judge (4o-J) and token-level F1.

| Dataset | Metric | MemLoc (8B) | Prev. SOTA | SOTA Model | Gain |
|---|---|---|---|---|---|
| **LongMemEval-S** | GPT-4o-Judge (%) | **68.40** | 60.20 | MemGAS | +8.20% |
| LongMemEval-S | Token F1 (%) | **21.52** | 20.38 | MemGAS | +1.14% |
| **LongMemEval-M** | GPT-4o-Judge (%) | **54.20** | 45.40 | MemGAS | +8.80% |
| LongMemEval-M | Token F1 (%) | **17.27** | 16.85 | MemGAS | +0.42% |
| **LoCoMo** | GPT-4o-Judge (%) | **57.40** | 47.21 | MemSkill | +10.19% |
| LoCoMo | Token F1 (%) | **19.99** | 17.66 | MemGAS | +2.33% |
| **Long-MT-Bench+** | GPT-4o-Judge (%) | **77.42** | 69.44 | MemGAS | +7.98% |
| Long-MT-Bench+ | Token F1 (%) | **46.65** | 41.49 | MemGAS | +5.16% |

Note: In the ultra-long context benchmark LongMemEval-M, the Full History baseline achieves only 12.20% 4o-J despite consuming 128,000 tokens, whereas MemLoc achieves 54.20% using only 8,537 tokens, illustrating the necessity of structured localization against context dilution.

### Ablation Study
The contribution of each evidence localization component (Extract, Rerank, Cue) was systematically evaluated on 4o-J scores across three datasets:

| Config | LME-M (4o-J) | LME-S (4o-J) | LoCoMo (4o-J) | Note |
|---|---|---|---|---|
| MemLoc (Evidence only) | 36.40 | 56.60 | 41.33 | Severe collapse due to lost narrative context |
| MemLoc w/ MMR (Retrieval only) | 44.20 | 65.60 | 45.87 | Baseline multi-granularity graph retrieval |
| + Extract | 45.60 | 66.00 | 47.13 | Intra-session atomic extraction suppresses noise |
| + Extract + Rerank | 48.40 | 66.60 | 57.00 | Cross-session reranking eliminates session redundancy |
| + Extract + Rerank + Cue (Full) | **51.80** | **67.20** | **57.40** | Lightweight ID anchoring yields peak grounding |

Ablation of retrieval components and locator training on LongMemEval-S (Recall@3 and NDCG@3):
- **Full Model**: Recall@3 = **87.97%**, NDCG@3 = **86.81%**;
- **w/o IM-Routing**: Recall@3 drops to 86.02%, NDCG@3 drops to 83.36%;
- **w/o CM-Prop.**: Recall@3 drops to 85.27%, NDCG@3 drops to 83.65% (on LoCoMo, dropping severely from 77.85% to 63.57%);
- **Only SFT Locator**: Recall@3 = 86.45%, NDCG@3 = 82.40%;
- **Only RL Locator**: Recall@3 = 87.25%, NDCG@3 = 86.37%;
- **No Locator**: Recall@3 = 83.90%, NDCG@3 = 81.02%.

### Key Findings
- **Event granularity serves as the semantic backbone**: Single-granularity retrieval tests show that Event-only representations achieve R@3 of 85.15%, significantly outperforming Session-only (76.18%) and Keyword-only (80.21%). While Time-only yields minimal standalone recall (6.44%), pairing temporal signals with events provides crucial disambiguation for timeline tracking.
- **Context stripping is detrimental to comprehension**: Ingesting isolated extracted sentences without surrounding session context causes performance to plummet (LME-M falls to 36.40%), proving that LLMs rely heavily on local conversational discourse for semantic fidelity. Providing preserved context with explicit ID cues achieves the optimal trade-off.
- **SHPO drives token efficiency and faster reward convergence**: In contrast to vanilla GRPO, injecting self-reflective hints at training step 60 reduced the locator's average output token length from 165 to 148 tokens while accelerating critic reward growth, demonstrating that the locator learned concise, targeted evidence identification rather than verbose re-narration.
- **Universal compatibility across retrievers and generators**: MemLoc consistently enhances Recall@K when paired with lightweight or dense encoders (MiniLM, MPNet, Contriever, BGE-M3), and elevates QA accuracy across varied generators including Qwen3-8B (Think/No-Think), Qwen3-30B-A3B, and GPT-4o mini, demonstrating genuine architecture-agnostic robustness.

## Highlights & Insights
- **Entropy-Based Unsupervised Query Routing**: Leveraging the normalized Shannon entropy of candidate similarity distributions enables zero-shot detection of query intent granularity, eliminating the latency and domain fragility of auxiliary query classification models.
- **Self-Reflective Hint Optimization (SHPO)**: By contrasting successful and failed rollouts on mixed-outcome queries, the policy distills high-level, answer-agnostic reasoning heuristics, effectively acting as its own teacher to navigate multi-hop conversational dependencies.
- **Context Preservation with ID Cue Anchoring**: Bypassing the destructive trade-off between text over-compression and noisy concatenation, MemLoc retains full session contexts while injecting lightweight numerical IDs, directing LLM multi-head attention directly to the ground-truth facts.

## Limitations & Future Work
- **Graph Construction and Diffusion Overhead**: Building cross-session memory graphs requires all-pairs embedding comparisons and GMM threshold fitting, while online Personalized PageRank adds propagation latency compared to flat vector search.
- **Decoupled Retriever-Locator Optimization**: The retrieval stage (MMR) and evidence locator (REL) currently function as separate modules; reward gradients from the generation or localization tasks do not propagate back to refine graph edge weights or embedding representations.
- **Future Directions**: Developing dynamic, incremental graph update mechanisms to support streaming dialogue; accelerating graph diffusion with hybrid sparse matrix kernels; and formulating an end-to-end differentiable framework linking retrieval, localization, and generation.

## Related Work & Insights
- **vs MemGAS / SeCom**: While MemGAS and SeCom employ hierarchical or graph-based memory linking, they feed entire retrieved sessions directly into the generator, remaining vulnerable to intra-session distractor text. MemLoc incorporates fine-grained two-stage localization and lightweight ID anchoring, dramatically suppressing lost-in-the-middle degradation.
- **vs RAPTOR / HippoRAG 2**: Hierarchical tree and knowledge graph retrievers incur prohibitive offline LLM extraction costs ($\mathcal{O}(N \cdot C_{\text{LLM}})$ over $N$ utterances), triggering execution timeouts on extensive benchmarks like LongMemEval-M ($N > 250\text{k}$). MemLoc executes extraction at the session level ($\mathcal{O}(S \cdot C_{\text{LLM}})$), maintaining tractable complexity while achieving superior dialogue reasoning.
- **vs Mem0 / Memory-R1**: Autonomous RL-driven memory agents struggle with reward sparsity and convergence instability across vast conversational horizons. MemLoc proves that combining structured topological graphs with targeted reflective RL (SHPO) delivers substantially higher retrieval recall and generation reliability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decouples conversational memory into an elegant Retrieve–Localize–Generate pipeline and pioneers the self-reflective hint policy optimization paradigm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across four long-term conversational benchmarks, multiple embedding encoders, varied LLM generators, extensive ablations, and inter-annotator human verification.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity with cohesive theoretical motivation, formal mathematical modeling, structured prompt documentation, and transparent complexity analysis.
- Value: ⭐⭐⭐⭐⭐ Provides an immediately deployable, noise-resilient architectural blueprint for persistent personal assistants, long-term role-playing agents, and enterprise dialogue management systems.

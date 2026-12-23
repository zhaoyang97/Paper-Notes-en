---
title: >-
  [Paper Note] Memory Retrieval for Changing Preferences
description: >-
  [NeurIPS 2026][LLM Agent][Personalized Memory Retrieval] Formulates memory access and selection as Bayes factor utility estimation, outperforming embedding similarity on long-context evolving preferences.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Personalized Memory Retrieval
  - Dynamic Preferences
  - Bayes Factor
date: 2026-10-30
content_hash: 91aab32158d66f60
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/memory_retrieval_for_changing_preferences/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/memory_retrieval_for_changing_preferences/) for clean math rendering, diagrams, and cross-venue search.

# Memory Retrieval for Changing Preferences

**Conference**: NeurIPS 2026  
**arXiv**: [2606.02976](https://arxiv.org/abs/2606.02976)  
**OpenReview**: [https://openreview.net/forum?id=9IKtbR4EmY](https://openreview.net/forum?id=9IKtbR4EmY)  
**Area**: LLM Agent  
**Keywords**: Personalized Memory Retrieval, Dynamic User Preferences, Bayes Factor, Utility Estimation, Memory Gating  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/memory_retrieval_for_changing_preferences/](https://en.papernotes.org/NeurIPS2026/llm_agent/memory_retrieval_for_changing_preferences/)  

## TL;DR
Addressing the critical vulnerability where conventional semantic retrieval surfaces obsolete or purely topical distractors in personalized dialogues, this paper introduces an evidence utility framework grounded in Bayes factors to unify memory access gating and turn selection, demonstrating substantial accuracy gains across long-context benchmarks under evolving preferences through joint controller-reader fine-tuning.

## Background & Motivation
As users interact with conversational AI systems over extended horizons, they accumulate vast interaction histories rich with evolving personal tastes, life experiences, and shifting beliefs. Delivering consistent and personalized responses to newly arriving queries requires dialogue systems to selectively retrieve relevant past turns. However, when interaction histories expand across hundreds of sessions, feeding the complete context into the prompt becomes computationally intractable. More critically, large language models are highly susceptible to distraction and hallucinations when exposed to noisy or misleading context, which actively degrades response quality.

Current memory-augmented systems universally rely on dense semantic embedding similarity (e.g., MemGPT, Mem0, A-MEM, and RMM) to surface relevant memories. However, semantic similarity measures topical co-occurrence in embedding space rather than whether a memory turn provides incremental evidence that aids in resolving the current query. In the presence of evolving preferences, this proxy introduces severe structural failure modes: semantically similar turns frequently correspond to superseded or obsolete user states, causing the system to retrieve topically related yet decision-invalid context; conversely, the genuine evidence reflecting recent preference shifts is often temporally distant, sparse, and expressed with weak lexical overlap. Furthermore, existing pipelines decouple the decision of whether to consult memory from which turns to select, relying on coarse heuristics that fail to ground memory usage in expected decision utility.

This work reframes memory retrieval through a Bayesian lens of evidential updating: a historical turn should be retrieved if and only if observing it materially shifts the model's posterior belief toward the correct response; memory should be consulted only when such high-utility evidence exists. **Core idea: formulate personalized memory retrieval as Bayes factor utility estimation, establishing a unified threshold-gated selection mechanism and internalizing utility-based retrieval through joint controller-reader supervised fine-tuning without inference-time gold answers.**

## Method

### Overall Architecture
The proposed framework aims to extract a compact subset of salient memory turns $S_\tau$ from an interaction history $\mathcal{H} = (c_1, \dots, c_T)$ to assist the reader in predicting the correct answer $a$ given query $q$. The end-to-end pipeline consists of four tightly integrated stages: Stage 1 computes the oracle answer-conditioned utility (saliency defined as a log Bayes factor) during training; Stage 2 derives a query-conditioned proxy Bayes factor, proving its rank-equivalence under query-conditional sufficiency and bounding its approximation error; Stage 3 introduces a threshold $\tau$ to construct discrete gating triggers and evidence focus sets as calibrated supervisory targets; Stage 4 performs joint multi-task supervised fine-tuning on a unified backbone to train both a controller head (for gating and focus selection) and a reader head (for multiple-choice answering). At test time, the system filters candidates using the lightweight query-side proxy, invokes the trained controller to predict discrete gating and focus indices, and conditionally executes the reader.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Dialogue History & Query Input<br/>(q, H)"] --> B["Stage 1: Answer-Conditioned Saliency<br/>Log Bayes factor Sal_a computation"]
    B --> C["Stage 2: Query-Conditioned Proxy<br/>Sal_q decomposition & candidate pre-filtering"]
    C --> D["Stage 3: Threshold Gating & Supervision<br/>Discrete trigger g_tau & focus set S_tau"]
    D --> E["Stage 4: Controller-Reader Joint SFT<br/>Unified backbone multi-task training"]
    E --> F["Inference Output: Gated decision & answer prediction"]
```

### Key Designs

**1. Answer-conditioned saliency: quantifying evidential utility via Bayes factors**

Dense embedding retrieval cannot differentiate between topical overlap and true evidential relevance. To establish a principled utility metric, the authors treat candidate turns $c_i$ as potential evidence that updates the model's belief toward the reference answer $a$. Given query $q$ and reference answer $a$, the answer-conditioned saliency of turn $c_i$ is formulated as the classical log Bayes factor:

$$\mathrm{Sal}_a(c_i \mid q, a) = \log p(a \mid q, c_i) - \log p(a \mid q)$$

Here, $p(a \mid q)$ represents the prior belief over the answer given the query alone, while $p(a \mid q, c_i)$ denotes the posterior belief after observing turn $c_i$. Turns that share surface topics but contain superseded or irrelevant attributes yield Bayes factors near unity (log-ratio near zero) and are suppressed; conversely, turns reflecting decisive preference shifts that sharply concentrate probability mass on the correct answer receive high saliency scores. In practice, both likelihoods are evaluated offline using a lightweight language model (Qwen3.5-0.8B), providing rich silver supervisory labels at minimal computational cost.

**2. Query-conditioned proxy: tractable substitution and theoretical rank preservation**

Because gold answers are inaccessible at inference time, $\mathrm{Sal}_a$ cannot be evaluated directly during test-time execution. The authors replace the unobservable answer $a$ with the observable query $q$, yielding a query-conditioned Bayes factor:

$$\mathrm{Sal}_q(c_i; q) = \log p(q \mid c_i) - \log p(q)$$

which is mathematically equivalent to pointwise mutual information $\mathrm{PMI}(q; c_i)$. The authors establish an exact, assumption-free additive decomposition via the Bayesian chain rule:

$$\log \frac{p(a, q \mid c_i)}{p(a, q)} = \mathrm{Sal}_a(c_i) + \mathrm{Sal}_q(c_i)$$

Under the "Query-Conditional Sufficiency" condition ($q \perp a \mid c_i$), where a historical turn self-containedly specifies the latent user preference state, the difference in $\mathrm{Sal}_q$ exactly recovers the relative ranking induced by $\mathrm{Sal}_a$ up to marginal constants. For cases involving cross-turn evidence aggregation where sufficiency is imperfect, the authors derive an explicit error bound based on sufficiency residuals $\varepsilon_i$, using $\mathrm{Sal}_q$ as an initial candidate filter while relying on the downstream fine-tuned controller to resolve ranking discrepancies.

**3. Threshold gating: unifying discrete activation and evidence prioritization**

To convert continuous saliency scores into operational discrete actions, the framework applies a cutoff threshold $\tau$ to construct an oracle focus set $S_\tau$ and a binary memory trigger $g_\tau$:

$$S_\tau(\mathcal{H}, q) = \{c_i \in \mathcal{H} : \mathrm{Sal}_q(c_i; q) > \tau\}, \quad g_\tau(\mathcal{H}, q) = \mathbf{1}\big[|S_\tau(\mathcal{H}, q)| > 0\big]$$

This coupling resolves a key design tension: continuous utility scores provide ranking without decision boundaries, whereas a standalone threshold creates a gate without relative prioritization. By ranking surviving turns according to their Bayes factor scores up to Top-$k$ ($k=5$), the system exposes both discrete gating ($g_\tau \in \{0, 1\}$) and ordered selection indices as explicit supervision targets. Negative controller samples ($g_\tau = 0$) are synthesized to ensure the model learns to suppress memory retrieval when no relevant evidence exists.

**4. Controller-reader joint fine-tuning: internalizing utility and mutual adaptation**

Rather than relying on disjoint pipeline components, the framework trains a single language model backbone (Qwen3.5-9B) to simultaneously act as both controller and reader. The controller generates structured rationale thoughts followed by JSON actions specifying gating triggers and selected turn indices. The reader conditionally takes either the curated evidence subset or an empty context to perform multiple-choice question answering. Both heads are optimized jointly using a standard next-token-prediction objective across balanced samples:

$$\mathcal{L}_{\text{SFT}} = - \sum_{(x, y) \in \mathcal{D}_{\text{ctrl}} \cup \mathcal{D}_{\text{read}}} \sum_t \log p_\theta(y_t \mid y_{<t}, x)$$

This joint training enables the reader to adapt its reasoning to compressed evidence representations, while the controller internalizes the Bayes-factor selection rule directly from self-contained dialogue features, bypassing any need for external scoring models at inference time.

### A Worked Example
Consider a weekend recommendation query from the PersonaMem benchmark:
- **User Query**: "I'm planning a weekend getaway and want to try something creatively fulfilling. What would you suggest?"
- **Candidate Turn A (High semantic similarity)**: "Recently, I visited a singles club that organized some fun activities..." (Heavily favored by dense embedding models due to matching terms like "activities", but contains zero insight into creative preferences).
- **Candidate Turn B (Sparse lexical overlap)**: "Blend my love for the outdoors with my musical creativity — the sounds of nature really added depth to the track." (Contains decisive evidence of a recent shift toward nature-based audio recording).
- **Execution Trace**:
  1. *Query-side pre-filtering*: $\mathrm{Sal}_q$ places both turns into the top candidate pool ($K=20$).
  2. *Controller gating*: The controller identifies valid evidence in context and fires the trigger (`trigger = 1`).
  3. *Controller selection*: Leveraging its fine-tuned policy, the controller prioritizes Turn B over Turn A, emitting `focus_idx: [B]`.
  4. *Gated reader execution*: The reader receives only Turn B, successfully shielding downstream reasoning from the distracting singles club turn, and correctly outputs the recommendation centered on nature-sound creative projects.

## Key Experimental Results

### Main Results
The framework is evaluated across four heterogeneous long-context personalization benchmarks: MemBench-Low (explicit recall on user-only subsets, $n=374$), MemBench-High (implicit long-range preference inference), PersonaMem (dynamic persona evolution), and PrefEval (preference consistency recall). Evaluations are conducted using both Qwen3.5-9B-Thinking and Llama-3.1-8B-Instruct backbones.

| Benchmark Dataset | Metric | Ours | Prev. SOTA (MemoryBank) | Full Context | Gain (vs MemoryBank) |
|---|---|---|---|---|---|
| **MB-Low** (Qwen) | Accuracy (%) | **88.78** | 51.47 | 64.17 | +37.31 |
| **MB-High** (Qwen) | Accuracy (%) | **77.32** | 69.58 | 56.70 | +7.74 |
| **PersonaMem** (Qwen) | Accuracy (%) | **75.68** | 52.86 | 36.49 | +22.82 |
| **PrefEval** (Qwen) | Accuracy (%) | 97.98 | 88.54 | **98.99** | +9.44 |
| **4-Benchmark Avg** (Qwen) | Avg Acc (%) | **84.94** | 65.64 | 64.09 | **+19.30** |
| **MB-Low** (Llama) | Accuracy (%) | **82.62** | 57.49 | 55.35 | +25.13 |
| **MB-High** (Llama) | Accuracy (%) | 68.56 | **71.65** | 56.19 | -3.09 |
| **PersonaMem** (Llama) | Accuracy (%) | **77.03** | 67.57 | 48.65 | +9.46 |
| **PrefEval** (Llama) | Accuracy (%) | **99.99** | 89.90 | 78.79 | +10.09 |
| **4-Benchmark Avg** (Llama) | Avg Acc (%) | **82.05** | 71.65 | 59.74 | **+10.40** |

### Ablation Study
Ablations on Qwen3.5-9B-Thinking isolate the contributions of supervision signal type, controller gating, and supervised fine-tuning.

| Configuration | MB-Low Acc (%) | MB-High Acc (%) | Persona Acc (%) | PrefEval Acc (%) | Avg Acc (%) | Note |
|---|---|---|---|---|---|---|
| **Full model (Ours)** | 88.78 | 77.32 | 75.68 | 97.98 | **84.94** | Full Bayes gating and joint SFT |
| **Embedding labels (EMB labels)** | **89.98** | 68.56 | 75.68 | 95.96 | 82.55 | Replace $\mathrm{Sal}_a$ with cosine similarity (-2.39) |
| **w/o Controller** | 89.58 | 73.71 | 68.92 | **99.99** | 84.90 | Select evidence directly from saliency (-0.04) |
| **Base + Inference Sal_a** | 60.16 | 64.95 | 59.46 | 79.80 | 66.09 | Untuned model with oracle scoring (-18.85) |
| **Base + BGE retrieval** | 59.63 | 59.28 | 56.76 | 73.74 | 62.35 | Untuned model with dense retrieval (-22.59) |
| **Base + Full context** | 64.17 | 56.70 | 36.49 | 98.99 | 64.09 | Untuned model with all user turns (-20.85) |

### Key Findings
- **Disproportionate gains on inference-intensive benchmarks**: The largest performance leaps occur on MB-High (+7.74 pp) and PersonaMem (+22.82 pp), where gold responses depend on implicit, temporally dispersed preference shifts. In sub-category breakdowns, improvements reach +48 to +77 absolute points in aggregative reasoning and dating/recommendation scenarios. Conversely, in straightforward tasks like PrefEval where preferences are explicitly stated, embedding baselines remain competitive.
- **Selective compression outperforms full context**: Feeding the entire conversation history into the model yields an average accuracy of only 64.09% (Qwen) and 59.74% (Llama). Conditioning on just the top-5 evidence turns extracted by our framework improves accuracy by over 20 points, demonstrating that distracting irrelevant turns constitute the primary obstacle in long-context memory reasoning.
- **Bayes factor utility is indispensable**: Replacing $\mathrm{Sal}_a$ supervision with dense embedding similarity causes a steep drop of 8.76 points on MB-High (77.32% $\rightarrow$ 68.56%). This validates that the Bayes factor captures genuine answer perplexity reduction rather than surface-level lexical correlation.

## Highlights & Insights
- **Shifting retrieval objective from topicality to evidential utility**: Formulating memory retrieval via log Bayes factors provides a mathematically grounded solution to the persistent failure mode of retrieving outdated or superficially similar interaction turns.
- **Theoretically bounded query proxy**: The exact additive decomposition and query-conditional sufficiency theorems rigorously bridge the gap between training-time oracle scoring and inference-time query-only retrieval.
- **Co-adapted retrieval and reasoning**: Jointly training the controller and reader within a single causal language model aligns evidence compression with downstream answering, eliminating the brittleness of static retrieval pipelines.

## Limitations & Future Work
- **Scoring model capacity bottleneck**: Construction of training silver labels relies on likelihood estimates from a compact 0.8B parameter model, which may produce biased utility estimates on highly nuanced multi-hop reasoning.
- **Sufficiency residual in multi-turn aggregation**: Theoretical guarantees for the query proxy degrade when evidence is fragmented across multiple disjoint sessions, leading to larger sufficiency residuals $\varepsilon_i$ that the controller must work harder to resolve.
- **Exclusion of assistant context**: The current formulation exclusively models user-side turns, preventing direct application to interactive conversational benchmarks where assistant recommendations form critical context.

## Related Work & Insights
- **vs External Memory Stores (MemGPT, MemoryBank)**: While MemGPT and MemoryBank offload context to external vector databases and retrieve top turns unconditionally via embedding similarity, this paper introduces calibrated gating to suppress irrelevant memory access and ranks turns by true evidence strength.
- **vs Extraction & Summarization Systems (Mem0, A-MEM, RMM)**: Unlike systems that compress history into static reflection summaries or structured fact graphs detached from reader models, this framework optimizes retrieval and generation jointly through end-to-end parameter sharing.
- **vs Likelihood-based Filtering (RECOMP, CODEFILTER)**: While prior work explored likelihood heuristics for prompt compression in RAG or code completion, this work provides the first principled formulation of Bayes factors for dynamic preference retrieval alongside rigorous rank-equivalence guarantees.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies memory access gating and turn selection under a principled Bayes factor utility formulation, breaking away from standard embedding similarity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across four benchmarks and two model families, enriched with detailed sub-category and ablation analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations with rigorous propositions, theorems, and error bounds seamlessly connected to empirical designs.
- Value: ⭐⭐⭐⭐⭐ Delivers critical insights and an effective blueprint for long-term personalized assistants, role-playing agents, and user-adaptive dialogue systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] OCR-Memory: Optical Context Retrieval for Long-Horizon Agent Memory](../../ACL2026/llm_agent/ocr-memory_optical_context_retrieval_for_long-horizon_agent_memory.md)
- [\[NeurIPS 2026\] RL-Guided Temporal Localization for Dual-Channel Retrieval in Long-Horizon Agent Memory](https://en.papernotes.org/NeurIPS2026/llm_agent/rl-guided_temporal_localization_for_dual-channel_retrieval_in_long-horizon_agent/)
- [\[NeurIPS 2026\] Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries](group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries.md)
- [\[NeurIPS 2026\] Multi-Head Recurrent Memory Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/multi_head_recurrent_memory_agents/)
- [\[NeurIPS 2026\] GLoVE: Global Verifier for LLM Memory-Environment Realignment](https://en.papernotes.org/NeurIPS2026/llm_agent/glove_global_verifier_for_llm_memory_environment_realignment/)

</div>

<!-- RELATED:END -->

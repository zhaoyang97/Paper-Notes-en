---
title: >-
  [Paper Note] Learning What to Remember: Long-horizon Counterfactual Memory Optimization
description: >-
  [ICLR 2027][LLM Agent][Persistent Memory] MGPO decouples a trainable memory writer from a frozen reader and credits each memory rewrite by its long-horizon counterfactual utility gain, improving document-level IE while cutting memory length by nearly 80%.
tags:
  - ICLR 2027
  - LLM Agent
  - Persistent Memory
  - Counterfactual Credit Assignment
  - Reinforcement Learning
date: 2026-12-19
content_hash: 84ef49233d965329
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/learning_what_to_remember_long-horizon_counterfactual_memory_optimization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/learning_what_to_remember_long-horizon_counterfactual_memory_optimization/) for clean math rendering, diagrams, and cross-venue search.

# Learning What to Remember: Long-horizon Counterfactual Memory Optimization

**Conference**: ICLR 2027  
**arXiv**: [2609.37930](https://arxiv.org/abs/2609.37930)  
**OpenReview**: [https://openreview.net/forum?id=1xjSetmIGX](https://openreview.net/forum?id=1xjSetmIGX)  
**Area**: LLM Agent  
**Keywords**: Persistent Memory, Counterfactual Credit Assignment, Reinforcement Learning, Long-horizon Reasoning, Document-level Information Extraction  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/learning_what_to_remember_long-horizon_counterfactual_memory_optimization/](https://en.papernotes.org/ICLR2027/llm_agent/learning_what_to_remember_long-horizon_counterfactual_memory_optimization/)  

## TL;DR
This paper introduces Memory Gain Policy Optimization (MGPO), which decouples a trainable persistent-memory writer from a frozen downstream reader and credits each memory rewrite by its counterfactual utility difference over current and future targets, improving document-level information extraction while cutting average memory length by nearly 80% and enabling zero-shot transfer across readers and domains.

## Background & Motivation
Persistent textual memory enables large language models to carry information across long interactions and streaming documents, but a fixed capacity budget forces the model at every step to decide what to retain, revise, or discard. Existing memory systems—whether retrieval-based external stores such as LightRAG and Mem0, or reinforcement-learning-trained memory policies such as MemAgent, HiMPO, and MEM1—typically optimize memory updates using sparse terminal outcomes or raw state-level utility, leaving a core question unanswered: how much downstream value did an individual memory rewrite actually create?

The central tension lies in a twofold credit-assignment ambiguity over long horizons. First, memory utility is often delayed: a detail recorded from an early chunk may only become useful several chunks later when combined with new evidence after the original passage has left context. Second, even when a post-rewrite memory state achieves strong downstream performance, much of that score may be "inherited utility" carried over from information already present before the rewrite rather than created by the latest update. Training directly on state utility or factual returns conflates new contributions with inherited content, inflating gradient variance and encouraging bloated, poorly generalizing memory policies.

This paper's angle is to decouple the trainable memory writer from a frozen downstream reader: with the reader, target, and metric held fixed, comparing pre- and post-rewrite memories on the same current and future targets cancels out inherited utility cleanly. **Core idea: introduce Memory Gain Policy Optimization (MGPO), which defines each rewrite's counterfactual utility gain across the remaining reuse horizon and proves it acts as exact potential-based reward shaping and an action-independent control variate that preserves the expected factual policy gradient while yielding a compact, low-variance, and reader-transferable memory writer.**

## Method

### Overall Architecture
MGPO operates on a streaming document split into sequential chunks, where a trainable memory writer updates a bounded persistent textual memory at each step while a frozen downstream reader produces task predictions from the supplied memory and a target chunk. During training, MGPO builds an upper-triangular counterfactual evaluation matrix over a single rollout trajectory to compute each rewrite's long-horizon Memory Gain, then optimizes the writer with a first-order additive micro-F1 surrogate and position-calibrated PPO. At inference time, the counterfactual matrix is discarded and the pipeline runs linearly along the factual streaming diagonal.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Streaming document chunks + empty initial memory"] --> B["Decoupled Streaming Memory Framework<br/>Trainable writer updates bounded memory<br/>Frozen reader evaluates memory utility"]
    B --> C["Long-Horizon Counterfactual Memory Gain<br/>Build upper-triangular counterfactual matrix<br/>Sum pre/post-rewrite gains over future targets"]
    C --> D["First-Order Micro-F1 Surrogate & Position-Calibrated PPO<br/>Linearize document F1 around memory-off anchor<br/>Normalize returns via position EMA & update policy"]
    D -->|Inference along factual diagonal only| E["Compact, reader-reusable memory writer"]
```

### Key Designs

**1. Decoupled Streaming Memory Framework: Isolating memory utility from reader co-adaptation**

Prior learned-memory methods such as MemAgent and HiMPO couple memory writing and downstream answering inside the same trainable model, which entangles memory quality with reader adaptation and often causes overfitting to a specific readout model or output format. MGPO separates the two roles completely: only the memory writer (Qwen3-8B in experiments) is trained, mapping the previous memory and current chunk to a replacement memory $m_t$ within budget $B$, while the downstream reader (frozen Qwen3-14B) remains completely fixed and maps any pair of memory state and target chunk to structured extraction outputs.

Because the reader, downstream target, and scoring function never change, any shift in utility $F_{t,j}$ on target chunk $c_j$ is attributable solely to the supplied memory state. This isolation makes paired counterfactual evaluation of adjacent memory states well-defined, prevents destructive interference on unrewarded diagnostic capabilities (such as typed mention extraction), and allows a single trained writer to transfer zero-shot to unseen reader families and scales.

**2. Long-Horizon Counterfactual Memory Gain: Stripping inherited utility via potential-based shaping**

Evaluating a rewrite only by its immediate post-rewrite score misses delayed utility and falsely credits the latest update for information already stored earlier. MGPO constructs an upper-triangular counterfactual matrix on each training trajectory: diagonal entries $F_{j,j}$ measure factual streaming utility, while off-diagonal entries $F_{t,j}$ ($t < j$) measure how well an earlier memory state $m_t$ supports a later target $c_j$ without further updates. Summing the pre- and post-rewrite utility differences across all current and future targets defines the Memory Gain for rewrite $t$:

$$MG_t = \sum_{j=t}^{N} (F_{t,j} - F_{t-1,j})$$

Since rewrite $t$ also shapes subsequent memory states, its return sums future gains as $G_t = \sum_{k=t}^N MG_k$. Defining the inherited utility already supported by the pre-rewrite memory over the remaining horizon as the potential $\Phi_t = \sum_{j=t}^{N} F_{t-1,j}$ (with $\Phi_{N+1} = 0$), Memory Gain takes the exact form of potential-based reward shaping, $MG_t = r_t^{\mathrm{fact}} + \Phi_{t+1} - \Phi_t$, which telescopes to $G_t = G_t^{\mathrm{fact}} - \Phi_t$. Because $\Phi_t$ depends only on the pre-rewrite history and remaining targets, it is conditionally independent of the sampled rewrite $m_t$, giving $\mathbb{E}[\psi_t \Phi_t] = 0$ and preserving the exact expected factual policy gradient ($\nabla_\theta J_{\mathrm{MG}} = \nabla_\theta J_{\mathrm{fact}}$). Without training a critic network, $\Phi_t$ acts as a counterfactual control variate that lowers finite-sample gradient variance by 24.9%.

**3. First-Order Micro-F1 Surrogate & Position-Calibrated PPO: Making document-level objectives additive and stable**

Document-level micro-F1 aggregates TP/FP/FN counts across all chunks nonlinearly and cannot be directly decomposed into chunk-wise utilities. MGPO first deterministically assigns each gold entity or relation to the earliest chunk where it becomes observable (masking previously attributed gold structures when scoring later chunks to prevent double counting), and then linearizes micro-F1 via a first-order Taylor expansion around the document-level counts $\mathbf{Q}_{\mathrm{off}}^{(a)}$ of the memory-off frozen reader. Using the resulting fixed task weights $\mathbf{w}^{(a)} = \nabla f(\mathbf{Q}_{\mathrm{off}}^{(a)})$, each counterfactual cell utility becomes $F_{t,j} = \sum_a \lambda_a \langle \mathbf{w}^{(a)}, \mathbf{q}_{t,j}^{(a)} \rangle$, achieving a Spearman correlation of $\rho = 0.988$ with exact document-level F1 gains on held-out trajectories.

To handle the systematic scale shift across stream positions—earlier rewrites span longer remaining horizons and thus accumulate larger return magnitudes—MGPO avoids expensive multi-trajectory group rollouts (as in GRPO). Instead, it maintains a position-specific historical exponential moving average (EMA) baseline $b(t)$ (pooling tail positions $t \ge 9$ into one shared bucket to prevent sparsity) and normalizes by a global EMA residual variance $\sigma^2$:

$$A_t = \frac{G_t - b(t)}{\sqrt{\sigma^2 + \varepsilon}}$$

Assigning this position-calibrated advantage $A_t$ to every token in rewrite $m_t$ with $1/L_t$ length normalization enables stable, single-trajectory ($G=1$) PPO optimization.

### A Worked Example
Consider a seven-chunk SciREX test paper on Online Hard Example Mining (OHEM) for object detection. Chunk 0 introduces the method (OHEM), metric (mAP), task (Object detection), and dataset (PASCAL VOC 2007). After reading chunk 0, the MGPO-trained writer distills these salient entities and their pairwise result relations into a compact JSON record, and then leaves the memory untouched through chunks 1–3, which discuss training algorithms and implementation details.

When streaming reaches chunk 3, the text mentions OHEM alongside the implementation framework Caffe, without repeating PASCAL VOC 2007. Without memory, the frozen reader falsely extracts two relations linking to the Caffe framework. Conditioned on the retained MGPO memory, however, the reader combines the locally observed OHEM mention with the persisted PASCAL VOC 2007 record from three chunks earlier, accurately predicting the gold OHEM–PASCAL VOC 2007 relation while ignoring the implementation distractor.

### Loss & Training
MGPO optimizes the writer with a token-level clipped PPO objective regularized by a low-variance KL penalty toward the reference policy $\pi_{\mathrm{ref}}$ ($\beta_{\mathrm{KL}} = 10^{-3}$, no entropy bonus):

$$J(\theta) = \mathbb{E}\left[\frac{1}{N}\sum_{t=1}^{N}\frac{1}{L_t}\sum_{l=1}^{L_t}\min\Big(\rho_{t,l}(\theta)A_t,\ \operatorname{clip}(\rho_{t,l}(\theta), 1-\epsilon_c, 1+\epsilon_c)A_t\Big)\right] - \beta_{\mathrm{KL}}\mathbb{E}\left[\hat{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})\right]$$

Training runs for 1 epoch on the SciREX training split with 4 documents per rollout batch, 1 sampled trajectory per document ($G=1$), equal task weights ($\lambda_{\mathrm{entity}} = \lambda_{\mathrm{relation}} = 0.5$), and undiscounted returns ($\gamma = 1$). Optimization uses AdamW (peak learning rate $10^{-6}$, 10 warmup steps, cosine decay to $10^{-7}$, gradient clipping at 1.0), PPO clip $\epsilon_c = 0.2$, and EMA decay $\alpha = 0.9$. In practice, counterfactual reader calls are evaluated only on sparse chunks that contain attributed gold targets (estimated with one temperature-sampled reader output), costing half the training FLOPs of GRPO-8 at the mean SciREX document length (6,346 tokens).

## Key Experimental Results

### Main Results
End-to-end document-level IE results on SciREX (in-domain, 66 test papers) and AIPAN-10K (zero-shot out-of-domain and cross-schema transfer on 50 long privacy policies, no retraining). All streaming methods use 1,024-token chunks and a 256-token memory budget (averaged over 4 runs; subscript `14B` swaps in the shared frozen Qwen3-14B reader):

| Method | SciREX Mem. Len | SciREX Entity Cluster F1 | SciREX Binary Relation F1 | AIPAN-10K Mem. Len | AIPAN-10K Entity Cluster F1 | AIPAN-10K Binary Relation F1 |
|--------|-----------------|--------------------------|---------------------------|--------------------|-----------------------------|------------------------------|
| Direct Readout | – | 39.2 | 16.5 | – | 34.5 | 13.5 |
| R1-RE | – | 50.6 | 21.7 | – | 7.9 | 1.2 |
| LightRAG | 256 | 37.4 | 15.4 | 253 | 38.8 | 21.0 |
| Mem0 | 213 | 45.6 | 22.9 | 236 | 35.4 | 21.3 |
| MemAgent | 62 | 49.9 | 19.2 | 200 | 21.4 | 4.4 |
| MemAgent$_{14\text{B}}$ | 64 | 50.9 | 24.9 | 202 | 28.2 | 2.2 |
| HiMPO | 256 | 43.3 | 16.5 | 256 | 13.5 | 1.9 |
| HiMPO$_{14\text{B}}$ | 256 | 37.7 | 15.0 | 256 | 23.2 | 1.4 |
| MGPO-base (untrained) | 202 | 37.8 | 15.5 | 241 | 38.4 | 21.3 |
| **MGPO (Ours)** | **43** | **51.3** | **26.5** | **168** | **39.2** | **22.9** |

Zero-shot reuse of the same 8B writer (trained solely with frozen Qwen3-14B) across six downstream readers spanning four model families on SciREX (mean ± std over 4 runs):

| Setting | Reader | No Memory Cluster F1 | No Memory Relation F1 | MGPO Cluster F1 | MGPO Relation F1 |
|---------|--------|----------------------|-----------------------|-----------------|------------------|
| Coupled | Self (8B) | 44.7 ± 0.2 | 17.5 ± 0.8 | 44.9 ± 1.0 | 20.1 ± 1.4 |
| Decoupled | Qwen3-8B | 34.3 ± 0.2 | 12.8 ± 0.6 | **44.5 ± 1.0** | **20.4 ± 1.1** |
| Decoupled | Qwen3-14B (train) | 40.0 ± 0.8 | 18.0 ± 0.6 | **51.3 ± 0.9** | **26.5 ± 1.3** |
| Decoupled | Qwen3-32B | 45.2 ± 0.2 | 21.5 ± 0.5 | **50.7 ± 1.3** | **27.0 ± 1.4** |
| Decoupled | Llama3.1-8B | 34.5 ± 1.4 | 12.9 ± 0.9 | **41.5 ± 0.9** | **18.3 ± 0.6** |
| Decoupled | Nemo-12B | 39.3 ± 0.8 | 17.1 ± 0.6 | **42.0 ± 0.8** | **19.3 ± 1.1** |
| Decoupled | Phi-4-14B | 38.3 ± 0.5 | 15.2 ± 0.9 | **46.6 ± 0.4** | **23.7 ± 0.6** |

### Ablation Study
Position-EMA ($G=1$) versus group-relative GRPO ($G=8$) under the identical Memory Gain objective on SciREX:

| Config | $G$ | Mem. Tokens | Reader Calls / Doc | GPU-Hours | Peak Mem (GiB) | Entity Cluster F1 | Binary Relation F1 |
|--------|-----|-------------|--------------------|-----------|----------------|-------------------|--------------------|
| MGPO-base | – | 202 | – | – | – | 37.8 ± 0.4 | 15.5 ± 0.4 |
| MGPO-GR (GRPO) | 8 | 72 | 50.7 | 142.0 | 198.4 | 45.5 ± 0.5 | 20.1 ± 0.3 |
| **MGPO-EMA (Ours)** | **1** | **43** | **8.3** | **26.9** | **192.5** | **51.3 ± 0.9** | **26.5 ± 1.3** |

Inference-time sensitivity to memory budget and chunk size (evaluating the model trained at 1,024-token chunks and 256-token memory):

| Memory Budget | Chunk Size | Entity Cluster F1 | Binary Relation F1 | Note |
|---------------|------------|-------------------|--------------------|------|
| 64 | 1024 | 50.8 ± 0.4 | 26.1 ± 0.7 | Minimal drop even at 1/4 budget |
| 128 | 1024 | 51.3 ± 1.2 | 26.4 ± 1.6 | Matches default 256 budget |
| 256 (train) | 1024 | 51.3 ± 0.9 | 26.5 ± 1.3 | Default training configuration |
| 512 | 1024 | 51.5 ± 0.7 | 26.7 ± 0.8 | Slight further gain |
| 256 | 512 | 47.9 ± 0.7 | 24.8 ± 0.4 | Shorter chunks lose local context |
| 256 | 2048 | 51.2 ± 0.5 | **28.0 ± 0.6** | Peak relation extraction F1 |
| 256 | 4096 | 49.8 ± 0.5 | 25.3 ± 0.5 | Slight drop on oversized chunks |

### Key Findings
- **Long-horizon counterfactual credit drives the gains**: In the credit-assignment ablations (Figure 4), Full (MGPO) is the only variant that consistently beats No Memory on both entity clustering and binary relation extraction. Even though Factual optimizes the same expected objective, omitting the pre-rewrite counterfactual baseline causes a clear drop, while Myopic (current-target delta only) and Terminal (document-end score only) fail to reward delayed utility; stratified by evidence distance, MGPO yields its sharpest precision advantage across distant chunks.
- **Aggressive, selective memory compression**: Relative to the unoptimized MGPO-base policy, MGPO shrinks average SciREX memory length from 202 to 43 tokens (-78.7%), and tightening the inference budget to 64 tokens costs only 0.4–0.5 F1, confirming that the policy retains high-marginal-value facts rather than verbose summaries.
- **Single-trajectory Position-EMA outperforms GRPO**: Under the same Memory Gain reward, MGPO-EMA ($G=1$) beats MGPO-GR ($G=8$) by +5.8 entity cluster F1 and +6.4 binary relation F1 while cutting total training compute from 142.0 to 26.9 GPU-hours (~5.3x faster).
- **Cross-domain and long-context transfer**: Without any adaptation, the SciREX-trained writer outperforms all baselines on AIPAN-10K privacy policies (where R1-RE, MemAgent, and HiMPO suffer from repetition and JSON format violations) and improves over MGPO-base on BABILong QA3 and several QA5 settings up to 128K context.

## Highlights & Insights
- **Pinpointing "inherited utility" as a core bottleneck**: The paper identifies why high state utility does not equal high rewrite value and empirically shows that pre- and post-rewrite utilities track each other closely once memory is populated, making the credit-assignment problem immediately concrete.
- **Clean equivalence between counterfactual differences and potential shaping**: Showing that summing upper-triangular counterfactual differences $MG_t$ equals exact potential-based shaping $r_t^{\mathrm{fact}} + \Phi_{t+1} - \Phi_t$ guarantees zero policy-gradient bias while delivering a critic-free control variate that cuts gradient variance by 24.9%.
- **Transferable memory-off linearization trick**: Approximating a non-additive global metric like micro-F1 via a first-order Taylor expansion around the memory-off reader ($\rho = 0.988$) is a general recipe applicable to other global metrics (such as ROUGE, BLEU, or graph-matching F1) in step-level RL.
- **Plug-and-play memory via writer-reader decoupling**: Freezing the downstream reader both preserves unrewarded extraction skills (retaining 44.3 typed-mention F1 vs. 23.5 for MemAgent) and enables a single lightweight 8B writer to boost stronger or heterogeneous models such as Qwen3-32B, Phi-4-14B, and Llama3.1-8B.

## Limitations & Future Work
- **First-order pairwise attribution misses multi-rewrite synergies**: As noted in Appendix G, when downstream utility only materializes after several complementary updates, MGPO credits the rewrite where utility becomes observable rather than distributing coalitional credit (e.g., via Shapley-style attribution) across earlier enabling rewrites, even though earlier actions still receive indirect credit through $G_t$.
- **Dependence on chunk-aligned supervision and quadratic training matrix**: While inference is linear, training requires deterministic rules to map global labels to earliest observable chunks and evaluates an $O(N^2)$ counterfactual matrix over annotated chunks, limiting direct use on documents well beyond 16K tokens or open-ended dialogues without chunk-level temporal anchors.
- **Single-sample utility noise and single-domain training**: Training estimates each $F_{t,j}$ from a single temperature-sampled reader decoding (though 85% of credit mass lies above the 95th-percentile noise floor), and all RL training is performed solely on SciREX with an 8B writer; testing stability under noisier open-domain tasks and multi-reader ensembles remains open.

## Related Work & Insights
- **vs MemAgent / HiMPO / MEM1**: Prior RL memory systems also learn bounded textual memory, but typically couple writing with answering or rely on terminal/hindsight heuristics that suffer from format collapse and repetition under domain shift (AIPAN-10K). MGPO trades the requirement of chunk-evaluable training targets for cleaner counterfactual attribution, higher compression, and strong cross-model reuse.
- **vs COMA / Difference Rewards**: Counterfactual credit assignment in multi-agent RL marginalizes out an agent's action to isolate its contribution from teammates. MGPO adapts this principle to temporal credit over persistent state in single-agent streaming tasks, using the pre-rewrite memory as the counterfactual baseline and linking it formally to potential-based shaping (Ng et al., 1999).
- **vs LightRAG / Mem0**: External retrieval stores require no training and transfer reliably, but inject 200+ tokens of redundant context into the reader without distilling cross-chunk relational structure. MGPO achieves higher F1 with far shorter memories both in-domain and out-of-domain, and could complement external stores as a learned memory compressor.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Clearly diagnoses inherited utility in persistent memory learning and unifies long-horizon counterfactual evaluation with exact potential-based shaping.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers in-domain, cross-domain, six heterogeneous readers, 128K QA, gradient variance, surrogate fidelity, and FLOP/memory analysis; training on additional domains would make it even stronger.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, clean theoretical proofs, and informative diagnostics and case studies that show how credit reshapes memory rewrites.
- Value: ⭐⭐⭐⭐⭐ Establishes a high-signal, low-cost, and reusable paradigm for optimizing persistent LLM memory, with transferable linearization and counterfactual control-variate techniques.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](../../NeurIPS2026/llm_agent/meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](../../NeurIPS2026/llm_agent/group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[ICLR 2027\] RPMem: Learning Long-Term Recurrent Parametric Memory Across Sessions for LLM Agents](rpmem_learning_long-term_recurrent_parametric_memory_across_sessions_for_llm_age.md)
- [\[ICLR 2027\] Emergent Collusion in Long-Horizon LLM Agent Interaction](emergent_collusion_in_long-horizon_llm_agent_interaction.md)
- [\[ICLR 2026\] MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents](../../ICLR2026/llm_agent/mem1_learning_to_synergize_memory_and_reasoning_for_efficient_long-horizon_agent.md)

</div>

<!-- RELATED:END -->

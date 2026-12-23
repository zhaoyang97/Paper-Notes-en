---
title: >-
  [Paper Note] Controlled Memory Interference in Continual LLM Agents
description: >-
  [AAAI 2027][LLM Agent][Long-term memory] Paired memory histories distinguish target retrieval from state adoption, and in-domain augmentation improves answer success on noisy updates.
tags:
  - AAAI 2027
  - LLM Agent
  - Long-term Memory
  - Memory Interference
  - Adaptive Retrieval
content_hash: 32607f01bc265663
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/controlled_memory_interference_in_continual_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/controlled_memory_interference_in_continual_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Controlled Memory Interference in Continual LLM Agents

**Conference**: AAAI 2027 (acceptance reported by the authors, not independently verified)  
**arXiv**: [2608.07622](https://arxiv.org/abs/2608.07622)  
**Area**: LLM Agent  
**Keywords**: long-term memory, continual agents, memory interference, adaptive retrieval, state updates  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/controlled_memory_interference_in_continual_llm_agents/](https://en.papernotes.org/AAAI2027/llm_agent/controlled_memory_interference_in_continual_llm_agents/)  

## TL;DR

CMI uses paired long-term memory histories to separate memory quantity from relationships among records, finds that interference can suppress adoption of valid updates in continual agents, and improves the point estimates for noisy-update answer success across five sources by adding diagnostic cases to in-domain selector training.

## Background & Motivation

Continual agents store experiences across sessions outside their model parameters. Systems such as MemGPT address how historical records survive a limited context window, while lexical or semantic ranking determines which records to read on the current turn. When a user's preference changes, however, the old and new records can both be highly relevant: they answer the same question but cannot both represent the current state.

Answer accuracy alone cannot distinguish several possibilities: the history might be too long, too many similar records might compete, or the model might see the valid record but still choose the wrong state. Recall alone can also mislead: a value-equivalent copy can support a correct answer without showing that the system found the designated original record. Comparing histories while holding the question and expected answer fixed lets these phenomena be examined separately.

**Core idea**: turn one state-update case into paired memory histories, locate failures with separate record- and answer-level measures, and use some of the resulting histories to train a lightweight retrieval selector.

## Method

### Overall Architecture

CMI first builds **paired histories** from cases with recoverable state changes, then uses a **two-stage diagnostic** to measure whether designated evidence enters context and whether the answer adopts the valid state. The paired histories also serve a separate training purpose: **adaptive retrieval** learns to mix lexical and dense retrieval; at inference time it passes the highest-ranked records to a separate answer model, which outputs the state that should currently apply.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Case with historical evidence"] --> B["Paired histories"]
    B -->|Offline evaluation| C["Two-stage diagnostic"]
    B -->|Training supervision| D["Adaptive retrieval"]
    Q["Inference: query and memories"] --> D
    D -->|Return top three records| E["Answer model selects a state"]
```

### Key Designs

**1. Paired Histories: change the history, not the question**

CMI accepts only cases where historical evidence identifies an old state distinct from the current one. It uses the original question to determine the target state and necessary context, then builds different histories on that base. Paired variants for a base case preserve the query, target state, and expected decision; the TravelPlanner composition experiment also fixes the designated target record and its input position. The load-growth study has weaker controls: supporting records and their positions may change as history grows, so it is not equivalent to changing only a counter.

The load experiment tracks accumulation from $L_0$ to $L_6$. The composition experiment compares matched neutral, unrelated, repeated-history, and same-slot conflict conditions at the same budgets of $0,2,4,8$ additional records. In TravelPlanner's update probe, repeated records carry the current value but have different record IDs. This tests evidence identity rather than introducing an incorrect answer. The study also measures whether agents reject invalid states; this note discusses state reliability without detailing the construction of that probe. Plasticity measures adoption of valid persistent updates, whereas stability measures retention of an established state when newer evidence is context-specific. These are distinct tasks, not outcomes that must move in opposite directions.

**2. Two-stage Diagnostic: distinguish not finding the target from not using it**

Records are divided by their role in the current decision: targets, relevant but inapplicable competitors, and other background records. Target recall is the fraction of cases with at least one target in the top $k$; co-exposure is the fraction with both a target and a competitor in that set. Preference Ordering requires a retrieved target to rank above every retrieved competitor; if there is no retrieved competitor, retrieving a target suffices. Mean reciprocal rank (MRR) uses the full rank of the highest-ranked target, even beyond the top $k$, and assigns zero when it has no rank.

In the composition diagnostic, $T=1$ means the designated target record appears in the retrieval context, and $A=1$ requires both that condition and a correct expected answer. Therefore:

$$
\Pr(A=1)=\Pr(T=1)\Pr(A=1\mid T=1).
$$

This is not a decomposition of ordinary answer accuracy: answering correctly from a value-equivalent copy alone does not count as $A=1$. Answers can also be inspected under co-exposure, but different retrievers may leave different subsets of cases with target hits. Conditional success helps locate the observed failure without establishing a causal effect of an intervention on the model. The training comparison instead uses an answer-level criterion: selecting the expected state without adopting a competing state, with no designated-record ID requirement.

**3. Adaptive Retrieval: let lexical and dense signals contribute at different weights for each case**

The authors implement lexical retrieval with BM25 and dense retrieval with native 4096-dimensional Qwen3-Embedding-8B vectors and cosine similarity. They also test fixed fusion and reciprocal rank fusion. Interference-Aware Adaptive Retrieval (IAAR) leaves the encoders unchanged and uses a lightweight random forest to choose a lexical weight $\alpha\in\{0,0.25,0.5,0.75,1\}$. It weights the two normalized record scores by $\alpha$ and $1-\alpha$, ranks the full candidate collection, and returns the top 3. The endpoints are pure dense and pure lexical retrieval, respectively.

Training labels compare the utility of candidate weights, favoring weights that retrieve the target, avoid competitors, and rank the target high. At inference time the selector uses only observable features such as score margins, retrieval entropy, lexical overlap, semantic similarity, duplicate density, and cross-retriever agreement; it does not see gold role labels. The training comparison fixes the model, features, development protocol, and test cases and changes only whether CMI paired examples are included in training. The selector changes what the answer model sees; it does not decide which state is currently valid on the model's behalf.

## Key Experimental Results

### Main Results

TravelPlanner composition diagnostic (paper Tables 1–2): results after adding 8 records. All conditions share count-0 baselines of 0.84 plasticity and 0.92 stability. Conditional success is the fraction of expected answers among cases where the designated record appears in context.

| Retrieval | Memory relationship | Plasticity | Stability | Target Recall@3 | Conditional success |
|---|---|---:|---:|---:|---:|
| Lexical | Matched neutral | 0.84 | 0.92 | 1.00 | 0.840 |
| Lexical | Unrelated | 0.82 | 0.92 | 1.00 | 0.820 |
| Lexical | Repeated history | 0.50 | 0.92 | 0.66 | 0.758 |
| Lexical | Same-slot conflict | 0.34 | 0.88 | 0.34 | 1.000 |
| Dense | Matched neutral | 0.80 | 0.84 | 0.92 | 0.870 |
| Dense | Unrelated | 0.66 | 0.90 | 0.82 | 0.805 |
| Dense | Repeated history | 0.38 | 0.92 | 0.48 | 0.792 |
| Dense | Same-slot conflict | 0.40 | 0.54 | 0.54 | 0.741 |

Under same-slot conflict with lexical retrieval, Target Recall@3 is only 0.34 but conditional success is 1.000, so the low score primarily reflects targets missing from context. In contrast, dense retrieval under same-slot conflict hits the designated ID in 27/50 cases and answers correctly in 20/27 of those hits. This condition shows both a retrieval bottleneck and decision errors after retrieval.

### Ablation Study

Training-data comparison (paper Table 4): each source is fitted separately and tested in-domain. The intervals use paired bootstrapping clustered by base case. Answer columns cover noisy updates only, not the full test set.

| Source | Target Recall@3 change | MRR change | Answer success: clean-only → CMI augmentation | Answer change (95% CI) |
|---|---:|---:|---:|---|
| TravelPlanner | +0.457 | +0.252 | 0.386 → 0.686 | +0.300 [0.129, 0.486] |
| PERMA | +0.443 | +0.168 | 0.386 → 0.829 | +0.443 [0.243, 0.643] |
| LongMemEval | +0.114 | +0.041 | 0.886 → 1.000 | +0.114 [0.029, 0.214] |
| HorizonBench | +0.414 | +0.135 | 0.514 → 0.929 | +0.414 [0.243, 0.600] |
| MEME Tracking | +0.614 | +0.426 | 0.314 → 0.929 | +0.614 [0.429, 0.757] |

PERMA retains text-input overlap despite grouping by base ID: 7 of the 70 noisy-update questions overlap with training inputs, so its row is descriptive evidence only. Each source also has matched clean, valid-update, and stable-retention tests. The authors report no decrease in those answer-success point estimates, which does not establish statistical equivalence.

### Key Findings

- Growth with background memories alone does not produce monotonic degradation on TravelPlanner: from $L_0$ to $L_6$, mean plasticity goes from 0.510 → 0.455 and stability from 0.200 → 0.290; plasticity bottoms out around $L_4$ before recovering. The baselines and scoring should not be conflated with those of the composition diagnostic.
- Repeated history improves stability with neither retriever. Same-slot conflict under dense retrieval even reduces stability from 0.92 to 0.54. The results therefore do not support a universal stability–plasticity trade-off.
- In-domain augmentation improves target inclusion and rank more consistently than Preference Ordering, and competing records still enter context frequently. Figure 5 also shows that a selector trained with the Qwen backend can underperform fixed fusion when switched to another encoder. In-domain gains do not show that recalibration is unnecessary.

## Highlights & Insights

- Paired histories make the same question under different histories directly comparable. At the same number of additions, changes in relationships explain more than history length alone.
- Separating record identity from state value gives both storage and answering components useful measures. If a product only needs the correct current preference, it should retain a value-level measure; if it also needs traceability, it can set a separate recall threshold for designated evidence.
- Clustering intervals by base case fits the design better than treating every variant as an independent sample. Variants share the same state change and should not count as independent confirmations.

## Limitations & Future Work

- Source cases require a recoverable old state and supporting evidence. The setup does not cover conversations where the current state is indeterminate, and transformed tasks are not native leaderboard evaluations of the sources.
- The answer model and scoring vary across protocols, so absolute success rates cannot be directly compared across all experiments. Retrieval has a fixed top-3 budget, and the findings do not establish outcomes for arbitrary budgets or long-term deployment.
- PERMA illustrates why ID-based deduplication is insufficient. Future work could check queries and ordered memory texts for overlap before splitting, then report the contribution of equivalent-value copies separately from the ability to trace the original record.
- Figures and conclusions are drawn primarily from the main text of arXiv v2. Full appendix scoring rules and security stress-test procedures are not reproduced here.

## Related Work & Insights

- **vs MemoryArena / LongMemEval**: The source benchmarks evaluate cross-session memory. CMI uses their cases with recoverable state changes for paired diagnosis rather than replacing their aggregate scores.
- **vs EWC and experience replay**: These continual-learning approaches address forgetting in model parameters. CMI studies how externally stored records compete for retrieval and use at inference time, which can occur even when the answer model's parameters do not change.

## Rating

- Novelty: 4/5. Combines relationships among states with designated record identity in a paired diagnostic.
- Experimental Thoroughness: 4/5. Covers five sources and multiple encoders, but in-domain evaluation and input overlap limit interpretation.
- Writing Quality: 4/5. Distinguishes record- and answer-level measures, though readers must track different protocol baselines.
- Value: 4/5. Useful for regression testing continual-agent memory, not a general state-conflict resolver.

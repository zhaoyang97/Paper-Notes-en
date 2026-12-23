---
title: >-
  [Paper Note] Understanding the Core: Generative Temporal-Hierarchical Behavior Modeling for Recommendation
description: >-
  [AAAI 2027][Recommender Systems][Generative Retrieval] GAMER models the deepest states of local behavior chains and improves core-behavior item retrieval on ShortVideoAD.
tags:
  - AAAI 2027
  - Recommender Systems
  - Multi-Behavior Recommendation
  - Generative Retrieval
  - Temporal-Hierarchical Attention
content_hash: 4069351881148dbf
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/recommender/understanding_the_core_generative_temporal-hierarchical_behavior_modeling_for_re/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/recommender/understanding_the_core_generative_temporal-hierarchical_behavior_modeling_for_re/) for clean math rendering, diagrams, and cross-venue search.

# Understanding the Core: Generative Temporal-Hierarchical Behavior Modeling for Recommendation

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2511.03155](https://arxiv.org/abs/2511.03155)  
**Code**: [https://github.com/wzf2000/GAMER](https://github.com/wzf2000/GAMER)  
**Area**: Recommender Systems  
**Keywords**: multi-behavior recommendation, generative retrieval, temporal-hierarchical attention, core behavior, conversion rate prediction  
**Web**: [https://en.papernotes.org/AAAI2027/recommender/understanding_the_core_generative_temporal-hierarchical_behavior_modeling_for_re/](https://en.papernotes.org/AAAI2027/recommender/understanding_the_core_generative_temporal-hierarchical_behavior_modeling_for_re/)  

## TL;DR

GAMER compresses local interactions into chronological states with behavior depths, then uses behavior-conditioned decoding to generate items; on ShortVideoAD core-behavior retrieval with semantic IDs, it improves HR@10 and NDCG@10 by 22.13% and 33.73% relative to MBGen.

## Background & Motivation

Sequential recommendation seeks items likely to trigger a target behavior, yet the feedback most closely aligned with that goal is often the scarcest. In ShortVideoAD, the median training prefix contains only 5 conversions but 96 consolidated events across behavior levels. Keeping only conversions discards much of the evidence about changing interests; flattening plays, clicks, and conversions gives each stage of the same interaction with an item its own position. The model may learn to copy an item from a neighboring position instead of inferring preferences from earlier sessions.

MBGen already conditions item generation on behavior, but a behavior label alone does not specify how historical events relate across depths. GAMER does not try to turn every historical interaction into a strong signal for the target behavior. It retains shallow behaviors for coverage, incorporates behavior depth into context aggregation, and uses the requested behavior marker to select the kind of items to generate. **Core Idea**: Keep only the deepest state of each local interaction chain, use causal attention across behavior depths to read the history, and generate item IDs for the requested behavior.

## Method

### Overall Architecture

The input is a chronological history of items and behaviors. Chain-State Consolidation serializes each state as one behavior marker and a group of item codes. An 8-layer Qwen3 decoder uses Temporal-Hierarchical Attention in layers 2–5 and a Position-Routed Feed-Forward Network to distinguish token roles within a group. Behavior-Conditioned Readout either generates items for a requested behavior or estimates conversion probability for a supplied candidate. Pretraining separately applies autoregressive supervision at item-code positions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-behavior history"] --> B["Chain-State Consolidation"]
    B --> C["Temporal-Hierarchical Attention"]
    C --> D["Position-Routed<br/>Feed-Forward Network"]
    D --> E["Behavior-Conditioned Readout"]
    E -->|Requested behavior| F["Recommended items"]
    E -->|Supplied candidate| G["Conversion probability"]
    D -.->|Pretraining only| H["Item-code supervision"]
```

### Key Designs

**1. Chain-State Consolidation: Remove redundant positions for successive stages**

GAMER orders the deepest states of local interaction chains chronologically and, at inference time, autoregressively generates IDs that map back to candidate items for a specified behavior. In e-commerce data, it merges adjacent events only when they concern the same item and strictly increase in depth. The last event's type and timestamp represent the chain; an equal-depth event, a decrease in depth, or a change of item starts a new chain. Collecting and adding to cart can occupy the same depth but remain distinct types, and users need not pass through every level. Merging precedes sessionization and imposes no time limit.

Each ShortVideoAD exposure has one timestamp and cumulative behavior flags, so GAMER selects the deepest flagged behavior and orders it by exposure time. Independent exposures to the same item remain separate. Each state consists of a behavior marker and several item codes: ShortVideoAD provides fixed semantic IDs (SIDs) derived from pretrained embeddings and also tests chunked item IDs (CIDs); the public datasets use only CIDs. Consolidation reduces copying within a local chain; it does not prevent recommending an item that appeared in an independent earlier interaction.

**2. Temporal-Hierarchical Attention: Let depth shape aggregation without limiting visibility**

Each token inherits the behavior type and depth of its behavior–item group. Attention adds separate learned behavior-type embeddings to queries, keys, and values, allowing the same item at different depths to be read differently. A fixed depth-pair bias is then added to the attention scores, where $c_i$ and $c_j$ are the query and key depths, respectively:

$$
[R_{\mathrm{soft}}]_{ij}=0.05\min(c_i-c_j,0).
$$

Only a shallower query reading a deeper key is penalized, by 0.05 per level of difference. Core-behavior queries receive neither a bonus nor a penalty based on the key's depth. The bias is frozen and shared across heads. It neither reveals positions blocked by the causal mask nor blocks any causally visible pair. A SiLU gate derived from the current hidden state modulates the attention output. This is not a hard funnel: deep behavior can use shallow evidence, but the learned projections still determine which evidence matters.

**3. Position-Routed Feed-Forward Network: Distinguish the behavior marker from each code position**

The behavior marker specifies the requested or observed feedback type, while the item-code tokens identify the item jointly. The model selects a feed-forward network (FFN) by fixed group position rather than learning to route experts from hidden states. The behavior marker goes directly to its dedicated FFN. Each item-code state is concatenated with its inherited behavior embedding before its position-specific FFN updates it. This assigns different parameters to different code positions without treating the same position identically across engagement depths. Positions within each group still follow causal order.

**4. Behavior-Conditioned Readout: Separate candidate generation from candidate scoring**

Retrieval and conditional generation share the pretrained checkpoint without task-specific fine-tuning. The decoder takes a requested behavior appended to the fixed history, generates item codes token by token, and maps valid codes back to items. Requesting the deepest behavior yields core-behavior retrieval. Retrieval uses constrained decoding over the full item catalog with a beam size of 20. The target is defined by the chain's final depth: an intermediate click in a conversion chain is not also a click-generation target.

Conversion rate (CVR) prediction instead starts with a supplied candidate. A fixed conversion marker and the candidate SID are appended to the history. A linear classifier followed by a sigmoid reads the final SID hidden state. Positive and negative candidates receive the same marker, so it does not encode the label; reading the last code position gives the classifier access to the entire candidate code and the preceding history. Generation asks which items to recommend, whereas the response head asks whether a given candidate will convert.

### A Worked Example

Consider abstract items A and B. If an exposure to A ends in conversion and an exposure to B stops at play, the sequence keeps A's conversion state and B's play state without adding a separate click state for A. When a conversion request is appended, both earlier states can provide evidence, and the core query does not apply a depth bias against B's shallow state.

For CVR, the decoder is given the code of the candidate to score rather than asked to generate the next item. The fixed conversion marker remains the same, but the output is now a conversion probability for that candidate. This is a data-flow illustration, not an experimental record.

### Loss & Training

Pretraining concatenates the training sessions into a chronological prefix for each user. Every retained item-code token receives autoregressive negative log-likelihood supervision from the preceding tokens in that prefix. Behavior markers provide context but are not prediction targets. Core-behavior tokens therefore receive no special loss weight, and shallow behaviors still train the same decoder.

The default adds 4 randomly thinned views per original sequence. View $a$ uses a base drop ratio of $a/4$ and randomly drops a fraction $(a/4)/(\ell+1)$ of non-core events at zero-indexed depth $\ell$; core events and the relative order of retained events are preserved. This varies context sparsity without changing how retained tokens are supervised. Aligned generative models select checkpoints by core-behavior NDCG@10 on validation sessions. End-to-end CVR fine-tuning uses binary cross-entropy, while the frozen probe trains only the 257-parameter linear head.

## Key Experimental Results

### Main Results

Each user's final session is used for testing, the penultimate session for validation, and all others for training. Only sessions strictly earlier than the target session are available as history. HR@10 checks whether the top 10 contain at least one target, Recall@10 measures the fraction of targets retrieved, and NDCG@10 discounts hits by position and normalizes the score. Pooled conditional generation micro-averages over eligible user–behavior pairs rather than weighting behaviors equally.

| Dataset / Task | Metric | Ours | Best reported baseline |
|---|---|---|---|
| ShortVideoAD core retrieval (SID) | HR@10 / NDCG@10 | 0.1981 / 0.0900 | MBGen (SID): 0.1622 / 0.0673 |
| ShortVideoAD core retrieval (CID, matched codes) | HR@10 / NDCG@10 | 0.1803 / 0.0771 | MBGen (CID): 0.1531 / 0.0635 |
| Tmall core retrieval (CID) | HR@10 / NDCG@10 | 0.5851 / 0.4864 | TIGER: 0.5810 / 0.4688 |
| JData core retrieval (CID) | HR@10 / NDCG@10 | 0.7261 / 0.5503 | MB-STR / TIGER: 0.6522 / 0.4800 |
| ShortVideoAD play-conditioned generation (SID) | HR@10 / NDCG@10 | 0.2272 / 0.0741 | MBGen (SID): 0.1927 / 0.0601 |
| ShortVideoAD click-conditioned generation (SID) | HR@10 / NDCG@10 | 0.1654 / 0.0705 | MBGen (SID): 0.1309 / 0.0556 |
| ShortVideoAD pooled conditional generation (SID) | HR@10 / NDCG@10 | 0.2121 / 0.0756 | MBGen (SID): 0.1774 / 0.0603 |

Results come from Tables 2–3 of the paper. The matched CID row compares only models using the same item encoding. On ShortVideoAD SID core-behavior retrieval, GAMER raises NDCG@10 from MBGen's 0.0673 to 0.0900, a reported relative improvement of 33.73%. This row is also the conversion-conditioned generation result in Table 3, not independent validation. The paper applies paired user-level significance tests to nine primary comparisons with Holm correction. These tests measure differences across users in a single training run, not variation across training seeds.

| ShortVideoAD CVR prediction (Table 4) | AUC | PR-AUC | GAUC |
|---|---:|---:|---:|
| Cold start (same architecture, no generative pretraining) | 0.7548 | 0.2548 | 0.5043 |
| Frozen probe | 0.7812 | 0.2339 | 0.6183 |
| Full fine-tuning | 0.8129 | 0.2960 | 0.6224 |

GAUC computes AUC separately for users with both positive and negative candidates, then weights the results by candidate count. Full fine-tuning improves AUC by 0.0581 over the matched cold start. The frozen probe, however, has lower PR-AUC than that cold-start control, so head-only transfer does not improve every metric.

### Ablation Study

| ShortVideoAD (SID, Table 5) | Conversion NDCG@10 | Pooled NDCG@10 |
|---|---:|---:|
| Standard Qwen3 decoder, augmentation factor 4 | 0.0714 | 0.0641 |
| GAMER, augmentation factor 0 | 0.0833 | 0.0707 |
| GAMER, augmentation factor 2 | 0.0861 | 0.0733 |
| GAMER, augmentation factor 4 (default) | 0.0900 | 0.0756 |
| GAMER, augmentation factor 8 | 0.0930 | 0.0765 |
| Without behavior-aware Q/K/V, augmentation factor 4 | 0.0897 | Not reported |
| Shared FFN, augmentation factor 4 | 0.0812 | Not reported |
| Without soft hierarchy prior, augmentation factor 4 | 0.0873 | 0.0750 |

### Key Findings

- Sharing the FFN causes the largest conversion NDCG@10 drop among the three component ablations. The estimated parameter counts are 32.27M for GAMER and 13.90M for the standard decoder, so these results do not attribute all gains to hierarchy modeling.
- Augmentation factor 8 gives the highest scores but increases the number of training sequences per user from the default 5 to 9. Factor 4 is a trade-off between quality and training volume, not the peak-scoring setting.
- The paper also reports an online advertising ranking A/B test. On traffic exposed to the model, conversions and advertising spend increased by 2.107% and 2.189% relative to control. These are aggregate ranking-system results, not offline retrieval gains.

## Highlights & Insights

- Separate what provides historical evidence from what the model is asked to retrieve. Shallower chain states can inform the decoder without defining the target set for core retrieval.
- Data representation and evaluation splits address different leakage paths. Consolidation removes the shortcut of copying an adjacent event within a local chain, while holding out the entire session keeps other observed states in that session out of the history.
- Generation and scoring share the item-code interface but require different evidence. Hit rate evaluates candidate generation, while the matched cold-start control tests more directly whether pretrained representations help predict responses.

## Limitations & Future Work

- Application rules define the hierarchy in advance, and each dataset has a unique deepest type. Multiple request conditions could replace a single core behavior when goals are equally important or depth does not align with preference.
- E-commerce consolidation imposes no time limit, so distant adjacent events may be merged into one state. Advertising flags also lack separate timestamps for each stage. Comparing merge windows could test sensitivity to this assumption.
- The main results use a single training seed. Differences in decoder or component capacity limit causal attribution. Parameter-matched controls, reruns with multiple seeds, and results stratified by history sparsity would strengthen the interpretation.
- The appendix also reports CTR. The frozen probe's AUC is 0.7075, below the cold-start result of 0.7396. Frozen transfer gains in CVR should not be generalized to every response target.

## Related Work & Insights

- **vs TIGER**: TIGER casts retrieval as semantic-code generation. GAMER asks how behaviors of different depths can form the context for generation. The Tmall HR@10 gap is small, so large gains are not guaranteed from modeling multiple behaviors.
- **vs MBGen**: Both generate items conditioned on behavior. GAMER adds local chain endpoints and explicit depth biases to sequence modeling. Matched-CID results show that the gap is not limited to SIDs, but the comparison does not match all factors such as capacity and history length.

## Rating

- Novelty: 4/5. Combines the deepest states of local chains with a soft hierarchy bias in generative recommendation.
- Experimental Thoroughness: 4/5. Covers three datasets and several tasks but lacks multi-seed and parameter-matched controls.
- Writing Quality: 4/5. The target sets and histories are clearly defined, and the main results can be cross-checked against the appendix.
- Value: 4/5. Offers a reusable representation and evaluation protocol for settings with sparse core feedback.

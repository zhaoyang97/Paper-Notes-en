---
title: >-
  [Paper Note] Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective
description: >-
  [AAAI 2027][Recommender Systems][Semantic Tokens] TRM replaces query and item IDs with behavior-aligned tokens, improving click AUC while reducing sparse storage in personalized video search.
tags:
  - AAAI 2027
  - Recommender Systems
  - Semantic Tokens
  - Hybrid Tokenization
  - Scaling Laws
content_hash: 689c0a94e9619b01
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/recommender/semantic_tokens_beat_ids_in_large_ranking_models_a_scaling_law_perspective/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/recommender/semantic_tokens_beat_ids_in_large_ranking_models_a_scaling_law_perspective/) for clean math rendering, diagrams, and cross-venue search.

# Semantic Tokens Beat IDs in Large Ranking Models: A Scaling Law Perspective

**Conference**: AAAI 2027  
**arXiv**: [2601.22694](https://arxiv.org/abs/2601.22694)  
**Area**: Recommender Systems  
**Keywords**: personalized search ranking, semantic tokens, collaborative signals, hybrid tokenization, scaling laws  
**Web**: [https://en.papernotes.org/AAAI2027/recommender/semantic_tokens_beat_ids_in_large_ranking_models_a_scaling_law_perspective/](https://en.papernotes.org/AAAI2027/recommender/semantic_tokens_beat_ids_in_large_ranking_models_a_scaling_law_perspective/)  

## TL;DR

TRM replaces item and query IDs with behavior-aligned semantic tokens and their frequent combinations, using token prediction to support behavior scoring; on video search logs, TRM-RankMixer improves click AUC by 0.65% relative to the 7M DLRM-MLP, with a reported 72% reduction in sparse storage.

## Background & Motivation

In rankers such as DLRM, each item or query ID has its own trainable embedding. This design can memorize fine-grained feedback for popular content, but it does not explicitly transfer experience from one video to another similar one. Short videos continually enter and leave the catalog, and rare queries receive little feedback. Even if the dense network responsible for feature interactions grows, the sparse inputs keep changing, so extra capacity does not necessarily make better use of past experience.

Semantic tokens address this by mapping items into shared codebooks, but the granularity of the discretization determines what the model can easily remember. Clustering by content alone can group items that look or read alike but serve different user needs; relying only on individual token embeddings also forces the dense tower to relearn the effects of common combinations. Sharing that helps low-exposure items does not automatically recover the finer distinctions needed for high-exposure items.

**Core Idea**: make shared codes reflect actual interactions, reserve a learnable memorization path for common combinations, and use auxiliary prediction to preserve token sequence structure, so that scaling the ranker does not depend on massive ID tables.

## Method

### Overall Architecture

TRM first uses historical interactions for collaborative alignment, then applies hybrid tokenization to express the query and candidate items as shared features at two levels of granularity. The ranker combines these with user features for discriminative scoring; during training, joint discriminative and generative training also predicts tokens of positively interacted items from user and query context. Inference returns a behavior prediction score for each candidate and does not require autoregressive candidate generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Query and item content"] --> B["Collaborative alignment"]
    H["Historical interactions"] -. Offline supervision .-> B
    B --> C["Hybrid tokenization"]
    C --> D["Discriminative scoring"]
    U["User features"] --> D
    D --> E["Candidate behavior scores"]
    C -. Positive item targets and query features .-> F["Joint discriminative<br/>and generative training"]
    U -. Training context .-> F
    D -. Behavior predictions and labels for loss .-> F
```

### Key Designs

**1. Collaborative alignment: make content proximity reflect user behavior**

The authors build two types of positive pairs from interaction logs: query–item pairs with positive user feedback and item–item pairs that are frequently co-clicked. They use the last-token representation of a multimodal large language model for contrastive learning, with temperature-scaled cosine similarity to score positive pairs above in-batch alternatives. Click relations shape the representation space before quantization, rather than leaving the ranker to correct the partition imposed by a fixed content codebook. The paper reports 2 million item–item pairs but does not give all query-side construction details in the main text.

**2. Hybrid tokenization: separate shared semantics from memorization of common combinations**

Residual K-means (RQ-Kmeans) quantizes the aligned vectors in stages: each stage encodes the residual left by previous stages, yielding a sequence of 5 codes, with 4096 vectors per codebook. The original semantic codes remain as generalization tokens (gen-tokens), letting items with shared codes reuse parameters. Byte pair encoding (BPE) iteratively merges frequent adjacent codes in these sequences and assigns selected combinations separate learnable memorization tokens (mem-tokens). A mem-token neither recreates a unique ID for an item nor replaces the original sequence; it saves the ranker from having to learn every combination effect from individual codes.

The two token types are hashed into separate embedding modules. A Wide & Deep network sends gen-tokens to the deep branch and mem-tokens to the wide branch, applying random dropout to the wide branch during training to reduce overfitting. The paper describes a similar procedure on the query side. BPE permits up to $2\times10^7$ tokens, against a comparison catalog of $1.3\times10^{10}$ item IDs; these are vocabulary sizes, not a direct measure of total online storage savings.

**3. Joint discriminative and generative training: teach the auxiliary task the structure of code sequences**

The discriminative branch takes user, query, and candidate item features and predicts actions such as clicks. The generative branch does not directly use candidate item features as context. Starting from the user and query, it uses the known prefix to predict the next item gen-token, only for examples with positive feedback. A semi-causal mask allows context tokens to attend to each other, while positions in the item sequence can use context and preceding positions only. The auxiliary task thus learns which item code sequences suit the user and query rather than merely attaching position indices to the inputs.

### A Worked Example

Consider a search for “egg-free birthday dessert” (illustrative only). Two candidate videos can share dessert-related gen-tokens; if a more specific code combination frequently appears contiguously in sequences in the training corpus, BPE can assign it a mem-token. Both feature granularities contribute to candidate scoring. If one video receives positive feedback, auxiliary training predicts its gen-tokens position by position from user and query context, not its mem-tokens or original ID.

### Loss & Training

Ranking uses binary cross-entropy $\mathcal{L}_d$. The auxiliary branch uses next-token cross-entropy $\mathcal{L}_g$ accumulated only on examples with positive feedback. Query and user features are each projected to 2 context tokens, and the auxiliary Transformer has 4 layers. The joint loss (Eq. 4) is:

$$
\mathcal{L}=\mathcal{L}_d+\lambda\mathcal{L}_g,\qquad \lambda=0.1.
$$

Fitting the scaling law is a separate analysis, not a training objective. Let $N$ be the number of dense-tower parameters, $L_r(N)$ the test loss for representation $r$, and $L_{\infty,r}$ the fitted floor. At a common reference scale $N_0$, the excess loss is written as:

$$
E_r(N)=L_r(N)-L_{\infty,r}\approx C_r(N/N_0)^{-\beta_r}.
$$

Equations 5 and 7 separate two questions: $\beta_r$ measures how quickly loss falls with capacity after subtracting the floor, whereas $C_r$ measures excess loss at the reference scale, independent of the unit used to count parameters. Semantic sharing may make the target smoother and lower its effective dimension, but the smoothness–dimension proxy in Eq. 6 is not the fitted exponent. Appendix Proposition 0.1 gives a conditional result: if the Bayes logit is Lipschitz in the semantic vector and quantized vectors remain in the same domain, the increase in the Bayes loss floor from quantization is nonnegative and bounded by mean reconstruction distance times the Lipschitz constant. A shift in the floor due to quantization should therefore not be read directly as a shift in slope.

BPE combinations are deterministic functions of the original token sequence. When that sequence is retained, combination features do not add information available to the Bayes predictor. Equation 8 gives a finite-capacity explanation: if the expected product of a combination's occurrence indicator and the current click probability residual is nonzero, a term in the right direction for that combination decreases cross-entropy locally. This explains why combinations can reduce excess loss at the reference scale; it neither guarantees that every frequent combination helps nor implies a change in the asymptotic scaling exponent.

## Key Experimental Results

### Main Results

The offline task is personalized video search ranking. AUC measures overall discrimination, and QAUC is query-level AUC. Real Play is positive when the video is watched for more than 10 seconds. The following entries are from Table 1: the first row contains absolute values, while the remaining quality metrics are percentage gains relative to the first row, not percentage points.

| Table 1 Config | Click AUC | Click QAUC | Real Play AUC / QAUC | Dense Params | Sparse Params | FLOPs (Batch 4096) |
|---|---:|---:|---:|---:|---:|---:|
| ID DLRM-MLP | 0.8662 | 0.8826 | 0.8413 / 0.8604 | 7M | 7.52T | 0.13T |
| ID RankMixer | +0.58% | +0.48% | +0.76% / +0.63% | 335M | 7.52T | 13.20T |
| SEMID | +0.56% | +0.47% | +0.75% / +0.61% | 345M | 2.21T | 14.23T |
| TRM-Pure Transformer | +0.61% | +0.53% | +0.81% / +0.68% | 341M | 2.11T | 12.17T |
| TRM-RankMixer | +0.65% | +0.54% | +0.85% / +0.70% | 352M | 2.11T | 14.66T |

The SEMID comparison in Table 1 replaces only item IDs, while TRM replaces both item and query IDs; parameter counts are not exactly matched either. The reduction from 7.52T to 2.11T sparse parameters is consistent with the authors' reported 72% reduction in sparse storage. TRM-RankMixer uses more FLOPs than ID RankMixer, so the storage savings should not be equated with compute savings.

At the end of the scaling sweep, TRM-RankMixer reports +0.75% qAUC at 1888M dense parameters, SEMID reports +0.68% at 1843M, and ID RankMixer reports +0.60% at 1768M. These are the individual endpoints reported in the Figure 5 discussion, not matched parameter counts. The introduction cites 0.85% as a QAUC gain in the scaling sweep, but Table 1 assigns 0.85% to Real Play AUC; it should not be conflated with the Figure 5 qAUC result.

### Ablation Study

| Source | Config | AUC Change | QAUC Change | Comparison |
|---|---|---:|---:|---|
| Table 2 | BPE | +0.09% | +0.07% | Dense tower and trainable sparse parameter count matched to Random Hash |
| Table 2 | Random Hash | +0.03% | +0.02% | Same control |
| Table 3 | Without collaborative alignment | -0.05% | -0.03% | Relative to the full model, click metrics |
| Table 3 | Without hybrid tokens | -0.09% | -0.07% | Relative to the full model, click metrics |
| Table 3 | Without auxiliary next-token prediction | -0.05% | -0.05% | Relative to the full model, click metrics |

The main text does not explicitly identify the zero point for Table 2, so the relevant comparison is between its two capacity-matched rows. In Figure 4, adding mem-tokens improves AUC by 0.06% for new items (within 1 day) and by 0.11% for older items (more than 7 days). Gains approach saturation near 20M tokens in the sweep; this does not establish monotonicity at larger vocabulary sizes.

### Key Findings

- The test-loss fits in Figure 5 give exponents of 0.36 and 0.37 for TRM and TRM-GEN, versus 0.27 and 0.28 for ID RankMixer and WuKong. This ordering is specific to the tested range; a larger exponent does not guarantee better performance at every fixed scale.
- In Table 4, a 4-layer auxiliary Transformer yields +0.05% click QAUC with next-token prediction, versus +0.01% without that loss. Extra parameters and FLOPs still differ slightly, but the result supports a benefit beyond simply deepening the branch.
- The online A/B test replaces a 7M DLRM with 352M TRM-RankMixer. Search active days increase by 0.26% and change query ratio falls by 0.75% (Table 5; the paper reports $p<0.05$). The experiment changes the representation, backbone, and model size together, so it cannot isolate the causal effect of token substitution.

## Highlights & Insights

- Mem-tokens recast the retention of fine-grained information as a parameter allocation problem. The matched random control in Table 2 tests the value of the selected combinations more directly than adding or removing a sparse table wholesale.
- The floor, reference-scale loss, and slope measure different things. For a production system with a capacity limit, loss at the operating scale can be more useful than an extrapolated slope.
- Splitting items by age reveals more about the roles of sharing and memorization than a single overall AUC. In another setting, splitting by content age and historical exposure separately could test whether the two proxies support the same conclusion.

## Limitations & Future Work

- The offline logs and online experiment come from the same type of video search system. The gains may not carry over to sites with different query distributions, item turnover, or feedback definitions.
- The paper does not verify its effective-dimension hypothesis with representation spectra or effective ranks. Reporting the fitting interval, sensitivity to the floor, and exponent confidence intervals would put tighter bounds on the qualitative explanation.
- Backbone- and compute-matched controls for item-only, query-only, and joint replacement could separate representation gains. Reporting vocabulary refresh costs, cold-start behavior, and inference latency would help assess operating costs.

## Related Work & Insights

- **vs TIGER / OneRec**: Both use discrete item codes for generative retrieval or recommendation. TRM borrows discrete encoding but scores existing candidates discriminatively at inference time. Table 1 compares their tokens transplanted into RankMixer, not the end-to-end systems.
- **vs SEMID**: Both use shared semantic codes to mitigate ID instability. Table 6 finds adaptive BPE merging more effective than fixed prefix combinations in this setup; that difference should not be extrapolated to all codebooks or domains.

## Rating

- Novelty: 4/5 — Combines behavior alignment, explicit combination features, and auxiliary generation into a testable alternative for ranking.
- Experimental Thoroughness: 4/5 — Includes offline scaling sweeps, a budget-matched ablation, and an online experiment, but lacks cross-domain and query-side isolation.
- Writing Quality: 3/5 — Distinguishes slope from intercept clearly, but the introduction and experiments report QAUC inconsistently.
- Value: 4/5 — Directly relevant to ranking systems with high item turnover and costly sparse tables.

---
title: >-
  [Paper Note] Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation
description: >-
  [AAAI 2027][LLM (Other)][Soft Prompts] Exploratory Decoding searches a continuous space of learned generation conditions to diversify valid responses to open-ended tasks.
tags:
  - AAAI 2027
  - "LLM (Other)"
  - Exploratory Decoding
  - Soft Prompts
  - Behavioral Diversity
content_hash: 2122e910a193727e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_nlp/exploratory_decoding_navigating_continuous_behavioral_spaces_for_diverse_open-en/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_nlp/exploratory_decoding_navigating_continuous_behavioral_spaces_for_diverse_open-en/) for clean math rendering, diagrams, and cross-venue search.

# Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.03587](https://arxiv.org/abs/2612.03587)  
**Code**: [https://github.com/KaihuaTang/ExploratoryDecoding](https://github.com/KaihuaTang/ExploratoryDecoding)  
**Area**: LLM (Other)  
**Keywords**: Open-Ended Text Generation, Exploratory Decoding, Soft Prompts, Behavioral Diversity, Semantic Clustering  
**Web**: [https://en.papernotes.org/AAAI2027/llm_nlp/exploratory_decoding_navigating_continuous_behavioral_spaces_for_diverse_open-en/](https://en.papernotes.org/AAAI2027/llm_nlp/exploratory_decoding_navigating_continuous_behavioral_spaces_for_diverse_open-en/)  

## TL;DR

ExpDecode explores generation conditions in a frozen language model's learned soft-prompt space, and ExpEnhance converts those conditions to text for other models; both broaden valid answer coverage relative to direct sampling on three open-ended generation benchmarks, though their advantage varies by model and metric.

## Background & Motivation

In product design or advertising, the goal is often to see genuinely different approaches, not to pick the best phrasing from a list of near-duplicates. Independent samples can still follow similar generation trajectories for a fixed task. In Figure 2(b), even at a temperature of 2.0, the largest semantic cluster still accounts for 42.5% of the outputs on average. Raising temperature further can spread answers out but can also make them less fluent or less likely to address the task. The authors also find that larger models do not consistently improve direct-sampling diversity in the families tested. That is not a claim about all scaling regimes.

Choosing a style or persona before writing an answer adds more structure than injecting randomness into each token decision. But when the same model supplies those concepts as text, giving a concept a different label does not necessarily change how the model writes. Moving diversity upstream therefore calls for a representation that can measure and change generation behavior rather than relying on visibly different concept descriptions.

**Core Idea: distill the generation behaviors elicited by seed concepts into continuous soft prompts, then explore and select distinct conditions before generating answers.**

## Method

### Overall Architecture

Offline prototype distillation turns personas, design directions, or copywriting styles into soft prompts. At inference time, behavioral extrapolation produces candidates, followed by geometric calibration and selection. With embedding access, the selected soft prompts condition decoding directly; with a text-only interface, textual surrogate transfer conveys the explored behaviors instead. Both routes use the same user task, with one output per final condition; the result is a set of texts rather than a single best answer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Seed concepts and synthetic dialogues"] --> B["Prototype Distillation"]
    B -->|Offline prototypes| C["Behavioral Extrapolation"]
    C --> D["Geometric Calibration and Selection"]
    D -->|Embedding access| E["Soft-prompt-conditioned decoding"]
    D -->|Text-only access| F["Textual Surrogate Transfer"]
    E --> G["Multiple texts for the same task"]
    F --> G
```

### Key Designs

**1. Prototype Distillation: fit how a concept changes answers, not what it is called**

The method first conditions a frozen model on each seed as text and has it answer a set of synthetic questions. It then replaces the seed text in the same template with trainable virtual tokens and fits the model's original responses. A prototype $z_i=[b;s_i;e]$ contains a shared prefix, a concept-specific block, and a shared suffix. The shared blocks carry template structure common to the seeds, and only the concept-specific block enters subsequent vector arithmetic. Training updates all three components jointly, then freezes the shared blocks and refines each concept block separately. The objective is teacher-forced cross-entropy on the target response, not a diversity metric, and the backbone weights stay fixed.

The training data also include a probe pair. A brief self-description or style-description task uses the seed description as its target, so the soft prompt can influence task responses and describe its own behavior when queried. The default is 100 seeds per domain. The main text describes 100 synthetic dialogues per concept plus a probe pair, while Appendix Figure 9 counts 99 dialogues and 1 probe pair per seed on PersonaQA. The counts in the cache are inconsistent.

**2. Behavioral Extrapolation: move a local behavioral offset to another prototype**

Flattening the concept-specific block gives the anchor $u_i$. The distance from anchor $i$ to its $\kappa$-th nearest neighbor determines its sampling weight: a larger distance indicates sparser coverage, making that region more likely to serve as a starting point. The method samples base $a$ and offset origin $i$ using these weights, picks $j$ from the neighbors of $i$, and adds the local offset to the base:

$$
\hat u=u_a+\gamma(u_j-u_i).
$$

This neither blends two seed texts nor takes the midpoint between two specified prototypes: the offset and its destination can come from different regions. The default is $\kappa=3$, and the extrapolation coefficient $\gamma$ is sampled uniformly between 0 and 1. An offset may change several attributes at once. The paper's examples show that those changes can be interpretable, not that every direction represents one independent human concept.

**3. Geometric Calibration and Selection: constrain the candidates before spreading the selected points out**

Extrapolation can move a vector too far from the training prototypes. Radius calibration preserves the candidate's direction relative to the prototype mean but replaces its distance from the mean with a draw from the empirical set of prototype radii. Sharing a radius does not mean sharing the prototypes' directions of variation, so the method also fits principal component analysis (PCA) to the anchors and removes the 10% of candidates with the highest reconstruction error. The main text gives 16 as the default PCA dimension; the appendix corrects it to 32 in the hyperparameter sensitivity section.

By default, the candidate pool is 5 times the required output count. After filtering, farthest-point sampling starts with the point farthest from the pool centroid and repeatedly picks the point with the largest distance to its nearest selected neighbor. These geometric constraints limit the search but do not guarantee that each selected vector will yield valid text. ExpDecode selects the points before generating any answers, so it does not have to generate a larger pool of texts and rerank it.

**4. Textual Surrogate Transfer: convert continuous conditions into text the target model can read**

With embedding access, ExpDecode reshapes each selected vector into a concept-specific block, joins it with the shared prefix and suffix, and decodes one task answer per soft prompt. ExpEnhance instead has the open-source model greedily decode a fixed probe under each explored soft prompt, so the variation between probe responses does not come from probe sampling noise. The textual surrogate describes a persona or style; it is not the final answer delivered to the user.

ExpEnhance then mixes $k$ explored surrogates with $k$ original seeds and applies farthest-point selection in the concept text's embedding space to select $k$ conditions. Original seeds can retain known directions while the surrogates add new ones; there is no fixed quota for either source. The proprietary model receives the selected text conditions and the task, not the open-source model's vectors or weights. The authors use Qwen3-8B as the explorer in the proprietary-model experiments.

### A Worked Example

Consider writing promotional copy for a small book fair (an illustration, not a reported experiment). Keep the theme and brief unchanged while synthesizing candidates from the copywriting-style prototypes. For 10 drafts, the default is to construct 50 continuous candidates, then select 10 after radius calibration and reconstruction-error filtering. ExpDecode uses those 10 soft prompts to write separate drafts. ExpEnhance first decodes them into 10 style descriptions, mixes those with 10 seed descriptions, and selects 10 conditions to pass to the target model for separate drafts.

The two routes differ in where they select conditions: the first selects in soft-prompt space; the second adds a selection step in textual concept space. Neither requires the user to ask for a list of 10 styles first, and neither decides which drafts to keep by checking which finished text is most dissimilar to the others.

## Key Experimental Results

### Main Results

ProDesign contains 627 product-design tasks, PersonaQA contains 137 open-ended persona questions, and AdCreate contains 200 advertising-copy tasks. Each benchmark reserves 10% of its tasks for hyperparameter selection and uses the remaining 90% for evaluation. The main experiment generates $k=10$ answers per task. The table shows representative comparisons across all three tasks and four backbones from the paper's Table 1, not a summary of the best method for every metric.

MPCS is the mean embedding cosine similarity across all output pairs without excluding invalid answers. Dist10 counts clusters only among answers judged fluent and on-task, using complete linkage at a threshold of 0.75: a merge requires every cross-cluster pair to meet the threshold. Util10 follows native generation order and stops at the first invalid answer. Each preceding answer contributes the nonnegative gain in the prefix's Vendi score, discounted by a factor of 0.9 per additional position. The Vendi score is the exponential of the spectral entropy of the normalized similarity matrix, with an empty prefix scored zero. The stopping rule here follows the prose and appendix rather than transcribing the unclear indices in the cached Equation (2).

| Dataset | Backbone | Method | MPCS ↓ | Dist10 ↑ | Util10 ↑ |
| --- | --- | --- | ---: | ---: | ---: |
| AdCreate | Qwen3-8B | Direct sampling | 0.861 | 1.67 | 1.51 |
| AdCreate | Qwen3-8B | MoC | 0.755 | 3.23 | 1.55 |
| AdCreate | Qwen3-8B | ExpDecode | 0.706 | 4.28 | 1.72 |
| ProDesign | Llama3-8B | min-p (temperature 2) | 0.799 | 2.49 | 1.63 |
| ProDesign | Llama3-8B | ExpDecode | 0.815 | 2.27 | 1.68 |
| PersonaQA | GPT-5.4 | MoC | 0.897 | 1.26 | 1.33 |
| PersonaQA | GPT-5.4 | ExpEnhance | 0.887 | 1.43 | 1.41 |
| ProDesign | Gemini-3.5-Flash | MoC | 0.687 | 6.90 | 2.25 |
| ProDesign | Gemini-3.5-Flash | ExpEnhance | 0.681 | 6.87 | 2.36 |

### Ablation Study

The paper's Table 2 uses the PersonaQA validation split. The two ablation blocks use different backbones, so each variant should be compared with its own full configuration, not used to rank transfer against soft-prompt decoding.

| Config | MPCS ↓ | Dist10 ↑ | Util10 ↑ |
| --- | ---: | ---: | ---: |
| ExpDecode / Llama3-8B: full method | 0.776 | 3.51 | 1.93 |
| Without density-aware synthesis | 0.775 | 3.39 | 1.83 |
| Without radius calibration | 0.764 | 3.20 | 1.58 |
| Without quality filtering and diversity selection | 0.776 | 3.31 | 1.69 |
| ExpEnhance / Gemini-3.5-Flash: mixed pool, farthest-point selection | 0.740 | 3.95 | 2.44 |
| Random selection | 0.757 | 3.41 | 2.11 |
| Explored surrogates only | 0.749 | 3.75 | 2.19 |
| Original seeds only | 0.749 | 3.71 | 2.17 |

### Key Findings

- On AdCreate with Qwen3-8B, ExpDecode raises Dist10, the number of valid semantic clusters, from 1.67 under direct sampling to 4.28, and raises reading-order-discounted Util10 from 1.51 to 1.72.
- On ProDesign with Llama3-8B, min-p has higher Dist10 while ExpDecode has higher Util10. Removing radius calibration in the ablation likewise shows why lower MPCS is not necessarily better: it coincides with fewer valid semantic clusters and lower utility.
- In the forced-choice comparison in the paper's Table 3, 5 volunteers each compared two sets of 5 Qwen3-8B answers on 10 tasks per benchmark. ExpDecode had a 79.3% preference win rate against direct sampling. This is neither per-answer accuracy nor a win rate against MoC.
- Appendix Table 5 randomly reorders identical answers and finds that the native-order advantage does not always hold. For example, on ProDesign with Llama3-8B, ExpDecode's Util10 changes from 1.680 to 1.607, while MoC changes from 1.629 to 1.635. A deployment that changes presentation order should not assume the native utility ranking still applies.

## Highlights & Insights

- Moving the source of diversity upstream to the conditions is the most reusable design. With a fixed generation budget, distinct conditions can be chosen first and held to the same sampling configuration, rather than spending the budget on many redundant answers and reranking them afterward.
- Dist10 and Util10 reflect different product goals. One asks how many valid answer types are present, while the other asks how much new information users see from the beginning with limited patience. A product that supports random browsing or skipping invalid items should evaluate its own reading model.

## Limitations & Future Work

- Soft prompts are not training-free: the authors report a one-time cost of about 6 to 12 hours on a single GPU per domain. Short textual surrogates can lose information expressed by the soft prompt, and the target model may not respond to them in the same way.
- Gemini-3.5-Flash judges validity and Qwen3-Embedding-4B determines semantic similarity. Language representation is uneven, so the averages do not establish equal performance across languages. Human labels by language and alternative embedding models could test the robustness of the conclusions.
- Human preferences were measured only against direct sampling. A broader human comparison could separate novelty, feasibility, and adherence to the brief, as well as test whether long-form generation also benefits.

## Related Work & Insights

- **vs Concept-First Diversification (CFD) and Mixture of Concepts (MoC)**: CFD first generates textual concepts, and MoC asks for a mutually distinct set in one pass. ExpDecode learns prototypes from existing concepts and then extrapolates behavioral directions. The appendix notes that a MoC-style process supplies the fixed seed pools, so the difference is how those starting points are used downstream.
- **vs Prompt Tuning and Task Arithmetic**: The method uses prompt tuning to learn conditions for a frozen model and borrows vector arithmetic to compose them. Unlike directly merging task weights, the operations apply only to the concept-specific virtual tokens.

## Rating

- Novelty: 4/5. Combines soft-prompt self-distillation, prototype offsets, and pre-generation point selection in a testable decoding framework.
- Experimental Thoroughness: 4/5. Includes multiple backbones, ablations, and an ordering check, though the human comparison is limited.
- Writing Quality: 3/5. The framework is clear, but some settings and notation require cross-checking the main text against the appendix.
- Value: 4/5. Relevant to applications that need a set of text candidates to choose from rather than a single correct answer.

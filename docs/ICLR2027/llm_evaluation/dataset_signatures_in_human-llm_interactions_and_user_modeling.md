---
title: >-
  [Paper Note] Dataset Signatures in Human-LLM Interactions and User Modeling
description: >-
  [ICLR 2027][LLM Evaluation][Dataset Signatures] Neural linear probes trace user-only dialogues across 7 human-LLM datasets beyond human taxonomies, show signatures propagate into user models and skew assistant evaluations, and guide DSIR data selection.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Dataset Signatures
  - User Modeling
  - Cross-Dataset Generalization
date: 2026-12-19
content_hash: 983f40412f76a9aa
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/dataset_signatures_in_human-llm_interactions_and_user_modeling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/dataset_signatures_in_human-llm_interactions_and_user_modeling/) for clean math rendering, diagrams, and cross-venue search.

# Dataset Signatures in Human-LLM Interactions and User Modeling

**Conference**: ICLR 2027  
**arXiv**: [2610.05534](https://arxiv.org/abs/2610.05534)  
**OpenReview**: [https://openreview.net/forum?id=CqNmaUE2kf](https://openreview.net/forum?id=CqNmaUE2kf)  
**Code**: [https://github.com/JosephJeesungSuh/dataset-signature-human-llm](https://github.com/JosephJeesungSuh/dataset-signature-human-llm)  
**Area**: LLM Evaluation  
**Keywords**: Dataset Signatures, Human-LLM Interaction Datasets, User Modeling, Cross-Dataset Generalization, Data Selection  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/dataset_signatures_in_human-llm_interactions_and_user_modeling/](https://en.papernotes.org/ICLR2027/llm_evaluation/dataset_signatures_in_human-llm_interactions_and_user_modeling/)  

## TL;DR
This paper systematically investigates dataset signatures across seven major human-LLM conversation datasets, showing that user-only text strongly reveals dataset origin beyond human-designed taxonomies, propagates into trained user models to shift both assistant evaluations and user-model rankings, and enables classifier-guided importance resampling for target-domain data selection.

## Background & Motivation
Large-scale human-LLM interaction datasets (such as WildChat, LMSYS-Chat-1M, ShareChat, and HH-RLHF) now serve a dual role in AI research: they provide empirical evidence about real-world AI usage while also acting as training corpora for user models (user simulators) that simulate multi-turn interactions to train and evaluate LLM assistants at scale. Although each corpus aims to capture "real-world" interactions, their collection pipelines diverge sharply in recruitment, incentives, platform interfaces, underlying assistants, and filtering rules — ranging from voluntary free-chatbot use in WildChat and preference voting in Chatbot Arena to publicly shared transcripts in ShareChat and paid crowdworker prompts in HH-RLHF.

Prior comparisons rely mainly on human-designed taxonomies that summarize category proportions such as topic, task function, or multi-turn follow-up patterns. This leaves a critical blind spot: taxonomy summaries capture only explicit, pre-defined categories, leaving unclear how much deeper distributional divergence remains hidden and how severely those differences distort downstream user models and assistant evaluations. If every corpus carries strong source-specific regularities that user models absorb, then findings about "general human behavior" or "which assistant is stronger" drawn from a single dataset may simply reflect artifacts of one collection slice.

Inspired by Torralba and Efros's (2011) classic "Name That Dataset!" experiment in computer vision and recent fingerprint analyses of web pretraining corpora, this paper asks how strong dataset signatures are in human-LLM dialogues, whether they persist beyond human taxonomies, and what consequences they create for user modeling. **Core idea: measure user-side dataset separability with linear probes over frozen LLM representations, test residual signatures against human taxonomies via two-way distribution matching, and trace the full chain from signature propagation and assistant-evaluation shifts to transfer-gap prediction and classifier-guided data selection.**

## Method

### Overall Architecture
The study connects two halves into a single diagnostic-to-engineering pipeline. The first half audits seven real human-LLM interaction datasets by stripping platform markers, masking assistant replies, training linear-probe dataset classifiers, and running asymmetric two-way distribution matching against the human-designed AI Observatory taxonomy. The second half trains intent-conditioned user models per dataset to test whether source signatures propagate into synthetic dialogues, how training-source choice skews interactive assistant evaluations and cross-dataset user-model perplexity rankings, and finally how binary classifier probability ratios can drive importance resampling (DSIR) to select target-aligned training data from donor datasets.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Seven Human-LLM Datasets<br/>dedup + strip markers + mask assistant"] --> B["Linear-Probe Dataset Classification<br/>frozen Qwen2.5-7B + logistic head"]
    B --> C["Two-Way Taxonomy Matching<br/>ILP category match vs score match"]
    B --> D["Intent-Conditioned User Models<br/>signature propagation & assistant eval"]
    D --> E["Cross-Dataset Transfer Prediction<br/>21-pair probe accuracy vs transfer gap"]
    E --> F["Classifier-Guided Data Selection<br/>odds-ratio importance resampling"]
```

### Key Designs

**1. Linear-Probe Dataset Classification: Quantifying Pure User-Side Signatures Without Shortcuts**

Classifying raw conversations risks exploiting trivial shortcuts such as assistant response styles, platform redaction tags, or boilerplate prompts. To isolate genuine user-side signals, the authors curate seven general-purpose English corpora by removing within- and cross-source duplicates as well as frequent 7-gram opening templates, deleting all dataset-specific markers (e.g., `NAME_*` in LMSYS and `<REDACTED>`/`<URL>`/`<DATE_TIME>` in ShareChat), and replacing every assistant turn with `<assistant_response>`, retaining 50K dialogues per dataset (40K train / 3K val / 7K test).

Rather than fine-tuning heavy classifiers that might memorize examples, the authors freeze Qwen2.5-7B and extract eight candidate representations per dialogue (mean token pooling and final EOS state across layers 6, 12, 18, and 28). A multinomial logistic regression head with inverse-frequency class weights and L2 regularization is trained on standardized features, selecting layer, pooling, and regularization strength on validation accuracy. This provides a lightweight, reusable signature probe that generalizes across model families and scales.

**2. Two-Way Taxonomy Matching: Separating Interpretable Categories from Hidden Signatures**

To test whether high separability merely reflects surface topic or task imbalances, the authors annotate WC-1M, LMSYS, and ShareGPT using `gpt-5.6-luna` under the AI Observatory taxonomy across three facets — Function (9 categories), Topic (9 categories), and Multi-turn follow-up relation (4 categories) — alongside two structural features (turn count and user token count). They then conduct an asymmetric two-way comparison.

In the first direction ("match categories, then probe"), they solve an integer linear program (ILP) separately inside each split for every dataset pair to extract the largest equal-sized subsets whose category counts and structural totals match exactly, then retrain and evaluate the linear probe. In the reverse direction ("match classifier scores, then measure categories"), they ignore taxonomy labels entirely, select subsets with matched classifier probability distributions, and compare the resulting category Total Variation Distance (TVD) against a 1,000-bootstrap split-half noise floor. This two-way design cleanly distinguishes what human taxonomies explain from the residual signatures only neural probes detect.

**3. Intent-Conditioned User Models: Testing Signature Propagation and Assistant Evaluation Shifts**

Following Naous et al. (2026), the authors summarize each real dialogue into a high-level user intent with Qwen3-32B, then fine-tune one dataset-specific user model per corpus from the same base checkpoint (Qwen2.5-7B-Instruct or Llama-3-8B). Conditioned on the intent in the system prompt, the model is trained with cross-entropy loss only on user utterances, turn delimiters, and a dedicated `<|endconversation|>` termination token so it can initiate, continue, and end multi-turn conversations.

Two controlled downstream tests follow. First, for signature propagation, two user models trained on different datasets receive identical intents drawn from a third held-out dataset and converse with the same assistant (Qwen3.5-9B, with Llama-3.1-8B-Instruct and Qwen2.5-14B-Instruct verified in the appendix); both synthetic-to-synthetic and real-to-synthetic probes test whether the generated user turns still reveal their training source. Second, for interactive assistant evaluation, each of the seven user models is given 100 GSM8K math problems and 100 HumanEval coding problems as intents under Naous et al.'s guardrails (3–25 words per turn, no copying the problem statement, up to 8 assistant turns) and interacts with Qwen2.5-14B-Instruct and Llama-3.1-8B-Instruct, measuring verified task success rates.

**4. Cross-Dataset Transfer Prediction: Estimating Out-of-Domain Degradation Before Training**

To assess how evaluation dataset choice alters conclusions about user-model quality, the authors build a full 7x7 cross-dataset perplexity matrix over user turns. They then test whether pairwise dataset separability anticipates cross-dataset transfer loss. For each of the 21 dataset pairs $(A, B)$, they define the symmetric transfer gap as the average excess out-of-domain negative log-likelihood relative to in-domain models:

$$\Delta_{AB} = \frac{1}{2}\Big[\big(\mathrm{NLL}(A \to B) - \mathrm{NLL}(B \to B)\big) + \big(\mathrm{NLL}(B \to A) - \mathrm{NLL}(A \to A)\big)\Big]$$

Correlating binary linear-probe accuracy with $\Delta_{AB}$ reveals a strong positive relationship, turning the frozen-representation probe into a zero-training proxy for predicting transfer difficulty between any source and target dialogue corpus.

**5. Classifier-Guided Data Selection: Turning Dataset Signatures into a Target-Domain Filter**

Finally, the authors adapt Data Selection via Importance Resampling (DSIR; Xie et al., 2023) to turn dataset classifiers into a practical data-curation tool. For each target dataset, the training splits of the remaining six corpora form a donor pool, and a binary linear probe estimates the probability $s_T(c)$ that each donor conversation $c$ belongs to the target domain. Donor conversations are sampled without replacement with probability proportional to the odds ratio:

$$w_T(c) = \frac{s_T(c)}{1 - s_T(c)}$$

Training user models exclusively on classifier-selected donor samples at 50% and 100% of the 40K budget aligns the donor score distribution toward the target and consistently lowers target-domain perplexity without using target training dialogues.

### Loss & Training
- **Linear-probe classifier**: Cross-entropy loss with inverse class-frequency weighting and L2 penalty ($\lambda \in \{10^{-4}, 10^{-3}, 10^{-2}\}$) over standardized frozen LLM features; optimized with Adam (lr 0.05) from zero initialization for 300 epochs, selecting the best validation balanced-accuracy checkpoint every 10 epochs.
- **User-model SFT**: Fine-tuned from Qwen2.5-7B-Instruct and Llama-3-8B with `<|endconversation|>` initialized from the pretrained EOS embedding, computing cross-entropy loss solely on user-side tokens and end-of-turn delimiters. Synthetic generation uses user temperature 0.7 / top-$p$ 0.9 (resampling repeated user turns up to 7 times with +0.05 temperature increments) and assistant temperature 0.7 / top-$p$ 0.8 / top-$k$ 20 under an 8,192-token context limit.

## Key Experimental Results

### Main Results

Table 1 summarizes core dataset classification results (Section 2.2) and taxonomy-matching results (Section 2.3); Table 2 summarizes interactive assistant evaluation shifts across user-model training sources (Section 3.2).

| Task / Dataset Combination | Chance (%) | Original Acc. (%) | Matched F+T+M+S (%) | $\Delta$ (pp) |
|---|---|---|---|---|
| Binary: WC-1M vs WC-4.8M | 50.0 | 62.8 | – | – |
| Binary: LMSYS vs Arena | 50.0 | 77.4 | – | – |
| Binary: ShareChat vs ShareGPT | 50.0 | 86.8 | – | – |
| Matched binary: WC-1M vs LMSYS | 50.0 | 78.7 | 74.9 | -3.8 |
| Matched binary: WC-1M vs ShareGPT | 50.0 | 86.2 | 83.2 | -3.0 |
| Matched binary: LMSYS vs ShareGPT | 50.0 | 83.4 | 77.4 | -6.0 |
| Three-way: WC-1M + LMSYS + HH-RLHF | 33.3 | 83.0 | – | – |
| Seven-way: All 7 datasets | 14.3 | 53.3 | – | – |

In the signature-propagation experiments (Llama-3-8B user models across 10 pairs, identical third-party intents, fixed Qwen3.5-9B assistant), synthetic-to-synthetic accuracy reaches **62.9%–91.5%** and real-to-synthetic accuracy reaches **59.3%–75.1%** (chance 50%). Swapping the assistant to Llama-3.1-8B-Instruct or Qwen2.5-14B-Instruct leaves average accuracy nearly unchanged (75.4%–76.1% and 68.3%–68.5%).

| User Model Source | GSM8K: Qwen (%) | GSM8K: Llama (%) | GSM8K $\Delta$ (pp) | HumanEval: Qwen (%) | HumanEval: Llama (%) | HumanEval $\Delta$ (pp) |
|---|---|---|---|---|---|---|
| WC-1M | 9.6 ± 2.6 | 10.0 ± 3.1 | -0.4 ± 2.6 | 14.2 ± 3.2 | 8.4 ± 2.6 | 5.8 ± 3.1 |
| WC-4.8M | 16.2 ± 4.1 | 13.8 ± 3.4 | 2.4 ± 3.9 | 18.0 ± 3.8 | 11.0 ± 3.2 | 7.0 ± 2.6 |
| LMSYS | 18.2 ± 4.2 | 17.6 ± 3.5 | 0.6 ± 3.7 | 18.0 ± 4.2 | 14.0 ± 3.7 | 4.0 ± 3.8 |
| ShareChat | 26.8 ± 4.4 | 22.0 ± 4.5 | 4.8 ± 4.5 | 17.0 ± 4.0 | 12.0 ± 3.2 | 5.0 ± 3.1 |
| ShareGPT | 24.8 ± 3.7 | 14.4 ± 2.9 | 10.4 ± 4.0 | 21.2 ± 4.6 | 9.8 ± 3.1 | 11.4 ± 4.3 |
| Arena | 13.0 ± 3.4 | 12.4 ± 3.5 | 0.6 ± 2.8 | 14.8 ± 3.5 | 7.2 ± 2.4 | 7.6 ± 3.5 |
| HH-RLHF | 12.6 ± 3.1 | 9.8 ± 2.5 | 2.8 ± 3.4 | 11.0 ± 2.9 | 7.8 ± 2.4 | 3.2 ± 2.7 |

### Ablation Study

Input ablations on the three-way WC-1M + LMSYS + ShareChat task (chance 33.3%) isolate where dataset signatures reside.

| Input Condition / Config | Test Acc. (%) | $\Delta$ vs. Baseline (pp) | Note |
|---|---|---|---|
| Baseline (cleaned user text only) | 72.5 | – | assistant masked and markers removed |
| Assistant responses visible | 94.2 | +21.7 | assistant identity/style adds strong cues |
| Restoring dataset markers | 78.7 | +6.2 | redaction/name placeholders act as shortcuts |
| Lowercased user message | 71.9 | -0.6 | casing differences contribute minimally |
| First user turn only | 68.8 | -3.7 | opening user prompt carries most of the signal |
| Turn counts only | 36.4 | -36.1 | barely above chance, ruling out length shortcuts |
| Turn counts + user word count | 38.8 | -33.7 | surface statistics fail to explain separability |

Data- and model-scale ablations further show that just 1% of the training split (400 dialogues per dataset) already reaches 65.3% accuracy, scaling the frozen backbone from Qwen2.5-0.5B to 14B raises accuracy from 69.7% to 73.8%, and end-to-end fine-tuning outperforms frozen probes by 6.8–11.3 percentage points (e.g., 1.5B rises from 70.1% to 81.4%).

### Key Findings
- **Sharp asymmetry between human taxonomies and neural probes**: Exact ILP matching across Function, Topic, Multi-turn, and Structural facets reduces binary accuracy by only 3.0–6.0 points (leaving 74.9%–83.2%), whereas matching on classifier scores drives category TVD down toward the bootstrap noise floor across every pair and facet (e.g., LMSYS vs. ShareGPT Function TVD drops from 13.05 to 1.57 against a 1.27 noise floor).
- **Interactive assistant evaluation conclusions swing dramatically with the user model's training source**: On fixed GSM8K and HumanEval problems, a single assistant's success rate varies by up to **2.8x** across user models (Qwen2.5-14B-Instruct ranges from 9.6% to 26.8% on GSM8K). Qwen and Llama tie on GSM8K under the WC-1M user model (9.6% vs. 10.0%), yet Qwen opens a 10.4-point lead under the ShareGPT user model (24.8% vs. 14.4%).
- **Low in-domain perplexity does not imply cross-dataset generalization, but probe accuracy predicts transfer loss**: The 7x7 matrix exhibits a strict diagonal advantage, and HH-RLHF achieves the lowest in-domain perplexity (4.53 vs. 5.43–7.33 for others) while ranking worst on all six other test sets. Across all 21 pairs, binary probe accuracy strongly correlates with symmetric transfer gap $\Delta_{AB}$ (Qwen: Pearson $r=0.86$, Spearman $\rho=0.81$; Llama: $r=0.80$, $\rho=0.72$; all $p < 10^{-3}$).
- **Classifier-guided DSIR consistently outperforms uniform sampling**: At every matched budget, DSIR lowers target perplexity, and on three of seven targets a 50% DSIR budget beats 100% uniform sampling (e.g., on HH-RLHF, 50% DSIR reaches 5.14 vs. 5.36 for 50% random and 5.26 for 100% random). Classifier-score KL reduction $\Delta_{\mathrm{KL}}$ strongly tracks downstream NLL improvement $\Delta_{\mathrm{NLL}}$ (Qwen $r=0.91$, Llama $r=0.76$).

## Highlights & Insights
- **Clean two-way matching design**: Demonstrating separability alone is expected, but pairing ILP category matching with reverse classifier-score matching provides decisive asymmetric evidence that neural probes subsume human taxonomy differences while capturing rich pragmatic cues taxonomies miss.
- **Closing the loop from diagnosis to data engineering**: Rather than stopping at critiquing dataset bias, the paper shows that cheap frozen-representation probes predict out-of-domain transfer gaps before training ($r=0.86$) and directly power odds-ratio DSIR sampling to improve target-domain fit.
- **Exposing the in-domain perplexity trap and assistant-ranking drift**: Showing that HH-RLHF has the best in-domain perplexity yet worst transfer, and that ShareGPT vs. WC-1M user models yield opposite conclusions about assistant gaps, directly challenges single-dataset user-simulator evaluation practices.
- **Transferable five-step audit-and-selection recipe**: The pipeline (strip explicit artifacts → frozen LLM linear probe → ILP matching against domain taxonomies → transfer-gap correlation check → DSIR donor resampling) transfers directly to coding-agent traces, multimodal interaction logs, and customer-support or medical dialogue corpora.

## Limitations & Future Work
- **English-only public corpora**: All seven datasets are filtered to English public logs, leaving multilingual and cross-cultural dataset signatures unexplored.
- **No causal attribution or "most representative" ground truth**: Separability establishes that datasets differ, not which collection best reflects general human users, nor does it disentangle confounded factors such as recruitment, incentives, time period, and platform UI.
- **Perplexity-centric transfer metrics and marginal matching**: Cross-dataset quality and DSIR gains are measured primarily via user-turn perplexity rather than human judgments of simulation realism or open-ended assistant evaluation reliability, and ILP matching controls marginal rather than full joint category distributions.
- **Future directions**: Combining multi-source user-model training with domain-invariant or distributionally robust optimization (DRO) could dampen source-specific artifacts, while ensembling user models trained across diverse corpora may yield more stable interactive assistant benchmarks.

## Related Work & Insights
- **vs Torralba & Efros (2011) / Liu & He (2025) (Vision Dataset Bias)**: Classic vision studies established that images encode dataset identity and that in-domain accuracy fails to predict transfer; this paper brings that paradigm to multi-turn human-LLM dialogues and reveals a second-order propagation effect where dataset signatures skew downstream assistant evaluations.
- **vs Mansour & Heckel (2025) (Web Pretraining Fingerprints)**: Prior NLP work tracked how web-filtering fingerprints propagate through LLM pretraining; this work focuses on user-side interaction signatures and shows that even under identical held-out intents and assistants, user simulators reproduce their training corpus's signature.
- **vs AI Observatory & User Behavior Taxonomies (Longpre et al., 2026; Shelby et al., 2025)**: Human-designed taxonomies provide interpretable topic and function profiles; this paper's two-way matching demonstrates that taxonomies and neural probes are complementary, as matching interpretable categories leaves most dataset separability intact.
- **vs Naous et al. (2026) / Kong et al. (2024) (User Language Models)**: Existing user-simulator works typically fine-tune on a single public conversation dataset (e.g., ShareGPT, LMSYS, or WC-1M); this paper exposes the hidden evaluation cost of that choice and provides a target-label-free DSIR method for cross-source data selection.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Adapting "Name That Dataset!" to human-LLM interactions and user modeling with two-way taxonomy matching and downstream assistant-evaluation audits is insightful and timely.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 7 major corpora, 2 user-model backbones, 3 assistants, thorough input/scale ablations, and well-calibrated confidence intervals.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, well-structured narrative that moves smoothly from empirical diagnosis to mechanistic analysis and practical data selection.
- Value: ⭐⭐⭐⭐⭐ High practical impact for interactive LLM evaluation and user-simulator training, offering both a warning against single-dataset bias and a ready-to-use selection tool.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ProactBench: Beyond What The User Asked For](../../NeurIPS2026/llm_evaluation/proactbench_beyond_what_the_user_asked_for.md)
- [\[ACL 2025\] ELABORATION: A Comprehensive Benchmark on Human-LLM Competitive Programming](../../ACL2025/llm_evaluation/elaboration_competitive_programming.md)
- [\[NeurIPS 2025\] OptiTree: Hierarchical Thoughts Generation with Tree Search for LLM Optimization Modeling](../../NeurIPS2025/llm_evaluation/optitree_hierarchical_thoughts_generation_with_tree_search_for_llm_optimization_.md)
- [\[ACL 2025\] From Tools to Teammates: Evaluating LLMs in Multi-Session Coding Interactions](../../ACL2025/llm_evaluation/from_tools_to_teammates_evaluating_llms_in_multi-session_coding_interactions.md)
- [\[ICLR 2027\] JudgeProfile: Understanding and Steering Subjectivity in LLM Judges](judgeprofile_understanding_and_steering_subjectivity_in_llm_judges.md)

</div>

<!-- RELATED:END -->

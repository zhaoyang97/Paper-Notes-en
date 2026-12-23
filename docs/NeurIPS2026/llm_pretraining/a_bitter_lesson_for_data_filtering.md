---
distinctions: [Spotlight]
date: 2026-10-28
content_hash: 9dbf496f507cb71a
description: '[NeurIPS 2026][LLM Pretraining][Data Filtering] Through extensive scaling
  experiments across compute, epoch budgets, and model capacities, this paper demonstrates
  that unfiltered web data ultimately outperforms common heuristic and classifier-based
  filters in high-compute regimes, revealing a "bitter lesson" for data filtering.'
tags:
- NeurIPS 2026
- LLM Pretraining
- Data Filtering
- Pretraining Scaling Laws
- The Bitter Lesson
- Noise Robustness
- Common Crawl
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_pretraining/a_bitter_lesson_for_data_filtering/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_pretraining/a_bitter_lesson_for_data_filtering/) for clean math rendering, diagrams, and cross-venue search.

# A Bitter Lesson for Data Filtering

**Conference**: NeurIPS 2026  
**arXiv**: [2605.19407](https://arxiv.org/abs/2605.19407)  
**OpenReview**: [https://openreview.net/forum?id=1bGfOCtPWO](https://openreview.net/forum?id=1bGfOCtPWO)  
**Code**: [https://github.com/chrismohrii/bitter-lesson-data-filtering](https://github.com/chrismohrii/bitter-lesson-data-filtering)  
**Area**: LLM Pretraining  
**Keywords**: Data Filtering, Pretraining Scaling Laws, The Bitter Lesson, Noise Robustness, Common Crawl  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_pretraining/a_bitter_lesson_for_data_filtering/](https://en.papernotes.org/NeurIPS2026/llm_pretraining/a_bitter_lesson_for_data_filtering/)  

## TL;DR
In pretraining experiments on text extracted from Common Crawl, keeping the whole sampled pool did not win at low compute, but it reached lower validation loss than five tested filters with sufficiently large models and long training runs.

## Background & Motivation
Large language model pretraining often uses heuristics and quality classifiers to select documents from Common Crawl: when compute only allows a model to read a small fraction of the web, prioritizing more informative text can lower validation loss. In the paper's 670M-token sample, however, the reproduced RefinedWeb and DCLM-Baseline pipelines retained just 13% and 2.1% of the tokens, respectively.

With a larger training budget, discarded documents are no longer just an expense to avoid; they are also text missing from the smaller pool. A model can make more passes over a curated subset, but rereading the same documents may yield diminishing returns. **Core Idea: vary model size and training duration on the same base pool to find when the larger pool overtakes the advantage of filtering at low compute.**

## Method

### Overall Architecture
The paper studies pretraining data selection, not a new model architecture. The authors randomly sample pools of different sizes from DCLM-Pool; “unfiltered” means retaining every document in the sample, not training on raw HTML (DCLM-Pool already extracts text from pre-2023 Common Crawl pages). The **Same-Pool Filter Comparison** and **Noise Injection** start from the same small pool and test the effects of removing and adding documents, respectively. **Crossover Scaling** extends the RefinedWeb comparison to larger pools. The **Capacity Model** offers a post hoc explanation and is not part of training.

Rather than selecting data at a fixed budget, the paper asks how low the validation loss can go for a dataset $D$ when both parameter count $M$ and training steps $N$ are tunable. Here $\mathcal{A}$ denotes training and $\ell$ the evaluation loss:

$$\mathcal{L}^{\star}(D) := \min_{M, N} \; \ell(\mathcal{A}(D, M, N))$$

In practice, the authors take the best observed result over a finite sweep of model sizes and budgets, not a guaranteed unconstrained minimum. The diagram shows how the experiments and analysis relate; it is not an inference pipeline.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["DCLM-Pool<br/>Randomly sampled pools"] --> B["Same-Pool Filter Comparison<br/>Whole pool vs. filtered subsets"]
    A --> C["Noise Injection<br/>Small pool vs. augmented pools"]
    B --> D["Crossover Scaling<br/>Larger pools and extrapolation"]
    D -.-> E["Capacity Model<br/>Post hoc explanation"]
    C -.-> E
```

### Key Designs

**1. Same-Pool Filter Comparison: Change which documents are kept, not where they come from**

On the same pool of about 670M tokens, the authors separately apply a fastText English-score threshold, repetition thresholds at the line, paragraph, and n-gram levels, and a rule requiring at least two occurrences of specified English stop words. These are three independent comparisons, not successive filtering steps. The RefinedWeb reproduction combines those and other heuristics; DCLM-Baseline adds deduplication and fastText quality filtering. Using a common source and preserving the actual retention rates lets the study compare rereading a smaller subset with training on more distinct documents.

Each step budget gets an independent run with its own warmup and cosine decay schedule; the points are not simply checkpoints from one long run. The horizontal axis counts all training tokens processed, including repeated passes. Approximating FLOPs as six times the parameter count times the total number of training tokens lets the same runs form a compute–loss Pareto frontier. This separates efficiency at low budgets from the best observed loss after longer training (§3, Figures 1–2).

**2. Noise Injection: Separate meaningless distractors from text that retains document-level word counts**

The authors add two types of data without removing documents from the base pool. They generate 10,000 random words of 3–8 lowercase English letters, then draw words uniformly and join them with spaces to form documents. Separately, they take Common Crawl documents outside the pool and shuffle the words within each document, preserving its word frequencies and co-occurrences but breaking natural word order. The largest shuffled addition is eight times the base pool (+800%); the base pool itself is unfiltered web text, not a separately cleaned baseline.

The two comparisons test whether models tolerate artificial random text and whether they benefit from new documents that have lost their word order. For example, two words need not remain adjacent to co-occur in the same document. The authors offer this as a possible source of useful signal, but do not directly measure which statistics the model uses (§4, Figures 3–4).

**3. Crossover Scaling: Compare the whole pool with RefinedWeb at the same model size**

For each model size $M$ and pool size $m$, the crossover $N^\star(M,m)$ is the fewest steps at which training on the whole pool first yields strictly lower validation loss than the best RefinedWeb result across step budgets at the same parameter count. The two need not take the same number of steps. As the pool grows to 10B tokens, the crossover can move later at fixed model size; for the 80M model on the largest pool, no crossover is predicted. At fixed pool size, larger models generally need fewer epochs to cross. Some points in Figure 5 are extrapolated from curves that had not yet crossed, rather than observed directly.

To estimate the compute required for the full DCLM-Pool, the authors intersect the fitted crossover curves with two separate constraints: 600 total training tokens per non-embedding parameter, or exactly 4 epochs over the whole pool. They convert the intersections to FLOPs, then fit a power law from pool size to compute for each constraint. Both fits have $R^2$ above 0.99 in the fitted range and extrapolate to roughly $10^{30}$ FLOPs at 240T tokens. This predicts a crossover against RefinedWeb; it is not a full-pool training result or evidence that other filters lose at the same budget (§5, Figures 5–6, Appendix A.1).

**4. Capacity Model: Use low-rank linear prediction to explain competition among separable tasks**

Proposition 7.1 assumes that the input covariance support subspaces of the tasks are mutually orthogonal and that each task generates its output from a rank-one map plus independent, zero-mean noise $\xi$. For a linear predictor of rank at most $r$ on the mixture, the minimum population squared error is the noise floor plus the sum of the squares of the discarded singular values:

$$\min_{U, V} \mathbb{E}\left[ \|Y - UV^\top X\|^2 \right] = \sum_{j=r+1}^\rho \sigma_j^2 + \mathbb{E}\left[ \|\xi\|^2 \right]$$

Here $\sigma_j$ are the positive singular values of the combined task map weighted by the mixture input covariance, and $\rho$ is its effective rank. When $r \ge \rho$, the capacity-related error vanishes, but the irreducible noise does not. This is an example of when separable tasks need not interfere, not proof that transformers route web noise into independent channels. A separate simplified model in Appendix C.1 shows that filtering can still reduce prediction error if it preferentially retains the correct labels among similar examples.

### Loss & Training
The authors use Meta Lingua to train Llama-style dense transformers ranging from 15M to 7B parameters across the study, without specialized curricula or data weights. The context window is 1024 tokens, the batch size is $2^{19} = 524,288$ tokens, and warmup lasts 500 steps. Learning rates are $10^{-2}$ for 15M, $5 \times 10^{-3}$ for 80M, 330M, and 1B, and $10^{-3}$ for 7B; weight decay is tuned within $[0.1, 0.5]$. The authors evaluate each run 5 times and report the best checkpoint. Total cost exceeds 20,000 H200 GPU hours (Appendix A, Table 2).

The primary metric is mean negative log-likelihood (NLL; lower is better) across English C4, FineWeb-Edu, and Cosmopedia. Appendix B also evaluates PIQA, ARC-Easy, and SocialIQA; the trends are broadly similar, but the curves are noisier.

## Key Experimental Results

### Main Results
The table shows how many tokens each method retains from the same 670M-token pool (§3). The main text explicitly reports a best observed mean NLL of **3.37** for the 1B model on the unfiltered pool, with no visible plateau as model size increases. Figures 1–2 show the other comparisons without establishing exact final losses for every curve.

| Dataset | Data Kept | Processing |
|---------|----------:|------------|
| Unfiltered Common Crawl pool | 100% | Keeps all extracted text in the sampled pool |
| English filter | 28.2% | fastText English-score threshold |
| Repetition filter | 45.3% | Repetition thresholds at multiple granularities |
| Stop-word filter | 50.4% | At least two occurrences of specified stop words |
| RefinedWeb reproduction | 13% | Combined heuristic cleaning |
| DCLM-Baseline | 2.1% | Adds deduplication and quality filtering to the combined cleaning pipeline |

### Ablation Study
Figures 3 and 7 report mean loss over the full sequence and a diagnostic on document beginnings, respectively. The two metrics are not interchangeable.

| Comparison | Setting | Reported Result |
|------------|---------|-----------------|
| Add word-shuffled documents | 330M, after about 11B total training tokens | At tested ratios other than +800%, mean validation loss falls below that of the pool without added data |
| Highest word-shuffled ratio | 330M, +800%, trained up to 100B total tokens | No crossover observed; whether longer training would change this remains unknown |
| Add random strings | Across model sizes | The loss gap relative to the pool without added data narrows as models get larger |
| Predict only the first token | 330M, +200% word-shuffled, CC validation set | The advantage in mean full-sequence loss disappears |

### Key Findings
- **Both model capacity and training budget matter**: On the 670M-token pool, even with 100B total training tokens, the 15M model showed no advantage over the first four filters. Figure 1 shows that the whole pool overtook the filtered variants on tested models of 330M parameters and up. That scale is not a universal threshold.
- **Downstream trends and an additional control**: The question-answering benchmarks in Appendix B show a broadly similar but noisier trend. Even when DCLM-Baseline was expanded to 100M tokens, the whole pool and more loosely filtered variants beat it with sufficiently large models and long runs (Figures 10–11).
- **Factuality evidence is limited**: Table 1 covers only keyword-matched documents for four MMLU subjects, with GPT-5-mini judging whether documents support or refute the corresponding question–answer pairs. The mean counts for world religions are 5.89 versus 0.00; this is not an estimate of the factual error rate across Common Crawl.

## Highlights & Insights
- **Separate efficiency under a fixed budget from a dataset's best observed performance**: The same runs yield both learning curves and a compute–loss frontier. A filter that saves compute does not necessarily produce a subset that stays ahead after long training.
- **Distinguish data diversity from quality**: Shuffling documents from outside the pool retains some lexical information but not natural word order. A gain in full-sequence loss can coexist with no first-token gain, so the aggregate metric can hide position-specific effects.

## Limitations & Future Work
- **The compute threshold is a long-range extrapolation**: The largest tested pool was 10B tokens. The $10^{30}$ FLOPs estimate for a crossover against RefinedWeb at 240T tokens was not measured, and duplication in the full pool may differ from that in small samples. Filtering still matters when compute is limited.
- **Restriction to dense transformers**: Whether architectures such as mixture-of-experts (MoE) exhibit the same trend remains open.
- **Interactions with synthetic data and post-training are untested**: The study isolates base-model pretraining without specialized curricula. It does not establish the effects of increasingly prevalent generated web content, post-training, or alignment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Is a Document Educational or Just Wikipedia-Style? -- Pitfalls of Classifier-Based Quality Filtering](../../ACL2026/llm_pretraining/is_a_document_educational_or_just_wikipedia-style_--_pitfalls_of_classifier-base.md)
- [\[NeurIPS 2026\] Bridging Compute- and Data-Optimal Pretraining](https://en.papernotes.org/NeurIPS2026/llm_pretraining/bridging_compute_and_data_optimal_pretraining/)
- [\[NeurIPS 2026\] Extracting Training Data from Diffusion Language Models via Infilling](https://en.papernotes.org/NeurIPS2026/llm_pretraining/extracting_training_data_from_diffusion_language_models_via_infilling/)
- [\[NeurIPS 2026\] Z0-Inf: Zeroth Order Approximation for Data Influence](https://en.papernotes.org/NeurIPS2026/llm_pretraining/z0-inf_zeroth_order_approximation_for_data_influence/)
- [\[NeurIPS 2026\] Detecting RLVR Training Data via Structural Convergence of Reasoning](https://en.papernotes.org/NeurIPS2026/llm_pretraining/detecting_rlvr_training_data_via_structural_convergence_of_reasoning/)

</div>

<!-- RELATED:END -->

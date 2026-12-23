---
title: >-
  [Paper Note] Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior
description: >-
  [ICLR 2027][Pretraining][Synthetic Pre-pretraining] Evaluates synthetic pre-pretraining from 500M to 7B parameters and up to 100B tokens, showing persistent token efficiency gains driven by long-range retrieval rather than a grammatical prior.
tags:
  - ICLR 2027
  - Pretraining
  - Synthetic Pre-pretraining
  - Long-Range Retrieval
  - Scaling Laws
date: 2026-12-19
content_hash: e266a0087f08d710
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior/) for clean math rendering, diagrams, and cross-venue search.

# Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior

**Conference**: ICLR 2027  
**arXiv**: [2609.39827](https://arxiv.org/abs/2609.39827)  
**OpenReview**: [https://openreview.net/forum?id=P8cMuhbbfz](https://openreview.net/forum?id=P8cMuhbbfz)  
**Code**: [https://github.com/gucci-j/verify-ppt-at-scale](https://github.com/gucci-j/verify-ppt-at-scale)  
**Area**: LLM Pretraining  
**Keywords**: Synthetic Pre-pretraining, LLM Scaling, Long-Range Retrieval, Grammatical Prior, Pretraining Data Mixture  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior/](https://en.papernotes.org/ICLR2027/llm_pretraining/synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior/)  

## TL;DR
This paper presents the first large-scale empirical study of synthetic pre-pretraining (PPT) across 500M–7B parameters, up to 100B pretraining tokens, four realistic data mixtures, and five PPT tasks, demonstrating that PPT's downstream and token-efficiency gains persist at scale (saving at least 21B tokens at 3B) but arise from long-range positional retrieval rather than a grammatical prior.

## Background & Motivation
Pretraining (PT) large language models requires massive compute, routinely consuming tens of trillions of tokens. Recent studies (Hu et al., 2025; Mita et al., 2026) show that prepending a brief warm-up phase on synthetic non-natural language sequences—termed pre-pretraining (PPT), such as training on the interleaved bracket language $k$-Shuffle Dyck—improves subsequent natural-language PT token efficiency and downstream accuracy. The prevailing explanation attributes this benefit to a "grammatical prior," positing that PPT instills a hierarchical structural inductive bias before the model sees natural language vocabulary, which then transfers to natural language syntax.

Whether PPT remains practically useful in realistic foundation-model training has remained unresolved because prior evaluations diverge from modern PT along three axes. First, existing work tests models at or below 1B parameters, whereas larger Transformers (2B–7B+) can internalize hierarchical abstractions through standard gradient descent alone, potentially rendering PPT redundant. Second, prior runs terminate early at under 2B tokens with tiny batch sizes (e.g., 32), leaving open the possibility that reported gains are short-lived initialization artifacts under high gradient noise that wash out over extended optimization. Third, previous studies rely on web-only corpora like C4, whereas modern PT mixtures (SmolLM3, OLMo3, Marin) incorporate substantial source code and mathematics whose nested dependencies might already supply equivalent structural signals.

To test both the scalability and the underlying mechanism of PPT, the authors build a controlled four-dimensional evaluation framework spanning model scale, PT token budget, multi-domain data composition, and PPT task type, pairing ten general downstream benchmarks with linguistic competence diagnostics (BLiMP grammatical acceptability and verbatim retrieval). **Core idea: verify whether PPT survives parameter and horizon scaling up to 7B parameters and 100B tokens under realistic multi-domain mixtures, and contrast formal-grammar versus non-formal synthetic tasks to show that PPT works by inducing long-range positional retrieval rather than a natural-language grammatical prior.**

## Method

### Overall Architecture
Rather than proposing a new model architecture, the paper establishes a strictly controlled experimental and diagnostic pipeline—spanning synthetic pre-pretraining, large-scale pretraining, and dual-axis capability evaluation. Holding the SmolLM3 architecture, tokenizer, large batch size, and learning rate schedule fixed across all runs, every model starts from the same random initialization $\theta_0$. The PT-Only baseline trains directly on natural language data, while each PPT branch first minimizes negative log-likelihood for 500 steps (~1.05B tokens) on a synthetic or held-out control corpus to obtain $\theta_{\text{PPT}}$, resets optimizer moments and the learning rate scheduler, and then initializes 21B–100B tokens of PT from $\theta_{\text{PPT}}$. Checkpoints are evaluated every 1K steps across both general downstream benchmarks and linguistic diagnostics to separate the grammatical-prior hypothesis from long-range retrieval.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Random Init θ0<br/>SmolLM3 500M/1B/3B/7B"] --> B["Diverse PPT Task Suite<br/>500 steps / 1.05B tokens"]
    A -->|No warm-up baseline| C["Scaled Multi-Mixture PT Grid<br/>21B–100B tokens"]
    B -->|Load θ_PPT & reset optimizer| C
    C --> D["Dual-Axis Diagnostics & Multi-Checkpoint Eval<br/>10 Downstream + BLiMP + Verbatim"]
    D --> E["Mechanism Attribution<br/>Long-Range Retrieval vs Grammatical Prior"]
```

### Key Designs

**1. Diverse PPT Task Suite: Disentangling Formal Grammar from Long-Range Retrieval**

Prior PPT studies largely equate effective synthetic warm-up with formal languages encoding hierarchical syntax, making it impossible to tell whether transfer requires formal grammar or simply structured long-range dependencies. The authors therefore compare five PPT corpora under an identical training protocol: two formal languages ($k$-Shuffle Dyck with interleaved bracket pairs, and MP-Struct Core which adds explicit markers to disambiguate matching brackets), two non-formal structured synthetic tasks (Set, which removes duplicate tokens while preserving first-appearance order, and neural cellular automata NCA, which tracks state trajectories updated by local neighbor rules), plus an in-domain natural-language Control sampled disjointly from the target PT corpus.

The Control baseline isolates the effect of 500 extra optimization steps from the effect of synthetic data. Meanwhile, contrasting NCA against Set tests positional retrieval without formal grammar: NCA requires locating the corresponding cell from the preceding automaton state to predict the next state, whereas Set only requires tracking whether a token has appeared before without referencing any specific prior position. All synthetic tasks emit space-separated three-digit integers so each symbol maps to a fixed number of BPE pieces, uniformly filling the 4,096-token context window.

**2. Scaled Multi-Mixture PT Grid: Matching Realistic Foundation-Model Training**

To move beyond small-scale, noisy, web-only regimes, the study scales across four model sizes (500M, 1B, 3B, and 7B) and two PT budget tiers. The standard budget preserves the 10K-step horizon of Hu et al. (2025) while raising the global batch size to 512 sequences (~2.1M tokens/step at 4,096 context length), yielding 21B tokens—12.8× to 25.6× larger than prior PPT evaluations. The extended budget trains 3B models to 100B tokens (47,684 steps, ~33 tokens/parameter, surpassing Chinchilla compute-optimal ratios) and 7B models to 75.5B tokens.

Alongside the web-only C4 reference corpus, the grid covers three public Stage 1 multi-domain mixtures with documented ratios: web-dominant Marin (92.6% web, 6.1% code, 1.3% math), code/math-rich SmolLM3 (79.8% web, 12.0% code, 3.0% math), and STEM-heavy OLMo3 (76.9% web, 12.6% OCR academic PDFs, 7.1% code, 3.4% math). At 3B on Marin, the authors further run targeted composition ablations—17% Math, DCLM only, FineWeb-Edu only, and web-free Marin\DCLM (82% code, 18% math)—to directly test whether code and mathematics replace PPT.

**3. Dual-Axis Diagnostics & Multi-Checkpoint Eval: Eliminating Snapshot Noise and Testing Mechanism**

To directly probe the grammatical-prior claim of Hu et al. (2025), every run is evaluated on both general capability and linguistic competence. General capability aggregates ten benchmarks across four categories: Reading Comprehension (RACE, ReCoRD), Science QA (SciQ, ARC-Easy, OpenBookQA), Commonsense Reasoning (HellaSwag, PIQA, COPA, SocialIQA), and Language Modeling (LAMBADA). Linguistic competence adopts the exact two benchmarks from prior work: BLiMP (12 minimal-pair paradigm groups across semantics, morphology, and syntax) for grammatical acceptability, and Verbatim Retrieval (Armeni et al., 2022/2024), which measures mean negative log-likelihood (NLL, lower is better) when repeating a previously presented noun list in context.

Crucially, the authors show that single-checkpoint evaluation is highly unreliable for BLiMP: half of the 12 scale-mixture pairs flip sign between the final 10K snapshot and the second-half average. Consequently, all runs are evaluated every 1K steps and summarized by the mean and standard deviation (SD) of paired differences over steps 5K–10K, defining a gain as "stable" when its mean exceeds its SD across checkpoints. Three random seeds at 3B Marin further confirm that downstream conclusions are robust to initialization and data-order variance.

### Loss & Training
Both PPT and PT optimize the standard autoregressive negative log-likelihood objective:

$$\mathcal{L}(\theta; \mathcal{D}) = \mathbb{E}_{x \sim \mathcal{D}} \left[ -\sum_{t=1}^{|x|} \log p_{\theta}(x_t \mid x_{<t}) \right]$$

All models share the SmolLM3 architecture (grouped-query attention with 4 KV heads, RoPE base 50,000, 128,256 vocabulary, tied embeddings) in bfloat16, trained via Nanotron with FlashAttention-2 and FlashOptim's `flash_adamw` ($\beta_1=0.9, \beta_2=0.95$, weight decay 0.1, gradient clip 1.0) under a Warmup-Stable-Decay (WSD) schedule (linear warmup for 1K/2K steps, cosine decay over the final 10%; peak LR $5\times 10^{-4}$ for 500M–3B and $3\times 10^{-4}$ for 7B). On 16 A100 40GB GPUs, the 500-step PPT phase for the 3B model takes 3 hours 32 minutes (~56.5 GPU hours), accounting for only 4.74% of the 21B-token PT wall-clock time.

## Key Experimental Results

### Main Results
Table 1 summarizes the paired differences (5K–10K step mean ± SD) of $k$-Shuffle Dyck PPT and Control relative to PT-Only across 500M–3B models at the standard 21B PT budget; Table 2 summarizes the extended-budget scaling runs at 3B (up to 100B tokens) and 7B (up to 75.5B tokens).

| Scale / Mixture | Downstream Avg Δ (Dyck) | Downstream Avg Δ (Control) | BLiMP Δ (Dyck) | Verbatim NLL Δ ↓ (Dyck) |
|---|---|---|---|---|
| 500M / C4 | +0.28 ± 0.23 | -0.60* | -0.56 ± 0.99 | -0.064 ± 0.047 |
| 500M / SmolLM3 | +0.98 ± 0.94 | -0.21* | -0.28 ± 2.02 | -0.020 ± 0.036 |
| 500M / OLMo3 | +0.66 ± 0.62 | -0.24* | +0.64 ± 1.02 | -0.066 ± 0.072 |
| 500M / Marin | +1.39 ± 0.57 | +0.54* | +0.26 ± 1.36 | -0.084 ± 0.033 |
| 1B / C4 | +2.23 ± 0.73 | +0.47* | +0.34 ± 1.03 | -0.058 ± 0.027 |
| 1B / SmolLM3 | +1.72 ± 0.47 | +0.42* | +0.71 ± 1.19 | -0.058 ± 0.049 |
| 1B / OLMo3 | -0.47 ± 0.68 | -0.31* | +4.10 ± 1.91 | -0.023 ± 0.034 |
| 1B / Marin | +2.00 ± 0.33 | +0.85* | +1.61 ± 1.76 | -0.039 ± 0.021 |
| 3B / C4 | +1.32 ± 0.55 | +0.01* | +1.66 ± 1.77 | -0.093 ± 0.028 |
| 3B / SmolLM3 | +1.75 ± 0.35 | +0.37* | +0.67 ± 1.93 | -0.030 ± 0.046 |
| 3B / OLMo3 | +0.04 ± 1.21 | +0.13* | +0.05 ± 1.67 | -0.056 ± 0.071 |
| 3B / Marin | +1.95 ± 0.54 | +0.12* | -0.27 ± 0.97 | -0.073 ± 0.024 |

*Note: Control downstream averages are unweighted 10-task means computed from Appendix Table 7 for reference (the main text reports scale-level Control averages of -0.2 at 500M, +0.4 at 1B, and +0.2 at 3B; ⚠️ refer to Figure 2 in the original paper for exact category-weighted Control bars). Dyck values are taken directly from Table 2 and Appendix Table 9.*

| Extended Setting | PT Budget | Downstream Avg Δ (Dyck vs PT-Only) | BLiMP Δ | Verbatim NLL Δ ↓ | Token Efficiency Highlight |
|---|---|---|---|---|---|
| 3B / C4 | 21B → 100B | +1.2 → +1.6 (mean +1.0) | +3.0 → -15.5 | -0.039 → +0.008 | Retains +1.6 gain at 100B |
| 3B / Marin | 21B → 100B | +1.1 → +1.2 (mean +1.3) | -3.1 → -0.6 | -0.015 → -0.039 | Reaches 62.3 at 63B vs 62.0 at 84B PT-Only (saves ≥21B tokens) |
| 7B / Marin | 21B → 75.5B | +0.5 → +1.0 (mean +0.6) | -0.2 → -1.1 | +0.008 → -0.029 | Positive at all 4 budget points; largest gain (+1.0) at 75.5B |

### Ablation Study
At the 3B scale, the authors ablate both PT data composition on Marin (Table 3a) and the PPT task across all four mixtures (Table 3b), reporting 5K–10K paired differences over PT-Only:

| Ablation / Config | RC | Sci. QA | CR | LM | Avg | BLiMP (%) | Verbatim NLL ↓ | Note |
|---|---|---|---|---|---|---|---|---|
| **(a) PT Data Composition (3B Marin, Dyck)** | | | | | | | | |
| Marin (full, 92.6% Web) | +0.6 | +2.3 | +1.8 | +3.1 | +1.9 ± 0.5 | -0.3 ± 1.0 | -0.073 ± 0.024 | Full multi-domain reference |
| 17% Math (76.9% Web) | +1.0 | +2.2 | +1.8 | +3.1 | +2.0 ± 0.3 | -0.3 ± 1.6 | -0.024 ± 0.014 | 13× math share; gain unchanged |
| DCLM only (100% Web) | +0.8 | +1.6 | +1.6 | +2.1 | +1.5 ± 0.3 | +0.0 ± 2.0 | -0.054 ± 0.043 | Web-only retains most of the gain |
| FineWeb-Edu only | +0.5 | +0.0 | +1.9 | +1.5 | +1.0 ± 0.4 | -1.5 ± 3.9 | -0.042 ± 0.050 | Educational web retains +1.0 gain |
| Marin \ DCLM (0% Web) | +0.4 | +0.6 | -0.9 | +0.6 | +0.2 ± 0.5 | +0.4 ± 1.4 | -0.012 ± 0.041 | Removing web (82% code + 18% math) collapses gain |
| **(b) PPT Task Type (3B, 4-mixture mean)** | | | | | | | | |
| PT-Only (absolute) | 50.7 | 50.1 | 55.9 | 40.8 | 49.4 | 79.0 | 3.308 | Random-init baseline |
| $k$-Shuffle Dyck (formal) | +1.1 | +1.3 | +0.9 | +1.7 | +1.3 | +0.5 | -0.063 | Improves 3/4 mixtures; long-range bracket matching |
| MP-Struct Core (formal) | +0.7 | +0.9 | +0.7 | +1.5 | +0.9 | +0.6 | -0.044 | Improves 3/4 mixtures; explicit structural markers |
| NCA (non-formal) | +0.8 | +1.6 | +0.8 | +1.4 | +1.2 | +1.3 | -0.082 | Improves 3/4 mixtures; retrieves prior cell state |
| Set (non-formal) | -6.2 | -6.2 | -5.2 | -11.2 | -7.2 | -2.3 | +0.587 | Improves 0/4 mixtures; no positional retrieval, severe drop |

### Key Findings
- **Gains survive scale and extended budgets, driven by synthetic data rather than extra steps**: Across the 12 standard 21B configurations, 9 gain at least +0.6 points on the downstream average (mean +1.6 among them), with no degradation from 500M (+0.8) to 1B (+1.4) and 3B (+1.3), whereas Control remains near PT-Only (-0.2 / +0.4 / +0.2). Extending PT to 100B (3B) and 75.5B (7B) keeps all 14 budget checkpoints positive and saves at least 21B PT tokens on 3B Marin.
- **The grammatical-prior hypothesis fails at scale**: Although $k$-Shuffle Dyck has a slightly positive BLiMP mean in 9/12 pairs, only 1/12 is stable (versus 10/12 for downstream average), and only 4/14 extended-budget points improve on BLiMP (dropping -15.5 points on 3B C4 at 100B). Subgroup analysis shows that Morphology and Syntax—the exact hierarchical phenomena $k$-Shuffle Dyck is supposed to transfer—are unstable in 20/24 cases, while variance concentrates in lexical/pragmatic Semantics (mean checkpoint SD 5.7).
- **Long-range positional retrieval explains which tasks work**: Verbatim Retrieval NLL improves in 12/12 standard pairs (7/12 stable) and 10/14 extended checkpoints. Crucially, the non-formal NCA task (+1.2 downstream, -0.082 Verbatim NLL) matches formal languages, whereas Set—which only checks token membership without locating a specific prior position—degrades downstream accuracy by -7.2 points and worsens Verbatim NLL by +0.587. This aligns with downstream gains being largest on passage-dependent tasks (ReCoRD and HellaSwag improve in 12/12 pairs; LAMBADA in 10/12).
- **Code and math do not make PPT redundant, but web text is necessary**: Increasing Marin's math share 13× (1.3% → 17.0%) leaves the PPT gain intact (+2.0 vs +1.9), whereas removing web text entirely (Marin\DCLM) collapses it to +0.2. Because 17% Math matches OLMo3's 76.9% web share yet still gains +2.0, OLMo3's weak PPT response at 1B/3B remains unexplained by web or math ratios alone.

## Highlights & Insights
- **Clean mechanistic falsification via non-formal controls and multi-checkpoint statistics**: By pairing NCA and Set (two non-formal tasks that differ specifically in positional retrieval) with 5K–10K multi-checkpoint variance tracking, the paper exposes how single-checkpoint BLiMP evaluations can mislead and cleanly separates retrieval from syntax.
- **High leverage at negligible compute overhead**: A 500-step (~1.05B token) synthetic warm-up costs less than 5% of a 21B PT run (and ~1% of a 100B run) yet recovers at least 21B tokens of pretraining progress at 3B, making PPT a low-cost, practical addition to modern pretraining pipelines.
- **Actionable guidance for designing next-generation PPT corpora**: Because transfer does not depend on mimicking natural-language hierarchical grammar, future synthetic PPT tasks can directly target long-range pointer chasing, state copying, and positional retrieval rather than complex formal grammars.

## Limitations & Future Work
- **Compute-bounded 7B coverage**: Because the 3B experiments alone consume ~1.07T PT tokens, 7B evaluation is restricted to Marin and $k$-Shuffle Dyck up to 75.5B tokens (~11 tokens/parameter versus 33 at 3B), leaving larger scales (14B–70B) and trillion-token regimes untested.
- **Unresolved OLMo3 anomaly**: Neither web share nor math share accounts for why OLMo3 is the only mixture that fails to benefit from PPT across multiple scales (it includes 12.6% olmOCR academic PDFs and has a noticeably lower PT-Only baseline of 42.8 at 3B vs 54.3 for Marin); isolating the responsible OLMo3 component is left to future work.
- **Behavioral rather than circuit-level evidence**: While task ablations and verbatim retrieval strongly support the long-range retrieval account, the study does not perform mechanistic interpretability (e.g., probing attention heads or induction circuits) to confirm what internal structures PPT initializes.
- **Future directions**: Designing purpose-built long-range retrieval PPT tasks and testing whether PPT accelerates long-context adaptation (32K–128K windows) or mid-training stages are natural next steps.

## Related Work & Insights
- **vs Hu et al. (2025) (*Between Circuits and Chomsky*)**: Hu et al. introduced $k$-Shuffle Dyck PPT and attributed its gains to a grammatical prior, but evaluated only ≤1B models, ≤2B PT tokens, and web-only data. This paper confirms that downstream and efficiency gains survive at 500M–7B and up to 100B tokens on multi-domain mixtures, while refuting the grammatical-prior explanation in favor of long-range retrieval.
- **vs Mita et al. (2026) (MP-Struct Core) and Lee et al. (2026) (NCA)**: Mita et al. added explicit structural markers to reduce bracket-matching ambiguity, and Lee et al. warmed up LMs on neural cellular automata trajectories. Evaluating both at 3B across four mixtures reveals comparable gains across formal and non-formal tasks, showing that unambiguous positional retrieval—not formal grammar—is the shared driver.
- **vs Jiang et al. (2026) (Procedural Pretraining / Set)**: Jiang et al. proposed warming up LMs with abstract algorithmic tasks, but this study demonstrates that at scale with large batches, Set severely harms downstream performance (-7.2 points) because deduplication can be solved via membership tracking without positional retrieval.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Compellingly overturns the dominant grammatical-prior explanation of PPT at scale and reframes it around long-range positional retrieval.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 500M–7B parameters, up to 100B tokens, 4 realistic mixtures, and 5 PPT tasks with multi-checkpoint statistics and multi-seed checks (>1T total PT tokens at 3B alone).
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and transparent about checkpoint variance, compute boundaries, and the unresolved OLMo3 exception.
- Value: ⭐⭐⭐⭐⭐ Delivers an immediately actionable, low-cost pretraining finding alongside a sharp design principle for future synthetic PPT tasks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Small-Scale Experiments: Are We There Yet?](small-scale_experiments_are_we_there_yet.md)
- [\[ICLR 2026\] Synthetic Bootstrapped Pretraining](../../ICLR2026/llm_pretraining/synthetic_bootstrapped_pretraining.md)
- [\[ICLR 2027\] Self-Play Pretraining with Zero Data](self-play_pretraining_with_zero-data.md)
- [\[ICLR 2027\] Nested Sparsity for Scalable Pretraining and Continual Learning](nested_sparsity_for_scalable_pretraining_and_continual_learning.md)
- [\[ICLR 2027\] SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers](smelt_scaling_laws_for_compute-matched_moe_looped_transformers.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection
description: >-
  [NeurIPS 2026][Safety][LLM Watermarking] This paper proposes TextSeal, a distortion-free LLM watermarking framework that restores output diversity via dual-key routing and natively supports speculative decoding, enhances detection sensitivity using continuous entropy weighting with moment-matched Gamma approximation, and achieves robust multi-region localization under extreme dilution while enabling distillation radioactivity tracking.
tags:
  - "NeurIPS 2026"
  - "Safety"
  - "LLM Watermarking"
  - "Distortion-Free Sampling"
  - "Dual-Key Routing"
  - "Localized Watermark"
  - "Model Distillation"
date: 2026-10-30
content_hash: c701c9c4501eb86a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/textseal_a_localized_llm_watermark_for_provenance_distillation_protection/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/textseal_a_localized_llm_watermark_for_provenance_distillation_protection/) for clean math rendering, diagrams, and cross-venue search.

# TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12456](https://arxiv.org/abs/2605.12456)  
**Paper**: [https://arxiv.org/abs/2605.12456](https://arxiv.org/abs/2605.12456)  
**Code**: [https://github.com/facebookresearch/textseal](https://github.com/facebookresearch/textseal)  
**Area**: Safety  
**Keywords**: LLM watermarking, distortion-free sampling, dual-key routing, entropy-weighted detection, multi-region localization, distillation radioactivity  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/textseal_a_localized_llm_watermark_for_provenance_distillation_protection/](https://en.papernotes.org/NeurIPS2026/llm_safety/textseal_a_localized_llm_watermark_for_provenance_distillation_protection/)  

## TL;DR

TextSeal introduces a distortion-free large language model watermarking scheme that restores generation diversity via dual-key routing while natively supporting speculative decoding, integrates entropy-weighted Gamma hypothesis testing with dyadic geometric cover search for robust multi-region localization under heavy dilution, and transfers watermark radioactivity through model distillation for intellectual property protection.

## Background & Motivation

As large language models are increasingly deployed across enterprise production systems, establishing verifiable content provenance and intellectual property safeguards has become critical for compliance with emerging regulations such as the EU AI Act, as well as for mitigating unauthorized distillation and dataset scraping. In production serving, watermarking algorithms must adhere to the single-token non-distortion property, ensuring that the expected marginal token selection distribution remains mathematically identical to the unwatermarked LLM's original probability distribution, thereby preserving text generation quality and reasoning performance.

Existing distortion-free watermarking methods encounter fundamental operational bottlenecks. The standard Gumbel-max sampling framework provides an optimal detectability-quality Pareto frontier and strict non-distortion, but is fully deterministic: for a fixed prompt and secret key, the decoding loop produces identical output, eliminating diversity and triggering severe degenerative loops when repeated context $n$-grams lock the pseudorandom function onto the same token; tournament-sampling alternatives like SynthID-Text alleviate determinism but incur substantial inference overhead (~1.1% sampling latency), and its default Bayesian detector lacks rigorous, distribution-independent false positive rate (FPR) calibration; furthermore, in real-world scenarios where AI outputs are spliced into human-written documents, global statistical detectors suffer catastrophic signal degradation under text dilution and fragmentation, failing to localize watermarked spans.

To resolve these structural tensions, this work reimagines the Gumbel-max sampling and detection paradigm. **Core idea: alternate between two secret keys via random routing during generation to eliminate deterministic loops while naturally accommodating speculative decoding, and combine lightweight proxy entropy weighting, moment-matched Gamma calibration, and dyadic geometric cover search to achieve dilution-resistant multi-region localization and distillation radioactivity tracking at zero inference latency.**

## Method

### Overall Architecture

TextSeal bifurcates into a lightweight embedding module and an adaptive detection pipeline. During autoregressive decoding, the generator dynamically routes each step between two secret keys $k^{(1)}$ and $k^{(2)}$ with probability $\alpha$, generating uniform pseudorandom values across vocabulary tokens via a keyed pseudorandom function (PRF) and executing Gumbel-max selection; this design strictly preserves single-token non-distortion while seamlessly integrating into speculative decoding and multi-token prediction (MTP) serving runtimes.

In the detection phase, given a candidate document, the detector recomputes PRF values under both keys and combines their token-level signals via early fusion. A lightweight auxiliary proxy model estimates per-token prediction entropy to construct continuous entropy weights, which are calibrated into an analytic Gamma null distribution using moment matching to yield exact, unskewed $p$-values. Finally, for spliced or edited documents, the detector executes a geometric cover search over dyadic windows and applies an adaptive ensemble across global, single-best, and multi-region hypotheses with Bonferroni correction, optionally refining sentence-level boundaries via localized density smoothing.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Context History & LLM Logits pt"] --> B["Dual-Key Routing Generation<br/>Random switch between k(1)/k(2) with prob α"]
    B --> C["Gumbel-Max Distortion-Free Sampling<br/>xt = argmax Rv^(1/pv)"]
    C --> D["Dual-Key Early Fusion Scoring<br/>si = (1-α)si(1) + α si(2)"]
    D --> E["Entropy-Weighted Gamma Hypothesis Testing<br/>Lightweight proxy entropy & moment matching"]
    E --> F["Geometric Cover Search & Adaptive Ensemble<br/>Dyadic multi-region extraction + Bonferroni tax"]
    F --> G["High-Resolution Density Smoothing<br/>Local moving average marks watermarked spans"]
```

### Key Designs

**1. Dual-Key Routing Generation: Eliminating Deterministic Loops with Speculative Decoding Alignment**

To overcome the output determinism and repetitive loop traps of standard single-key Gumbel-max sampling, TextSeal selects primary key $k^{(1)}$ with probability $1-\alpha$ and secondary key $k^{(2)}$ with probability $\alpha \in [0, 0.5]$ at each decoding step $t$. For the active key $k$, the PRF hashes context window $\mathbf{w}=(x_{t-k},\dots,x_{t-1})$ and candidate token $v$ into a uniform pseudorandom draw $R_v^{(k)} \in [0, 1]$, selecting:
$$x_t = \arg\max_{v \in \mathcal{V}} \left(R_v^{(k)}\right)^{1 / p_v^{(t)}}$$
Because marginalizing over key choice and seed draws preserves $\mathbb{P}(x_t = v) = p_v^{(t)}$, the sampling rule is provably single-token non-distortionary. In speculative decoding pipelines, key $k^{(1)}$ is assigned to draft-model accepted tokens while key $k^{(2)}$ is assigned to target-model resampled corrections; the empirical draft acceptance rate naturally governs $\alpha$, unifying watermark injection with inference acceleration without runtime latency.

At detection time, because the detector is agnostic to which key generated each token, independent late fusion (testing each key across the whole sequence and aggregating via Fisher's method) treats the minority key's tokens as background noise. TextSeal introduces token-level Early Fusion:
$$s_i = (1 - \alpha) s_i^{(1)} + \alpha s_i^{(2)}, \quad \text{where } s_i^{(j)} = -\ln(1 - R_i^{(j)})$$
Under the null hypothesis $\mathcal{H}_0$, $s_i$ has unit mean and reduced variance $\theta_R = \alpha^2 + (1-\alpha)^2 \le 1$. Signal-to-noise ratio analysis formally demonstrates that early fusion strictly dominates late fusion for any $\alpha \in (0, 1)$ by preserving complementary evidence distributed across both keys.

**2. Continuous Entropy Weighting and Moment-Matched Gamma Calibration: Amplifying Informative Tokens**

In low-entropy positions where the top token has probability close to 1, the PRF values exert minimal influence on the argmax outcome, embedding virtually no watermark signal; accumulating unweighted scores across such positions dilutes the overall test statistic. TextSeal estimates local entropy $H_i$ via a single forward pass of a lightweight proxy model (such as a 4-bit quantized Qwen 3.5-0.8B) and assigns continuous normalized weights:
$$w_i^{\text{ent}} = 0.1 + 0.9 \cdot \frac{H_i - H_{\min}}{H_{\max} - H_{\min}}$$
Unlike hard-thresholding approaches that discard low-entropy tokens and introduce distribution distortion, this continuous weighting retains all tokens while scaling their contributions according to signal strength. Because the weighted sum $S_{\text{combined}} = \sum_{i=1}^n w_i^{\text{ent}} s_i$ follows a hypoexponential distribution whose analytic evaluation suffers from numerical instability, TextSeal matches the first two moments to a Gamma distribution $\mathrm{Gamma}(k_{\text{new}}, \theta_{\text{new}})$:
$$\theta_{\text{new}} = \theta_R \frac{\sum (w_i^{\text{ent}})^2}{\sum w_i^{\text{ent}}}, \quad k_{\text{new}} = \frac{(\sum w_i^{\text{ent}})^2}{\theta_R \sum (w_i^{\text{ent}})^2}$$
This delivers a closed-form, well-calibrated $p$-value using the standard incomplete gamma function, establishing strict frequentist false-positive rate control without empirical heuristic tuning.

**3. Geometric Cover Search and Adaptive Ensemble: Resolving Dilution and Fragmented Localization**

In mixed documents where AI-generated segments are embedded in human text, global detectors suffer a quadratic signal-to-noise collapse $O(w^2/n)$. Exhaustive evaluation over all $O(n^2)$ possible spans introduces computational bottlenecks and insurmountable multiple-testing penalties. TextSeal establishes a dyadic geometric grid of window lengths $L \in \{L_0, 2L_0, \dots, 2^{\lfloor \log_2 n \rfloor}\}$ with a stride of $L/2$, bounding candidate windows to $M \approx 4n / L_{\min}$ while guaranteeing at least 50% geometric coverage over any span of length $\ge L_{\min}$.

The detector executes a two-stage greedy extraction: precomputing prefix sums of raw scores for $O(1)$ window filtering, then computing rigorous entropy-weighted Gamma $p$-values only for top candidates. To dynamically adapt across editing patterns, the system forms a three-way adaptive ensemble:
$$\log_{10} p_{\text{final}} = \min \left(\log_{10} p_{\text{global}}, \, \log_{10} p_{\text{single}} + \log_{10} M, \, \log_{10} p_{\text{multi}} + \log_{10} \binom{M}{y} + \log_{10} Y_{\max}\right) + \log_{10} 3$$
This penalizes localization searches with exact Bonferroni taxes while maintaining full-text power on unedited documents. Under extreme dilution, the localized test's variance reduction easily overcomes the logarithmic search tax, enabling confident detection even at 30× dilution. Once $\mathcal{H}_0$ is rejected, the search tax is dropped and local weighted moving averages $\bar{S}_i > \tau$ produce high-resolution sentence-level span annotations.

### Loss & Training

As an inference-time sampling and statistical detection framework, TextSeal introduces zero modifications to model parameters during deployment. Generation evaluates the fused dual-key PRF solely on survivor tokens within top-$p$ filtering (~200 tokens), adding only 0.07 ms latency per token ($\le 0.3\%$ overhead) without requiring model training.

For **distillation radioactivity protection**, TextSeal establishes a post-hoc provenance pipeline: reasoning traces generated by a watermarked teacher model (DeepSeek-R1-Distill-Qwen-14B) are filtered through formatting, think-closure, and repetition checks, then distilled into a student model (Qwen2.5-3B) via LoRA (rank 128, learning rate 2e-5). Audit detection performs a single teacher-forcing forward pass across training traces to record the student's top-1 predictions $\hat{x}^{(t)}$, scoring them with the watermark PRF under intra-trace and global $n$-gram deduplication. Using concave normalized-entropy weighting $w_i^{\text{ent}} = \sqrt{\hat{H}_i}$, the test detects internalized watermark bias at $p = 3.7 \times 10^{-110}$, confirming unauthorized distillation without white-box student weights.

## Key Experimental Results

### Main Results

Primary evaluations are conducted using Qwen 3.5-27B (temperature $T=0.8$, top-$p=0.9$) on ELI5 (400-token completions) and 12 challenging reasoning benchmarks (3,000-token reasoning budget), comparing against unwatermarked generation, standard Gumbel-Max, and SynthID-Text. In addition, an extensive double-blind human A/B evaluation across 6,000 question-answer pairs spanning 5 languages (English, Arabic, Chinese, Hindi, Japanese) is conducted with Three-way Majority Voting and Two One-Sided Tests (TOST) equivalence testing.

**Table 1: Downstream benchmark performance across 12 tasks (Qwen 3.5-27B, T=0.6 / 1.0, Accuracy %)**

| Domain | Benchmark | Unwatermarked (T=0.6) | TextSeal (T=0.6) | Unwatermarked (T=1.0) | TextSeal (T=1.0) | Conclusion |
|---|---|---|---|---|---|---|
| Math Reasoning | AIME | 40.1 | 41.1 | 35.8 | 37.1 | +1.0% / +1.3% (within sampling variance) |
| Math Reasoning | MATH | 79.8 | 79.8 | 78.4 | 77.9 | 0.0% / -0.5% (identical performance) |
| Math Reasoning | GSM8K | 95.4 | 96.0 | 96.1 | 96.1 | +0.6% / 0.0% (identical performance) |
| Code Generation | HumanEval | 97.0 | 93.3 | 98.2 | 94.5 | -3.7% (minor missing type import annotations) |
| Code Generation | MBPP | 50.2 | 49.2 | 49.3 | 48.5 | -1.0% / -0.8% (within standard deviation) |
| General Knowledge | MMLU | 49.2 | 51.5 | 46.4 | 48.9 | +2.3% / +2.5% (fully preserved) |
| Complex QA | GPQA | 50.5 | 50.0 | 42.9 | 45.5 | -0.5% / +2.6% (fully preserved) |
| Factual QA | SimpleQA | 15.8 | 16.0 | 15.5 | 13.7 | +0.2% / -1.8% (within noise margin) |
| Common Sense | HellaSwag | 94.7 | 94.8 | 94.6 | 94.6 | +0.1% / 0.0% (identical performance) |
| Common Sense | WinoGrande | 93.2 | 93.5 | 93.6 | 93.8 | +0.3% / +0.2% (identical performance) |
| Scientific QA | ARC-Easy | 93.4 | 93.7 | 93.8 | 92.8 | +0.3% / -1.0% (identical performance) |
| Scientific QA | ARC-Challenge | 88.3 | 88.5 | 86.6 | 86.0 | +0.2% / -0.6% (identical performance) |
| **All Benchmarks** | **12-Task Average** | **70.6** | **70.6** | **69.3** | **69.1** | **0.0% / -0.2% (zero degradation)** |

**Table 2: Multilingual human preference evaluation and TOST equivalence testing (6,000 QA pairs, 3 annotators)**

| Language | Sample Size $N$ | Prefer WM | Prefer Base | Ties | Net Win Rate | Binomial $p$-value | TOST Result ($\Delta=5\%$) |
|---|---|---|---|---|---|---|---|
| English | 2,000 | 124 | 146 | 1,730 (86.5%) | -1.10% | 0.20 | Statistically Equivalent ($p < 0.001$) |
| Arabic | 1,000 | 201 | 181 | 618 (61.8%) | +2.00% | 0.33 | Marginally Equivalent ($p = 0.062$) |
| Chinese | 1,000 | 84 | 74 | 842 (84.2%) | +1.00% | 0.47 | Statistically Equivalent ($p < 0.001$) |
| Hindi | 1,000 | 91 | 89 | 820 (82.0%) | +0.20% | 0.94 | Statistically Equivalent ($p < 0.001$) |
| Japanese | 1,000 | 143 | 130 | 727 (72.7%) | +1.30% | 0.47 | Statistically Equivalent ($p = 0.013$) |
| **Overall** | **6,000** | **643** | **620** | **4,737 (79.0%)** | **+0.38%** | **0.54** | **Statistically Equivalent ($p < 0.001$)** |

### Ablation Study

**Table 3: Diversity mechanism Pareto frontiers, detector proxy scaling, and radioactivity weighting ablations**

| Ablation Dimension | Configuration / Variant | Detection Power ($-\log_{10} p$) | Diversity / Overhead Metric | Key Empirical Insight |
|---|---|---|---|---|
| **Diversity Strategies** | Periodic Skip ($\alpha$) | Low (~2.5) | Intermediate Self-BLEU | Signal is uniformly attenuated by $(1-\alpha)$, sub-optimal frontier |
|  | Stochastic Mixing ($a$) | Worst (~1.8) | Elevated Self-BLEU | Dominated across all operating points; noise degrades signal |
|  | Late Fusion Dual-Key (Fisher) | Moderate (~3.8) | Matches Early Fusion | Minority key tokens treated as noise in full-sequence test |
|  | **Early Fusion Dual-Key (TextSeal)** | **Very High ($\ge 6.2$)** | **Optimal Frontier (Low Self-BLEU)** | **Co-defines optimal frontier with entropy skip; natively maps to MTP** |
| **Proxy Model Scaling** | Unweighted Baseline | 4.8 | 0 ms / 0 GB VRAM | Baseline detection floor; diluted by non-informative tokens |
|  | Full 27B Generator Forward | 8.2 | 0.213 ms / 50.1 GB VRAM | Theoretical detection ceiling, but compute and memory prohibitive |
|  | **4-bit 0.8B Proxy (TextSeal)** | **6.2 (+1.4 orders)** | **0.115 ms / 1.4 GB VRAM** | **Recovers most detection boost at 35× lower memory footprint** |
| **Radioactivity Scoring** | Uniform Unweighted | 83.7 | — | Baseline radioactivity detection ($p = 2.1 \times 10^{-84}$) |
|  | Raw Entropy Power ($H^{1.0}, H^{1.5}$) | 83.5 | — | Sensitive to absolute entropy scale; no discernible gain |
|  | **Concave Entropy Transform ($\sqrt{\hat{H}_i}$)** | **109.4** | — | **Boosts signal by 25 orders of magnitude ($p = 3.7 \times 10^{-110}$)** |

### Key Findings

- **Dominance on the Diversity-Detectability Frontier**: TextSeal strictly dominates SynthID-Text and alternative Gumbel modifications across all diversity trade-offs, delivering several orders of magnitude lower detection $p$-values at matched Self-BLEU scores.
- **Robustness Against Long-Document Dilution**: Embedding a 400-token watermarked passage into a 12,000-token unwatermarked Wikipedia document (30× dilution, 3.3% AI content) completely neutralizes global baselines by 4,000 tokens, whereas TextSeal's adaptive ensemble retains confident detection ($-\log_{10} p > 4$).
- **Zero Impact on Speculative Serving**: In multi-token prediction (MTP) speculative decoding on Qwen 3.5 (2B to 27B), draft acceptance rates remain unchanged (29%–46%), perplexity is identical, and per-token sampling overhead is constrained to ~0.07 ms (3× faster than SynthID).
- **Inherited Radioactive Distillation Tracing**: Distilling a watermarked DeepSeek-R1-14B teacher into a Qwen2.5-3B student transfers significant watermark bias to the student model's top-1 predictions ($p \le 10^{-35}$ to $10^{-110}$) while maintaining student accuracy parity (GSM8K at 79.9% vs. 64.5% base model).

## Highlights & Insights

- **Token-Level Early Fusion Provably Dominates Sequence-Level Late Fusion**: The paper mathematically proves that combining dual-key scores per token compresses null variance to $\alpha^2+(1-\alpha)^2 \le 1$, yielding a higher Z-score than applying Fisher or Bonferroni combination over independent full-sequence tests.
- **Speculative Decoding Reinterpreted as a Watermark Diversity Generator**: Rather than viewing speculative decoding draft-correction divergence as a source of watermark disruption, TextSeal maps draft and target acceptance/rejection to its two secret keys, turning runtime serving mechanics directly into the diversity-routing parameter $\alpha$.
- **Decoupling Statistical Rejection from Spatial Boundary Localization**: To counter combinatorial multiple-testing taxes that force greedy cover algorithms to prematurely drop small intervals, TextSeal separates verification from annotation—first achieving rigorous family-wise error control, then dropping search penalties to apply local density smoothing for granular boundary recovery.

## Limitations & Future Work

- **Inherent Diversity Cost for Single-Prompt Outputs**: While single-token distortion-freeness guarantees identical generation quality, TextSeal trades prompt-level output diversity for detectability, which can slightly compress exploration in workflows requiring high multi-sample variety (such as Best-of-$N$ code generation).
- **Combinatorial Multiple-Testing Penalty Under Extreme Fragmentation**: Splitting watermarked text into 5 or more small fragments (<80 tokens each) severely penalizes the Bonferroni union bound, reducing localized detection power under heavy fragmentation.
- **Future Directions**: Exploring end-to-end neural sequence taggers to refine span boundaries without search taxes; investigating watermark preservation under native chain-of-thought entropy collapse in long reasoning models.

## Related Work & Insights

- **vs Gumbel-Max (Aaronson & Kirchner, 2023)**: Gumbel-Max established distortion-free watermarking but suffered from rigid determinism and $n$-gram repetition loops; TextSeal retains its mathematical foundation while introducing dual-key routing, continuous entropy calibration, and localized span extraction.
- **vs SynthID-Text (Dathathri et al., 2024)**: SynthID uses multi-layer tournament sampling with ~3× higher sampling latency and relies on an uncalibrated Bayesian classifier that fails on out-of-domain text; TextSeal strictly dominates SynthID across the diversity-detectability frontier with exact frequentist FPR bounds and native MTP compatibility.
- **vs SWEET (Lee et al., 2023)**: SWEET discards low-entropy tokens via hard thresholds, violating distortion-freeness; TextSeal employs continuous normalized weighting with moment-matched Gamma testing, preserving the underlying LLM distribution while maximizing statistical power.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [Introduces an elegant dual-key routing formulation that overcomes Gumbel-max determinism and unifies watermarking with speculative decoding, supported by rigorous moment-matched calibration and localized cover search.]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across 12 downstream reasoning tasks, 6,000 multilingual human A/B comparisons with TOST equivalence, dilution sweeps up to 12k tokens, and model distillation radioactivity experiments.]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical derivations spanning hypoexponential approximations and crossover signal-to-noise ratios, accompanied by thorough empirical validation.]
- Value: ⭐⭐⭐⭐⭐ [Directly resolves the critical real-world challenges of inference latency, text dilution, and unauthorized model distillation in production LLM watermarking.]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] learning to follow in-context watermark instructions via self-distillation](https://en.papernotes.org/NeurIPS2026/llm_safety/learning_to_follow_in_context_watermark_instructions_via_self_distillation/)
- [\[ACL 2025\] Can LLM Watermarks Robustly Prevent Unauthorized Knowledge Distillation?](../../ACL2025/llm_safety/llm_watermark_distillation_robustness.md)
- [\[NeurIPS 2026\] Forgetting Has Neighbors: Localized Collateral Forgetting in Machine Unlearning](https://en.papernotes.org/NeurIPS2026/llm_safety/forgetting_has_neighbors_localized_collateral_forgetting_in_machine_unlearning/)
- [\[CVPR 2026\] Bridging Privacy and Provenance: Traceable Virtual Identity Generation](https://en.papernotes.org/CVPR2026/llm_safety/bridging_privacy_and_provenance_traceable_virtual_identity_generation/)
- [\[ACL 2026\] Maximizing Local Entropy Where It Matters: Prefix-Aware Localized LLM Unlearning](../../ACL2026/llm_safety/maximizing_local_entropy_where_it_matters_prefix-aware_localized_llm_unlearning.md)

</div>

<!-- RELATED:END -->

---
title: >-
  [Paper Note] MELD: Multi-Task Equilibrated Learning Detector for AI-Generated Text
description: >-
  [ICLR 2027][AIGC Detection][AI-Generated Text Detection] MELD trains class-balanced family-specific detectors over a shared multi-anchor human style space with format normalization, ranking first among open-source RAID detectors and reaching 99.7% TPR at 1% FPR zero-shot on MELD-eval.
tags:
  - ICLR 2027
  - AIGC Detection
  - AI-Generated Text Detection
  - Multi-Task Learning
  - Generator Family Attribution
  - Format Invariance
date: 2026-12-19
content_hash: e5bcd6965edb0757
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/aigc_detection/meld_multi-task_equilibrated_learning_detector_for_ai-generated_text/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/aigc_detection/meld_multi-task_equilibrated_learning_detector_for_ai-generated_text/) for clean math rendering, diagrams, and cross-venue search.

# MELD: Multi-Task Equilibrated Learning Detector for AI-Generated Text

**Conference**: ICLR 2027  
**arXiv**: [2605.06903](https://arxiv.org/abs/2605.06903)  
**OpenReview**: [https://openreview.net/forum?id=U8T1slG6DL](https://openreview.net/forum?id=U8T1slG6DL)  
**Area**: AIGC Detection  
**Keywords**: AI-generated text detection, multi-task learning, generator family attribution, format invariance, low-FPR detection  
**Web**: [https://en.papernotes.org/ICLR2027/aigc_detection/meld_multi-task_equilibrated_learning_detector_for_ai-generated_text/](https://en.papernotes.org/ICLR2027/aigc_detection/meld_multi-task_equilibrated_learning_detector_for_ai-generated_text/)  

## TL;DR
MELD trains class-balanced, family-specific detection tests over a shared multi-anchor human style space to produce document detection, generator-family attribution, rewrite-task prediction, and AI-span localization in a single forward pass, ranking first among open-source RAID submissions and achieving 99.7% TPR at 1% FPR zero-shot on the frontier MELD-eval benchmark.

## Background & Motivation
As large language models become embedded in academic and everyday writing, reliable AI-generated text detection is critical for academic integrity, content moderation, and provenance tracking. In real deployment, however, high aggregate AUROC on clean in-distribution benchmarks is far from sufficient. False positives carry severe real-world costs—including wrongful misconduct accusations and bias against non-native English writers—demanding high recall at very low false-positive rates (such as 1% FPR). Meanwhile, simple paraphrasing, polishing, and surface perturbations such as homoglyphs, zero-width spaces, or markdown reformatting routinely destabilize both training-free reference-LM detectors (such as GLTR, Fast-DetectGPT, and Binoculars) and supervised encoders (such as RoBERTa-based detectors, RADAR, and ModernBERT-Detect).

The core tension in standard supervised detection is that a pooled binary AI-versus-human objective erases generator-specific structure. Grouping every model into a single AI class allows a classifier to achieve strong aggregate AUROC by exploiting frequent generators or surface formatting cues, while providing no explicit supervision to separate generator families or rewrite operations. As a result, performance degrades on rare, challenging, or unseen generators, attribution is unsupported, and high benchmark accuracy fails to guarantee format stability—for instance, ModernBERT-Detect suffers a worst-format human FPR of 7.7% under benign reformatting.

MELD approaches the problem by decomposing the binary hypothesis per generator family and stripping surface formatting shortcuts across both training and inference. **Core idea: reformulate AI-text detection as equally weighted, class-balanced per-family hypothesis tests over a shared multi-anchor human style space, paired with top-quantile pooling and deterministic format normalization to enable single-pass multi-task attribution, exact format invariance, and retraining-free few-shot enrollment of new generator families.**

## Method

### Overall Architecture
MELD is designed to deliver low-FPR detection, format invariance, cross-generator generalization, and multi-granularity attribution in a single forward pass. Each input document first undergoes deterministic format normalization to eliminate homoglyphs, invisible characters, and markup variations, after which an Ettin-1B long-context encoder and a lightweight projection head map every token into a 48-dimensional style space. Within this space, 8 learned human anchors and 7 generator-family centers produce clipped per-token margins and combined AI scores that are aggregated via top-quantile pooling into document detection, family attribution, rewrite-task prediction, and Viterbi AI-span localization; at deployment, thresholds are calibrated from human text alone and new generator families can be enrolled from a few samples without retraining.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Text"] --> B["Format Normalization & Surface Invariance<br/>strip homoglyphs, invisibles & markup"]
    B --> C["Ettin-1B Encoder + 48-D Style Head<br/>extract per-token style embeddings"]
    C --> D["Shared Multi-Anchor Human Space & Equilibrated Detection<br/>8 human anchors vs. 7 family centers"]
    D --> E["Top-Quantile Pooling & Single-Pass Multi-Task Outputs<br/>detection, family/task attribution & Viterbi spans"]
    E --> F["Human-Only Calibration & Retraining-Free Enrollment<br/>human quantile thresholds + 64-sample new center"]
    F --> G["Final Verdict & Multi-Granularity Attribution"]
```

### Key Designs

**1. Format Normalization & Surface Invariance: eliminating formatting and character-level shortcuts**

Homoglyph substitutions, zero-width characters, whitespace edits, and markdown syntax can flip detector verdicts without meaningfully altering displayed text, causing both AI evasion and human false positives. Before encoding, MELD applies a deterministic normalization pass that canonicalizes look-alikes, removes invisible characters and markup, and collapses whitespace. For all modeled formatting operations, reformatting after normalization satisfies the absorption property $R_k \circ R_j = R_k$, guaranteeing that any reformatted copy collapses to an identical normalized string and identical score without requiring group-equivariant architectures.

Across 484,396 tested format compositions, the normalization exhibits zero violations and completely absorbs RAID's homoglyph and zero-width attacks. To ensure the encoder itself does not rely on formatting cues even before normalization, training applies a Huber format-consistency loss on 15% of examples alongside balanced line-wrap, markdown insertion/removal, and light post-editing augmentations across both classes.

**2. Shared Multi-Anchor Human Space & Equilibrated Detection: preventing rare and unseen families from being masked**

A single pooled binary head lets dominant generators dictate the decision boundary and ignores fine-grained stylistic differences across model families. MELD builds on Ettin-1B—a ModernBERT-family bidirectional encoder with hidden size 1792 and an 8192-token context—paired with a lightweight linear-plus-LayerNorm head (87,134 parameters, under 0.01% of the backbone) that maps each token into a 48-dimensional style space. Human writing is modeled by 8 learned anchors to capture diverse registers (such as scientific prose, peer reviews, and news), while the 78 raw training generators are grouped into 7 families, each represented by one learned center and bias.

Affinities are negative squared Euclidean distances scaled by a learned temperature. Each token's margin for a given family subtracts its affinity to the nearest human anchor from its affinity to that family center, clipped to $[-\kappa, \kappa]$ ($\kappa=30$) to cap outlier tokens, and aggregated across families via log-sum-exp:

$$s_{\ell g} = \operatorname{clip}\!\left(\varphi^{\mathrm{g}}_{g}(u_{\ell}) - \max_{k \le M}\varphi^{\mathrm{h}}_{k}(u_{\ell}), -\kappa, \kappa\right), \quad c_{\ell} = \tau_{\mathrm{agg}}\,\operatorname{LSE}_{g \le G}\!\left(s_{\ell g}/\tau_{\mathrm{agg}}\right)$$

During training, every family's pooled score is optimized with a class-balanced binary cross-entropy loss against all human documents in the batch, and all family losses receive equal weight. This equilibrated formulation guarantees that smaller families such as Claude receive equal optimization pressure, explicitly separating both human-versus-AI and inter-family geometry.

**3. Top-Quantile Pooling & Single-Pass Multi-Task Outputs: resisting local dilution while unifying attribution**

Documents in practice often mix human prose with localized AI edits, where simple mean pooling dilutes AI signals across surrounding human tokens. MELD instead computes document-level family scores and overall detection scores by averaging the top $\rho=25\%$ highest-scoring valid tokens (Top-Quantile Mean, $\operatorname{TQM}_{\rho}$). This multiple-instance pooling requires only document-level supervision, and Proposition 1 proves that perturbing at most $m$ token scores shifts the pooled document score by at most $2\kappa m / \lceil \rho n \rceil$, bounding localized adversarial influence.

Within the same 48-dimensional style space, six learned rewrite-task centers (generate, polish, paraphrase, humanize, summarize, expand) use identical top-quantile pooling to produce rewrite-task predictions, while an energy score $S_{\mathrm{energy}}$ over all anchors and centers flags out-of-distribution style representations. At inference, without any span-level training labels, a two-state Viterbi decoder centered at the neutral threshold $\tau_{\mathrm{agg}}\log G$ with transition cost 4 segments mixed documents into human and AI spans and attaches family and task attributions in the same forward pass.

**4. Human-Only Calibration & Retraining-Free Enrollment: low-cost adaptation for real-world deployment**

Because false-positive rates shift across domains, registers, and document lengths, and new LLM families appear continuously, practical detectors must recalibrate and expand cheaply. MELD sets target-FPR thresholds purely as quantiles of human scores (stored from 22,190 calibration documents across 9 registers), allowing new deployment domains to recalibrate using representative local human text alone without collecting AI samples.

To enroll an unseen generator family without gradient updates, MELD encodes roughly 64 sample documents (minimum 8), computes their mean style vector $\mu$ and mean scatter $\varsigma$, pushes the centroid away from the nearest human anchor $a_{k^*}$, and shrinks it slightly toward the mean existing family center $\bar{p}$:

$$p_{G+1} = (1 - \lambda_{\mathrm{s}})\left[\mu + \alpha \varsigma \frac{\mu - a_{k^*}}{\lVert \mu - a_{k^*} \rVert}\right] + \lambda_{\mathrm{s}} \bar{p}$$

with $\alpha=1.5$, $\lambda_{\mathrm{s}}=0.1$, and the new bias set to the median existing family bias. Enrollment takes seconds on a single GPU while leaving the encoder, human anchors, and all existing family tests intact; Proposition 2 further guarantees that if the new family's token margins stay at least $\delta$ below existing combined scores on human text, any score increase is exponentially bounded by $\tau_{\mathrm{agg}} e^{-\delta/\tau_{\mathrm{agg}}}$.

### Loss & Training
MELD optimizes a joint four-term objective combining the equally weighted class-balanced family detection loss $\mathcal{L}_{\mathrm{fam}}$ (with positive label smoothing $\varepsilon=0.02$), 7-way family attribution cross-entropy $\mathcal{L}_{\mathrm{famCE}}$ on AI examples, 6-way rewrite-task cross-entropy $\mathcal{L}_{\mathrm{op}}$, and a Huber format-consistency penalty $\mathcal{L}_{\mathrm{null}}$ applied on 15% of examples across two randomly reformatted copies:

$$\mathcal{L} = \mathcal{L}_{\mathrm{fam}} + 0.15\,\mathcal{L}_{\mathrm{op}} + 0.15\,\mathcal{L}_{\mathrm{famCE}} + 0.10\,\mathcal{L}_{\mathrm{null}}$$

The training mixture comprises 10.30M examples across 78 raw generator tags and 9 human registers (with 104,660 near-duplicates removed against a fixed evaluation registry). A centerpiece is a newly built 3.07M-example paired scientific rewrite corpus derived from 3.09M pre-2021 arXiv LaTeX sources (1,476,558 source-rewrite pairs, 1,246,160 retained after deduplication) generated by four open-weight models across nine operations mapped to six training tasks, with equations and citation keys preserved verbatim via temporary placeholders. Matching topic, field, section role, and length across labels forces the detector to learn writing process rather than topic. Encoder and head are jointly fine-tuned with AdamW (encoder LR $4.5\times 10^{-5}$, head LR $6\times 10^{-4}$, cosine decay) using length-bucketed batches (up to 8192 tokens, 50% human per batch) for one 7.06M-draw epoch on eight L40 GPUs.

## Key Experimental Results

### Main Results
On the public RAID leaderboard (Table 1), MELD ranks first among all open-source detectors and matches or slightly surpasses leading commercial products under attacks (its mean across AUROC, TPR@5%FPR, and TPR@1%FPR exceeds the next-best open-source detector by 6.3 points and the top commercial system by 0.4 points).

| Detector | Category | RAID All AUROC | RAID All TPR@5%FPR | RAID All TPR@1%FPR | RAID Clean TPR@1%FPR |
|----------|----------|----------------|--------------------|--------------------|----------------------|
| Grammarly | Commercial | **99.87** | 99.47 | 98.21 | **99.69** |
| QuillBot | Commercial | 99.62 | 99.62 | 98.10 | 99.24 |
| GPTZero | Commercial | 99.25 | 97.24 | 92.93 | 95.72 |
| ModernBERT-Detect | Open-source | 97.65 | 94.14 | 88.23 | 98.18 |
| RADAR | Open-source | 81.92 | 63.91 | 43.12 | 48.09 |
| GLTR | Open-source | 70.90 | 51.48 | 36.48 | 45.57 |
| **MELD (ours)** | **Open-source** | 99.82 | **99.78** | **99.24** | 99.40 |

Across six held-out benchmarks excluded from training (Table 2) and the new MELD-eval frontier transfer benchmark (Table 3, covering GPT-5.4-Mini, Gemini-3-Flash, Claude-Haiku-4.5, and Qwen-3.6-Plus with 7,862 human texts, 31,448 clean AI texts, and 188,688 attacked AI texts), MELD matches or outperforms every baseline on five of six pools and reaches 99.7% TPR@1%FPR zero-shot on MELD-eval.

| Detector | HC3 AUROC | MAGE AUROC | M4GT AUROC | Ghostbuster AUROC | DetectRL AUROC | MELD-eval AUROC | MELD-eval TPR@1%FPR |
|----------|-----------|------------|------------|-------------------|----------------|-----------------|---------------------|
| Fast-DetectGPT | 99.1 | 57.1 | 65.9 | 92.6 | 73.0 | 70.5 | 17.0 |
| Binoculars | 79.4 | 60.7 | 57.3 | 75.4 | 64.8 | 45.2 | 0.6 |
| RoBERTa-ChatGPT | **100.0** | 56.7 | 53.5 | 73.5 | 75.8 | 38.6 | 0.8 |
| RADAR | 55.0 | 61.2 | 71.7 | 73.4 | 76.5 | 76.1 | 1.3 |
| Human-as-Outlier | 99.3 | 98.0 | 76.1 | 94.0 | 87.7 | 65.8 | 1.6 |
| RepreGuard | 95.2 | 47.3 | 75.9 | 89.0 | 69.4 | 93.9 | 34.2 |
| ModernBERT-Detect | 98.6 | 97.9 | 76.9 | 94.8 | 87.9 | 99.7 | 95.5 |
| **MELD (ours)** | 99.90 | **99.1** | **77.5** | **99.4** | **99.8** | **99.90** | **99.7** |

On DeepSeek-V4-Flash and DeepSeek-V4-Pro—whose entire family is absent from training—MELD achieves 99.9 AUROC on both models with 98.0% and 98.3% TPR@1%FPR. On validation, 7-way family attribution reaches 91.9% top-1 accuracy (across 8,400 examples) and 6-way rewrite-task attribution reaches 95.6%.

### Ablation Study
Single-component ablations on a 12,000-example validation subset (Table 9) hold the seed, schedule, and token budget fixed, while comparing an unpaired corpus against a volume-matched half-pairs control (both removing ~12% of data) to isolate the effect of content-matched pairing.

| Config | AUROC | TPR@1%FPR | Family Acc. | Raw Worst FPR | Norm. FPR | SAR | Task Acc. |
|--------|-------|-----------|-------------|---------------|-----------|-----|-----------|
| **MELD (full)** | **99.80** | **98.25** | **90.9** | **1.61%** | 0.54% | **144.8** | **95.6** |
| w/o family CE ($\mathcal{L}_{\mathrm{famCE}}$) | 99.52 | 96.10 | 62.6 | 2.15% | 0.54% | 121.9 | 94.9 |
| w/o format consistency ($\mathcal{L}_{\mathrm{null}}$) | 99.61 | 96.84 | 89.7 | 8.60% | 0.54% | 57.8 | 95.1 |
| w/o task CE ($\mathcal{L}_{\mathrm{op}}$) | 99.70 | 97.45 | 89.9 | 1.61% | 0.54% | 131.2 | — |
| unpaired corpus (-12% volume) | 99.23 | 94.62 | 88.4 | 2.15% | 0.54% | 88.4 | 92.7 |
| half pairs (volume control, -12%) | 99.58 | 96.71 | 89.8 | 2.15% | 0.54% | 118.6 | 93.8 |

### Key Findings
- **Content-matched rewrite pairing is the largest driver of low-FPR generalization**: Breaking source-rewrite pairing drops TPR@1%FPR by 3.63 points (98.25% to 94.62%), whereas removing the same 12% data volume while preserving complete pairs retains 96.71%, confirming that matched human-AI content pairs teach writing-process cues beyond sheer data scale.
- **Format consistency and normalization play complementary roles**: Removing $\mathcal{L}_{\mathrm{null}}$ raises raw worst-format FPR from 1.61% to 8.60% and cuts SAR from 144.8 to 57.8. On 400 held-out arXiv pairs across 8 formats without normalization (Table 4), MELD achieves SAR 31.7 versus 0.9 for ModernBERT-Detect (meaning formatting changes shift ModernBERT-Detect more than AI rewriting itself), while enabling normalization brings worst-format FPR down to 0.8%–1.0% across all tested detectors.
- **Multi-anchor human modeling and top-quantile pooling are essential**: In rescoring ablations without retraining, collapsing 8 human anchors to 1 pushes the median human calibration score from -5.5 to +2.2 (raising positive-score human documents from 0.8% to 100%); swapping top-quantile pooling for mean pooling lowers AUROC by 1.3 points on documents containing 10% AI text.
- **Large-scale scientific writing case study (5.9M texts, 2016–2026)**: Across 5.68M arXiv section units, flagged rates remain stable at 0.8%–1.5% through 2022 before climbing sharply from 2023 onward (4.1% in 2023 → 10.5% in 2024 → 23.0% in 2025 → 25.4% in Jan–Jul 2026), with over 98% of flagged passages attributed to polishing or paraphrasing rather than generation from scratch. Conclusions, discussions, and related work shift most (+1.6 to +3.4 baseline SD); in 2025, 38.6% of ICLR review summaries exceed their baseline threshold (1.7× the concurrent arXiv rate), and papers in the top abstract-score decile receive lower acceptance rates in ICLR 2024/2025.

## Highlights & Insights
- **Surface-Attribution Ratio (SAR) exposes hidden formatting fragility**: Defined as $\mathrm{SAR}=\mathrm{median}|\Delta_p|/\mathrm{median}|\Delta_s|$, SAR compares score shifts from content-matched AI rewriting against shifts from benign reformatting on the exact same documents. Because it requires only scalar outputs, this black-box diagnostic reveals how high-AUROC detectors like ModernBERT-Detect (SAR 0.9) still over-rely on formatting and transfers directly to auditing any text classifier or safety filter.
- **Geometric decoupling via multi-anchor human modeling and equilibrated family heads**: Representing human prose with 8 anchors and each family with one center yields a between-/within-generator distance ratio of 2.2 (versus at most 0.7 for baselines) and an under-attack within-/between-source ratio of 0.14 (versus 0.62 for the nearest baseline). This clean geometry simultaneously prevents minority-family collapse and unlocks retraining-free enrollment plus zero-supervision Viterbi span localization.
- **Confounder-controlled paired rewrite corpus construction**: Filtering to pre-2021 arXiv papers, restoring equations and citations verbatim via placeholders, and balancing TeX line-wraps and markdown across classes systematically strips topic and layout shortcuts—offering a reusable recipe for building low-FPR detection datasets.

## Limitations & Future Work
- **English and full-document scope**: Training and evaluation focus on English documents that are fully AI-generated or AI-edited; multilingual text, code-mixed documents, and short passages (texts $\le 192$ words exhibit 5.5% FPR at the nominal 1% validation threshold) require dedicated data and calibration.
- **Threshold transfer and subtle editing remain challenging**: Stored thresholds do not preserve a fixed FPR across shifted domains, registers, or lengths, requiring representative local human text for recalibration at deployment. Performance also drops on expert-edited AI text (Beemo AUROC 81.77) and older 2019-era generations (TuringBench AUROC 80.1).
- **Overconfident family attribution on unseen generators**: Although binary detection reaches 99.9 AUROC on unseen DeepSeek-V4 models, the family head assigns 67%–82% of samples to OpenAI GPT or Qwen with high margins (even requiring margin $>2$ rejects only 22%–29%). Combining the energy score $S_{\mathrm{energy}}$ with explicit open-set rejection could trigger automated few-shot enrollment when novel families emerge.

## Related Work & Insights
- **vs ModernBERT-Detect / RoBERTa supervised detectors**: Standard supervised detectors fine-tune similar encoders with a single binary head, lacking family/task attribution and suffering severe formatting instability (ModernBERT-Detect SAR 0.9, worst-format FPR 7.7%); MELD's equilibrated multi-anchor head and normalization outperform ModernBERT-Detect by over 11 points in RAID all-settings TPR@1%FPR (99.24% vs. 88.23%).
- **vs Fast-DetectGPT / Binoculars (training-free reference-LM detectors)**: Training-free detectors require no task-specific training but depend heavily on reference-model alignment, collapsing to 0.6%–17.0% TPR@1%FPR on frontier MELD-eval generators; MELD requires large-scale supervised training yet achieves 99.7% TPR@1%FPR zero-shot on the same frontier models.
- **vs Human-as-Outlier / RepreGuard (representation and OOD detectors)**: Representation-based detectors perform strongly on older benchmarks like MAGE and Ghostbuster, but fall to 1.6% and 34.2% TPR@1%FPR on MELD-eval; MELD combines a shared multi-anchor human model with explicit per-family contrasts to preserve OOD generalization alongside fine-grained attribution and enrollment.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly unifies equilibrated per-family hypothesis testing, multi-anchor human style geometry, idempotent format normalization, and retraining-free enrollment, complemented by the insightful SAR diagnostic.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across the public RAID leaderboard, six held-out pools, MELD-eval, unseen DeepSeek models, representation geometry, controlled ablations, and a 5.9M-text scientific writing study.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined presentation with well-placed theoretical bounds (Propositions 1–2) and candid reporting of calibration prerequisites and failure modes.
- Value: ⭐⭐⭐⭐⭐ First open-source detector to match commercial systems on RAID while directly addressing real deployment needs—human-only calibration, single-pass multi-task outputs, and few-shot family enrollment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Relative Patch Response Learning for Generalizable AI-Generated Image Detection](relative_patch_response_learning_for_generalizable_ai-generated_image_detection.md)
- [\[ACL 2025\] Learning to Rewrite: Generalized LLM-Generated Text Detection](../../ACL2025/aigc_detection/learning_to_rewrite_generalized_llm-generated_text_detection.md)
- [\[ICLR 2026\] Learn-to-Distance: Distance Learning for Detecting LLM-Generated Text](../../ICLR2026/aigc_detection/learn-to-distance_distance_learning_for_detecting_llm-generated_text.md)
- [\[ICLR 2027\] Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos](verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos.md)
- [\[CVPR 2026\] Enabling Supervised Learning of Generative Signatures for Generalized AI-Generated Images Detection](../../CVPR2026/aigc_detection/enabling_supervised_learning_of_generative_signatures_for_generalized_ai-generat.md)

</div>

<!-- RELATED:END -->

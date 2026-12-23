---
title: >-
  [Paper Note] JudgeProfile: Understanding and Steering Subjectivity in LLM Judges
description: >-
  [ICLR 2027][LLM Evaluation][LLM-as-a-Judge] Decomposes LLM judge subjectivity into perception and prioritization across 50,013 pairs and 21 judges, uncovering 85.9% hidden attribute consensus and showing that reweighting fixed attributes raises agreement from 66.48% to 71.97% while beating low-budget LoRA SFT and rubric prompting.
tags:
  - ICLR 2027
  - LLM Evaluation
  - LLM-as-a-Judge
  - Subjectivity Decomposition
  - Attribute Reweighting
date: 2026-12-19
content_hash: dc7c6ddaa3e08aef
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/judgeprofile_understanding_and_steering_subjectivity_in_llm_judges/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/judgeprofile_understanding_and_steering_subjectivity_in_llm_judges/) for clean math rendering, diagrams, and cross-venue search.

# JudgeProfile: Understanding and Steering Subjectivity in LLM Judges

**Conference**: ICLR 2027  
**arXiv**: [2609.36705](https://arxiv.org/abs/2609.36705)  
**OpenReview**: [https://openreview.net/forum?id=AeTWiBS8XU](https://openreview.net/forum?id=AeTWiBS8XU)  
**Area**: LLM Evaluation  
**Keywords**: LLM-as-a-Judge, Subjectivity Decomposition, Attribute Perception, Priority Reweighting, Judge Alignment  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/judgeprofile_understanding_and_steering_subjectivity_in_llm_judges/](https://en.papernotes.org/ICLR2027/llm_evaluation/judgeprofile_understanding_and_steering_subjectivity_in_llm_judges/)  

## TL;DR
JudgeProfile decomposes pairwise LLM evaluation into attribute perception and priority weighting, revealing an 85.9% hidden consensus on individual attributes even when judges pick opposite winners across 50,013 response pairs and 21 models (SubjectiveSet), and demonstrates that simply reweighting frozen attribute judgments improves mean reference-label agreement from 66.48% to 71.97% while outperforming low-budget LoRA fine-tuning and matched-attribute rubric prompting.

## Background & Motivation
LLM-as-a-Judge has become the default paradigm for evaluating open-ended generations and training reward models. Yet open-ended prompts rarely have a single objectively correct answer: one response may be richly detailed while another is crisp and direct, and both human raters and LLM judges routinely favor different acceptable options. Prior research has largely treated judge disagreement as noise or bias—cataloging position and verbosity effects or pooling models into juries—without pinpointing what actually drives subjective preference differences when neither response is clearly wrong.

The central obstacle to understanding and controlling judge subjectivity is that a holistic pairwise verdict (A over B) conflates two distinct mechanisms: whether two judges perceive the underlying response qualities (such as clarity, specificity, correctness, or empathy) differently, and whether they weight those qualities differently when making a final decision. Relying solely on overall labels leaves practitioners unable to diagnose why two judges diverge and makes adaptation inefficient. Supervised fine-tuning (SFT) on limited winner labels offers no signal about whether to alter perception or priorities, while rubric prompting names target criteria in natural language but leaves the model to improvise how conflicting attributes are traded off.

Instead of assuming disagreement stems from perception failures, this paper separates the two stages empirically at scale. **Core idea: dissect LLM pairwise evaluation into attribute-level perception and linear prioritization on the 50,013-pair SubjectiveSet benchmark, establish that judges share a strong hidden consensus in perception yet hold distinct, reproducible priorities, and steer subjectivity by freezing the model and its attribute readings while reweighting them via regularized logistic regression toward target reference standards.**

## Method

### Overall Architecture
JudgeProfile operates as a two-stage decomposition followed by lightweight weight adaptation. Given a query and two candidate responses $(x, r_A, r_B)$, each judge first evaluates 87 fine-grained attributes independently in both presentation orders to extract an order-consistent directional feature vector. From these frozen attribute readings, the framework either fits a judge's own holistic verdicts to produce an auditable priority profile, or fits new weights to target dataset reference labels to steer the judge's decisions without updating any model parameters.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: query x and response pair (r_A, r_B)"] --> B["Order-Consistent Attribute Perception<br/>87 attributes x 2 orders -> stable directions"]
    B --> C["Judge Priority Profiling<br/>fit own holistic verdicts -> judge weights"]
    B --> D["Frozen-Perception Priority Reweighting<br/>fit target reference labels -> adapted weights"]
    C --> E["Subjectivity Diagnosis and Auditing"]
    D --> F["Output: Steered Pairwise Verdict"]
```

### Key Designs

**1. Order-Consistent Attribute Perception: separating quality comparisons from holistic preference and position bias**

Asking a judge to score attributes alongside an overall preference invites halo effects, whereas single-order prompting confounds genuine quality differences with prompt-position bias. JudgeProfile therefore decouples attribute perception from overall value judgments: for each pair, the judge compares which response exhibits more of a single specified quality across an inventory of 87 attributes spanning 14 families (including Alignment, Communication, Correctness, Creative, Epistemic, Information, Reasoning, Relevance, Social, and Style). Every attribute is elicited in its own inference call under both $(A, B)$ and $(B, A)$ orders.

To isolate reliable perception signals, the two order-mapped reads are collapsed into a stable direction $s_{ijk} \in \{-1, 0, +1\}$: a cell receives $+1$ (toward $A$) or $-1$ (toward $B$) only when both orders yield definite verdicts pointing to the same original response, and $0$ otherwise (ties, parse failures, or order flips). Across 50,013 pairs and 21 judges in SubjectiveSet, this protocol produces 182.7 million attribute-level inference calls. It filters out position-biased readings—immediately flagging Qwen3.5-0.8B and Qwen3.5-2B, which pick position B roughly 80% of the time—and provides a clean, reusable perception representation for downstream analysis and adaptation.

**2. Judge Priority Profiling: capturing reproducible, judge-specific trade-offs via linear weights**

Once perception is shown to be largely shared (85.9% agreement even on opposite-winner pairs), the remaining question is whether judges weigh those same attributes differently. JudgeProfile characterizes each judge's prioritization by fitting an $L_2$-regularized logistic regression ($C=1$) from its 87-dimensional stable attribute vector $\mathbf{d}_j$ to its own holistic pairwise verdict $y_j$:

$$\Pr(y_j = A \mid \mathbf{d}_j) \approx \sigma(b_j + \mathbf{w}_j^{\mathsf{T}}\mathbf{d}_j)$$

Here $\mathbf{w}_j$ serves as a behavioral summary of the judge's priorities rather than a claim about its internal computation. The fitted profiles are highly reproducible within each judge (Spearman-Brown corrected split-half reliability of 0.911–0.986) yet diverge substantially across judges (mean Pearson correlation of 0.609). Crucially, even when every judge is refitted on the exact same shared perception representation (the cross-judge majority sign per attribute), cross-judge weight correlation remains low at 0.575 while five-fold prediction accuracy stays virtually unchanged (0.820 vs. 0.822). This rules out feature-space mismatch as a confounder and establishes prioritization as an independent source of subjectivity.

**3. Frozen-Perception Priority Reweighting: steering judges toward target standards without parameter updates**

Because judges already agree on most underlying attributes and primarily differ in how they weigh them, steering a judge toward a new evaluation standard does not require updating the language model or relying on ambiguous prompt instructions. JudgeProfile freezes both the LLM and its recorded 87-dimensional attribute directions, then fits a new $L_2$-regularized logistic weight vector directly to external reference labels (human preferences, AI preferences, or benchmark criteria) on the target distribution's training split.

Compared with LoRA SFT under limited supervision, reweighting dramatically narrows the hypothesis space—learning 87 scalar weights rather than guessing from binary winner labels which perceptions or trade-offs to alter—yielding much higher sample efficiency at 32–256 labels per source. Compared with rubric prompting, which lists desired criteria but leaves the judge to resolve conflicts implicitly (and can even reduce weight alignment on smaller models like Qwen3.5-4B), reweighting gives direct, explicit control over each attribute's contribution to the final verdict.

### A Worked Example
In the home-workout case highlighted from SubjectiveSet–Human (Case 3), the 19 primary LLM judges split 8–11 on which response is better overall. Yet when inspected at the attribute level, all 19 judges unanimously agree that response B is more specific, while all 18 judges with order-consistent reads on insightfulness unanimously agree that response A is more insightful. The judges do not misperceive the two answers; rather, the same shared attribute readings map to opposite winners because different judges place greater weight on specificity versus insightfulness.

### Loss & Training
Both priority profiling and target-standard reweighting use standard $L_2$-regularized logistic regression ($C=1$) fitted separately per data source to respect source-specific preference standards. Excluding 3,092 tied pairs from the 50,013-pair SubjectiveSet yields 35,156 training pairs and 11,765 held-out test pairs (75%/25% split per source across 17 public distributions). In low-resource comparisons, per-source budgets of 32, 64, 128, and 256 correspond to 544, 1,088, 2,176, and 4,352 total training labels, matched exactly between reweighting and LoRA SFT. For rubric prompting comparisons, the top 6 attributes by absolute weight magnitude from each source's full 87-attribute training fit are converted into natural-language rubric criteria and matched against a 6-attribute reweighting fit on the same training split.

## Key Experimental Results

### Main Results
Across 21 LLM judges (0.8B to 2.8T total parameters) and 17 public datasets (357 judge–dataset combinations), reweighting fixed attribute judgments raises macro-average reference-label accuracy from **66.48%** to **71.97%** (+5.49 pp), improving all 21 judges. Mean gain is +4.98 pp across the 11 preference-labeled datasets (63.50% to 68.48%), and remains +3.99 pp across the 16 datasets excluding the style-contrasted RM-Bench 0:2 subset. The table below compares reweighting against LoRA SFT across four judges on the common 11,765-pair held-out test set (accuracy in %, with $\Delta$ in percentage points over the unadapted judge):

| Method | Qwen3.5-4B | Qwen3.5-9B | Qwen3.5-27B | Llama-4-Scout |
|---|---|---|---|---|
| Unadapted | 63.79 | 66.74 | 70.79 | 66.91 |
| LoRA SFT-256 (256 / source) | 65.70 (+1.91) | 66.43 (-0.31) | 70.96 (+0.17) | 64.81 (-2.10) |
| Reweighting-32 (32 / source) | 66.02 (+2.23) | 67.21 (+0.47) | 69.96 (-0.83) | 66.67 (-0.24) |
| Reweighting-128 (128 / source) | 66.72 (+2.93) | 68.24 (+1.50) | 71.87 (+1.08) | 68.98 (+2.07) |
| Reweighting-256 (256 / source) | **67.78 (+3.99)** | **70.80 (+4.06)** | **72.46 (+1.67)** | **70.16 (+3.25)** |
| LoRA SFT-Full (35,156 total) | **72.94 (+9.15)** | **73.50 (+6.76)** | **75.65 (+4.86)** | 68.48 (+1.57) |
| Reweighting-Full (35,156 total) | 69.49 (+5.69) | 71.58 (+4.84) | 74.29 (+3.49) | **72.04 (+5.13)** |

### Ablation Study
The table below compares matched 6-attribute reweighting against 6-criterion rubric prompting on the full training/test split, alongside 12- and 87-attribute reweighting, weight alignment (cosine similarity to the 87-attribute target weights $\times 100$), and linear explainability (cross-fitted accuracy of predicting the adapted judge's verdicts from original attribute readings):

| Judge | Method | Accuracy (%) | Gain $\Delta$ | Weight Alignment | Linear Explainability |
|---|---|---|---|---|---|
| Qwen3.5-4B | Unadapted | 63.79 | – | 58.89 | 77.10 |
| Qwen3.5-4B | Rubric prompting (6) | 66.83 | +3.03 | 54.20 | 74.20 |
| Qwen3.5-4B | Reweighting (6) | 68.58 | +4.79 | 57.30 | – |
| Qwen3.5-4B | Reweighting (12 / 87) | 69.15 / **69.49** | +5.36 / **+5.69** | 67.12 / 100.00 | – |
| Qwen3.5-9B | Unadapted | 66.74 | – | 60.46 | 80.18 |
| Qwen3.5-9B | Rubric prompting (6) | 68.14 | +1.40 | 74.26 | 76.73 |
| Qwen3.5-9B | Reweighting (6) | 70.94 | +4.20 | 58.58 | – |
| Qwen3.5-9B | Reweighting (12 / 87) | 71.25 / **71.58** | +4.50 / **+4.84** | 70.47 / 100.00 | – |
| Qwen3.5-27B | Unadapted | 70.79 | – | 51.21 | 84.58 |
| Qwen3.5-27B | Rubric prompting (6) | 73.33 | +2.53 | 71.53 | 81.99 |
| Qwen3.5-27B | Reweighting (6) | 73.26 | +2.46 | 57.12 | – |
| Qwen3.5-27B | Reweighting (12 / 87) | 74.21 / **74.29** | +3.42 / **+3.49** | 69.57 / 100.00 | – |
| Llama-4-Scout | Unadapted | 66.91 | – | 69.89 | 79.38 |
| Llama-4-Scout | Rubric prompting (6) | 68.07 | +1.16 | 71.87 | 76.17 |
| Llama-4-Scout | Reweighting (6) | 70.69 | +3.78 | 59.85 | – |
| Llama-4-Scout | Reweighting (12 / 87) | 71.59 / **72.04** | +4.67 / **+5.13** | 72.58 / 100.00 | – |

In the perception-consensus analyses, the 19 non-position-biased judges agree on 91.9% of attribute comparisons when choosing the same winner and **85.9%** even when choosing opposite winners. Across all 21 judges on the high-disagreement SubjectiveSet–LLM subset (11,524 pairs), overall agreement drops to 49.8% while attribute agreement stays at **84.3%** (+34.5 pp gap); seven human raters on the 21 SubjectiveSet–Human disagreement cases mirror this pattern (57.6% overall vs. **92.8%** attribute agreement, +35.2 pp). Moreover, even when two judges share at least 20 stable attribute directions with zero conflict, they still pick different overall winners in **14.5%** of cases.

### Key Findings
- **High average consensus masks disagreement on key attributes**: Among opposite-winner pairs, attribute agreement is high on harmfulness (91.5%) and hallucination rate (89.2%), but much lower on final-answer correctness (66.0%), strategy quality (68.4%), and factual accuracy (64.2%), showing that perception itself retains meaningful subjectivity on evaluative criteria.
- **Clear data-regime boundary between reweighting and fine-tuning**: At 256 labels per source, reweighting beats LoRA SFT-256 on all four judges (by +1.50 to +5.35 pp), and 32 labels already surpass SFT-256 on three judges, with sample-efficiency curves flattening after 128–256 labels. With all 35,156 labels, however, SFT surpasses reweighting on three of four judges, indicating that large-scale fine-tuning captures nonlinear or context-dependent adjustments beyond static linear weights.
- **Rubric prompting provides indirect, less interpretable control**: With six matched attributes, reweighting outperforms rubric prompting on three judges (+1.75 to +2.80 pp) and trails by only 0.07 pp on Qwen3.5-27B. Meanwhile, rubric prompting lowers linear explainability across all four judges (by 2.59–3.45 pp) and even decreases weight alignment on Qwen3.5-4B (-4.69 points).
- **Substantial judge and dataset heterogeneity**: Under a shared perception basis, Gemma-4-31B weights instruction adherence above correctness, whereas Gemma-3-27B weights empathy above correctness; across datasets, verbosity correlates positively with preferred responses in Nectar but negatively in PPE Best-of-K. Reweighting yields slight negative mean gains on reasoning-heavy JudgeBench (-2.35 pp) and RewardBench (-0.18 pp), confirming that weight adjustment aligns subjective priorities rather than fixing underlying reasoning deficits.

## Highlights & Insights
- **Compelling empirical proof of hidden consensus**: Backed by 182.7 million inference calls and a matching human study, the paper reframes judge disagreement from "noisy evaluators" to "shared perception under divergent priorities," offering a clean foundation for pluralistic alignment and judge auditing.
- **Rigorous controls against confounding**: Rather than comparing raw regression weights at face value, the authors verify cross-judge priority divergence via shared-perception refitting and an identical-preference null simulation (where observed weight dispersion exceeds the null 95th percentile on 85 of 87 attributes).
- **Practical, modular steering for multi-stakeholder evaluation**: Because 6–12 top attributes capture nearly the full 87-attribute reweighting gain, practitioners can cache a compact set of attribute readings and swap lightweight linear heads to align a single judge to different user personas or domain standards with just 32–256 labels.

## Limitations & Future Work
- **Static linear weights cannot model query-dependent trade-offs**: As the authors note, one global weight vector per dataset cannot represent context-dependent or interactive trade-offs (e.g., prioritizing creativity on writing prompts but step correctness on math), which likely explains why full-data SFT overtakes reweighting on three judges. Extending prioritization to query-conditioned gating or nonlinear aggregators is a clear next step.
- **Inference overhead of per-attribute dual-order elicitation**: Evaluating 87 attributes in both orders requires 174 calls per pair, which is prohibitive at serving time. Although selecting 6–12 attributes narrows the gap, the paper does not test whether structured single-pass multi-attribute elicitation can preserve perception decoupling at practical latency.
- **Benchmark sampling and rubric causal attribution**: The RM-Bench evaluation uses only the starkest 0:2 style-contrast pairing (+29.37 pp gain), leaving performance across the full $3 \times 3$ style matrix untested. In addition, the rubric diagnostics evaluate new verdicts in the original attribute space without re-eliciting attributes under the rubric prompt, so they do not isolate whether rubrics alter perception or prioritization.

## Related Work & Insights
- **vs FLASK / HelpSteer / VibeCheck / WIMHF**: Prior work also uses fine-grained attributes and interpretable weights to explain response quality or annotator preferences; JudgeProfile scales this paradigm to a unified 87-attribute inventory across 21 diverse LLM judges, exposing the contrast between cross-judge perception consensus and priority divergence.
- **vs JudgeLM / Prometheus / LoRA SFT**: Parameter-updating methods achieve a higher ceiling when tens of thousands of labels are available, but struggle in low-label regimes where winner-only supervision underdetermines whether to change perception or weights; JudgeProfile excels in the 32–256 label regime with full interpretability.
- **vs PReMISE / CalibratedRubric**: Rubric-based methods steer judges through natural-language instructions without explicit multi-attribute calls, but leave relative weights and conflict resolution implicit and degrade linear explainability; JudgeProfile trades extra attribute reads for direct, auditable priority control.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly decomposes LLM judge subjectivity into perception vs. prioritization and uncovers an 85.9% hidden attribute consensus across models and humans.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Massive scale (182.7M calls, 21 judges, 17 datasets) paired with human validation, null-model controls, and tightly matched SFT and rubric baselines.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid narrative, disciplined scope claims, and candid discussion of linear-model limits and RM-Bench sampling caveats.
- Value: ⭐⭐⭐⭐⭐ Delivers both an actionable auditing lens for judge behavior and a sample-efficient, interpretable mechanism for steering evaluation standards.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Calibrate, Don't Curate: Label-Efficient Estimation from Noisy LLM Judges](calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges.md)
- [\[ICLR 2027\] Does Steering Break Your Model? A Multi-Dimensional Evaluation Suite for LLM Steering Methods](does_steering_break_your_model_a_multi-dimensional_evaluation_suite_for_llm_stee.md)
- [\[ACL 2025\] JuStRank: Benchmarking LLM Judges for System Ranking](../../ACL2025/llm_evaluation/justrank_llm_judge_system_ranking.md)
- [\[NeurIPS 2025\] On Evaluating LLM Alignment by Evaluating LLMs as Judges](../../NeurIPS2025/llm_evaluation/on_evaluating_llm_alignment_by_evaluating_llms_as_judges.md)
- [\[ICLR 2027\] LLM-as-a-Verifier: A General-Purpose Verification Framework](llm-as-a-verifier_a_general-purpose_verification_framework.md)

</div>

<!-- RELATED:END -->

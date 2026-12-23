---
title: >-
  [Paper Note] When VLMs 'Fix' Students: Identifying and Penalizing Over-Correction in the Evaluation of Multi-line Handwritten Math OCR
distinctions: [Oral]
description: >-
  [EMNLP 2026][llm_evaluation][Vision-Language Models] Systematic evaluation reveals that 42-66% of VLM math transcriptions over-correct student mistakes; PINK introduces rubric-based semantic grading and stepped penalties to restore human-aligned evaluation.
tags:
  - EMNLP 2026
  - llm_evaluation
  - Vision-Language Models
  - Handwritten Math OCR
  - Over-Correction
  - PINK Metric
date: 2026-11-08
content_hash: 1e3e32c1e25df9ef
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_evaluation/when_vlms_fix_students_identifying_and_penalizing_over_correction_in_the_evaluat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_evaluation/when_vlms_fix_students_identifying_and_penalizing_over_correction_in_the_evaluat/) for clean math rendering, diagrams, and cross-venue search.

# When VLMs 'Fix' Students: Identifying and Penalizing Over-Correction in the Evaluation of Multi-line Handwritten Math OCR

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.476/)  
**Code**: [https://github.com/9115jin/PINK](https://github.com/9115jin/PINK)  
**Area**: LLM Evaluation  
**Keywords**: Vision-Language Models, Handwritten Math OCR, Over-Correction, Process-Oriented Evaluation, PINK Metric  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_evaluation/when_vlms_fix_students_identifying_and_penalizing_over_correction_in_the_evaluat/](https://en.papernotes.org/EMNLP2026/llm_evaluation/when_vlms_fix_students_identifying_and_penalizing_over_correction_in_the_evaluat/)  

## TL;DR
This paper uncovers a pervasive failure mode across 15 modern VLMs—termed "over-correction"—where models spontaneously repair student mistakes during multi-line handwritten math OCR, and introduces PINK, a rubric-based semantic metric with stepped penalties that restores transcription faithfulness and inverts BLEU-based model rankings with 55.0% human expert preference.

## Background & Motivation
The deployment of Vision-Language Models (VLMs) in educational AI systems holds immense potential for scaling automated assignment grading and personalized tutoring. However, the viability of any automated pedagogical pipeline rests on one non-negotiable prerequisite: the faithful interpretation of students' handwritten work. For decades, handwritten mathematical expression recognition has matured around isolated, single-line benchmarks such as CROHME, Im2LaTeX-100k, and HME100K, evaluating systems primarily via surface string metrics like BLEU, edit distance, or strict ExpRate. In realistic educational settings, student solutions are inherently multi-line, intertwining formal mathematical derivations with explanatory prose. As modern VLMs equipped with advanced reasoning capabilities autoregressively process these extended contexts, they build strong, internally coherent logical narratives to resolve visual ambiguities.

This powerful reasoning prior introduces a fundamental tension with transcription fidelity. When an autoregressive VLM encounters an erroneous handwritten visual token—such as an incorrect intermediate sign or arithmetic miscalculation—the visual evidence directly conflicts with the strong internal narrative dictating what the token "ought" to be. Consequently, larger and more capable models tend to dismiss genuine visual evidence as perceptual noise, generating a mathematically valid token instead and quietly erasing the student's mistake. This phenomenon, which the authors term Over-Correction, presents an existential problem for educational AI: an automated tutor operating on such sanitized transcriptions is blinded to the student's misconceptions, yielding inflated grades and failing to deliver timely instructional interventions. Compounding the issue, conventional metrics like BLEU suffer from severe blind spots—penalizing semantically identical LaTeX representations while assigning high scores to transcriptions that mask critical errors.

To address both the fragility of lexical metrics and the invisibility of over-correction, the evaluation framework must shift from surface textual alignment to process-oriented pedagogical assessment. **Core idea: establish a dual-track semantic grading pipeline grounded in multi-step educational rubrics that compares model transcriptions against ground-truth student work, detects over-correction whenever the model artificially inflates the student's score, and imposes graduated penalties to enforce transcription faithfulness.**

## Method

### Overall Architecture
PINK (Penalized INK-based score) operates as a two-stage, four-step evaluation pipeline designed to measure semantic mathematical correctness while strictly penalizing over-correction. In the first stage, an LLM-based auto-grader (instantiated with GPT-5 or open-source Qwen3-80B) independently grades the ground-truth student transcription (Oracle) and the VLM's OCR output across five pedagogically motivated rubric dimensions. In the second stage, the pipeline compares the component-wise scores, identifies over-correction events where the model outscores the oracle, applies a two-tiered penalty (reversion for minor noise and nullification for major rewriting), and normalizes the aggregate penalized score against the oracle baseline.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input: Handwritten Solution Image and Ground-Truth"] --> D1["Process-Oriented Five-Dimensional Rubric Grading"]
    D1 --> D2["Dual-Track Score Differential Detection"]
    D2 --> D3["Stepped Penalty and Oracle Normalization"]
    D3 --> Out["Output: Final PINK Faithfulness Score and Diagnostic Report"]
```

### Key Designs

**1. Process-Oriented Five-Dimensional Rubric Grading: Lexical brittleness and format penalty -> Decomposing derivations into standard partial-credit steps -> Semantically grounded mathematical grading**  
Traditional metrics fail because BLEU heavily penalizes benign LaTeX format variants (e.g., `\frac{1}{2}` vs `0.5`, with 60.9% of flagged discrepancies stemming from formatting) while edit distance remains indifferent to mathematical severity. PINK adopts standard assessment principles from AP Calculus and Cambridge A-Level examinations, decomposing every multi-line solution into five sequential pedagogical stages, each allocated 20 points (totaling 100): ① Core Formula/Principle Identification; ② Condition/Boundary Application; ③ Calculation Accuracy (Early-Mid); ④ Calculation Accuracy (Late); and ⑤ Final Value Verification. The auto-grader scores both the OCR transcription ($S_{\text{model}}$) and the original student work ($S_{\text{oracle}}$) under identical criteria, yielding transparent partial-credit scores that reflect mathematical validity rather than syntax idiosyncrasies.

**2. Dual-Track Score Differential Detection: Over-correction masks misconceptions -> Differential tracking across rubric components -> Capturing unfaithful score inflation**  
Semantic auto-grading alone cannot penalize over-correction; indeed, an OCR model that silently fixes a student's sign error would be rewarded with a perfect 100/100, while the genuine solution earns only 70. To expose this unfaithful inflation, PINK computes the differential score $\Delta S_r$ for each rubric component $r \in \{1, \dots, R\}$:
$$\Delta S_r = S_{\text{model}, r} - S_{\text{oracle}, r}$$
An over-correction event is flagged whenever $\Delta S_r > 0$. Empirical heatmaps indicate that over-corrections are not random recognition artifacts; rather, they systematically concentrate in the late-stage calculations and final value verifications, demonstrating that accumulated autoregressive context increasingly attenuates the model's visual grounding.

**3. Stepped Penalty and Oracle Normalization: Grading noise vs critical rewriting -> Two-tiered thresholding and baseline calibration -> Reliable model rankings aligned with human judgment**  
Directly zeroing any positive difference would unfairly penalize models for the inherent stochasticity of LLM evaluators. PINK implements a calibrated threshold $T = 10$ points (half of a component's maximum score). For minor discrepancies ($0 < \Delta S_r \le 10$), the score is reverted to the oracle benchmark $S_{\text{oracle}, r}$, absorbing evaluator noise and cosmetic variations. For severe inflations ($\Delta S_r > 10$), indicating that the model fundamentally altered an erroneous derivation step into a correct one, the component score is nullified to 0. The resulting penalized component scores are summed and normalized over the test collection against the aggregate oracle score, producing an interpretable metric where 1.0 represents perfect transcription faithfulness.

### Over-Correction Detection and Penalty Mechanism
Formally, for each test sample, the penalized score $S'_r$ for each rubric item $r \in \{1, \dots, R\}$ is computed via the piecewise function:
$$S'_r = \begin{cases} S_{\text{model}, r}, & \Delta S_r \le 0 \\ S_{\text{oracle}, r}, & 1 \le \Delta S_r \le 10 \\ 0, & \Delta S_r > 10 \end{cases}$$
The total penalized score for a given sample is:
$$S_{\text{penalized}} = \sum_{r=1}^R S'_r$$
Across a dataset of $N$ test items, the final corpus-level PINK score ($S_{\text{PINK}}$) is formulated as:
$$S_{\text{PINK}} = \frac{\sum_{n=1}^N S_{\text{penalized}, n}}{\sum_{n=1}^N S_{\text{oracle}, n}}$$
The parameter choice $T=10$ is empirically grounded: in analysis across all 15 evaluated models on FERMAT, 79.3% of over-corrections fall within the 0–10 point band (with 60.4% under 5 points), representing minor evaluator variance. Sensitivity analysis confirms that rank stability peaks in the interval $T \in [5, 15]$ (Kendall's $\tau > 0.90$). Setting $T < 5$ excessively punishes evaluator variance, whereas $T > 15$ permits substantial distortions of student reasoning to go unpenalized.

## Key Experimental Results

### Main Results
The authors adapted the FERMAT dataset—comprising 2,244 authentic multi-line handwritten mathematical solutions produced by 43 human annotators with deliberate student error perturbations—to evaluate 15 state-of-the-art open-source and proprietary VLMs ranging from 7B to 124B parameters.

| Model | Model Class | PINK Score ↑ | BLEU Score ↑ | Edit Distance ↓ | BLEU Rank | PINK Rank | Rank Change |
|---|---|---|---|---|---|---|---|
| Gemini 2.5 Flash | Closed-source | 0.935 | 0.614 | 0.2007 | 10 | 1 | +9 |
| Qwen2.5 72B VL | Open-source | 0.920 | 0.733 | 0.1978 | 5 | 2 | +3 |
| Qwen2.5 32B VL | Open-source | 0.919 | 0.734 | 0.1975 | 4 | 3 | +1 |
| Ovis2 34B | Open-source | 0.916 | 0.723 | 0.1997 | 6 | 4 | +2 |
| InternVL3 78B | Open-source | 0.911 | 0.749 | 0.1969 | 2 | 5 | -3 |
| GPT-4o | Closed-source | 0.907 | 0.735 | 0.1676 | 3 | 6 | -3 |
| InternVL3 38B | Open-source | 0.905 | 0.771 | 0.1925 | 1 | 7 | -6 |
| Ovis2 8B | Open-source | 0.887 | 0.652 | 0.2321 | 7 | 8 | -1 |
| InternVL3 8B | Open-source | 0.873 | 0.642 | 0.2364 | 8 | 9 | -1 |
| Pixtral 12B | Open-source | 0.850 | 0.606 | 0.2836 | 12 | 10 | +2 |
| Qwen2.5 7B VL | Open-source | 0.832 | 0.565 | 0.3332 | 13 | 11 | +2 |
| Llama-3.2 90B VL | Open-source | 0.814 | 0.512 | 0.3339 | 14 | 12 | +2 |
| GPT-4o Mini | Closed-source | 0.787 | 0.618 | 0.2698 | 9 | 13 | -4 |
| Pixtral 124B | Open-source | 0.722 | 0.606 | 0.2495 | 11 | 14 | -3 |
| Llama-3.2 11B VL | Open-source | 0.676 | 0.407 | 0.4649 | 15 | 15 | 0 |

### Prompt-Based Mitigation Study
To investigate whether over-correction can be alleviated at inference time via prompting, the OCR prompt was augmented with explicit faithfulness instructions ("Transcribe EXACTLY what is written, including any errors") across 6 representative open-source VLMs (graded by Qwen3-80B on $N=2,207$ samples).

| Model | Original PINK | Mitigated PINK | PINK Diff $\Delta$ | Orig. OC Rate (%) | Mitig. OC Rate (%) | OC Rate Diff (%) |
|---|---|---|---|---|---|---|
| Qwen2.5-32B VL | 0.88 | 0.85 | -0.03 | 62% | 53% | -9% |
| Qwen2.5-72B VL | 0.87 | 0.84 | -0.03 | 61% | 50% | -11% |
| Ovis2-34B | 0.85 | 0.85 | 0.00 | 59% | 54% | -5% |
| Qwen2.5-7B VL | 0.73 | 0.74 | +0.01 | 46% | 46% | 0% |
| Pixtral-12B | 0.59 | 0.61 | +0.02 | 41% | 38% | -3% |
| Llama-3.2-11B VL | 0.57 | 0.64 | +0.07 | 39% | 42% | +3% |
| **Average** | **0.75** | **0.75** | **+0.01** | **51%** | **47%** | **-4%** |

### Key Findings
- **Over-correction is ubiquitous and scales with model reasoning**: Across all 15 models, over-correction rates span from 42.1% (Llama-3.2 11B) to 66.2% (Qwen2.5 32B VL). Stronger reasoning models exhibit higher over-correction frequencies due to stronger internal priors.
- **Dramatic leaderboard reshuffling**: Under BLEU, InternVL3-38B and GPT-4o occupy 1st and 3rd places; under PINK, they tumble to 7th and 6th due to aggressive rewriting. Conversely, Gemini 2.5 Flash surges from 10th under BLEU to 1st under PINK, showing minimal score dispersion from the $y=x$ ideal fidelity line.
- **Attention mechanisms confirm loss of visual grounding**: Attention map extractions reveal that when InternVL3-8B replaces an erroneous handwritten "$\sin$" with the mathematically consistent "$\tan$", cross-attention weights over the handwritten stroke region collapse to near zero. In contrast, faithful models like Qwen2.5-7B VL sustain strong attention on visual strokes.
- **Prompting cannot resolve the fidelity-completeness trade-off**: While explicit faithfulness prompting reduces over-correction by 4% on average, it concurrently suppresses valid mathematical transcription in strong models (causing PINK drops of 0.03 in Qwen2.5 32B/72B).
- **Strong human alignment**: In a blinded study of 200 items with 3 experienced mathematics educators, experts preferred PINK over BLEU 55.0% of the time (versus 39.5% for BLEU, $p < 0.001$). The correlation between the auto-grader and expert human marks reached Pearson $r = 0.78$.

## Highlights & Insights
- **First systematic conceptualization of Over-Correction in multi-line math OCR**: Decouples surface perceptual accuracy from educational faithfulness, exposing how LLM reasoning capabilities inadvertently corrupt the fidelity of automated assessment.
- **Calibrated thresholding absorbs grading variance**: By separating probabilistic scoring fluctuations ($0 < \Delta S_r \le 10$) from severe cognitive rewriting ($\Delta S_r > 10$), PINK ensures that minor LLM evaluation noise does not distort global model benchmarks.
- **Multi-judge reproducibility**: Rigorously demonstrated that the metric is evaluator-agnostic—open-source Qwen3-80B replicates the proprietary GPT-5 judge rankings with Kendall's $\tau = 0.90$ and score Pearson $r = 0.99$.

## Limitations & Future Work
- **Author-admitted limitations**: Evaluated exclusively on the FERMAT dataset due to the scarcity of open-source multi-line handwritten benchmarks with verified error annotations; pipeline requires two passes of LLM scoring, incurring higher compute costs than string matching.
- **Independent observations**: The fixed five-step linear rubric implicitly assumes procedural algebraic derivation and may struggle with creative, non-linear geometric or constructive proofs; multi-modal artifacts like sketch diagrams and function graphs are not yet incorporated into the grading rubric.
- **Future directions**: Developing architectural inductive biases (such as visual re-steering or constrained decoding) to prevent reasoning context from suppressing visual tokens during OCR; expanding PINK to multi-line chemistry and physics derivation workflows.

## Related Work & Insights
- **vs CROHME & HME100K**: Classical benchmarks focus exclusively on isolated formulas using ExpRate or tree-matching (SLT), which collapse to near 0% on multi-line text-math documents; PINK establishes the first robust framework for document-level pedagogical OCR.
- **vs BLEU, Edit Distance & MathBERTa**: Surface metrics fail to distinguish mathematical equivalence from invalid derivation transformations; PINK's process-oriented rubric provides the first unified metric penalizing error masking while tolerating notation variance.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a critical, previously unquantified failure mode of VLMs in educational contexts with a principled evaluation metric.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 15-model evaluation, cross-evaluator reproducibility, prompt ablation, and attention visual grounding analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear pedagogical grounding, coherent experimental logic, and precise formal definitions.
- Value: ⭐⭐⭐⭐⭐ Fundamental milestone for trustworthy deployment of multimodal LLMs in educational assessment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Contamination Detection for VLMs Using Multi-Modal Semantic Perturbations](../../ICLR2026/llm_evaluation/contamination_detection_for_vlms_using_multimodal_semantic_perturbations.md)
- [\[ICLR 2026\] When to Ensemble: Identifying Token-Level Points for Stable and Fast LLM Ensembling](../../ICLR2026/llm_evaluation/when_to_ensemble_identifying_token-level_points_for_stable_and_fast_llm_ensembli.md)
- [\[ACL 2025\] KITAB-Bench: A Comprehensive Multi-Domain Benchmark for Arabic OCR and Document Understanding](../../ACL2025/llm_evaluation/kitab-bench_a_comprehensive_multi-domain_benchmark_for_arabic_ocr_and_document_u.md)

</div>

<!-- RELATED:END -->

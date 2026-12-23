---
title: >-
  [Paper Note] FitAQA: A Benchmark of Fitness Action Quality Assessment for Multimodal Large Language Models
description: >-
  [AAAI2027][Multimodal VLM][Fitness Action Quality Assessment] FitAQA pairs perception and judgement questions with a separate temporal grounding task, revealing that current models struggle to pinpoint form errors.
tags:
  - AAAI2027
  - Multimodal VLM
  - Fitness Action Quality Assessment
  - Video Question Answering
  - Temporal Grounding
content_hash: bc285e5e46fd8e09
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/human_understanding/fitaqa_a_benchmark_of_fitness_action_quality_assessment_for_multimodal_large_lan/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/human_understanding/fitaqa_a_benchmark_of_fitness_action_quality_assessment_for_multimodal_large_lan/) for clean math rendering, diagrams, and cross-venue search.

# FitAQA: A Benchmark of Fitness Action Quality Assessment for Multimodal Large Language Models

**Conference**: AAAI2027 (acceptance reported by the authors only)  
**arXiv**: [2608.08736](https://arxiv.org/abs/2608.08736)  
**Area**: Human Understanding  
**Keywords**: fitness action quality assessment, video question answering, temporal grounding, multimodal large language models  
**Web**: [https://en.papernotes.org/AAAI2027/human_understanding/fitaqa_a_benchmark_of_fitness_action_quality_assessment_for_multimodal_large_lan/](https://en.papernotes.org/AAAI2027/human_understanding/fitaqa_a_benchmark_of_fitness_action_quality_assessment_for_multimodal_large_lan/)  

## TL;DR

FitAQA uses a unified form-error taxonomy, paired perception and judgement questions, and multi-interval temporal grounding to test whether multimodal large language models understand exercise quality; even the strongest model achieves only 27.0% recall under the strict grounding criterion.

## Background & Motivation

Recognizing a glute bridge is not the same as seeing how high the hips rise on each repetition, let alone pinpointing which repetitions fall short. General benchmarks such as MVBench and Video-MME cover a range of video understanding capabilities, but their aggregate scores do not reveal sensitivity to these details. Existing action quality assessment (AQA) datasets often use overall scores, exercise-specific error labels, or unconstrained text feedback. An overall score does not isolate a problem, and separate label sets for squats and push-ups make it difficult to test whether a model recognizes insufficient range of motion in both.

Another gap is that final answers do not explain where a model went wrong. It may see which way the knee is pointing but apply the wrong exercise standard. It may also get a binary judgement right without recognizing the actual deviation. FitAQA builds on existing exercise footage and sports-science expertise to record both errors that recur across exercises and the visible details in each video. **Core idea: pair questions about what is visible and whether it is correct for the same aspect of form, then use longer videos to test when a specified error occurs.**

## Method

### Overall Architecture

FitAQA is a benchmark, not a new video model. Its construction starts with video selection and human annotation. The unified form-error taxonomy establishes quality dimensions that can be compared across exercises, observable evidence annotation ties those categories to each video, paired question answering separates short-clip perception from judgement, and interval grounding and scoring test when a specified error occurs in a longer video.

For short clips, the model receives a video, an exercise name, and a multiple-choice question and returns one option. For longer videos, the model receives a video, an exercise name, and a textual description of the target error, and returns all relevant start and end times. The standard evaluation does not pass perception answers into judgement questions; evidence is supplied only in a separate controlled evaluation.

### Key Designs

**1. Unified Form-Error Taxonomy: share categories without imposing the same form standard across exercises**

Two sports-science experts first defined common errors and then refined the categories in response to recurring ambiguities reported by annotators, leaving 38 errors in six dimensions. Alignment concerns the configuration of joints and body segments; symmetry compares left and right sides; stability concerns control of the trunk and support; coordination concerns timing across body parts; tempo covers cadence and control; and completeness asks whether the required phases and range of motion are achieved.

A shared error category can look different across exercises. For instance, limited arm elevation in a jumping jack is classified as insufficient range of the primary movement rather than as an additional alignment error simply because the shoulder is involved. The appendix specifies that a local posture deviation receives a second label only if it is not a direct consequence of limited range. This gives cross-exercise comparisons a common vocabulary without requiring the same angle threshold for every exercise.

**2. Observable Evidence Annotation: describe what an error looks like, not just what it is called**

Short clips come from QEVD-FIT-300k, EgoExo-Fitness, Kinetics-700, and UCF101. For the last two, general-purpose sources, the authors first select coarse action classes and then use Qwen3-VL-8B-Instruct to retain clips with a single visible person performing a target exercise. The longer clips come from QEVD subsets and are split into single exercises using source timestamps. After annotation, only clips whose execution quality changes over time are retained, so predicting the whole action is not a reliable grounding strategy.

One sports student annotates each video and one expert reviews it. Instead of guessing at errors obscured by occlusion or low frame rates, annotators record a taxonomy label and a concrete visual description for errors they can confirm. For longer videos, they also mark all intervals for each description. When the same error category manifests differently over time, they describe and timestamp each manifestation separately. The label enables comparisons; the description lets questions probe an observable distinction rather than repeat the name of the error.

**3. Paired Question Answering: hold the aspect of form fixed to separate seeing from judging**

The authors group short-clip descriptions by exercise and error type. GPT-5.4 drafts paired questions from the deduplicated descriptions, and experts verify the option semantics and merge pairs that ask about the same aspect. A perception question asks which observable state appears; a judgement question asks whether that same aspect is executed correctly. For a glute bridge, the first can ask how the hips relate to the line from shoulders to knees at the top, while the second asks whether the hip height meets the standard. The first requires no form standard; the second requires more than a description of the image.

GPT-5.4-mini uses the full annotations to infer candidate perception answers and can abstain when the evidence is insufficient. Experts then verify the answers against the video. During construction, the perception option A for correct execution maps to Yes on the judgement question, and the other valid options map to No; the evaluated models are not given this mapping. Mixed-integer linear programming then downsamples instances while preserving every video and observed question–option bucket, retaining at most four perception instances per video, and limiting overrepresented options within a question. The correct-execution option drops from 79.2% to 41.1%, while all 1,976 short clips and 288 unique pairs remain represented. Each instance's options are shuffled once and its answer label remapped before testing; the order stays fixed across models and runs.

**4. Interval Grounding and Scoring: locate the faulty repetitions rather than just the exercise**

A long-video grounding question corresponds to a unique combination of video, error category, and description. The model knows which error to look for but must return every interval in which it is visible. Evaluation converts predictions to seconds, clips them to the video's time range, removes invalid or zero-length intervals, and merges overlaps. Let $P_i$ and $G_i$ be the respective unions of predicted and reference intervals for instance $i$, and let $\mu$ denote duration. The grounding score is based on:

$$
\operatorname{tIoU}_i = \frac{\mu(P_i\cap G_i)}{\mu(P_i\cup G_i)}.
$$

Mean IoU averages tIoU over grounding instances. Recall@$\tau$ is the proportion of instances with tIoU at least $\tau$, not the recall of individual error intervals. For short clips, perception is evaluated with overall accuracy and question-macro accuracy (Q-MAcc), which first computes accuracy per unique question and then averages questions equally. Judgement treats the presence of a form error as the positive class and reports recall, precision, and F1. Invalid perception responses count as incorrect; invalid judgement responses count as false negatives or false positives according to the true class.

## Key Experimental Results

### Main Results

The benchmark covers 30 bodyweight exercises, 2,219 videos, and 5,512 QA instances. The 1,976 short clips yield 2,562 perception and 2,562 judgement instances; the 243 long videos yield 388 grounding instances, 95 of which have multiple target intervals. A stratified, blinded cross-check yielded 98.4% exact-answer agreement on 257 perception instances and 97.3% inter-annotator mIoU on 39 grounding instances. Judgement labels were mapped from perception labels, not independently re-annotated.

The selected results below are from Table 1 and Appendix Table 7. Main results average three runs. Values are percentages, and dashes denote inapplicable entries. Open-source models use their official video preprocessing and default decoding settings; closed-source APIs are asked for 2 fps, while UCF101 uses 1 fps across models.

| Model or baseline | Perception Q-MAcc | Judgement recall | Judgement F1 | Grounding R@0.5 | Grounding R@0.7 | Grounding mIoU |
|---|---:|---:|---:|---:|---:|---:|
| Uniform random | 35.7 | 50.0 | 54.1 | — | — | — |
| Always correct | 43.2 | 0.0 | 0.0 | — | — | — |
| Always error | — | 100.0 | 74.2 | — | — | — |
| Whole video | — | — | — | 4.9 | 0.0 | 23.2 |
| TimeLens | — | — | — | 16.2 | 7.5 | 22.0 |
| Gemma-4-31B | 46.3 | 17.6 | 27.8 | 16.5 | 5.4 | 24.9 |
| Qwen3.5-27B (non-thinking) | 45.2 | 37.4 | 47.1 | 35.1 | 19.3 | 37.6 |
| Gemini-3.1-pro-preview | 54.3 | 80.6 | 72.1 | 43.8 | 25.8 | 44.0 |
| GPT-5.5 | 54.1 | 48.3 | 57.8 | 42.4 | 27.0 | 47.5 |

Gemini-3.1-pro-preview has the highest perception Q-MAcc and judgement F1 among the evaluated models, while GPT-5.5 leads on grounding mIoU and the strict Recall@0.7, with 47.5% and 27.0%, respectively. The leader differs at R@0.5, and the always-error baseline beats every tested model on judgement F1, showing why that metric alone is not a measure of practical usefulness.

### Ablation Study

Table 2 compares input conditions rather than ablating model components. The judgement question stays fixed while the authors vary whether the perception question and answer are provided and whether the video is present. Cells show form-error recall / precision / F1 (%).

| Config | Gemma-4-31B | Qwen3.5-27B | GPT-5.5 |
|---|---:|---:|---:|
| Direct judgement | 17.6 / 65.8 / 27.8 | 37.4 / 63.4 / 47.1 | 48.3 / 71.9 / 57.8 |
| Perception question only | 17.9 / 67.8 / 28.4 | 21.7 / 64.9 / 32.5 | 48.0 / 72.1 / 57.6 |
| With model perception answer | 11.8 / 72.4 / 20.3 | 16.2 / 71.8 / 26.4 | 45.7 / 73.0 / 56.2 |
| With ground-truth perception answer | 63.2 / 96.3 / 76.3 | 65.6 / 97.0 / 78.2 | 90.3 / 99.0 / 94.4 |
| With ground-truth perception answer, no video | 68.9 / 99.1 / 81.3 | 66.8 / 98.9 / 79.8 | 92.6 / 99.2 / 95.8 |

### Key Findings

- Giving GPT-5.5 the ground-truth perception answer raises form-error judgement F1 from 57.8% to 94.4%, whereas giving it its own perception answer lowers F1 to 56.2%. Figure 5 mixes incorrect and ground-truth perception answers; judgement accuracy rises monotonically with the accuracy of the supplied evidence for all three models.
- Removing video while retaining the ground-truth perception answer is not the same as asking the question from text alone. In Appendix Table 7's no-video condition without the ground-truth perception answer, GPT-5.5 still reaches 68.3% judgement F1 but only 59.2% precision, consistent with predicting errors more often rather than assessing form more reliably.
- In the high-knees example in Figure 6, GPT-5.5 marks almost the entire exercise, while the reference covers only the early repetitions. In Appendix Table 9, raising Qwen3.5-27B's sampling rate (non-thinking) from 1 fps to 4 fps raises grounding R@0.7 from 9.8% to 19.9%, but it drops again to 18.3% at 8 fps. Denser sampling is not a consistently effective fix.

## Highlights & Insights

- **Control visual evidence instead of scoring explanations.** The paired questions hold the form aspect fixed, allowing perception evidence to be varied separately. To transfer this idea to other human activity evaluations, define observable states that do not encode a verdict before asking for a judgement.
- **The whole-video baseline is a useful negative control.** It achieves partial overlap under lenient criteria and even outperforms the evaluated specialized localizers on mIoU. Looking across overlap thresholds and predicted durations makes it easier to tell whether a model is locating the error or merely the action.

## Limitations & Future Work

- The authors note that the benchmark only covers bodyweight exercises, not errors involving grip, load selection, or equipment placement. Long videos are fewer and come from a narrower range of sources. The benchmark is for research evaluation, not validation of an unsupervised fitness or rehabilitation coach.
- The ground-truth perception answer uses the same option framework that underlies the judgement labels, so it supplies a human-verified clue directly relevant to the answer. The control demonstrates the value of correct evidence, not mastery of biomechanical reasoning. Future work could use independent judgement annotations and test robustness across camera views or when evidence is uncertain.
- The [dataset page](https://huggingface.co/datasets/Kelly0510/FitAQA) is the entry point for derived artifacts. The original videos are not redistributed with the benchmark and must be obtained under the source datasets' terms.

## Related Work & Insights

- **vs FLEX**: FLEX records action steps, errors, and corrective feedback in multimodal, multiview data. FitAQA pairs questions about the same aspect of form to diagnose correct and incorrect answers rather than primarily scoring generated feedback against a reference.
- **vs AIFit / BioCoach**: These systems help users interpret exercises through rule-based language feedback and coaching grounded in 3D pose and biomechanics, respectively. FitAQA introduces neither a pose estimator nor a coaching system; it tests whether general-purpose models can extract fine-grained evidence of exercise quality from video.

## Rating

- Novelty: 4/5. Paired perception and judgement questions are more diagnostic than a single final score.
- Experimental Thoroughness: 4/5. The paper controls inputs, probes textual bias, and varies sampling rates, though the long videos come from limited sources.
- Writing Quality: 4/5. The construction and scoring rules make it easy to distinguish standard evaluation from evidence injection.
- Value: 4/5. Useful for exposing weaknesses in exercise error detection and grounding, not for direct deployment certification.

---
title: >-
  [Paper Note] Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos
description: >-
  [ICLR 2027][AIGC Detection][Explainable Artifact Detection] Formulates AI-generated video detection into Inspection Planning, Evidence Verification, and Evidence Aggregation with human-anchored full-process supervision and progressive three-stage training, achieving 94.79% BA and 35.42% Finding F1 on RewardData.
tags:
  - ICLR 2027
  - AIGC Detection
  - Explainable Artifact Detection
  - Multimodal LLM
  - Reinforcement Learning
date: 2026-12-19
content_hash: 23a837191f5d4861
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/aigc_detection/verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/aigc_detection/verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos/) for clean math rendering, diagrams, and cross-venue search.

# Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos

**Conference**: ICLR 2027  
**arXiv**: [2610.30866](https://arxiv.org/abs/2610.30866)  
**OpenReview**: [https://openreview.net/forum?id=vBotEFNJy9](https://openreview.net/forum?id=vBotEFNJy9)  
**Area**: AIGC Detection  
**Keywords**: AI-Generated Video Detection, Explainable Artifact Detection, Multimodal LLM, Reinforcement Learning, Benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/aigc_detection/verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos/](https://en.papernotes.org/ICLR2027/aigc_detection/verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos/)  

## TL;DR
This paper decomposes AI-generated video artifact detection into Inspection Planning, Evidence Verification, and Evidence Aggregation, introducing Verus-Insight (trained with human-anchored full-process supervision and progressive three-stage training) and the fine-grained benchmark Verus-Bench, achieving 94.79% Balanced Accuracy and 35.42% Finding F1 on RewardData (surpassing all evaluated open- and closed-source models) and 89.06% Balanced Accuracy with 15.97% Finding F1 on Verus-Bench.

## Background & Motivation
Rapid progress in video generators such as Kling-2.5, Veo 3, and Wan2.2 has dramatically improved the visual realism of synthetic videos, raising the stakes for reliable AI-generated video detection in content provenance, safety moderation, and generation quality diagnosis. While recent methods leverage multimodal large language models (MLLMs) to spot generation artifacts and produce textual explanations, even specialized detectors like Skyra, VideoVeritas, and BusterX++ exhibit three recurring failure modes: overlooking the primary abnormal region altogether, misinterpreting a real visual anomaly as normal styling, or predicting the correct video-level real/fake label without recovering the salient artifact perceived by humans.

The underlying tension is that existing training rewards and evaluation protocols focus heavily on video-level classification accuracy or response-level fluency, implicitly equating a correct verdict with faithful artifact comprehension. Skyra's inspection reward only counts formatted evidence blocks without verifying claim faithfulness; VideoVeritas optimizes only classification accuracy and format during detection-stage RL; and BusterX++ scores response-level reasoning without enforcing per-artifact spatiotemporal coverage. Without explicit supervision and interfaces for intermediate perception and verification, detectors rely on classification shortcuts and fail to provide trustworthy, grounded diagnostic evidence.

The authors approach this by treating artifact detection as a structured chain of three complementary capabilities—deciding what to inspect, verifying from visual evidence whether an artifact is genuinely present, and aggregating only verified findings into the final verdict—each requiring targeted supervision and an explicit representation. **Core idea: formulate AI-generated video detection as a three-stage process of Inspection Planning, Evidence Verification, and Evidence Aggregation, build shortcut-free full-process supervision combining human artifact anchors with independently verified normal checks, train Verus-Insight progressively via tracking/rubric warm-up, full-process SFT, and Finding-F1-gated GRPO, and evaluate fine-grained capabilities on Verus-Bench.**

## Method

### Overall Architecture
Verus-Insight takes a timestamped video frame sequence as input and outputs a structured diagnostic report containing a label-neutral video description, a sample-specific inspection rubric, criterion-linked verification records with spatiotemporal grounding, and an aggregated source verdict. The system is organized around four components—Human-Anchored Full-Process Supervision, Progressive Three-Stage Training, an Explicit Three-Stage Inference Interface, and Verus-Bench with Capability-Level Metrics—so that intermediate inspection plans and grounded visual evidence share an identical interface across training and inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Input: Real & AI-Generated Videos"] --> B["Human-Anchored Full-Process Supervision<br/>Artifact Criteria + Verified-Normal Checks + Joint Shuffle"]
    B --> C["Progressive Three-Stage Training<br/>Tracking & Rubric Warm-up → Full-Process SFT → GRPO"]
    C --> D1
    subgraph D["Explicit Three-Stage Inference Interface"]
        direction TB
        D1["Inspection Planning: Sample-Specific Neutral Rubric"] --> D2["Evidence Verification: Grounded Criterion-Linked Checks"]
        D2 --> D3["Evidence Aggregation: Verdict from Verified Evidence Only"]
    end
    D3 --> E["Verus-Bench & Capability-Level Metrics<br/>Plan F1 / Finding F1 / Conversion Rate / BA"]
```

### Key Designs

**1. Human-Anchored Full-Process Supervision: turning human artifact annotations into shortcut-free verification trajectories**

Training directly on human-annotated artifacts introduces a subtle shortcut: if every rubric criterion corresponds to a known failure, the mere presence of a criterion leaks the abnormal verdict without requiring genuine visual verification. To prevent this, the authors collect synthetic videos from recent generators (Kling-2.5, Veo 3, HunyuanVideo-1.5, LTX-2.3, Wan2.2) and real videos (NExT-QA, OneThinker-STVG, DiDeMo, and web sources), combine them with RewardData into 8,411 training instances (3,875 real and 4,536 AI-generated), and construct full-process trajectories in three steps.

First, in artifact-anchored criterion construction, each human-annotated abnormality is rewritten into a sample-specific, outcome-neutral rubric criterion specifying what object or property to inspect without revealing polarity, linked via `rubric_id = rubric_ref` to the original abnormal description, temporal span, and frame-wise bounding boxes. Second, in verified-normal criterion augmentation, candidate checks for visually meaningful objects, interactions, and temporal relations are proposed without access to labels or human findings, and kept only after independent visual verification confirms the target is valid and normal—yielding 36,309 rubric criteria across 8,411 instances (11,745 artifact checks and 24,359 normal checks). Third, in trajectory assembly, a label-neutral video context and high-level inspection domains are prepended, linked criterion–verification pairs are jointly shuffled to remove positional cues, and Evidence Aggregation summarizes only the retained observations into the final source verdict without fabricating extra claims.

**2. Progressive Three-Stage Training: building intermediate capabilities before end-to-end alignment**

Development studies on the 576-video Analysis-Dev set (Table 1) show that combining rubric warm-up with an explicit rubric interface outperforms using either alone (23.61 Plan F1 and 86.11 BA), and among observation, localization, and region tracking warm-up tasks for Evidence Verification, region tracking paired with explicit spatiotemporal grounding achieves the strongest overall results (18.25 Finding F1 and 83.16 BA). Guided by these findings, Verus-Insight is trained from Qwen3-VL-8B-Instruct in three progressive stages.

Stage I (Tracking & Rubric Planning Warm-up) jointly trains region tracking—predicting target bounding boxes at queried timestamps given an initial box—and sample-specific rubric planning at a 1:1 sampling ratio, establishing fine-grained spatiotemporal perception and adaptive planning. Stage II (Full-Process SFT) fine-tunes on the 8,411 assembled trajectories so the model autonomously generates the entire sequence from neutral description and rubric to grounded checks, aggregation, and verdict under a unified train–test interface. Stage III (GRPO Reinforcement Learning) further optimizes the full trajectory on 1:1 sampled real and generated videos, jointly rewarding accurate source verdicts, high human-aligned artifact recovery, and zero false-positive artifact claims on real videos.

**3. Explicit Three-Stage Inference Interface: decoupling what to inspect, whether it is abnormal, and how to decide**

At inference time, Verus-Insight follows an explicit `Plan → Check → Verdict` schema rather than unstructured free-form reasoning. Inspection Planning produces a label-neutral video description, inspection domains, and a content-specific rubric tailored to the video's objects and dynamics; Evidence Verification evaluates each `rubric_ref` with timestamps (in seconds) and normalized bounding boxes $[x_1, y_1, x_2, y_2] \in [0, 1000]$ to record normal or abnormal findings; and Evidence Aggregation synthesizes only those verified outcomes into the final real/AI-generated label.

Exposing these intermediate structures turns opaque authenticity classification into an auditable evidence chain. Content-specific rubrics force the model to adapt its inspection targets to each video's physical interactions instead of reciting generic checklists, while explicit spatiotemporal grounding ties every artifact claim to concrete frames and regions, substantially improving how reliably an inspected target converts into a verified finding.

**4. Verus-Bench & Capability-Level Metrics: measuring each detection stage beyond video-level accuracy**

Existing benchmarks largely focus on video-level accuracy or coarse textual similarity, which cannot tell whether a detector guessed the label or actually identified human-perceived artifacts. The authors curate Verus-Bench, a sample-disjoint test set of 192 videos (96 real and 96 high-quality AI-generated) annotated frame by frame with 326 salient human-perceivable artifacts across 18 categories (1–5 findings per generated video, each with an observation, temporal span, and frame-wise bounding boxes; 20–60 sampled frames spanning 4.75–14.75 seconds).

To diagnose each stage separately, the evaluation pairs video-level Balanced Accuracy (BA) with two micro-averaged semantic matching metrics computed via Gemini 3.1 Pro (temperature 0) and maximum one-to-one bipartite assignment: **Plan F1** (on artifact-positive videos, measuring inspection target coverage regardless of normal/abnormal polarity) and **Finding F1** (on the full set, where every unmatched affirmative finding, including any claim on real videos, counts as a false positive). The authors also introduce **Plan-to-Evidence Conversion**, $P(F=1 \mid P=1)$, quantifying the conditional probability that a reference artifact covered by the inspection plan ($P=1$) is successfully recovered as a matched finding ($F=1$).

### Loss & Training
Stage I and Stage II perform full-parameter BF16 supervised fine-tuning across the language model, vision encoder, and multimodal merger using Adam ($\beta_1=0.9, \beta_2=0.95$, weight decay 0.1, gradient clipping 1.0), learning rate $10^{-5}$ with 5% linear warm-up and cosine decay, global batch size 96, and 72 and 176 update steps respectively. Video inputs are capped at 64 frames, 65,536 pixels per frame, and 16,384 total tokens, with loss computed only on assistant output tokens.

Stage III runs GRPO with LoRA ($r=\alpha=32$, learning rate $10^{-6}$, 64 prompts per batch, 4 rollouts per prompt at temperature 1.0, 8,192-token output limit, up to 128 rollout rounds) against a frozen Stage-II KL reference (coefficient 0.01). The reward is gated by format validity and source-verdict correctness ($C=1$ iff the response is valid and the source verdict is correct, else $C=0$; $\lambda=0.2$):

$$r = C\bigl(\lambda + (1 - \lambda) Q\bigr), \qquad Q = \begin{cases} \mathrm{F1}_{\mathrm{find}}, & y = \mathrm{AI\text{-}generated}, \\ \mathbf{1}[N_{\mathrm{pred}} = 0], & y = \mathrm{Real}. \end{cases}$$

Here $\mathrm{F1}_{\mathrm{find}}$ is computed by extracting affirmative artifact findings with Gemini 3.1 Pro (temperature 0) and running maximum one-to-one semantic matching against reference annotations, while $N_{\mathrm{pred}}$ counts predicted artifacts. Valid responses with a correct verdict earn a base reward $\lambda$, plus extra reward for accurately recovering annotated artifacts on generated videos or emitting zero spurious claims on real videos.

## Key Experimental Results

### Main Results
Table 1 summarizes video-level AI-generated video detection (Artifact-Bench T1/T2/T3 report BA / Acc / EM Acc; all other benchmarks report BA). Verus-Insight surpasses all open- and closed-source models on RewardData (94.79) and ties GPT-5.5 on Verus-Bench (89.06) while leading all open-source baselines on Artifact-Bench T1 and T3.

| Model | Artifact-Bench T1 | Artifact-Bench T2 | Artifact-Bench T3 | RewardData | ViF-Bench | Verus-Bench |
|-------|-------------------|-------------------|-------------------|------------|-----------|-------------|
| Gemini-3.1-Pro (Proprietary) | 69.60 | 57.20 | 10.29 | 51.60 | 52.98 | 51.04 |
| Gemini-3.6-Flash (Proprietary) | 66.80 | 62.00 | 12.00 | 90.52 | 72.22 | 88.02 |
| GPT-5.5 (Proprietary) | 53.60 | 52.80 | 11.43 | 93.81 | 62.66 | 89.06 |
| Qwen3-VL-8B (Backbone) | 50.80 | 44.80 | 4.86 | 48.81 | 54.25 | 66.67 |
| Skyra (Specialized) | 50.60 | 42.00 | 5.71 | 84.14 | **63.81** | 69.27 |
| BusterX++ (Specialized) | 48.40 | 30.40 | 3.71 | 88.40 | 61.40 | 69.27 |
| VideoVeritas (Specialized) | 61.40 | **50.40** | 8.00 | 91.12 | 57.86 | 79.17 |
| **Verus-Insight (Ours)** | **66.60** | 45.60 | **8.29** | **94.79** | 60.51 | **89.06** |

Table 2 reports fine-grained Inspection Planning (Plan F1) and Evidence Verification (Finding F1). Verus-Insight outperforms every evaluated open-source general and specialized model across both benchmarks, and attains the highest Finding F1 overall on RewardData (35.42), lifting precision/recall simultaneously from 1.87/18.13 to 33.66/37.36 over its backbone.

| Model | Verus-Bench Plan F1 | Verus-Bench Finding P / R / F1 | RewardData Plan F1 | RewardData Finding P / R / F1 |
|-------|---------------------|-------------------------------|--------------------|------------------------------|
| Gemini-3.6-Flash (Proprietary) | 33.85 | 25.67 / 29.91 / 27.63 | 33.13 | 16.64 / 54.95 / 25.54 |
| GPT-5.5 (Proprietary) | 31.28 | 18.47 / 32.40 / 23.53 | 24.02 | 10.84 / 54.40 / 18.08 |
| Qwen3-VL-8B (Backbone) | 17.08 | 5.18 / 14.02 / 7.56 | 18.67 | 1.87 / 18.13 / 3.38 |
| Skyra (Specialized) | 15.62 | 11.56 / 5.30 / 7.26 | 26.46 | 9.71 / 25.82 / 14.11 |
| BusterX++ (Specialized) | 10.17 | 2.11 / 6.23 / 3.15 | 8.17 | 1.52 / 13.19 / 2.73 |
| VideoVeritas (Specialized) | 14.22 | 4.10 / 7.48 / 5.30 | 17.88 | 4.79 / 36.26 / 8.47 |
| **Verus-Insight (Ours)** | **24.70** | **17.14 / 14.95 / 15.97** | **31.33** | **33.66 / 37.36 / 35.42** |

### Ablation Study
Table 3 isolates the contribution of each training component on Verus-Bench and RewardData. The full recipe achieves the strongest Plan F1 and Finding F1 on both benchmarks.

| Config | Verus-Bench BA | Verus-Bench Plan F1 | Verus-Bench Finding F1 | RewardData BA | RewardData Plan F1 | RewardData Finding F1 | Note |
|--------|----------------|---------------------|------------------------|---------------|--------------------|-----------------------|------|
| Qwen3-VL-8B Base | 66.67 | 17.08 | 7.56 | 48.81 | 18.67 | 3.38 | untuned backbone |
| **Verus-Insight (Full)** | 89.06 | **24.70** | **15.97** | 94.79 | **31.33** | **35.42** | best fine-grained analysis |
| w/o Stage-II rubric | **90.63** | 21.54 | 13.76 | **96.07** | 26.57 | 29.35 | higher BA, notable drop in Plan/Finding F1 |
| w/o Perception Warm-up | 88.02 | 22.49 | 14.40 | 94.03 | 28.47 | 33.16 | consistent drop without tracking warm-up |
| w/o rubric Warm-up | 87.50 | 22.03 | 14.29 | 93.70 | 27.87 | 32.24 | degrades both planning and finding |
| w/o RL | 86.46 | 20.99 | 13.53 | 93.07 | 26.00 | 30.35 | largest overall degradation without GRPO |

### Key Findings
- **The three capabilities are distinct, and high classification BA does not guarantee artifact comprehension**: VideoVeritas reaches 91.12% BA on RewardData with only 8.47% Finding F1, while Verus-Insight matches Gemini-3.6-Flash in Plan F1 (31.33 vs. 33.13) yet leads by nearly 10 points in Finding F1 (35.42 vs. 25.54). Removing the explicit Stage-II rubric even raises BA slightly (+1.57 / +1.28) while dropping Finding F1 by 2.21 / 6.07 points, underscoring the tension between classification shortcuts and faithful artifact analysis.
- **Gains stem from higher plan-to-evidence conversion rather than aggressive over-reporting**: Verus-Insight raises $P(F=1 \mid P=1)$ from 45.16% to 54.88% on Verus-Bench and from 30.48% to 75.58% on RewardData despite lower Plan recall than its backbone, while achieving the lowest strict artifact false-positive rate on real RewardData videos.
- **Cross-dataset and multi-condition robustness holds, with small-region artifacts remaining challenging**: On the out-of-domain ViF-CoT-4K subset, Verus-Insight leads with 35.27 Plan F1 and 14.02 Finding F1 (vs. 8.08 for VideoVeritas and 5.34 for BusterX++). On Verus-Bench it reaches 46.32% Any-Hit (vs. 33.68% backbone and 21.05% VideoVeritas) and outperforms specialized detectors across all temporal and spatial extent bins, though recall on small spatial regions in RewardData still trails VideoVeritas.

## Highlights & Insights
- **Shortcut-free supervision via verified-normal augmentation and joint shuffling**: Converting human artifact annotations into neutral criteria risks leaking the label if every criterion is abnormal; pairing them with independently verified normal checks and jointly shuffling criterion–check pairs cleanly blocks both label and positional shortcuts, a recipe transferable to medical imaging review or code auditing with MLLMs.
- **Diagnosing explainability bottlenecks with $P(F=1 \mid P=1)$**: Decomposing performance into Plan F1, Finding F1, and Plan-to-Evidence Conversion pinpoints whether a model fails to inspect the right region or fails to verify what it sees, clarifying why proprietary models exhibit high Plan recall but lower Finding precision.
- **Zero-false-positive-aware gated GRPO reward**: Hard-gating the RL reward on format validity and source correctness while pairing $\mathrm{F1}_{\mathrm{find}}$ on synthetic videos with $\mathbf{1}[N_{\mathrm{pred}}=0]$ on real videos prevents the common failure mode where explainable detectors hallucinate artifacts on normal footage to boost recall.

## Limitations & Future Work
- **Semantic matching omits spatiotemporal box accuracy**: Appendix A.4.2 notes that timestamps and bounding boxes do not participate in Plan/Finding semantic matching, and automated extraction/matching relies on a single proprietary judge (Gemini 3.1 Pro) without independent human-agreement calibration. Adding spatiotemporal IoU gating and multi-judge verification would make evaluation stricter.
- **Absolute fine-grained F1 and tiny-region recall still leave headroom**: Verus-Insight's Verus-Bench Finding F1 (15.97) remains well behind Gemini-3.6-Flash (27.63) and GPT-5.5 (23.53), and its small-region recall on RewardData lags VideoVeritas, likely constrained by the 65,536-pixel-per-frame input budget. Dynamic high-resolution cropping or tool-assisted zoom-in inspection is a promising next step.
- **Mixed generalization on certain video-level suites and compact benchmark size**: It trails VideoVeritas on Artifact-Bench T2 (45.60 vs. 50.40) and Skyra on ViF-Bench (60.51 vs. 63.81), and Verus-Bench comprises 192 videos; scaling to broader generator families and longer-horizon videos would further strengthen coverage.

## Related Work & Insights
- **vs Skyra**: Skyra also combines human grounding supervision with RL, but its inspection reward merely counts formatted evidence blocks without checking semantic faithfulness; Verus-Insight replaces block counting with one-to-one Finding F1 and real-video zero-FP rewards, raising Finding F1 from 7.26/14.11 to 15.97/35.42 on Verus-Bench/RewardData.
- **vs VideoVeritas**: VideoVeritas uses grounding and counting pretext tasks to boost perception, yet its detection-stage RL optimizes only classification accuracy and format, yielding high BA (91.12) alongside low Finding F1 (8.47); Verus-Insight preserves explicit rubric and grounding interfaces and optimizes Finding F1 directly in RL.
- **vs BusterX++**: BusterX++ combines classification rewards with response-level thinking assessment without supervising per-claim artifact coverage or localization; Verus-Insight's human-anchored criterion–verification trajectories directly curb correct verdicts backed by unfaithful rationales.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Crisp three-capability decomposition, anti-shortcut full-process data construction, and plan-to-evidence diagnostic analysis, built atop well-established SFT and GRPO components.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers four video-level suites, three fine-grained benchmarks, development-set design studies, full ablations, and Q1–Q3 diagnostic analyses, while candidly reporting trade-offs such as higher BA without the Stage-II rubric.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive motivation-to-analysis narrative with transparent definitions of metrics, evaluation protocols, and appendix hyperparameters.
- Value: ⭐⭐⭐⭐⭐ Provides both a practical paradigm for auditable, evidence-grounded AIGC video detection and a carefully reviewed fine-grained benchmark (Verus-Bench) useful for content moderation and video generation reward modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] IVT-Guard: All-in-One Reasoning Model for AI-Generated Content Detection](ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection.md)
- [\[ICLR 2027\] Relative Patch Response Learning for Generalizable AI-Generated Image Detection](relative_patch_response_learning_for_generalizable_ai-generated_image_detection.md)
- [\[ACL 2026\] REFLEX: Self-Refining Explainable Fact-Checking via Verdict-Anchored Style Control](../../ACL2026/aigc_detection/reflex_self-refining_explainable_fact-checking_via_verdict-anchored_style_contro.md)
- [\[ICLR 2027\] MELD: Multi-Task Equilibrated Learning Detector for AI-Generated Text](meld_multi-task_equilibrated_learning_detector_for_ai-generated_text.md)
- [\[ICLR 2026\] Semantic Visual Anomaly Detection and Reasoning in AI-Generated Images](../../ICLR2026/aigc_detection/semantic_visual_anomaly_detection_and_reasoning_in_ai-generated_images.md)

</div>

<!-- RELATED:END -->

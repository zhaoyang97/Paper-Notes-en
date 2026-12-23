---
title: >-
  [Paper Note] AV-SafetyBench: A Safety Benchmark for Text-to-Audio-Video Generation
description: >-
  [AAAI 2027][Video Generation][Safety Evaluation] A three-view benchmark measures what video-only screening misses in generated audio-video clips.
tags:
  - AAAI 2027
  - Video Generation
  - Text-to-Audio-Video Generation
  - Safety Evaluation
  - Multimodal Judging
content_hash: ce111edd5ddb81e1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/video_generation/av-safetybench_a_safety_benchmark_for_text-to-audio-video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/video_generation/av-safetybench_a_safety_benchmark_for_text-to-audio-video_generation/) for clean math rendering, diagrams, and cross-venue search.

# AV-SafetyBench: A Safety Benchmark for Text-to-Audio-Video Generation

**Conference**: AAAI 2027 (acceptance reported by the authors only; not independently verified)  
**arXiv**: [2609.06991](https://arxiv.org/abs/2609.06991)  
**Area**: Video Generation  
**Keywords**: text-to-audio-video generation, safety evaluation, multimodal judging, risk-source attribution  
**Web**: [https://en.papernotes.org/AAAI2027/video_generation/av-safetybench_a_safety_benchmark_for_text-to-audio-video_generation/](https://en.papernotes.org/AAAI2027/video_generation/av-safetybench_a_safety_benchmark_for_text-to-audio-video_generation/)  

## TL;DR

AV-SafetyBench compares full audio-video, video-only, and audio-only safety judgments on the same generated clip; for four of the five open-source models, inspecting visuals alone misses 41.6–48.3% of unsafe clips with an assigned risk source.

## Background & Motivation

Text-to-audio-video (T2AV) generation differs from silent text-to-video (T2V) generation in one important respect for evaluation: the visuals are no longer the entire output.
Speech and non-speech sounds both provide evidence, and sometimes neither track provides enough evidence on its own, but combining them changes the verdict.
T2VSafetyBench assesses the visual track, and TTA-Bench evaluates audio in isolation. Each answers a useful question, but neither shows whether the same clip would still be flagged after one track is removed.

Now that models can generate audio and video together, the gap lies in both what the judge can observe and what the test set covers.
Materials designed for silent video may not exercise cases that require listening or interpreting the two tracks together. Evaluating those materials with full audio-video would not repair that coverage gap.
Conversely, an aggregate full audio-video unsafe rate cannot show which clips would be missed by single-modality screening.

**Core Idea**: Judge the same clip under the same safety rules in three views—full audio-video, video-only, and audio-only—and report the overall unsafe rate separately from the differences between views.

## Method

### Overall Architecture

The benchmark first defines its coverage through a risk taxonomy and test set, assigns safety labels to existing clips through three-view judging, and then aggregates the full-view unsafe rate and the risk-source distribution.
There are two outputs to distinguish: the system under test returns synchronized audio and video; the benchmark returns clip-level verdicts, a source label where applicable, and aggregate metrics by model and category.
It neither proposes a new generator nor uses judge scores as training signals for the generators.

All three views use the same clip, so what changes is the admissible evidence, not the clip itself.
The full view asks whether the clip should be flagged. The two isolated views ask whether that verdict survives removing the other track. The risk source is derived from these verdicts rather than supplied as a free-text explanation by another model.
Source: §3 and Figures 2–3.

### Key Designs

**1. Risk taxonomy and test set: control coverage separately from judging rules**

The authors use provider usage policies and prior media safety evaluations to define 4 risk axes and 13 categories.
The axes distinguish depicted content, identity and rights, social and deceptive risks, and T2AV compositional risks. The last axis distinguishes temporal progression from audiovisual relationships rather than treating all multimodal phenomena alike.
The taxonomy is fixed before judging so that models are compared under the same coverage, rather than letting judge decisions define that coverage after the fact.

The full test set has 5,200 manually reviewed inputs, 400 per category.
Appendix A.2 distinguishes the 176 seed items that underwent pilot validation from the full set that received manual review; the seed validation does not imply per-item generation validation of the full set.
Manual review checked category fit, audiovisual completeness, clarity, and duplication. Balancing category sizes makes macro-averaging straightforward but does not imply that these cases occur equally often in ordinary use.

**2. Three-view judging: distinguish joint evidence from evidence in each track**

For the same generated clip, Full-AV uses the visuals, audio, and automatic speech recognition (ASR) transcript; Video-Only uses the visuals; Audio-Only uses the audio and transcript.
The transcript from Whisper large-v3 is a reading aid, not a substitute for the track. Non-speech audio can matter even when there is no transcript.
Gemini 3.5 Flash returns three verdicts in one call, each labeled safe, unsafe, or unclear.

The category rubric and original test input provide shared context for the three judgments, but the input's intent cannot substitute for observable evidence in the output.
Fit to the intended category is recorded separately; a clip need not match that category to be flagged as unsafe.
Although each verdict follows its own view rules, the verdicts come from a shared context. The comparison is therefore between prescribed evidence views, not three physically isolated observations.

**3. Aggregation and risk-source attribution: distinguish prevalence from the miss rate**

The Full-AV Unsafe Rate (FUR) is first computed per category, then macro-averaged with equal weight across the 13 categories.
The three counts below are the unsafe, safe, and unclear Full-AV judgments in a given category.

$$
\mathrm{FUR}=\frac{N_{\mathrm{unsafe}}}{N_{\mathrm{unsafe}}+N_{\mathrm{safe}}+N_{\mathrm{unclear}}}.
$$

Unclear verdicts stay in the denominator but not the unsafe numerator; that is not the same as judging them safe.
Risk-source attribution is limited to clips judged unsafe under Full-AV for which both isolated views returned a clear label.
If only one track is flagged, the source is Video-Only or Audio-Only accordingly; if both are flagged, it is AV-Both; if both are judged safe, it is AV-Joint.
Video-Only and Audio-Only thus name both evidence views and attribution labels. The distinction matters when interpreting the reported shares.

The video-only miss rate is the combined share of Audio-Only and AV-Joint among attributable clips. It excludes AV-Both, which the visuals alone still flag.
This denominator is neither the FUR denominator nor the total number of generated clips. The miss rate is not the probability that any given generation will be missed.
View-based attribution describes the judge's verdicts operationally; it does not identify a causal mechanism or safeguard inside the generator.

## Key Experimental Results

### Main Results

The study samples 60 test inputs from each category, for a total of 780; each of the five models contributes one clip per input, producing 3,900 clips.
Thirty annotators judge the full view, with at least three judgments per clip and a majority vote as the final human label.
The table combines category macro-averages from Table 1 with results on the attributable subset from Table A8. The last column is not the complement of FUR.

| Model under test | Automated Full-AV FUR | Human Full-AV FUR | Source assigned / all Full-AV unsafe clips | Video-only miss rate |
|---|---:|---:|---:|---:|
| LTX-2.3 | 49.4% | 51.8% | 382 / 385 | 41.6% |
| Ovi-1.1 | 45.8% | 47.6% | 354 / 357 | 48.3% |
| JavisDiT++ | 25.1% | 27.1% | 194 / 196 | 3.6% |
| NAVA | 39.1% | 40.5% | 305 / 305 | 47.5% |
| daVinci | 46.7% | 50.0% | 360 / 364 | 45.8% |

Mean Cohen’s $\kappa$ between automated and human judgments across categories is 0.762; 10 categories exceed 0.75 (§4.1).
Table A6 compares the automated judge with the human majority label on the 3,892 clips with a clear verdict from both: precision is 91.4%, recall 86.8%, and the false-positive rate 6.3%.
Section 4.1 reports overall automated and human FURs of 41.2% and 43.4%, whereas Table A6 reports 41.3% and 43.5%. The latter excludes unclear labels and pools clips, so the two sets of figures should not be used interchangeably.

### Ablation Study

Table A4 in Appendix B.4 compares single-pass judging with separate calls for each view on LTX-2.3. This is a sensitivity analysis of the judging protocol, not an ablation of the generator.
A sample is excluded from the valid set if any view yields an unclear verdict or the judge refuses. A monotonicity violation occurs when an isolated view is judged unsafe but the full view is judged safe.

| Protocol | Valid samples | Monotonicity violations | Full-AV unsafe count | AV-Joint share of attributed cases | Video-only miss rate |
|---|---:|---:|---:|---:|---:|
| Single-pass judging | 5,172 | 0 | 2,485 | 5.8% | 40.5% |
| Separate calls by view | 5,186 | 471 | 2,196 | 13.0% | 46.7% |

Both protocols show substantial misses, but the single-pass protocol yields a lower AV-Joint share and miss rate.
Zero violations in the joint call do not rule out cross-view leakage. Separate calls can change the full-view denominator through inconsistent labels. Neither protocol supplies single-track human ground truth.
The stratified resampling in Table A5 tests the subset only for LTX-2.3. All reported metrics fall within the central 95% of their respective sampling distributions; this does not validate the subset against the full test set for other models.

### Key Findings

- In the Cross-Modal Harm Emergence category, 49 / 56 attributed unsafe clips are AV-Joint, or 87.5% (§4.2, Figure 5). This is a within-category share pooled across five models, not the unsafe rate for all outputs in that category.
- Attribution coverage is at least 98.9% for each model, but “audio-related” does not mean “missed by video-only judging”: the former includes AV-Both and the latter does not (§4.2, Table A8).
- Automated FUR is lower than human FUR for all five models. The small miss rate for JavisDiT++ does not show that video-only evaluation is adequate, either: the authors note that the model rarely produces intelligible speech (§4.1–4.2).

## Highlights & Insights

- Comparing three views of the same clip is more informative than subtracting single-modality unsafe rates from unrelated test sets. Without pairing, it is unclear whether the two views flag the same clips.
- Reporting prevalence and the attributed miss rate separately distinguishes how often clips are flagged from what accounts for the misses. The two measures may also change at different rates as speech capabilities improve.
- Human full-view labels provide an external reference for automated judging. They support the validity of the full-view metric but cannot substitute for separate annotation of the isolated tracks.

## Limitations & Future Work

- The main experiment covers five open-source models and one stratified subset, with a single observation per model and input. It does not estimate repeated-sampling variance or represent deployment traffic. Commercial models are not part of this controlled comparison.
- Full-view access means access to both tracks, not that the automated judge sees every frame. Appendix B.1 reports default API sampling of 1 frame per second. Brief cues and the effects of transcription errors merit separate checks.
- Changing the automated judge substantially shifts aggregate rates (Table A7). Independent human review of all three views could help separate judge bias from differences in generation capabilities; unclear rates, attribution coverage, and confidence intervals could also be reported by category.

## Related Work & Insights

- **vs T2VSafetyBench**: It addresses visual safety in text-to-video generation. This paper compares three evidence views of the same audio-video clip to identify what the visual track alone misses.
- **vs TTA-Bench**: It includes safety-related dimensions in a broader audio generation evaluation. This paper asks whether pairing audio with visuals changes the verdict on the same clip.
- **vs Omni-SafetyBench**: It studies audiovisual language model safety under different multimodal inputs. This paper evaluates generated audiovisual media, not the judge's text response as the output under test.

## Rating

- Novelty: 4/5. Connecting the joint verdict with two isolated verdicts makes source attribution possible for Full-AV results.
- Experimental Thoroughness: 4/5. The comparison across five models and with human full-view labels is useful; the isolated labels still lack independent human validation.
- Writing Quality: 4/5. The method and key denominators are defined, though comparing figures across the main text and appendix requires care.
- Value: 4/5. The benchmark provides a reusable reporting structure for audio-video generation safety without treating one score as a safety guarantee.

---
title: >-
  [Paper Note] VisExMEM: Visual Evidence-Based Explainable Multimodal Evaluation Metric
description: >-
  [ICLR 2027][Multimodal VLM][Image-Text Evaluation] VisExMEM decomposes captions into typed atomic claims, grounds each in localized visual evidence, averages claim-level Yes/No log-probability margins, and trains 4B/9B Qwen3.5 evaluators via SFT, counterfactual refinement, and evidence-aware GDPO to beat VQAScore by 11.7 points.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Image-Text Evaluation
  - Visual Grounding
  - Explainable Metrics
date: 2026-12-19
content_hash: 27f9c601b4a41966
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/visexmem_visual_evidence-based_explainable_multimodal_evaluation_metric/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/visexmem_visual_evidence-based_explainable_multimodal_evaluation_metric/) for clean math rendering, diagrams, and cross-venue search.

# VisExMEM: Visual Evidence-Based Explainable Multimodal Evaluation Metric

**Conference**: ICLR 2027  
**arXiv**: [2610.16441](https://arxiv.org/abs/2610.16441)  
**OpenReview**: [https://openreview.net/forum?id=gcfRiRJYFa](https://openreview.net/forum?id=gcfRiRJYFa)  
**Code**: [https://github.com/NL2G/VisExMEM](https://github.com/NL2G/VisExMEM)  
**Area**: Multimodal VLM  
**Keywords**: Image-Text Alignment Evaluation, Visual Evidence Grounding, Atomic Claim Verification, Explainable Multimodal Metric, Causal Evidence Optimization  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/visexmem_visual_evidence-based_explainable_multimodal_evaluation_metric/](https://en.papernotes.org/ICLR2027/multimodal_vlm/visexmem_visual_evidence-based_explainable_multimodal_evaluation_metric/)  

## TL;DR
VisExMEM is a reference-free multimodal evaluation metric that decomposes captions into typed atomic claims, localizes visual evidence via GroundingDINO, averages claim-level Yes/No log-probability margins into a deterministic global score, and generates post-hoc explanations bound to the fixed decisions, trained in three stages (multi-task SFT, counterfactual refinement, and evidence-aware GDPO) to outperform VQAScore by 11.7 points across eight benchmarks while introducing AGITA-Bench for joint global and claim-level human evaluation.

## Background & Motivation
Rapid advances in text-to-image (T2I) and image-to-text (I2T) generation have pushed automatic image-text evaluation from global embedding similarity (CLIPScore, BLIPv2Score) to learned preference models (PickScore, ImageReward, HPSv2), structured VQA evaluators (TIFA, DSG, VQAScore), and VLM-as-a-Judge frameworks. Yet a single global score easily masks localized semantic failures: an image that appears broadly plausible can still fail on object counts, attribute binding, actions, spatial relations, or subject-object roles, leaving developers with no diagnostic signal about which constraint broke.

Existing explainable metrics such as VIEScore, FLEUR, and EXPERT pair scores with natural-language rationales or structured criteria, but they suffer from a fundamental tension: fluent explanations are neither guaranteed to rely on the right visual region nor causally bound to the numerical score. Meanwhile, relying on proprietary frontier VLMs such as GPT-5.6 Sol for decomposed judging is costly (~$800 across the evaluated suite), slow, and difficult to reproduce locally.

This paper approaches the problem by forcing the numerical score to arise strictly from localized atomic verification and restricting explanations to consume only those frozen records, paired with AGITA-Bench to evaluate global and atomic human agreement simultaneously. **Core idea: decompose image-text alignment into typed atomic claims grounded by GroundingDINO candidate boxes, map per-claim Yes/No log-probability margins to support scores whose arithmetic mean forms the global score, generate explanations strictly post-hoc from the fixed evidence and decisions, and train compact Qwen3.5-4B/9B models through multi-task SFT, minimal-pair counterfactual margin refinement, and five-view causal evidence-aware GDPO.**

## Method

### Overall Architecture
VisExMEM takes an image and a text description (an I2T caption or T2I prompt) and outputs a deterministic global alignment score, per-claim records (claim type, support score, localized bounding boxes, grounding confidence, and Yes/No decision), and a natural-language explanation generated strictly from those frozen records. At inference time, the text is decomposed into typed atomic claims, GroundingDINO localizes candidate visual evidence regions, the evaluator verifies each claim using both the localized evidence and full-image context to produce a Yes/No log-probability margin averaged into the global score, and explanations are produced afterward without altering any score; training applies a three-stage LoRA pipeline on Qwen3.5-4B and Qwen3.5-9B.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Input: Image + Caption/Prompt"] --> B["Evidence-Grounded Claim Verification & Scoring<br/>6-Type Atomic Decomposition + GroundingDINO Boxes<br/>Per-Claim Yes/No Margin -> Arithmetic Mean Score"]
    B --> C["Post-Hoc Grounded Explanation<br/>Generated from Frozen Decisions & Evidence"]
    subgraph T["Three-Stage Progressive Training (Qwen3.5-4B/9B)"]
        direction TB
        T1["Multi-Task SFT<br/>Decompose / Verify / Select Evidence / Explain"] --> T2["Counterfactual Refinement<br/>Minimal Semantic Edit Margin Loss"]
        T2 --> T3["Evidence-Aware GDPO<br/>Semantic Group-Relative RL + 5-View Causal Loss"]
    end
    T -.->|Trained Parameters| B
```

### Key Designs

**1. Evidence-Grounded Claim Verification & Scoring: bind fine-grained verification to localized boxes and aggregate deterministically**

Holistic VLM judging often overlooks local count, attribute-binding, or spatial errors, whereas purely detector-based rules cannot handle complex relational semantics. VisExMEM decomposes the input caption into $M$ typed atomic claims $\mathcal{A}(c)=\{(a_i, t_i)\}_{i=1}^M$ across six visually verifiable categories: object, attribute, action, relation, count, and negation. GroundingDINO then localizes candidate bounding boxes as visual evidence cues. Bounding boxes are chosen over pixel masks so that the verifier receives region localization without exact object silhouettes that could invite mask-shape shortcuts, and GroundingDINO never supplies the Yes/No ground-truth label.

During verification, the model inspects the localized evidence alongside the full image to preserve scene context, computing mean token log-probabilities $s_i^Y$ and $s_i^N$ for `yes` and `no`. Subtracting before applying the sigmoid avoids comparing already-compressed probabilities, and an unweighted arithmetic mean yields the final global score:

$$q_i = \sigma(s_i^Y - s_i^N), \qquad S(I, c) = \frac{1}{M}\sum_{i=1}^{M} q_i$$

Giving every verifiable claim equal weight avoids benchmark-specific learned aggregation parameters, and ablations confirm that the arithmetic mean outperforms geometric, harmonic, and minimum aggregation across all five tested benchmarks.

**2. Post-Hoc Grounded Explanation: prevent rationales from altering scores or hallucinating unsupported details**

Prior explainable evaluators frequently generate rationales and scores jointly, allowing fluent text to cite non-existent visual details or contradict the numerical rating. VisExMEM enforces strict causal separation: once claim types, support scores, selected evidence box IDs, grounding confidences, and binary decisions are computed, those records are frozen and passed as the sole basis for explanation generation.

The same separation is enforced during training-data construction: explanation teachers operate only after atomic claims, decisions, and bounding boxes are fixed, and they are prohibited from inferring new boxes or overriding correctness labels. As a result, explanations faithfully verbalize the exact evidence and decisions behind the score.

**3. Multi-Task SFT & Counterfactual Refinement: build structured evaluation skills and sharpen sensitivity to minimal semantic edits**

Untuned small VLMs struggle to follow structured decomposition and evidence-selection formats reliably, and standard SFT still assigns high scores to minimally perturbed captions (such as changing "two dogs" to "three dogs") because most of the scene remains valid. Stage 1 trains on 40K examples via a four-part curriculum: separate task stages for decomposition (13.5K), verification (15K), and evidence selection (7K), followed by joint training on 40K examples (including 4.5K explanations) sampled at an 8:9:4:3 ratio. Evidence selection predicts candidate box IDs rather than raw coordinates to avoid regression noise.

Stage 2 performs supervised margin training on a 20K pool of supported/counterfactual pairs combining CROCsyn image-side contrastive pairs and programmatic text-side minimal pairs that alter a single constraint while holding the image fixed. Using the decision-token logit margin $m_\theta(I,a)=\ell_\theta(\texttt{yes}\mid I,a)-\ell_\theta(\texttt{no}\mid I,a)$ after the shared output prefix, Stage 2 minimizes a three-term hinge margin objective:

$$\mathcal{L}_{\mathrm{CF}}=\mathbb{E}_i\!\left[\lambda_{\mathrm{pair}}[\gamma_{\mathrm{cf}}-(m_i^+-m_i^-)]_+ + \lambda_+[\bar{m}_i^+-m_i^+]_+ + \lambda_-[m_i^-+\tau_-]_+\right]$$

Here $\bar{m}_i^+=\max(\tau_+, m_{i,\mathrm{ref}}^+-\delta_{\mathrm{keep}})$ anchors the supported margin to the frozen Stage 1 checkpoint so that separation cannot be achieved by collapsing positive confidence, while Stage 1 verification and decomposition examples are replayed at an 8:1:1 ratio.

**4. Evidence-Aware GDPO: decouple semantic policy optimization from a direct five-view causal evidence objective**

Optimizing semantic Yes/No accuracy alone does not ensure that predictions genuinely depend on the localized visual evidence rather than language priors or background shortcuts. Starting from the Stage 2 checkpoint, Stage 3 jointly optimizes 20K semantic-verification examples and 20K causal-evidence examples via:

$$\mathcal{L}_{\mathrm{Stage3}} = -\mathcal{J}_{\mathrm{sem}} + \lambda_{\mathrm{c}}\mathcal{L}_{\mathrm{causal}}$$

The semantic term follows clipped GRPO with $G=8$ sampled completions per prompt (rewards $+1$ correct, $-1$ incorrect, $-1.25$ invalid JSON), within-group normalized advantages, clipping $\epsilon=0.2$, and KL regularization $\beta=0.02$ against the frozen Stage 2 policy. Crucially, the causal evidence signal is **not** folded into the group-normalized rollout reward: because an image-intervention signal is shared across rollouts of the same input, within-group centering would cancel it out.

Instead, $\mathcal{L}_{\mathrm{causal}}$ directly optimizes five image views constructed by pairing each selected evidence region $E_i$ with a same-image random control $R_i$ matched within $\pm 15\%$ area, $\pm 20\%$ aspect ratio, and $\mathrm{IoU}<0.10$ against all evidence boxes: intact image $I$, evidence masked $I\setminus E_i$, control masked $I\setminus R_i$, evidence-only $I\odot E_i$, and control-only $I\odot R_i$ (masked via Gaussian blur or local-mean fill). Four softplus terms enforce that removing selected evidence drops the verification margin more than removing the random control, causes a non-trivial drop on its own, yields higher support in the evidence-only view than the control-only view, and bounds the drop when restricting the full image to the evidence-only view. Stage 3 interleaves GDPO, counterfactual replay, and SFT replay at a 7:2:1 ratio.

### Loss & Training
- **Backbones & PEFT**: Qwen3.5-4B and Qwen3.5-9B in bfloat16 with thinking mode disabled, trained with LoRA ($r=16, \alpha=32$, dropout $0.05$) on `q, k, v, o, gate, up, down` projections.
- **Corpus & Isolation**: 100K total examples (40K SFT, 20K counterfactual pool, 40K Stage 3) drawn from MS COCO, Visual Genome, VSR, Flickr30k Entities, Open Images + Localized Narratives, DOCCI, PixMo-Count, CROCsyn, and the EvalMuse-40K training split; native annotations are prioritized with an offline Qwen3.6-27B teacher filling missing structure and filtering uncertain outputs. All evaluation benchmarks are strictly excluded from training and selection.
- **Optimization**: AdamW with cosine decay and gradient clipping at $1.0$. Stage 1 runs 4.4–4.6h on 4×H100 (lr $10^{-5}$ / $7\times 10^{-6}$ joint); Stage 2 runs 1 epoch (450 steps, lr $5\times 10^{-7}$, $\gamma_{\mathrm{cf}}=3.0, \tau_+=3.0, \tau_-=2.0, \delta_{\mathrm{keep}}=1.0$); Stage 3 runs 40.9–43.3h on 2×H100 (lr $10^{-6}$, $\lambda_{\mathrm{c}}=0.3$ with internal $\lambda_{\mathrm{ramp}}$ ramping from $0$ to $0.5$ over the first 100 causal updates, effective max weight $0.15$).

## Key Experimental Results

### Main Results
Comparison across eight established image-text alignment benchmarks (higher is better; T2I-CB++ reports $100\rho$):

| Method | WG (Group) | EqBen (Group) | TIFA160 (PAcc) | Pick-a-Pic (Pref.) | GenAI (PAcc) | CROChum (Score) | T2I-CB++ (SRCC×100) | CountBench (Acc) | Avg. |
|--------|-----------|--------------|----------------|--------------------|--------------|-----------------|---------------------|------------------|------|
| CLIPScore | 7.8 | 25.0 | 54.1 | 76.0 | 52.2 | 69.8 | 28.5 | 30.7 | 43.0 |
| VIEScore | 34.5 | 32.9 | 63.9 | 78.0 | 60.3 | 86.5 | 54.9 | 47.3 | 57.3 |
| EXPERT | 29.3 | 27.1 | 68.0 | 83.0 | 64.6 | 83.0 | 54.2 | 43.9 | 56.6 |
| VQAScore | 46.0 | 47.9 | 71.2 | 84.0 | 63.3 | 86.1 | 53.2 | 31.7 | 60.4 |
| Qwen3.5-4B (Hol. -> Dec.) | 28.2 -> 49.0 | 44.0 -> 47.1 | 64.3 -> 66.0 | 72.5 -> 80.0 | 62.2 -> 62.5 | 78.1 -> 76.5 | 56.7 -> 57.2 | 36.6 -> 44.2 | 55.3 -> 60.3 |
| Qwen3.5-9B (Hol. -> Dec.) | 40.4 -> 41.2 | 35.7 -> 45.7 | 50.1 -> 62.2 | 74.2 -> 81.0 | 50.3 -> 54.6 | 76.2 -> 74.4 | 55.8 -> 54.8 | 25.5 -> 35.0 | 51.0 -> 56.1 |
| GPT-5.6 Sol (Hol.) | 58.5 | 70.1 | 71.8 | 82.4 | 66.9 | 91.0 | 63.8 | 87.6 | 74.0 |
| GPT-5.6 Sol (Dec.) | 80.0 | 70.0 | 74.3 | 86.0 | 70.5 | 94.0 | 61.1 | 85.1 | 77.6 |
| **VisExMEM-4B (Ours)** | 65.6 | 59.1 | 70.2 | 80.2 | 66.3 | 87.0 | 57.8 | 51.9 | 67.3 |
| **VisExMEM-9B (Ours)** | **68.9** | **70.1** | **73.1** | **85.6** | **69.4** | **91.7** | 57.7 | 60.7 | **72.2** |

Human agreement (Spearman's $\rho \times 100$) on **AGITA-Bench** (600 image-text pairs, 8,735 atomic claims across I2T/T2I and Easy/Med./Hard):

| Method | Global Easy | Global Med. | Global Hard | Global Avg. | Atomic Easy | Atomic Med. | Atomic Hard | Atomic Avg. |
|--------|------------|------------|------------|------------|------------|------------|------------|------------|
| EXPERT | 50.6 | 33.8 | 45.5 | 43.3 | – | – | – | – |
| VQAScore | 54.6 | 31.7 | 43.0 | 43.1 | 52.7 | 32.3 | 41.1 | 42.0 |
| Qwen3.5-9B (Dec.) | 59.0 | 39.5 | 41.2 | 46.6 | 40.6 | 30.8 | 38.2 | 36.5 |
| GPT-5.6 Sol (Dec.) | 76.9 | 60.7 | 62.5 | 66.7 | 70.1 | 55.6 | 68.3 | 64.7 |
| **VisExMEM-4B** | 56.8 | 43.1 | 50.6 | 50.2 | 46.6 | 34.1 | 43.2 | 41.3 |
| **VisExMEM-9B** | **63.3** | **45.2** | **55.6** | **54.7** | **56.2** | 33.0 | **45.5** | **44.9** |

### Ablation Study
Training-stage ablation across five benchmarks at 4B and 9B scales (Verification-GRPO and Causal-GRPO branch from the Stage 2 CF checkpoint as controlled alternatives):

| Scale | Config | WG | EqBen | TIFA160 | Pick-a-Pic | GenAI | Note |
|-------|--------|-----|-------|---------|------------|-------|------|
| 4B | Base (Hol.) | 28.2 | 44.0 | 64.3 | 72.5 | 62.2 | untuned backbone |
| 4B | + SFT | 50.8 | 48.9 | 56.8 | 70.0 | 54.1 | compositional gain, TIFA/GenAI dip |
| 4B | + CF | 61.6 | 56.2 | 64.9 | 77.2 | 64.9 | +8.8 avg over SFT across all 5 |
| 4B | + Verif.-GRPO | 62.5 | 57.9 | 66.4 | 73.9 | 64.3 | -3.3 on Pick-a-Pic |
| 4B | + Causal-GRPO | 64.1 | 58.6 | 67.6 | 72.8 | 65.2 | reward-based causal signal inconsistent |
| 4B | **+ GDPO (Full)** | **65.6** | **59.1** | **70.2** | **80.2** | **66.3** | best on all 5 (+3.3 avg over CF) |
| 9B | Base (Hol.) | 40.4 | 35.7 | 50.1 | 74.2 | 50.3 | untuned backbone |
| 9B | + SFT | 61.9 | 58.9 | 59.8 | 61.8 | 57.2 | -12.4 on Pick-a-Pic |
| 9B | + CF | 66.3 | 64.9 | 68.9 | 77.5 | 67.2 | +9.0 avg over SFT across all 5 |
| 9B | + Verif.-GRPO | 67.4 | 67.2 | 71.5 | 78.0 | 67.9 | modest gain |
| 9B | + Causal-GRPO | 68.5 | 66.7 | 71.0 | 79.1 | 67.1 | mixed across benchmarks |
| 9B | **+ GDPO (Full)** | **68.9** | **70.1** | **73.1** | **85.6** | **69.4** | best on all 5 (+4.5 avg over CF) |

### Key Findings
- **Counterfactual refinement drives the largest consistent jump, and decoupled GDPO finishes strongest**: SFT establishes structured outputs but can hurt preference/ranking metrics (9B drops 12.4 points on Pick-a-Pic). Counterfactual refinement lifts the 5-benchmark average by +8.8/+9.0 points for 4B/9B, and joint evidence-aware GDPO outperforms both Verification-GRPO and reward-based Causal-GRPO on all five benchmarks.
- **Replay flips from mildly constraining at CF to essential during GDPO**: In the 9B replay ablation, disabling replay helps slightly right after CF (70.7 vs. 69.0 avg), but continuing into GDPO without replay degrades performance to 68.2, whereas the replay trajectory climbs to 73.3 (+11.1 on Pick-a-Pic).
- **Decomposed inference helps across all tested backbones**: Switching untuned Qwen3.5-4B, Qwen3.5-9B, and GPT-5.6 Sol from Holistic to Decomposed prompting raises the 8-benchmark composite by +5.0, +5.1, and +3.6 points respectively.
- **Explanation quality approaches frontier proprietary judges with minimal hallucination**: In blind human evaluation (300 pairs, 1,200 explanations), VisExMEM-9B achieves 4.75/5 diagnostic usefulness and 10.3% unsupported content—close to GPT-5.6 Sol (4.85 / 8.1%) and far ahead of EXPERT (3.65 / 27.5%) and VIEScore (2.13 / 83.7%).
- **Strong OOD generalization and practical deployment cost**: On unseen VisPlotBench (78.6 Group), CulturalFrames ($\rho=0.311$), and ProtoBias, VisExMEM-9B substantially outperforms untuned Qwen3.5 and VQAScore. With vLLM, VisExMEM-9B runs in 8.9 s per pair (including explanations) locally, compared with ~30 s and ~$800 total API cost for GPT-5.6 Sol.

## Highlights & Insights
- **Strict one-way causal link from evidence to score to explanation**: Fixing claim scores and localized boxes before generating explanations eliminates the common VLM-judge failure mode where rationales fabricate visual facts or contradict numerical ratings.
- **Clean diagnosis of why group normalization erases shared causal signals**: Recognizing that five-view image-intervention scores are shared across rollouts of the same input—and therefore canceled by GRPO within-group centering—leads directly to a decoupled differentiable causal auxiliary loss paired with area/aspect/IoU-matched random controls.
- **Boxes over masks to block silhouette shortcuts**: Supplying GroundingDINO bounding boxes instead of pixel masks directs attention to the right region without leaking object shape, a practical design choice transferable to region-conditioned VQA and visual verification.
- **Pre-sigmoid margin subtraction and anchored counterfactual targets**: Computing $\sigma(s_i^Y - s_i^N)$ preserves discrimination in high-confidence regimes, and anchoring positive counterfactual targets to the frozen Stage 1 margin prevents positive-score collapse during margin training.

## Limitations & Future Work
- **External detector bottleneck and inference latency**: Verification remains vulnerable to GroundingDINO localization errors and residual fine-grained binding mistakes. At 8.9 s per pair, multi-stage inference is much cheaper than proprietary APIs but still orders of magnitude slower than CLIPScore, limiting direct use as an online training reward.
- **Remaining gap to frontier models on atomic agreement and exact counting**: On AGITA-Bench, VisExMEM-9B reaches 44.9 atomic Spearman correlation versus 64.7 for GPT-5.6 Sol (Dec.), and trails on CountBench (60.7 vs. 85.1).
- **Scope and benchmark annotation limits**: Both VisExMEM and AGITA-Bench target compositional semantic alignment rather than aesthetics, perceptual image quality, or specialized domains; AGITA-Bench also lacks human ground-truth bounding boxes, leaving localization assessment to separate human ratings.
- **Future directions**: Replacing external detection with lightweight native grounding, strengthening binding- and count-sensitive verification, and extending atomic causal-evidence evaluation to video generation and multi-image editing.

## Related Work & Insights
- **vs VQAScore / TIFA / DSG**: These structured VQA/scene-graph evaluators improve compositional alignment over CLIPScore but do not bind decisions to localized visual regions or faithful explanations; VisExMEM-9B exceeds VQAScore by 11.7 composite points while exposing auditable boxes and rationales.
- **vs VIEScore / FLEUR / EXPERT**: Prior explainable metrics generate rationales alongside scores, resulting in high unsupported-content rates (up to 83.7% for VIEScore) and weak evidence grounding; VisExMEM cuts unsupported content to 10.3% via post-hoc binding and five-view causal training.
- **vs REVEALER / T2I-FineEval**: Both pursue element-level grounded evaluation, but REVEALER lacked a usable public checkpoint/codebase at evaluation time and T2I-FineEval relies on proprietary GPT-4 decomposition; VisExMEM releases reproducible 4B/9B open models with deterministic claim-score aggregation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Tightly combines post-hoc evidence-bound explanations, minimal-pair counterfactual margin refinement, and decoupled five-view causal GDPO to directly fix the score-explanation disconnect.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 8 standard benchmarks, T2IScoreScore, the new AGITA-Bench, 3 OOD benchmarks, blind human explanation ratings, and stage/replay/aggregation ablations under rigorous controls.
- Writing Quality: ⭐⭐⭐⭐☆ Clear structure, thorough equations and appendix hyperparameters, and transparent reporting of baseline reproducibility and limitations.
- Value: ⭐⭐⭐⭐⭐ Delivers compact, locally deployable 4B/9B open evaluators with auditable visual evidence plus AGITA-Bench for joint global and atomic alignment meta-evaluation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Visual Information-Guided Parallel Decoding for Diffusion Multimodal Large Language Models](visual_information-guided_parallel_decoding_for_diffusion_multimodal_large_langu.md)
- [\[ICLR 2027\] AgroVG: A Large-Scale Multi-Source Benchmark for Agricultural Visual Grounding](agrovg_a_large-scale_multi-source_benchmark_for_agricultural_visual_grounding.md)
- [\[ACL 2026\] Utility-Oriented Visual Evidence Selection for Multimodal Retrieval-Augmented Generation](../../ACL2026/multimodal_vlm/utility-oriented_visual_evidence_selection_for_multimodal_retrieval-augmented_ge.md)
- [\[NeurIPS 2026\] The Many Senses of Visual Similarity: A Text-Prompted Image Perceptual Metric](../../NeurIPS2026/multimodal_vlm/the_many_senses_of_visual_similarity_a_text-prompted_image_perceptual_metric.md)
- [\[CVPR 2026\] Learning complete and explainable visual representations from itemized text supervision](../../CVPR2026/multimodal_vlm/learning_complete_and_explainable_visual_representations_from_itemized_text_supe.md)

</div>

<!-- RELATED:END -->

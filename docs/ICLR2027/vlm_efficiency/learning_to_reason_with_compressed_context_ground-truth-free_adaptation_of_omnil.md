---
title: >-
  [Paper Note] Learning to Reason with Compressed Context: Ground-Truth-Free Adaptation of OmniLLMs via Self-Distillation
description: >-
  [ICLR 2027][VLM Efficiency][Token Compression] CAFD adapts OmniLLMs to fixed audio-video token compression pipelines via ground-truth-free on-policy self-distillation from a full-context EMA self-teacher, improving 120 of 125 conditions on Qwen2.5-Omni-7B by +1.44 points and recovering 26.9% of the compression accuracy gap.
tags:
  - ICLR 2027
  - VLM Efficiency
  - OmniLLM
  - Token Compression
  - Self-Distillation
lang: en
date: 2026-12-19
content_hash: 7355bf572d425003
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/vlm_efficiency/learning_to_reason_with_compressed_context_ground-truth-free_adaptation_of_omnil/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/vlm_efficiency/learning_to_reason_with_compressed_context_ground-truth-free_adaptation_of_omnil/) for clean math rendering, diagrams, and cross-venue search.

# Learning to Reason with Compressed Context: Ground-Truth-Free Adaptation of OmniLLMs via Self-Distillation

**Conference**: ICLR 2027  
**arXiv**: [2609.39953](https://arxiv.org/abs/2609.39953)  
**OpenReview**: [https://openreview.net/forum?id=KcSYdf3gss](https://openreview.net/forum?id=KcSYdf3gss)  
**Code**: [https://github.com/Bamboos2003/CAFD](https://github.com/Bamboos2003/CAFD)  
**Area**: Multimodal Efficiency  
**Keywords**: OmniLLM, token compression, on-policy self-distillation, ground-truth-free adaptation, compressed-context reasoning  
**Web**: [https://en.papernotes.org/ICLR2027/vlm_efficiency/learning_to_reason_with_compressed_context_ground-truth-free_adaptation_of_omnil/](https://en.papernotes.org/ICLR2027/vlm_efficiency/learning_to_reason_with_compressed_context_ground-truth-free_adaptation_of_omnil/)  

## TL;DR
CAFD adapts omni-modal large language models (OmniLLMs) to fixed audio-video token compression pipelines without reference answers, rationales, or rewards by using the same model's full-token view as a privileged EMA self-teacher and distilling next-token distributions along the compressed student's on-policy trajectories with clipped Jensen-Shannon divergence, improving 120 of 125 conditions on Qwen2.5-Omni-7B (+1.44 points on average, recovering 26.9% of the compression gap).

## Background & Motivation
Omni-modal large language models (OmniLLMs) such as Qwen2.5-Omni, VITA, and OmniVinci unify audio, video, and text reasoning, yet long-form audio-visual streams produce thousands of multimodal tokens that inflate prefill latency and memory overhead. To make deployment practical, recent work has developed diverse token compression pipelines—including pre-LLM selection and merging methods (such as DivPrune and OmniZip) and progressive inner-LLM pruning (such as SEATS). However, aggressive token reduction weakens or discards task-relevant evidence, opening a substantial accuracy gap relative to full-token inference.

Almost all prior research concentrates on redesigning the compressor to retain better tokens, leaving a complementary question underexplored: once a compression pipeline is fixed in production, can the OmniLLM itself be adapted to reason more effectively over whatever tokens survive? Standard adaptation remedies rely on supervised fine-tuning (SFT) or correctness-based reinforcement learning (as in VisionZip, TBD, and O-MARC), which require reference answers, rationales, evidence annotations, or verifiable rewards—restricting applicability whenever unlabeled domain media are all that is available.

This paper reframes token compression not as an unrelated input transformation, but as a degraded information view of the exact same audio-visual sample. During adaptation, the same sample can be processed simultaneously along the full-token path and the compressed deployment path, making the full-token view a natural source of privileged information that requires zero external labels. **Core idea: pair a compressed-context student with a full-context EMA self-teacher initialized from the same OmniLLM, sample on-policy response trajectories from the compressed student, and align full-vocabulary next-token distributions along the student's prefixes using pointwise-clipped Jensen-Shannon divergence (JSD) without any ground-truth supervision.**

## Method

### Overall Architecture
CAFD (Compressed-Context Adaptation via Full-Context Distillation) adapts an OmniLLM to a fixed audio-video compressor without altering the compression rules or inference architecture, updating only LoRA parameters inside the language decoder. During training, each audio-video sample and textual instruction are fed in parallel to a compressed-context student (running at a low training retention budget) and a full-context EMA self-teacher (receiving all original tokens). The student generates an on-policy response rollout; both branches then evaluate next-token distributions along the student's generated prefixes, optimizing only the student via pointwise-clipped JSD while the teacher tracks the student through an exponential moving average (EMA). At deployment, the teacher is discarded and the LoRA weights are merged back into the backbone.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Audio-Video Sample + Text Instruction<br/>(no reference answers or rationales)"] --> B["Compressed-Context Student<br/>fixed compressor + low-budget rollout"]
    A --> C["Full-Context EMA Self-Teacher<br/>full-token view as privileged soft targets"]
    B -->|"shared student prefixes"| D["On-Policy Distillation with Clipped JSD<br/>align full-vocabulary distributions"]
    C -->|"detached next-token distributions"| D
    D -->|"update student LoRA only"| E["Single-Budget Adaptation & Cross-Budget Reuse<br/>EMA teacher sync / discard teacher at deployment"]
    E -->|"mu = 0.999 smooth update"| C
```

### Key Designs

**1. Full-Context EMA Self-Teacher: replacing ground-truth labels with the full-token view**

Prior on-policy self-distillation methods (such as OPSD, Vision-OPD, OmniOPSD, and Clue-OPSD) supply the teacher with privileged reference solutions, externally generated rationales, or localized visual/temporal evidence crops. CAFD observes that for compression adaptation, the original uncompressed audio-video token sequence already provides the exact privileged signal missing at deployment. Both the student (parameters $\theta$) and the self-teacher (parameters $\bar{\theta}$) start from the same pretrained OmniLLM and receive the identical textual prompt; the student runs through the target compressor $m$ at training budget $r_{\text{train}}$, while the teacher processes the full-token path $\pi^{\text{full}}$.

At any shared response prefix $y_{<t}$, the two paths define full-vocabulary next-token distributions:

$$p_t(\cdot) = p_\theta\!\left(\cdot \mid x, u, \pi^{\text{comp}}_{m, r_{\text{train}}}, y_{<t}\right), \qquad q_t(\cdot) = p_{\bar{\theta}}\!\left(\cdot \mid x, u, \pi^{\text{full}}, y_{<t}\right)$$

After each optimizer step $k$, the teacher parameters are updated via EMA, $\bar{\theta}_k = \mu \bar{\theta}_{k-1} + (1 - \mu)\theta_k$ with $\mu = 0.999$, while the teacher forward pass uses $\bar{\theta}_{k-1}$ with gradients detached. This eliminates external annotation and separate teacher models, stabilizes target distributions against rapid student drift, and seamlessly supports pre-LLM, inner-LLM, and hybrid compression pipelines under a single formulation.

**2. On-Policy Distillation with Clipped JSD: stable distribution matching along student trajectories**

Distilling on prescribed teacher-forced responses suffers from exposure bias because token compression alters the student's actual generation trajectory at inference time. Following OPSD, CAFD samples an on-policy completion $\hat{y}^S$ directly from the current compressed student and applies supervision strictly over the generated response tokens (excluding prompt tokens), focusing optimization on the exact states the compressed model visits.

To match the student and teacher distributions across the full vocabulary $\mathcal{V}$, CAFD uses symmetric Jensen-Shannon divergence (JSD) rather than asymmetric forward or reverse KL, paired with pointwise clipping at $\delta = 0.05$. Given the mixture $m_t(v) = \frac{1}{2}[p_t(v) + q_t(v)]$, each token's divergence contribution $d_{t,v}$ is capped before summing over the vocabulary and averaging across response length $T_y$:

$$\mathcal{L}_{\text{adapt}} = \frac{1}{T_y} \sum_{t=1}^{T_y} \sum_{v \in \mathcal{V}} \min(d_{t,v}, \delta), \quad d_{t,v} = \frac{1}{2} p_t(v)\log\frac{p_t(v)}{m_t(v)} + \frac{1}{2} q_t(v)\log\frac{q_t(v)}{m_t(v)}$$

Clipping operates on individual loss terms without altering or renormalizing either probability distribution; terms exceeding $\delta$ receive zero local gradient, preventing outlier tokens whose supporting audio-visual evidence was completely pruned from destabilizing the decoder. Empirically, clipped JSD outperforms both forward KL and reverse KL at every deployment budget.

**3. Single-Budget Adaptation & Cross-Budget Reuse: strong but non-extreme training compression generalizes**

Maintaining separate adapted checkpoints for every inference budget would complicate deployment whenever latency budgets vary dynamically. CAFD demonstrates that adapting once per compressor at a single 5% nominal retention budget—for just 2 epochs (358 optimizer steps)—and merging the learned LoRA weights produces a single checkpoint that generalizes across 35%, 25%, 15%, 10%, and 5% deployment budgets without retraining.

Controlled sweeps reveal why 3%–5% acts as a sweet spot: training at high retention (e.g., 35%) leaves too small an information gap between student and teacher to force strong adaptation, whereas extreme compression (1%) strips away too much evidence for the student to reliably infer the teacher's predictions from retained tokens. Strong but non-extreme compression compels the model to extract richer cues from sparse tokens in a way that transfers cleanly to higher deployment budgets.

### Loss & Training
All main experiments use `Qwen2.5-Omni-7B` with rank-64 LoRA ($\alpha=128$, dropout 0, no trainable bias) attached to all attention and MLP projections across the 28 Thinker decoder layers, leaving modality encoders and compressor rules untouched. Training uses 5,700 MCQ instances from 1,485 OmniVideo-100K videos (balanced across 10 task types, verified to have zero video or question overlap with the five evaluation benchmarks), sampled at 2 FPS up to 128 frames with fixed per-frame pixel bounds of 100,352. Both student and teacher receive the media, question, and candidate options without answers or rationales. Models are trained with AdamW (lr $5 \times 10^{-6}$, zero weight decay, 5% linear warmup followed by linear decay, max gradient norm 1) for 2 epochs (358 updates) with global batch size 32 across 8 NVIDIA RTX 6000D GPUs. On-policy rollouts use temperature 1, top-p 1, top-k 20, up to 512 new tokens stopping at `</answer>`. At evaluation, LoRA weights are merged, the teacher is discarded, and direct MCQ option letters are decoded greedily.

## Key Experimental Results

### Main Results
CAFD is evaluated on `Qwen2.5-Omni-7B` across five audio-video MCQ benchmarks (WorldSense: 3,172 QAs; DailyOmni: 1,197; AVUT: 1,734; OmniVideoBench: 1,000; Video-MME: 2,700), five heterogeneous compression pipelines (Uniform, DivPrune, DivPrune-Merge, OmniZip*, and SEATS), and five nominal retention budgets (35%, 25%, 15%, 10%, 5%), totaling 125 matched conditions. The table below summarizes five-budget mean accuracy (Unadapted / +CAFD), average gain, and accuracy-gap recovery relative to the 54.86% full-token reference:

| Compressor | Type | WorldSense | DailyOmni | AVUT | OmniVideoBench | Video-MME | 5-Bench Avg. | Avg. Gain | Gap Recovery |
|------------|------|-----------|-----------|------|----------------|-----------|--------------|-----------|--------------|
| Full tokens (100%) | Uncompressed ref. | 46.85 | 62.91 | 64.65 | 35.50 | 64.41 | 54.86 | - | - |
| Uniform | Pre-LLM uniform | 39.14 / **40.58** | 48.97 / **51.88** | 53.38 / **55.32** | 30.94 / **31.92** | 59.69 / **61.36** | 46.42 / **48.21** | +1.79 | 21.2% |
| DivPrune | Pre-LLM diversity | 42.99 / **44.16** | 54.74 / **57.04** | 58.19 / **59.56** | 33.32 / **34.94** | 60.47 / **62.21** | 49.94 / **51.58** | +1.64 | 33.3% |
| DivPrune-Merge | Pre-LLM select+merge | 43.15 / **44.31** | 55.15 / **57.31** | 58.87 / **60.17** | 33.76 / **34.62** | 60.77 / **62.44** | 50.34 / **51.77** | +1.43 | 31.6% |
| OmniZip* | Pre-LLM audio-favored merge | 40.19 / **41.73** | 53.47 / **55.57** | 55.63 / **56.56** | 32.40 / **33.28** | 60.21 / **61.46** | 48.38 / **49.72** | +1.34 | 20.7% |
| SEATS | Hybrid pre/inner-LLM | 43.61 / **44.77** | 56.57 / **57.78** | 58.94 / **60.15** | 34.52 / **34.86** | 62.30 / **63.43** | 51.19 / **52.20** | +1.01 | 27.5% |

Across all 125 matched conditions, CAFD improves 120 cells, lifting overall mean accuracy from 49.26% to 50.70% (+1.44 points) and achieving 26.9% mean accuracy-gap recovery across the five compressors. Average gains by deployment budget are +1.08 (35%), +1.32 (25%), +1.54 (15%), +1.52 (10%), and +1.73 (5%), with positive gains in all 25 benchmark-compressor pairs at 5% retention. Crucially, CAFD shifts the accuracy-compute Pareto frontier: adapted DivPrune at 25% retention reaches 53.01%, surpassing unadapted DivPrune at 35% (52.86%), and adapted DivPrune-Merge at 15% reaches 52.13%, surpassing its unadapted 25% baseline (52.03%).

### Ablation Study
Controlled studies use DivPrune trained at 5% nominal retention and report five-budget average accuracy across WorldSense, DailyOmni, and AVUT:

| Dimension | Config | WorldSense | DailyOmni | AVUT | 3-Bench Avg. | Note |
|-----------|--------|-----------|-----------|------|--------------|------|
| Baseline | Unadapted | 42.99 | 54.74 | 58.19 | 51.97 | Unadapted compressed baseline |
| Objective | **JSD (CAFD)** | **44.16** | **57.04** | **59.56** | **53.59** | Symmetric clipped JSD; best at every budget |
| Objective | Forward KL | 42.40 | 54.87 | 58.29 | 51.86 | Drops below unadapted on WorldSense |
| Objective | Reverse KL | 43.25 | 55.37 | 58.97 | 52.53 | Beats Forward KL but trails JSD by 1.06 pts |
| Supervision | CAFD (fixed-generic) | 44.21 | 57.03 | 59.19 | 53.47 | Unlabeled media + single shared generic prompt |
| Supervision | CAFD (question-only) | 44.19 | 57.26 | 59.67 | 53.70 | Questions without MCQ options; slightly tops main CAFD |
| Supervision | CAFD + reference | 44.17 | 56.66 | 59.49 | 53.44 | Adding ground-truth answers/rationales to teacher does not help |
| Supervision | Compressed-input SFT | 44.31 | 57.78 | 59.90 | 54.00 | Supervised upper reference needing ground-truth rationales & answers |

### Key Findings
- **Distillation objective choice is decisive**: Under identical 0.05 pointwise clipping, Forward KL degrades WorldSense below the unadapted baseline (42.40% vs. 42.99%) and Reverse KL yields only +0.56 points overall, whereas symmetric JSD delivers +1.62 points (53.59%), showing that a symmetric mixture target handles support mismatch between compressed and full-token views much more reliably.
- **Reference answers are unnecessary, and unlabeled media alone suffice**: Supplying reference answers and rationales to the teacher (`CAFD + reference`) slightly lowers the three-benchmark mean from 53.59% to 53.44%. Even removing all questions and options in favor of a single generic description prompt (`CAFD (fixed-generic)`) reaches 53.47%; on a video-disjoint 70%/30% split of WorldSense, unlabeled in-domain videos with the generic prompt lift held-out accuracy from 43.08% to 44.00%, outperforming the cross-domain OmniVideo checkpoint (43.73%).
- **Monotonic data scaling, 3%–5% compression sweet spot, and low seed variance**: Scaling DivPrune training data from 570 to 5,700 instances monotonically improves WorldSense five-budget accuracy up to 44.16%. Sweeping training retention across DivPrune, OmniZip*, and SEATS peaks around 3%–5% and degrades at 1%. Across three training seeds (42, 142, 242), the three-benchmark average is $53.57 \pm 0.09\%$.
- **Consistent repairs over regressions, with a hallucination caveat**: Paired prediction analysis on DivPrune shows `Wrong→Correct` repairs consistently outnumbering `Correct→Wrong` regressions across all 15 benchmark-budget cells, alongside strictly positive $\Delta p(y)$, $\Delta \log p(y)$, and logit margins. Per-task breakdowns (Appendix D.3) show the strongest gains on attribute reasoning, event recognition, and emotion tasks (+3.5 to +4.2 points), but WorldSense `Hallucination` drops by -4.00 points, indicating that compressed-context adaptation can occasionally amplify over-extrapolation on hallucination-probing questions.

## Highlights & Insights
- **Reframing compression adaptation as label-free privileged distillation**: Rather than competing on yet another token pruning heuristic, CAFD treats the original full-token view as a zero-cost privileged teacher. This decouples compression adaptation from labeled QA datasets and lets practitioners adapt deployed models using raw in-domain audio-video streams.
- **One lightweight training run generalizes across deployment budgets**: A single 358-step LoRA adaptation at 5% retention improves accuracy across 5%–35% inference budgets with zero extra inference overhead after weight merging, making it immediately practical for multi-tier serving.
- **Broadly transferable paradigm**: The recipe of pairing a degraded on-policy student with an unmodified full-context EMA self-teacher under clipped JSD transfers naturally beyond OmniLLM token pruning to high-resolution image downsampling, KV-cache eviction, and streaming audio truncation.

## Limitations & Future Work
- **Single 7B backbone evaluated**: All experiments are conducted on `Qwen2.5-Omni-7B`; scaling behavior on larger models (32B+), other omni-modal architectures (e.g., Qwen3-Omni, VITA, OmniVinci), and visual-only video VLMs remains untested.
- **MCQ-only evaluation and hallucination regression**: Although training rollouts generate structured `<analysis>/<answer>` reasoning, evaluation only tests single-letter MCQ accuracy without open-ended generation or fine-grained temporal grounding benchmarks. Moreover, the -4.00 point drop on WorldSense `Hallucination` suggests that pure self-distillation may need calibration or uncertainty-aware weighting to avoid confident guessing when key evidence is pruned.
- **Fixed single-budget offline adaptation**: As the authors note, compute constraints restricted each compressor to a small dataset and a single training retention budget; mixed-retention training, evidence- or confidence-weighted distillation, and joint compressor-decoder optimization under a fixed compute budget are promising next steps.

## Related Work & Insights
- **vs OPSD / Vision-OPD / Clue-OPSD**: Those on-policy self-distillation methods rely on ground-truth solutions, externally generated rationales, or localized visual/temporal clue crops to give the teacher privileged context; CAFD uses the original full-token audio-video sequence directly, removing all answer and evidence annotation requirements.
- **vs EPIC / TBD / O-MARC**: All three adapt models to compressed multimodal inputs, but EPIC uses offline teacher-forced distillation on prescribed responses, TBD incorporates ground-truth answer supervision, and O-MARC uses GRPO with answer-and-format rewards. CAFD operates purely on-policy without ground truth or rewards and validates across token deletion, merging, and inner-LLM pruning.
- **vs DivPrune / OmniZip / SEATS**: Those methods improve which tokens are kept or merged during compression; CAFD is orthogonal and complementary, keeping the compressor fixed while teaching the OmniLLM to reason better over the surviving tokens.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Framing compressed-context OmniLLM adaptation as ground-truth-free full-token privileged self-distillation is clean and well-motivated, though the core optimization machinery builds closely on OPSD's on-policy clipped-JSD recipe.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 125-condition evaluation across five benchmarks, five heterogeneous compressors, and five budgets, backed by strong ablations (data scale, retention sweep, divergences, prompt/supervision controls, video-disjoint in-domain adaptation, multi-seed checks, and repair/regression diagnostics).
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined presentation with unusually thorough reproducibility documentation (exact FLOPs proxy, transcoding, overlap checks, and candid per-task failure analysis).
- Value: ⭐⭐⭐⭐☆ Highly practical for deploying long-context audio-video OmniLLMs under tight compute budgets, offering consistent accuracy gains or lower retention requirements without labeled data or inference overhead.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs](bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms.md)
- [\[CVPR 2026\] MM-SeR: Multimodal Self-Refinement for Lightweight Image Captioning](../../CVPR2026/vlm_efficiency/mm-ser_multimodal_self-refinement_for_lightweight_image_captioning.md)
- [\[ICLR 2027\] VisionWeave: Weaving Elastic Visual Representations as a Native Capability of MLLMs](visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll.md)
- [\[CVPR 2026\] Curvature-Aware Zeroth-Order Optimization for Memory-Efficient Test-Time Adaptation](../../CVPR2026/vlm_efficiency/curvature-aware_zeroth-order_optimization_for_memory-efficient_test-time_adaptat.md)
- [\[ICML 2026\] Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs](../../ICML2026/vlm_efficiency/gated_relational_alignment_via_confidence-based_distillation_for_efficient_vlms.md)

</div>

<!-- RELATED:END -->

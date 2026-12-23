---
title: >-
  [Paper Note] MIRROR: Motion-Internalized Reasoning with Reciprocal On-Policy Reinforcement for Unified Motion Generation and Understanding
description: >-
  [AAAI 2027][LLM Reasoning][Latent Reasoning] MIRROR combines semantic and kinematic latent reasoning with reciprocal motion–text reinforcement to improve alignment and captioning on HumanML3D.
tags:
  - AAAI 2027
  - LLM Reasoning
  - Human Motion
  - Cross-modal Alignment
  - Latent Reasoning
  - On-Policy Reinforcement Learning
content_hash: 86346859a99b30f8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/human_understanding/mirror_motion-internalized_reasoning_with_reciprocal_on-policy_reinforcement_for/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/human_understanding/mirror_motion-internalized_reasoning_with_reciprocal_on-policy_reinforcement_for/) for clean math rendering, diagrams, and cross-venue search.

# MIRROR: Motion-Internalized Reasoning with Reciprocal On-Policy Reinforcement for Unified Motion Generation and Understanding

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.11000](https://arxiv.org/abs/2612.11000)  
**Paper**: [Project page](https://shenwenhao01.github.io/mirror/)  
**Area**: Human Understanding  
**Keywords**: human motion, cross-modal alignment, latent reasoning, on-policy reinforcement learning  
**Web**: [https://en.papernotes.org/AAAI2027/human_understanding/mirror_motion-internalized_reasoning_with_reciprocal_on-policy_reinforcement_for/](https://en.papernotes.org/AAAI2027/human_understanding/mirror_motion-internalized_reasoning_with_reciprocal_on-policy_reinforcement_for/)  

## TL;DR

MIRROR replaces explicit chain-of-thought with semantic and kinematic latent states and trains a single policy using motion–text round trips, improving alignment and caption quality on HumanML3D without a corresponding gain in distributional fidelity.

## Background & Motivation

MotionGPT treats discrete human motion as another language: the same model can synthesize motion from an instruction and describe a motion in words. UniMo adds explicit chain-of-thought (CoT), allowing the model to break a composite instruction into phases before answering. But a plan such as “walk, crouch, rise” does not specify how root height or foot support changes over time, and the model must still generate the reasoning trace token by token.

Sharing a model does not make the two tasks supervise one another. Matching a reference motion is different from checking whether the generated motion conveys the original instruction. Matching reference wording is likewise different from checking whether the caption contains enough information to reconstruct the motion. Reference answers are useful, but they do not directly tell the model what its own candidates have lost.

**Core Idea: represent action semantics and phase-wise kinematics during prompt prefill, then use the same current policy for round trips in both directions so that motions and captions are rewarded for the information they preserve.**

## Method

### Overall Architecture

The model takes a task instruction with text or human motion and uses a shared autoregressive backbone. A frozen vector-quantized variational autoencoder converts continuous motion into discrete tokens and decodes output motion tokens back into human motion. Motion-internalized reasoning (MIR) places semantic and kinematic placeholder tokens after the input and before the answer, then uses auxiliary decoders to supervise their states in training. In post-training, reciprocal on-policy reinforcement (ROR) uses the shared policy to round-trip sampled answers and updates the backbone with group relative policy optimization (GRPO). At inference time, the model prefills the latent blocks and autoregressively generates only the final answer, with no round trip.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Instruction and text or motion"] --> B["Motion-internalized reasoning"]
    B -.->|Supervised training only| S["Semantic and kinematic<br/>auxiliary supervision"]
    B --> C["Motion tokens or caption"]
    C -.->|Reinforcement learning only| D["Reciprocal on-policy reinforcement"]
    D -.->|Updates shared backbone| B
```

### Key Designs

**1. Motion-internalized reasoning: shape prefill states with two kinds of supervision**

Both directions use the same layout: a semantic block follows the task input, and a kinematic block follows the semantic block, with 8 placeholder tokens in each. These positions are not answer tokens to predict. Their final-layer states attend to the prefix during prefill and then serve as context for the final answer. The semantic states are projected into a continuous prefix for an auxiliary decoder that reconstructs a training-time textual CoT. UniMo provides these traces from paired descriptions and rendered motions. The traces supervise the latent states to preserve action intent and ordering; they need not be generated at test time.

The kinematic states correspond directly to 8 equal temporal segments. Each segment has a 12-dimensional kinematic signature: mean joint speeds for five body regions, signed root yaw and signed forward and lateral root velocities, two foot-contact ratios, mean root height, and whole-body mean joint speed. Each signature dimension is standardized using training-set statistics. After projection, a shared two-layer multilayer perceptron predicts each segment independently; the head does not pass information between segments, which helps avoid smoothing away short-lived peaks and troughs. This does not imply that states are isolated inside the backbone. Segment reconstruction uses Smooth L1 and also matches the standard deviation of each dimension across all segments, discouraging nearly constant predictions. Both auxiliary decoders and projectors are removed at inference time; the supervised backbone and placeholders remain.

**2. Reciprocal on-policy reinforcement: use the reverse task to detect information loss**

ROR runs both text→motion→text and motion→text→motion training loops with the same current policy. The first uses a frozen CLIP text encoder to measure cosine similarity between the recovered and original captions without requiring a word-for-word match. The second uses a frozen motion encoder to compare global embeddings of the reconstructed and source motions and adds a penalty on differences in kinematic signature variation. The appendix specifies greedy decoding for the reverse leg. It is the forward candidates that are sampled from the current policy, rather than evaluated by an ensemble of different fixed reverse models.

Before normalization and clipping, the variation penalty can be written in equivalent notation as

$$
r_{\mathrm{sig}}(\tilde m,m)=-\big\|\operatorname{Std}_{k}S(\tilde m)-\operatorname{Std}_{k}S(m)\big\|_1.
$$

Here $m$ is the source motion, $\tilde m$ is the motion reconstructed from the caption, and $S$ denotes the phase-wise kinematic signature. Standard deviations are computed for each dimension across segments. The penalty does not treat a small shift in transition timing as an error by itself, but standard deviations cannot distinguish different orderings of the same segments, so the penalty does not enforce action order. Both directions also have direct quality and format rewards. T2M subtracts penalties for foot sliding during contact and abnormal jerk, rather than paying a positive reward for staying still.

### A Worked Example

Take “walk forward, crouch to duck under something, then straighten up” as an illustration. Text-to-motion (T2M) prefills the semantic and kinematic blocks, then produces motion tokens. In training, the semantic head can recover a description of the phases, while the kinematic head should reflect the falling and rising root height. Neither auxiliary output is returned during normal inference.

If a T2M candidate in the reinforcement stage only walks and the reverse caption also omits crouching, its text round-trip similarity may fall. Conversely, when captioning a motion (M2T), writing only “walks forward” may leave the reconstructed motion without the change in height, producing a discrepancy in kinematic signature variation. This illustrates the scoring mechanism; it is not a reported per-example score.

### Loss & Training

- **Auxiliary warm-up**: initialize the Qwen2.5-3B-Instruct backbone from UniMo’s supervised checkpoint. Freeze the backbone and train the projectors and auxiliary heads for 5 epochs.
- **Supervised fine-tuning (SFT)**: jointly train for 20 epochs, minimizing the final-answer token loss plus the two auxiliary losses. The semantic and kinematic loss weights are both 1.0, with a weight of 0.5 for kinematic standard-deviation matching.
- **Reciprocal reinforcement**: sample 8 candidates per prompt and run GRPO for 13,000 steps with a KL coefficient of 0.0025. The motion round-trip signature penalty is normalized using training-set statistics, clipped to $[-1,0]$, then weighted by 0.4 and combined with global motion similarity.

## Key Experimental Results

### Main Results

HumanML3D contains 14,616 motions and 44,970 captions. R-Top1 is the fraction of samples ranked first in cross-modal retrieval, MM-Dist is the mean embedding distance between matched motions and texts, and FID measures distributional discrepancy in motion-feature space. T2M results are averages of 20 evaluations, with the original 95% confidence intervals shown below. M2T metrics are computed directly against the original reference captions without lemmatization.

| Dataset | Metric | Ours | Comparator | Difference |
|---|---|---:|---|---:|
| HumanML3D | T2M R-Top1 ↑ | 0.577 ± 0.004 | MotionGPT3: 0.553 ± 0.003 | +0.024 |
| HumanML3D | T2M MM-Dist ↓ | 2.672 ± 0.006 | MotionGPT3: 2.725 ± 0.008 | −0.053 |
| HumanML3D | T2M FID ↓ | 0.188 ± 0.003 | UniMo: 0.177 ± 0.004 | +0.011 |
| HumanML3D | M2T BLEU@4 ↑ | 26.20 | IRG-MotionLLM: 22.53 | +3.67 |
| HumanML3D | M2T CIDEr ↑ | 58.82 | IRG-MotionLLM: 52.4 | +6.42 |
| KIT-ML | T2M FID ↓ | 0.273 | Motion-R1: 0.287 | −0.014 |
| KIT-ML | M2T CIDEr ↑ | 70.45 | ToHL: 65.30 | +5.15 |

Tables 1–2 on HumanML3D show that MIRROR reaches an R-Top1 of 0.577 and a CIDEr of 58.82, but its FID of 0.188 is worse than UniMo’s 0.177. Training and evaluation on KIT-ML were performed separately; this is not zero-shot transfer of the HumanML3D model (appendix Tables 8–9).

### Ablation Study

The following results come from HumanML3D Tables 3–4. The first group changes the latent representation or its supervision, while the second changes the rewards or reverse policy.

| Config | R-Top1 ↑ | MM-Dist ↓ | CIDEr ↑ | BERTScore ↑ |
|---|---:|---:|---:|---:|
| Full model | 0.577 | 2.672 | 58.82 | 59.71 |
| Explicit CoT instead | 0.542 | 2.738 | 50.92 | 55.75 |
| Auxiliary supervision on input states only | 0.467 | 3.375 | 42.89 | 51.38 |
| Without semantic latent block | 0.545 | 2.815 | 55.70 | 57.46 |
| Without kinematic latent block | 0.536 | 2.858 | 54.81 | 56.20 |
| Without text→motion→text reward | 0.546 | 2.744 | 56.24 | 57.20 |
| Without motion→text→motion reward | 0.558 | 2.716 | 55.51 | 55.29 |
| Frozen reverse policy | 0.526 | 2.872 | 52.28 | 56.07 |

### Key Findings

- Removing the kinematic block has a larger effect on the tabulated metrics than removing the semantic block. The SFT comparison of 4, 8, and 16 kinematic placeholders supports the default of 8 for alignment and captioning, although 4 gives a slightly lower FID (appendix Table 11).
- With the independent TMR-263 evaluator, adding ROR raises R-Top1 from 0.677 to 0.763 while FID rises from 0.023 to 0.026. This indicates that alignment improves beyond the evaluator used for rewards, but that it does not imply a corresponding improvement in the motion distribution (appendix Table 6).
- On a single NVIDIA H20 at batch size 1 with bf16, per-sample end-to-end latency goes from 2.274 seconds for UniMo to 0.527 seconds for MIRROR (T2M), and from 1.728 to 0.237 seconds (M2T), or about 4.3× and 7.3× speedups. Table 5 marks separate reasoning-stage timing as not applicable for MIRROR; this does not imply zero prefill cost.

## Highlights & Insights

- The method separates segment-wise reconstruction in supervision from matching cross-segment variation in the round trip. The former preserves where intensity changes occur, while the latter tolerates shifts in pacing; they are not interchangeable.
- The frozen-reverse ablation asks whether the feedback evolves with the current policy, rather than just whether a round trip exists. Removing either reciprocal reward degrades both tasks, with different effects on the main metrics for each direction.

## Limitations & Future Work

- Equal-length segments need not align with action boundaries, and averaging can erase brief movements. Change points or contact events could define segments, after which short-action recall and long-sequence ordering could be evaluated.
- The method handles single-person motion without explicit scenes, objects, or interpersonal interactions. Contact penalties do not guarantee physical feasibility: appendix Table 7 shows that the foot-skating ratio falls from 7.92% without the physical reward to 7.16%, still above the reference motion’s 2.25%.
- The two directions share a policy and can share mistakes. Neither embedding similarity nor variation similarity verifies individual steps; independent annotations of order, direction, and contact events could help evaluate them without simply adding another similarity reward.

## Related Work & Insights

- **vs UniMo**: both methods use textual CoT for training. UniMo generates it explicitly at inference time; MIRROR uses training-time auxiliary heads to shift the supervision to prefill states and adds kinematic signature supervision.
- **vs Dual Reciprocal Learning**: both use reverse-task reconstruction. Dual Reciprocal Learning connects separate models; MIRROR puts both directions in one policy and jointly post-trains it using on-policy sampling and round trips.

## Rating

- Novelty: 4/5; introduces kinematic supervision to bidirectional latent reasoning and reinforces alignment with on-policy reciprocal loops.
- Experimental Thoroughness: 4/5; includes two benchmarks, an independent evaluator, and component ablations, but not real-scene interactions.
- Writing Quality: 4/5; distinguishes supervision from inference and details the signatures and rewards in the appendix.
- Value: 4/5; useful for motion–language modeling, although distributional fidelity does not improve uniformly.

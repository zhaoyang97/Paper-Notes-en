---
title: >-
  [Paper Note] AM-TEC: Action-Relevant Multimodal Token Routing via Expert Choice in Vision-Language-Action Models
description: >-
  [AAAI 2027][Robotics & Embodied AI][Expert-choice routing] AM-TEC preserves full-sequence processing and adds feed-forward computation for selected visual and tactile tokens in robotic manipulation.
tags:
  - AAAI 2027
  - Robotics & Embodied AI
  - Robotic manipulation
  - Tactile sensing
  - Expert-choice routing
date: 2026-12-09
content_hash: b7c5fb5e6c08b6b1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/robotics/am-tec_action-relevant_multimodal_token_routing_via_expert_choice_in_vision-lang/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/robotics/am-tec_action-relevant_multimodal_token_routing_via_expert_choice_in_vision-lang/) for clean math rendering, diagrams, and cross-venue search.

# AM-TEC: Action-Relevant Multimodal Token Routing via Expert Choice in Vision-Language-Action Models

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.07450](https://arxiv.org/abs/2612.07450)  
**Area**: Robotics  
**Keywords**: robotic manipulation, multimodal fusion, tactile sensing, expert-choice routing, vision-language-action models  
**Web**: [https://en.papernotes.org/AAAI2027/robotics/am-tec_action-relevant_multimodal_token_routing_via_expert_choice_in_vision-lang/](https://en.papernotes.org/AAAI2027/robotics/am-tec_action-relevant_multimodal_token_routing_via_expert_choice_in_vision-lang/)  

## TL;DR

AM-TEC preserves full-sequence processing in a vision-language-action model and adds feed-forward computation for visual and tactile tokens relevant to manipulation, outperforming matched dense baselines in long-horizon simulation and on a physical robot.

## Background & Motivation

When adapting a pretrained vision-language-action model (VLA) to a new robot, adding cameras or tactile sensors does not guarantee better performance. A wrist camera can reveal the gripper's contact point when the static camera cannot see it, but the views may also show much the same interaction. Likewise, tactile observations can complement vision during contact but may carry little information beforehand. In Figure 1, adding a static view to the wrist view reduces Push Block success from 94.0% to 80.0%.

Pruning can remove tokens that seem dispensable, but a stationary handle may determine the direction of motion even before contact. Conventional token-choice routing assigns a fixed number of experts to each token; it decides which expert handles a token, not which tokens deserve extra work. Neither approach directly answers the post-training question: how can weaker or redundant cues remain available without consuming the extra budget? **Core Idea**: retain the pretrained feed-forward pathway for the full sequence, spend additional compute only on sensory tokens that win the competition, and use future-feature prediction residuals as soft supervision for routing.

## Method

### Overall Architecture

The policy generates robot actions conditioned on a language instruction, multi-view images, proprioception, and optional tactile observations. AM-TEC adds shared and routed experts and expert-choice routing throughout the PaliGemma backbone of $\pi_{0.5}$, preserving the full context for action generation by the action expert. Temporal motion-saliency guidance supervises routing only during training; inference does not require future observations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current multimodal inputs"] --> H["Encoding and self-attention"]
    H --> S["Shared and Routed Experts"]
    H --> R["Expert-Choice Routing"]
    R -->|Selection and gates| S
    F["Future observations for training"] --> T["Temporal Motion-Saliency<br/>Guidance"]
    H -. Current features .-> T
    T -. Training-only supervision .-> R
    S --> O["Action expert: generates actions"]
```

### Key Designs

**1. Shared and Routed Experts: retain feed-forward processing for unselected tokens**

The model copies each dense feed-forward network (FFN) in the 18 backbone layers into a shared expert and a routed expert. Both inherit the original weights and remain trainable during post-training. The selective branch sits inside the FFN; it neither deletes input tokens nor substitutes a shorter sequence for self-attention. In Eq. 3, $m_i^{\mathrm{rt}}$ marks selection and $g_i$ is the routing gate:

$$
F(h_i)=E_{\mathrm{sh}}(h_i)+m_i^{\mathrm{rt}}g_i E_{\mathrm{rt}}(h_i).
$$

Unselected tokens still receive the shared expert's output; selected tokens also receive the gated routed output. Although the expert weights start identically, the initial FFN output of a selected token is already amplified, so the replacement is not strictly equivalent to the original FFN. The full-sequence pathway preserves instructions and static context. Extra capacity determines which tokens receive more processing, not which ones survive.

**2. Expert-Choice Routing: have sensory tokens compete for one budget**

The expert-choice token router (ECTR) lets visual and tactile tokens compete for additional feed-forward work. Language tokens still go through the shared expert but do not compete. A projection assigns a score to each token, and the routed expert selects the highest-scoring eligible tokens for each sample in each layer. The nominal capacity is $k=\lceil cS/N\rceil$, where $S$ denotes the sequence length, $c$ the capacity factor, and this design uses $N=1$ routed expert and defaults to $c=0.25$ (Eqs. 4–5). For selected tokens, the sigmoid of the score scales the routed output. Ranking decides who gets extra compute; the gate decides how much of the extra output is added.

There are no fixed quotas per camera view or tactile stream. For example, wrist images before contact and tactile cues during contact can claim slots from the same budget at different times. The action head still receives shared representations for unselected tokens, so a fixed capacity does not imply a fixed allocation to each sensor.

**3. Temporal Motion-Saliency Guidance: derive soft routing targets from hard-to-predict changes**

Current and future encoded tokens are paired by index within a sensor stream, not by tracking the same physical point. A lightweight predictor takes stop-gradient current features and predicts future ones. The mean squared error against the stop-gradient future target is the temporal-change score for each token (Eq. 7). The residual, rather than a direct frame difference, lets the predictor account for regular changes, including some camera motion. Error is still not a ground-truth measure of action relevance: unpredictable background can also score highly.

Within each sensor stream, the residuals and router scores are separately normalized over tokens. The KL divergence from the residual distribution to the routing distribution then supervises the router (Eq. 8). This tells the router which positions stand out within a stream, not how many slots each stream should get; ECTR still performs cross-stream top-k selection. The final 9 MoE layers share the predictor without having to select the same positions, and inference does not run the predictor.

### A Worked Example

In UniVTAC Lift Can, images show the gripper's position relative to the can as it approaches. Tactile cues become more informative about their interaction after contact. The shared expert sees both inputs throughout; the model does not need an explicit contact test that manually switches modalities.

Appendix B.4 pools selected tokens over sampled frames from 50 evaluation rollouts and over the last 9 layers. Tactile tokens account for 0.0% of selected tokens before contact and 1.6% during contact, against a 0.4% expectation under uniform random selection. The denominator is all selected tokens, not the number of tactile candidates. This shows how routing behaves on one task, not that the model explicitly detects contact.

### Loss & Training

Training jointly optimizes action prediction, routing alignment, and future-feature reconstruction. The latter two terms have weights of 0.1 and 1.0, respectively (Eq. 9 and Appendix Table 6). Reconstruction updates only the predictor; routing alignment uses detached residuals so it cannot make the predictor adapt its targets to the router. Losses are averaged across the guided layers. The forecast offset equals the action chunk length: 10, 20, and 50 steps on CALVIN, UniVTAC, and the physical robot, respectively. Inference generates an action chunk from the current context without future images or tactile sequences as input.

## Key Experimental Results

### Main Results

CALVIN uses environments A, B, and C for post-training and evaluates on 1,000 five-task sequences in unseen environment D. For the matched CALVIN variants below, Avg. Len. is the sum of the fractions of sequences completing at least each of the 1 through 5 tasks. UniVTAC provides 50 training trajectories and 100 test rollouts per task; its tactile configurations share a pretrained ResNet-18 tactile encoder. The TianGong 3.0 evaluation covers 4 tasks, with 100 demonstrations per task and 20 trials per task and configuration.

| Dataset / setting | Metric | AM-TEC | Matched baseline | Gain |
|---|---|---:|---:|---:|
| CALVIN ABC → D | Avg. Len. | 4.61 | 4.31 | +0.30 |
| CALVIN ABC → D | Five-task success | 84.2% | 79.5% | +4.7 pp |
| UniVTAC / vision only | Mean success | 45.5% | 38.5% | +7.0 pp |
| UniVTAC / vision and tactile | Mean success | 57.4% | 47.4% | +10.0 pp |
| Physical robot / vision only | Mean success | 37.5% | 25.0% | +12.5 pp |
| Physical robot / vision and tactile | Mean success | 62.5% | 37.5% | +25.0 pp |

Results are from Tables 1–2 and Figure 6. The baseline uses dense $\pi_{0.5}$ with matched inputs and direct token fusion when tactile sensing is included. CALVIN's 4.61 is a mean sequence length, not a percentage comparable with the other settings.

### Ablation Study

| CALVIN config | Relative activated FFN compute | Avg. Len. | Note |
|---|---:|---:|---|
| Dense baseline | 1.00× | 4.313 | One FFN for the full sequence |
| MoD-style FFN, no shared expert, $c=0.50$ | 0.50× | 3.922 | Only some tokens get FFN processing |
| Token Choice Top-2 | 2.00× | 4.368 | Each token gets two experts |
| Random-k | 1.25× | 4.389 | Matched architecture and budget, random selection |
| ECTR without TMSG | 1.25× | 4.540 | Learned ranking instead of random selection |
| ECTR with TMSG on the last 9 layers | 1.25× | 4.61 | Default full model |

Table 3 reports the routing controls. Table 1, Figure 5, and Appendix Table 4 describe the full model. Compute counts only activated FFN computation, not attention or routing overhead.

### Key Findings

- On CALVIN, at the same 1.25× activated FFN compute, learned ECTR raises Avg. Len. from Random-k's 4.389 to 4.540. TMSG raises it to 4.61; supervising only the last 3 layers gives 4.50 and supervising all 18 gives 4.45, so deeper temporal supervision is not necessarily better.
- The value of tactile sensing depends on the task. On the physical robot's Pick Screw task, direct fusion reduces success from 40.0% to 30.0%, while tactile AM-TEC reaches 65.0%. On Plug Socket, direct fusion already increases success from 5.0% to 35.0%; AM-TEC improves it again to 55.0% (Section 4.5, Figure 6).
- Conditional computation is not cheaper than the dense baseline. For single-sample CALVIN inference in Appendix B.6, compute rises from 3.41 to 4.06 TFLOPs per action chunk, latency from 254 ms to 267–279 ms, and peak GPU memory from 7.6 to 11.3 GB.

## Highlights & Insights

- Separating context retention from extra computation makes it possible to experiment with new sensors without pruning their information. A new sensor can still provide basic context even if few of its tokens win extra capacity.
- The compute-matched random control is more informative than a comparison with only a smaller dense baseline. It distinguishes the benefit of adding a second pathway from the benefit of learning which tokens should use it.
- The separation of within-stream soft supervision and cross-stream hard routing is reusable. For example, streams with different update rates could learn their own relative changes, leaving the downstream objective to determine how they compete for a common budget.

## Limitations & Future Work

- The evidence concerns sparse post-training from a dense checkpoint; the authors do not test pretraining from scratch. The experiments also do not isolate how fixed capacity adapts to changes in the number of sensors.
- Hard-to-predict changes need not matter for an action; static geometric constraints may be undervalued. Appendix visualizations can show where routing focuses, but they do not establish that the selected positions cause manipulation success.
- Physical trials cover one platform, four tasks, and 20 trials per task and configuration. Future work could test contact- or action-conditioned supervision across sensor configurations while reporting variation across seeds and end-to-end costs.

## Related Work & Insights

- **vs Mixture-of-Depths**: Mixture-of-Depths runs layer computations for a subset of tokens; AM-TEC keeps a full FFN pathway and selects tokens for extra work. The paper's control is a MoD-style FFN variant, not evidence about every Mixture-of-Depths implementation.
- **vs Tactile-VLA**: Direct fusion inserts tactile tokens into the sequence. AM-TEC retains that entry point and asks when tactile tokens should compete for extra capacity. This difference can be tested without replacing the tactile encoder.
- **vs DreamVLA**: DreamVLA predicts dynamic regions as part of learning; AM-TEC uses prediction error to guide routing rather than seeking a high-fidelity forecast. Temporal prediction can thus inform resource allocation without producing a new inference input.

## Rating

- Novelty: 4/5. Expert choice, a shared pathway, and temporal residual supervision are combined to address sensor adaptation in VLAs.
- Experimental Thoroughness: 4/5. Two simulation benchmarks, a physical robot, and a compute-matched control; physical scale and cross-seed evidence remain limited.
- Writing Quality: 4/5. The architecture and ablations reinforce each other, though the appendix is needed to distinguish activated FFN budget from inference cost.
- Value: 4/5. The paper offers a reusable way to allocate sensory computation for contact-rich manipulation.

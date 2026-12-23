---
title: >-
  [Paper Note] Harnessing MLLMs through Stateful Active Perception for 3D Fine-Grained Embodied Reasoning
description: >-
  [AAAI2027][VLM Reasoning][Active Perception] AffordHarness updates candidate beliefs from adaptively acquired views, reaching 29.33 mAP and 23.72 mIoU on SceneFun3D validation.
tags:
  - AAAI2027
  - VLM Reasoning
  - Active Perception
  - 3D Affordance
  - Working Memory
content_hash: b441fa20683613fc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/vlm_reasoning/harnessing_mllms_through_stateful_active_perception_for_3d_fine-grained_embodied/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/vlm_reasoning/harnessing_mllms_through_stateful_active_perception_for_3d_fine-grained_embodied/) for clean math rendering, diagrams, and cross-venue search.

# Harnessing MLLMs through Stateful Active Perception for 3D Fine-Grained Embodied Reasoning

**Conference**: AAAI2027  
**arXiv**: [2612.07823](https://arxiv.org/abs/2612.07823)  
**Area**: VLM Reasoning  
**Keywords**: multimodal reasoning, active perception, 3D affordance, working memory  
**Web**: [https://en.papernotes.org/AAAI2027/vlm_reasoning/harnessing_mllms_through_stateful_active_perception_for_3d_fine-grained_embodied/](https://en.papernotes.org/AAAI2027/vlm_reasoning/harnessing_mllms_through_stateful_active_perception_for_3d_fine-grained_embodied/)  

## TL;DR

AffordHarness lets a frozen multimodal large language model (MLLM) acquire new viewpoints around unresolved candidate parts and revise its judgments using accumulated views, reaching 29.33 mAP and 23.72 mIoU on SceneFun3D validation.

## Background & Motivation

“Open the cabinet door” sounds like an object recognition problem, but it requires distinguishing the door, its handle, and nearby drawers, then determining whether the relevant part translates or rotates. AffordBot generates 3D masks for candidate regions and asks the model to select an instruction-relevant global view from surrounding renderings. That view may reveal which cabinet is meant while giving the handle only a few pixels or causing two handles to overlap in projection. A longer chain of thought can reinterpret the available cues, but it cannot reveal an occluded region.

Simply moving closer can cause the opposite problem. A close-up of several handles may distinguish their shapes but hide which one sits below the picture frame or which drawer belongs to the nightstand on the right of the bed. The model needs a view that answers its current question and can still be interpreted in the context of earlier views. A fixed number of close-ups does not address this: easy queries may resolve after a glance, while for harder ones the second viewpoint should depend on what the first close-up ruled out.

**Core idea: Maintain candidate beliefs and view memory outside the frozen model so that unresolved candidates determine where and what to look at next, and the updated beliefs determine when to stop.**

## Method

### Overall Architecture

The inputs are a reconstructed scene point cloud and a natural-language instruction. As in AffordBot, the system starts with segmentation proposals and a selected global rendering. The harness uses self-validation to identify plausible rivals, active perception to render local viewpoints, view grounding to pick one, and belief update to rescore the candidates using the new and previous images together. After the loop terminates, it returns point-level masks with motion types and axes, rather than issuing control commands.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Proposals, global view, instruction"] --> A["Self-validation"]
    A -->|More evidence needed| B["Active perception"]
    B --> C["View grounding"]
    C --> D["Belief update"]
    D -->|Updated candidate state| A
    A -->|Sufficient evidence or budget exhausted| O["Masks, motion types, axes"]
```

### Key Designs

**1. Self-validation: Turn candidate rankings into an observation target**

A pretrained segmenter supplies a proposal pool. Each proposal has a point-level mask, a 3D bounding box, and an ID that persists across images. The MLLM chooses an instruction-relevant global view from the surrounding renderings and uses it to form the answer candidate set $C_q$. A separate, fixed task-relevant set $T_q$ preserves spatial references; it is not the final answer set. A neighboring part of the same cabinet, for example, can help retain context in a close-up without being a likely answer. Appendix B.3 first extracts the target object, part, spatial cue, and interaction intent from the instruction, then retains up to three distinct task-relevant proposals.

Appendix B.2 maps proposal IDs to single-token letter options fixed for the episode, applies softmax over the valid options' first-token logits, and maps the scores back to the original IDs. The global view initializes the belief, and each later round reuses the scoring interface. Rather than asking the model whether it feels certain, self-validation ranks proposals by descending belief and takes the shortest prefix that reaches a cumulative mass threshold (main text, Eqs. 2–3):

$$
K_t = \min\left\{K \in \{1,\ldots,|C_q|\}: \sum_{k=1}^{K} b_t(c_t^{(k)}) \ge \rho \right\}.
$$

Here $c_t^{(k)}$ is the proposal ranked $k$ at round $t$. The first $K_t$ proposals form the ambiguity set $A_t$, with a default of $\rho=0.85$. This set determines what to distinguish now; it does not permanently remove lower-ranked proposals from $C_q$. New images can change the ranking over the entire candidate set.

**2. Active perception: Aim at both competing parts and spatial references**

The system forms $F_t=T_q\cup A_t$, the union of the fixed task-relevant set and the current ambiguity set, and averages their 3D box centers to obtain the camera look-at point. This brings ambiguous parts closer without ignoring the object they belong to or the nearby reference elements. The ring radius in Appendix B.5 is the greater of a minimum radius and a scale factor times the longest edge of any individual proposal box. It is not the radius of a box enclosing the distances between all proposals.

By default, the system renders one image at each of six evenly spaced azimuths, with a small fixed camera lift and all cameras aimed at the look-at point. Changing viewpoint can alter occlusion and separate parts that were crowded together in projection, unlike enlarging a crop of the global view. The camera moves within a reconstructed scene: the MLLM does not regress camera poses, and the poses are not checked for physical robot reachability or collision.

**3. View grounding: Let the model identify missing evidence and geometry select the image**

Given the instruction, previous images, and candidate state, the MLLM only diagnoses whether the missing evidence concerns part inspection, relation verification, or candidate disambiguation; it does not pick the camera. The harness scores up to the four highest-ranked ambiguous proposals. For each proposal, the score considers the fraction in frame, the visible fraction after depth testing, the visible projected box area, and how centered the box is. The score is normalized against that proposal's best result across the views in the round (Appendix B.4, Eqs. S3–S5). This helps prevent large parts from dominating the comparison simply because they cover more pixels, but a high relative score does not guarantee a clear view of a proposal.

Let $Q_{\mathrm{mean}}$ be the mean normalized quality, $Q_{\mathrm{joint}}$ the minimum normalized quality across candidates, and $D$ the mean pairwise $1-\mathrm{IoU}_{2D}$ of visible projected boxes. With fewer than two candidates, $D=0$. Each round maximizes only the utility for the selected evidence type (Appendix, Eqs. S9–S11):

$$
\begin{aligned}
U_{\mathrm{part}} &= 0.75Q_{\mathrm{mean}} + 0.25Q_{\mathrm{joint}}, \\
U_{\mathrm{relation}} &= 0.55Q_{\mathrm{joint}} + 0.45D, \\
U_{\mathrm{disambiguation}} &= Q_{\mathrm{joint}}D.
\end{aligned}
$$

Part inspection emphasizes overall presentation quality. Relation verification prioritizes keeping parts jointly visible while also considering separation in projection. Candidate disambiguation uses a product to penalize views that hide one of the candidates or make their projections strongly overlap. The geometric utility measures whether an image can present the evidence, not whether a part matches the instruction.

**4. Belief update: Keep complementary views before deciding whether to continue**

Only the view selected by the geometric score is appended to working memory, in acquisition order. The model then rescores the candidates using the instruction, the global view, and all retained close-ups. This is not a Bayesian update that multiplies the old probabilities by observation likelihoods. It recomputes relative beliefs from the full visual context, so the global image can still establish object identity and an earlier close-up can remain useful even after the focus shifts.

The system can stop early once the updated ambiguity set contains one candidate and the leader is unchanged across consecutive rounds. Otherwise it continues up to the default limit of two active rounds. The final belief and memory determine the target proposals, and the same frozen model predicts motion using the target ID, supporting images, and 3D proposal information. The interaction prior in Appendix B.6 uses only the instruction and predicted affordance label. It replaces the full type–axis pair only when its confidence is at least 0.78, for example to check that opening a drawer corresponds to outward translation. The output uses discrete labels such as horizontal and vertical, with inward or outward orientation for translation, rather than fitting continuous hinge parameters.

### A Worked Example

The first trajectory in Figure 4 asks for the bottom drawer of the nightstand to the right of the bed. “To the right of the bed” needs scene context, whereas “bottom” requires distinguishing parts of the nightstand itself. The system keeps one close-up after the global view and then stops. The third trajectory, for the left closet door next to the radiator, acquires a second close-up. The figure shows the views retained as evidence, not all six renderings per round, and does not report the round-by-round candidate scores.

### Loss & Training

The harness introduces no training loss and does not update Qwen3.5-9B or Qwen3.5-27B. “Training-free” refers to the added harness, not the upstream proposal generator: Mask3D is initialized from ScanNet200 and has been fine-tuned for SceneFun3D affordance parts.

## Key Experimental Results

### Main Results

Appendix B.1 describes a 230-scene task subset of SceneFun3D: 200 scenes for training the upstream segmenter and 30 for validation, with 416 validation instructions. mAP averages AP across mask intersection-over-union (IoU) thresholds from 0.50 to 0.95. AP50 and AP25 use 0.50 and 0.25, respectively, and mIoU is point-level mean IoU. AP25+T also requires the correct motion type, and AP25+TD additionally requires the correct motion-axis direction.

| Method (Table 1) | Original RGB frames | mAP | mIoU | AP50 | AP25 | AP25+T | AP25+TD |
|---|---|---:|---:|---:|---:|---:|---:|
| AffordBot (published) | No | 15.5 | 14.0 | 20.0 | 23.3 | 18.3 | 10.8 |
| TASA (published) | Yes | 23.2 | 19.7 | 26.9 | 28.6 | — | — |
| AffordHarness (Qwen3.5-9B) | No | 27.60 | 21.79 | 33.65 | 36.54 | 36.06 | 31.01 |
| AffordHarness (Qwen3.5-27B) | No | 29.33 | 23.72 | 36.78 | 39.66 | 39.18 | 33.41 |

On SceneFun3D validation, AffordHarness with Qwen3.5-27B scores 29.33 mAP and 23.72 mIoU, exceeding TASA by 6.13 and 4.02 points, respectively. TASA does not report motion metrics, so those two columns cannot be compared directly. Appendix Table S3 also reruns AffordBot with matched backbones and predicted proposals: mAP rises from 20.46 to 27.60 at 9B and from 25.12 to 29.33 at 27B. The gains therefore are not simply a result of changing to a stronger backbone.

### Ablation Study

| Qwen3.5-9B configuration (Tables 2–4) | mAP | mIoU | What changes |
|---|---:|---:|---|
| Baseline | 20.46 | 16.82 | Global-view baseline |
| Baseline + active perception | 22.81 | 19.04 | Adds local observations, without the full harness |
| Without working memory | 19.47 | 16.94 | Does not retain the full observation history |
| Random view selection (without view grounding) | 22.67 | 18.42 | Renders local views but chooses one at random |
| MLLM view selection | 25.43 | 21.01 | Has the model compare local views instead of ranking by geometry |
| Global-view crop | 24.93 | 19.54 | Uses only existing pixels from the original viewpoint |
| Random proposal focus | 24.52 | 18.64 | Picks a focus without using the current ambiguity |
| Full AffordHarness | 27.60 | 21.79 | Uncertainty-guided focus and geometric selection |

These rows test different components, focus policies, and view-selection strategies; they are not successive module additions. Removing working memory puts mAP below baseline but leaves mIoU slightly above it, so the two metrics do not both fall below baseline.

### Key Findings

- Appendix Table S7 keeps the global view in both variants. Using the global view and current close-up yields 26.49 mAP, versus 27.60 with all close-ups. This separates the benefit of earlier close-ups from that of having global context at all.
- Appendix Table S4 fixes the proposals, images, and raw model motion outputs. Applying the interaction prior raises the 9B variant's AP25+TD from 8.17 to 31.01 without changing grounding scores. The final motion scores cannot be credited entirely to active viewpoint changes.
- The fixed two-round baseline in Figure 3 and Appendix Tables S8–S9 still updates its belief between rounds. The adaptive strategy gets 27.60 mAP and retains 2.64 views on average at termination, versus 26.44 and 3.00 for fixed acquisition. The 2.64 figure is not the rendering cost: the policies render 9.85 and 12.00 local candidates per query and pass 28.69 and 30.24 image inputs to the model across calls, respectively.
- With ground-truth proposals in Appendix Table S5, the 9B AffordHarness reaches 56.08 mAP versus 50.29 for AffordBot under the same conditions. The gain persists when mask quality errors are removed, but the 27.60 mAP with predicted proposals also shows how much upstream quality matters.

## Highlights & Insights

- Separating “what evidence is missing?” from “which view presents it?” gives each component a suitable task. The frozen model diagnoses ambiguity from instructions, while depth-buffer tests and projected boxes quantify small differences in visibility across views.
- Distinguish rendering, retention, and repeated model input when accounting for acquisition. Reporting only terminal memory length misses both discarded renderings and the cost of showing the same global image to the model multiple times.

## Limitations & Future Work

- The workflow cannot recover a target absent from the proposal pool or initial candidate set, and the stopping rule does not guarantee that a confident leader is correct. Future work could measure premature-stop errors separately and compare scores across viewpoints before deciding to stop.
- Results come from one reconstructed-scene benchmark, not online observation or manipulation on physical hardware. A robot deployment would need separate evaluations of pose reachability, movement time, changing occlusion, and continuous action execution; rendering rounds are not a proxy for physical cost.

## Related Work & Insights

- **vs AffordBot**: Both use proposal-based grounding and global-view initialization. AffordBot reasons from a fixed view; AffordHarness lets candidate state drive the next visual observation, trading extra rendering and model calls for better grounding.
- **vs TASA**: TASA improves segmentation through task-aware 2D guidance and geometric mask refinement. AffordHarness retains upstream proposals and primarily improves how they are observed, compared, and selected.

## Rating

- Novelty: 4/5. The contribution is a loop that links candidate belief, evidence diagnosis, and view selection with early stopping, rather than the idea of active perception itself.
- Experimental Thoroughness: 4/5. Matched-backbone, memory, motion-prior, and cost controls are informative, but evaluation uses one benchmark.
- Writing Quality: 4/5. The main text explains the loop, and the appendix clarifies scoring and budget accounting.
- Value: 4/5. The harness offers a way to improve reasoning in renderable 3D scenes without retraining the MLLM.

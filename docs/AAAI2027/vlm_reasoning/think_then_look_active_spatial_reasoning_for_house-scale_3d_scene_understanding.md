---
title: >-
  [Paper Note] Think, Then Look: Active Spatial Reasoning for House-Scale 3D Scene Understanding
description: >-
  [AAAI 2027][VLM Reasoning][Spatial Reasoning] SpatialReasoner gathers question-specific visual evidence from pre-built maps and reaches 64.9% accuracy on H2U3D.
tags:
  - AAAI 2027
  - VLM Reasoning
  - Spatial Reasoning
  - Visual Question Answering
  - Active Perception
content_hash: 061f631d0dc4dfa0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/vlm_reasoning/think_then_look_active_spatial_reasoning_for_house-scale_3d_scene_understanding/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/vlm_reasoning/think_then_look_active_spatial_reasoning_for_house-scale_3d_scene_understanding/) for clean math rendering, diagrams, and cross-venue search.

# Think, Then Look: Active Spatial Reasoning for House-Scale 3D Scene Understanding

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2512.03284](https://arxiv.org/abs/2512.03284)  
**Area**: VLM Reasoning  
**Keywords**: spatial reasoning, visual question answering, active perception, tool use, reinforcement learning  
**Web**: [https://en.papernotes.org/AAAI2027/vlm_reasoning/think_then_look_active_spatial_reasoning_for_house-scale_3d_scene_understanding/](https://en.papernotes.org/AAAI2027/vlm_reasoning/think_then_look_active_spatial_reasoning_for_house-scale_3d_scene_understanding/)  

## TL;DR

SpatialReasoner trains a vision-language model to gather visual evidence from a pre-built multi-floor 3D map as needed, using self-correction fine-tuning and spatial rewards to reach 64.9% four-choice accuracy on the H2U3D test set.

## Background & Motivation

Answering a question about an indoor detail in an entire house takes more than interpreting a single image. An overhead view can show room layout without revealing the color, material, or number of furnishings. Methods such as Video-3D-LLM add detail with pre-sampled views, but every question about a scene receives the same images. Sparse sampling can miss evidence the question needs; dense sampling can fill the context with irrelevant frames.

Embodied question answering also selects observations in response to a question, but often frames evidence gathering as sequential interaction from a current position. This paper studies a different premise: the multi-floor 3D map already exists, so the problem is how to read it, not how to build it or move through the physical environment. When a question depends on local evidence, starting with the overall layout and then inspecting that area makes more sense than allocating the same level of detail everywhere up front.

**Core Idea**: Before answering, the model decides what visual evidence is missing, retrieves a local observation with a virtual tool, and uses the returned image to decide whether to keep looking, look elsewhere, or answer.

## Method

### Overall Architecture

Active House-Scale Spatial Reasoning (AHSR) takes a pre-built 3D map, coarse bird’s-eye views (BEVs) of its floors, and a natural-language question with four choices. During training, H2U3D’s **hierarchical evidence annotation** supports **masked self-correction fine-tuning**; **spatial reward post-training** then improves the **interleaved map inspection** policy. At inference time, only the policy runs: it does not read reference annotations or compute training rewards, and it returns an answer choice.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training scenes and QA"] --> B["Hierarchical evidence<br/>annotation"]
    B --> C["Masked self-correction<br/>fine-tuning"]
    C --> D["Spatial reward<br/>post-training"]
    B -.->|Spatial references| D
    D -.->|Trained policy| E["Interleaved map inspection"]
    I["Test question and map"] --> E
    E -->|Append new observation| E
    E --> F["Answer choice"]
```

### Key Designs

**1. Hierarchical evidence annotation: retain each answer together with its visual evidence**

H2U3D does not start with a question and then search the whole house for supporting evidence. Habitat-Simulator first renders the BEVs of each floor. Gemini-3.1-Pro picks an area suitable for a question, examines a local overhead and a first-person view, and writes a four-choice question based on those observations. This ties the question to visible details and preserves the reference floor, region, and viewpoint, so training can distinguish what the model looked at from whether it answered correctly.

GPT-5.2 screens for answerability, ambiguity, and answer correctness. After deduplication and category filtering, the data are split by scene. Two annotators must independently accept each validation or test item; 6,977 out of 8,470 candidates (82.37%) were retained. The final dataset has 34,651 questions from 797 HM3D scenes, with 27,674 training, 3,605 validation, and 3,372 test questions. A scene has an average aggregate floor area of 250.8 square meters and an average of 1.73 floors, with a maximum of three. Within the training set, 5,626 manually checked, tool-interleaved chain-of-thought (CoT) traces describe how an observation informs the next decision. A reference trajectory is supervision, not the only valid way to gather the evidence.

**2. Masked self-correction fine-tuning: learn how to recover from an unhelpful view**

Successful demonstrations teach the tool interface but rarely show what to do when a returned image is uninformative. The paper augments 25% of successful traces by perturbing a zoom region, virtual camera position, or orientation and inserting the simulator’s actual response. In 70% of augmented cases, correction proceeds through two or three adjustments; in 30%, it abandons the current setup and selects another region or viewpoint. Both strategies eventually recover evidence for the original answer.

The erroneous operation and the environment observations remain in the input, but their tokens are masked from the prediction loss. Failure analysis, corrective calls, subsequent reasoning, and the answer still contribute to the loss. The model thus practices recovering from an error already present in context rather than imitating it. This also separates what the model is responsible for emitting from what the environment supplies: returned images are evidence to interpret, not targets to generate.

**3. Spatial reward post-training: separate correct answers, relevant views, and redundant views**

Reinforcement learning starts from the fine-tuned checkpoint. It samples a group of trajectories per question, executing each tool call in the simulator and feeding its image back before the next decision. The reward combines answer correctness, an adaptive exploration reward, a goal-directed spatial reward, and a repetition penalty. An answer-only reward can give a lucky guess the same score as a well-grounded answer. Spatial terms provide additional feedback about the relevance and redundancy of observations.

Let $c$ be the fraction of correct answers in a question’s rollout group and $N_u$ the total count of distinct zoom regions and rendered viewpoints. As group success rises, the adaptive exploration reward shifts smoothly from encouraging new evidence to penalizing exploration above a soft budget (Eq. 3):

$$
\lambda(c)=\min\!\left(1,\max\!\left(0,\frac{\tau_{\mathrm{high}}-c}{\tau_{\mathrm{high}}-\tau_{\mathrm{low}}}\right)\right),\qquad
R_{\mathrm{explore}}=\lambda(c)\alpha_e\min(N_u,N_{\max})-(1-\lambda(c))\alpha_p\max(0,N_u-N_{\mathrm{budget}}).
$$

Appendix Table 8 sets the low and high success thresholds to 0.5 and 0.8, the operation count at which the bonus is capped to 6, and the soft budget to 5. The soft budget is separate from the hard limit of 8 tool calls. Repetition is penalized separately: a zoom counts as a near-duplicate if its intersection over union (IoU) with an earlier region on the same floor is too high, and a rendering counts if both its position and circular angle differences are too small. The penalty grows quadratically with the repeat count. Low group success can therefore make extra views worthwhile without rewarding repeated inspection of nearly identical images.

The goal-directed spatial reward compares the last valid call of each tool type against the reference. Only matching floors earn credit. The score rises as the region, position, or orientation approaches the reference; orientation uses the shortest circular angular distance. A missing or invalid operation earns zero for its term. Gaussian decay gives nearby viewpoints partial credit, while scoring last valid operations leaves room for mid-trajectory recovery. The reward does not directly test whether an image contains decisive evidence: spatial proximity is a proxy available during training.

**4. Interleaved map inspection: let each observation inform the next decision**

At each step, SpatialReasoner uses the question, multi-floor BEVs, and interaction history to generate an intermediate reasoning segment and either call a tool or submit an answer. `zoom_in` returns an enlarged overhead view of a selected region on a floor. `render_view` returns a virtual first-person image using either the current zoomed region or the whole-floor coordinate frame when a floor is explicitly specified. A zoom does not supply a new viewing angle: the overhead layout narrows the scope, but side views and appearance details often require a first-person image.

The image returned by the tool enters the interaction context rather than being kept only as a log. The model can adjust its next operation accordingly, or answer and end the interaction. This differs from a model that receives fixed views in its prompt: subsequent inputs depend on both the question and what has already been observed. Floor and viewpoint choices serve question answering; the system does not need to deliver a 3D detection, reconstruction, or pose estimate.

### A Worked Example

The benchmark example in Figure 1 asks about the color of an item on the floor beside a bookshelf. The model uses the overall layout to select a candidate region and zooms in. The local overhead view narrows the search but cannot settle the color. The first rendering is unclear, so the model requests a different view. The second first-person image supports the answer “purple.”

The example uses one zoom and two renderings. Crucially, insufficient evidence in the first rendering triggers the second; the model does not receive three fixed images at the outset.

### Loss & Training

The backbone is Qwen3-VL-8B-Instruct. Supervised fine-tuning (SFT) uses 5,626 training questions with CoT, AdamW, a global batch size of 16, and a cosine learning-rate schedule with a peak of $10^{-6}$ over 3 epochs. Reinforcement learning (RL) uses the remaining 22,048 training questions, with 8 trajectories per question at a sampling temperature of 1.0 and up to 8 tool calls per trajectory.

Group Relative Policy Optimization (GRPO) standardizes trajectory rewards using the mean and standard deviation within each question’s group. It then uses a clipped objective with reference-policy KL regularization for 1 epoch at a learning rate of $10^{-6}$. The comparison is among candidate trajectories for the same question, not between raw rewards from questions of different difficulty.

## Key Experimental Results

### Main Results

Selected comparisons from Tables 1–2. Accuracy is given as a percentage and gains in percentage points. H2U3D overall accuracy is the proportion correct across test questions, not an unweighted mean of the six category scores. The H2U3D test set contains 3,372 questions from 79 scenes absent from training.

| Dataset | Metric | SpatialReasoner | Baseline | Gain |
|---|---|---:|---|---:|
| H2U3D | Overall accuracy | 64.9% | GPT-5.4 w/ Tool: 60.1% | +4.8 |
| H2U3D | Overall accuracy | 64.9% | Qwen3-VL-8B w/ Tool: 47.8% | +17.1 |
| H2U3D | Overall accuracy | 64.9% | Ross3D: 56.3% | +8.6 |
| MT-HM3D | Accuracy | 47.9% | MemoryEQA: 43.1% | +4.8 |
| HM-EQA | Accuracy | 66.8% | GraphEQA: 63.5% | +3.3 |

SpatialReasoner reaches 64.9% overall on H2U3D, 4.8 percentage points above GPT-5.4 with the same tools. The larger gap over direct prompting with the same backbone and tools suggests that access alone is not sufficient, although that comparison cannot disentangle training data from training objectives. The cross-benchmark setup supplies only the relevant floor’s BEV (Appendix E), so it does not establish cross-benchmark transfer of multi-floor selection.

### Ablation Study

Table 4 reports accuracy and average tool calls on the same H2U3D test set. Accuracy changes are relative to the full model.

| Config | Overall accuracy | Avg. tool calls | Accuracy change (pp) |
|---|---:|---:|---:|
| Full model | 64.9% | 3.79 | 0.0 |
| Without error injection | 57.1% | 2.01 | −7.8 |
| Without SFT; direct RL | 58.4% | 2.44 | −6.5 |
| Without adaptive exploration reward | 59.7% | 3.12 | −5.2 |
| SFT only | 56.5% | 1.97 | −8.4 |

### Key Findings

- Removing error injection lowers both accuracy and call count. This is consistent with self-correction training encouraging further evidence gathering, but Table 4 does not directly measure the success rate of corrections.
- From SFT only to the full model, accuracy increases by 8.4 percentage points and average calls rise from 1.97 to 3.79. Their increase together does not mean more calls improve every answer.
- The best overall result does not imply a lead in every category. On material questions, for example, Ross3D reaches 70.7% versus 65.4% for SpatialReasoner (Table 1).

## Highlights & Insights

- The extent of exploration and redundancy are worth measuring separately: two trajectories with the same number of calls can cover very different viewpoints. Constraining calls alone does not capture that difference.
- Self-correction fine-tuning retains actual unhelpful observations but masks the erroneous action from the prediction target. This teaches the model how to continue after inconclusive evidence rather than asking it to imitate a mistake.

## Limitations & Future Work

- The method assumes a usable pre-built map. The results do not establish robustness to incomplete maps, distorted images, or scene changes. The non-HM3D supplementary experiment in Table 3 covers just two reconstructed scenes and 60 questions, which is not sufficient to establish broad scene generalization.
- H2U3D questions are generated after gathering local evidence, so the experiment is better suited to locally verifiable details than to global questions that require combining evidence from multiple floors.
- Beyond accuracy and average calls, a matched comparison of end-to-end latency, visual-token counts, and accuracy at different hard budgets would test evidence-gathering efficiency more directly.

## Related Work & Insights

- **vs Ross3D**: The baseline receives fixed sampled frames for detail; SpatialReasoner chooses its next observation based on the question. Their different rankings on material questions and overall suggest that the benefit depends on the type of evidence needed.
- **vs ExploreEQA / MemoryEQA**: The embodied QA baselines build up observations through sequential interaction, while this paper separates virtual access to an existing map from physical interaction. This distinguishes their task assumptions; it does not show that map access replaces online mapping.

## Rating

- Novelty: 4/5 — frames multi-floor map access as a question-conditioned policy for acquiring evidence.
- Experimental Thoroughness: 4/5 — includes same-backbone tool comparisons and ablations, although cross-benchmark evaluation remains single-floor.
- Writing Quality: 4/5 — the task, training, and evaluation are clearly connected; the two tool coordinate frames are best understood with the appendix.
- Value: 4/5 — multi-floor questions and tool-interleaved trajectories support separate study of answer quality and evidence collection.

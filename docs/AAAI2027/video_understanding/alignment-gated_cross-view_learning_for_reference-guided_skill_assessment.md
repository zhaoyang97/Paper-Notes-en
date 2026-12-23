---
title: >-
  [Paper Note] Alignment-Gated Cross-View Learning for Reference-Guided Skill Assessment
description: >-
  Follow the Pro aligns egocentric learner videos to stages in an expert demonstration and uses alignment confidence to weight cross-view contrast, reaching 96.59% average ranking accuracy on EgoExoLearn with reference and gaze inputs.
tags:
  - AAAI 2027
  - Video Understanding
  - Action Quality Assessment
  - Egocentric Video
  - Stage Alignment
  - Cross-View Contrastive Learning
content_hash: d5cc300d80a24a0f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/video_understanding/alignment-gated_cross-view_learning_for_reference-guided_skill_assessment/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/video_understanding/alignment-gated_cross-view_learning_for_reference-guided_skill_assessment/) for clean math rendering, diagrams, and cross-venue search.

# Alignment-Gated Cross-View Learning for Reference-Guided Skill Assessment

**Conference**: AAAI 2027 (acceptance reported by the authors only; not independently verified)  
**arXiv**: [2612.03213](https://arxiv.org/abs/2612.03213)  
**Code**: [https://github.com/wd113846-ship-it/FollowThePro](https://github.com/wd113846-ship-it/FollowThePro)  
**Area**: Video Understanding  
**Keywords**: action quality assessment, egocentric video, stage alignment, cross-view contrastive learning  
**Web**: [https://en.papernotes.org/AAAI2027/video_understanding/alignment-gated_cross-view_learning_for_reference-guided_skill_assessment/](https://en.papernotes.org/AAAI2027/video_understanding/alignment-gated_cross-view_learning_for_reference-guided_skill_assessment/)  

## TL;DR

Follow the Pro (FtP) extracts latent stages from an exocentric expert demonstration, aligns egocentric learner videos to those stages, and weights cross-view contrastive learning by match confidence, reaching 96.59% average ranking accuracy on EgoExoLearn with both reference and gaze inputs.

## Background & Motivation

Skill at cracking an egg depends on details such as how a person taps the egg and separates the shell, not simply on whether the action can be recognized as egg cracking. Reference-guided skill assessment compares the learner with an expert demonstration, but an external camera typically records the expert while a wearable camera records the learner. Even when both videos are sampled to the same number of frames, differences in pace can put different stages at the same relative time. Directly fusing demonstration features can also turn a difference in framing into an apparent difference in quality.

The paper first groups pairs of egocentric videos by whether their predicted ranking was correct. After uniformly resampling a video of duration $T_v$ to $N$ frames, its effective sampling rate is $SR_v=N/T_v$. The absolute difference and ordered ratio of the two sampling rates serve as pacing proxies. The viewpoint proxies are axis-wise absolute differences between the smoothed, time-averaged camera centers in a gravity-aligned frame. Associations with correctness vary by action and axis. These proxies do not directly measure cross-view stage mismatch, and duration itself can carry skill information.

Temporal alignment alone does not remove camera differences. Yet enforcing view invariance without a reliable correspondence can push tapping the egg and separating the shell into the same representation. **Core Idea: estimate a soft correspondence from demonstration stages to candidate clips, then use the same posterior to decide what to compare at scoring time and how strongly to enforce cross-view consistency during training.**

## Method

### Overall Architecture

Reference-guided ranking takes one exocentric expert demonstration and two egocentric candidate videos. A frozen I3D backbone extracts clip features, followed by a trainable projection head. Soft Stage Correspondence (SSC) builds prototypes from the demonstration and pools each candidate into the same set of stages. A shared scoring head compares the two scalar scores. Alignment-Gated View Invariance (AGVI) constrains the representations during training; the contrastive branch is not run at inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    V["Expert demonstration and candidates"] --> F["Frozen I3D and projection"]
    F --> S["Soft Stage Correspondence"]
    S -->|Aligned features| H["Shared scoring head"]
    H --> Y["Ranking or quality probability"]
    S -.->|Training only: prototypes, aligned features, posterior| G["Alignment-Gated<br/>View Invariance"]
    G -.-> L["Training loss"]
    S -.->|Posterior regularization| L
    H -.->|Label supervision| L
```

### Key Designs

**1. Soft Stage Correspondence: use the demonstration as a common coordinate system**

The demonstration has no manually labeled stage boundaries. A small multilayer perceptron assigns soft membership weights over $K$ latent stages to each demonstration clip. For each stage, a normalized membership-weighted average of demonstration features gives its prototype. The prototypes come from the current demonstration, rather than a fixed bank shared across videos. Both candidates can thus share the same reference without sharing clip boundaries.

Cosine similarities between each prototype and each candidate clip form a $K\times T_v$ lattice. Temperature-scaled similarities are combined with a weak prior favoring similar relative stage and clip progress. The exact prior formula is not reconstructed because its typesetting is damaged in the text cache. Paths run from the first to the last node, either moving one clip forward within the current stage or advancing one stage at the current clip. Stages can have different durations, and adjacent stages can share a clip, but their order cannot be reversed.

Forward and backward recursions accumulate path weights reaching and leaving each node in log space. Combining the two involves removing the duplicated node weight and normalizing by the total path weight, which yields the marginal probability that a path visits the node. Renormalizing over clips for a fixed stage gives the row distribution $A[k,u]$: the weight stage $k$ takes from candidate clip $u$, not a hard segmentation that assigns each clip to exactly one stage.

When a boundary is ambiguous, multiple plausible clips can contribute according to the posterior instead of committing to a single best path. Lattice marginalization takes $O(KT_v)$ time per candidate, excluding similarity construction. The scoring head receives a sequence indexed by demonstration stages rather than comparing identical frame indices across raw videos. SSC uses the same stage posterior for both candidate feature aggregation and training-time cross-view confidence estimation.

**2. Alignment-Gated View Invariance: give reliable matches more weight during training**

AGVI contrasts features at two levels. At the video level it averages demonstration prototypes and aligned candidate features over stages, then applies symmetric InfoNCE. This compares descriptors pooled in stage space, not global averages of raw clips. In-batch video negatives must differ in both demonstration and action identity, so different-quality executions of the same action are not directly treated as global negatives.

At the stage level, a demonstration prototype and its aligned candidate feature form a positive pair; swapping anchor and positive yields the symmetric term. Other stages can serve as negatives, and stage negatives from other videos follow the video-level mask. Each stage loss is weighted continuously by posterior concentration rather than split into hard trusted and untrusted groups:

$$
\rho_k=1-\frac{H(A[k,\cdot])}{\log T_v}.
$$

Here $H$ is Shannon entropy with numerical stabilization, and larger $\rho_k$ means a more concentrated posterior. It measures concentration directly, not alignment correctness calibrated against ground truth. The posterior is detached when computing the weight so that the contrastive loss cannot reduce the objective simply by changing its own weight. Gradients still reach the posterior through feature aggregation. The gate controls only the stage-level training signal; scoring still uses long stages with diffuse posteriors.

### A Worked Example

Consider egg cracking. Suppose one demonstration prototype corresponds to tapping the egg and another to separating the shell; this illustrates the mechanism, not a human annotation of the learned stages. If two learners tap at different times, SSC can still pool their respective tapping clips rather than comparing the same point on a normalized timeline. If the shell-separation match is more diffuse, it receives less stage-level contrastive weight, but its pooled features are still available to the scoring head.

Figure 8(a) does not show the stage posteriors for this sample and cannot validate that interpretation. What it does show is the ranking: FtP assigns preference probabilities of 0.729 and 0.271 to the first and second candidates and correctly chooses the first. RAAN assigns 0.183 and 0.817 and reverses the preference.

### Loss & Training

Training jointly updates the projection, stage discovery, and shared scoring heads while freezing the video backbone. When gaze features are available, they are concatenated with clip features before projection. A pairwise logistic loss encourages a higher score for the correct candidate. The total loss adds alignment-gated contrast and weak negative-entropy regularization. Minimizing negative entropy smooths the posterior and discourages widespread saturation of the confidence weights; it does not replace the ordering constraint or ranking supervision.

The experiments use $K=8$, an SSC temperature of 0.20, an order prior weight of 0.5, a negative-entropy coefficient of $10^{-3}$, and an AGVI coefficient of 1.0. Training uses AdamW for 50 epochs on one RTX 4090, with initial learning rate $10^{-3}$, weight decay of 0.05, batch size 48, and cosine decay after 5 warm-up epochs.

Without an exocentric reference, the external demonstration is excluded at both training and test time, and the two egocentric candidates are aligned to each other. In EgoExo-Fitness, a sample comprises one demonstration and one learner execution. The head predicts a quality probability, trained with binary cross-entropy instead of ranking loss and thresholded at 0.5; both auxiliary objectives are retained.

## Key Experimental Results

### Main Results

EgoExoLearn measures the fraction of pairwise preferences predicted correctly (averaged over four actions in Table 1). EgoExo-Fitness measures classification accuracy on quality labels. The comparisons below match the dataset, reference, and gaze settings and use the precision of Tables 1 and 2.

| Dataset and inputs | Metric | FtP | Strongest listed baseline under matched inputs | Gain (percentage points) |
|---|---|---:|---|---:|
| EgoExoLearn, no reference or gaze | Average ranking accuracy | 94.89% | RAAN 79.65% | +15.24 |
| EgoExoLearn, reference without gaze | Average ranking accuracy | 95.41% | UIL-AQA 81.29% | +14.12 |
| EgoExoLearn, reference and gaze | Average ranking accuracy | 96.59% | UIL-AQA 83.14% | +13.45 |
| EgoExo-Fitness, reference | Quality classification accuracy | 92.60% | PHI 89.87% | +2.73 |

With both exocentric reference and gaze on EgoExoLearn, FtP reaches 96.59% average ranking accuracy versus 83.14% for UIL-AQA, the strongest listed baseline with the same inputs. That is a gain of 13.45 percentage points, or 16.18% relative; the EgoExo-Fitness gain is 2.73 points, or 3.04% relative. With VideoMAE-V2 features under the same training budget, FtP and UIL-AQA achieve 85.05% and 83.16% average ranking accuracy, respectively (Table S6). The advantage persists but is smaller.

### Ablation Study

The reference and gaze inputs are held fixed on EgoExoLearn (Tables 4 and S7).

| Config | Average ranking accuracy | Difference from full model (percentage points) |
|---|---:|---:|
| Full model | 96.59% | 0.00 |
| Without SSC | 93.62% | -2.97 |
| Without AGVI | 94.55% | -2.04 |
| Both AGVI terms retained, all stage weights set to 1 | 94.78% | -1.81 |
| Without negative-entropy regularization | 96.22% | -0.37 |

### Key Findings

- Under fixed inputs, removing SSC gives the largest drop in the table. The uniform-weight ablation isolates the gate: it keeps the stage-matched positives and video-level loss, so it is not merely a comparison with and without contrastive learning.
- Figure 6 compares 4, 8, 12, and 16 stages, with average accuracy peaking at 8. This describes the tested actions, not the natural step count of every procedure. The Soft-DTW comparison both replaces SSC and removes AGVI, so it does not isolate the effect of the alignment algorithm.
- On video pairs with predictions from both models, for Peeling, absolute Cliff’s $\delta$ drops from 0.313 to 0.143 for the pacing ratio and from 0.235 to 0.173 for the camera offset on the $x$ axis (Table S3). Here $\delta$ is the probability that a randomly selected incorrect pair has a larger proxy value than a correct pair minus the probability that it has a smaller value. The magnitude measures rank separation between groups. Both Peeling associations remain significant in the reported tests.
- In the Stir-fry example in Figure 8(c), both FtP and RAAN prefer the second candidate. Motion blur and occlusion hide details needed for the judgment. Higher accuracy does not mean the model can recover evidence that was never visible.

## Highlights & Insights

- The same soft correspondence acts as a pooling operator before scoring and a reliability proxy for training. Uncertain positives can receive a weaker invariance constraint without dropping their stages at inference.
- The training and inference boundary is explicit: AGVI adds no inference work, but SSC still runs the forward and backward passes. Latencies in Tables 2 and 3 cover only the feature-level assessment network, not feature extraction by the frozen backbone; they are not end-to-end video latencies.
- Rather than giving all cross-camera matches equal weight, other methods could retain multiple soft matches and use confidence only to control an auxiliary training objective. Multi-view instructional videos with a shared coarse step order would be a suitable first test.

## Limitations & Future Work

- Ordered lattice paths must cover both endpoints and advance through every stage. Missing or reordered steps and unrelated introductions can be forced into inappropriate matches; the experiments do not establish reliable scoring under these changes. An explicit unmatched option could be tested separately on omissions, reorderings, and unrelated prefixes.
- The authors note the reliance on pre-extracted features and a single demonstration. Multiple experts could reveal valid variation within the same stage. It would also be useful to test whether entropy-based gating systematically underweights long stages.
- The bias diagnostics compare proxy associations on egocentric video pairs without correcting the significance tests for multiple comparisons. Even with identical pair identities, the correctness groups change with the model. The diagnostics neither establish causality nor replace direct evaluation against cross-view stage ground truth.

## Related Work & Insights

- **vs Soft-DTW**: Soft-DTW softly aligns two clip sequences. FtP first transforms the expert demonstration into latent stage anchors and then uses the stage posterior for both scoring and training-time gating. Its scope is correspondingly explicit: the two executions should broadly follow the same stage order.
- **vs RAAN + TL**: This baseline family uses reference-guided ranking and gaze cues, while FtP explicitly estimates how each candidate corresponds to the expert stages. The difference is not simply whether an expert video is available, but how it enters comparison and training.

## Rating

- Novelty: 4/5. The stage posterior serves both feature aggregation and contrastive gating, rather than alignment or global invariance alone.
- Experimental Thoroughness: 4/5. Two benchmarks, matched inputs, and a uniform-weight ablation are useful, but stage ground truth and targeted missing-step and reordering tests are absent.
- Writing Quality: 4/5. The recursions, gate, and inference boundary are clearly explained; interpreting the proxies still requires the appendix.
- Value: 4/5. The approach gives a concrete way to compare execution quality across views, subject to the stage-order assumption and visibility of the relevant evidence.

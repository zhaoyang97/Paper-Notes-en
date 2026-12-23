---
title: >-
  [Paper Note] In4Graph: Incremental Global-Temporal 4D Scene Graph Generation for Dynamic Human Environments
description: >-
  [AAAI 2027][3D Vision][4D Scene Graphs] In4Graph exchanges features between its scene-state and event branches, improving scan-level recall for both on Virtual4DSG.
tags:
  - AAAI 2027
  - 3D Vision
  - 4D scene graphs
  - Human–object interaction
  - Streaming inference
content_hash: 6e27af275ccbb706
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/3d_understanding/in4graph_incremental_global-temporal_4d_scene_graph_generation_for_dynamic_human/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/3d_understanding/in4graph_incremental_global-temporal_4d_scene_graph_generation_for_dynamic_human/) for clean math rendering, diagrams, and cross-venue search.

# In4Graph: Incremental Global-Temporal 4D Scene Graph Generation for Dynamic Human Environments

**Conference**: AAAI 2027 (acceptance reported in the author version; not independently verified)  
**arXiv**: [2612.04994](https://arxiv.org/abs/2612.04994)  
**Area**: 3D Representation & Scene Understanding  
**Keywords**: 4D scene graphs, 3D relation understanding, human–object interaction, streaming inference  
**Web**: [https://en.papernotes.org/AAAI2027/3d_understanding/in4graph_incremental_global-temporal_4d_scene_graph_generation_for_dynamic_human/](https://en.papernotes.org/AAAI2027/3d_understanding/in4graph_incremental_global-temporal_4d_scene_graph_generation_for_dynamic_human/)  

## TL;DR

In4Graph updates a global scene state and predicts frame-wise human–object events from a stream of 3D observations, using bidirectional feature exchange to improve global scan-level R@100 and temporal scan-level R@10 on Virtual4DSG by 4.9 and 17.3 percentage points over the respective strongest fully comparable baselines.

## Background & Motivation

When someone lifts a cup from a table, a scene graph should answer two distinct questions: is the cup still on the table, and when did the person grab it? Incremental methods such as SceneGraphFusion and MonoSSG maintain objects and relations in a common spatial reference frame, but accumulating old observations can leave outdated edges with high scores. Temporal scene graphs represent brief actions, but they typically do not maintain a separate global state graph that updates as new observations arrive.

The challenge goes beyond predicting two labels. A spatial relation can remain valid when an object briefly leaves view, whereas a brief interaction can be drowned out by long stretches of inactivity. Conversely, a single movement can invalidate a long history of scores. The two relation types need different candidates, supervision, and aggregation rules, but need not learn the same object context twice. In Virtual4DSG, 938/1,026 events (91.4%) share their endpoint pair with the final-state graph; what they share is an object pair, not the meaning or duration of its predicate.

**Core Idea: Use persistent object IDs to share evidence between the global state graph and the temporal event graph, while keeping their candidate edges, predicates, and score updates separate.**

## Method

### Overall Architecture

The model predicts two outputs from streaming 3D observations: an incrementally updated global scene graph with object classes and relations, and human–object predicates with frame-wise activity masks. Persistent Neighbor Cache builds the global and temporal candidate graphs; Asymmetric Feature Exchange sends scene context into temporal reasoning and returns the latest refined object state to global nodes. Separate Branch Readouts score candidate pairs and predicates, then aggregate scores differently for persistent states and brief events. The diagram shows inference data flow only; training supervision is described below.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Streaming 3D observations"] --> B["Persistent Neighbor Cache"]
    B --> C["Asymmetric Feature Exchange"]
    S["Visible skeleton history"] --> C
    C --> D["Separate Branch Readouts"]
    D --> E["Global state graph"]
    D --> F["Frame-wise event masks"]
```

### Key Designs

**1. Persistent Neighbor Cache: Keep previously seen objects eligible as endpoints**

The system reuses MonoSSG's association and keyframe machinery and retains dynamic frames. The controlled experiments use simulator instance IDs for cross-frame correspondence. When an object is visible, the system builds and expands an axis-aligned bounding box from its 3D points, then updates the box and descriptor under its object ID. When it is absent, the system retains the last observation rather than inferring new geometry. Overlap between two expanded current or cached boxes makes them candidate neighbors. Overlap determines which relations to consider; it does not establish a semantic predicate and cannot recover endpoint pairs that never come close enough.

The global graph treats all currently visible objects as anchors, adds their one-hop cached neighbors, and takes the directed overlap pairs within that node set. The temporal graph uses only currently visible moving nodes as anchors, also adds their one-hop neighbors, and keeps directed human–object pairs with a human subject and at least one moving anchor. The temporal branch skips frames with no moving anchors. The motion flag states only whether the object is moving, not the event class or interval. The human identity used to build temporal candidates is withheld from the object classifier, which still predicts over the full object vocabulary.

**2. Asymmetric Feature Exchange: Share node and edge context at different stages**

The global branch first applies spatial message passing with feature-wise neighbor attention over its candidates. Before temporal spatial message passing, each non-human temporal node with a matching object ID receives a projected residual from its global node; the human node instead receives motion cues from a visibility-masked 3D skeleton. Adapted from CoS-TR, the skeleton encoder removes sequence-level pooling and reads only the current and past skeleton window. After temporal spatial message passing but before causal temporal convolution, each matching temporal edge receives a projected residual from the corresponding global edge. Early node injection lets global context influence reasoning within a frame; later edge injection conditions how the pair representation evolves across frames.

In the reverse direction, the model projects each non-human object's latest available refined temporal feature and adds it to the matching global node. Nodes without temporal state remain unchanged, as do the human node and the global edges. Object classification and global predicate classification use updated endpoints, with the latter retaining the original global edge. Global pair scoring uses the features before feedback, keeping event evidence from directly becoming a proposal score. The three cross-branch residuals have separate learnable scalars, all initialized to 1.0. Bidirectional exchange means two transfers in one forward pass, not an iterative loop within a frame.

**3. Separate Branch Readouts: Distinguish candidate ranking from predicate classification**

Each branch uses a binary PairHead to score geometric candidates, then a RelHead to classify predicates for the top $N$ directed pairs. The two scores are not multiplied. The global PairHead consumes the original edge and both endpoints, while independent sigmoids allow multiple global predicates for one pair. On the temporal side, the model concatenates the projected endpoint combination, human context, and edge features, along with the element-wise product and difference of the endpoint combination and human context. A gated residual controls how much human context enters; another residual makes an unconstrained correction. Causal TemporalMP convolves each candidate pair's feature history, producing refined features for pair scoring and temporal predicate classification.

Global pair scores and predicate probabilities both use a running mean of valid observations. A pair's first score, or a score when either endpoint moves, replaces the old mean and resets its count to 1. Skipped frames do not update the mean. Older evidence remains useful for stationary endpoints without carrying their pre-movement state into the post-movement average. Temporal scan-level pair scoring instead uses a running maximum so that long inactive periods do not dilute short events.

The temporal predicate head applies softmax over all event classes and `none`. A class updates its scan-level maximum only at frames where it wins against all other classes, including `none`. The frame-wise readout separately selects the top $N$ pairs using current-frame pair scores and records the softmax winner in the activity masks. Unselected pairs are inactive. Scan-level ranking can therefore retain a single high-confidence occurrence, but the peak cannot substitute for interval evidence, and no separate head regresses event boundaries.

### A Worked Example

Consider a cup on a table that someone subsequently picks up. This illustrates the pipeline rather than an experimental case. The geometric neighborhood puts the cup–table pair into global predicate prediction for a relation such as “cup on table.” If the cup is temporarily occluded but still enters the candidate graph through a visible anchor, its last observation can supply context. When the person starts moving near the cup, a moving anchor brings the human–cup pair into the temporal graph. The skeleton history and the cup's global features supply different evidence for `grab`.

If the cup moves and receives a new valid global score, the global branch discards the old running means for the relevant pairs rather than allowing the former tabletop state to dominate the update. The temporal branch retains a confident `grab` peak for scan ranking, but records activity only in frames where the pair is selected and `grab` wins. Thus, the event remains available as history even if the final graph no longer supports “cup on table.”

### Loss & Training

Training pairs a randomly edge-dropped full-scene subgraph with frame-wise temporal graphs. It encodes the global graph, refines the temporal graph, and updates the global object nodes in one pass followed by joint back-propagation. Training retains every ground-truth positive geometric pair and samples negatives up to each branch budget. Object classification, temporal predicates, and the training-only skeleton auxiliary head use cross-entropy; global predicates and both PairHeads use binary cross-entropy. The auxiliary skeleton head predicts the person's active predicate or `none` on each frame without feeding its logits back into the graph. The cross-branch feature transfers themselves do not stop gradients.

A soft temporal intersection-over-union loss supervises the ground-truth predicate probability for a given pair. With $p_t$ the predicted probability for that predicate and $m_t$ its binary ground-truth activity mask, Equation (18) is:

$$
\mathcal{L}_{\mathrm{span}} = 1 - \frac{\sum_t p_t m_t}{\sum_t m_t + \sum_t p_t(1-m_t) + \epsilon}.
$$

This rewards probability inside the ground-truth interval and penalizes responses outside it. A full-scene training graph can contain objects that appear after the observation prefix, even though future temporal features and labels are not used. The causality claim therefore applies to streaming inference, not strictly prefix-aligned training.

## Key Experimental Results

### Main Results

Derived from VirtualHome, Virtual4DSG contains 47 household scenes, 527 RGB-D sequences averaging 257 frames, 188 object classes, 8 global predicates, 9 temporal predicates, and 1,026 event intervals. The train, validation, and test splits are scene-disjoint and approximately 65%/15%/20%. All methods share simulator-provided instance regions and cross-frame IDs. In4Graph also uses binary motion flags, visibility-masked skeletons, and human identity for temporal candidate construction. The comparison measures relation reasoning under controlled inputs, not end-to-end perception.

The candidate-pair budgets are fixed at 512 global pairs and 32 temporal pairs. GP and TP are the recall of ground-truth endpoint pairs within those budgets. R@K measures recall of ground-truth triplets in the top $K$ predictions; mR@K averages recall across predicate classes. A match requires endpoint identities, predicted object classes, and predicate to agree. Temporal triplets also require a binary-mask temporal intersection over union of $\mathrm{tIoU} > 0.5$. Previously observed endpoints need not be visible together at the current frame.

| Dataset | Metric (scan level) | Ours | Strongest fully comparable baseline | Gain (percentage points) |
|---|---|---:|---|---:|
| Virtual4DSG | Global R@100 | 20.4% | MonoSSG 15.5% | +4.9 |
| Virtual4DSG | Global R@200 | 24.7% | PSG4DFormer 21.1% | +3.6 |
| Virtual4DSG | Global mR@100 | 27.0% | MonoSSG 32.7% | -5.7 |
| Virtual4DSG | Temporal R@10 | 34.1% | PSG4DFormer 16.8% | +17.3 |
| Virtual4DSG | Temporal mR@10 | 29.1% | PSG4DFormer 9.1% | +20.0 |

### Ablation Study

| Config | Temporal graph node classification accuracy | Global R/mR@100 | Temporal R/mR@10 |
|---|---:|---:|---:|
| No exchange | 75.4% | 17.9 / 25.3 | 30.4 / 24.6 |
| Global to temporal only | 73.2% | 17.0 / 24.0 | 27.6 / 22.0 |
| Temporal to global only | 77.8% | 18.7 / 29.7 | 33.6 / 26.7 |
| Bidirectional exchange without skeleton injection | 80.4% | 19.6 / 28.7 | 36.9 / 31.4 |
| Full model | 81.3% | 20.4 / 27.0 | 34.1 / 29.1 |

Recall values are percentages. The skeleton stream stays fixed when comparing exchange directions; the variant without skeleton injection removes only that injection from the bidirectional model. Bidirectional exchange improves both scan-level R metrics over no exchange, but global-to-temporal transfer alone lowers every metric shown. Removing skeleton injection lowers global R while improving temporal R and mR, so the skeleton stream cannot explain the full model's gains.

### Key Findings

- The main evaluation on Virtual4DSG measures relation triplets with object classes: In4Graph achieves 20.4% global scan-level R@100 and 34.1% temporal scan-level R@10. PSG4DFormer has higher GP (72.5% versus 57.0%) but lower global R@200, so finding the right endpoints is only the first step.
- Of 107 test sequences, 64 are full-observation and 43 are limited-observation. The latter means that the target object is at least 90% occluded for at least one third of the annotated event interval. On the limited subset, temporal R/mR@10 reaches 23.2/25.9 versus 8.1/5.6 for PSG4DFormer, but In4Graph loses 20.3 points of R from full to limited observation, more than the baseline's 16.2. This shows higher absolute performance under occlusion, not a smaller decline on every metric or an isolated benefit from caching.
- MACL trains on only the first 32 frames under its released implementation; the paper reports it as a diagnostic rather than a strongest fully comparable baseline. The available cache contains the main paper but not its supplement, so this note does not assess native-task comparisons, qualitative failures, or additional implementation details reported there.

## Highlights & Insights

- The cache stores the latest observation, while the readout accumulates relation scores. Resetting the scores on movement lets the model retain identity and geometric cues without keeping relation evidence that has gone stale.
- Ranking events across a scan is different from localizing them frame by frame. Max pooling retains evidence for brief events; mask intersection over union tests duration. Together they are more informative about when an event occurred than scan recall alone.

## Limitations & Future Work

- Global supervision covers only the final state, so the main results cannot establish that intermediate states are correct. Evaluating several annotated prefixes would test updates around movement more directly than evaluating only the final state.
- The simulator provides segmentation, identity, motion flags, and masked skeletons, and occlusion evaluation requires previously observed endpoints. Identity mismatches in real RGB-D streams could corrupt a cache history, while false motion alarms could reset valid global scores. Learned perception and prefix-aligned training could help isolate these effects.
- Candidate graphs depend on box overlap and motion anchors. Long-range relations and events without conspicuous object motion may be rejected before predicate classification. The single softmax is also untested when several predicates are simultaneously valid for one endpoint pair.

## Related Work & Insights

- **vs SceneGraphFusion / MonoSSG**: In4Graph reuses components such as spatial message passing, object association, and keyframes, but supervises final state and temporal events separately and exchanges object evidence between the branches. It does not aim to improve 3D reconstruction accuracy.
- **vs PSG4DFormer**: PSG4DFormer starts from a temporal panoptic scene graph, whereas In4Graph explicitly maintains a separate global state. Baseline supervision and outputs were adapted for a common evaluation, so these results establish comparisons under the Virtual4DSG protocol, not a universal ranking on native tasks.

## Rating

- Novelty: 4/5. The main contribution is to read out two semantic graphs separately and exchange object evidence within one streaming model.
- Experimental Thoroughness: 3/5. Main comparisons, the occlusion split, and ablations are clear, but the results use one simulated benchmark with controlled auxiliary inputs.
- Writing Quality: 4/5. The paper distinguishes training from inference and pair scores from relation scores, and discusses metrics that do not improve.
- Value: 4/5. A useful design for studying dynamic 3D semantic memory, with real-world applicability still to be tested.

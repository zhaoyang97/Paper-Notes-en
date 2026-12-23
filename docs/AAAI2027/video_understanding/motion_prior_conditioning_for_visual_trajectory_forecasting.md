---
title: >-
  [Paper Note] Motion Prior Conditioning for Visual Trajectory Forecasting
description: >-
  Motion Prior Conditioning uses location-specific feature modulation to reduce Best-5 sparse trajectory error on three video benchmarks against a matched baseline.
tags:
  - AAAI 2027
  - Autonomous Driving
  - Video Understanding
  - Sparse Trajectory Forecasting
  - Motion Prior
content_hash: 77b59ac839c418eb
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/video_understanding/motion_prior_conditioning_for_visual_trajectory_forecasting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/video_understanding/motion_prior_conditioning_for_visual_trajectory_forecasting/) for clean math rendering, diagrams, and cross-venue search.

# Motion Prior Conditioning for Visual Trajectory Forecasting

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.11311](https://arxiv.org/abs/2612.11311)  
**Code**: [https://github.com/Zhang-vu/MPC-forecasting](https://github.com/Zhang-vu/MPC-forecasting)  
**Area**: Video Understanding  
**Keywords**: video understanding, sparse trajectory forecasting, motion prior, feature modulation, flow matching  
**Web**: [https://en.papernotes.org/AAAI2027/video_understanding/motion_prior_conditioning_for_visual_trajectory_forecasting/](https://en.papernotes.org/AAAI2027/video_understanding/motion_prior_conditioning_for_visual_trajectory_forecasting/)  

## TL;DR

MPC estimates a spatial prior from the initial image and available point motion, reads it at each point's location to modulate features at every step, and lowers Best-5 trajectory error on three video benchmarks against a baseline with the same data and backbone.

## Background & Motivation

Predicting what happens next in a video does not always require generating the entire clip. When the question is how objects move or come into contact, the future positions of a few query points can describe much of the scene's evolution. Myriad formulates this as autoregressive sparse point trajectory generation: the image provides scene context, while available point motion supplies evidence for the next displacement.

Neither appearance nor point motion directly tells the model which local evidence matters for a given query. Point locations change, and the spatial support of the available evidence changes with them. A forecaster trained only on trajectory error must learn both how to select evidence and how to predict displacement from limited data. Treating the prior itself as a displacement would instead conflate where evidence is useful with where a point will move next.

**Core Idea: Estimate where motion evidence is relevant, then let each trajectory read that prior at its current location to change its feature representation rather than directly changing its displacement.**

## Method

### Overall Architecture

At inference time, the inputs are the initial frame, initial query points, and a given first displacement. The outputs are multiple plausible futures, each containing an image-plane coordinate sequence for every query point. The initial frame is encoded once. Each step applies a spatial motion prior, pointwise dual-stream modulation, and stochastic displacement prediction before feeding the updated point state into the next step.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial-frame features"] --> B["Spatial Motion Prior"]
    S["Available point state"] --> B
    B --> C["Pointwise Dual-Stream<br/>Modulation"]
    A --> C
    C --> D["Stochastic Displacement<br/>Prediction"]
    A --> D
    D --> E["Update locations and displacements"]
    E -->|Next step| S
    E --> F["Future point trajectories"]
    G["Adjacent-frame grayscale difference"] -.->|Training supervision only| B
```

### Key Designs

**1. Spatial Motion Prior: Spread sparse motion onto the image feature grid**

Available displacements occur at too few points to fuse directly with a dense image grid. MPC uses Gaussian splatting centered at each point and multiplies the weight by the clipped ratio of displacement norm to a motion scale. Nearly static points contribute little, while the weight saturates at that scale. Each grid cell records the clipped sum of weights, local weighted means of horizontal and vertical displacement, and a local weighted mean of displacement magnitudes, plus two normalized coordinate channels. Opposing directions can cancel in the mean vector even when the mean magnitude still indicates activity nearby.

The six channels share a grid with the initial frame's DINOv3 features. The streams are projected separately and added, then a lightweight spatial head produces logits. A sigmoid converts them to a motion-relevance map. The image features stay fixed, but the motion grid is recomputed each step, so the prior is not a fixed saliency map. The cached appendix describes the rasterizer input scope differently in two places: Algorithm 2 lists current positions and latest displacements, while the methodological clarification describes rasterizing all available historical positions and their preceding displacements. Both describe a currently available motion state, not future frames.

**2. Pointwise Dual-Stream Modulation: Change features after forming the queries**

At each query's current predicted location, MPC bilinearly samples the prior logits and then applies a sigmoid to obtain a scalar. It does not apply the sigmoid to the grid before interpolation. It reads the same initial-frame feature map at the point's current and initial locations and concatenates the results, preserving both evolving spatial context and a stable appearance reference. The motion stream embeds known displacements; an unknown next displacement is represented by a learned query embedding instead.

The two streams use separate Vector FiLM transformations. The same scalar generates channel-wise scale increments and offsets independently for the visual and motion streams. For either stream, with features $z$ and point relevance $c$, the modulation is:

$$
\tilde z = (1 + \gamma(c)) \odot z + \beta(c).
$$

Zero increments and offsets leave the features unchanged, rather than uniformly scaling every channel by a single scalar gate. MPC concatenates the two modulated feature vectors with the trajectory identity embedding and projects them into a point token. The relevance score changes how the evidence is represented; it does not weight the output displacement directly or set its direction.

**3. Stochastic Displacement Prediction: Use the sampled state for the next step**

A causal Transformer processes global initial-frame tokens, point tokens from the available trajectory history, and current query tokens. The query hidden states condition a rectified-flow displacement head. At inference, integrating from Gaussian noise along flow time from $1$ to $0$ yields the next two-dimensional displacement. Different noise draws can produce different futures. Adding the displacement to the current position updates the state used to estimate the next prior and changes where each point reads relevance from that prior.

### A Worked Example

Consider a query point near an object on a table (an illustration, not a reported experiment). The given first displacement updates its location. Available motion from nearby points is splatted and combined with local appearance in the initial frame to estimate the prior. The query reads relevance at its new location and uses that score to modulate both the initial-frame features and the embedding that queries the next displacement. If a sample moves the point rightward, the next round both reads the prior farther to the right and rebuilds it with the updated motion state. If the step was wrong, both inputs may be affected. The model still does not see the object in the next frame.

### Loss & Training

Training uses teacher forcing and a causal attention mask; inference feeds back the model's own predictions. Rectified flow uses a linear path between the ground-truth displacement and Gaussian noise and regresses the velocity from the former to the latter. The auxiliary target is the absolute grayscale difference between adjacent training frames, normalized by the maximum difference in that pair and resized to the prior grid. The prior loss regresses with mean squared error at nonzero target locations; Table 6 in the appendix sets the extra weighting by change magnitude to $\alpha=0$. The full model's training loss is:

$$
\mathcal L = \mathcal L_{\mathrm{flow}} + 3\mathcal L_{\mathrm{prior}}.
$$

Later frames are used only to construct auxiliary targets, not as inference inputs. The appendix's “Training and inference consistency” section says the prior uses known preceding displacements and the target displacement is used only for flow matching. Algorithm 1 and “Teacher-forced training” reuse the target displacement index, so their notation is not treated here as a precise statement of tensor timing.

## Key Experimental Results

### Main Results

Appendix Table 4 breaks the approximately 0.04M samples down into 26,545 real-world video samples and 12,235 synthetic samples, totaling 38,780; the main text describes the corpus broadly as Internet video. Each sample has 16 frames and 16 pseudo-ground-truth tracks generated and filtered with TAPNext. OWM, PhysicsIQ, and Physion contain 95, 97, and 132 videos, respectively, and the evaluation window is 32 frames.

Best-5 calculates trajectory MSE in normalized image coordinates (averaged over annotated points and time) for each of five stochastic full rollouts, takes the minimum for each video, and averages across videos. Best-5Min instead takes the minimum over completed candidates under a five-minute per-video budget, generating at least five samples and allowing the last completed batch to slightly overrun. Both metrics use ground truth to select a candidate, so neither measures single-prediction quality or the model's ability to select an accurate forecast on its own.

| Dataset | Metric (lower is better) | Matched Myriad† | MPC | Original Myriad |
| --- | --- | ---: | ---: | ---: |
| OWM | Best-5 | 0.042 | 0.037 | 0.029 |
| OWM | Best-5Min | 0.028 | 0.025 | 0.013 |
| PhysicsIQ | Best-5 | 0.104 | 0.102 | 0.115 |
| PhysicsIQ | Best-5Min | 0.075 | 0.073 | 0.045 |
| Physion | Best-5 | 0.053 | 0.045 | 0.048 |
| Physion | Best-5Min | 0.038 | 0.031 | 0.020 |

In Table 1, replacing Myriad† with MPC under the same data and forecasting backbone reduces Best-5 on OWM, PhysicsIQ, and Physion from 0.042, 0.104, and 0.053 to 0.037, 0.102, and 0.045, respectively.

Original Myriad uses 10M training videos and is evaluated on H200, so it is not the controlled baseline. In Table 1, MPC is better on Physion Best-5 (0.045 versus 0.048), whereas original Myriad is better on Best-5Min (0.020 versus 0.031). The text broadly calls original Myriad stronger on Physion, but that does not apply to both metrics. On the same V100, MPC completes 147 forecasts per minute versus 155 for Myriad†. Appendix Table 13 reports 45.47% more FLOPs for one inference run; the roughly 5.2% throughput drop is not a substitute for that compute figure.

### Ablation Study

The figures below come from appendix Table 10, not the main comparison in Table 1. All entries are Best-5; lower is better.

| Config | OWM | PhysicsIQ | Physion |
| --- | ---: | ---: | ---: |
| Full MPC | 0.0396 | 0.1049 | 0.0465 |
| No prior | 0.0501 | 0.1142 | 0.0448 |
| Scalar gating | 0.0546 | 0.1335 | 0.0348 |
| Concatenation | 0.0485 | 0.1321 | 0.0638 |
| Visual-only conditioning | 0.0444 | 0.1388 | 0.0505 |
| Motion-only conditioning | 0.0433 | 0.1184 | 0.0558 |
| Static querying | 0.0513 | 0.1152 | 0.0764 |
| Global prior | 0.0422 | 0.0953 | 0.0476 |

### Key Findings

- On OWM-95, Figure 5 reports Best-5 of 0.0502 for a visual-only prior estimator and 0.0521 for a sparse-motion-only estimator, versus 0.0396 for both inputs. Changing only the modulation location gives 0.0453 before query formation, 0.0471 after the embedder, and 0.0396 after query formation.
- More auxiliary supervision is not always better: weights $0,1,3,10$ in Figure 5(c) give Best-5 of 0.0501, 0.0424, 0.0396, and 0.0494. The full design wins only on OWM in the cross-dataset ablation table. PhysicsIQ favors the global prior and Physion favors scalar gating. In the data-fraction study in appendix Table 11, MPC beats the matched baseline at every tested fraction on OWM, but loses at 50% on PhysicsIQ and Physion.
- Under high camera motion on OWM-95, Table 2 reports Prior AP of 0.1511 versus 0.2414 with the original grayscale supervision, while Best-5 is 0.0383 versus 0.0396. Prior localization and downstream error did not improve or degrade together. This does not establish that the prior recovers physical motion or that camera motion is generally harmless.

## Highlights & Insights

- The query location moves with the forecast, and the prior itself is re-estimated. Two sampled paths starting from the same frame can therefore get different conditioning at the next step without separately encoding the image.
- Keeping motion support, mean vector, and mean magnitude separate avoids confusing cancellation of local directions with stillness. Other video prediction tasks that rasterize sparse observations could use the same distinction.

## Limitations & Future Work

- Grayscale differences measure appearance change and can be affected by lighting, shadows, and camera motion. Camera-compensated differences or motion-segmentation targets could be evaluated for both prior localization and trajectory accuracy.
- Training uses teacher forcing, whereas inference errors propagate through both the sampling location and the rasterized state. Noisy historical inputs or progressively feeding predictions back during training could be tested alongside error broken down by forecast horizon.
- Initial-frame features cannot see newly exposed surfaces, and occlusion or sparse track coverage can weaken the prior. Reporting by horizon and visibility, along with candidate selection without ground truth, could separate coverage of possible futures from practical forecast accuracy.

## Related Work & Insights

- **vs Myriad**: Both generate sparse point displacements autoregressively. MPC adds a step-adaptive spatial prior and pointwise modulation before the same forecasting backbone. The retrained equal-data baseline is more informative than a speed comparison across hardware and training scales.
- **vs MoMaps**: MoMaps uses pixel-aligned motion maps to support motion generation. MPC's map modulates point representations and does not specify the displacement to be generated.
- **vs SmartRefine**: Post-prediction refinement adjusts an existing trajectory, whereas MPC changes features before sampling each displacement. In Table 3, MPC has lower Best-5 than the adapted SmartRefine baseline on OWM and PhysicsIQ and ties it at 0.045 on Physion.

## Rating

- Novelty: 4/5. The contribution is linking a shared spatial prior to evolving point queries, not a new forecasting backbone.
- Experimental Thoroughness: 4/5. Matched comparisons and cross-dataset ablations are useful, but oracle error does not address candidate selection.
- Writing Quality: 4/5. The components and their roles are clear; some training timing and metric claims require checking against the appendix.
- Value: 4/5. The paper offers a reusable conditioning design for limited data and measures where gains vary and how much inference costs.

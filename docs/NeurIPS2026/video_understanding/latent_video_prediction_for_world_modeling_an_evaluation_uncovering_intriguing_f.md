---
title: >-
  [Paper Note] Latent Video Prediction for World Modeling: An Evaluation Uncovering Intriguing Favorable Evidence
description: >-
  [NeurIPS 2026 Evaluation and Dataset Track][Self-Supervised Learning][latent prediction] Under a unified readout protocol, this study evaluates four frozen video encoders, finds that V-JEPA variants better preserve usable action semantics under degraded inputs and support more reliable planning in limited simulated manipulation experiments, but neither evaluates generation quality nor causally isolates the pretraining objective.
tags:
  - "NeurIPS 2026 Evaluation and Dataset Track"
  - "Self-Supervised Learning"
  - "latent prediction"
  - "frozen encoders"
  - "robustness evaluation"
  - "temporal direction"
  - "world models"
content_hash: ef44f1901c3ddaca
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/latent_video_prediction_for_world_modeling_an_evaluation_uncovering_intriguing_f/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/latent_video_prediction_for_world_modeling_an_evaluation_uncovering_intriguing_f/) for clean math rendering, diagrams, and cross-venue search.

# Latent Video Prediction for World Modeling: An Evaluation Uncovering Intriguing Favorable Evidence

**Conference**: NeurIPS 2026 Evaluation and Dataset Track  
**arXiv**: [2605.15618v2](https://arxiv.org/abs/2605.15618)  
**Area**: Video Understanding  
**Keywords**: latent prediction, frozen encoders, robustness evaluation, temporal direction, world models  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/latent_video_prediction_for_world_modeling_an_evaluation_uncovering_intriguing_f/](https://en.papernotes.org/NeurIPS2026/video_understanding/latent_video_prediction_for_world_modeling_an_evaluation_uncovering_intriguing_f/)  

## TL;DR

Under a unified readout protocol, this study evaluates four frozen video encoders, finds that V-JEPA variants better preserve usable action semantics under degraded inputs and support more reliable planning in limited simulated manipulation experiments, but neither evaluates generation quality nor causally isolates the pretraining objective.

## Background & Motivation

A video world model usually involves two distinct learning problems: an encoder converts observations into latent states, and a predictor learns how those states change with actions. V-JEPA emphasizes latent representation prediction, VideoMAEv2 reconstructs pixels, and VideoPrism combines contrastive learning with masked prediction. Clean-video action recognition alone does not reveal what these encoders preserve under noise, occlusion, or ambiguous actions; evaluating only whether a complete system reaches its goal can instead conflate encoding, dynamics, and planning.

The contribution fills a gap in encoder evaluation rather than introducing a new generative network. The fine-grained human–object interaction labels of SSv2 provide useful test structure: actions with similar appearance but opposite directions, and pretend actions that appear completed without actual contact, expose distinctions that coarse visual features cannot explain. Public large video encoders enable comparisons with matched capacity and readout heads, but released models still differ in training corpora, input configurations, and schedules. The experiments therefore provide evidence supporting an explanation rather than isolating its cause.

**Core Idea: examine frozen representations along discriminability, pixel corruption, contact detail, occlusion, and temporal direction, then attach the same action-conditioned predictor and planner to each encoder to test whether “stable-looking representations” actually support useful decisions.**

## Method

### Overall Architecture

The primary comparison includes V-JEPA 2.1, V-JEPA 2, VideoPrism, and VideoMAEv2, using approximately capacity-matched ViT-L encoders with frozen parameters. Inputs are clean or controllably perturbed videos; the main outputs are action classifications and representation changes. No future videos are decoded, and visual realism is not used as validation. A unified attentive probe reads frozen features, while the discriminability experiment separately uses linear probes and kNN on global average pooled features.

The five-axis study first runs on Something-Something v2 (SSv2), then repeats the portable components on egocentric kitchen videos from EGTEA Gaze+. Only afterward does the study train action-conditioned latent predictors in Meta-World and test downstream usability through closed-loop planning. Because the contribution is an evaluation protocol and empirical analysis rather than a new architecture, the evaluation outline is not presented as a network diagram.

### Key Designs

**1. Frozen representations and unified readout: reducing task adaptation that could conceal encoder differences**

The four primary encoders have approximately 300M parameters. Every attentive probe has depth 2, 8 attention heads, an MLP ratio of 2.0, and approximately 15.9M parameters. Probes use the same training clips, optimization schedule, and early-stopping rule, without enlarging or redesigning a head for an individual encoder. “Frozen encoder” must be distinguished from “no supervision”: the probe still learns classification from action labels, so results depend on frozen representations and a unified supervised readout, not zero-shot recognition.

Fixing probe capacity removes some readout inequities but does not guarantee equally complete decoding of every representation. Probes can stop at different epochs, and the two newer V-JEPA variants were still improving at the EGTEA epoch cap. Input resolution and clip length also follow each release, so matched capacity does not mean matched input budget; the entire performance gap cannot be attributed to the loss objective.

The discriminability axis additionally samples 30 SSv2 classes with 20 clips each, totaling 600 clips, spanning different-verb, same-verb, and pretend-versus-real tiers. After global average pooling, linear probes, kNN, and Fisher discriminant ratios are compared. The Fisher ratio summarizes between-class versus within-class scatter but cannot replace classification accuracy: VideoMAEv2 has the highest global Fisher ratio without the highest linear separability.

V-JEPA benefits more from a linear probe relative to kNN, suggesting that learned decision directions can exploit its semantic structure more effectively than nearest-neighbor distances. This is an observation about representation organization, not proof that the latent space contains complete physical states. EGTEA pairs sharing a noun but using antonym verbs further control the object-identity shortcut, although action end states can still provide static cues.

**2. Paired perturbations and dual measurements: separating geometric invariance from usable semantics**

The pixel-corruption axis uses 500 class-balanced clips with motion blur, snow, pixelation, impulse noise, brightness, and elastic transform at severities 1, 3, and 5. Clean and perturbed versions of each clip are paired, measuring both top-1 accuracy and feature cosine similarity. Accuracy retention is $A_{\mathrm{perturbed}}/A_{\mathrm{clean}}$, and its denominator must come from the same evaluation subset; full-test clean accuracy cannot normalize subset results.

The occlusion axis uses an SSv2 subset reported as 1,720 clips, covering moving gray blocks, contiguous temporal freezing, and spatiotemporal block zeroing. Moving-block side lengths are 0.10, 0.30, and 0.50 of the shorter image dimension. Temporal freezing ratios are 0.125, 0.375, and 0.625, replacing a contiguous missing interval with the last visible frame rather than deleting timesteps. Patch dropout zeros fractions 0.10, 0.30, and 0.50 of cuboids sized $(2,16,16)$. These conditions separately examine spatial occlusion, loss of fresh observations, and disruption of local spatiotemporal signals.

The authors call the mean cosine similarity of paired features RSI. CCR is the proportion of paired clean and occluded clips receiving the same prediction from a kNN classifier fitted on clean features. CCR measures prediction agreement, not correctness, so labeled accuracy must still be reported alongside it. The Decoupling Index summarizes the gap between the two forms of stability across severities:

$$
\mathrm{DI}=\mathbb{E}_{s}\,\left|\mathrm{CCR}(s)-\mathrm{RSI}(s)\right|.
$$

Here $s$ denotes severity. VideoPrism retains high RSI under the strongest patch dropout yet moves into incorrect neighborhoods or predicts incorrect classes. A small change in overall feature direction therefore does not guarantee preservation of details needed by classification boundaries. V-JEPA representations can move more while retaining more discriminative information; usability and absolute invariance are different objectives.

Pixel reconstruction must accommodate surface statistics such as texture and lighting, whereas latent prediction may emphasize signals useful for predicting states. This is the authors’ mechanistic hypothesis for the robustness gap. The experiments do not directly measure how much encoding capacity each information type occupies, nor replace only the pretraining loss under a common corpus, so this explanation is not treated as an established causal chain.

**3. Contact and temporal-direction probes: testing action recognition against finer semantic distinctions**

The contact axis evaluates 1,992 clips across 22 pretend or failed-action classes, such as miming a grasp without picking up the object. The authors assign object-size groups through label-verb heuristics and designate actions requiring subtle cues, such as absent contact or fluid failing to flow, as high sensitivity; the remaining actions are low sensitivity. Size groups are not measured object dimensions, and sensitivity labels are not independent contact-sensor ground truth.

This remains action classification, not generation of contact sequences or direct contact-point detection. Its value is that, when coarse motion and appearance are similar, the label distinction often depends on whether a physical effect occurs. V-JEPA outperforming the frozen pixel-reconstruction baseline challenges the simple claim that omitting pixel reconstruction necessarily loses detail, but does not exclude exploitation of other visual differences associated with the classes.

The temporal axis uses an SSv2 subset reported as 1,738 clips and ten conditions from four families: frame permutation, single-frame repetition, pure noise, and reversal. Reversal preserves every original frame while changing their order, making it especially suitable for examining temporal direction. Repeating the first, middle, or last frame tests how much of the video representation a still image reproduces; noise conditions distinguish temporal coherence from semantic content.

The central DSCS metric requires both a representation change and directional semantics in prediction changes:

$$
\mathrm{DSCS}=r_{\mathrm{sem}}\times(1-\cos_{\mathrm{rev}}).
$$

$r_{\mathrm{sem}}$ is the fraction of clips with changed predictions under reversal whose new predictions belong to semantically antonymous classes; $\cos_{\mathrm{rev}}$ is cosine similarity between clean and reversed representations. Numerous prediction changes without semantic direction do not automatically receive a high score, and retaining the original prediction does not demonstrate direction understanding. Reversal cosine is computed per token, whereas corruption-table cosine uses pooled features; they should not be compared without stating this distinction.

The appendix also defines the Spatial Grounding Index, SGI, as the mean cosine similarity between clean video and the three single-frame repetition variants. Frame Position Bias is the largest divided by the smallest of those similarities. The Temporal Consistency Bonus is static-noise similarity minus temporally varying-noise similarity. These auxiliary measures distinguish reliance on still images, temporal structure, and simple feature fragility, rather than individually certifying physical understanding.

EGTEA has no pretend-versus-real subset, so this axis is not directly replicated. Its substitute uses 17 same-noun, antonym-verb pairs spanning 34 classes; each pair is a binary problem with chance at 50%. This removes object identity as the label distinction but does not eliminate end-state appearance cues. Temporal perturbation replication also covers reversal only, not all ten SSv2 conditions.

**4. Identical predictors and limited planning validation: testing whether representation advantages affect behavior**

The Meta-World predictor is trained on drawer-open and door-close, while window-open is entirely held out for transfer evaluation. Encoders remain frozen. The last 16 environment steps are resampled to each encoder’s native clip length, preserving native spatial token grids rather than pooling to a common count. Latents are standardized using training statistics only, preventing one shared learning rate from favoring a model because of feature scale.

Each encoder receives the same 4-layer causal Transformer predictor with width 256, 4 heads, and approximately 3.2M parameters, forecasting future latents conditioned on actions. The cross-entropy-method planner uses 100 candidates, 10 elites, and 3 search iterations, with a planning horizon of 5 steps, replanning every 3 steps, and a 200-step execution cap. Equal input feature widths give identical predictor parameter counts, but token counts and native input configurations still differ.

The planner follows visual subgoals from an expert trajectory rather than planning from a single final goal image. Expert replay and random policies check the environment and goal interface. Linear state decoding tests whether each encoder can recover hand and object positions from simulation images. Offline prediction errors compare decoding predicted future latents with decoding true future latents, preventing every closed-loop failure from being attributed to an inability to perceive the scene.

A more important control replaces only the trained predictor with a randomly initialized one, holding the encoder, subgoals, costs, and search budget fixed. Some conditions require learned dynamics, but clean door-close with V-JEPA 2 can be solved through greedy latent matching, even with a random predictor. Clean success alone therefore does not demonstrate world modeling; perturbed conditions and per-task controls provide stronger evidence.

### Loss & Training

This study does not re-pretrain the four primary encoders or introduce a new encoder loss. V-JEPA latent prediction, VideoMAEv2 pixel reconstruction, and VideoPrism contrastive plus masked prediction are properties of released models, not objectives reimplemented under a shared training budget for this study.

Learned components include supervised action probes and action-conditioned latent predictors in simulation. The appendix specifies shared probe architecture, training clips, optimization schedule, and early-stopping principles, but this text cache does not provide a sufficiently complete learning-rate, optimizer, or predictor-loss specification to reconstruct an exact reproducible recipe. No missing recipe is invented. Total experimental compute is reported as approximately 2,000 A100 GPU-hours, including EGTEA and planning experiments.

## Key Experimental Results

### Main Results

The following table draws on appendix Table 1 and Table 2. The full EGTEA test split has 2,022 clips, while corruption evaluation uses a balanced subset of 1,653 clips; their clean accuracies are explicitly separated. Corruption retention aggregates three severities rather than reporting only the strongest one.

| Model | SSv2 clean top-1 (%) | EGTEA full top-1 (%) | EGTEA balanced-subset clean (%) | Retention across all 6 corruptions | Retention excluding elastic | Corruption cosine |
|---|---|---|---|---|---|---|
| V-JEPA 2.1 | 71.8 | 81.45 | 79.19 | 0.872 | 0.972 | 0.944 |
| V-JEPA 2 | 70.1 | 77.60 | 74.65 | 0.857 | 0.939 | 0.934 |
| V-JEPA 1 | 70.3 | 68.60 | 64.25 | 0.874 | 0.931 | 0.941 |
| VideoMAEv2 | 51.8 | 59.25 | 53.96 | 0.810 | 0.902 | 0.822 |
| VideoPrism | 29.9 | 41.54 | 34.06 | 0.663 | 0.704 | 0.994 |

V-JEPA 1 is a data-scale control, not part of the primary four-encoder comparison. All-corruption retention does not strictly follow model generation: its value slightly exceeds V-JEPA 2.1. Strict ordering returns only after excluding elastic transform. Retention and absolute accuracy answer different questions and cannot replace one another.

The following table draws on appendix Table 19 and Table 21. Each in-distribution condition pools two tasks, totaling 60 episodes; the three perturbations total 180 episodes. Held-out window-open is evaluated separately for 40 episodes and is excluded from the perturbed mean.

| Encoder | Clean success | Impulse-noise success | Snow success | Occlusion success | Perturbed mean | window-open success | Transfer retention |
|---|---|---|---|---|---|---|---|
| V-JEPA 2.1 | 0.983 | 0.417 | 0.467 | 0.500 | 0.461 | 0.875 | 89% |
| V-JEPA 2 | 0.967 | 0.183 | 0.267 | 0.217 | 0.222 | 0.850 | 88% |
| VideoMAEv2 | 0.350 | 0.000 | 0.017 | 0.000 | 0.006 | 0.000 | 0% |
| VideoPrism | 0.317 | 0.033 | 0.000 | 0.167 | 0.067 | 0.125 | 39% |

V-JEPA 2.1, VideoMAEv2, and VideoPrism complete 83, 1, and 12 perturbed episodes, respectively. Clean V-JEPA success counts are 59/60 and 58/60, so sorting the decimals does not establish a significant difference; transfer counts of 35/40 and 34/40 likewise do not distinguish the two.

### Ablation Study

The following table comes from appendix Table 20 and controls predictor training, rather than causally ablating encoder pretraining objectives.

| Encoder | Condition | Task | Trained predictor | Random predictor | Fisher exact p |
|---|---|---|---|---|---|
| V-JEPA 2.1 | Snow | door-close | 28/30 | 0/30 | $8.4\times 10^{-15}$ |
| V-JEPA 2 | Clean | drawer-open | 30/30 | 0/30 | $1.7\times 10^{-17}$ |
| V-JEPA 2 | Clean | door-close | 28/30 | 27/30 | 1.00 |
| VideoMAEv2 | Clean | drawer-open | 14/30 | 0/30 | $1.7\times 10^{-5}$ |
| VideoMAEv2 | Clean | door-close | 7/30 | 0/30 | $1.1\times 10^{-2}$ |

This control directly shows that tasks and conditions determine whether dynamics are necessary: door-close under snow needs the learned predictor, whereas clean door-close with V-JEPA 2 barely does. Not every successful episode is therefore independent evidence of dynamics understanding.

### Key Findings

- Under the strongest patch dropout on SSv2, VideoPrism has cosine similarity above 0.98 but only 2.7% top-1, whereas V-JEPA 2.1 retains 46.1%. The corresponding EGTEA values are 0.976, 4.2%, and 61.1%. These provide direct numerical evidence that geometric stability is not semantic usability.
- The main paper reports V-JEPA DSCS at approximately 2.4 times VideoMAEv2 and 9 times VideoPrism, but not every JEPA release is identical on every directional metric. EGTEA DSCS uses its own antonym mapping, so absolute scores are not directly comparable across datasets.
- V-JEPA 1 and V-JEPA 2 use approximately 2M and 22M pretraining clips. Directional sensitivity is close, whereas the EGTEA clean-score gap is larger. This weakens a simple “all advantages are data volume” explanation without removing corpus-composition and training-schedule confounds.
- Appendix D is a capability comparison restricted to public SSv2 checkpoints: frozen V-JEPA 2, end-to-end fine-tuned VideoMAE v1, and supervised TimeSformer. VideoMAE uses ViT-B rather than ViT-L, so this is not the primary capacity-matched four-encoder study and has no EGTEA counterpart.
- Corruption curves, pretend-action group accuracies, and discriminability bars are not assigned guessed values from plots; only explicitly stated qualitative relationships are retained for these results.

## Highlights & Insights

- Measuring representation displacement alongside labeled decision quality reveals cases where features barely move but classification has already failed. This is more diagnostic for deployment-oriented representation evaluation than maximizing cosine agreement alone.
- Pretend actions recast visual detail as whether an interaction actually produces an effect, rather than texture reconstruction. Latent prediction can preserve these details without reconstructing every visible pixel first.
- Replacing the predictor is more informative than simply showing robotic success rates. It also exposes a clean-task exception where learned dynamics are unnecessary, helping delimit the conclusion.

## Limitations & Future Work

- Public models jointly differ in corpus source, data scale, training iterations, input length, resolution, and subsequent model refinements. Isolating the objective requires retraining with common data and compute; current evidence cannot establish that latent prediction alone causes every difference.
- SSv2 and EGTEA cover specific human–object interaction videos, and pretend-action groups rely on label heuristics. Useful additions include frame-level contact ground truth, more realistic occlusion mechanisms, and direction tests that do not depend on object end states.
- Downstream evaluation uses two training tasks and one held-out task in one simulated environment, expert visual subgoals, and selected corruption families. The 180 perturbed episodes are limited behavioral validation, not certification of open-world planning, real-robot generalization, or three-dimensional physical causality.
- Source statements conflict: the Table 1 caption says balanced-subset accuracy is lower by 7–8 points, but Table 1 versus Table 2 does not show that gap for every encoder; Appendix C claims approximately +0.2 on SSv2 from data expansion, while Table 8 lists 70.32 to 70.10. The table values are preserved rather than silently correcting the authors’ narrative.
- Appendix D says the authors carefully fine-tuned baselines, while Appendix E.2 explicitly uses only public fine-tuned checkpoints. This note follows the detailed checkpoint protocol while retaining the narrative conflict. Occlusion and temporal subsets are reported as 1,720 and 1,738 clips while also described as 174 classes with 10 clips each; those counts are not fully compatible and are not replaced with ideal totals.

## Related Work & Insights

- **vs V-JEPA / V-JEPA 2 / V-JEPA 2.1**: These works supply the encoders; this paper evaluates their frozen representations rather than introducing a new JEPA. Classification, directional sensitivity, and planning usability constitute distinct layers of evidence.
- **vs VideoMAEv2 / VideoPrism**: The study compares degradation behavior in pixel-reconstruction and contrastive-plus-masked-prediction models. VideoPrism’s strong cosine stability particularly demonstrates why surface invariance cannot substitute for fine-grained semantic retention.
- **vs DINO-WM / Dreamer**: Related world models use latent dynamics for planning or control; this paper chiefly examines how encoder selection affects a unified predictor and planner. A useful extension is whether the family-level gap survives restricted access to visual subgoals and a broader control-task suite.

## Rating

- Novelty: 4/5; the contribution is multi-axis evaluation and diagnosis, not a new model architecture.
- Experimental Thoroughness: 4/5; the main paper and appendices provide complementary tests, but checkpoint confounds and limited planning scope constrain causal interpretation.
- Writing Quality: 3/5; the central logic is clear, while counts, data-gain claims, and baseline-training descriptions need clarification.
- Value: 4/5; useful for selecting world-model encoders, especially its emphasis on representations that are stable and useful rather than merely stable.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] CheXWorld: Image World Modeling for Radiograph Representation Learning](../../CVPR2025/self_supervised/chexworld_exploring_image_world_modeling_for_radiograph_representation_learning.md)
- [\[ICML 2025\] AdaWorld: Learning Adaptable World Models with Latent Actions](../../ICML2025/self_supervised/adaworld_learning_adaptable_world_models_with_latent_actions.md)
- [\[ICLR 2026\] Regularized Latent Dynamics Prediction is a Strong Baseline for Behavioral Foundation Models](../../ICLR2026/self_supervised/regularized_latent_dynamics_prediction_is_a_strong_baseline_for_behavioral_found.md)
- [\[ICML 2026\] FLAG: Foundation Model Representation with Latent Diffusion Alignment via Graph for Spatial Gene Expression Prediction](../../ICML2026/self_supervised/flag_foundation_model_representation_with_latent_diffusion_alignment_via_graph_f.md)

</div>

<!-- RELATED:END -->

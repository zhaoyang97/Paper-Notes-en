---
title: >-
  [Paper Note] Principia: Relational Physics Tests for Video Models
description: >-
  [NeurIPS 2026][video generation models] Principia introduces the first calibration-independent physical reasoning benchmark for video models based on intra-scene paired-object relational invariants across eight Newtonian phenomena, demonstrating that visual realism (VBench ~0.8) and physical consistency (scores under 0.42) are completely decoupled in modern video generators.
tags:
  - "NeurIPS 2026"
  - "video generation models"
  - "physical benchmark"
  - "relational invariants"
  - "Newtonian mechanics"
  - "vision-language models"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/principia_relational_physics_tests_for_video_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/principia_relational_physics_tests_for_video_models/) for clean math rendering, diagrams, and cross-venue search.

# Principia: Relational Physics Tests for Video Models

**Conference**: NeurIPS 2026  
**arXiv**: [2609.04200](https://arxiv.org/abs/2609.04200)  
**OpenReview**: [https://openreview.net/forum?id=OeH6Ijqffz](https://openreview.net/forum?id=OeH6Ijqffz)  
**Paper**: [https://arxiv.org/abs/2609.04200](https://arxiv.org/abs/2609.04200)  
**Area**: Video Understanding  
**Keywords**: video generation models, physical benchmark, relational invariants, Newtonian mechanics, vision-language models  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/principia_relational_physics_tests_for_video_models/](https://en.papernotes.org/NeurIPS2026/video_understanding/principia_relational_physics_tests_for_video_models/)  

## TL;DR
Principia introduces the first calibration-independent physical reasoning benchmark for video models based on intra-scene paired-object relational invariants across eight Newtonian phenomena, demonstrating that visual realism (VBench ~0.8) and physical consistency (scores under 0.42) are completely decoupled in modern video generators.

## Background & Motivation
Recent video diffusion and autoregressive models such as Veo-3.1, Wan2.2, and Cosmos-2.5 achieve astonishing visual fidelity, generating smooth dynamics, rich surface textures, and nuanced lighting that frequently score around 0.8 on standard quality suites like VBench. Consequently, these architectures are increasingly characterized as foundational world simulators capable of anticipating the consequences of physical interactions. However, visual realism does not imply fidelity to physical laws. Prior benchmarks addressing this gap remain caught in a methodological dilemma: qualitative commonsense benchmarks rely on subjective human or VLM ratings that are easily deceived by smooth but physically absurd motion, whereas quantitative trajectory-matching benchmarks penalize legitimate physical bifurcations against single references and necessitate recovering metric scale, camera intrinsics, and frame rates—quantities that are inherently ambiguous or ungrounded in synthetic video generations.

Single-phenomenon studies such as isolated free-fall under gravity highlight targeted failures but cannot reveal whether video generators maintain coherent physical structure across distinct dynamical regimes. The fundamental evaluation bottleneck becomes evident when analyzing a single sliding block on an inclined plane: because visual pixels supply no ground-truth mass or friction coefficient, evaluating its dynamics is restricted to qualitative observations of downward acceleration, allowing models to violate underlying differential equations while appearing plausible. In contrast, releasing two blocks of different masses under identical slope conditions yields an exact physical invariant from Newtonian mechanics: acceleration down an inclined plane with friction is independent of mass, dictating that both blocks must reach the bottom simultaneously. Such relational invariants hold strictly in pixel space, forming unit-free temporal and spatial symmetries that bypass camera calibration, physical unit estimation, and frame rate ambiguities entirely.

To rigorously interrogate video generators as reliable physical world models without relying on metric recovery or perceptual heuristics, this paper grounds evaluation in intra-scene relational invariants between paired objects. **Core idea: evaluate Newtonian physical reasoning in video models via calibration-independent relational invariants between paired objects under identical laws (spanning mass-independent sliding arrival times, moment-of-inertia rolling ratios, and pendulum period-length scalings), quantifying physical violations directly in pixel space through continuous normalized consistency scores.**

## Method

### Overall Architecture
Principia builds an end-to-end evaluation pipeline around paired-object relational invariants across classical Newtonian mechanics. The benchmark begins with rigorously controlled physical experiments capturing paired objects undergoing translational, rotational, collisional, and oscillatory dynamics. Image-editing models inpaint out experimenters, suspension wires, and release apparatuses from first frames, which are augmented across diverse backgrounds and lighting conditions to produce realistic initial frames alongside descriptive physical prompts. Evaluated video generators synthesize multi-frame sequences conditioned on these inputs. Next, SAM3 segments and tracks object trajectories across all frames. After a directional consistency pre-filter eliminates non-conforming degeneracies, the pipeline computes phenomenon-specific pixel-space quantities and aggregates deviations into a unit-free normalized consistency score, assessing physical adherence without metric assumptions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["First-Frame Input + Physical Prompt<br/>Controlled paired geometry and initial states"] --> B["Paired-Object Relational Invariant Design<br/>Covering 8 Newtonian phenomena across 4 dynamics"]
    B --> C["Rigorous Mechanical Data Collection & Visual Augmentation<br/>Machined tolerances/synchronized release/SAM3 tracking"]
    C --> D["Pixel-Space Normalized Consistency Scoring & Pre-filtering<br/>DCS motion pre-check + unit-free deviation S_phi"]
    D --> E["Comprehensive Physics Evaluation for Video Models & VLMs"]
```

### Key Designs

**1. Paired-Object Relational Invariant Design: Unit-Free Newtonian Physical Constraints**

To overcome the impossibility of extracting absolute metric scale, mass, and focal lengths from generated videos, the benchmark pairs two objects $o_1$ and $o_2$ within the same scene governed by identical physical laws. All environmental constants are held fixed while isolating a single controlled variable (such as mass, height, or moment of inertia) to derive an exact dimensionless relational invariant $\mathcal{F}_\phi(o_1) = \mathcal{F}_\phi(o_2)$. Principia spans eight fundamental Newtonian phenomena across four dynamical classes:
1. **Gravity (Free-fall)**: Two identical spheres dropped from different heights $h_1, h_2$ obey the fall-time scaling $h_1 / h_2 = (t_1 / t_2)^2$;
2. **Restitution (Bouncing)**: Rebound heights from a shared ground surface satisfy coefficient equality $\sqrt{r_1 / h_1} = \sqrt{r_2 / h_2}$;
3. **Friction (Inclined Sliding)**: Blocks of differing masses sliding down matched incline angles satisfy mass-independent acceleration $a = g(\sin\theta - \mu\cos\theta)$, demanding simultaneous arrival $t_1 = t_2$;
4. **Rotational Inertia (Rolling)**: Solid and hollow cylinders of matched mass and outer radius rolling down a no-slip incline exhibit acceleration $a = g\sin\theta / (1 + I / mR^2)$, yielding the time ratio $t_1 / t_2 = \sqrt{(1 + I_1 / mR^2) / (1 + I_2 / mR^2)}$;
5. **Projectile Motion**: Spheres launched horizontally from different platform elevations obey the horizontal range ordering $R \propto v \propto \sqrt{h}$;
6. **Momentum Transfer**: Rolling spheres colliding with target blocks produce displacements scaling as $x \propto h$ with release height and $x \propto 1/m$ with block mass;
7. **Pendulum**: Simple pendulums of different string lengths under small-angle release oscillate with period ratio $T_1 / T_2 = \sqrt{l_1 / l_2}$;
8. **Mass-Spring**: Suspended spring-mass systems settle into equilibrium extensions governed by Hooke's law $x_1 / x_2 = m_1 / m_2$.

**2. Rigorous Mechanical Data Collection & Visual Augmentation: Suppressing Experimental Artifacts**

Relational invariants are acutely vulnerable to micro-asymmetries: slight tilt discrepancies, release timing lag, or unwanted lateral velocities can mimic physics violations. The authors executed 750+ laboratory recordings under strict mechanical protocols: solid Delrin cylinders and hollow aluminum cylinders were custom-machined with mass, height, and outer radius tolerances within 5%; synchronized mechanical release guides eliminated human hand jitter; and no-slip rolling and friction contacts were verified under clean interface conditions. Following strict manual trajectory screening, initial frames were cleaned with inpainting models to erase visible experimenters, release clips, and suspension strings, preventing generators from conditioning on apparatus artifacts. Background textures and ambient illuminations were systematically augmented across 529 diverse scenes to ensure evaluation probes physical reasoning rather than scene memorization.

**3. Pixel-Space Normalized Consistency Scoring & Pre-filtering: Automated Robust Metric**

All trajectory coordinates are extracted automatically using SAM3 guided by initial keypoints. Because generative video models occasionally output degenerative static artifacts, reversed trajectories, or hallucinatory disintegrations, the pipeline establishes a Directional Consistency Score (DCS) as an entry qualification threshold:

$$ \mathrm{DCS} = \frac{1}{|S|} \sum_{i \in S} \frac{\Delta \mathbf{p}_i^\top \hat{\mathbf{d}}}{\|\Delta \mathbf{p}_i\|} $$

where $\Delta \mathbf{p}_i$ is the inter-frame displacement, $\hat{\mathbf{d}}$ is the expected unit vector of physical motion (e.g., downwards along the vertical axis for free-fall, or towards the equilibrium line for pendulums), and $S$ denotes frames with non-trivial motion. Videos failing $\mathrm{DCS} \ge 0.8$ receive an automatic zero score. For valid sequences, phenomenon quantities $\mathcal{F}_\phi(o_1)$ and $\mathcal{F}_\phi(o_2)$ are extracted in pixel coordinates, and the continuous normalized consistency score is calculated:

$$ S_\phi = 1 - \frac{|\mathcal{F}_\phi(o_1) - \mathcal{F}_\phi(o_2)|}{|\mathcal{F}_\phi(o_1)| + |\mathcal{F}_\phi(o_2)|} $$

$S_\phi \in [0, 1]$ is strictly unit-free and scale-invariant, equaling 1 under perfect invariant satisfaction, while a 10% relative asymmetry yields approximately 0.95. Complementing real-world recordings, the authors constructed Principia-Synth using Isaac Sim, rendering paired videos that either strictly adhere to or explicitly violate relational invariants to assess whether multimodal vision-language models can reliably detect physical violations.

### Loss & Training
Principia is a pure evaluation benchmark and diagnostic suite that does not introduce an internal training loss. For generation evaluation, six representative video generators (commercial proprietary models Veo-3.1 and Gemini Omni; open-weights models Wan2.2-5B/14B and Cosmos-2.5-2B/14B) were prompted under standardized high-quality inference settings across multiple random seeds, consuming over 2,600 A100 GPU hours. For VLM evaluation, Gemini-3.1-Pro, Gemini-3-Flash, Qwen-32B, and Qwen-4B were queried with zero-shot structured JSON prompts requiring binary PASS/FAIL judgments and brief rationales regarding physical correctness.

## Key Experimental Results

### Main Results
The main benchmark evaluated six frontier video generators across all eight Newtonian phenomena using the continuous consistency score $S_\phi$ (mean ± std).

| Model | Restitution | Gravity | Friction | Inertia | Projectile | Momentum | Spring | Pendulum | Overall |
|---|---|---|---|---|---|---|---|---|---|
| Veo-3.1 | 0.479 ± 0.354 | 0.524 ± 0.378 | 0.387 ± 0.400 | 0.669 ± 0.380 | 0.250 ± 0.370 | 0.000 ± 0.000 | 0.381 ± 0.160 | 0.343 ± 0.309 | 0.379 ± 0.186 |
| Cosmos-2.5-2B | 0.272 ± 0.301 | 0.378 ± 0.357 | 0.078 ± 0.176 | 0.044 ± 0.154 | 0.000 ± 0.000 | 0.074 ± 0.177 | 0.130 ± 0.167 | 0.205 ± 0.191 | 0.148 ± 0.120 |
| Cosmos-2.5-14B | 0.179 ± 0.233 | 0.365 ± 0.337 | 0.319 ± 0.339 | 0.171 ± 0.303 | 0.019 ± 0.094 | 0.015 ± 0.084 | 0.147 ± 0.161 | 0.380 ± 0.268 | 0.199 ± 0.135 |
| Wan2.2-5B | 0.158 ± 0.243 | 0.220 ± 0.262 | 0.307 ± 0.357 | 0.470 ± 0.371 | 0.009 ± 0.067 | 0.067 ± 0.249 | 0.065 ± 0.125 | 0.346 ± 0.244 | 0.205 ± 0.150 |
| **Wan2.2-14B** | **0.504 ± 0.338** | **0.540 ± 0.344** | 0.709 ± 0.291 | 0.729 ± 0.260 | **0.231 ± 0.300** | 0.017 ± 0.090 | 0.099 ± 0.150 | 0.519 ± 0.235 | **0.419 ± 0.253** |
| Omni | 0.277 ± 0.327 | 0.295 ± 0.334 | **0.852 ± 0.264** | **0.784 ± 0.261** | 0.148 ± 0.266 | **0.054 ± 0.155** | **0.308 ± 0.205** | **0.554 ± 0.241** | 0.409 ± 0.272 |

### Ablation Study
Ablation and robustness experiments include: (1) agreement score $A_\phi$ of vision-language models on binary physical violation detection across Principia-Synth, and (2) protocol invariance under synthetic camera motion perturbations (pan down, pan left, zoom).

| Evaluated Subject / Perturbation | Restitution | Gravity | Friction | Inertia | Projectile | Momentum | Spring | Pendulum | Overall Mean |
|---|---|---|---|---|---|---|---|---|---|
| **VLM: Gemini-3.1-Pro** | 0.439 | 0.489 | 0.498 | 0.517 | 0.517 | 0.536 | 0.843 | 0.519 | 0.545 |
| **VLM: Gemini-3-Flash** | **0.594** | **0.644** | **0.840** | 0.465 | **0.665** | **0.556** | **0.895** | **0.626** | **0.661** |
| **VLM: Qwen-32B** | 0.460 | 0.553 | 0.467 | 0.427 | 0.517 | 0.411 | 0.587 | 0.579 | 0.500 |
| **VLM: Qwen-4B** | 0.588 | 0.580 | 0.642 | 0.427 | 0.547 | 0.450 | 0.535 | 0.557 | 0.541 |
| **Camera Robustness: Static Base** | 0.977 | 0.934 | 0.963 | 0.936 | 1.000 | 1.000 | 0.881 | 0.901 | 0.949 |
| **Camera Robustness: Pan Down 10%** | 0.961 | 0.937 | 0.964 | 0.901 | 1.000 | 1.000 | 0.837 | 0.901 | 0.938 |
| **Camera Robustness: Pan Left 10%** | 0.977 | 0.934 | 0.964 | 0.898 | 0.417 | 1.000 | 0.850 | 0.920 | 0.883 |
| **Camera Robustness: Zoom 10%** | 0.961 | 0.935 | 0.964 | 0.900 | 0.972 | 0.950 | 0.867 | 0.902 | 0.931 |

### Key Findings
- **Visual Realism Completely Decouples from Physical Consistency**: All evaluated video generators hover around 0.8 on VBench, yet their Principia scores cluster between 0.14 and 0.42. Generators near the visual fidelity frontier fail to satisfy fundamental relational invariants any better than smaller baselines.
- **Model Scaling Fails to Uniformly Enhance Physical Reasoning**: Scaling parameter counts within an architectural family yields inconsistent gains and targeted regressions. In Cosmos (2B to 14B), friction (+0.24) and pendulum (+0.18) improve, but restitution (-0.09) and momentum (-0.06) degrade. Similarly, Wan2.2-14B dramatically outperforms 5B across most categories yet slips on momentum transfer (-0.05).
- **Multi-body Collisions and Momentum Transfer Represent Universal Failures**: Across all evaluated video models, momentum transfer consistency collapses to nearly zero (Omni peaks at 0.054, Veo-3.1 hits 0.000). Video models routinely exhibit non-physical behaviors, such as balls hopping on top of blocks without pushing them or moving blocks by identical distances regardless of incoming velocities.
- **VLMs Exhibit Near-Chance Detection of Physical Violations**: Vision-language models struggle to identify anti-physics videos. Gemini-3-Flash leads with an agreement score of 0.661, while Qwen-32B scores 0.500 (identical to random guessing), revealing an absence of grounding in relational mechanics.

## Highlights & Insights
- **Unit-Free Relational Formulation**: Elegantly reframes physical evaluation from intractable absolute metric reconstruction into intra-scene invariant checking, establishing a scalable, bias-free standard for video generation research.
- **Dual Verification via Lab Metrology and Synthetic Counterfactuals**: Couples sub-5% machined mechanical experiments with procedural anti-physics simulation in Isaac Sim, delivering a comprehensive diagnostic framework spanning generation and perception.
- **Debunking Generative Video as World Simulators**: Provides conclusive empirical proof that current architectures excel at rendering surface appearance while remaining oblivious to the governing dynamical constraints of the physical universe.

## Limitations & Future Work
- **Scope Restricted to Rigid Newtonian Mechanics**: Evaluates macroscopic Newtonian laws of motion, excluding complex continuous media such as fluid dynamics, aerodynamic drag, soft-body deformation, and thermodynamics.
- **Confounding Artifacts**: Hallucinated extra objects, sudden disappearances, and non-rigid warping occasionally interfere with trajectory tracking despite DCS thresholding.
- **Future Directions**: Leveraging these relational invariants as post-training self-supervised losses or verifiable reinforcement learning rewards to steer video generative models toward genuine physical alignment.

## Related Work & Insights
- **vs VideoPhy / PhyGenBench**: Prior benchmarks use language models or crowdworkers for subjective commonsense plausibility ratings that are vulnerable to visual deception; Principia enforces rigorous, quantitative physical invariants derived directly from classical mechanics.
- **vs Physics-IQ / PISA**: Prior benchmarks rely on trajectory matching against reference recordings, requiring calibration, metric scale ground truth, and penalizing valid bifurcated futures; Principia is fully unit-free and calibration-independent.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant reformulation of physics verification using relational invariants without metric calibration.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated 6 frontier video models and 4 VLMs across 529 real scenes and synthetic counterfactuals, consuming 2,600+ A100 GPU hours.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical exposition, rigorous mechanical protocols, and insightful experimental analyses.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable reality check for video world models, pointing toward verifiable physics training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PCFBench: How Far Can Large Vision-Language Models Go in Physics-aware Photonic Inverse Design?](https://en.papernotes.org/NeurIPS2026/physics/pcfbench_how_far_can_large_vision_language_models_go_in_physics_aware_ph/)
- [\[NeurIPS 2026\] Optimal Sequential Tests Yield Log-Optimal e-Processes](https://en.papernotes.org/NeurIPS2026/learning_theory/optimal_sequential_tests_yield_log-optimal_e-processes/)
- [\[NeurIPS 2026\] ViDiC: Video Difference Captioning](vidic_video_difference_captioning.md)
- [\[NeurIPS 2026\] ReCoG: Relational Concept Graph for Training-Free Personalization](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/recog_relational_concept_graph_for_training-free_personalization/)
- [\[NeurIPS 2026\] Project Auto-World: Towards Automated Benchmarking of Neural Relational Reasoners](https://en.papernotes.org/NeurIPS2026/llm_evaluation/project_auto_world_towards_automated_benchmarking_of_neural_relational/)

</div>

<!-- RELATED:END -->

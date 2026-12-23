---
title: >-
  [Paper Note] HumanScore: Benchmarking Human Motions in Generated Videos
description: >-
  [NeurIPS 2026][Human Understanding][Human Motion Evaluation] This paper presents HumanScore, the first systematic benchmark for evaluating the biomechanical plausibility of human motions in AI-generated videos; built upon a three-tier anatomical, kinematic, and kinetic hierarchy with six interpretable metrics across 102 standardized motion prompts, it evaluates 13 state-of-the-art video generators and exposes a clear gap between pixel-level visual realism and physical/physiol…
tags:
  - "NeurIPS 2026"
  - "Human Understanding"
  - "Human Motion Evaluation"
  - "Biomechanical Plausibility"
  - "AI-Generated Video Benchmark"
  - "Kinematic & Kinetic Analysis"
content_hash: 67e69c7a220d285c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/human_understanding/humanscore_benchmarking_human_motions_in_generated_videos/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/human_understanding/humanscore_benchmarking_human_motions_in_generated_videos/) for clean math rendering, diagrams, and cross-venue search.

# HumanScore: Benchmarking Human Motions in Generated Videos

**Conference**: NeurIPS 2026  
**arXiv**: [2604.20157](https://arxiv.org/abs/2604.20157)  
**OpenReview**: [https://openreview.net/forum?id=YGSNuUj5dh](https://openreview.net/forum?id=YGSNuUj5dh)  
**Paper**: [https://cs.stanford.edu/~xtiange/projects/humanscore/](https://cs.stanford.edu/~xtiange/projects/humanscore/)  
**Area**: Human Understanding  
**Keywords**: Human Motion Evaluation, Biomechanical Plausibility, AI-Generated Video Benchmark, Kinematic & Kinetic Analysis  
**Web**: [https://en.papernotes.org/NeurIPS2026/human_understanding/humanscore_benchmarking_human_motions_in_generated_videos/](https://en.papernotes.org/NeurIPS2026/human_understanding/humanscore_benchmarking_human_motions_in_generated_videos/)  

## TL;DR
This paper presents HumanScore, the first systematic benchmark for evaluating the biomechanical plausibility of human motions in AI-generated videos; built upon a three-tier anatomical, kinematic, and kinetic hierarchy with six interpretable metrics across 102 standardized motion prompts, it evaluates 13 state-of-the-art video generators and exposes a clear gap between pixel-level visual realism and physical/physiological fidelity.

## Background & Motivation
Recent advances in scale and architecture have enabled modern video generation models to synthesize visually compelling scenes with realistic lighting, appearance, and camera trajectories, reaching near-saturation on prevailing benchmarks such as VBench and T2V-CompBench. Despite these pixel-level improvements, human observers can still reliably distinguish synthetic videos from real footage by examining human motion: duplicated or missing limbs, frame-to-frame stretching of bone segments, hyperextended joints, and unnatural acceleration spikes reveal a persistent gap between perceptual realism and physical or biomechanical plausibility. In human-centric applications such as entertainment, sports training, and digital avatars, the credibility of generated media hinges directly on whether human subjects move in accordance with anatomical and physical laws.

Evaluating the biomechanical fidelity of human motion in generated videos has remained an open challenge for two main reasons. First, existing video generation benchmarks (e.g., VBench, EvalCrafter, Video-Bench) primarily assess pixel fidelity, text-video alignment, or optical-flow smoothness, while distribution-level metrics such as FVD or recognizer-based Action-Score only yield coarse rankings without diagnosing specific anatomical or kinetic violations. Second, extracting 3D human structure and dynamics from monocular videos was historically brittle. However, recent breakthroughs in monocular 3D human pose and mesh recovery (such as MeTRAbs-XL and PromptHMR) have reached stable, low-error saturation on benchmarks like 3DPW, providing the necessary foundation to extract structured 3D motion from raw generated videos for fine-grained biomechanical auditing.

Capitalizing on the convergence of saturating visual metrics in video generators and mature monocular 3D human fitting, this paper translates the classical three-tier hierarchy of human biomechanics into a diagnostic evaluation suite that complements appearance-based metrics. **Core Idea: Construct HumanScore, the first biomechanics-grounded benchmark for human motions in generated videos, by curating 102 difficulty- and intensity-stratified five-attribute prompts and extracting 2D artifact detections, 3D SMPL-X meshes, and rigidity-free OpenSim skeletons to quantify six anatomical, kinematic, and kinetic dimensions via a unified frequency-severity-persistence aggregation framework.**

## Method

### Overall Architecture
The HumanScore evaluation pipeline begins with systematic motion curation and prompt engineering to query video generation models for single-person motion clips, followed by multi-modal human representation fitting and six-dimensional scoring grounded in a three-tier biomechanical hierarchy. The pipeline comprises four core components: **Stratified Motion Curation & Five-Attribute Prompt Design**, which distills a large action pool into de-duplicated prompts across varying difficulty and intensity levels; **Rigidity-Free OpenSim & 3D Mesh Joint Fitting**, which extracts per-frame anomaly boxes, 3D SMPL-X surface meshes, and unscaled OpenSim biomechanical skeletons with freely varying bone lengths; **Anatomical & Kinematic Geometric Plausibility Auditing**, which measures topological and posture violations; and **Newtonian-Surrogate Kinetic & Temporal Aggregation Scoring**, which evaluates velocity/acceleration extremes and aggregates frame-level signals into interpretable 0–100 scores.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Kinetics-700 Initial Action Pool"] --> B["Stratified Motion Curation & Five-Attribute Prompt Design<br/>Semantic de-duplication + difficulty/intensity split + 5-part prompt"]
    B -->|Query video generators| C["Rigidity-Free OpenSim & 3D Mesh Joint Fitting<br/>HADM detector + 87-keypoint free-bone OpenSim + PromptHMR mesh"]
    C --> D["Anatomical & Kinematic Geometric Plausibility Auditing<br/>(I) Extra limbs + (II) Bone length + (III) Joint RoM + (IV) Self-collision"]
    D --> E["Newtonian-Surrogate Kinetic & Temporal Aggregation Scoring<br/>(V) Kinematic extremes + (VI) Smoothness + (r, s, p) aggregation"]
    E --> F["HumanScore 6D Diagnosis & Overall Score (0~100)"]
```

### Key Designs

**1. Stratified Motion Curation & Five-Attribute Prompt Design: Eliminating semantic redundancy and generator camera/scene biases**

To prevent prompt ambiguity and mitigate model-specific biases such as moving cameras, truncated bodies, or cluttered backgrounds, HumanScore curates its motion set from the 700 categories of Kinetics-700 through a four-stage semi-automatic sifting process. First, motion names are encoded via CLIP and SBERT to compute a cosine similarity matrix, where farthest-point sampling (FPS) with a threshold of 0.8 removes near-duplicates (e.g., retaining "golf driving" while dropping "golf chipping"). Second, an LLM categorizes remaining candidates into motion families such as gait/footwork and gymnastics/calisthenics. Third, the LLM verifies broad coverage across upper-body, lower-body, full-body coordination, flips/rotations, self-contact, and object interactions, narrowing the pool to 120 candidates. Fourth, an empirical feasibility check on candidate generators with manual inspection filters out overly abstract actions, yielding 51 distinct motions evenly split across easy, medium, and hard tiers (17 each) and paired with two intensity levels (gentle and intense) for $51 \times 2 = 102$ prompts. Every prompt follows a standardized five-component template—Scene ("in an indoor studio with a neutral background"), Motion, Intensity, Detailed Description, and Camera ("A single, full-body person... Locked, static camera; the subject stays centered and unobstructed")—cleanly decoupling subject motion from camera movement.

**2. Rigidity-Free OpenSim & 3D Mesh Joint Fitting: Exposing local bone stretching and recovering anatomically accurate degrees of freedom**

Conventional sequence-level SMPL fitting enforces constant bone lengths and global scale across frames, which masks frame-to-frame limb stretching and shrinking artifacts in AI-generated videos; furthermore, standard SMPL assigns 3 rotational degrees of freedom (DoFs) uniformly to all joints, ignoring real anatomical constraints (such as 1-DoF pin joints at the knee and elbow). HumanScore addresses this via three specialized fitting branches: (1) per-frame 2D anomaly detection using HADM (a ViTDet-based detector trained on normal and anomalous human images) to identify extra hands, arms, legs, and feet; (2) per-frame 3D SMPL-X mesh recovery using PromptHMR in a Gravity-View coordinate system for 3D surface geometry; and (3) a two-stage biomechanical skeleton fitting pipeline that first predicts 87 dense 3D keypoints per frame via MeTRAbs-XL (providing at least three points per body segment to fully constrain local bone rotations) and then fits an OpenSim Rajagopal biomechanical skeleton with anatomically faithful joint DoFs (e.g., 6-DoF pelvis, 3-DoF ball-and-socket hip/shoulder, 1-DoF pin knee/ankle/elbow, 2-DoF universal wrist). Crucially, the global scale and bone-length rigidity constraints of the template skeleton are removed during optimization so bone lengths can vary freely across frames, directly exposing local stretching distortions.

**3. Anatomical & Kinematic Geometric Plausibility Auditing: Quantifying topological artifacts, bone-length drift, joint hyperextension, and mesh self-collision**

Grounded in the base (Anatomical) and middle (Kinematic) tiers of the biomechanical hierarchy, HumanScore defines four geometric metrics. At the anatomical tier, **(I) Extra Limbs** takes the maximum HADM detection confidence $M_t$ across the four anomalous limb classes at each frame and maps it through mild ($\tau_{\text{mild}}=0.005$) and severe ($\tau_{\text{severe}}=0.03$) thresholds to obtain a frame-level severity score; **(II) Bone Length** computes each bone's per-frame Euclidean length $l_b(t)$ from the rigidity-free OpenSim skeleton, measures its relative $\ell_1$ deviation from the video-wide median length $L_b = \operatorname{median}_t l_b(t)$ as $e_b(t) = |l_b(t) - L_b| / (L_b + \epsilon)$, and maps the all-bone average error $\bar{E}$ to $[0, 100]$ via $\mathrm{Score} = 100(1 - \operatorname{clip}(\bar{E}/\tau, 0, 1))$ with tolerance $\tau = 0.15$. At the kinematic tier, **(III) Joint Range of Motion (RoM)** checks each OpenSim joint angle $\theta_t^{(j,d)}$ against literature-derived physiological limits $[\theta_{\min}^{(j,d)}, \theta_{\max}^{(j,d)}]$ relaxed by a fitting tolerance $\mathrm{tol} = 15^\circ$, scaling the excess violation by half the physiological range; **(IV) Self-Collision** constructs a Bounding Volume Hierarchy (BVH) over the PromptHMR SMPL-X mesh to run fast triangle-triangle intersection tests (excluding adjacent faces sharing vertices/edges and applying non-local filters to suppress cloth contact noise), scoring the fraction of colliding faces $M_t = |F_{\text{collide}}(t)| / F$ via a double-threshold ramp between $0.01$ and $0.03$.

**4. Newtonian-Surrogate Kinetic & Temporal Aggregation Scoring: Transforming force plausibility into velocity/jerk limits with unified tri-factor aggregation**

The top tier of the biomechanical hierarchy (Kinetic correctness) ideally evaluates internal muscle forces and external contact forces, but monocular inverse dynamics is ill-posed and highly unstable during aerial or multi-contact movements. Observing that a subject's mass remains constant throughout a video, HumanScore invokes Newton's second law ($F = ma$) to transform force plausibility into checks on velocities, accelerations, and jerk. Specifically, **(V) Kinematic Extremes** computes joint angular velocities $\omega_t^{(j,d)}$ via central differences and body-segment center-of-mass linear velocities $v_t^{(s)}$ via forward kinematics (FK), normalizing excess violations against biomechanical capability limits $\omega_{j,d}^{\max}$ and $v_s^{\max}$; **(VI) Motion Smoothness** takes central differences of angular velocities to obtain angular accelerations $\alpha_t^{(j,d)}$ and accumulates squared angular jerk over a short temporal window $\mathcal{W}(t)$ as local energy $E_J^{(j,d)}(t) = \sum_{u \in \mathcal{W}(t)} (J_u^{(j,d)})^2$, penalizing spikes that exceed physiological acceleration and jerk limits $\alpha_{j,d}^{\max}$ and $\mathcal{J}_{j,d}^{\max}$. To aggregate per-frame binary violation flags $b_t \in \{0, 1\}$, frame-level severity $m_t \in [0, 1]$, and the longest consecutive abnormal segment length $L_{\max}$ across a $T$-frame video, the metrics share a unified **frequency ($r$) – severity ($s$) – persistence ($p$)** formulation:

$$r = \frac{1}{T}\sum_{t=1}^{T} b_t, \quad s = \frac{\sum_{t=1}^{T} m_t}{\max\bigl(1, \sum_{t=1}^{T} b_t\bigr)}, \quad p = \frac{L_{\max}}{T}, \quad \mathrm{Score} = 100\,\bigl(1 - (\alpha r + \beta s + \gamma p)\bigr)$$

where the default weights are $\alpha = 0.5, \beta = 0.3, \gamma = 0.2$. Incorporating $p = L_{\max}/T$ explicitly captures temporally persistent artifacts (such as motion-blur ghosting or sustained interpenetration), mapping all metrics onto an interpretable $[0, 100]$ scale.

## Key Experimental Results

### Main Results
The authors benchmark 13 state-of-the-art video generation models (9 proprietary systems and 4 open-source models) across all 102 prompts, alongside curated real-world videos (Real Videos) as an upper-bound reference. Table 1 summarizes the complete HumanScore leaderboard (higher scores indicate better biomechanical validity):

| Model Type / Name | (I) Extra Limbs | (II) Bone Length | Anatomy Avg | (III) Joint RoM | (IV) Self-Collision | Kinematic Avg | (V) Kinematic Extremes | (VI) Motion Smoothness | Kinetic Avg | Overall |
|--------|------|------|----------|------|------|------|------|------|------|------|
| **Real Videos (Upper-bound Reference)** | **100.0** | 92.0 | **96.0** | **89.6** | 89.1 | **89.4** | **99.0** | **96.2** | **97.6** | **94.3** |
| **Proprietary: Seedance 1.0 Pro fast** | 94.2 | 93.6 | 93.9 | 83.6 | 85.8 | 84.7 | 94.5 | 94.2 | 94.3 | **91.1** |
| **Open-source: HunyuanVideo 1.5** | 95.6 | **94.9** | **95.3** | 80.8 | 85.2 | 83.0 | 95.1 | 94.8 | 94.9 | **91.1** |
| **Proprietary: KlingAI 2.5 Turbo Pro** | 89.3 | 92.6 | 91.0 | 82.4 | **90.3** | **86.4** | **95.2** | **94.9** | **95.1** | 90.8 |
| **Proprietary: Ray 3.0** | 80.5 | 92.8 | 86.7 | 76.0 | 89.0 | 82.5 | 93.9 | 93.6 | 93.8 | 87.7 |
| **Open-source: Kandinsky 5.0 pro** | 81.8 | 91.6 | 86.7 | 75.7 | 85.6 | 80.7 | 92.8 | 91.4 | 92.1 | 86.5 |
| **Proprietary: Sora-2** | 91.9 | 89.7 | 90.8 | 72.5 | 83.8 | 78.2 | 90.9 | 87.9 | 89.4 | 86.1 |
| **Open-source: Wan 2.2** | **96.1** | 91.9 | 94.0 | 71.8 | 85.7 | 78.8 | 87.9 | 83.3 | 85.6 | 86.1 |
| **Proprietary: Veo 3.1 fast** | 78.4 | 90.8 | 84.6 | 72.0 | 87.5 | 79.8 | 93.8 | 92.8 | 93.3 | 85.9 |
| **Proprietary: Hailuo 02** | 85.6 | 92.5 | 89.1 | 71.3 | 82.8 | 77.1 | 91.9 | 90.6 | 91.2 | 85.8 |
| **Proprietary: PixVerse 5.5** | 82.9 | 91.0 | 87.0 | 71.3 | 85.9 | 78.6 | 91.3 | 90.7 | 91.0 | 85.5 |
| **Proprietary: Wan 2.6** | 85.8 | 93.3 | 89.6 | 68.1 | 87.9 | 78.0 | 88.6 | 84.9 | 86.8 | 84.8 |
| **Proprietary: Pika v2.2** | 86.0 | 90.3 | 88.2 | 67.0 | 82.5 | 74.8 | 83.1 | 80.6 | 81.8 | 81.6 |
| **Open-source: CogVideoX-5B** | 88.5 | 59.1 | 73.8 | 58.9 | 69.7 | 64.3 | 80.1 | 92.5 | 86.3 | 74.8 |

### Ablation Study
To examine how HumanScore relates to appearance-based metrics and to verify pipeline robustness, the authors compute Spearman rank correlations against VBench evaluation axes (Table 2) and test sensitivity to pose estimators, tolerance scales, hyperparameter weights $(\alpha, \beta, \gamma)$, and human preference annotations (~1,200 pairwise responses from AI and biomechanics researchers):

| HumanScore Tier / Validation Axis | vs. VBench Imaging Quality | vs. VBench Aesthetic Quality | vs. VBench Subject Consistency | Key Analytical Conclusion |
|------|---------|---------|---------|------|
| **Anatomy Correctness** | 0.669 | 0.679 | 0.808 | Moderately to strongly correlated with subject consistency, though appearance metrics still miss subtle limb duplications and local bone stretching |
| **Kinematic Correctness** | **0.927** | **0.898** | **0.962** | Strongly correlated with VBench visual axes, indicating severe geometric pose distortions often co-occur with visual degradation |
| **Kinetic Correctness** | **0.349** | **0.328** | **0.186** | **Weakly correlated** ($0.186 \sim 0.349$), proving that appearance and consistency metrics fail to capture velocity spikes and acceleration jitter |
| **Human Preference & Pipeline Robustness** | — | — | — | Spearman $\rho$ close to 1.0 with ~1,200 human preference win ratios; rankings remain invariant when swapping in PromptHMR / temporally filtered MeTRAbs or sweeping $(\alpha,\beta,\gamma)$ |

### Key Findings
- **Open-source and proprietary leaders tie at the top, but a clear gap to real human motion persists**: Seedance 1.0 Pro fast and open-source HunyuanVideo 1.5 co-lead overall at 91.1, followed closely by KlingAI 2.5 Turbo Pro (90.8). However, every generator trails Real Videos (94.3), especially on Joint RoM (III), where the best generator scores 83.6 versus 89.6 for real footage, highlighting joint hyperextension and impossible flexion as universal bottlenecks.
- **Models exhibit distinct trade-offs across biomechanical dimensions**: HunyuanVideo 1.5 (95.3 Anatomy) and Wan 2.2 (94.0 Anatomy) excel at preserving skeletal topology and bone lengths, whereas KlingAI leads on Kinematic (86.4) and Kinetic (95.1) correctness. Models attempting highly dynamic actions often sacrifice bone-length stability (e.g., CogVideoX-5B drops to 59.1 on bone length) or temporal smoothness, while conservative models achieve smoother kinetics by under-actuating motions.
- **Appearance-centric benchmarks are blind to kinetic implausibility**: Table 2 reveals that Kinetic Correctness correlates poorly with VBench Subject Consistency ($\rho = 0.186$) and Aesthetic Quality ($\rho = 0.328$). Videos that look sharp frame by frame still suffer from non-human velocity spikes and jerk discontinuities.
- **Prompt engineering alone cannot solve biomechanical failures**: While the five-attribute prompt template stabilizes camera views and framing, model scores consistently degrade as motion difficulty increases from easy to medium and hard (e.g., ballet, slacklining, high jump) and from gentle to intense regimes.

## Highlights & Insights
- **Turning a reconstruction regularizer into an artifact probe by removing rigidity**: Standard 3D pose estimators enforce constant bone lengths to regularize noisy observations. By intentionally stripping the global scale and bone-length rigidity constraints when fitting 87 dense MeTRAbs-XL keypoints to OpenSim, the authors cleverly repurpose the fitting residual into a direct detector of segment-wise stretching in generated videos.
- **Bypassing ill-posed monocular inverse dynamics via Newton's second law**: As documented in Appendix 0.F.3, directly estimating joint torques via force-plate surrogates and inverse dynamics fails on complex non-periodic actions due to force-partition errors. Leveraging constant body mass ($F=ma$) to evaluate angular/linear velocity limits and windowed jerk energy achieves physically grounded kinetic auditing without fragile contact-force heuristics.
- **Transferable "Frequency–Severity–Persistence" ($r, s, p$) temporal aggregation**: Combining violation rate $r$, conditional mean severity $s$, and longest consecutive abnormal span $p = L_{\max}/T$ cleanly separates isolated single-frame estimator noise from persistent generative artifacts. This formulation is directly transferable to trajectory plausibility evaluation in autonomous driving, robot motion generation, and 4D dynamic scene synthesis.

## Limitations & Future Work
- **Dependence on upstream monocular 3D pose and mesh estimators**: Because monocular 3D reconstruction suffers from depth ambiguity, self-occlusion, and motion blur, estimator noise introduces mild apparent violations even on real videos (yielding 94.3 overall and 89.4 on kinematics rather than 100). Fortunately, HumanScore's modular design allows drop-in upgrades as 4D human reconstruction advances.
- **Omission of foot-ground contact physics and multi-person interactions**: Appendix 0.F.3 details why three candidate metrics—Foot-Ground Contact, Inverse Dynamics torques, and Center-of-Mass (CoM) vs. Support Polygon stability—were excluded (due to single-view depth noise and confounding dynamic actions like jumping/running that intentionally leave the support polygon). Extending biomechanical evaluation to foot skating, multi-person interactions, and object contact mechanics remains an important future direction.
- **From post-hoc evaluation to biomechanical reward optimization**: HumanScore is currently used purely as an evaluation benchmark; converting its six anatomical, kinematic, and kinetic violation signals into differentiable losses or RL reward functions (e.g., for DPO or GRPO post-training) is a promising path toward physically grounded video generation.

## Related Work & Insights
- **vs VBench / EvalCrafter / T2V-CompBench**: Prevailing video generation benchmarks focus on pixel quality, compositional text alignment, or general optical-flow smoothness; HumanScore targets the fine-grained anatomical topology, joint DoF limits, and Newtonian dynamics of human subjects, uncovering kinetic failures that visual metrics miss.
- **vs Parametric 3D Motion Generation Benchmarks (SMPL-based MDM / MotionGPT suites)**: 3D motion generators trained on MoCap data output parametric SMPL sequences with fixed bone lengths and valid topology by construction; HumanScore evaluates unconstrained RGB videos from pixel-level generators, where extra limbs, bone stretching, and mesh self-penetration frequently occur.
- **vs HADM / PromptHMR / MeTRAbs-XL**: These works provide standalone perception models for 2D human artifact detection, gravity-aligned 3D mesh recovery, and dense 3D keypoint estimation; HumanScore integrates them with the OpenSim Rajagopal biomechanical rig and literature-derived physiological bounds to form an interpretable diagnostic system.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Introduces the first OpenSim-grounded three-tier biomechanical benchmark for generated videos, featuring clever designs like rigidity-free bone fitting and Newtonian kinetic surrogates.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 13 proprietary and open-source generators against real videos over 102 prompts, backed by 1,200 human preference responses, VBench correlation studies, estimator/hyperparameter sensitivity analyses, and transparent ablations of alternative and excluded metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear hierarchical structure, rigorous mathematical definitions, and candid discussion of engineering trade-offs in both the main text and appendices.
- Value: ⭐⭐⭐⭐⭐ Provides an essential diagnostic tool for human-centric video generation and lays the groundwork for biomechanically aligned generative models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ELMA: Benchmarking Anaphoric Compositions for Long-Term Text-to-Motion Generation](https://en.papernotes.org/NeurIPS2026/human_understanding/elma_benchmarking_anaphoric_compositions_for_long-term_text-to-motion_generation/)
- [\[ECCV 2026\] DiffProxy: Multi-View Human Mesh Recovery via Diffusion-Generated Dense Proxies](https://en.papernotes.org/ECCV2026/human_understanding/diffproxy_multi-view_human_mesh_recovery_via_diffusion-generated_dense_proxies/)
- [\[AAAI 2026\] Generating Attribute-Aware Human Motions from Textual Prompt](../../AAAI2026/human_understanding/generating_attribute-aware_human_motions_from_textual_prompt.md)
- [\[CVPR 2026\] Towards Storytelling Animations: Joint Synthesis of Human and Camera Motions](../../CVPR2026/human_understanding/towards_storytelling_animations_joint_synthesis_of_human_and_camera_motions.md)
- [\[ICLR 2026\] QuaMo: Quaternion Motions for Vision-based 3D Human Kinematics Capture](../../ICLR2026/human_understanding/quamo_quaternion_motion_kinematics.md)

</div>

<!-- RELATED:END -->

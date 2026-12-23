---
title: >-
  [Paper Note] Grounding What Shapes the Plan: Rethinking Groundedness for Physical Intelligence in Autonomous Driving
description: >-
  [ICLR 2027][Autonomous Driving][Grounded Planning] GroundAct binds reasoning entity references to addressable continuous entity states and applies interaction-driven selective residual correction to a flow-matching planner, allowing a 3.9B model to rival or surpass a 34B driving foundation model across open- and closed-loop benchmarks.
tags:
  - ICLR 2027
  - Autonomous Driving
  - Grounded Planning
  - Vision-Language-Action
  - Flow Matching
date: 2026-12-19
content_hash: ced9a55736df96ff
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/autonomous_driving/grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/autonomous_driving/grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence/) for clean math rendering, diagrams, and cross-venue search.

# Grounding What Shapes the Plan: Rethinking Groundedness for Physical Intelligence in Autonomous Driving

**Conference**: ICLR 2027  
**arXiv**: [2610.07521](https://arxiv.org/abs/2610.07521)  
**OpenReview**: [https://openreview.net/forum?id=nYiGxv1qqJ](https://openreview.net/forum?id=nYiGxv1qqJ)  
**Area**: Autonomous Driving  
**Keywords**: Autonomous Driving, Grounded Planning, Entity Referencing, Vision-Language-Action Model, Flow Matching  
**Web**: [https://en.papernotes.org/ICLR2027/autonomous_driving/grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence/](https://en.papernotes.org/ICLR2027/autonomous_driving/grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence/)  

## TL;DR
This paper introduces GroundAct, a grounded planning framework for autonomous driving that uses a Token-as-Reference interface to bind planning-critical entities mentioned during discrete reasoning directly to addressable continuous states, and refines a flow-matching trajectory generator exclusively through the predicted physical interactions of those referenced entities, enabling a 3.9B model to rival or outperform the 34B Alpamayo 2 Super across open-loop and closed-loop benchmarks.

## Background & Motivation
Recent autonomous-driving vision-language-action (VLA) models increasingly ground their reasoning in causal chains (such as Alpamayo-R1), explicit spatial coordinates or bounding boxes (such as SpanVLA and AutoVLA), or predicted future frames and latent dynamics (such as FSDrive, LCDrive, and DynVLA). While these designs improve how faithfully a model explains a driving scene and its high-level intent, they share a single interface paradigm that the authors term Token-as-Content: whatever information is grounded gets serialized into generated text, visual, or latent tokens and is then consumed passively as ordinary context by subsequent reasoning or action heads.

This interface leaves a critical gap unresolved: in driving, reasoning is not the final output—the physical trajectory is. The authors' audit on PAI-AV* safety-critical scenarios reveals a substantial Grounding-to-Plan Transfer Gap, where models still collide even when their causal, semantic, or spatiotemporal grounding is completely correct. The underlying tension is that identical, accurately grounded reasoning traces (for instance, deciding to yield to a merging vehicle) can demand drastically different speed profiles depending on exact physical distances and relative velocities; flattening continuous entity states into discrete content tokens breaks the explicit physical link between what reasoning identifies as critical and how the downstream action generator refines the trajectory.

Viewed through physical intelligence, the ego vehicle operates in a world of physical entities and their interactions, where executing a maneuver depends on exact entity geometry and motion relative to the ego path. GroundAct therefore adopts the physical entity as the shared grounding unit across reasoning and planning: instead of serializing geometry into text, reasoning selects key entities via lightweight symbolic references that keep their continuous states addressable all the way into iterative action refinement. **Core idea: establish grounded planning via GroundAct, pairing a Token-as-Reference interface that keeps reasoning-selected continuous entity states addressable with an interaction-driven selective residual correction pathway on a flow-matching planner.**

## Method

### Overall Architecture
GroundAct pairs a Qwen3-VL-2B multimodal reasoning backbone (2.1B parameters) with a flow-matching continuous action expert (1.8B parameters), totaling 3.9B parameters. Given four temporally ordered front-wide camera frames and driving context, the model first aggregates an addressable pool of continuous entity states during multimodal prefill. During autoregressive reasoning, the Token-as-Reference interface interleaves ordinary text with entity-reference tokens that dynamically bind selected traffic participants to their continuous prefill states. Finally, during continuous planning, the action expert retains the full scene context while routing only the referenced entity states into an explicit physical interaction and risk-gated residual correction pathway, iteratively refining the base velocity field to produce a 6.4 s (64-step, 10 Hz) trajectory.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["4 Front-Wide Frames + Driving Context"] --> B["Prefill-Time Entity Representation<br/>64 learnable queries aggregate continuous state pool"]
    B --> C["Token-as-Reference Reasoning Interface<br/>Gated pointer emits entity refs and resolves states"]
    C -->|Referenced entity set + reasoning context| D["Interaction-Driven Selective Correction<br/>Flow-matching base field + clearance + gated residual"]
    D --> E["Refined 6.4 s Driving Trajectory"]
```

### Key Designs

**1. Prefill-Time Entity Representation: encoding scene entities as addressable continuous states**

For discrete reasoning and continuous planning to act on the exact same physical participant, the model needs an internal continuous representation aligned with each object in the scene. GroundAct appends $K=64$ learnable entity query tokens to the multimodal prefill so they attend over temporal visual features and driving context; the Transformer's final hidden states at these query positions form the scene's entity state pool $\mathcal{M}=\{M_i\}_{i=1}^K$.

Each slot index $i$ is scene-local, meaning the same slot can represent different objects across scenes. To anchor these states in physical geometry, prediction heads decode an object class (including a null class) and an oriented BEV bounding box from each $M_i$, supervised via one-to-one Hungarian matching against 3D ground-truth annotations. Downstream modules can thus reference slot $i$ to access rich continuous perception features without serializing coordinates into language.

**2. Token-as-Reference Reasoning Interface: linking discrete reasoning and continuous states via bidirectional pointers**

In Token-as-Content pipelines, mentioning a critical vehicle in text either discards fine-grained geometry or fails to mark which object must constrain the trajectory. GroundAct binds each slot to a lightweight symbolic reference token $e_i = \langle|\text{entity } i|\rangle$. Inspired by gated pointer-generator networks, at each decoding step $t$ a scalar gate $\pi_t = \sigma(g(h_t))$ splits probability mass between the standard vocabulary and entity references, while a cosine-similarity pointer over non-null entity states selects the specific referent:

$$
p(y_{t+1}=e_i \mid h_t, \mathcal{M}) = \pi_t \,\operatorname{softmax}_i\!\left[\tau \cos(W_q h_t, W_k M_i)\right]
$$

This cleanly separates when to refer from which entity to select within a single next-token distribution. Equally important is reference consumption: when $e_i$ is emitted, the model resolves it by reading the original prefill state $M_i$ directly from $\mathcal{M}$, projecting it via $P(M_i)$ with the slot base embedding $b_i$, and interpolating it with a shared reference embedding $b_{\mathrm{ref}}$ as the next decoder input. Both subsequent reasoning steps and the downstream planner therefore read the exact same physical state $M_i$.

**3. Interaction-Driven Selective Correction: refining the evolving proposal using only referenced entity interactions**

Identifying a critical entity does not prescribe a fixed maneuver on its own—whether the ego vehicle must brake or nudge laterally depends on where its current candidate trajectory is heading. GroundAct's base action expert is a conditional flow-matching generator conditioned on the full VLM context that integrates a learned vector field over 10 solver steps. At each step $k$, the current flow state $x^{(k)}$ and base velocity $v_{\mathrm{base}}^{(k)}$ are extrapolated and decoded via vehicle dynamics into the current ego proposal $\hat{P}^{(k)}$. Only the reasoning-referenced entities $\mathcal{R}(r)$ enter explicit physical modeling, where proposal-relative interaction features $C_i^{(k)}$ (implemented by predicting proposal-relative clearance from the four observed frames, $\hat{P}^{(k)}$, and valid referenced entity states) are evaluated against the evolving trajectory.

A permutation-invariant set encoder aggregates the referenced states and interaction features into $z_{\mathcal{R}}^{(k)}$, and a residual adapter $R_\phi$ predicts a velocity-field correction gated by $\gamma^{(k)}$:

$$
v_{\mathrm{GroundAct}}^{(k)} = v_{\mathrm{base}}^{(k)} + \gamma^{(k)}\, R_\phi\!\left(x^{(k)}, v_{\mathrm{base}}^{(k)}, z_{\mathcal{R}}^{(k)}\right)
$$

Here $\gamma^{(k)}$ combines a binary risk latch (activated once predicted overlap occurs and held for the remaining solver steps) with a flow-time schedule. When no valid entity is referenced or no risk is triggered, the correction pathway is bypassed and the base field is preserved verbatim; when risk is detected, the residual updates dynamically as the proposal evolves, repairing unsafe trajectories without unnecessarily perturbing already-safe plans.

### Loss & Training
GroundAct is trained across eight decoupled optimization intervals on 140.5K PAI-AV samples using 32 NVIDIA A100-80GB GPUs so that downstream adaptation preserves upstream physical alignment:

- **Entity state learning**: Entity queries and 3D heads are first warmed up with frozen backbones, followed by joint adaptation of the backbones and heads using focal classification loss, 6-DoF oriented BEV box $L_1$ loss, and language modeling loss: $\mathcal{L}_{\mathrm{entity}} = \lambda_{\mathrm{cls}}\mathcal{L}_{\mathrm{cls}} + \lambda_{\mathrm{box}}\mathcal{L}_{\mathrm{box}} + \lambda_{\mathrm{LM}}\mathcal{L}_{\mathrm{LM}}$.
- **Physical reference learning**: Offline annotations link referring expressions in reasoning traces to physical objects; at every training pass, targets are dynamically rematched to class-consistent slots within a 2 m BEV center-distance threshold so the model learns physical correspondence rather than fixed slot IDs. Pointer projections and address feedback projection are aligned first, then decoder adaptation optimizes masked text/discrete-action cross-entropy, pointer association loss $\mathcal{L}_{\mathrm{assoc}}$, and class-balanced gate loss $\mathcal{L}_{\mathrm{gate}}$.
- **Action expert & residual distillation**: The base action expert is trained via conditional flow matching (sampling flow time from a transformed Beta distribution $s = 0.999(1-B)$) and then frozen. After supervising the physical prediction head (with higher weight near contact), offline teacher trajectories are screened from frozen-planner candidates requiring at least 0.5 m target-clearance gain, $\ge 95\%$ retained progress, removal of any target overlap, and zero newly introduced overlaps. The residual adapter is distilled with $(\lambda_{\mathrm{field}}, \lambda_{\mathrm{raw}}, \lambda_{\mathrm{step}}, \lambda_{\mathrm{off}}, \lambda_{\mathrm{smooth}}, \lambda_{\mathrm{norm}})=(1, 0.25, 2, 0.1, 0.01, 0.001)$, where $\mathcal{L}_{\mathrm{off}}$ penalizes nonzero raw adapter outputs in risk-inactive states to encourage safe-plan preservation.

## Key Experimental Results

### Main Results
Open-loop evaluation spans PAI-AV Normal (4K), OOD (290), and high-risk PAI-AV* Safety-Critical (512), averaging metrics over six 6.4 s candidate trajectories per sample. FSDrive†, AutoVLA†, and SpanVLA† are matched controls re-implemented on the same Qwen3-VL-2B backbone and 140.5K training split without RL.

| Model | Size | Mode | Normal ADE 6.4s (m)↓ | Normal Coll 5.0s (%)↓ | OOD ADE 6.4s (m)↓ | OOD Coll 5.0s (%)↓ | Safety ADE 6.4s (m)↓ | Safety Coll 5.0s (%)↓ | Safety Off-road 5.0s (%)↓ |
|-------|------|------|----------------------|-----------------------|-------------------|--------------------|----------------------|-----------------------|---------------------------|
| FSDrive† | 2.1B | Discrete | 3.112 | 10.721 | 3.404 | 20.469 | 3.823 | 20.161 | 28.394 |
| AutoVLA† | 2.1B | Discrete | 2.848 | 9.014 | 3.096 | 14.170 | 3.027 | 14.290 | 17.383 |
| LCDrive | 0.6B | Discrete | 2.615 | 9.100 | 3.268 | 17.353 | 2.633 | 12.370 | 9.668 |
| SpanVLA† | 3.8B | Discrete | 2.844 | 8.339 | 3.167 | 14.232 | 3.182 | 15.625 | 17.643 |
| Alpamayo 1.5 | 10B | Continuous | 3.647 | 12.806 | 3.528 | 21.848 | 5.396 | 29.460 | 37.402 |
| Alpamayo 2 Super | 34B | Continuous | 2.214 | **5.473** | 2.601 | **8.864** | **2.491** | 7.420 | 7.585 |
| **GroundAct (Ours)** | 3.9B | Discrete | **2.091** | 5.967 | **2.540** | 11.923 | 2.506 | **7.096** | **6.868** |
| **GroundAct (Ours)** | 3.9B | Continuous | 2.210 | 6.873 | 2.680 | 10.861 | 2.501 | 9.668 | 8.496 |

Closed-loop evaluation runs one rollout per scene across 913 scenes in AlpaSim (`public_2601`) using each model's representative generation mode:

| Model | Params | Progress ↑ | At-fault Coll ↓ | Off-road ↓ | Wrong lane ↓ | Dist. to GT Traj (m) | Min. Obstacle Dist (m) |
|-------|--------|------------|-----------------|------------|--------------|----------------------|------------------------|
| FSDrive† | 2.1B | 0.604 | 0.193 | 0.271 | 0.210 | 2.577 | 4.447 |
| Alpamayo-R1 | 10B | 0.682 | 0.156 | 0.189 | 0.295 | 2.781 | 4.649 |
| AutoVLA† | 2.1B | 0.706 | 0.118 | 0.185 | 0.211 | 2.544 | 3.989 |
| LCDrive | 0.6B | 0.639 | 0.259 | 0.263 | **0.189** | 2.825 | 3.871 |
| Alpamayo 1.5 | 10B | 0.682 | 0.166 | 0.155 | 0.297 | 2.843 | 4.407 |
| SpanVLA† | 3.8B | 0.696 | 0.156 | 0.184 | 0.207 | 2.896 | 3.794 |
| Alpamayo 2 Super | 34B | 0.713 | **0.084** | **0.147** | 0.220 | 2.799 | 3.721 |
| **GroundAct (Ours)** | 3.9B | **0.752** | 0.105 | 0.153 | 0.207 | 2.511 | 3.641 |

### Ablation Study
Progressive component ablation on PAI-AV* Safety-Critical (continuous generation), enabling spatial entity grounding (Ground), entity-referenced reasoning (Reference), and interaction-driven correction (Act):

| Config | ADE 2.5s (m)↓ | ADE 6.4s (m)↓ | Coll 2.5s (%)↓ | Coll 5.0s (%)↓ | Off-road 2.5s (%)↓ | Off-road 5.0s (%)↓ |
|--------|---------------|---------------|----------------|----------------|--------------------|--------------------|
| VLM backbone | 0.551 | 3.498 | 1.465 | 17.741 | 2.637 | 19.857 |
| + Spatial grounding (Ground) | 0.479 | 2.985 | 1.237 | 13.639 | 1.855 | 17.415 |
| + Grounded reasoning (Ground + Ref) | 0.463 | 2.581 | 0.716 | 11.979 | 1.302 | 12.988 |
| **GroundAct (Ground + Ref + Act)** | **0.431** | **2.501** | **0.488** | **9.668** | **1.042** | **8.496** |

Reference-to-action dependence audit (collision-rate increase in percentage points relative to full GroundAct when removing or replacing referenced entities):

| Reference Intervention | PAI-AV* Safety Coll Δ | PAI-AV OOD Coll Δ | Note |
|------------------------|-----------------------|-------------------|------|
| No reference | +4.54 pp | +7.03 pp | Bypasses residual correction, reverting to base planner |
| Matched distractor | +3.15 pp | +7.67 pp | Same-class entity at similar distance with $\ge 1$ m base clearance |
| Nearest entity | +1.43 pp | +2.61 pp | Heuristic selection of closest entity |
| Highest predicted risk | +1.26 pp | +1.51 pp | Heuristic selection of entity with highest predicted risk |

### Key Findings
- **Monotonic gains across all three stages, with interaction correction driving the largest safety drop**: Adding interaction-driven correction (Act) on top of Ground + Ref reduces 5.0 s collision rate by 2.311 pp (11.979% → 9.668%) and 5.0 s off-road rate by 4.492 pp (12.988% → 8.496%), confirming that explicit physical interaction is what turns grounded reasoning into safer trajectories.
- **Closed-loop safety is achieved without overly conservative driving**: On AlpaSim, GroundAct is the only model in the top two across Progress and all three safety metrics (leading Progress at 0.752 vs. 0.713 for the 34B RL-tuned Alpamayo 2 Super), while staying closest to the GT trajectory (2.511 m) and maintaining the tightest minimum obstacle clearance (3.641 m).
- **Selective correction preserves most safe plans but carries a small regression rate**: Among initially safe base plans, 53.9% remain bit-for-bit identical (0 m deviation) and 70.4% stay within 3 m over 6.4 s, though 2.2% transition from safe to unsafe (collision or off-road).
- **Strong improvements in reasoning-action alignment and 3D perception**: Meta-action alignment F1 between reasoning and predicted/GT trajectories reaches 68.44% and 73.79%, substantially outperforming Alpamayo 1.5 (51.61%–55.98% and 58.48%–58.52%). On BEV detection and referencing, GroundAct attains 35.96% mAP and 75.20% Critical mIoU, surpassing fine-tuned dedicated detectors like PETRv2 (31.27% mAP, 70.29% Critical mIoU).
- **Modest latency overhead**: On a single NVIDIA A100-80GB GPU without inference optimization, end-to-end latency is 1.10 ± 0.19 s, adding 0.22 s over the 0.88 ± 0.14 s VLM backbone.

## Highlights & Insights
- **Sharp diagnosis of the Grounding-to-Plan Transfer Gap**: Rather than assuming better chain-of-thought explanations automatically yield better driving, the authors directly audit collision rates conditioned on correctly grounded reasoning and show how identical reasoning traces require incompatible speed profiles under different physical geometries.
- **Clean neuro-symbolic bridging via Token-as-Reference**: Decoupling discrete reasoning from continuous entity states through a gated pointer and direct prefill-state resolution avoids lossy text serialization of 3D geometry, keeps reasoning and planning anchored to the exact same physical referent, and uses reasoning to allocate explicit interaction computation only to critical entities.
- **Risk-gated residual correction in flow-matching velocity space**: Modifying a frozen flow-matching planner's vector field using entity-level interaction features—combined with a risk latch and $\mathcal{L}_{\mathrm{off}}$ preservation penalty—repairs hazardous interactions while largely leaving safe base behavior untouched. This "symbolic reference → continuous state lookup → gated vector-field residual" pattern transfers naturally to robotic manipulation and multi-agent embodied VLA policies where language-selected objects or obstacles must constrain continuous diffusion/flow policies.

## Limitations & Future Work
- **Stale references under occlusion or fast dynamics**: Because correction acts only on entities referenced at planning time, newly emerging occluded pedestrians or rapidly moving actors during execution leave the refinement pathway without up-to-date referents; anticipatory reasoning that predicts future critical entities is a key next step.
- **Offline teacher screening and train-test interaction mismatch**: Residual distillation uses ground-truth-derived interaction features and offline-screened teachers, whereas inference relies on predicted clearances, which likely contributes to the 2.2% safe-to-unsafe regression rate; online RL or closed-loop fine-tuning could close this gap.
- **Real-time latency and heuristic-selection boundary**: Unoptimized 1.10 s inference latency is too slow for high-frequency control (motivating TensorRT compilation or decoupling ~1 Hz grounded planning from a faster low-level controller). Moreover, the authors note that while Table 4(a) confirms references are consequential, it does not conclusively establish that reasoning-based selection dominates all heuristic selectors across every setting, and closed-loop tests use single-rollout front-wide 4-frame inputs.

## Related Work & Insights
- **vs Alpamayo-R1 / Alpamayo 2 Super (causal Token-as-Content VLAs)**: Alpamayo models encode causal chains in language and scale up with RL post-training, but lack an entity-level continuous bridge into action refinement; at 3.9B parameters without RL, GroundAct outperforms 34B Alpamayo 2 Super on closed-loop Progress (0.752 vs. 0.713), though it still trails slightly on closed-loop at-fault collision (0.105 vs. 0.084) and some continuous open-loop metrics.
- **vs FSDrive / LCDrive / AutoVLA / SpanVLA (spatiotemporal & semantic Token-as-Content VLAs)**: These methods serialize future frames, latent dynamics, or semantic boxes into the token stream; under matched Qwen3-VL-2B backbones and 140.5K training data, GroundAct outperforms or ties every matched control across open- and closed-loop metrics.
- **vs UniAD / GameFormer (interaction-aware planners) & Streaming Intent (intent-guided generative planning)**: Traditional interaction planners model all agents without open-ended reasoning selection, while Streaming Intent steers rectified flow with a single global discrete intent via CFG; GroundAct uses reasoning to select specific physical entities and applies entity-level interaction residuals directly to the evolving trajectory field.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints the grounding-to-plan transfer gap in driving VLAs and introduces a clean Token-as-Reference plus entity-level residual flow correction architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates across Normal, OOD, Safety-Critical open-loop benchmarks and 913 AlpaSim closed-loop scenes with matched controls, intervention audits, alignment, 3D perception, and latency studies, while candidly stating limitations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, tight correspondence between Figures 1–3, equations, and appendix implementation details.
- Value: ⭐⭐⭐⭐⭐ Offers a practical physical-grounding interface that generalizes beyond autonomous driving to embodied VLA planning and manipulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICCV 2025\] World4Drive: End-to-End Autonomous Driving via Intention-aware Physical Latent World Model](../../ICCV2025/autonomous_driving/world4drive_end-to-end_autonomous_driving_via_intention-aware_physical_latent_wo.md)
- [\[NeurIPS 2025\] Towards Physics-Informed Spatial Intelligence with Human Priors: An Autonomous Driving Perspective](../../NeurIPS2025/autonomous_driving/towards_physics-informed_spatial_intelligence_with_human_priors_an_autonomous_dr.md)
- [\[ICLR 2027\] GeoWAM: Visual Geometry World Action Models for Autonomous Driving](geowam_visual_geometry_world_action_models_for_autonomous_driving.md)
- [\[ICLR 2027\] Drive3R: Block-wise Streaming Geometric Foundation Models for Autonomous Driving](drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving.md)
- [\[CVPR 2026\] VGGDrive: Empowering Vision-Language Models with Cross-View Geometric Grounding for Autonomous Driving](../../CVPR2026/autonomous_driving/vggdrive_empowering_vision-language_models_with_cross-view_geometric_grounding_f.md)

</div>

<!-- RELATED:END -->

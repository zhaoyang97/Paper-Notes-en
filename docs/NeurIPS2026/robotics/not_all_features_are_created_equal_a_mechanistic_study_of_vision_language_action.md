---
title: >-
  [Paper Note] Not All Features Are Created Equal: A Mechanistic Study of Vision-Language-Action Models
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][Mechanistic Interpretability] Investigating why fine-tuned VLA policies collapse under small object displacements, this paper presents the first cross-architecture mechanistic study across six models, 420,000+ rollouts, and a physical UR10e robot. Cross-task activation injection reveals that fine-tuned VLAs execute coordinate-bound motor programs anchored to absolute workspace locations rather than semantically tracking visible objects (99.6% trajectory override in π0.5 and 50/50 empty-air grasps when displaced 10-15 cm on real hardware). Sparse autoencoder analysis establishes architecture-specific action-token pooling rules and a clear division of labor: VLM pathways select goals while expert pathways generate motor programs.
tags:
  - NeurIPS 2026
  - Robotics & Embodied AI
  - Vision-Language-Action Models
  - Mechanistic Interpretability
  - Sparse Autoencoders
  - Action Generation
  - Coordinate Binding
date: 2026-10-31
content_hash: d6ba09a555f21d99
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/not_all_features_are_created_equal_a_mechanistic_study_of_vision_language_action/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/not_all_features_are_created_equal_a_mechanistic_study_of_vision_language_action/) for clean math rendering, diagrams, and cross-venue search.

# Not All Features Are Created Equal: A Mechanistic Study of Vision-Language-Action Models

**Conference**: NeurIPS 2026  
**arXiv**: [2603.19233](https://arxiv.org/abs/2603.19233)  
**Code**: [https://github.com/CWRU-AISM/action-atlas](https://github.com/CWRU-AISM/action-atlas)  
**Project**: [https://action-atlas.com](https://action-atlas.com)  
**Area**: Robotics  
**Keywords**: Vision-Language-Action Models, Mechanistic Interpretability, Sparse Autoencoders, Motor Programs, Coordinate Binding  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/not_all_features_are_created_equal_a_mechanistic_study_of_vision_language_action/](https://en.papernotes.org/NeurIPS2026/robotics/not_all_features_are_created_equal_a_mechanistic_study_of_vision_language_action/)  

## TL;DR
Through closed-loop causal interventions, sparse autoencoders, and physical robot experiments across six VLA architectures over 420,000+ rollouts, this work provides the first mechanistic proof that fine-tuned VLA policies execute coordinate-bound motor programs anchored to absolute workspace locations rather than tracking objects, while establishing a clear functional division between VLM goal selection and motor expert execution.

## Background & Motivation
Fine-tuned Vision-Language-Action (VLA) policies demonstrate impressive proficiency on standardized manipulation benchmarks like LIBERO, frequently achieving success rates exceeding 90%. However, recent independent robustness evaluations have exposed a puzzling and severe brittleness: shifting the target object by merely a few centimeters or introducing minor non-semantic visual perturbations causes success to collapse toward zero, even while the language instruction remains unchanged and the target object sits in plain sight. This failure mode poses a fundamental mechanistic question: when a VLA policy acts, is it truly following the prompt to identify what object to manipulate in the scene, or is it blindly replaying a coordinate-bound motor program that simply hits where the training distribution placed the object?

When a VLA-controlled robot fails, practitioners currently have no principled way to diagnose the internal cause beyond behavioral observation, unlike classical robotics where kinematic and dynamic models are inspectable by design. Although mechanistic interpretability tools like Sparse Autoencoders (SAEs) and activation patching have made rapid strides in language and vision models, concurrent studies in embodied control remain confined to steering scalar kinematic variables (such as velocity or end-effector height) or individual features within single architectures. Editing isolated feature directions while holding the task fixed cannot disentangle object semantics from spatial locations, because in the learned representations of fine-tuned policies, the identity of an object and its training-time coordinates heavily co-vary.

To resolve this ambiguity, one must break the co-variation through decisive causal intervention. **Core idea: by substituting residual-stream computation wholesale via cross-task activation injection, combined with dual-pathway causal ablations and Top-K sparse autoencoders across six architectures and physical hardware, this study mechanistically proves that fine-tuned VLAs execute coordinate-bound motor programs selected by visual context, while localizing goal selection to VLM pathways and motor execution to action experts.**

## Method

### Overall Architecture
The paper develops a closed-loop interpretability pipeline that adopts rollout behavior as the ground truth for every mechanistic claim. The pipeline consists of four integrated components: first, recording residual-stream activations across all layers during successful rollouts of source task A; second, applying causal interventions—specifically cross-task activation injection and counterfactual prompting—into the forward pass of target task B to measure how injected activations steer physical trajectories; third, training Top-K Sparse Autoencoders (SAEs) on action tokens to decompose dense residual streams into monosemantic manipulation features and concept atlases; and fourth, validating the coordinate-binding hypothesis on a physical Universal Robots UR10e arm under real sensing and actuation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Baseline Rollout & Residual Stream Recording<br/>Capture layer-wise action-token hidden states H_t"] --> B["Cross-Task Causal Interventions & Probing<br/>Cross-scene residual injection + counterfactual prompts"]
    B --> C["Pathway Specialization Disentanglement<br/>VLM pathway goal selection vs expert pathway execution"]
    C --> D["Action-Token Top-K Sparse Autoencoders<br/>520+ SAE dictionaries + 79 manipulation concepts"]
    D --> E["Physical Arm Hardware Validation<br/>UR10e directed injection + 10-15cm object displacement"]
    E --> F["Action Atlas Interactive Platform<br/>Feature exploration, ablation steering & trajectory analysis"]
```

### Key Designs

**1. Cross-task activation injection: disentangling task concepts from coordinate-bound motor programs**
Single-feature ablations cannot separate an abstract object concept from a static trajectory. To isolate the two, the authors introduce cross-task activation injection. During an episode where the policy observes scene B and receives prompt B, its action residual stream is overwritten with activations recorded from task A:
$$\mathbf{H}^{B,(\ell)}_{t} \leftarrow \mathbf{H}^{A,(\ell)}_{t}, \quad \ell \in \mathcal{L}_{\text{inject}}$$
When sequence lengths differ, the intervention strictly targets the 50 action-token positions, leaving visual and language prompt tokens intact. If the network encoded an abstract semantic concept, it would re-ground the intent against scene B to manipulate task B's objects; if it encoded a coordinate-bound motor program, the arm would ignore scene B and retrace task A's trajectory in absolute 3D workspace space. To quantify trajectory dominance, the authors evaluate the override rate (OR) excluding a cosine tie-band ($|\Delta_t| \le \tau, \tau=0.05$):
$$\text{OR} = \Pr\left[\Delta_t > \tau \;\middle|\; |\Delta_t| > \tau\right], \quad \Delta_t = \cos(\mathbf{a}^{B|A\text{-inj}}_t, \mathbf{a}^A_t) - \cos(\mathbf{a}^{B|A\text{-inj}}_t, \mathbf{a}^B_t)$$
This metric directly reflects the probability of source-task motor dominance over the destination task, while norm-matched Gaussian noise controls verify that the effect is driven by directional content rather than off-manifold disruption.

**2. Pathway specialization and visual dominance: goal selection versus motor execution**
In dual- and multi-pathway VLA architectures (such as $\pi_{0.5}$, SmolVLA, and GR00T N1.5), computation splits between a vision-language backbone and an action expert. The authors demonstrate that visual context overwhelmingly dominates action generation: counterfactual prompt interventions reveal that language instructions carry behavioral weight only when the visual scene is ambiguous (such as in libero_goal); in visually unambiguous tasks (such as libero_object), nullifying or negating prompts leaves success virtually intact. Crucially, intervening on separate pathways produces asymmetric behavioral signatures: injecting the action expert causes active redirection (reaching toward wrong spatial coordinates), whereas injecting the VLM pathway causes passive stalling (timeout without committing to a reach). Furthermore, adding an instruction-difference gap vector early in the VLM pathway successfully restores goal selection under an empty prompt across four architectures, confirming that the VLM selects the goal while the expert binds it to motor coordinates.

**3. Action-token Top-K sparse autoencoders and architecture-tied pooling rules**
Standard language SAEs cannot be applied to action streams without modification because action tokens encode phase dynamics and sub-millimeter motor constraints. The authors employ Top-K SAEs with tied encoder-decoder weights and AuxK dead-neuron recycling:
$$\mathcal{L}(\mathbf{h}) = \|\mathbf{h} - \hat{\mathbf{h}}\|_2^2 + \alpha_{\text{aux}}\|\mathbf{r} - \mathbf{W}_e^\top \mathrm{TopK}_{k_{\text{aux}}}(\mathbf{z}_{\text{dead}})\|_2^2$$
Evaluating three pooling arms (per-token reconstruction, mean-pooling across action tokens, and temporal-contrastive learning) reveals that pooling preferences are tied to the action generation architecture: flow-matching ($\pi_{0.5}$) and continuous regression (OpenVLA-OFT) carry critical phase structure across action tokens, where mean-pooling collapses rollout success from 80%+ to single digits; conversely, soft-prompt flow (X-VLA) and diffusion transformers (GR00T) tolerate or favor mean-pooling, while SmolVLA is indifferent. Meanwhile, temporal-contrastive learning (T-SAE) collapses adjacent latent codes ($\cos_{\text{adj}}$ jumping from 0.86 to 0.997) across all architectures, destroying the temporal contrast necessary for policy decoders.

**4. Physical robot replication and displaced-object coordinate verification**
To ensure the findings are not artifacts of simulation physics, the authors fine-tune $\pi_{0.5}$ on a Universal Robots UR10e arm across tabletop manipulation tasks. In flow-matching policies, the physical injector reuses the source rollout's initial sampling noise $\epsilon_{\text{source}}$, eliminating the residual drift that arises when a fixed velocity field fails to cancel independent noise:
$$x_{\text{final}} = a_{\text{source}} + (\epsilon_{\text{dest}} - \epsilon_{\text{source}})$$
Directed injection redirects the physical arm from plushie-grasping to block-stacking in 26/26 trials. In a critical displaced-object test where the source object is shifted 10–15 cm, the arm reaches toward the vacated original coordinates in 50/50 trials, grasping at empty air when absent and picking up an unintended object when swapped. This provides physical ground truth that the injected computation is bound to absolute coordinates rather than tracking visual features.

### Loss & Training
SAEs are trained on 500,000 activation samples (10,000 rollouts $\times$ 50 action tokens) using Adam ($lr = 3 \times 10^{-4}$ with cosine decay, batch size 4096, 100 epochs, $k=64$). In the temporal-contrastive ablation arm (T-SAE), the objective augments reconstruction MSE with an InfoNCE contrastive loss over adjacent timesteps:
$$\mathcal{L} = \mathcal{L}_{\text{recon}} + \alpha \mathcal{L}_{\text{contr}}, \quad \mathcal{L}_{\text{contr}} = -\frac{1}{N}\sum_{i}\log\frac{\exp\left(s(z_t^i, z_{t-1}^i)/\tau\right)}{\sum_j \exp\left(s(z_t^i, z_{t-1}^j)/\tau\right)} + \text{(symmetric)}$$
with $\tau=1.0$ and $\alpha=1.0$.

## Key Experimental Results

### Main Results
The evaluation spans six architectures ($\pi_{0.5}$, OpenVLA-OFT, X-VLA, SmolVLA, GR00T N1.5, and language-free ACT) across four benchmarks (LIBERO, MetaWorld, SimplerEnv, ALOHA) over 420,000+ rollouts.

The table below summarizes cross-task activation injection across the six models, reporting destination task success (Dst. SR) and override rate (OR):

| Model | Parameters & Paradigm | Pair Count ($n$) | Destination Success (Dst. SR) | Override Rate (OR) | Trajectory Behavior |
|---|---|---|---|---|---|
| $\pi_{0.5}$ | 3B (Flow-Matching, Dual) | 1,968 | 2.6% | **99.6%** [99.2, 99.8] | Source trajectory dominates; absolute coordinate lock |
| OpenVLA-OFT | 7B (Cont. L1 Regression) | 1,079 | 5.0% | **96.4%** [94.8, 97.5] | Override exceeds 90.8% across all suites |
| X-VLA | 1B (Soft-Prompt Flow) | 3,150 | 0.0% | **99.8%** | Destination task fully suppressed; follows source path |
| SmolVLA | 450M (Interleaved Dual) | 720 | 0.0% | **52.1%** | Attenuated by fusion; expert-layer override reaches 78.6% |
| GR00T N1.5 | 3B (DiT-Eagle-VL-SA) | 270 | 0.0% | **57.0%** | DiT layers show moderate source-dominant displacement |
| ACT (Control) | 80M (CVAE, Vision-Only) | 10 | 70.0% | **0.0%** | Invariant across tasks; acts as an identity control |

Physical cross-task injection results on the Universal Robots UR10e hardware are summarized below:

| Condition | Blocks Program under Plushie Prompt | Plushie Program under Blocks Prompt | Physical Finding |
|---|---|---|---|
| Directed Injection | **26/26 (100.0%)** | **18/26 (69.2%)** | Program execution successfully redirected to non-prompted task |
| No-Injection Floor | 0/24 (0.0%) | 0/25 (0.0%) | Strictly executes prompted scene task |
| Norm-Matched Random Noise | 0/25 (0.0%) | 1/23 (4.3%) | Incoherent motion; zero task override |
| 10–15 cm Object Displacement | **25/25 grasp empty air** | **25/25 release at empty position** | **50/50** executions strictly anchored to recorded absolute coordinates |

### Ablation Study
The table below compares rollout success when reconstructing policy activations through the three SAE pooling arms across five architectures:

| Model (Pathway) | Layers ($L$) | Uninjected Baseline | Per-Token SAE | Temporal SAE (T-SAE) | Mean-Pool SAE | Preferred Pooling Regime |
|---|---|---|---|---|---|---|
| $\pi_{0.5}$ (Expert) | 18 | 89.9% | **81.3%** | 71.5% | 3.3% | **Per-Token Required** (mean-pool collapses) |
| OpenVLA-OFT | 32 | 95.4% | **80.1%** | 46.2% | 7.3% | **Per-Token Required** (mean-pool collapses) |
| X-VLA (Transformer) | 24 | 95.2% | 50.6% | 23.5% | **80.4%** | **Mean-Pool Preferred** |
| GR00T N1.5 (DiT) | 16 | 83.9% | 80.0% | 76.2% | **82.6%** | **Mean-Pool Preferred / Tolerant** |
| SmolVLA (Expert) | 32 | 67.3% | **67.2%** | 35.1% | 66.4% | **Indifferent** (0.8 pp delta) |

### Key Findings
- **Physical ground truth of coordinate-bound programs**: Fine-tuned policies do not compute relative manipulation fields around target objects; they replay motor programs anchored to workspace coordinates. When target blocks are moved 10–15 cm on a real UR10e arm, the policy reaches to the vacated empty coordinates in 50/50 trials.
- **Visual dominance and prompt dormancy**: Although linear probes decode instructions from residual streams with >99% accuracy across all models, policies consult language only when the visual scene is ambiguous. In unambiguous settings, empty or scrambled prompts cause minimal degradation.
- **Harm of temporal smoothness priors**: Forcing adjacent latent codes into alignment via temporal contrastive losses (T-SAE) severely degrades rollout fidelity across all architectures by driving adjacent cosine similarity to 0.997, thereby collapsing action phase distinctions.

## Highlights & Insights
- **Closed-loop rollout interpretability**: Moves beyond passive saliency maps or static feature cosine similarity by enforcing physical rollout behavior as the sole criterion for causal claims.
- **Mechanistic account of benchmark brittleness**: Unifies empirical observations from recent robustness benchmarks (e.g., LIBERO-Plus and LIBERO-PRO) by proving that vulnerability to spatial perturbation stems directly from coordinate-bound motor memorization.
- **Open research infrastructure**: Releases Action Atlas (covering 520+ SAE checkpoints, 79 verified concepts, and 10,000+ rollout videos) to support community auditing and diagnosis of embodied AI models.

## Limitations & Future Work
- **Static tabletop scope**: Evaluations focus predominantly on fixed-base tabletop manipulation; verifying coordinate binding in mobile manipulation and highly dynamic non-prehensile tasks remains future work.
- **Full reference-frame separation**: While displacement tests confirm absolute workspace anchoring, separating global workspace coordinates from scene-relative bounding box frames under global rigid coordinate rotations requires further investigation.

## Related Work & Insights
- **vs Häon et al. / Swann et al. / Buurmeijer et al.**: Prior VLA interpretability work perturbed isolated kinematic directions or single features under fixed tasks; this paper's wholesale cross-task injection separates object semantics from workspace coordinates.
- **vs Discrete tokenization (OpenVLA)**: Identifies that discrete 256-bin action heads suffer from compounding reconstruction errors under SAE intervention (dropping to 0% success), demonstrating why continuous action generation (flow matching or continuous regression) is essential for mechanistic interpretability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers cross-task activation injection to causally prove coordinate-bound motor execution in VLAs]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive scope across 6 architectures, 420,000+ rollouts, 520+ SAEs, and real UR10e hardware]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exemplary scientific rigor, seamless narrative flow from hypothesis to causal proof and physical validation]
- Value: ⭐⭐⭐⭐⭐ [Provides a definitive mechanistic explanation for policy brittleness and delivers crucial diagnostic tooling]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Event-Grounded Sparse Autoencoders for Vision-Language-Action Policies](event_grounded_sparse_autoencoders_for_vision_language_action_policies.md)
- [\[ECCV 2026\] Mechanistic Finetuning of Vision-Language-Action Models via Few-Shot Demonstrations](https://en.papernotes.org/ECCV2026/robotics/mechanistic_finetuning_of_vision-language-action_models_via_few-shot_demonstrati/)
- [\[NeurIPS 2026\] NestedVLA: Learning to Consolidate and Generate Skills for Vision-Language-Action Models](https://en.papernotes.org/NeurIPS2026/robotics/nestedvla_learning_to_consolidate_and_generate_skills_for_vision-language-action/)
- [\[ECCV 2026\] Grounding Sim-to-Real Generalization in Dexterous Manipulation: An Empirical Study with Vision-Language-Action Models](https://en.papernotes.org/ECCV2026/robotics/grounding_sim-to-real_generalization_in_dexterous_manipulation_an_empirical_stud/)
- [\[NeurIPS 2026\] CofactVLA: Deconfounding Vision-Language-Action Models via Counterfactual Interventions](https://en.papernotes.org/NeurIPS2026/robotics/cofactvla_deconfounding_vision_language_action_models_via_counterfactual_interve/)

</div>

<!-- RELATED:END -->

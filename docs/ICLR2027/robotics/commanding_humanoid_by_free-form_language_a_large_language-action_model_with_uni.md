---
title: >-
  [Paper Note] Commanding Humanoid by Free-form Language: A Large Language-Action Model with Unified Motion Vocabulary
description: >-
  [ICLR 2027][Robotics & Embodied AI][Humanoid Control] Humanoid-LLA unifies human-humanoid motion tokenization, vocabulary-directed action distillation, and two-stage CoT SFT plus physics-feedback GRPO to map free-form language directly to stable whole-body humanoid control.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Humanoid Whole-Body Control
  - Large Language-Action Model
  - Unified Motion Vocabulary
date: 2026-12-19
content_hash: 9bd8d55bea395f68
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni/) for clean math rendering, diagrams, and cross-venue search.

# Commanding Humanoid by Free-form Language: A Large Language-Action Model with Unified Motion Vocabulary

**Conference**: ICLR 2027  
**arXiv**: [2511.22963](https://arxiv.org/abs/2511.22963)  
**OpenReview**: [https://openreview.net/forum?id=MAiXYYMfGy](https://openreview.net/forum?id=MAiXYYMfGy)  
**Paper**: [Project Page](https://humanoidlla.github.io/)  
**Area**: Robotics & Embodied AI  
**Keywords**: Humanoid Whole-Body Control, Large Language-Action Model, Unified Motion Vocabulary, Motion Chain-of-Thought, Physics-Feedback RL  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni/](https://en.papernotes.org/ICLR2027/robotics/commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni/)  

## TL;DR
Humanoid-LLA is a Large Language-Action Model that translates unconstrained natural language directly into physically executable whole-body humanoid motions by combining a unified human-humanoid discrete motion vocabulary, a distilled vocabulary-directed controller, and two-stage fine-tuning with VLM-augmented motion Chain-of-Thought SFT and simulation-grounded GRPO, achieving substantial gains in both motion quality and physical fidelity across simulation and real-world humanoids.

## Background & Motivation
Commanding humanoid robots with free-form natural language while preserving whole-body physical stability remains an open challenge for general-purpose embodied AI. Although large language models and vision-language-action (VLA) models have made strong progress in robotic manipulation, humanoid control involves high degrees of freedom and sensitive contact dynamics where minor kinematic errors rapidly amplify into falls. Existing text-to-humanoid pipelines generally split into two paradigms. Motion-mimicking methods such as MDM+Retarget and OmniH2O generate human motions first and then retarget and track them on a robot, but human-centric generators ignore humanoid dynamics and require heavy filtering. End-to-end distillation approaches such as LangWBC compress language semantics and motor control into a single variational policy, improving physical execution at the cost of language grounding and compositional reasoning. Meanwhile, physics-feedback methods like RLPF still operate in human motion space and rely on conservative binary tracking rewards that narrow motion diversity.

The underlying tension is not a shortage of human text-motion corpora, but the scarcity of paired language trajectories that are physically executable on a specific humanoid embodiment. Standard pipelines discard non-executable human trajectories early (roughly 30% of AMASS fails tracking on Unitree G1), shrinking semantic coverage and impairing generalization to novel or abstract instructions. Moreover, prior systems lack the deep reasoning capabilities of modern LLMs needed to decompose high-level commands into coherent whole-body action sequences.

This paper resolves the tension by decoupling semantic alignment from physical grounding through a shared discrete motion interface: the model learns broad language-motion grounding from the full human corpus and then projects its output distribution onto the robot's dynamically feasible manifold using simulation feedback. **Core idea: learn a unified human-humanoid discrete motion vocabulary, distill a retargeting-free vocabulary-directed whole-body controller over it, and train a Large Language-Action Model via VLM-augmented motion Chain-of-Thought SFT followed by GRPO with continuous physical fidelity rewards.**

## Method

### Overall Architecture
Humanoid-LLA connects unconstrained language understanding to physical whole-body control through three tightly coupled stages. First, it constructs a unified discrete motion vocabulary from paired human and retargeted humanoid motions so that identical tokens denote the same motion primitives across embodiments. Second, it distills a privileged tracking teacher into a vocabulary-directed student controller capable of executing motion token sequences directly without online retargeting. Third, it trains an LLM-based Large Language-Action Model through two-stage fine-tuning: supervised motion Chain-of-Thought (CoT) learning on the full human text-motion corpus for semantic decomposition, followed by GRPO reinforcement learning on the humanoid-executable subset using direct closed-loop simulation rollouts from the distilled controller.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Paired Human & Retargeted<br/>Humanoid Motion Data"] --> B["Unified Human-Humanoid Vocabulary<br/>Implicit-Partitioning VQ-VAE + Cross Reconstruction"]
    B --> C["Vocabulary-Directed Action Distillation<br/>PPO Teacher -> CVAE Student Controller"]
    B --> D["VLM-Augmented Motion CoT SFT<br/>Qwen2.5-VL CoT + Full Human Corpus"]
    C --> E["Physics-Feedback GRPO Fine-Tuning<br/>Sim Rollout + Format/Dist/Tracking Rewards"]
    D --> E
    E --> F["Free-Form Language -> Motion Tokens<br/>-> Real-World Whole-Body Execution"]
```

### Key Designs

**1. Unified Human-Humanoid Vocabulary: aligning cross-embodiment primitives via implicit-partitioning VQ-VAE**

To exploit abundant human text-motion corpora without losing the fine-grained kinematics needed for humanoid balance, the authors first canonicalize humanoid motions into a root-centered representation compatible with standard human motion parameterization. They then train a dual-branch VQ-VAE with implicit partitioning: instead of manually splitting representations by body parts or relying on a single massive codebook, each encoded latent vector is factorized into sub-blocks and quantized across multiple sub-codebooks, preserving expressive motor detail within a compact discrete interface.

Self-reconstruction within each embodiment alone does not guarantee that a discrete token means the same thing for both humans and robots. To enforce semantic equivalence across embodiments, the tokenizer is trained with bidirectional cross-modal reconstruction—decoding human-encoded tokens through the robot decoder and robot-encoded tokens through the human decoder—alongside standard self-reconstruction and commitment losses:

$$\mathcal{L}=\mathcal{L}_{\text{intra}}+\alpha\mathcal{L}_{\text{commit}}+\beta\mathcal{L}_{\text{cross}}$$

This shared latent vocabulary lets the downstream LLM learn broad semantic alignment on all human trajectories while keeping the exact same token space executable by the humanoid controller.

**2. Vocabulary-Directed Action Distillation: eliminating online retargeting with a CVAE student controller**

Decoding LLM-generated tokens back into kinematic trajectories and retargeting them online at inference time introduces latency and dynamic mismatches. Humanoid-LLA avoids this by distilling a low-level controller that consumes motion tokens directly. First, a fully-constrained privileged teacher policy is trained with PPO to track dense relative-pose reference states from retargeted humanoid motions, taking robot proprioception (root linear and angular velocities, joint positions and velocities, and previous actions) and outputting residual target joint positions for a PD controller.

Next, the teacher is distilled via DAgger into a vocabulary-directed student policy parameterized as a Conditional Variational Autoencoder (CVAE) with a vocabulary prior, a residual encoder, and an action decoder. At each timestep, the student observes a randomly masked version of the teacher's tracking goal concatenated with the current discrete motion vocabulary token, while the encoder predicts a residual latent distribution around the prior mean. Training minimizes action MSE against the teacher alongside a KL penalty aligning the residual encoder to the vocabulary prior:

$$\mathcal{L}_{\pi^{\text{vocab}}}=\|a^{\text{track}}_{t}-a_{t}^{\text{vocab}}\|_{2}^{2}+\lambda_{\text{KL}}\Big(p_{\mathcal{E}}(z_{t}\mid\mathbf{s}_{t},\mathbf{g}_{t}^{\text{track}})\,\big\|\,q_{\rho}(z_{t}\mid\mathbf{s}_{t},\mathbf{g}_{t}^{\text{vocab}})\Big)$$

This compact token-to-torque bridge not only enables retargeting-free execution at deployment, but also lets the subsequent RL stage evaluate candidate token sequences directly inside the physics simulator.

**3. VLM-Augmented Motion CoT SFT: grounding abstract instruction decomposition in visual motion context**

Text annotations in standard motion datasets such as AMASS and BABEL are often brief and generic, and prompting a text-only LLM to expand them into step-by-step plans frequently causes motion-language misalignment because one caption admits many valid motions. To obtain grounded reasoning traces, the authors render motion sequences into visual frames and feed them to Qwen2.5-VL to synthesize coherent motion Chain-of-Thought (CoT) annotations. Motion CoT is applied only to abstract or compositional instructions, whereas atomic commands pass through unchanged.

Using this augmented dataset, motion generation is formulated as autoregressive next-token prediction over the extended vocabulary containing unified sub-codebook entries. Each target sequence concatenates the reasoning trace (`<think>...</think>`) with ground-truth motion tokens (`<motion>...</motion>`). Crucially, SFT is performed on the full human text-motion corpus (~27K AMASS sequences) without filtering for humanoid executability, maximizing linguistic coverage and semantic planning ability before physical constraints are imposed.

**4. Physics-Feedback GRPO Fine-Tuning: balancing physical stability and diversity with continuous rewards**

Supervised fine-tuning alone cannot guarantee that generated token sequences lie within the humanoid's dynamically feasible manifold, while prior binary tracking rewards (as in RLPF) push the policy toward conservative, low-diversity behaviors. Humanoid-LLA therefore applies critic-free Group Relative Policy Optimization (GRPO) on the humanoid-executable subset (~70% of AMASS): for each prompt, the model samples a group of candidate token sequences, rolls them out directly in simulation via the distilled vocabulary controller, and updates the policy using group-normalized relative advantages with a clipped surrogate objective and KL regularization toward the reference model.

The composite reward sums three terms, $r=r_{\text{format}}+r_{\text{dist}}+r_{\text{track}}$. A binary format reward $r_{\text{format}}$ enforces valid `<think>...</think>` and `<motion>...</motion>` structure plus strict cyclic sub-codebook ordering (`cb0 -> cb1 -> ... -> cb(N-1)`). A continuous distributional reward leverages contrastive motion and text encoders ($\phi_{\text{m}}, \phi_{\text{t}}$) trained on physically plausible humanoid trajectories to align the simulated rollout $\mathbf{m}_{\text{gen}}$ with both the reference motion $\mathbf{m}_{\text{ref}}$ and text prompt $\mathbf{w}_{\text{ref}}$:

$$r_{\text{dist}}=\exp\!\big(-\lambda_{m}\|\phi_{\text{m}}(\mathbf{m}_{\text{gen}})-\phi_{\text{m}}(\mathbf{m}_{\text{ref}})\|_{2}\big)+\exp\!\big(-\lambda_{t}\|\phi_{\text{m}}(\mathbf{m}_{\text{gen}})-\phi_{\text{t}}(\mathbf{w}_{\text{ref}})\|_{2}\big)$$

Finally, a continuous tracking reward $r_{\text{track}}=r_{\text{pos}}+r_{\text{acc}}$ scores joint position and acceleration fidelity during simulation rollout. Together, $r_{\text{dist}}$ preserves semantic alignment and expressiveness while $r_{\text{track}}$ anchors execution to physically stable trajectories.

### Loss & Training
The framework is trained sequentially in three stages: (1) the implicit-partitioning dual-branch VQ-VAE is optimized with intra-modal, commitment, and cross-modal reconstruction losses, then frozen to tokenize the corpus; (2) the privileged teacher tracker is trained via PPO with task, regularization, and penalty rewards, and distilled into the CVAE vocabulary-directed student using DAgger with action MSE and KL regularization; (3) the Large Language-Action Model is first trained with standard autoregressive cross-entropy loss on the full VLM-augmented human corpus, then refined with KL-regularized GRPO using simulation rollouts on the G1-executable subset.

## Key Experimental Results

### Main Results
Evaluations are conducted on the text-annotated AMASS dataset (~27K mocap sequences), retargeted via `mink` and filtered by the privileged teacher to form a G1-executable subset (~70%). The authors establish a unified humanoid-space evaluation protocol combining distributional generation metrics (FID against physically tracked humanoid motions, Top-3 R-Precision, MM-Dist, Diversity) with physics-based execution metrics (Success Rate, MPJPE in mm, velocity error $E_{\text{vel}}$ in mm/frame, and acceleration error $E_{\text{acc}}$ in mm/frame$^2$).

| Method | FID $\downarrow$ | R-Prec.@3 $\uparrow$ | MM-Dist $\downarrow$ | Div. $\rightarrow$ | Succ. $\uparrow$ | MPJPE $\downarrow$ | $E_{\text{vel}}$ $\downarrow$ | $E_{\text{acc}}$ $\downarrow$ |
|--------|------|------|------|------|------|------|------|------|
| MDM+Retarget | 11.759 | 0.262 | 6.599 | 6.419 | - | - | - | - |
| OmniH2O | 17.159 | 0.222 | 8.021 | 5.868 | 72.2% | 73.43 | 11.78 | 10.48 |
| UH-1 | 8.682 | 0.295 | 5.896 | 6.749 | 68.8% | 121.51 | 16.59 | 14.80 |
| LangWBC* | 6.171 | 0.320 | 5.587 | 6.031 | 76.0% | - | - | - |
| RLPF | - | - | - | - | 80.0% | 140.00 | - | - |
| UniAct-T2M | 8.513 | 0.284 | 6.031 | 6.514 | 82.5% | 60.33 | 9.15 | 8.93 |
| **Humanoid-LLA (Ours)** | **2.626** | **0.447** | **4.911** | **7.122** | **87.6%** | **56.43** | **8.92** | **8.74** |

### Ablation Study
Ablating motion CoT (w/o CoT), RL fine-tuning (w/o RLFT, i.e., SFT-only), the distributional reward (w/o $r_{\text{dist}}$), and the tracking reward (w/o $r_{\text{track}}$) isolates each component's role:

| Config | FID $\downarrow$ | R-Prec.@3 $\uparrow$ | MM-Dist $\downarrow$ | Div. $\rightarrow$ | Succ. $\uparrow$ | MPJPE $\downarrow$ | $E_{\text{vel}}$ $\downarrow$ | $E_{\text{acc}}$ $\downarrow$ | Note |
|--------|------|------|------|------|------|------|------|------|------|
| Humanoid-LLA w/o CoT | 10.423 | 0.270 | 6.222 | 6.405 | 64.90% | 90.43 | 14.11 | 11.23 | Severe drop in both alignment and execution |
| Humanoid-LLA w/o RLFT | 5.132 | 0.331 | 5.443 | 6.668 | 68.64% | 78.31 | 12.12 | 10.01 | SFT-only lacks physical grounding (-19% Succ.) |
| Humanoid-LLA w/o $r_{\text{dist}}$ | 4.597 | 0.342 | 5.401 | 6.892 | 85.33% | 61.27 | 9.31 | 9.02 | High success rate but degraded semantic fidelity |
| Humanoid-LLA w/o $r_{\text{track}}$ | **2.578** | 0.439 | 5.013 | 7.007 | 76.72% | 66.42 | 10.89 | 9.77 | Slightly lower FID but -10.9% success rate |
| **Humanoid-LLA (Full)** | 2.626 | **0.447** | **4.911** | **7.122** | **87.6%** | **56.43** | **8.92** | **8.74** | Best trade-off across semantics and physics |

### Key Findings
- **Motion CoT drives both semantic alignment and token consistency**: Removing CoT causes the steepest overall degradation (FID 2.626 to 10.423, R-Precision 0.447 to 0.270, Succ. 87.6% to 64.90%), showing that explicit intermediate reasoning is essential for translating complex instructions into coherent motion token sequences.
- **Physics-feedback GRPO closes the SFT-to-physics gap**: Compared to the SFT-only baseline, GRPO lifts execution success from 68.64% to 87.6%, cuts MPJPE from 78.31 mm to 56.43 mm, and halves FID from 5.132 to 2.626, confirming that simulator feedback corrects distributional mismatch that supervised training alone cannot resolve.
- **Clean separation of roles between reward terms**: Dropping $r_{\text{dist}}$ keeps success high (85.33%) but worsens FID (4.597) and R-Precision (0.342), whereas dropping $r_{\text{track}}$ slightly improves FID (2.578) at a steep cost in execution success (76.72%). Combining both prevents conservative collapse without sacrificing stability.
- **Cross-embodiment real-world transfer**: Hardware experiments on both Unitree G1 and Booster T1 confirm that Humanoid-LLA executes both simple commands and abstract instructions requiring decomposition with consistent semantic fidelity and physical balance.

## Highlights & Insights
- **Decoupling full-corpus semantic SFT from robot-subset physical RLFT**: Rather than discarding non-executable human trajectories upfront, the unified vocabulary lets SFT learn language grounding on 100% of human data while reserving physical filtering for simulation-grounded GRPO—a clean data-utilization pattern broadly applicable to cross-embodiment robotics.
- **Retargeting-free token-to-torque execution**: Distilling a CVAE controller directly over discrete motion tokens eliminates online decoding and retargeting during both inference and RL rollouts, tightly aligning the generator's optimization signal with actual closed-loop dynamics.
- **Visually grounded CoT synthesis with a VLM**: Rendering motion clips as visual context for Qwen2.5-VL mitigates the one-caption-many-motions ambiguity that plagues text-only LLM decomposition, offering a reusable recipe for generating reasoning traces in other embodied action domains.
- **Continuous distributional plus tracking rewards**: Pairing contrastive embedding alignment with continuous kinematic tracking feedback avoids the conservative mode collapse seen in binary physical reward schemes.

## Limitations & Future Work
- **Open-loop control without environmental perception**: Humanoid-LLA maps language to whole-body motion without visual scene feedback or obstacle/object constraints (the authors note richer multimodal grounding and longer-horizon planning as future work), limiting direct use in interactive loco-manipulation tasks.
- **Reliance on clean mocap data and teacher filtering**: Training relies primarily on low-noise AMASS motion capture trajectories and a robot-specific privileged tracker; robustness to noisier internet video motion corpora or embodiments with drastically different kinematics remains underexplored in the main text.
- **Limited quantitative reporting on unseen abstract commands and hardware trials**: While AMASS benchmark tables are thorough, the main paper presents real-world Unitree G1 and Booster T1 tests qualitatively without quantitative success-rate breakdowns, latency measurements, or human evaluation scores for free-form abstract prompts.
- **Future directions**: Integrating egocentric visual observations for closed-loop replanning and coupling the vocabulary controller with terrain-aware locomotion policies would extend this paradigm to long-horizon, contact-rich real-world tasks.

## Related Work & Insights
- **vs OmniH2O / MDM+Retarget**: Both generate motions in human space and rely on post-hoc retargeting and tracking, suffering from embodiment mismatch and biased distributions when failed rollouts are discarded; Humanoid-LLA removes online retargeting and cuts FID from 17.159/11.759 to 2.626.
- **vs LangWBC**: LangWBC compresses text semantics and motor control into a single CVAE policy, achieving solid tracking but weaker language generalization; Humanoid-LLA preserves LLM reasoning and outperforms LangWBC on both R-Precision (0.447 vs 0.320) and success rate (87.6% vs 76.0%).
- **vs RLPF**: RLPF also tunes an LLM motion generator with physics feedback, but optimizes in human motion space with a binary tracking reward that restricts diversity; Humanoid-LLA's unified vocabulary and continuous composite reward cut MPJPE from 140.00 mm to 56.43 mm while raising success rate from 80.0% to 87.6%.
- **vs UniAct-T2M**: UniAct employs shared discrete quantization for multimodal motion generation but decouples generation from physical feedback and lacks CoT decomposition; Humanoid-LLA surpasses UniAct-T2M across every generation and physics metric.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Effectively integrates cross-embodiment implicit-partitioning tokenization, CVAE vocabulary distillation, and VLM-CoT + physics-feedback GRPO into a cohesive language-to-humanoid pipeline.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong dual-axis simulation benchmarks, clean component ablations, and cross-embodiment real-world demos on G1 and T1, though quantitative hardware and abstract-prompt evaluations are light in the main paper.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, well-structured three-stage presentation, and crisp ablation analysis, with implementation details deferred to the appendix.
- Value: ⭐⭐⭐⭐⭐ Establishes a scalable, retargeting-free blueprint for free-form language control of humanoid robots that balances expressiveness with physical feasibility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[ICLR 2027\] Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence](capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence.md)
- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)
- [\[ICLR 2027\] BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL](bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl.md)
- [\[ICLR 2026\] From Language to Locomotion: Retargeting-free Humanoid Control via Motion Latent Guidance](../../ICLR2026/robotics/from_language_to_locomotion_retargeting-free_humanoid_control_via_motion_latent_.md)

</div>

<!-- RELATED:END -->

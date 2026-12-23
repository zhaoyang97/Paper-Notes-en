---
title: >-
  [Paper Note] Continually Evolving Skill Knowledge in Vision Language Action Model
description: >-
  [NeurIPS 2026][robotics][continual learning] Stellar VLA continually acquires manipulation skills without parameter growth via Dirichlet-Process knowledge spaces and posterior-guided MoE expert routing.
tags:
  - NeurIPS 2026
  - robotics
  - continual learning
  - vision-language-action
  - mixture-of-experts
date: 2026-10-26
content_hash: 18534969d39e43ef
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/continually_evolving_skill_knowledge_in_vision_language_action_model/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/continually_evolving_skill_knowledge_in_vision_language_action_model/) for clean math rendering, diagrams, and cross-venue search.

# Continually Evolving Skill Knowledge in Vision Language Action Model

**Conference**: NeurIPS 2026  
**arXiv**: [2511.18085](https://arxiv.org/abs/2511.18085)  
**Paper**: [https://arxiv.org/abs/2511.18085](https://arxiv.org/abs/2511.18085)  
**Code**: [https://stellarvla.github.io/](https://stellarvla.github.io/)  
**Area**: Robotics  
**Keywords**: Vision-Language-Action Models, Continual Imitation Learning, Dirichlet Process, Mixture of Experts, Skill Evolution  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/continually_evolving_skill_knowledge_in_vision_language_action_model/](https://en.papernotes.org/NeurIPS2026/robotics/continually_evolving_skill_knowledge_in_vision_language_action_model/)  

## TL;DR
Stellar VLA enables parameter-growth-free continual imitation learning for VLA models by co-evolving Dirichlet-Process-based task/skill knowledge spaces and guiding MoE expert routing via knowledge posteriors, achieving state-of-the-art manipulation performance with only 1% replay.

## Background & Motivation
Vision-Language-Action (VLA) models pretrained on diverse robotic datasets demonstrate remarkable multitask capabilities and cross-task generalization, establishing themselves as foundation policies for embodied intelligence. However, in lifelong learning scenarios, robotic agents must sequentially acquire new skills and adapt to dynamic task streams. Conventional robotic continual imitation learning (CIL) methods typically combat catastrophic forgetting by incrementally allocating task-specific modules, expanding adapter parameters, or querying external retrieval banks. When scaled to foundation VLA architectures with over 1B parameters, such parameter-expanding designs incur prohibitive training, memory, and storage overheads. While recent studies suggest that large-scale experience replay can partially alleviate forgetting, maintaining extensive replay buffers is expensive and fundamentally lacks structural knowledge decomposition across tasks.

The core tension in continual learning under constrained memory replay lies in balancing cross-task parameter sharing for positive transfer with parameter isolation to prevent gradient interference on prior tasks. Standard latent representations in VLA policies lack explicit task and skill structure, and existing diffusion Mixture-of-Experts (MoE) routers allocate capacity based purely on low-level diffusion timesteps rather than semantic task context. Consequently, sequentially trained models suffer from severe representation drift on historical tasks.

To address this challenge, this paper introduces non-parametric Bayesian clustering into the multimodal policy representation space, self-organizing task latents and subskills into dynamic, interpretable knowledge distributions. **Core idea: develop a self-evolving Dirichlet-Process-based knowledge space that jointly optimizes task representations and knowledge distributions, and guide MoE action denoising experts via relation and semantic posterior embeddings, enabling scalable continual manipulation with fixed model capacity and minimal 1% replay.**

## Method

### Overall Architecture
Stellar VLA enables an embodied agent to sequentially acquire manipulation skills without parameter expansion or severe forgetting. The architecture integrates three primary components: a multimodal encoder (CLIP language encoder paired with FiLM-conditioned vision ResNet), a self-evolving task-knowledge module (a variational autoencoder VAE interacting with a non-parametric Dirichlet Process knowledge space $\Theta$), and a knowledge-posterior-routed diffusion MoE action head. The entire pipeline processes raw language instructions and visual observations, infers task-centric latents, clusters them into an evolving knowledge space, and routes action denoising experts accordingly.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Inputs<br/>Language instruction + visual observation + noise action"] --> B["Multimodal Feature Encoding<br/>CLIP language tokens + FiLM visual representations"]
    B --> C["1. Dirichlet-Process Knowledge Space Modeling<br/>DPMM for task-level / HDP for hierarchical task-skill space"]
    C --> D["2. Joint Evolution of Latents and Knowledge Space<br/>VAE latent inference + DP-aware KL + memoVB online update"]
    D --> E["3. Action-Knowledge-Guided Expert Routing<br/>Relation embedding fR + Top-K semantic embedding fS"]
    E --> F["Diffusion Action Denoising Output<br/>Predicted end-effector trajectory and gripper state sequence"]
```

### Key Designs

**1. Dirichlet-Process Knowledge Space Modeling: non-parametric Bayesian decomposition of tasks and hierarchical skills**
To structure an unbounded stream of tasks within a fixed-capacity architecture, the framework incorporates a Dirichlet Process (DP) prior $G \sim \mathrm{DP}(\alpha, G_0)$, which natively supports clustering with an adaptive number of components. Two variants are proposed: **T-Stellar**, which employs a Dirichlet Process Mixture Model (DPMM) for task-centric clustering, and **TS-Stellar**, which uses a Hierarchical Dirichlet Process (HDP) to capture shared, reusable subskills across tasks.
In TS-Stellar, each task $j$ is formulated as a distribution over global skill components. Skill-level latents $z_{ji}$ are generated conditionally as:
$$z_{ji} \sim F_{\mathrm{skill}}(\theta_{ji}),\quad \theta_{ji} \sim G_j,\quad G_j \sim \mathrm{DP}(\gamma, G),\quad G \sim \mathrm{DP}(\alpha, G_0)$$
Under diagonal Gaussian assumptions, each atomic skill is parameterized by $\theta_i^{\mathrm{skill}} = (\boldsymbol{\mu}_i^{\mathrm{skill}}, \boldsymbol{\sigma}_i^{\mathrm{skill}})$. The aggregate distribution parameter for task $j$, denoted by $\theta_j^{\mathrm{task}} = (\boldsymbol{\mu}_j^{\mathrm{task}}, \boldsymbol{\sigma}_j^{\mathrm{task}})$, is derived by combining its constituent skills:
$$\boldsymbol{\mu}_j^{\mathrm{task}} = \sum_{i \in \text{task } j} \pi_{ji} \boldsymbol{\mu}_i^{\mathrm{skill}},\quad \boldsymbol{\sigma}_j^{\mathrm{task}} = \sqrt{\sum_{i \in \text{task } j} \pi_{ji} \left[ (\boldsymbol{\sigma}_i^{\mathrm{skill}})^{\odot 2} + (\boldsymbol{\mu}_i^{\mathrm{skill}} - \boldsymbol{\mu}_j^{\mathrm{task}})^{\odot 2} \right]}$$
By sharing atoms with the base measure $G$ through task-specific mixture weights $\pi_{ji}$, TS-Stellar allows subskills to be shared across multiple manipulation tasks while allowing novel skill components to emerge autonomously.

**2. Joint Evolution of Latents and Knowledge Space: alternating optimization between VAE representations and global statistics**
To avoid reliance on manual task segmentation or static memory buffers, the system establishes a co-evolutionary loop between local VAE latents and global knowledge parameters. The encoder $q_\phi(z \mid \boldsymbol{l}, \boldsymbol{o})$ infers task-centric representations, trained with a reconstruction loss for semantic consistency and a DP-aware KL divergence that aligns representations with existing knowledge clusters.
In TS-Stellar, representations are decomposed into hierarchical task and skill latents: task latent $z_j^{\mathrm{task}}$ reconstructs language instructions $\boldsymbol{l}_j$, while skill latent $z_j^{\mathrm{skill}}$ decodes visual observations $\boldsymbol{o}_j$:
$$\mathcal{L}_{\mathrm{recon}}^{\mathrm{TS}} = \mathcal{L}_{\mathrm{recon}}(z_j^{\mathrm{task}}, \boldsymbol{l}_j) + \mathcal{L}_{\mathrm{recon}}(z_j^{\mathrm{skill}}, \boldsymbol{o}_j)$$
$$\mathcal{L}_{\mathrm{KL}_j}^{\mathrm{TS}} = \mathcal{L}_{\mathrm{KL}_j}(z_j^{\mathrm{task}}, \theta^{\mathrm{task}}) + \mathcal{L}_{\mathrm{KL}_j}(z_j^{\mathrm{skill}}, \theta^{\mathrm{skill}})$$
For knowledge space updates, every $N_{\mathrm{dp}}$ iterations, latent vectors are sampled from a compact knowledge replay buffer $\mathcal{B}_{\mathrm{know}}$, and memoized Variational Bayes (memoVB) is employed to incrementally approximate the posterior $p(\Theta, G \mid \{z_j\})$. This alternating update forms a self-regulating cycle: task latents provide updated multimodal evidence to adjust knowledge clusters, while the evolving knowledge space constrains latent inference to prevent catastrophic drift.

**3. Action-Knowledge-Guided Expert Routing: balancing parameter sharing and specialization in a fixed model**
Standard MoE action policies route tokens solely according to diffusion timestep noise, failing to specialize parameters based on operational semantics. Stellar VLA converts the continuous geometric distances and discrete cluster identities derived from the knowledge posterior into compact guidance embeddings for the router.
Because the number of DP clusters $K_c$ is dynamic, two fixed-dimension embeddings bridge the knowledge space and the neural router:
First, the **Knowledge Relation Embedding** $\mathbf{f}_{\mathrm{R}}$ measures the probability-weighted Euclidean distance from latent $z$ to all cluster centers $\boldsymbol{\mu}_k$:
$$\mathbf{f}_{\mathrm{R}} = \sum_{k=1}^{K_c} p_k |z - \boldsymbol{\mu}_k|$$
where $p_k$ denotes the posterior assignment probability to cluster $k$. This vector captures the topological relationship of the current observation relative to known tasks, indicating whether existing expert combinations should be reused.
Second, the **Top-K Semantic Embedding** $\mathbf{f}_{\mathrm{S}}$ aggregates learnable embedding vectors for the top-$K$ cluster indices with highest posterior weights:
$$\mathbf{f}_{\mathrm{S}} = \sum_{k \in \mathcal{I}_T} p_k \cdot \mathrm{Embed}(k),\quad \mathcal{I}_T = \mathrm{TopKIndice}(\{p_1,\dots,p_K\}, z)$$
The composite knowledge token $\mathbf{f}_{\mathrm{know}} = [z \parallel \mathbf{f}_{\mathrm{R}} \parallel \mathbf{f}_{\mathrm{S}}]$ is concatenated with the diffusion noise embedding to condition the router. Related manipulation tasks activate shared expert sub-networks to facilitate positive transfer, while distinct tasks are routed to separate experts to isolate conflicting gradients.

### A Worked Example
Consider a dual-arm robot transitioning from "Pull Stick from Bag" to "Handover Toy":
1. **Multimodal Inference**: Dual-view camera observations $\boldsymbol{o}$ and the instruction $\boldsymbol{l}$ ("Handover Toy") pass through the encoder, producing task latent $z^{\mathrm{task}}$ and visual skill latent $z^{\mathrm{skill}}$.
2. **Posterior Alignment**: The latents are evaluated against the global HDP Gaussian mixture. Because atomic subskills like "grasping an object" and "coordinated dual-arm motion" were previously encountered, the posterior distribution $p$ exhibits high confidence over the corresponding skill clusters (e.g., strong weights on cluster #2 for grasp alignment and cluster #5 for inter-arm coordination).
3. **Knowledge-Guided Dispatch**: From $p$, relation embedding $\mathbf{f}_{\mathrm{R}}$ and Top-K semantic embedding $\mathbf{f}_{\mathrm{S}}$ are computed and concatenated into $\mathbf{f}_{\mathrm{know}}$. The router directs the denoising token stream toward experts specialized in bimanual manipulation, bypassing experts dedicated to single-arm bag-pulling.
4. **Action Execution**: The selected expert subnetworks collaboratively denoise the initial action noise into trajectory chunks, executing precise grasping and handoff without catastrophic forgetting of earlier single-arm behaviors.

### Loss & Training
Training proceeds in two alternating phases:
1. **Latent and Knowledge Co-Evolution**: Optimizing the VAE evidence lower bound (ELBO) by minimizing multimodal reconstruction losses $\mathcal{L}_{\mathrm{recon}}$ alongside knowledge-regularized KL divergence $\mathcal{L}_{\mathrm{KL}}$. Every $N_{\mathrm{dp}}$ mini-batches, memoVB updates the global knowledge parameter set $\Theta$.
2. **Diffusion Policy Optimization**: Conditioning the MoE denoising network on the knowledge tokens and computing the flow-matching / diffusion denoising mean-squared error against expert demonstrations.
Throughout sequential task learning, only 1% of demonstration trajectories from past tasks are retained in the replay buffer $\mathcal{B}$, maintaining a constant model footprint (~1B parameters).

## Key Experimental Results

### Main Results
Stellar VLA is evaluated across the LIBERO benchmark (LIBERO-goal, LIBERO-long, and LIBERO-30*) under both from-scratch and cross-embodiment pretrained settings, compared against advanced VLA policies (MoDE, UniVLA, $\pi_0$, $\pi_{0.5}$) and robotic CIL methods (ER, SeqLoRA, LoTUS, IsCiL). Metrics include Forward Transfer (FWT $\uparrow$), Negative Backward Transfer / forgetting (NBT $\downarrow$), Area Under Success Curve (AUC $\uparrow$), and Final Success Rate (Final SR $\uparrow$).

| Task Suite & Setup | Metric | MoDE | UniVLA | $\pi_0$ | $\pi_{0.5}$ | T-Stellar (Ours) | TS-Stellar (Ours) |
|---|---|---|---|---|---|---|---|
| **LIBERO-goal (Scratch)** | FWT (↑)<br/>NBT (↓)<br/>AUC (↑)<br/>Final SR (↑) | 71.0±2.1<br/>36.2±2.8<br/>39.7±1.0<br/>33.1±2.4 | 3.1±0.7<br/>3.1±0.7<br/>0.4±0.2<br/>0.0±0.0 | 82.9±3.9<br/>49.0±1.0<br/>45.5±3.1<br/>35.7±0.5 | -<br/>-<br/>-<br/>- | **81.4±0.2**<br/>**20.7±2.8**<br/>**61.7±2.2**<br/>**67.9±0.5** | 80.2±2.3<br/>22.2±3.3<br/>60.7±1.2<br/>64.2±1.5 |
| **LIBERO-long (Scratch)** | FWT (↑)<br/>NBT (↓)<br/>AUC (↑)<br/>Final SR (↑) | 71.6±3.6<br/>46.3±1.6<br/>34.3±4.2<br/>20.2±2.9 | 6.1±0.1<br/>6.0±0.1<br/>0.9±0.0<br/>0.0±0.0 | 57.3±3.1<br/>48.7±3.7<br/>22.2±1.0<br/>12.0±2.2 | -<br/>-<br/>-<br/>- | 76.3±4.0<br/>41.6±4.1<br/>41.2±0.7<br/>34.2±2.1 | **75.5±0.6**<br/>**37.3±2.1**<br/>**43.6±1.9**<br/>**35.0±3.2** |
| **LIBERO-goal (Pretrained)** | FWT (↑)<br/>NBT (↓)<br/>AUC (↑)<br/>Final SR (↑) | 69.7±1.8<br/>23.2±2.9<br/>46.8±2.9<br/>41.6±4.8 | 87.5±0.1<br/>65.7±6.1<br/>35.2±4.7<br/>20.5±4.7 | 74.9±2.7<br/>25.6±1.0<br/>55.6±3.3<br/>41.1±1.1 | 84.5±2.5<br/>38.4±3.7<br/>55.4±4.9<br/>43.8±3.8 | 76.6±3.4<br/>**19.1±3.6**<br/>**57.5±1.1**<br/>**57.0±2.0** | 73.6±4.1<br/>28.0±3.7<br/>48.1±2.2<br/>44.1±5.2 |
| **LIBERO-long (Pretrained)** | FWT (↑)<br/>NBT (↓)<br/>AUC (↑)<br/>Final SR (↑) | 71.1±1.5<br/>46.4±1.1<br/>32.9±1.4<br/>19.9±1.4 | 70.3±5.6<br/>31.3±4.0<br/>43.6±2.4<br/>17.1±2.0 | 60.5±2.6<br/>34.4±5.5<br/>35.6±3.7<br/>24.3±5.1 | 55.5±3.3<br/>34.8±1.9<br/>29.8±5.9<br/>21.6±5.6 | 80.3±1.6<br/>38.0±2.5<br/>48.6±2.6<br/>32.2±4.4 | **81.9±4.1**<br/>37.6±4.4<br/>**50.8±1.5**<br/>**41.7±3.0** |
| **LIBERO-30\* (Pretrained)** | FWT (↑)<br/>NBT (↓)<br/>AUC (↑)<br/>Final SR (↑) | 52.9<br/>11.9<br/>43.0<br/>40.3 | 87.9<br/>57.7<br/>36.5<br/>29.6 | 70.3<br/>33.5<br/>40.8<br/>34.5 | 75.0<br/>41.7<br/>37.9<br/>35.3 | 43.8<br/>**4.1**<br/>38.3<br/>35.8 | **84.8**<br/>37.2<br/>**50.8**<br/>**41.0** |

In physical dual-arm real-world experiments across 7 sequential bimanual manipulation tasks (with 5% replay budget), Stellar VLA similarly surpasses all baseline systems:

| Metric | Experience Replay (ER) | MoDE | UniVLA | $\pi_0$ | $\pi_{0.5}$ | T-Stellar (Ours) | TS-Stellar (Ours) |
|---|---|---|---|---|---|---|---|
| FWT (↑) | 97.1 | 15.7 | 70.0 | **98.6** | 95.7 | **98.6** | **98.6** |
| NBT (↓) | 21.9 | 3.2 | 37.1 | 34.6 | 25.8 | 12.4 | **7.4** |
| AUC (↑) | 79.9 | 13.0 | 43.6 | 72.6 | 75.6 | 89.6 | **93.4** |
| Final SR (↑) | 70.0 | 10.0 | 21.4 | 57.1 | 72.9 | 84.3 | **90.0** |

### Ablation Study
Component-level ablations conducted on LIBERO-long evaluate the contribution of VAE latent learning, Dirichlet Process knowledge modeling, and routing embedding inputs:

| Variant / Configuration | FWT (↑) | NBT (↓) | AUC (↑) | Final SR (↑) | Description |
|---|---|---|---|---|---|
| **w/o VAE** | 70.8±6.2 | 47.3±5.5 | 31.0±3.0 | 18.9±1.1 | Removes latent task modeling (standard MoE baseline) |
| **w/o KS (Knowledge Space)** | 72.3±2.3 | 45.3±1.8 | 34.3±3.6 | 21.4±1.3 | Replaces DP prior with standard Gaussian (equivalent to ER) |
| **LEGION-style Conditioning** | 75.4±4.0 | 44.6±3.0 | 37.9±0.3 | 23.0±2.1 | Task DPMM conditioning without posterior routing features |
| **T-Stellar (w/o $\mathbf{f}_{\mathrm{R}}+\mathbf{f}_{\mathrm{S}}$)** | 75.4±4.0 | 44.6±3.0 | 37.9±0.3 | 23.0±2.1 | Removes both relation and semantic routing tokens |
| **T-Stellar (w/ $\mathbf{f}_{\mathrm{R}}$ only)** | 73.5±1.8 | 41.5±2.5 | 38.1±2.1 | 24.4±2.8 | Retains only distance-based relation embedding |
| **T-Stellar (w/ $\mathbf{f}_{\mathrm{S}}$ only)** | 78.3±2.3 | 49.9±1.3 | 37.6±1.3 | 23.9±1.9 | Retains only Top-K semantic embedding |
| **T-Stellar (Full Guidance)** | 76.3±4.0 | 41.6±4.1 | 41.2±0.7 | 34.2±2.1 | Complete task-centric model with both routing embeddings |
| **TS-Stellar (Full Guidance)** | 75.5±0.6 | **37.3±2.1** | **43.6±1.9** | **35.0±3.2** | Hierarchical task-skill HDP model with full routing |

In replay budget experiments, TS-Stellar with 5% replay achieves 73.2% Final SR, outperforming ER with 10% replay (70.4%), demonstrating substantial data efficiency gains.

### Key Findings
- **Hierarchical skill modeling is essential for long-horizon tasks**: While T-Stellar excels on atomic tasks like LIBERO-goal (67.9% Final SR vs. TS-Stellar's 64.2%), TS-Stellar dominates in complex, multi-stage manipulation like LIBERO-long and physical dual-arm manipulation (achieving 90.0% Final SR and 7.4% NBT). Analysis of Total Variation (TV) distances demonstrates that TS-Stellar autonomously discovers shared subskills (such as placing moka pots) without any trajectory segmentation labels.
- **Knowledge-posterior routing drives catastrophic forgetting mitigation**: Directly conditioning the policy backbone on DPMM without posterior routing (LEGION-style) yields only 23.0% Final SR on LIBERO-long. Adding relation embedding $\mathbf{f}_{\mathrm{R}}$ and semantic embedding $\mathbf{f}_{\mathrm{S}}$ boosts success to 34.2%, verifying that geometric task distance and discrete cluster identity provide complementary signals for expert specialization.
- **Outperforming scaled foundation models with fixed capacity**: With only ~1B parameters and 1% replay, Stellar VLA outperforms multi-billion-parameter models ($\pi_0$ and UniVLA) and outpaces modular CIL methods that rely on parameter expansion (LoTUS and IsCiL).

## Highlights & Insights
- **Bridging non-parametric Bayesian clustering and diffusion MoE policies**: The method elegantly maps unbounded, dynamically expanding Gaussian clusters into fixed-dimension routing tokens using distance-weighted relation embeddings and Top-K semantic vectors, resolving the interface incompatibility between Bayesian non-parametrics and fixed deep networks.
- **Unsupervised atomic skill emergence**: By structuring the knowledge distribution as an HDP over multimodal VAE latents, the model captures reusable subskill primitives across heterogeneous manipulation episodes without manual sub-goal annotations.
- **Scalable paradigm for lifelong robot learning**: Instead of accumulating adapter weights or storing massive demonstration libraries, structuring the latent knowledge space to dynamically allocate experts within a fixed-capacity network offers a scalable blueprint for continual embodied intelligence.

## Limitations & Future Work
- **Author-admitted limitations**: The assumption of diagonal Gaussian components and fixed Dirichlet hyperparameter schedules may face expressiveness constraints when dealing with highly multimodal, out-of-distribution visual scenes. Scaling up to larger skill spaces with dynamic hyperparameter adaptation remains an open problem.
- **Independent observations**: The computational overhead of memoVB clustering updates during continual task transitions may scale non-trivially as the task pool grows to hundreds of distinct skills. Furthermore, in many-task regimes (e.g., LIBERO-30*), forward transfer shows moderate variance, pointing to potential expert allocation bottlenecks.
- **Future directions**: Integrating non-parametric Bayesian skill discovery with neuro-symbolic representations, or exploring dynamic expert merging and pruning strategies within the MoE backbone to support indefinite task streams.

## Related Work & Insights
- **vs UniVLA**: UniVLA learns task-centric latent representations for general multitask policy learning, but in sequential CIL settings without structural isolation, its performance collapses to 0.0% Final SR from scratch; Stellar VLA introduces self-evolving knowledge spaces and posterior-guided expert allocation to preserve past competencies.
- **vs $\pi_0 / \pi_{0.5}$**: The $\pi$ series relies on massive multi-embodiment web pretraining and billions of parameters, yet lacks explicit mechanisms to prevent task interference during continual adaptation; Stellar VLA achieves superior stability and higher final success rates with only ~1B parameters.
- **vs LEGION**: LEGION utilizes DPMM knowledge spaces for state-based lifelong reinforcement learning; Stellar VLA expands this framework to multimodal vision-language-action policies, introducing hierarchical HDP task-skill modeling and knowledge-posterior MoE routing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers parameter-growth-free continual imitation learning for VLA models by coupling hierarchical Dirichlet Processes with diffusion MoE routing]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across simulated single-arm benchmarks and real-world dual-arm manipulation, covering both scratch and pretrained regimes with comprehensive ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous mathematical formulation, clear narrative structure, and self-consistent empirical analysis]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, highly data-efficient foundation for lifelong embodied intelligence without the computational penalty of parameter expansion]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] FineVLA: Fine-Grained Instruction Alignment for Steerable Vision-Language-Action Policies](finevla_fine_grained_instruction_alignment_for_steerable_vision_language_action.md)
- [\[NeurIPS 2026\] RotVLA: Rotational Latent Action for Vision-Language-Action Model](rotvla_rotational_latent_action_for_vision-language-action_model.md)
- [\[NeurIPS 2026\] RePO-VLA: Recovery-Driven Policy Optimization for Vision-Language-Action Models](repo-vla_recovery-driven_policy_optimization_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] CofactVLA: Deconfounding Vision-Language-Action Models via Counterfactual Intervention](https://en.papernotes.org/NeurIPS2026/robotics/cofactvla_deconfounding_vision-language-action_models_via_counterfactual_interve/)
- [\[NeurIPS 2026\] DynamicVLA: A Vision-Language-Action Model for Dynamic Object Manipulation](dynamicvla_a_vision_language_action_model_for_dynamic_object_manipulation.md)

</div>

<!-- RELATED:END -->

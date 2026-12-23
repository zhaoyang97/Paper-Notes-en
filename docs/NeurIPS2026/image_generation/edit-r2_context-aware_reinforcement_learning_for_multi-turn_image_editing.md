---
title: >-
  [Paper Note] Edit-R2: Context-Aware Reinforcement Learning for Multi-Turn Image Editing
description: >-
  [NeurIPS 2026][Image Generation][Multi-Turn Image Editing] Proposes Edit-R2, formulating multi-turn in-context image editing as an MDP with IC-CoT intent reconstruction and unified text-flow GRPO trajectory optimization.
tags:
  - Image Generation
  - Image Generation
  - Multi-Turn Image Editing
  - Reinforcement Learning
  - Flow Matching
date: 2026-10-28
content_hash: ae710a6a5f8fe2fb
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/edit-r2_context-aware_reinforcement_learning_for_multi-turn_image_editing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/edit-r2_context-aware_reinforcement_learning_for_multi-turn_image_editing/) for clean math rendering, diagrams, and cross-venue search.

# Edit-R2: Context-Aware Reinforcement Learning for Multi-Turn Image Editing

**Conference**: NeurIPS 2026  
**arXiv**: [2606.05950](https://arxiv.org/abs/2606.05950)  
**OpenReview**: [https://openreview.net/forum?id=kbEhNKUbYG](https://openreview.net/forum?id=kbEhNKUbYG)  
**Code**: [https://github.com/yuxiaooye/Edit-R2](https://github.com/yuxiaooye/Edit-R2)  
**Area**: Image Generation  
**Keywords**: multi-turn image editing, context-aware reinforcement learning, IC-CoT, trajectory filtering, MICE-Bench  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/edit-r2_context-aware_reinforcement_learning_for_multi-turn_image_editing/](https://en.papernotes.org/NeurIPS2026/image_generation/edit-r2_context-aware_reinforcement_learning_for_multi-turn_image_editing/)  

## TL;DR
To tackle long-context intent dilution and state contamination in multi-turn image editing, Edit-R2 reconstructs session intent via in-context chain-of-thought and jointly optimizes discrete text reasoning with continuous latent flow matching under trajectory-level RL and prefix-valid advantage refinement.

## Background & Motivation
Text-guided image editing has witnessed rapid progress powered by diffusion models and unified multimodal foundation architectures. However, the dominant formulation remains confined to isolated single-turn settings, where a system takes a reference image and a single instruction to output one edited image. In practical human-AI interactive creation, editing inherently operates as an evolving multi-turn dialogue: users iteratively add objects, manipulate textures and spatial layouts, and refine previous preferences while expecting the system to retain accumulated session-level constraints and resolve context-dependent instructions seamlessly.

Extending image editing to this multi-turn in-context paradigm exposes two tightly coupled failure modes. The first is **long-context intent dilution**: as editing dialogues progress, generating high-resolution images introduces large visual-token footprints into the interleaved history, causing early, sparse textual constraints to decay rapidly under rotary position embeddings (RoPE) and diffuse attention. The second is **state contamination**: any subtle flaw, visual artifact, or misexecuted instruction in earlier turns is directly carried into subsequent turns as input state, compounding downstream errors and flooding online reinforcement learning with degenerate rollouts bearing noisy false-positive rewards.

Existing multi-turn editing benchmarks and training pipelines remain largely history-agnostic, assuming each step can be solved purely from the immediately preceding image and current instruction without maintaining persistent session constraints. **The core idea of this paper is: formulate multi-turn in-context editing as a session-level Markov Decision Process (MDP), explicitly reconstruct active session intent via In-Context Chain-of-Thought (IC-CoT), and jointly optimize discrete text reasoning alongside continuous flow-matching visual generation under a unified GRPO framework with prefix-valid advantage refinement.**

## Method

### Overall Architecture
Edit-R2 formulates multi-turn in-context image editing as a finite-horizon Markov Decision Process $\mathcal{M}=(\mathcal{S}, \mathcal{A}, R, K)$, where $K$ denotes the number of editing turns. At each turn $t \in \{0, 1, \dots, K-1\}$, the state $s_t = (Y_0, T_0, Y_1, T_1, \dots, Y_t, T_t)$ encompasses the reference image $Y_0$ and the complete interleaved history of previously generated images and user instructions.

The system is built upon the unified multimodal foundation model BAGEL, leveraging its native key-value cache (KV-Cache) to incrementally maintain dialogue history across sequential turns without redundant re-encoding. Each editing turn proceeds in two coupled phases: first, an understanding expert processes the full history $s_t$ alongside a structured query $Q_{\text{CoT}}$ to generate an IC-CoT reasoning trace $\mathbf{w}_t$ and an enhanced instruction $\tilde{T}_t$ that explicitly injects global constraints and resolves coreferences. Second, the refined state $\tilde{s}_t = s_{t-1} \oplus (Y_t, \tilde{T}_t)$ is passed to a flow-matching generation expert to produce the edited image $Y_{t+1}$ in continuous latent space. Across trajectory rollouts, both text reasoning and image generation are jointly updated via unified policy optimization alongside prefix-valid trajectory filtering.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Initial image Y0 + Interleaved history st"] --> B["Session-State Reconstruction with IC-CoT<br/>Understanding expert resolves coreferences & injects global constraints"]
    B --> C["Enhanced instruction T~t & Refined state s~t"]
    C --> D["Continuous Latent Flow-Matching Generation<br/>Generation expert predicts velocity trajectory zt conditioned on s~t"]
    D --> E["Edited image output Yt+1"]
    E --> F["Session-Level Composite Reward Evaluation<br/>IF instruction following + CC content consistency + GA global awareness"]
    F --> G["Prefix-Valid Advantage Refinement<br/>Filter out degraded trajectories below threshold δ"]
    G --> H["Unified Multi-Turn Policy Optimization<br/>Joint backward pass over Text-GRPO & Flow-GRPO"]
```

### Key Designs

**1. Session-State Reconstruction with IC-CoT: Compressing history span and anchoring cross-turn semantics**
In long interleaved multi-turn histories, voluminous visual tokens consume the context budget, causing RoPE distance decay and diluting attention toward early textual constraints. Feeding raw history directly into the flow-matching generator yields severe context neglect at later turns. Edit-R2 introduces In-Context Chain-of-Thought (IC-CoT). The understanding expert $\pi_\theta^{\text{und}}$ receives the full dialogue history $s_t$ with a structured question prompt $Q_{\text{CoT}}$, executing two dedicated reasoning tasks: first, **cross-turn coreference resolution**, converting ambiguous pronouns (e.g., "it", "them", "its") into concrete visible entity names grounded in $Y_t$; second, **global constraint injection**, recovering persistent session-level rules (e.g., "all added or modified elements must be purple") and explicitly appending them into the current prompt.

The understanding expert outputs a reasoning token sequence $\mathbf{w}_t$ alongside the enhanced prompt $\tilde{T}_t$ with discrete log-probability $\log \pi_\theta(\mathbf{w}_t)$:
$$(\tilde{T}_t, \mathbf{w}_t, \log \pi_\theta(\mathbf{w}_t)) = \pi_\theta^{\text{und}}(s_t, Q_{\text{CoT}})$$
The raw prompt $T_t$ is replaced by $\tilde{T}_t$ to form the refined state $\tilde{s}_t = s_{t-1} \oplus (Y_t, \tilde{T}_t)$, which is forwarded to the generation expert $\pi_\theta^{\text{gen}}$ to sample the flow-matching latent trajectory $\mathbf{z}_t$:
$$(Y_{t+1}, \mathbf{z}_t, \log \pi_\theta(\mathbf{z}_t)) = \pi_\theta^{\text{gen}}(\tilde{s}_t)$$
Because the enhanced instruction sits directly adjacent to the generation step, IC-CoT drastically shortens the attention distance between operative constraints and the visual generator, eliminating attention dilution.

**2. Unified Multi-Turn Policy Optimization: End-to-end reinforcement across discrete text and continuous latent spaces**
IC-CoT reasoning cannot be optimized in isolation through standard supervised tuning, because an apparently plausible instruction rewrite is beneficial only if it empowers the downstream flow-matching generator to produce an accurate, high-fidelity edit. Simultaneously, the visual generator must learn to condition effectively on the reconstructed context representations. Edit-R2 models discrete text token generation and continuous latent flow matching as a joint decision process via unified multi-turn reinforcement learning (Unified-GRPO).

At each turn $t$, the policy receives a composite reward $r_t$ combining instruction following (IF), content consistency across non-target regions (CC), and global session constraint awareness (GA):
$$r_t = w_{\text{IF}} \cdot \text{IF}(Y_t, T_t, Y_{t+1}) + w_{\text{CC}} \cdot \text{CC}(Y_0, Y_{t+1}) + w_{\text{GA}} \cdot \text{GA}(s_t, Y_{t+1})$$
with balanced weights $w_{\text{IF}} = w_{\text{CC}} = w_{\text{GA}} = 0.33$. The unified optimization objective couples the flow matching and text generation losses through a shared trajectory advantage $A_t$:
$$\mathcal{L}_{\text{unified}}(\theta) = \mathcal{L}_{\text{Flow-GRPO}}(\theta; \mathbf{z}_t, A_t) + \lambda \mathcal{L}_{\text{Text-GRPO}}(\theta; \mathbf{w}_t, A_t)$$
Both $\mathcal{L}_{\text{Flow-GRPO}}$ and $\mathcal{L}_{\text{Text-GRPO}}$ apply importance-sampling clipping within $[1-\epsilon, 1+\epsilon]$. This joint formulation ensures that visual edit rewards directly reinforce preceding session-state reconstruction, fostering seamless text-visual synergy.

**3. Prefix-Valid Advantage Refinement: Suppressing contaminated rollouts and stabilizing baseline normalization**
In the early phases of multi-turn RL training, IC-CoT is prone to hallucination or incorrect intent rewrites, steering the generator into severe failure modes. Continuing a rollout past an erroneous turn generates uninformative imagery, while vision-language reward models (VLMs) frequently assign false-positive scores to degenerate visual outputs, injecting destructive gradient variance.

To resolve state contamination, Edit-R2 introduces a prefix-valid filtering mechanism. Across $G$ sampled rollout trajectories, whenever trajectory $i$ yields an immediate turn reward $r_t^{(i)}$ below threshold $\delta$ (set to 0.5), it is terminated immediately and subsequent turns are discarded. The active rollout set at turn $t$ is defined as:
$$\Omega_t = \{\,i \in \{1, \dots, G\} \mid r_{t'}^{(i)} \ge \delta, \ \forall t' \le t\,\}$$
The group advantage normalization is computed exclusively over surviving active rollouts:
$$A_t^{(i)} = \frac{r_t^{(i)} - \text{mean}_{j \in \Omega_t}(r_t^{(j)})}{\text{std}_{j \in \Omega_t}(r_t^{(j)})}, \quad i \in \Omega_t$$
This formulation prevents corrupted trajectories from dragging down the baseline mean (which would erroneously elevate mediocre rollouts into positive advantages) while eliminating wasteful forward-backward computations for diverged samples.

### Loss & Training
Edit-R2 is built upon BAGEL and fine-tuned using LoRA (rank 64, alpha 128) applied to all attention projections and MLP layers across both understanding and generation experts to permit bidirectional gradient flow. Training utilizes AdamW with a learning rate of $1 \times 10^{-4}$. Policy optimization samples $G=6$ rollouts per prompt under a global batch size of 48 across $4 \times 6$ NVIDIA H200 GPUs, where 2 GPUs per node are dedicated to reward inference. Online RL scores IF and GA using a lightweight Qwen3-VL-32B-Instruct with a 4-pass stochastic self-ensemble (Avg@4 at temperature 0.6) to suppress scoring variance, while final evaluation uses Qwen3-VL-235B-A22B-Instruct. A reference policy KL penalty ($\beta=0.01$) and ratio clipping ($\epsilon=10^{-5}$) are enforced to stabilize training dynamics.

## Key Experimental Results

### Main Results
Evaluation is primarily conducted on MICE-Bench, comprising 720 three-turn editing sessions spanning Content Memory and Content Understanding tasks. Metrics include Instruction Following (IF), Content Consistency (CC), Global Awareness (GA), and their average (Avg). Results across three turns are presented below:

| Category | Method | Turn 1 IF | Turn 1 CC | Turn 1 GA | Turn 1 Avg | Turn 2 IF | Turn 2 CC | Turn 2 GA | Turn 2 Avg | Turn 3 IF | Turn 3 CC | Turn 3 GA | Turn 3 Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Closed-Source | GPT-Image-1 [high] | 66.31 | 75.22 | 61.29 | 67.61 | 60.42 | 68.10 | 59.93 | 62.82 | 62.06 | 60.55 | 52.76 | 58.46 |
| Closed-Source | Nano-Banana-2 | 62.65 | 87.38 | 59.97 | 70.00 | 49.53 | 82.55 | 46.31 | 59.46 | 57.98 | 76.37 | 52.43 | 62.26 |
| Open-Source | Qwen-Image-Edit [2511] | 58.62 | 81.20 | 52.84 | 64.22 | 46.47 | 77.58 | 46.50 | 56.85 | 25.04 | 72.46 | 20.76 | 39.42 |
| Open-Source | Flux.1-Kontext [dev] | 43.21 | 73.25 | 38.28 | 51.58 | 32.56 | 71.51 | 32.63 | 45.57 | 33.90 | 68.53 | 31.87 | 44.77 |
| Open-Source | OmniGen | 44.44 | 56.84 | 38.11 | 46.46 | 37.51 | 50.44 | 32.69 | 40.21 | 40.97 | 47.41 | 36.76 | 41.71 |
| Open-Source | VINCIE | 34.77 | 71.51 | 31.67 | 45.98 | 34.68 | 63.37 | 31.92 | 43.32 | 43.78 | 58.02 | 26.90 | 42.90 |
| Open-Source | BAGEL (Base) | 51.38 | 89.12 | 44.72 | 61.74 | 42.12 | 85.34 | 39.56 | 55.67 | 50.18 | 79.90 | 43.59 | 57.89 |
| Open-Source | BAGEL (w/ think) | 45.90 | 88.39 | 42.37 | 58.89 | 43.66 | 83.58 | 40.03 | 55.76 | 47.80 | 77.88 | 48.14 | 57.94 |
| Open-Source | BAGEL (w/ IC-CoT) | 51.88 | 87.80 | 46.30 | 62.00 | 46.84 | 83.82 | 46.07 | 58.91 | 50.82 | 78.21 | 46.79 | 58.61 |
| Open-Source | **Edit-R2 (Ours)** | **54.82** | **88.62** | **50.73** | **64.72** | **60.77** | **84.33** | **58.17** | **67.76** | **58.63** | **78.51** | **58.96** | **65.37** |

### Ablation Study
Ablations on MICE-Bench systematically validate the cumulative contributions of In-Context Chain-of-Thought (IC-CoT), Text-GRPO (TG), and Prefix-Valid advantage refinement (PV):

| Configuration | Turn 1 Avg | Turn 2 IF | Turn 2 GA | Turn 2 Avg | Turn 3 IF | Turn 3 GA | Turn 3 Avg | Note |
|---|---|---|---|---|---|---|---|---|
| Edit-R2 (w/o IC-CoT, TG, PV) | 64.11 | 49.32 | 46.28 | 59.35 | 55.20 | 52.01 | 59.82 | Flow-GRPO only; gains concentrate at Turn 1 and fade later |
| Edit-R2 (w/o TG, PV) | 62.85 | 51.53 | 51.37 | 62.54 | 56.50 | 55.76 | 63.75 | Adds IC-CoT reasoning; reduces visual generator memory load |
| Edit-R2 (w/o PV) | 64.61 | 55.31 | 53.42 | 64.36 | 58.08 | 57.09 | 64.71 | Adds Text-GRPO; lacks trajectory filtering under early errors |
| **Edit-R2 (Full model)** | **64.72** | **60.77** | **58.17** | **67.76** | **58.63** | **58.96** | **65.37** | Full pipeline; prevents error cascading and achieves best retention |

### Key Findings
- **Superior Long-Horizon Retention**: While single-turn specialized models like Qwen-Image-Edit achieve solid Turn 1 performance, their scores degrade catastrophically on Turn 3 (Turn 3 IF drops to 25.04, GA to 20.76). In contrast, Edit-R2 improves over BAGEL by +18.65% IF and +18.61% GA at Turn 2, and +8.45% IF and +15.37% GA at Turn 3, outperforming all open-source models and surpassing closed-source GPT-Image-1 and Nano-Banana-2 in average multi-turn metrics.
- **Attention Visualization Validates Intent Recovery**: Attention probing reveals that BAGEL loses focus on earlier keywords (e.g., "bench") under RoPE distance decay, resulting in diffuse and misdirected visual attention. Edit-R2 attends $5\times$ and $10\times$ more strongly to key referent tokens at turns 2 and 3, accurately guiding spatial visual edits.
- **Self-Ensemble Rewards are Essential for RL Stability**: Without the 4-pass stochastic self-ensemble (Avg@4), greedy VLM reward evaluation triggers monotonic training collapse from turn 1 due to noisy scoring; Avg@4 smooths feedback variance and ensures steady policy progress.

## Highlights & Insights
- **Unified RL Bridging Discrete Reasoning and Continuous Generation**: By coupling discrete text token exploration and continuous latent velocity trajectory optimization under a shared advantage, Edit-R2 ensures visual feedback directly shapes reasoning quality and vice versa.
- **Prefix-Valid Filtering for Multi-Turn Rollout Integrity**: Addressing error compounding in multi-turn RL by dropping diverged rollouts and normalizing advantages only over uncorrupted trajectories prevents reward hacking and saves significant computation.
- **Scalable In-Context Editing Benchmark Methodology**: The automated MICE-Bench pipeline (dynamic object pool tracking, non-triviality constraint prompts, and post-hoc pronoun substitution) establishes an extensible paradigm for multi-turn multimodal benchmarks.

## Limitations & Future Work
- **Task Scope Boundaries**: MICE-Bench currently focuses on content memory and content understanding tasks; broader interactive patterns such as speculative edits, negative countermands, and open-ended creative exploration remain to be incorporated.
- **Irreversibility of Intermediate Visual Errors**: While prefix filtering stabilizes training, during unguided test-time rollout an irrecoverable visual deformation in an intermediate turn still lacks an explicit rollback or self-correction mechanism.
- **High Training Resource Demands**: Multi-turn rollouts, KV caching across turns, and multi-GPU VLM reward evaluation ensembles entail substantial GPU memory and compute budgets.

## Related Work & Insights
- **vs. BAGEL (Deng et al., 2025)**: BAGEL provides native multimodal KV-cache reuse but suffers from severe attention dilution over long multi-turn sessions; Edit-R2 equips it with IC-CoT session intent reconstruction and unified RL, drastically restoring its long-horizon fidelity.
- **vs. Edit-R1 / EditScore (Li et al., 2025; Luo et al., 2025)**: Prior RL-based editing works treat image editing as static single-turn tasks; Edit-R2 pioneers a session-level MDP formulation to resolve intent dilution and state contamination in sequential editing.
- **vs. EdiVal-Bench / MagicBrush (Chen et al., 2025; Zhang et al., 2023)**: Existing benchmarks are history-agnostic; MICE-Bench introduces Global Awareness (GA) with sequential all-turn verification to evaluate persistent constraint compliance.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (First session-level MDP formulation and unified discrete-continuous RL for multi-turn in-context editing, featuring IC-CoT and prefix-valid filtering)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (720-session MICE-Bench benchmark, thorough comparison across open/closed models, clear ablation breakdowns, and attention diagnostics)
- Writing Quality: ⭐⭐⭐⭐⭐ (Rigorous problem framing, transparent math formulations, and high-density figures and tables)
- Value: ⭐⭐⭐⭐⭐ (Provides a crucial post-training framework and benchmark for advancing unified multimodal models into realistic interactive workflows)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] Edit in 2D, Verify in 3D: Reinforcement Learning for Multi-view Consistent Scene Editing](https://en.papernotes.org/ECCV2026/image_generation/edit_in_2d_verify_in_3d_reinforcement_learning_for_multi-view_consistent_scene_e/)
- [\[ECCV 2026\] Curvature-Adaptive Consistency Flow Matching: Autonomous Trajectory Optimization via Reinforcement Learning](https://en.papernotes.org/ECCV2026/image_generation/curvature-adaptive_consistency_flow_matching_autonomous_trajectory_optimization_/)
- [\[ECCV 2026\] SR-Edit: Region-Aware Image Editing via Self-Refinement](https://en.papernotes.org/ECCV2026/image_generation/sr-edit_region-aware_image_editing_via_self-refinement/)
- [\[ECCV 2026\] On-Policy Diffusion Reinforcement Learning Meets Off-Policy Quality Anchoring](https://en.papernotes.org/ECCV2026/image_generation/on-policy_diffusion_reinforcement_learning_meets_off-policy_quality_anchoring/)
- [\[ICCV 2025\] Multi-turn Consistent Image Editing](../../ICCV2025/image_generation/multi-turn_consistent_image_editing.md)

</div>

<!-- RELATED:END -->

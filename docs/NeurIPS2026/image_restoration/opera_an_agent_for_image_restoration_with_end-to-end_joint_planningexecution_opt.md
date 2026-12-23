---
title: >-
  [Paper Note] OPERA: An Agent for Image Restoration with End-to-End Joint Planning–Execution Optimization
description: >-
  [NeurIPS 2026][Image Restoration][Agentic Systems] OPERA overcomes the limitations of existing restoration agents that rely on constrained greedy planning and static tools by jointly optimizing global plan generation via GRPO reinforcement learning and end-to-end co-training of cascaded restoration tools, significantly outperforming all-in-one models and agent baselines across complex mixed degradations.
tags:
  - "NeurIPS 2026"
  - "Image Restoration"
  - "Agentic Systems"
  - "Joint Planning-Execution Optimization"
  - "Reinforcement Learning"
  - "Mixed Degradation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_restoration/opera_an_agent_for_image_restoration_with_end-to-end_joint_planningexecution_opt/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_restoration/opera_an_agent_for_image_restoration_with_end-to-end_joint_planningexecution_opt/) for clean math rendering, diagrams, and cross-venue search.

# OPERA: An Agent for Image Restoration with End-to-End Joint Planning–Execution Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2605.22104](https://arxiv.org/abs/2605.22104)  
**Code**: [https://github.com/xsyshuishui/Opera](https://github.com/xsyshuishui/Opera)  
**Area**: Image Restoration  
**Keywords**: Image Restoration, Agentic Systems, Joint Planning-Execution Optimization, Reinforcement Learning, Mixed Degradation  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_restoration/opera_an_agent_for_image_restoration_with_end-to-end_joint_planningexecution_opt/](https://en.papernotes.org/NeurIPS2026/image_restoration/opera_an_agent_for_image_restoration_with_end-to-end_joint_planningexecution_opt/)  

## TL;DR
OPERA overcomes the limitations of existing restoration agents that rely on constrained greedy planning and static tools by jointly optimizing global plan generation via GRPO reinforcement learning and end-to-end co-training of cascaded restoration tools, significantly outperforming all-in-one models and agent baselines across complex mixed degradations.

## Background & Motivation
Real-world images frequently suffer from complex, intertwined degradations where noise, motion/defocus blur, rain, haze, and JPEG compression artifacts coexist and interact. Early attempts developed all-in-one restoration models that handle diverse degradation types within a single architecture. However, these models inherently encounter an acute trade-off between generalization and task-specific specialization: accommodating multiple degradation patterns often results in overly smooth outputs and the loss of fine, high-frequency textural details. To mitigate these drawbacks, recent research has turned to agent-based restoration frameworks (e.g., RestoreAgent, AgenticIR, and Q-Agent), which leverage large language models or vision-language models to dynamically compose collections of task-specific, off-the-shelf restoration tools.

Despite their conceptual promise, existing agent-based systems are fundamentally constrained by two core limitations. First, their planning space is implicitly constrained. Prior frameworks typically assume a strict one-to-one mapping between detected degradations and corresponding tools, or execute planning through a stepwise greedy policy that seeks immediate local metric improvements. Through an exhaustive combinatorial search, this paper reveals that high-performing restoration plans routinely violate these intuitive heuristics: 60.0% of top-performing plans incorporate "out-of-scope" tools (such as applying a denoising model to an uncorrupted image to clear intermediate artifacts), and 77.6% rely on repeated applications of the same tool (e.g., iterative deblurring). Second, existing frameworks treat restoration tools as static, independently pretrained modules without mutual coordination. When sequentially composed, the output distribution of one tool becomes the input of the next; because tools were never trained to cooperate, intermediate distribution shifts degrade subsequent processing steps, a problem that cannot be cured simply by reordering static tools.

To overcome these structural bottlenecks, this work departs from hand-crafted, stepwise heuristics and isolated tool execution, establishing a fully unified end-to-end learning paradigm. **Core idea: OPERA jointly optimizes restoration planning and tool execution, using reinforcement learning (GRPO) to discover global tool invocation plans guided by final image quality rewards while co-training cascaded restoration tools end-to-end to eliminate inter-tool distribution shifts.**

## Method

### Overall Architecture
OPERA formulates multi-degradation restoration through a single-stage global planning and cascaded end-to-end execution pipeline. Given a degraded input image $I_{\text{LQ}}$, the VLM planner performs image degradation perception and chain-of-thought visual reasoning in a single forward pass, directly generating an entire tool execution sequence $\mathcal{P}=[M_1, M_2, \dots, M_K]$ without relying on error-prone multi-turn greedy rollouts. Subsequently, the specialized restoration tools in $\mathcal{P}$ are executed sequentially: starting from $x_0 = I_{\text{LQ}}$, each step applies $x_k = M_k(x_{k-1})$ until yielding the final restored image $I_{\text{pred}} = x_K$. During training, the planning agent explores the combinatorial plan space via GRPO guided by holistic quality rewards, while gradients from the final multi-objective loss backpropagate through the entire chain of active restoration tools, enabling cooperative adaptation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Degraded Input Image<br/>I_LQ"] --> B["Single-Shot Global Planning Agent<br/>VLM Perception & CoT Reasoning"]
    subgraph SG1 ["Planning Optimization: GRPO Reinforcement Learning"]
        direction TB
        B --> C["Output Complete Restoration Plan<br/>P = [M_1, M_2, ..., M_K]"]
        C --> D["Four-Part Composite Reward Computation<br/>R = R_q × R_d × R_f × R_c"]
        D -.->|Group Advantage Normalized Gradient Update| B
    end
    C --> E["Cascaded Tool Execution Chain<br/>x_k = M_k(x_{k-1})"]
    subgraph SG2 ["Execution Optimization: End-to-End Co-Training"]
        direction TB
        E --> F["Final Restored Image<br/>I_pred = x_K"]
        F --> G["Progressive Multi-Objective Annealed Loss<br/>L_L1 / L_VGG / L_LPIPS / L_NR"]
        G -.->|Backpropagated Gradients Across Cascaded Tools| E
    end
    F --> H["Final High-Quality Output Image"]
```

### Key Designs

**1. Single-Shot Global Planning and Four-Part Multiplicative RL Reward: Escaping Local Greedy Traps**

Existing agents adopt iterative multi-turn planning cycles or rigid one-to-one degradation matching rules, which incur steep latency overhead and frequently get trapped in locally optimal choices. OPERA initializes its planning agent from VisualQualityR1 (a fine-tuned Qwen2.5-VL-7B-Instruct with established IQA priors) and formulates plan generation as a single-forward-pass task. Given the combinatorial nature of the plan space and the absence of unique ground-truth expert trajectories, OPERA optimizes the policy end-to-end via Group Relative Policy Optimization (GRPO) with a group size of $G=8$.

To ensure stable exploration and prevent degenerate non-thinking trajectories, OPERA introduces a four-component multiplicative reward function:
$$R = R_q \times R_d \times R_f \times R_c$$
where the restoration quality reward $R_q \in \mathbb{R}^+$ provides the primary task objective, calculated as a weighted combination of full-reference (PSNR, SSIM, LPIPS) and no-reference (CLIP-IQA, MUSIQ) quality metrics on the final output $I_{\text{pred}}$. The auxiliary degradation prediction reward $R_d \in [0, 1]$ computes the F1 score between predicted and ground-truth synthetic degradation labels, providing an accessible stepping stone to guide early policy exploration. The format reward $R_f \in \{0, 1\}$ strictly validates standard `<think>`, `<degradation>`, and `<answer>` XML tag parsing. Finally, the consistency reward $R_c \in \{0, 1\}$ leverages an external LLM judge (Pangu-Embedded-7B) to verify whether the final tool plan logically follows from the `<think>` reasoning trace, effectively halting response length collapse during RL training.

**2. Agent-Guided End-to-End Tool Co-Training: Resolving Cascaded Distribution Shift**

Treating restoration models as immutable black boxes causes severe cascaded failure when intermediate outputs contain residual noise or altered degradation statistics. OPERA resolves this by co-training the restoration tools directly under the plans generated by the agent. During training, the agent acts as a high-level scheduler producing diverse, realistic composition trajectories, and gradients propagate backward from the final image $I_{\text{pred}}$ through the entire active execution pipeline:
$$x_0 = I_{\text{LQ}}, \quad x_k = M_k(x_{k-1}), \quad I_{\text{pred}} = x_K$$
This end-to-end formulation optimizes each tool's parameters based on its marginal contribution to the final restored output rather than intermediate steps. In a controlled "misuse experiment" where restoration tools were applied to 100 clean, degradation-free images, off-the-shelf pretrained tools caused noticeable damage and over-smoothing (achieving only 40.80 dB PSNR), whereas OPERA's co-trained tools learned adaptive pass-through behavior, retaining 48.11 dB PSNR (+7.31 dB improvement, with LPIPS decreasing by 0.073) without catastrophic forgetting on their original single-degradation duties.

**3. Progressive Multi-Objective Loss Schedule: Smoothing the Transition from Fidelity to Perceptual Quality**

Jointly optimizing deep cascaded neural networks from scratch with aggressive perceptual objectives can induce instability and gradient explosion during early iterations when tool outputs are poorly aligned. OPERA institutes a progressive cosine annealing loss schedule that smoothly transitions the optimization objective from pixel-level fidelity to multi-scale perceptual realism across the initial 30% of training epochs ($T = \lfloor 0.3E \rfloor$):
$$\gamma(e) = \frac{1}{2} \left(1 - \cos\left(\pi \cdot \frac{e}{T}\right)\right), \quad e \in [1, T]$$
The composite tool optimization loss is defined as:
$$\mathcal{L} = w_{\text{L1}}(e) \mathcal{L}_{\text{L1}} + w_{\text{VGG}}(e) \mathcal{L}_{\text{VGG}} + w_{\text{LPIPS}}(e) \mathcal{L}_{\text{LPIPS}} + w_{\text{MUSIQ}}(e) \mathcal{L}_{\text{MUSIQ}} + w_{\text{CLIPIQA}}(e) \mathcal{L}_{\text{CLIPIQA}}$$
During the transition phase, the pixel loss weight $w_{\text{L1}}$ anneals from 1.0 down to its target value of 0.4, while perceptual and no-reference loss weights ramp up from 0 to their designated targets ($w_{\text{VGG}}=0.1, w_{\text{LPIPS}}=0.15, w_{\text{MUSIQ}}=0.1, w_{\text{CLIPIQA}}=0.1$). This schedule establishes solid global structural geometry before tuning delicate high-frequency textures and realistic appearances.

### A Worked Example
Consider an input degraded image exhibiting complex "motion blur + defocus blur + noise":
1. **Perception and Reasoning**: The VLM planner receives the image, visually identifies diffuse blur and scattered high-frequency noise in `<think>`, reasons that applying deblurring first would amplify high-frequency noise, and deduces that a single deblurring step cannot adequately invert the severe compound blur kernel.
2. **Plan Generation**: The model specifies `['noise', 'motion_blur', 'defocus_blur']` in `<degradation>`, and emits the complete sequential plan in `<answer>`: `['restormer.gaussian_denoise_25', 'restormer.defocus_deblur', 'xrestormer.deblur', 'restormer.motion_deblur']`.
3. **Cooperative Execution**: The denoiser suppresses background sensor noise first; then, specialized defocus and motion deblurring tools iteratively sharpen out-of-focus edges and directional trails. Because all tools are co-trained, intermediate denoising residual artifacts do not mislead the deblurring networks, producing a sharp, artifact-free image.

### Loss & Training
- **Planning Optimization**: Implemented using the verl framework for distributed GRPO training with a batch size of 32 and group size $G=8$. Normalized advantages $A_i = (R_i - \text{mean}) / \text{std}$ guide policy updates.
- **Tool Co-Training**: Trained across 2 NVIDIA H20 GPUs (96 GiB each) using PyTorch DDP. 15 specialized models (spanning Restormer, X-Restormer, and SwinIR backbones, each ~26M parameters) are co-trained using $128 \times 128$ patches, a per-GPU batch size of 2, the Adam optimizer with a low learning rate of $1 \times 10^{-6}$, and gradient clipping norm 0.5. Training utilizes approximately 16,000 multi-degradation images synthesized across 145 realistic combinations sampled with a single:dual:triple ratio of 1:3:5.

## Key Experimental Results

### Main Results
Evaluated on the benchmark established by AgenticIR comprising Group A, Group B (dual-degradation combinations), and Group C (triple-degradation combinations) totaling 1,440 images, OPERA is compared against representative all-in-one architectures and recent agent-based systems.

| Category | Method | Group A (PSNR / SSIM / LPIPS↓) | Group B (PSNR / SSIM / LPIPS↓) | Group C (PSNR / SSIM / LPIPS↓) |
|---|---|---|---|---|
| All-in-One | AirNet | 19.13 / 0.60 / 0.43 | 19.31 / 0.66 / 0.37 | 17.95 / 0.51 / 0.58 |
| All-in-One | PromptIR | 20.06 / 0.61 / 0.41 | 20.47 / 0.67 / 0.34 | 18.51 / 0.52 / 0.58 |
| All-in-One | MiOIR | 20.84 / 0.66 / 0.37 | 20.56 / 0.69 / 0.32 | 15.63 / 0.49 / 0.54 |
| All-in-One | DA-CLIP | 19.58 / 0.60 / 0.43 | 18.56 / 0.59 / 0.44 | 18.53 / 0.53 / 0.53 |
| All-in-One | InstructIR | 18.03 / 0.58 / 0.44 | 18.34 / 0.62 / 0.41 | 17.09 / 0.51 / 0.56 |
| All-in-One | AutoDIR | 19.64 / 0.63 / 0.40 | 19.90 / 0.66 / 0.35 | 18.61 / 0.54 / 0.50 |
| Agentic | AgenticIR | 21.04 / 0.68 / 0.31 | 20.55 / 0.70 / 0.31 | 18.82 / 0.55 / 0.45 |
| Agentic | MAIR | 21.02 / 0.67 / 0.30 | 20.92 / 0.70 / 0.28 | 19.42 / 0.55 / 0.41 |
| Agentic | 4KAgent | 21.48 / 0.67 / 0.30 | 20.95 / 0.67 / 0.30 | 19.77 / 0.56 / 0.43 |
| Ours | **Ours (Planning)** | 22.32 / 0.71 / 0.33 | 22.28 / 0.75 / 0.31 | 20.75 / 0.61 / 0.47 |
| Ours | **Ours (Full)** | **24.81 / 0.77 / 0.23** | **24.63 / 0.78 / 0.20** | **23.04 / 0.66 / 0.30** |

On perceptual metrics, Ours (Full) achieves CLIP-IQA scores of 0.72 / 0.71 / 0.72 across Groups A, B, and C, drastically outperforming 4KAgent (0.55 / 0.55 / 0.52) and AgenticIR (0.45 / 0.46 / 0.39).

### Ablation Study

**1. Degradation Sampling Ratio and Joint Execution Training Ablation**

| Training Setup (Ratio + Scope) | Group A (PSNR / LPIPS↓) | Group B (PSNR / LPIPS↓) | Group C (PSNR / LPIPS↓) | CLIP-IQA (A / B / C) |
|---|---|---|---|---|
| 1:1:1 Balanced + Planning Only | 21.47 / 0.35 | 20.95 / 0.34 | 19.91 / 0.52 | 0.49 / 0.50 / 0.40 |
| 1:1:1 Balanced + Full Joint | 22.14 / 0.29 | 21.44 / 0.27 | 20.32 / 0.40 | 0.51 / 0.52 / 0.44 |
| 1:3:5 Complex + Planning Only | 21.53 / 0.32 | 21.22 / 0.31 | 20.27 / 0.46 | 0.46 / 0.46 / 0.37 |
| **1:3:5 Complex + Full Joint** | **23.26 / 0.22** | **22.81 / 0.20** | **21.85 / 0.30** | **0.72 / 0.70 / 0.72** |

**2. Consistency Reward Ablation in GRPO**

| Model Configuration | Group A (PSNR / SSIM / LPIPS↓) | Group B (PSNR / SSIM / LPIPS↓) | Group C (PSNR / SSIM / LPIPS↓) |
|---|---|---|---|
| w/o Consistency Reward (Planning Only) | 21.83 / 0.70 / 0.33 | 22.03 / 0.76 / 0.31 | 19.91 / 0.62 / 0.45 |
| w/o Consistency Reward (Full) | 23.26 / 0.76 / 0.24 | 24.61 / 0.79 / 0.22 | 22.67 / 0.67 / 0.32 |
| with Consistency Reward (Planning Only) | 22.32 / 0.71 / 0.33 | 22.28 / 0.75 / 0.31 | 20.75 / 0.61 / 0.47 |
| **with Consistency Reward (Full)** | **24.81 / 0.77 / 0.23** | **24.63 / 0.78 / 0.20** | **23.04 / 0.66 / 0.30** |

### Key Findings
- **Tool Co-Training Unlocks Decisive Performance Gains**: Even with static pretrained tools, the Planning-Only variant matches or exceeds prior agents (e.g., 20.75 dB in Group C). Once joint tool co-training is engaged, PSNR jumps by another +2.29 dB to 23.04 dB, with LPIPS dropping from 0.47 to 0.30, validating the hypothesis that tool co-adaptation is essential for multi-degradation restoration.
- **Learned Heuristics Align with Physical Ground Truth**: The RL agent spontaneously acquires physical domain intuition, scheduling denoising first in 89.5% of noisy cases and prioritizing deraining before dehazing in 75.1% of co-occurring cases. Furthermore, it learns task-differentiated iteration: deblurring is repeatedly invoked in 97.3% of cases to iteratively recover lost details, while denoising is repeated in only 18.7% of cases.
- **Trained Tools Exhibit Adaptive Pass-Through Behavior**: When tools are applied to pristine images without degradations, OPERA's co-trained models retain 48.11 dB PSNR compared to 40.80 dB for unmodified off-the-shelf tools (+7.31 dB gain, LPIPS reduced by 0.073), demonstrating that tools learn not to over-process or damage clean visual features.
- **High Computational Efficiency**: By generating complete plans in a single forward pass, OPERA eliminates iterative trial-and-error re-planning loops, requiring only 1 VLM inference call and an average of 2.8 to 4.4 tool invocations per image.

## Highlights & Insights
- **Combinatorial Global Optimization over Greedy Heuristics**: While prior agents relied on intuitive one-to-one degradation matching or stepwise greedy metric optimization, OPERA demonstrates empirically that optimal restoration frequently benefits from out-of-scope tools and selective repetition, making global single-shot plan generation superior.
- **Closed-Loop Planning-Execution Co-Design**: Rather than treating restoration models as isolated black-box executors, backpropagating gradients through the agent-sampled execution trajectories directly aligns tool weights with the agent's compositional patterns.
- **Reasoning-Action Consistency via External LLM Judge**: Incorporating an LLM judge into the RL reward effectively prevents reasoning shortcutting and maintains thought-plan alignment throughout policy training.

## Limitations & Future Work
- **Tool Pool Dependency**: OPERA's restoration capacity is naturally bounded by the diversity and quality of its tool pool; degradations outside the supported tool set cannot be fully addressed.
- **Cascaded Training Memory Scaling**: Backpropagating gradients through sequential multi-tool pipelines incurs memory that scales linearly with chain length (~5–6 GiB per tool), placing an upper limit on maximum feasible chain lengths (approx. 12–14 tools on 96 GiB hardware).
- **Slight Specialization Degradation**: Co-training tools for robust collaboration results in a minor 0.12 dB PSNR drop when individual tools are evaluated on isolated, single-degradation benchmarks.

## Related Work & Insights
- **vs RestoreAgent / AgenticIR**: Prior agentic pipelines rely on multi-stage perception-planning-reflection cycles with static tool weights; OPERA unifies planning and execution via single-shot RL plan generation and end-to-end tool co-training.
- **vs All-in-One Architectures (PromptIR / MiOIR)**: Unified single-network models struggle with mixed degradations and suffer from feature conflict and blurriness; OPERA preserves the specialization of dedicated models while coordinating their collaborative interaction.
- **vs SimpleCall / Q-Agent**: SimpleCall trains a lightweight policy network under stepwise PPO, still adhering to iterative state transitions; OPERA optimizes complete trajectories globally and tunes the tools themselves.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First agentic image restoration framework to jointly optimize global combinatorial plan generation and end-to-end tool co-training, challenging the convention of static tools and constrained greedy planning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation covering combinatorial search analysis, multi-group benchmark tests, real-world datasets (RTTS/LHP), tool misuse experiments, and memory/training dynamic profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, seamlessly connecting the empirical insights in Section 3 to the algorithmic designs in Section 4.
- Value: ⭐⭐⭐⭐⭐ Establishes a compelling new paradigm for agentic vision systems, offering actionable insights for multi-tool collaborative execution and joint optimization.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] Blur-Robust Detection via Feature Restoration: An End-to-End Framework for Prior-Guided Infrared UAV Target Detection](../../AAAI2026/image_restoration/blur-robust_detection_via_feature_restoration_an_end-to-end_framework_for_prior-.md)
- [\[ECCV 2026\] Self-Evolving Agentic Image Restoration via Deliberate Planning and Intuitive Execution](https://en.papernotes.org/ECCV2026/image_restoration/self-evolving_agentic_image_restoration_via_deliberate_planning_and_intuitive_ex/)
- [\[CVPR 2026\] FAPE-IR: Frequency-Aware Planning and Execution Framework for All-in-One Image Restoration](../../CVPR2026/image_restoration/fape-ir_frequency-aware_planning_and_execution_framework_for_all-in-one_image_re.md)
- [\[NeurIPS 2026\] LucidNFT: LR-Anchored Multi-Reward Preference Optimization for Flow-Based Real-World Super-Resolution](https://en.papernotes.org/NeurIPS2026/image_restoration/lucidnft_lr-anchored_multi-reward_preference_optimization_for_flow-based_real-wo/)
- [\[ECCV 2026\] Personalization as Inverse Planning: Learning Latent Design Intents for Agentic Slide Generation via Structural Denoising](https://en.papernotes.org/ECCV2026/image_restoration/personalization_as_inverse_planning_learning_latent_design_intents_for_agentic_s/)

</div>

<!-- RELATED:END -->

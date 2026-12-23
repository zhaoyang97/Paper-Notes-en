---
title: >-
  [Paper Note] OPERA: An Agent for Image Restoration with End-to-End Joint Planning–Execution Optimization
description: >-
  [NeurIPS2026][llm_agent][image_restoration] An agent-based restoration framework that jointly optimizes tool composition planning via GRPO and adapts tools via agent-guided end-to-end co-training.
tags:
  - NeurIPS2026
  - llm_agent
  - image_restoration
  - reinforcement_learning
  - GRPO
  - tool_use
date: 2026-10-31
content_hash: 4c9b2e718d0f1a32
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/opera_an_agent_for_image_restoration_with_end_to_end_joint_planningexecution_opt/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/opera_an_agent_for_image_restoration_with_end_to_end_joint_planningexecution_opt/) for clean math rendering, diagrams, and cross-venue search.

# OPERA: An Agent for Image Restoration with End-to-End Joint Planning–Execution Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2605.22104](https://arxiv.org/abs/2605.22104)  
**Paper**: [https://arxiv.org/abs/2605.22104](https://arxiv.org/abs/2605.22104)  
**Code**: [https://github.com/xsyshuishui/Opera](https://github.com/xsyshuishui/Opera)  
**Area**: LLM Agent  
**Keywords**: image restoration, agent, planning optimization, joint fine-tuning, reinforcement learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/opera_an_agent_for_image_restoration_with_end_to_end_joint_planningexecution_opt/](https://en.papernotes.org/NeurIPS2026/llm_agent/opera_an_agent_for_image_restoration_with_end_to_end_joint_planningexecution_opt/)  

## TL;DR
Addressing constrained planning spaces and uncoordinated tool execution in multi-degradation restoration, OPERA introduces a joint optimization framework that trains an agent via GRPO over combinatorial plan spaces and co-tunes downstream restoration tools end-to-end.

## Background & Motivation
Real-world images frequently suffer from complex, interacting mixtures of degradations, where noise, blur, haze, rain, and compression artifacts coexist simultaneously. Traditional all-in-one restoration models seek to encapsulate diverse corruption types within a single monolithic architecture, but inevitably encounter fundamental trade-offs between generalization and specialization, frequently resulting in over-smoothed textures and lost high-frequency details. To circumvent these single-model representation limits, recent research has pivoted toward agentic image restoration paradigms, employing vision-language models (VLMs) or large language models to orchestrate and sequentially invoke specialized, off-the-shelf restoration tools.

However, existing agent-based image restoration systems suffer from two core bottlenecks in complex multi-degradation scenarios. First, they rely on **implicitly constrained planning spaces**: prior approaches either enforce rigid one-to-one heuristics that map detected degradations directly to predefined tools, or perform greedy, step-by-step sequential selection conditioned solely on immediate, intermediate quality metrics. Such assumptions eliminate non-obvious yet effective global strategies, such as employing out-of-scope tools or repeating key tools. Second, they deploy **static pretrained tools without coordination**: individual restoration networks are trained in complete isolation on clean, single-degradation datasets. When cascaded sequentially, early-stage artifacts and distribution shifts degrade the inputs of subsequent tools, leading to severe error accumulation that cannot be resolved simply by reordering frozen modules.

This paper breaks away from heuristic single-step planning and isolated tool execution by unifying global plan generation and downstream tool adaptation into a closed-loop framework. **Core idea: formulate multi-tool restoration scheduling as end-to-end reinforcement learning over combinatorial plan spaces guided by final image quality, and co-train cascaded restoration networks end-to-end under agent-generated plans to enforce cooperative execution.**

## Method

### Overall Architecture
The OPERA framework coordinates two coupled optimization phases: reinforcement-learning-driven planning optimization and agent-guided tool execution co-training. During inference, rather than engaging in expensive multi-turn trial-and-error with rollbacks, the system inputs the degraded image $I_{\text{LQ}}$ and generates a complete restoration plan $\mathcal{P}=[M_1, M_2, \dots, M_K]$ via a single forward pass of the VLM agent. The specified specialized restoration tools are then executed in sequential cascade to produce the final restored output $I_{\text{pred}}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Degraded Image ILQ"] --> B["1. Single-Shot Global Plan Generation<br/>VLM outputs reasoning and full tool chain"]
    B --> C["2. Multi-Objective Policy Alignment<br/>GRPO optimizes global image quality reward"]
    C --> D["3. Agent-Guided Execution Co-Training<br/>End-to-end backpropagation through cascaded tools"]
    D --> E["Output Final Restored Image Ipred"]
```

### Key Designs

**1. Single-Shot Global Plan Generation: Escaping Local Greedy Biases**

Conventional restoration agents typically adopt iterative, step-by-step decision workflows or rigid degradation-matching rules. Through exhaustive search in a constrained multi-tool environment, the authors revealed that 60.0% of top-performing plans contain out-of-scope tools (e.g., applying denoising to smooth high-frequency distortions on non-noisy inputs), and 77.6% repeatedly apply identical tools (where de-duplication degrades average rank from 54.0 to 65.3). OPERA addresses this by removing multi-turn heuristics in favor of a single-shot planning mechanism where the VLM outputs the full invocation sequence $\mathcal{P}=[M_1, \dots, M_K]$ upfront. Initialized with VisualQualityR1 (a Qwen2.5-VL-7B-Instruct variant possessing strong image quality priors), the agent generates a structured rationale with visual reasoning (`<think>`), predicted degradation sets (`<degradation>`), and the tool sequence (`<answer>`). Generating the plan in a single forward pass eliminates compounding local greedy errors, bounds VLM inference overhead to a single call, and opens the combinatorial plan space.

**2. Multi-Objective Policy Alignment: Four-Part Reward-Driven GRPO**

Given the massive combinatorial action space and absence of ground-truth expert trajectories, OPERA optimizes the planner with Group Relative Policy Optimization (GRPO) using final image quality as reinforcement feedback. To balance open-ended exploration with chain-of-thought consistency, the agent is trained on a four-component composite reward:

$$R = R_q \times R_d \times R_f \times R_c$$

The restoration reward $R_q \in \mathbb{R}^{+}$ serves as the primary driver, calculating a weighted combination of full-reference metrics (PSNR, SSIM, LPIPS) and no-reference perceptual assessments (CLIP-IQA, MUSIQ). The auxiliary degradation reward $R_d \in [0, 1]$ computes the $F_1$ score between predicted and ground-truth degradation tags, providing dense intermediate guidance to accelerate early policy convergence. The format reward $R_f \in \{0, 1\}$ ensures syntactic validity for tool execution parsing. Crucially, the consistency reward $R_c \in \{0, 1\}$ employs a fast reasoning model, Pangu-Embedded-7B, as an LLM judge to verify logical alignment between the reasoning trace and final tool sequence, preventing the policy from collapsing into superficial shortcuts.

**3. Agent-Guided Execution Co-Training: Mitigating Cascaded Distribution Shifts**

Pretrained tools operating in isolation are vulnerable to distribution shifts induced by upstream modules. OPERA introduces agent-guided execution co-training, maintaining 15 specialized models (spanning Restormer, X-Restormer, and SwinIR backbones, ~26M parameters each) as modular architectures while linking them dynamically into an end-to-end computational graph guided by the agent's plan:

$$x_0 = I_{\text{LQ}}, \quad x_k = M_k(x_{k-1}), \quad I_{\text{pred}} = x_K$$

Gradients from the loss between final prediction $I_{\text{pred}}$ and pristine ground truth $I_{\text{gt}}$ propagate backward through the entire active tool chain. To stabilize backpropagation across deep, multi-tool cascades, OPERA incorporates a progressive cosine-annealed loss schedule: the first 30% of training epochs prioritize pixel-level $L_1$ loss to ground spatial alignment, gradually phasing in VGG perceptual, LPIPS, and no-reference quality objectives (MUSIQ and CLIP-IQA). This co-training teaches tools cooperative behaviors; when accidentally applied to clean images without degradation, co-trained tools maintain identity-mapping tendencies, yielding a +7.31 dB higher PSNR over uncoordinated counterparts.

### Loss & Training
The planning agent is optimized via GRPO with batch size 32, group size $G=8$, and Pangu-Embedded-7B as the reward judge. For tool co-training, the 15 restoration networks are optimized using Adam with a learning rate of $1 \times 10^{-6}$ and gradient clipping norm 0.5. The execution loss is formulated as:

$$\mathcal{L} = w_{\text{L1}}\mathcal{L}_{\text{L1}} + w_{\text{VGG}}\mathcal{L}_{\text{VGG}} + w_{\text{LPIPS}}\mathcal{L}_{\text{LPIPS}} + w_{\text{MUSIQ}}\mathcal{L}_{\text{MUSIQ}} + w_{\text{CLIPIQA}}\mathcal{L}_{\text{CLIPIQA}}$$

Target weights after the progressive warmup settle at $w_{\text{L1}}=0.4$, $w_{\text{VGG}}=0.1$, $w_{\text{LPIPS}}=0.15$, $w_{\text{MUSIQ}}=0.1$, and $w_{\text{CLIPIQA}}=0.1$. Training utilizes synthetic mixed-degradation images from MiOIR-Train with a single:dual:triple ratio of 1:3:5 to expose the network to extreme compound corruptions.

## Key Experimental Results

### Main Results
On standard mixed-degradation test sets from AgenticIR (Groups A, B, and C comprising 1,440 images), OPERA is compared against all-in-one models and agent-based baselines across full-reference (PSNR, SSIM, LPIPS) and no-reference (MANIQA, CLIP-IQA, MUSIQ) metrics:

| Method Type | Method | Group A (PSNR↑ / LPIPS↓) | Group B (PSNR↑ / LPIPS↓) | Group C (PSNR↑ / LPIPS↓) |
|---|---|---|---|---|
| All-in-One | AirNet | 19.13 / 0.43 | 19.31 / 0.37 | 17.95 / 0.58 |
| All-in-One | PromptIR | 20.06 / 0.41 | 20.47 / 0.34 | 18.51 / 0.58 |
| All-in-One | MiOIR | 20.84 / 0.37 | 20.56 / 0.32 | 15.63 / 0.54 |
| Agentic | AgenticIR | 21.04 / 0.31 | 20.55 / 0.31 | 18.82 / 0.45 |
| Agentic | MAIR | 21.02 / 0.30 | 20.92 / 0.28 | 19.42 / 0.41 |
| Agentic | 4KAgent | 21.48 / 0.30 | 20.95 / 0.30 | 19.77 / 0.43 |
| **Ours** | **OPERA (Planning Only)** | 22.32 / 0.33 | 22.28 / 0.31 | 20.75 / 0.47 |
| **Ours** | **OPERA (Full)** | **24.81** / **0.23** | **24.63** / **0.20** | **23.04** / **0.30** |

In the most challenging Group C setting involving triple-degradation mixtures, OPERA (Full) achieves 23.04 dB PSNR, outperforming the previous top agent 4KAgent (19.77 dB) by +3.27 dB and reducing LPIPS by 0.13. Even when frozen pretrained tools are deployed, OPERA (Planning Only) records 20.75 dB PSNR, surpassing all prior agentic systems.

### Ablation Study
A $2 \times 2$ factorial ablation evaluating degradation sampling ratios (1:1:1 balanced vs. 1:3:5 multi-degradation emphasis) alongside training scopes (planning-only vs. full joint optimization) on the benchmark test sets:

| Config | Sampling Ratio | Training Scope | Group A PSNR (dB) | Group B PSNR (dB) | Group C PSNR (dB) |
|---|---|---|---|---|---|
| Baseline | 1:1:1 | Planning Only | 21.47 | 20.95 | 19.91 |
| Tool-Only Adaptation | 1:1:1 | Full (Plan + Execute) | 22.14 | 21.44 | 20.32 |
| Ratio Emphasis | 1:3:5 | Planning Only | 21.53 | 21.22 | 20.27 |
| **Full Model** | **1:3:5** | **Full (Plan + Execute)** | **23.26** | **22.81** | **21.85** |

Ablating the consistency reward $R_c$ causes rationale length to shrink during RL, dropping Group C PSNR on the full pipeline from 23.04 dB to 22.67 dB. In the tool misuse evaluation, passing clean high-quality images through the co-trained tools yields 48.11 dB PSNR compared to 40.80 dB for pretrained counterparts (+7.31 dB gain), proving that co-training induces robust pass-through behaviors when restoration is unneeded.

### Key Findings
- **Compounding Synergy in Joint Optimization**: Sampling multi-degradation mixtures (1:3:5) and joint tool training provide modest gains individually, but their combination delivers a substantial, non-linear leap, proving that tools must co-evolve directly under complex agentic plans.
- **Autonomous Acquisition of Restoration Heuristics**: The RL agent naturally develops domain-aligned ordering principles, prioritizing denoising in 89.5% of noise-corrupted scenes and sequencing deraining before dehazing in 75.1% of co-occurring cases. It also learns selective repetition, iterating deblurring in 97.3% of blur cases while repeating denoising only 18.7% of the time.
- **Strong Real-World Generalization**: Tested on real haze (RTTS) and real rain (LHP) benchmarks, OPERA generalizes effectively without having seen real-domain training data, attaining 0.463 CLIP-IQA on RTTS to outperform both task-specific and all-in-one dehazers.

## Highlights & Insights
- **Empirical Refutation of Heuristic Constraints**: Exhaustive plan enumeration reveals that out-of-scope and duplicate tool invocations are frequent characteristics of high-performing trajectories, demonstrating the necessity of unconstrained plan spaces.
- **End-to-End Co-Evolution Paradigm**: Transcends the conventional view of tools as immutable black-box APIs by allowing gradients to backpropagate through dynamically composed tool chains.
- **Predictable Single-Pass Inference**: Eliminates iterative reflection and rollback loops, requiring only one VLM forward pass and an average of 2.8 to 4.4 tool executions.

## Limitations & Future Work
- **Tool Pool Dependency**: The ceiling of restoration quality remains strictly bounded by the diversity of the underlying tool library; unsupported corruptions cannot be resolved through novel compositions alone.
- **Memory Scaling During Backpropagation**: Joint execution optimization requires backpropagating through long active cascades, scaling GPU memory at ~5–6 GiB per tool and capping feasible chain lengths at 12–14 on 96 GiB GPUs.
- **Specialization vs. Generalization Trade-Off**: Co-trained tools exhibit a minor drop on isolated, single-degradation benchmarks (-0.12 dB PSNR), highlighting a mild trade-off between individual task specialization and collaborative flexibility.

## Related Work & Insights
- **vs RestoreAgent / AgenticIR**: Prior agents rely on multi-turn iterative perception, heuristic reflection, and frozen tools under strict one-to-one matching; OPERA generates complete plans in a single forward pass and trains tools end-to-end to eliminate compounding distribution shifts.
- **vs 4KAgent / SimpleCall**: 4KAgent routes among isolated MoE experts without end-to-end feedback; OPERA backpropagates gradients across the entire tool chain, aligning the execution stage directly with global image quality.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a unified end-to-end joint optimization framework connecting agent planning with downstream tool co-training for multi-degradation image restoration.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation including combinatorial exhaustive search, multi-group benchmarks, real-world datasets, factorial ablations, and memory analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous motivation, transparent exposition of empirical findings, and well-structured formulation.
- Value: ⭐⭐⭐⭐⭐ Sets a clear blueprint for how agentic architectures can co-evolve with and adapt their underlying tools.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows](bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows.md)
- [\[ACL 2026\] MemSearcher: Training LLMs to Reason, Search and Manage Memory via End-to-End RL](../../ACL2026/llm_agent/memsearcher_training_llms_to_reason_search_and_manage_memory_via_end-to-end_rein.md)
- [\[NeurIPS 2026\] HSCO-Bench: An Agent-Driven End-to-End Hardware-Software Co-Design Benchmark for Domain-Specific Accelerators](https://en.papernotes.org/NeurIPS2026/llm_agent/hsco_bench_an_agent_driven_end_to_end_hardware_software_co_design_benchmark_for/)
- [\[ECCV 2026\] TIR-Agent: Training an Explorative and Efficient Agent for Image Restoration](https://en.papernotes.org/ECCV2026/llm_agent/tir-agent_training_an_explorative_and_efficient_agent_for_image_restoration/)
- [\[NeurIPS 2026\] $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?](chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_.md)

</div>

<!-- RELATED:END -->

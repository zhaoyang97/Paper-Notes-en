---
title: >-
  [Paper Note] LLM Agents Already Know When to Call Tools - Even Without Reasoning
description: >-
  [NeurIPS 2026][LLM Agent][Tool-Use Calibration] This paper reveals that LLM agents linearly encode tool necessity in their pre-generation hidden states (AUROC 0.89-0.96) even when verbalized reasoning fails, and proposes Probe&Prefill to reduce tool calls by 48% with only 1.7% accuracy degradation.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Tool-Use Decisions"
  - "Linear Probing"
  - "Probe&Prefill"
  - "When2Tool Benchmark"
date: "2026-11-30"
content_hash: "2605092520000000"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_-_even_without_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_-_even_without_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# LLM Agents Already Know When to Call Tools - Even Without Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09252](https://arxiv.org/abs/2605.09252)  
**Code**: [https://github.com/Trustworthy-ML-Lab/when2tool](https://github.com/Trustworthy-ML-Lab/when2tool)  
**Area**: LLM Agent  
**Keywords**: Tool-Use Decisions, Agent Efficiency, Linear Probing, Probe&Prefill Steering, When2Tool Benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_-_even_without_reasoning/](https://en.papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_-_even_without_reasoning/)  

## TL;DR
This paper demonstrates that tool necessity is linearly decodable from LLM hidden states prior to generation (AUROC 0.89–0.96) across model families even when verbalized reasoning fails, and introduces Probe&Prefill, a training-free steering method that slashes tool calls by 48% with only a 1.7% drop in accuracy.

## Background & Motivation
Tool-augmented LLM agents are rapidly transforming software engineering, deep research, and multimodal interaction by offloading specialized computation and retrieval to external APIs. However, modern agents exhibit a pronounced pathology of tool overuse: they trigger external tools indiscriminately, even on straightforward queries where the internal model parameters and reasoning chains are fully capable of generating direct answers. In production-scale multi-turn deployments, each redundant invocation incurs substantial token latency and compounding API costs.

Existing training-free interventions primarily rely on two paradigms: prompt engineering (e.g., instructing models to invoke tools "only if necessary" or "use sparingly") and reason-then-act architectures (e.g., ReAct or Reflexion, where models must verbally justify tool calls before execution). However, empirical evaluations demonstrate that both strategies falter: prompt constraints suppress tool invocations indiscriminately, causing catastrophic accuracy collapses on hard tasks where tools are indispensable, while verbalized reasoning adds generation overhead and often decouples from actual execution actions.

This failure surfaces a fundamental mechanistic dilemma: do agents overcall tools because their contextual representations lack the intrinsic information to evaluate necessity, or because the auto-regressive generation process fails to translate latent self-knowledge into calibrated actions? Addressing this question, UC San Diego researchers conducted a systematic probing analysis. **Core idea: introduce the When2Tool benchmark with calibrated decision boundaries, demonstrate that tool necessity is linearly encoded in pre-generation hidden representations with high fidelity, and develop Probe&Prefill to steer generation trajectories via lightweight probe readouts.**

## Method

### Overall Architecture
The investigation proceeds through three integrated stages: benchmark formulation, hidden representation probing, and inference-time prefill steering. The **When2Tool** benchmark spans 18 environments (15 single-hop and 3 multi-hop) categorized across three necessity axes: computational scale, knowledge boundaries, and execution reliability. Each environment incorporates controlled difficulty levels (easy, medium, hard) establishing clear decision boundaries between tasks that require external tools and tasks that can be solved directly.

Using When2Tool, the framework extracts the hidden activation $\mathbf{h} \in \mathbb{R}^d$ at the final input token position before decoding. A lightweight logistic regression probe $\mathbf{w}^\top \mathbf{h} + b$ is trained to predict binary tool necessity. In the **Probe&Prefill** operational pipeline, the probe evaluates the hidden state at inference time in less than 1 millisecond. Based on a calibrated threshold $\tau$, the response buffer is prefilled with a steering prefix (e.g., `I can solve this directly without using a tool` or `I need to use a tool for this question`), compelling the model to decode along the optimal Pareto-efficient action path.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Prompt & Environment Tools<br/>When2Tool 18 calibrated environments"] --> B["Last Input Token Hidden State Extraction<br/>Pre-generation activation vector h"]
    B --> C["Linear Probe Decodability Analysis<br/>Logistic regression predicting P(tool necessity)"]
    C --> D["Dynamic Thresholding & Prefill Injection<br/>Inject steering prefix: solve directly vs. call tool"]
    D --> E["Constrained Autoregressive Generation<br/>Optimal accuracy-efficiency trade-off frontier"]
```

### Key Designs

**1. When2Tool Benchmark: Calibrated Necessity Across Three Axes**

Unlike existing function-calling benchmarks that assume all evaluated tasks necessitate tool execution, When2Tool formalizes three realistic failure modes:
- **Computational scale**: The model comprehends the operator, but numeric scale exceeds mental arithmetic capacity (e.g., basic addition vs. 8-digit multiplication);
- **Knowledge boundaries**: Information either resides within pre-training parametric memory or requires external grounding (e.g., common historical facts vs. obscure private records);
- **Execution reliability**: Execution rules are understood, but complex multi-step state tracking causes cognitive degradation (e.g., simple string parsing vs. deep recursive trace).
Controlled difficulty splits provide a rigorous testbed for evaluating selective invocation efficiency.

**2. Mechanistic Probing of Latent Metacognition**

Training linear classifiers on frozen Transformer layers reveals that pre-generation representations encode tool necessity with AUROCs consistently between 0.894 and 0.964 across diverse architectures. Even on models where Reason-then-Act prompting collapses (such as Llama models where verbalized intent fails to trigger syntax-compliant invocations, collapsing accuracy from 83% to 47%), the linear probe retains an AUROC exceeding 0.92. This establishes that **models inherently possess latent awareness of their competence boundaries**, but standard causal generation fails to faithfully project this signal into action tokens.

**3. Probe&Prefill Steering Pipeline**

Bypassing computationally expensive Supervised Fine-Tuning (SFT) and verbose reasoning tokens, Probe&Prefill leverages the probe's scalar readout:
$$P(\text{need\_tool}) = \sigma(\mathbf{w}^\top \mathbf{h} + b)$$
By comparing $P$ against an operational threshold $\tau$, the inference harness injects a single definitive assertion into the generation buffer prior to decoding. This converts an uncalibrated open-ended choice into a guided trajectory, enabling continuous, fine-grained control over the accuracy-versus-cost trade-off.

## Experimental Results

### 1. Linear Probe Decodability Across Architectures
Evaluating probe performance on the single-hop When2Tool split across six frontier models:

| Model | Overall AUROC ↑ | Probing Accuracy ↑ | Easy AUROC | Medium AUROC | Hard AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3-1.7B | 0.894 | 0.847 | 0.902 | 0.881 | 0.899 |
| Qwen3-4B | 0.932 | 0.871 | 0.941 | 0.923 | 0.932 |
| Qwen3-14B | 0.958 | 0.895 | 0.963 | 0.950 | 0.961 |
| Qwen3-32B | 0.964 | 0.904 | 0.970 | 0.958 | 0.965 |
| Llama-3.1-8B | 0.925 | 0.863 | 0.934 | 0.912 | 0.929 |
| Llama-3.3-70B | 0.961 | 0.912 | 0.968 | 0.955 | 0.960 |

### 2. Accuracy Penalty per Saved Tool Call (Qwen3-14B Evaluation)
Tracking the cost metric $\frac{\Delta\text{Acc}}{-\Delta\text{TC}}$, quantifying accuracy loss per eliminated tool call:

| Intervention Strategy | Global $\Delta\text{Acc}$ (%) | Global $\Delta\text{TC}$ (calls/task) | Overall Cost $\frac{\Delta\text{Acc}}{-\Delta\text{TC}}$ | Easy Cost Ratio | Hard Cost Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Necessary (Prompt) | -1.0 | -0.06 | -16.8 | -3.5 | -44.4 |
| Necessary + Reason-then-Act | -15.8 | -0.82 | -19.2 | -8.5 | -32.9 |
| Sparse (Prompt) | -8.4 | -0.46 | -18.4 | -11.3 | -31.5 |
| Sparse + Reason-then-Act | -19.7 | -1.00 | -19.6 | -8.8 | -34.7 |
| No Tool (Forced Zero) | -28.7 | -0.71 | -40.5 | -25.2 | -60.4 |
| **Probe&Prefill (Ours)** | **-1.7** | **-0.48** | **-3.6** | **-1.6** | **-3.4** |

While baseline prompting indiscriminately harms hard tasks (cost ratio up to -44.4 on hard instances), Probe&Prefill maintains an optimal trade-off of **-3.6**, eliminating 48% of total tool calls with a negligible 1.7% accuracy degradation.

### 3. Real-World Deployment on Search-o1 Benchmark
Deployed within the Search-o1 interactive search environment, Probe&Prefill reduces multi-turn search API requests by **20% to 56%** across diverse difficulty splits with zero degradation in end-to-end task completion rates.

## Highlights & Insights
1. **Resolution of Action-Representation Divergence**: Proves that tool-calling overconfidence stems from auto-regressive generation misalignment rather than representational blind spots.
2. **Sub-Millisecond Zero-Training Control**: Probe&Prefill operates with less than 1ms overhead without altering model weights, establishing an economical drop-in solution for production LLM harnesses.

## Limitations
1. **White-Box Internal State Requirement**: Requires access to hidden state activations, limiting direct plug-and-play compatibility with closed commercial text-only endpoints.
2. **Multi-Hop Trajectory Evolution**: For complex workflows exceeding 5 sequential tool dependencies, intermediate probes must be integrated into step-level trajectory rolls.

## Conclusion & Outlook
When2Tool and Probe&Prefill redefine tool-use efficiency in LLM agents, establishing that lightweight representation-level interventions provide superior accuracy-cost Pareto bounds compared to verbose reasoning or blunt prompt engineering.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AgentAbstain: Do LLM Agents Know When Not to Act?](agentabstain_do_llm_agents_know_when_not_to_act.md)
- [\[NeurIPS 2026\] To Call or Not to Call: Diagnosing Intrinsic Over-Calling Bias in LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/to_call_or_not_to_call_diagnosing_intrinsic_over_calling_bias_in_llm_agents/)
- [\[NeurIPS 2026\] Tools as Continuous Flow for Evolving Agentic Reasoning](https://en.papernotes.org/NeurIPS2026/llm_agent/tools_as_continuous_flow_for_evolving_agentic_reasoning/)
- [\[NeurIPS 2026\] How Do Agentic LLMs Decide to Call Tools? A Tool-Call Vector Shaped by Suppression](https://en.papernotes.org/NeurIPS2026/llm_agent/how_do_agentic_llms_decide_to_call_tools_a_tool_call_vector_shaped_by_su/)
- [\[NeurIPS 2026\] Agentic Abstention: Do Agents Know When to Stop Instead of Act?](agentic_abstention_do_agents_know_when_to_stop_instead_of_act.md)

</div>

<!-- RELATED:END -->

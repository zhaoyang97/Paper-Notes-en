---
title: >-
  [Paper Note] Intelligence per Watt: Measuring Intelligence Efficiency of Local AI
description: >-
  [NeurIPS 2026][model_compression][Local AI Efficiency] Introduces Intelligence per Watt (IPW) and evaluates 20+ local LMs across 8 hardware backends and 1M queries, showing a 5.3x IPW gain from 2023 to 2025 and 60-80% cost savings via hybrid routing.
tags:
  - NeurIPS 2026
  - model_compression
  - Local AI Efficiency
  - Hardware Acceleration
  - Hybrid Routing
date: 2026-10-31
content_hash: 7b6c287bb5395f03
---

# Intelligence per Watt: Measuring Intelligence Efficiency of Local AI

**Conference**: NeurIPS 2026  
**arXiv**: [2511.07885](https://arxiv.org/abs/2511.07885)  
**Code**: [https://github.com/stanford-futuredata/ipw](https://github.com/stanford-futuredata/ipw)  
**Area**: Model Compression  
**Keywords**: local LLMs, intelligence per watt, energy efficiency, hardware accelerators, hybrid edge-cloud routing  

## TL;DR

This paper introduces "Intelligence per Watt" (IPW) as a unified metric for measuring the efficiency of on-device LLM inference, demonstrating across 20+ local models, 8 hardware accelerators, and 1M+ real-world queries that local LMs improved IPW by 5.3x from 2023 to 2025 while hybrid edge-cloud routing slashes energy and serving costs by 60%–80%.

## Background & Motivation

The overwhelming majority of modern large language model (LLM) queries are served by centralized cloud infrastructure. However, as query volumes surge from billions to trillions daily, centralized data centers encounter mounting energy, thermal, and grid constraints alongside unsustainable operational expenditures. Historically, the transition of computing workloads from mainframes to personal computers was driven by exponential doublings in performance-per-watt, redistributing compute once personal devices could satisfy practical needs within strict thermal envelopes.

Three converging trends indicate a similar inflection point for local inference: first, compact open-weight models ($\le 20\text{B}$ active parameters, such as Qwen3, gpt-oss, Gemma3, and Granite 4.0) now rival frontier models across common benchmarks; second, modern consumer silicon (e.g., Apple M4 Max, AMD Ryzen AI) provides massive unified memory and high memory bandwidth; third, decentralized agent stacks are expanding rapidly. Despite this progress, the field has lacked a unified physical metric to determine what portion of real-world workloads can be resolved locally and how efficiently local chips convert electrical power into useful intelligence. **Core idea: Formulate Intelligence per Watt (IPW) and Intelligence per Joule (IPJ) as rigorous physical metrics, develop a cross-platform profiling harness with 50ms synchronized telemetry, and deconstruct the compounding contributions of algorithmic model advances versus semiconductor hardware progress across 1M+ real queries.**

## Method

### Overall Architecture

The evaluation framework formally models an inference infrastructure comprising a query stream $\mathcal{Q}$, local models $\mathcal{M}_{\text{local}}$ ($\le 20\text{B}$ active parameters), frontier cloud models $\mathcal{M}_{\text{cloud}}$ ($\ge 100\text{B}$ parameters), local accelerators $\mathcal{H}_{\text{local}}$, and datacenter servers $\mathcal{H}_{\text{cloud}}$. A hardware-agnostic cross-platform profiling harness orchestrates multi-GPU distributed serving, automated response judging, and nanosecond-synchronized telemetry. The harness samples hardware sensors at 50ms intervals across NVIDIA (NVML), AMD (ROCm SMI), and Apple Silicon (powermetrics `processor_power.actual`), isolating accelerator-subsystem power draw $P(m, h, q)$ and end-to-end latency $\tau(m, h, q)$ to compute both instantaneous and total energy-efficiency profiles.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Real-World Query Stream Q (1M+ Queries)<br/>Wildchat / NaturalReasoning / MMLU Pro / SuperGPQA"] --> B["Adaptive Edge-Cloud Routing Policy r(q)<br/>Local-First Feasibility Filter"]
    B -->|Local Resolvable (≤20B)| C["On-Device Local Accelerators (Mlocal × Hlocal)<br/>Qwen3 / gpt-oss / Gemma3 / Apple M4 Max / Ada"]
    B -->|Frontier Specialized (≥100B)| D["Centralized Datacenter Clusters (Mcloud × Hcloud)<br/>Claude-3.5 / Gemini-2.5 / GPT-5 / NVIDIA H200"]
    C & D --> E["High-Resolution Hardware Telemetry Harness (50ms)<br/>NVML / ROCm SMI / powermetrics Power & Latency Alignment"]
    E --> F["Dual Energy-Efficiency Metrics<br/>Instantaneous APW + End-to-End APJ Evaluation"]
```

### Key Designs

**1. Dual-Track Power and Energy Efficiency Formulations**

To evaluate systems under diverse operational constraints, the paper formalizes four complementary efficiency metrics:
- Accuracy per Watt (APW):
  $$\text{APW}(m,h) = \frac{\mathbb{E}_{q\sim\mathcal{Q}}[\text{acc}(m,q)]}{\mathbb{E}_{q\sim\mathcal{Q}}[P(m,h,q)]}$$
- Accuracy per Joule (APJ):
  $$\text{APJ}(m,h) = \frac{\mathbb{E}_{q\sim\mathcal{Q}}[\text{acc}(m,q)]}{\mathbb{E}_{q\sim\mathcal{Q}}[P(m,h,q)\cdot\tau(m,h,q)]}$$
Alongside Perplexity per Watt (PPW) and Perplexity per Joule (PPJ), power-based metrics capture instantaneous computational density under fixed thermal caps, whereas energy-based metrics measure the user-facing energy cost incorporating full prefill and decoding latency.

**2. Cross-Platform High-Cadence Telemetry Harness**

Unlike generic profilers that sample every 15 seconds, the custom harness integrates native vendor driver APIs at 50ms intervals. It isolates device-only energy consumption via NVML on NVIDIA, ROCm SMI on AMD, and GPU-isolated telemetry on Apple Silicon, preventing chassis idle noise and peripheral power from biasing cross-architecture comparisons.

**3. Large-Scale Representative Workload Curation**

The benchmark assembles 1M+ queries spanning conversational requests (Wildchat, 500K), general reasoning (NaturalReasoning, 500K), broad multi-domain knowledge (MMLU Pro, 12K), and graduate-level technical reasoning (SuperGPQA, 26.5K). Queries are mapped via LLM annotators into 22 economic categories from the U.S. Department of Labor O*NET index, reflecting real-world occupational distribution.

### Loss Function & Training Strategy

The paper evaluates post-training and inference efficiency, focusing on routing trade-offs between local execution (Batch Size=1) and cloud batched serving (Batch Size=16) across empirical Pareto frontiers.

## Key Experimental Results

### Main Results

Evolution of model capability, query coverage, and energy efficiency from 2023 to 2025:

| Year | Representative SOTA Local Model | Representative Hardware Accelerator | Win/Tie Rate vs Frontier | Best-of-Local Query Coverage | Intelligence per Watt (IPW) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2023** | Mixtral-8x7B-v0.1 | NVIDIA Quadro RTX 6000 | $23.2 \pm 1.9\%$ | $62.1\%$ | $1.0\times$ (Baseline) |
| **2024** | Llama-3.1-8B-Instruct | NVIDIA RTX 6000 Ada | $48.7 \pm 2.7\%$ | $74.5\%$ | $2.3\times$ |
| **2025** | GPT-OSS-120B / Qwen3 | Apple M4 Max / Ada | **$71.3 \pm 2.2\%$** | **$88.7\%$** | **$5.3\times$** |

### Ablation Studies

Decomposition of model architecture vs hardware accelerator advances to total efficiency gains (2023 to 2025):

| Efficiency Metric | Total Compound Gain | Model Innovation Contribution | Hardware Advance Contribution | Underlying Physical Driver |
| :--- | :--- | :--- | :--- | :--- |
| **Intelligence per Watt (IPW)** | **$5.3\times$** | $3.1\times$ ($\approx 58\%$) | $1.7\times$ ($\approx 42\%$) | Model accuracy scaling drives primary watt-level gains |
| **Intelligence per Joule (IPJ)** | **$18.0\times$** | $3.1\times$ ($\approx 17\%$) | $5.9\times$ ($\approx 83\%$) | Unified memory and silicon process shrink decode latency |

### Key Findings

- **Local Ensembles Cross Critical Coverage Threshold**: An ensemble of diverse compact models (best-of-local) successfully resolves 88.7% of single-turn queries, matching frontier cloud models on everyday assistance.
- **Compounding Efficiency Scaling**: End-to-end intelligence per joule expanded 18-fold over two years, with hardware latency reductions amplifying model quality improvements.
- **Hybrid Routing Unlocks Massive Savings**: Deploying a realistic router with 80% accuracy captures 80% of optimal routing gains, reducing inference energy and cloud infrastructure costs by 60%–80%.

## Highlights & Insights

- **Moore's Law for AI Energy Efficiency**: The compound improvement in IPW outpaces conventional silicon scaling laws, proving the viability of decentralized AI deployments.
- **Primacy of Local-First Architecture**: High-capability local models protect data privacy and dramatically mitigate centralized electrical grid stress.

## Limitations & Future Work

- **Long-Horizon Multi-Turn Challenges**: Performance drops on complex multi-turn benchmarks (GAIA, TerminalBenchV2), where frontier reasoning models retain advantages.
- **Future Directions**: Profiling non-linear degradation under sub-4-bit quantization schemes and multi-turn agentic task loops.

## Related Work & Insights

- **vs. MLPerf**: Moves beyond raw token throughput to evaluate accuracy-weighted intelligence per unit of energy.
- **vs. Centralized Serving**: Confirms the physical and economic feasibility of distributed edge processing.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Establishes the first standardized metric family for energy-grounded AI intelligence profiling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Profiles 20+ models, 8 hardware backends, and 1M+ real queries with sub-second telemetry.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, comprehensive data decomposition, and clear insights.
- Value: ⭐⭐⭐⭐⭐ Provides an empirical blueprint for edge AI deployment and sustainable datacenter capacity planning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Vulcan: Tailoring Compact Class-Specific Vision Transformers for Edge Intelligence](../../ICLR2026/model_compression/vulcan_crafting_compact_class-specific_vision_transformers_for_edge_intelligence.md)
- [\[CVPR 2026\] Efficiency Follows Global-Local Decoupling](../../CVPR2026/model_compression/efficiency_follows_global-local_decoupling.md)
- [\[NeurIPS 2026\] Bounding Global and Local Compression Error of Signal Parameterizations](https://en.papernotes.org/NeurIPS2026/model_compression/bounding_global_and_local_compression_error_of_signal_parameterizations/)
- [\[NeurIPS 2026\] Communication-Efficient Personalized Adaptation via Federated-Local Model Merging](https://en.papernotes.org/NeurIPS2026/model_compression/communication_efficient_personalized_adaptation_via_federated_local_model_mergin/)
- [\[NeurIPS 2026\] Subliminal Transfer of Unsafe Behaviors in AI Agent Distillation](subliminal_transfer_of_unsafe_behaviors_in_ai_agent_distillation.md)

</div>

<!-- RELATED:END -->

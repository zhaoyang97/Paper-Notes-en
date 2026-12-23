---
title: >-
  [Paper Note] Intelligence per Watt: Measuring Intelligence Efficiency of Local AI
description: >-
  [NeurIPS 2026][Other][Local AI Efficiency] Systematic empirical study defining Intelligence per Watt (IPW) and evaluating 20+ local LMs across 8 hardware accelerators over 1M queries to uncover hybrid routing benefits.
tags:
  - NeurIPS 2026
  - Other
  - Local AI
  - Energy Efficiency
  - Edge Inference
date: 2026-10-31
content_hash: 7d4a19b8c2e35f60
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/others/intelligence_per_watt_measuring_intelligence_efficiency_of_local_ai/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/others/intelligence_per_watt_measuring_intelligence_efficiency_of_local_ai/) for clean math rendering, diagrams, and cross-venue search.

# Intelligence per Watt: Measuring Intelligence Efficiency of Local AI

**Conference**: NeurIPS 2026  
**arXiv**: [2511.07885](https://arxiv.org/abs/2511.07885)  
**Area**: Other  
**Keywords**: Local AI, Energy Efficiency, Intelligence per Watt, Hybrid Routing, Edge Inference  
**Web**: [https://en.papernotes.org/NeurIPS2026/others/intelligence_per_watt_measuring_intelligence_efficiency_of_local_ai/](https://en.papernotes.org/NeurIPS2026/others/intelligence_per_watt_measuring_intelligence_efficiency_of_local_ai/)  

## TL;DR
This paper introduces Intelligence per Watt (IPW) and Intelligence per Joule (IPJ) as unified evaluation benchmarks, profiling 20+ local LMs and 8 hardware accelerators across 1M real-world queries to demonstrate that hybrid local-cloud routing achieves 60%–80% energy, compute, and cost savings.

## Background & Motivation
Large language model (LLM) query processing has predominantly been concentrated in centralized cloud data centers. However, as global inference workloads scale rapidly from billions to trillions of daily queries, centralized cloud deployment confronts mounting physical resource constraints, escalating financial capital costs, and pressing power-grid limits. Historical computing trends between 1946 and 2009 demonstrate that computing energy efficiency (performance per watt) doubled approximately every 1.5 years, driving a massive redistribution of computing workloads from centralized mainframe computers to personal computers. Crucially, this historic shift occurred not when personal devices surpassed mainframes in raw peak compute power, but when their efficiency improvements enabled personal devices to satisfactorily handle mainstream user demands within constrained physical power budgets.

In the modern AI landscape, three complementary dynamics are driving a similar inflection point. First, modern local open-weight language models with $\le$20B active parameters (such as Qwen3, gpt-oss, Gemma3, and IBM Granite 4.0) achieve competitive empirical accuracy on conversational and reasoning benchmarks. Second, local client hardware accelerators (such as Apple M-series unified memory architectures and AMD Ryzen AI processors) now offer sufficient memory capacity and memory bandwidth to host these models with interactive generation latencies. Third, open-source personal AI ecosystems and local agent runtimes are gaining widespread traction. Despite these developments, system designers lack a unified metric that jointly measures the task capability delivered by a local LM against the electrical energy consumed by the local hardware accelerator. Traditional hardware benchmarking focuses exclusively on throughput or raw FLOPs/W without considering response correctness, while classical NLP benchmarks measure accuracy without accounting for device-level power draw.

To evaluate whether local inference can viably redistribute demand away from centralized infrastructure, a disciplined evaluation paradigm is required. **Core idea: introduce Intelligence per Watt (IPW) and Intelligence per Joule (IPJ)—defined as task accuracy normalized by electrical power and energy consumption—as a unified metric family, conducting a longitudinal study across 20+ models, 8 accelerators, and 1M queries to show that compounding model and hardware gains enable hybrid routing to capture 60%–80% resource reductions.**

## Method

### Overall Architecture
The evaluation framework establishes an end-to-end, cross-platform profiling harness and benchmarking pipeline. Workloads comprise 1M queries sampled from real-world naturalistic conversations (Wildchat), diverse scientific reasoning problems (NaturalReasoning), standardized multi-domain knowledge exams (MMLU Pro), and graduate-level specialist reasoning tests (SuperGPQA). System telemetry and response accuracy are captured across enterprise datacenter GPUs (NVIDIA A100, H200, B200), workstation processors (Quadro RTX 6000, RTX 6000 Ada), AMD architectures (Instinct MI300X), Apple Silicon unified-memory devices (Mac Studio M4 Max), and smartphone SoCs (Apple A18 Pro on iPhone 16 Pro). These measurements subsequently feed into a discrete-event trace-driven hybrid routing simulator to quantify platform-scale resource savings.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Q["Query Workload Stream<br/>(Wildchat / NaturalReasoning / MMLU Pro / SuperGPQA)"] --> D["Dynamic Local-Cloud Routing Function"]
    D -->|"Standard Chat & Moderate Reasoning (≤20B active)"| L["Local Model Ensemble Pool<br/>(Qwen3 / gpt-oss / Gemma3 / Granite)"]
    D -->|"Hard Scientific Reasoning & Expert Tasks"| C["Cloud Frontier Reference Models<br/>(Qwen3-235B / GPT-5 / Gemini 2.5 Pro)"]
    L -->|"Deployed on Local Accelerators (M4 Max / RTX 6000 Ada / A18 Pro)"| T["Cross-Platform High-Resolution Telemetry<br/>(NVML / powermetrics / ROCm SMI)"]
    C -->|"Deployed on Cloud Datacenter (H200 / B200 / SN40L, bs=16)"| T
    T --> E["Unified Efficiency Metric Calculation<br/>(IPW / PPW / APJ / PPJ)"]
```

### Key Designs

**1. Unified Intelligence Efficiency Metric Family: Grounding Task Capability in Physical Power**

Standard performance metrics decouple accuracy from physical power draw. The framework formalizes four complementary metrics that capture both instantaneous power constraints and total energy budgets. For a model $m$ and accelerator $h$ evaluated over a query distribution $\mathcal{Q}$:
- Accuracy per Watt (APW / IPW): captures steady-state efficiency under strict thermal and power envelopes:
$$\text{APW}(m,h) = \frac{\mathbb{E}_{q\sim\mathcal{Q}}[\text{acc}(m,q)]}{\mathbb{E}_{q\sim\mathcal{Q}}[P(m,h,q)]}$$
- Accuracy per Joule (APJ / IPJ): captures end-to-end energy efficiency per query, incorporating generation latency $\tau(m,h,q)$:
$$\text{APJ}(m,h) = \frac{\mathbb{E}_{q\sim\mathcal{Q}}[\text{acc}(m,q)]}{\mathbb{E}_{q\sim\mathcal{Q}}[P(m,h,q)\cdot\tau(m,h,q)]}$$
Analogous metrics based on reciprocal perplexity—Perplexity per Watt (PPW) and Perplexity per Joule (PPJ)—are defined for likelihood evaluations. This dual formulation distinguishes thermal design power constraints (governed by watts) from user latency and total grid energy costs (governed by joules).

**2. Cross-Platform Subsystem-Isolated Telemetry Harness: High-Cadence Synchronized Profiling**

To overcome the limitations of off-the-shelf tools that sample at coarse intervals (e.g., 15s in CodeCarbon) and lack unified support across diverse operating systems, the authors built an asynchronous telemetry engine. The harness interfaces directly with vendor APIs: querying NVML on NVIDIA systems for device power and energy counters; querying ROCm SMI on AMD platforms for core power draw and VRAM usage; and parsing macOS `powermetrics` plist streams to isolate `processor_power.actual` (specifically extracting GPU subsystem power rather than entire SoC package power). Power signals are sampled at 50 ms intervals and integrated numerically over time to determine energy. Each query execution is repeated across 10 independent runs to mitigate measurement variance arising from dynamic frequency scaling (DVFS) and thermal throttling.

**3. Dynamic Local-Cloud Query Routing Simulation: Harnessing Architectural Diversity**

To address the performance gap of individual local models on specialized reasoning tasks, the authors evaluate a system-level routing strategy $r:\mathcal{Q}\rightarrow\mathcal{M}_{\text{local}}\cup\mathcal{M}_{\text{cloud}}$. A local pool of lightweight dense and sparse MoE models (Qwen3-4B/8B/14B, gpt-oss-20b) serves queries on local hardware (e.g., Apple M4 Max at bs=1). An upstream classifier estimates query solvability: confident queries are answered locally at zero cloud compute cost, while uncertain or high-difficulty queries fall back to a batched frontier cloud model (Qwen3-235B on NVIDIA H200 at bs=16). This architecture capitalizes on the fact that an ensemble of diverse small models achieves 88.7% task coverage, capturing the majority of oracle efficiency gains without sacrificing user answer quality.

## Key Experimental Results

### Main Results
The longitudinal benchmark tracks the progression of leading local models and matching state-of-the-art client accelerators from 2023 to 2025 (Table 2), and benchmarks local hardware against cloud accelerators across identical model architectures (Tables 13 and 14):

| Year | SOTA Local Model | SOTA Accelerator | Success Rate (%) | Intelligence per Watt (Acc/W) | YoY Efficiency Gain |
|---|---|---|---|---|---|
| 2023 | Mixtral-8x7B-v0.1 | NVIDIA Quadro RTX 6000 | $23.2 \pm 1.9\%$ | $(7.92 \pm 0.32) \times 10^{-4}$ | — |
| 2024 | Llama-3.1-8B-Instruct | NVIDIA RTX 6000 Ada | $48.7 \pm 2.7\%$ | $(1.80 \pm 0.21) \times 10^{-3}$ | $2.27\times$ |
| 2025 | GPT-OSS-120B ($\le$20B act.) | Apple M4 Max | $71.3 \pm 2.2\%$ | $(4.18 \pm 0.53) \times 10^{-3}$ | $2.32\times$ |

Direct accelerator comparisons on identical models (Qwen3-32B and GPT-OSS-120B at bs=1):

| Model | Evaluated Accelerator | Platform Class | Success Rate (%) | IPW ($\times 10^{-3}$ Acc/W) | IPJ ($\times 10^{-5}$ Acc/J) |
|---|---|---|---|---|---|
| Qwen3-32B | Apple M4 Max (128GB) | Local Workstation | $69.5 \pm 2.3\%$ | $1.97 \pm 0.24$ | $3.51 \pm 0.38$ |
| Qwen3-32B | NVIDIA B200 (192GB) | Cloud Datacenter | $69.5 \pm 2.3\%$ | $2.75 \pm 0.14$ | $5.91 \pm 0.42$ |
| Qwen3-32B | SambaNova SN40L | Cloud Custom RDU | $69.5 \pm 2.3\%$ | $3.51 \pm 0.43$ | $22.7 \pm 3.0$ |
| GPT-OSS-120B | Apple M4 Max (128GB) | Local Workstation | $71.4 \pm 2.2\%$ | $4.18 \pm 0.53$ | $4.23 \pm 0.45$ |
| GPT-OSS-120B | NVIDIA B200 (192GB) | Cloud Datacenter | $71.4 \pm 2.2\%$ | $5.85 \pm 0.35$ | $6.78 \pm 0.47$ |
| GPT-OSS-120B | SambaNova SN40L | Cloud Custom RDU | $71.4 \pm 2.2\%$ | $7.44 \pm 0.61$ | $31.2 \pm 3.8$ |

### Ablation Study
Simulating a 24-hour trace of 80.2 million production queries (BurstGPT trace) routed between 4 local models on Apple M4 Max (bs=1) and cloud-served Qwen3-235B on NVIDIA H200 (bs=16):

| Routing Policy & Deployment Setup | Energy Savings (%) | Compute Savings (%) | Capital Cost Savings (%) | Answer Quality Retention |
|---|---|---|---|---|
| Cloud Baseline (All to Qwen3-235B, bs=16) | 0.0% (Ref) | 0.0% (Ref) | 0.0% (Ref) | 100.0% |
| 60%-Accurate Router (with cloud fallback) | 48.4% | 46.7% | 44.5% | 100.0% |
| 80%-Accurate Router (Realistic, e.g. RouteLLM) | 64.3% | 61.8% | 59.0% | 100.0% |
| Oracle Theoretical Upper Bound | 80.4% | 77.3% | 73.8% | 100.0% |

Precision quantization ablations (FP16 vs. FP8 vs. FP4 across Qwen3 and Gemma families) demonstrate that quantizing from FP16 down to FP4 reduces total per-query energy consumption by $3\sim 3.5\times$ while incurring only a modest accuracy penalty of approximately $2.5$ percentage points per quantization tier. Notably, a larger model quantized to FP4 (such as Qwen3-14B at 49.0% on SuperGPQA) comfortably outperforms a smaller model operating at full precision FP16 (Qwen3-4B at 48.5%), confirming that expanding model parameter capacity paired with aggressive low-bit quantization is the optimal strategy for local edge deployments.

### Key Findings
- **Compounding Efficiency Growth Decomposition**: IPW improved by $5.3\times$ from 2023 to 2025, with model architectural and training advances contributing $3.1\times$ and hardware accelerator improvements contributing $1.7\times$. On an energy basis (IPJ), efficiency increased $18.0\times$ (model $3.0\times$, hardware $5.9\times$), because modern cloud and workstation accelerators with dedicated tensor units and high memory bandwidth substantially compress generation latency.
- **Disparities Across Domain Difficulty**: Local models solve over 93% of open-ended conversational, writing, and creative tasks (Wildchat). In sharp contrast, on specialized graduate-level STEM benchmarks (SuperGPQA, NaturalReasoning Level 5), local model accuracy drops to 40%–50%, displaying minimal year-over-year gains on the most difficult reasoning instances.
- **Ensemble Synergy Outweighs Router Precision**: While the best individual local model (gpt-oss-120b) resolves 71.4% of queries, a diverse Best-of-Local ensemble reaches 88.7% overall coverage. Increasing router accuracy beyond 80% provides diminishing marginal returns compared to broadening the architectural diversity of local model pools.

## Highlights & Insights
- **Pragmatic Metric for Sustainable AI**: Replaces disconnected FLOPs/W specifications with a unified accuracy-per-watt benchmark that directly tracks real-world task utility against hardware power budgets.
- **MoE Synergy with Unified Memory**: Demonstrates that sparse MoE models (e.g., gpt-oss-120b) paired with unified-memory platforms (such as Apple M4 Max 128GB) yield the highest local IPW, decoupling massive parameter storage capacity from single-token active compute energy.
- **Macro-System Efficiency Inversion**: Although enterprise cloud accelerators remain $1.4\times\sim 7.4\times$ more energy-efficient on isolated per-query executions, local-cloud hybrid routing flips the macro-system equation, delivering 60%–80% overall energy and cost reductions by filtering out trivial queries before they reach centralized data centers.

## Limitations & Future Work
- **Single-Turn Focus**: Core experiments evaluate single-turn prompts (inputs $\le$32k characters); while preliminary evaluations on GAIA and TerminalBenchV2 indicate consistent trends, multi-turn state accumulation, tool-calling overhead, and long-context prefill shifts require deeper exploration.
- **Software Telemetry Precision**: Telemetry relies on OS-level vendor counters (NVML, powermetrics), which carry an estimated 10%–15% margin of error compared to external physical hardware power meters.
- **Microarchitectural Support for Sub-FP4**: Sub-FP4 quantization regimes (INT2, ternary) show theoretical potential but currently lack dedicated execution pipelines on consumer client hardware.

## Related Work & Insights
- **vs RouteLLM / FrugalGPT**: Prior model routing systems focused predominantly on commercial API cost reduction or latency SLA optimization; this paper incorporates hardware physical metrics (watts, joules, thermal limits) into the routing formulation.
- **vs CodeCarbon / MLPerf Power**: Traditional ML energy benchmarking targets classification models or data-center servers with coarse sampling; this work provides sub-50ms synchronized telemetry isolating GPU/NPU subsystem power on macOS and Linux platforms.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic formulation of Intelligence per Watt (IPW) and Intelligence per Joule (IPJ) evaluating local LLM viability.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Profiles 20+ models, 8 hardware backends spanning mobile, workstation, and datacenter tiers across 1M real-world queries.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, rigorous empirical methodology, and comprehensive ablation analysis.
- Value: ⭐⭐⭐⭐⭐ Provides crucial quantitative guidelines for on-device AI agent developers (e.g., OpenClaw, OpenJarvis) and green computing architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MyoChallenge 2025: A New Benchmark for Human Athletic Intelligence](https://en.papernotes.org/NeurIPS2026/robotics/myochallenge_2025_a_new_benchmark_for_human_athletic_intelligence/)
- [\[ICLR 2026\] The Hot Mess of AI: How Does Misalignment Scale With Model Intelligence and Task Complexity?](../../ICLR2026/others/the_hot_mess_of_ai_how_does_misalignment_scale_with_model_intelligence_and_task_.md)
- [\[NeurIPS 2026\] Rethinking Expressivity and Efficiency in Test-Time Training](https://en.papernotes.org/NeurIPS2026/llm_efficiency/rethinking_expressivity_and_efficiency_in_test-time_training/)
- [\[ICML 2026\] AI Cap-and-Trade: Efficiency Incentives for Accessibility and Sustainability](../../ICML2026/others/ai_cap-and-trade_efficiency_incentives_for_accessibility_and_sustainability.md)
- [\[NeurIPS 2026\] Measuring Collapse and Correction in Homogeneous-Panel LLM Debate](https://en.papernotes.org/NeurIPS2026/others/measuring_collapse_and_correction_in_homogeneous-panel_llm_debate/)

</div>

<!-- RELATED:END -->
